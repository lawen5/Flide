"""Online serving: many clients, one GPU.

Requests are planned on a pool of CPU threads (each with its own copy of the family, since tokenizers keep
mutable state), then queued for the GPU thread. The GPU thread takes everything waiting, optionally after
a short window, and runs it as one round:

A round runs as one replay of a flat graph: every prefix and branch of the round in one stream with no padding
between them, graphs captured at start; a request alone runs this way too. Rounds that do not fit the flat graphs
run as a packed eager forward.

With the session cache the GPU thread ranks a small FIFO window by estimated finish time.
The oldest request can yield one launch before it has priority. Further requests can
still join a round in queue order while the token and memory budgets allow.

Head outputs go back to the request's thread, which finishes the answer. Planning and finishing of other
requests overlap the GPU round.
"""
from __future__ import annotations

import concurrent.futures as cf
import contextlib
import logging
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from .memory.admission import wait_for_capacity
from .memory.budget import WorkspaceCapacityError
from .merge import _key
from .tree_plan import PackedTokenTracker, precompute_prefix_hashes

log = logging.getLogger("flide.online")

REORDER_WINDOW = 4
MAX_HEAD_BYPASSES = 1


class PlannerPool:
    """CPU work that can be removed from the waiting queue as soon as its future is cancelled."""

    def __init__(self, workers: int, initializer: Callable):
        self._workers = workers
        self._draining = 0
        self._lock = threading.Lock()
        self._pending: OrderedDict[cf.Future, Callable] = OrderedDict()
        self._pool = cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="flide-plan", initializer=initializer)
        barrier = threading.Barrier(workers + 1)
        for _ in range(workers):
            self._pool.submit(barrier.wait)
        barrier.wait()

    def submit(self, work: Callable) -> cf.Future:
        future: cf.Future = cf.Future()
        future.add_done_callback(self._discard)
        with self._lock:
            self._pending[future] = work
            if self._draining < self._workers:
                try:
                    self._pool.submit(self._drain)
                except RuntimeError:
                    del self._pending[future]
                    raise
                self._draining += 1
        return future

    def _discard(self, future: cf.Future) -> None:
        if future.cancelled():
            with self._lock:
                self._pending.pop(future, None)

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._draining -= 1
                    return
                future, work = self._pending.popitem(last=False)
            if future.set_running_or_notify_cancel():
                try:
                    result = work()
                except BaseException as exc:
                    future.set_exception(exc)
                else:
                    future.set_result(result)
                    del result
            del future, work


def _adds(plan, seen: set, keep: bool = True) -> int:
    """Tokens a plan adds to a round: its branches alone when a plan of the round already has its prefix, as the
    engine runs those as one plan, the prefix once (merge.py; without the session cache, whose rounds are `_take_ordered`
    and share their prefixes through it); `keep` records its prefix in `seen`."""
    key = _key(plan) if getattr(plan, "prefix", None) else None
    if key is not None and key in seen:
        return plan.tokens - len(plan.prefix)
    if key is not None and keep:
        seen.add(key)
    return plan.tokens


@dataclass
class _Item:
    plan: Any
    future: cf.Future
    t_in: float = field(default_factory=time.perf_counter)
    cost: int = 0
    fifo_rank: int = REORDER_WINDOW
    bypasses: int = 0


class _Pending:
    def __init__(self):
        self._condition = threading.Condition()
        self._items: OrderedDict[cf.Future, _Item] = OrderedDict()

    def put(self, item: _Item) -> None:
        with self._condition:
            self._items[item.future] = item
            self._condition.notify()

    def discard(self, future: cf.Future) -> None:
        with self._condition:
            self._items.pop(future, None)

    def get(self, timeout: float | None = None) -> _Item:
        with self._condition:
            if not self._condition.wait_for(lambda: self._items, timeout):
                raise queue.Empty
            return self._items.popitem(last=False)[1]


class Batcher:
    def __init__(self, engine, planners: int = 4, window_ms: float = 0.0, max_round_tokens: int | None = None,
                 gather_ms: float | None = None):
        self.engine = engine
        self.window = window_ms / 1000
        # while requests are still being planned, a round waits up to `gather_ms` for them (under load the answers
        # of a round go out together and the next requests come back one by one; taking only what is queued would
        # split them into rounds too small to batch)
        self.gather = (2.0 if gather_ms is None else gather_ms) / 1000
        self._planning = 0
        self._count = threading.Lock()
        self.max_round_tokens = max_round_tokens or engine.budget
        graphs = getattr(engine.backbone, "request_graphs", lambda: None)()
        locked = getattr(graphs, "capture_locked", False)
        if not locked and graphs is not None and hasattr(graphs, "capture_flat"):
            graphs.capture_flat()
            # a round is at most one flat replay: under load the next round is queued while this one runs, so small
            # rounds keep requests in arrival order instead of waiting behind several replays
            if max_round_tokens is None:
                self.max_round_tokens = graphs.flat_max
        self._carry: _Item | None = None   # the request that did not fit the last round: first in the next
        self.ordered = getattr(engine, "sessions", None) is not None
        self._waiting: list[_Item] = []   # requests the ordered GPU thread has taken off the queue, with their cost
        self._computed = 0                # tokens the rounds so far computed, and the GPU time they took
        self._busy = 0.0
        self._last = 0.0
        self.q = _Pending()
        self._parts: dict = {}   # a live stream's key -> the future of its last part handed in
        self._parts_lock = threading.Lock()
        self._local = threading.local()
        self._planners = PlannerPool(planners, self._init_planner)
        self.rounds = 0
        self.requests = 0
        self.queue_s = 0.0
        self.forward_s = 0.0
        self.max_round = 0
        self.memory_waits = self.memory_splits = self.memory_rejections = 0
        self.reordered = self.starvation_protected = 0
        self.reservation_failures = self.runtime_capacity_errors = self.runtime_failures = 0
        self.memory_wait_s = 0.0
        if not locked:
            self._capture_more(graphs)
        self._thread = threading.Thread(target=self._loop, name="flide-gpu", daemon=True)
        self._thread.start()

    def _capture_more(self, graphs) -> None:
        """Graphs this batcher's rounds replay besides the flat ones, captured before the GPU thread starts (none)."""

    def _init_planner(self):
        self._local.format = self.engine.format.for_thread()

    def _format(self):
        f = getattr(self._local, "format", None)
        return f if f is not None else self.engine.format

    # ---- caller side ----------------------------------------------------------------------------

    def _planned(self, n: int) -> None:
        with self._count:
            self._planning += n

    def plan(self, request, **options) -> cf.Future:
        """Plan a request; the caller passes the plan to `forward` (a plan that fails is no longer counted)."""
        self._planned(1)
        fut = self._planners.submit(lambda: self._format().plan(request, **options))
        fut.add_done_callback(lambda f: (f.cancelled() or f.exception() is not None) and self._planned(-1))
        return fut

    def follow_up(self, request, plan, branches, **options) -> cf.Future:
        """The family's next plan for a request after `plan`, or None; a next plan is counted until its `forward`."""
        def run():
            nxt = self._format().follow_up(request, plan, branches, **options)
            if nxt is not None:
                self._planned(1)
            return nxt

        return self._planners.submit(run)

    def finish(self, request, plan, branches, **options) -> cf.Future:
        return self._planners.submit(lambda: self._format().finish(request, plan, branches, **options))

    def discard_plan(self, plan) -> None:
        self._planned(-1)

    def forward(self, plan) -> cf.Future:
        """Head outputs of one plan, as `Format.finish` takes them. A live stream's part goes into the queue once the
        parts of its stream handed in before it are done, so the parts run in the order they reach the batcher,
        however many front ends they came through."""
        item = _Item(plan, cf.Future())
        item.future.add_done_callback(lambda f: f.cancelled() and self.q.discard(f))
        key = plan.stream.key if getattr(plan, "stream", None) is not None else None
        if key is None:
            self.q.put(item)
        else:
            self._after_parts(key, item)
        self._planned(-1)
        return item.future

    def _after_parts(self, key, item: _Item) -> None:
        """Queue a stream's part when its stream's gate opens; its own gate opens when it is done (or, cancelled while
        it waited, at once): the part after a cancelled one still waits for the one before."""
        gate: cf.Future = cf.Future()
        with self._parts_lock:
            before, self._parts[key] = self._parts.get(key), gate

        def open_gate(_=None):
            with self._parts_lock:
                if self._parts.get(key) is gate:
                    del self._parts[key]
            gate.set_result(None)

        def start(_=None):
            if item.future.cancelled():
                open_gate()
            else:
                item.future.add_done_callback(open_gate)
                self.q.put(item)

        if before is None:
            start()
        else:
            before.add_done_callback(start)

    def cancel_forward(self, future: cf.Future) -> None:
        future.cancel()

    def stats(self, *, memory_details: bool = False) -> dict:
        """What this batcher has served since start, and where the GPU thread's time went."""
        from .diagnostics import diagnostics

        profile = getattr(self.engine, "pool_profile", None) or {}
        return {"limits": {"max_batch_tokens": self.max_round_tokens,
                           **{k: profile[k] for k in ("model_context_tokens", "max_cold_prefix_tokens",
                                                       "max_forward_tokens", "max_prefix_levels") if k in profile},
                           "engine_microbatch_tokens": self.engine.budget,
                           "max_request_tokens": getattr(getattr(self.engine, "format", None), "max_request_tokens", None)},
                **diagnostics(self.engine, memory_details=memory_details),
                "rounds": self.rounds, "requests": self.requests, "planning": self._planning,
                "memory_admission": {"waits": self.memory_waits, "splits": self.memory_splits,
                                     "rejections": self.memory_rejections, "reordered": self.reordered,
                                     "starvation_protected": self.starvation_protected,
                                     "reservation_failures": self.reservation_failures,
                                     "runtime_capacity_errors": self.runtime_capacity_errors,
                                     "runtime_failures": self.runtime_failures,
                                     "memory_wait_s": round(self.memory_wait_s, 6)},
                "queue_s": round(self.queue_s, 3), "forward_s": round(self.forward_s, 3),
                "max_round": self.max_round, "avg_round": round(self.requests / self.rounds, 2) if self.rounds else 0.0,
                "streams": streams.stats() if (streams := getattr(self.engine, "streams", None)) is not None else None}

    # ---- GPU thread ------------------------------------------------------------------------------

    def _take(self, wait: bool) -> list[_Item]:
        if self._carry is not None:
            items, self._carry = [self._carry], None
        else:
            try:
                items = [self.q.get(timeout=None if wait else 0)]
            except queue.Empty:
                return []
        seen: set = set()
        tokens = _adds(items[0].plan, seen)
        start = time.perf_counter()
        while tokens < self.max_round_tokens:
            try:
                item = self.q.get(timeout=0)
            except queue.Empty:
                waited = time.perf_counter() - start
                limit = max(self.window, self.gather if self._planning > 0 else 0.0)
                if waited >= limit:
                    break
                try:
                    item = self.q.get(timeout=min(limit - waited, 0.0005))
                except queue.Empty:
                    continue
            add = _adds(item.plan, seen, keep=False)
            if tokens + add > self.max_round_tokens:
                self._carry = item
                break
            items.append(item)
            tokens += _adds(item.plan, seen)
        return items

    def _estimate(self, item):
        if item.future.cancelled():
            return False
        try:
            item.cost = self.engine.cost(item.plan)
            return True
        except Exception as exc:
            # A malformed prefix must not stop the sole GPU submission thread.
            if item.future.set_running_or_notify_cancel():
                item.future.set_exception(exc)
            return False

    def _pull(self, timeout: float | None = None) -> None:
        """Move the queued requests to the waiting list with their cost: waits for one up to `timeout` (None: as long
        as it takes, 0: not at all)."""
        try:
            item = self.q.get(timeout=timeout)
        except queue.Empty:
            return
        while True:
            if self._estimate(item):
                self._waiting.append(item)
            try:
                item = self.q.get(timeout=0)
            except queue.Empty:
                return

    def _refresh_window(self, wait):
        # Queued items may have become hits or lost their checkpoint since the last launch.
        self._waiting = [it for it in self._waiting if not it.future.cancelled()]
        if hasattr(getattr(self, "engine", None), "cost"):
            self._waiting[:REORDER_WINDOW] = [it for it in self._waiting[:REORDER_WINDOW] if self._estimate(it)]
        if len(self._waiting) < REORDER_WINDOW:
            self._pull(None if wait and not self._waiting else 0)

    def _order_window(self):
        """Restore queue order after a partial admission, then rank only the first few."""
        self._waiting = [it for it in self._waiting if not it.future.cancelled()]
        window = self._waiting[:REORDER_WINDOW]
        # Survivors of the previous window precede untouched FIFO items,
        # including when the memory check returned some candidates to us.
        window.sort(key=lambda it: it.fifo_rank)
        rate = self._computed / self._busy if self._busy > 0 else 0.0
        for rank, item in enumerate(window):
            item.fifo_rank = rank
        if rate and window:
            first = int(window[0].bypasses >= MAX_HEAD_BYPASSES)
            window[first:] = sorted(window[first:], key=lambda it: it.t_in + it.cost / rate)
        self._waiting[:len(window)] = window

    def _record_launch(self, group):
        """Charge one bypass only after submission, never on a poll or rejection."""
        if not self.ordered:
            return
        if any(it.fifo_rank == 0 for it in group):
            self.starvation_protected += int(any(it.bypasses for it in group))
            return
        for item in self._waiting[:REORDER_WINDOW]:
            if item.fifo_rank == 0 and not item.future.cancelled() and item.bypasses < MAX_HEAD_BYPASSES:
                item.bypasses += 1
                self.reordered += 1
                break

    def _take_ordered(self, wait: bool) -> list[_Item]:
        """Rank the head window, then fill the round subject to token and cost limits."""
        self._refresh_window(wait)
        engine = getattr(self, "engine", None)
        pooled = getattr(engine, "runtime_pool", None) is not None or getattr(engine, "state_pool", None) is not None
        start = time.perf_counter()
        while sum(it.cost if pooled else it.plan.tokens for it in self._waiting) < self.max_round_tokens:
            self._pull(0)
            waited = time.perf_counter() - start
            limit = max(self.window, self.gather if self._planning > 0 else 0.0)
            if waited >= limit:
                break
            self._pull(min(limit - waited, 0.0005))
        self._order_window()
        n = tokens = cost = 0
        for it in self._waiting:
            add = it.cost if pooled else it.plan.tokens
            if n and (tokens + add > self.max_round_tokens or it.cost > 2 * cost):
                break
            n += 1
            tokens += add
            cost += it.cost
        items, self._waiting = self._waiting[:n], self._waiting[n:]
        return items

    def _admit(self, items, *, running=False):
        """Reserve the runnable prefix. No lease survives a wait or a cancelled plan."""
        pool = getattr(self.engine, "runtime_pool", None)
        if pool is None:
            return items, [], None
        waiting = False
        replanned = False
        cap = len(items)
        while items:
            items = [it for it in items if not it.future.cancelled()]
            if not items:
                break
            try:
                plan = self.engine.plan_round([it.plan for it in items[:cap]])
                if plan.count:
                    try:
                        reservation = pool.reserve_round(plan)
                    except Exception:
                        self.reservation_failures += 1
                        raise
                    if reservation is not None:
                        self.memory_splits += int(plan.count < len(items))
                        return items[:plan.count], items[plan.count:], reservation
                    self.reservation_failures += 1
                    # A concurrent cache change invalidates the snapshot. Replan
                    # once before reducing the batch or reporting a hard failure.
                    if not replanned:
                        replanned = True
                        continue
                    if plan.count > 1:
                        # Preserve the largest runnable prefix. Removing a tail
                        # request may change the merge map and shared block set.
                        cap = plan.count - 1
                        continue
                    if not pool.manager.busy_count():
                        raise WorkspaceCapacityError("cannot reserve mandatory blocks in an idle pool")
                if not waiting:
                    self.memory_waits += 1
                    waiting = True
                start = time.perf_counter()
                try:
                    wait_for_capacity(pool.manager)
                finally:
                    self.memory_wait_s += time.perf_counter() - start
                cap, replanned = len(items), False
            except Exception as exc:
                if isinstance(exc, WorkspaceCapacityError):
                    self.memory_rejections += 1
                else:
                    log.exception("request memory planning failed")
                head = items.pop(0)
                if running or head.future.set_running_or_notify_cancel():
                    head.future.set_exception(exc)
                waiting = replanned = False
                cap = len(items)
        return [], [], None

    def _loop(self):
        device = self.engine.backbone.device
        platform = getattr(self.engine, "platform", None)
        if platform is not None:   # a device a package adds: its platform picks it for this thread
            platform.set_device(self.engine.device)
        elif getattr(device, "type", None) == "cuda":   # an engine on another device (mlx) runs its own way
            torch.cuda.set_device(device)
        # CUDA copies have completion events. One collector retires rounds in order,
        # with at most one additional launch in flight. Other platforms collect inline.
        collector = None
        if platform is None and getattr(device, "type", None) == "cuda":
            collector = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="flide-collect",
                                              initializer=torch.cuda.set_device, initargs=(device,))
        retiring = None
        deferred = []
        while True:
            items = deferred or (self._take_ordered(wait=True) if self.ordered else self._take(wait=True))
            items, deferred, reservation = self._admit(items)
            if self.ordered and deferred:
                # Reconsider unlaunched candidates with the original head.
                self._waiting[:0] = deferred
                deferred = []
            admitted = len(items)
            items = [item for item in items if item.future.set_running_or_notify_cancel()]
            if reservation is not None and len(items) != admitted:
                # A cancellation raced with reservation. Even the merge map may have changed.
                reservation.close()
                reservation = None
            if not items:
                continue
            for group, launched, t0 in self._launch_rounds(items, reservation):
                self._record_launch(group)
                if collector is None:
                    self._deliver(group, launched, t0)
                else:
                    if retiring is not None:
                        retiring.result()
                    retiring = collector.submit(self._deliver, group, launched, t0)
                del group, launched
            del items, reservation

    def _launch_rounds(self, items, reservation=None):
        """Only unsubmitted items can return to admission after a late cancellation."""
        while items:
            if reservation is None:
                group, items, reservation = self._admit(items, running=True)
            else:
                group, items = items, []
            if not group:
                return
            t0 = time.perf_counter()
            try:
                with reservation or contextlib.nullcontext():
                    kwargs = {"reserved": reservation.inputs} if reservation else {}
                    launched = self.engine.forward_launch([it.plan for it in group], mode="batch", **kwargs)
            except Exception as exc:
                # Work may already be queued and checkpoints or streams advanced.
                # Never resubmit any member of this group, even on a capacity error.
                self._fail_round(group, "launch", exc)
            else:
                yield group, launched, t0
            reservation = None

    def _fail_round(self, items, stage, exc):
        capacity = isinstance(exc, WorkspaceCapacityError)
        with self._count:  # launch and collection can fail on different threads
            self.runtime_failures += 1
            self.runtime_capacity_errors += int(capacity)
        log.exception("%s during %s of %d requests (%d input tokens)",
                      "unexpected workspace capacity error" if capacity else "round failure",
                      stage, len(items), sum(getattr(it.plan, "tokens", 0) for it in items))
        for it in items:
            it.future.set_exception(exc)

    def _deliver(self, items, launched, t0):
        try:
            outs, paths = self.engine.forward_collect(launched)
            # Output completion is a natural time to retire leases and wake
            # the submission thread. Only completed events release references.
            pool = getattr(self.engine, "runtime_pool", None)
            if pool is not None:
                pool.manager.collect()
        except Exception as exc:
            self._fail_round(items, "collection", exc)
            return
        now = time.perf_counter()
        dt = now - t0
        if self.ordered:   # GPU time of this round: from its launch or the previous round's end, whichever is later
            self._busy += now - max(t0, self._last)
            self._computed += sum(it.cost for it in items)
            self._last = now
        self.rounds += 1
        self.requests += len(items)
        self.queue_s += sum(t0 - it.t_in for it in items)
        self.forward_s += dt
        self.max_round = max(self.max_round, len(items))
        for it, out, path in zip(items, outs, paths):
            if isinstance(out, Exception):   # a live stream's part it refused (Engine.forward_launch)
                it.future.set_exception(out)
                continue
            it.future.set_result((out, {"path": path, "round": len(items), "queue_s": t0 - it.t_in,
                                        "forward_s": dt}))


class RadixBatcher(Batcher):
    """Tree-aware Batcher subclass used only when --prefix-tree is enabled.

    Precomputes 128-bit prefix block hashes and contiguous int32 token arrays on CPU planner threads (both `plan()`
    and `follow_up()`) so the GPU thread performs ~6 us verified Patricia lookups. Uses incremental O(N * blocks)
    deduplicated packed-token tracking (`PackedTokenTracker`) to pack shared-rubric bursts into one round when the
    engine runs tree-deduplicated rounds (or falls back cleanly to raw-token capping otherwise).
    """

    @staticmethod
    def _attach_radix_meta(plan):

        prefix = getattr(plan, "prefix", None)
        if prefix:
            arr = np.asarray(prefix, dtype=np.int32)
            media_keys = getattr(plan, "media_keys", None)
            plan._radix_tokens = arr
            plan._radix_hashes = precompute_prefix_hashes(arr, media_keys=media_keys)
        return plan

    def plan(self, request, **options) -> cf.Future:
        self._planned(1)
        fut = self._planners.submit(lambda: self._attach_radix_meta(self._format().plan(request, **options)))
        fut.add_done_callback(lambda f: (f.cancelled() or f.exception() is not None) and self._planned(-1))
        return fut

    def follow_up(self, request, plan, branches, **options) -> cf.Future:
        def run():
            nxt = self._format().follow_up(request, plan, branches, **options)
            if nxt is not None:
                self._attach_radix_meta(nxt)
                self._planned(1)
            return nxt

        return self._planners.submit(run)

    def _capture_more(self, graphs) -> None:
        """The prefix-tree graphs up to a round's size: the engine captures them up to its capture limit, and a round
        that shares a trunk can reach `max_round_tokens` (as the flat graphs above), so the first burst that needs a
        larger one does not wait for its capture."""
        if self.ordered and graphs is not None and hasattr(graphs, "capture_tree") and self._can_dedup_round():
            graphs.capture_tree(max_tokens=self.max_round_tokens)

    def _can_dedup_round(self) -> bool:
        eng = getattr(self, "engine", None)
        if eng is None:
            return True
        if not getattr(eng, "experimental_prefix_tree", False):
            return False
        # Pack by deduplicated tree tokens only when the engine actually executes single-pass forward_tree!
        if hasattr(eng, "_supports_tree_forward"):
            return bool(eng._supports_tree_forward)
        return hasattr(getattr(eng, "backbone", None), "forward_tree")

    def _cached_start(self, item: _Item) -> int:
        raw = getattr(item.plan, "tokens", 0)
        return max(0, raw - item.cost)

    def _adds(self, tracker, item: _Item, dedup: bool, keep: bool = True) -> int:
        """Count new compute separately from cached attention context."""
        engine = getattr(self, "engine", None)
        pooled = getattr(engine, "runtime_pool", None) is not None or getattr(engine, "state_pool", None) is not None
        if not dedup:
            return item.cost if pooled else item.plan.tokens
        st = self._cached_start(item)
        if pooled and st and (st == len(item.plan.prefix) or st % tracker.page_size):
            return item.cost  # excluded from tree execution
        add = tracker.added_tokens(item.plan, cached_start=st)
        if keep:
            tracker.add(item.plan, cached_start=st)
        return add if pooled else st + add

    def _take_ordered(self, wait: bool) -> list[_Item]:
        self._refresh_window(wait)
        dedup = self._can_dedup_round()

        def waiting_tokens() -> int:
            tr = PackedTokenTracker()
            return sum(self._adds(tr, it, dedup) for it in self._waiting)

        start = time.perf_counter()
        while waiting_tokens() < self.max_round_tokens:
            self._pull(0)
            waited = time.perf_counter() - start
            limit = max(self.window, self.gather if self._planning > 0 else 0.0)
            if waited >= limit:
                break
            self._pull(min(limit - waited, 0.0005))
        self._order_window()

        tracker = PackedTokenTracker()
        # The engine rechecks current matches and workspace index bytes in
        # _admit. Logical context length does not measure physical KV demand.
        n = tokens = cost = 0
        for it in self._waiting:
            add = self._adds(tracker, it, dedup, keep=False)
            if n and (tokens + add > self.max_round_tokens or it.cost > 2 * max(1, cost)):
                break
            self._adds(tracker, it, dedup)
            n += 1
            tokens += add
            cost += it.cost
        if dedup and n > 1:
            n = self._fit(n)
        items, self._waiting = self._waiting[:n], self._waiting[n:]
        return items

    def _fit(self, n: int) -> int:
        """The most of the first `n` waiting requests whose tree the engine runs within `max_round_tokens`: the
        tracker counts every shared block once, the engine's plan shares two levels of starts (a start shared at a
        third level runs once per request), so the round is cut where the engine's own plan fits (a round that fits
        whatever the tree shares builds none)."""
        size = getattr(getattr(self, "engine", None), "tree_tokens", None)
        if size is None:
            return n

        def fits(k: int) -> bool:
            head = self._waiting[:k]
            try:
                return size([it.plan for it in head], [self._cached_start(it) for it in head],
                            cap=self.max_round_tokens) <= self.max_round_tokens
            except ValueError:   # a plan the planner refuses: the engine runs it another way, the tracker's cut holds
                return True

        if fits(n):
            return n
        lo, hi = 1, n   # one request runs alone whatever its size
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if fits(mid) else (lo, mid)
        return lo

# SPDX-License-Identifier: Apache-2.0
