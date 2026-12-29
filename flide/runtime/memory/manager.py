"""Per-device physical ID ownership, independent of tensor storage and the inference scheduler."""
from __future__ import annotations

import threading
from collections import Counter
from contextlib import contextmanager
from typing import Iterable

from .allocator import IdAllocator, ResourceState
from .budget import Demand, MemoryBudget
from .lease import CopyReservation, Lease, ResourceIDs
from .prefix import ManagedPrefix, PrefixPolicy, StandalonePolicy
from .metrics import snapshot


class HybridMemoryManager:
    """One lock covers admission, LRU ownership, event retirement and every reference change."""

    def __init__(self, budget: MemoryBudget, *, device="cpu", policy: PrefixPolicy | None = None):
        self.budget = budget
        self.device = str(device)
        if self.device.split(":")[0] == "cuda":
            import torch

            dev = torch.device(device)
            if dev.index is None:
                dev = torch.device("cuda", torch.cuda.current_device())
            self.device = str(dev)
        elif self.device != "cpu":
            raise ValueError("expected cpu or a CUDA device")
        self._lock = threading.RLock()
        self._released = threading.Condition(self._lock)
        self._writing: set[Lease] = set()
        self._write_events = {}
        self._pools = tuple(IdAllocator(spec, first) for spec, first in zip(budget.pools, (1, 0, 0)))
        self.page_groups = {k: IdAllocator(spec, 0) for k, spec in budget.page_groups}
        self._live: dict[Lease, ResourceIDs] = {}
        self._pending: list[tuple[object, ResourceIDs]] = []
        self._cache: dict[object, ResourceIDs] = {}
        self._publishing: dict[object, object] = {}
        self._policy = policy if policy is not None else StandalonePolicy(self._cache)
        self._counters = dict(reservations=0, rejected=0, rollbacks=0, evictions=0, hits=0, misses=0)

    def _fence(self, event):
        if event is None and self.device != "cpu":
            import torch

            return torch.cuda.current_stream(self.device).record_event()
        if event is not None:
            if not callable(getattr(event, "query", None)):
                raise TypeError("expected a recorded event with query()")
            if self.device != "cpu" and str(event.device) != self.device:
                raise ValueError("event must be recorded on the manager's device")
        return event

    def _adjust(self, ids, **changes):
        for pool, group in zip(self._pools, ids):
            pool.adjust(group, **changes)

    def _finish_publication(self, key):
        self._adjust(self._cache[key], pending=-1)
        del self._publishing[key]

    def _collect(self):
        # Query first so even a failed query leaves the entire queue intact.
        if not self._pending and not self._publishing:
            return 0
        done = [event.query() for event, _ in self._pending]
        published = [key for key, event in self._publishing.items() if event.query()]
        for key in published:
            self._finish_publication(key)
        for ready, (_, ids) in zip(done, self._pending):
            if ready:
                self._adjust(ids, pending=-1)
        self._pending = [item for item, ready in zip(self._pending, done) if not ready]
        retired = sum(done)
        if published or retired:
            self._released.notify_all()
        return retired

    def collect(self) -> int:
        """Poll once without synchronizing. Returns the number of retired leases."""
        with self._lock:
            return self._collect()

    def busy_count(self):
        """Current non-evictable block count, excluding idle cache references."""
        with self._lock:
            return len(self._pools[1].busy)

    def busy_blocks(self):
        """Diagnostic snapshot only. Admission uses the incremental count."""
        with self._lock:
            self._collect()
            return self._pools[1].busy.copy()

    def _victims(self, counts):
        """Preflight in LRU order. Only cache-exclusive IDs can relieve pressure."""
        need = [max(0, n - pool.free) for n, pool in zip(counts, self._pools)]
        if not any(need):
            return []
        if need[2] or any(n > pool.spec.capacity for n, pool in zip(counts, self._pools)):
            return None
        # A candidate can release only idle IDs. Shared pages count on the last binding.
        selected_refs = [Counter(), Counter()]
        victims = []
        seen = set()
        for key in self._policy.candidates(self._cache.keys()):
            if key in seen:
                raise ValueError("prefix policy returned a duplicate candidate")
            seen.add(key)
            if isinstance(key, ManagedPrefix) or key in self._publishing:
                continue
            ids = self._cache[key]
            if not any(need[j] and any(self._pools[j].state(i) == ResourceState.CACHED_IDLE
                                       for i in ids[j]) for j in range(2)):
                continue
            victims.append(key)
            for j in range(2):
                for i in ids[j]:
                    resource = self._pools[j].resources[i]
                    selected_refs[j][i] += 1
                    if (need[j] and resource.state == ResourceState.CACHED_IDLE
                            and selected_refs[j][i] == resource.cached):
                        need[j] -= 1
            if not any(need):
                return victims
        return None

    def reserve(self, demand: Demand) -> Lease | None:
        batch = self.reserve_batch((demand,))
        return None if batch is None else batch[0]

    def reserve_batch(self, demands: Iterable[Demand]) -> tuple[Lease, ...] | None:
        """All requests and pools commit together. Insufficient capacity returns None."""
        demands = tuple(demands)
        if not all(isinstance(d, Demand) for d in demands):
            raise TypeError("expected Demand objects")
        counts = tuple(sum(d.counts[j] for d in demands) for j in range(3))
        with self._lock:
            self._collect()
            victims = self._victims(counts)
            if victims is None:
                self._counters["rejected"] += 1
                return None
            leases = tuple(Lease(self) for _ in demands)
            acquired = []
            for key in victims:
                self._adjust(self._cache[key], cached=-1)
            try:
                # Plan once per pool and journal before the first mutation, then split by request.
                for pool, count in zip(self._pools, counts):
                    ids = pool.plan(count)
                    acquired.append((pool, ids, pool.next_id))
                    pool.claim(ids)
                offsets = [0, 0, 0]
                for lease, demand in zip(leases, demands):
                    groups = []
                    for j, count in enumerate(demand.counts):
                        start = offsets[j]
                        offsets[j] += count
                        groups.append(acquired[j][1][start:offsets[j]])
                    self._live[lease] = ResourceIDs(*groups)
            except BaseException:
                for lease in leases:
                    self._live.pop(lease, None)
                for pool, ids, previous_next in acquired:
                    pool.undo(ids, previous_next)
                for key in victims:
                    for pool, ids in zip(self._pools, self._cache[key]):
                        pool.restore(ids)
                self._counters["rollbacks"] += 1
                raise
            for key in victims:
                del self._cache[key]
            self._counters["evictions"] += len(victims)
            self._counters["reservations"] += len(leases)
            return leases

    @contextmanager
    def batch(self, demands: Iterable[Demand]):
        """Scope a whole request batch, including exceptions and synchronous or async cancellation."""
        leases = self.reserve_batch(demands)
        try:
            yield leases
        finally:
            if leases:
                for lease in leases:
                    lease.release()

    def _ids(self, lease):
        if lease not in self._live:
            raise ValueError("expired or foreign lease")
        # A guarded write can have been enqueued by a different thread or CUDA stream.
        event = self._write_events.get(lease)
        if event is not None:
            if event.query():
                del self._write_events[lease]
            else:
                import torch

                torch.cuda.current_stream(self.device).wait_event(event)
        return self._live[lease]

    def ids(self, lease: Lease) -> ResourceIDs:
        with self._lock:
            return self._ids(lease)

    def _available(self, lease):
        ids = self._ids(lease)
        if lease in self._writing:
            raise RuntimeError("write submission in progress")
        return ids

    @staticmethod
    def _validate(owned, selection):
        if not isinstance(selection, ResourceIDs):
            raise TypeError("expected ResourceIDs")
        for source, selected in zip(owned, selection):
            if selected is source:
                continue
            if (type(selected) is not tuple or any(type(i) is not int for i in selected)
                    or len(set(selected)) != len(selected) or not set(selected).issubset(source)):
                raise ValueError("expected distinct IDs owned by this lease")
        return selection

    def _selection(self, lease, pages, slots):
        pages = None if pages is None else tuple(pages)
        slots = None if slots is None else tuple(slots)
        owned = self._available(lease)
        return self._validate(owned, ResourceIDs(owned.kv_pages if pages is None else pages,
                                                 owned.state_slots if slots is None else slots))

    def state(self, pool: str, physical_id: int) -> ResourceState:
        with self._lock:
            return self._pools[ResourceIDs._fields.index(pool)].state(physical_id)

    def is_writable(self, lease: Lease, pool: str, physical_id: int) -> bool:
        with self._lock:
            j = ResourceIDs._fields.index(pool)
            return (lease in self._live and lease not in self._writing and type(physical_id) is int
                    and physical_id in self._live[lease][j]
                    and self._pools[j].state(physical_id) == ResourceState.WRITABLE)

    def read_only(self, lease):
        with self._lock:
            return all(pool.state(i) != ResourceState.WRITABLE
                       for pool, ids in zip(self._pools, self._ids(lease)) for i in ids)

    @contextmanager
    def write(self, lease: Lease, selection: ResourceIDs | None = None):
        with self._lock:
            owned = self._available(lease)
            ids = owned if selection is None else self._validate(owned, selection)
            if any(pool.state(i) != ResourceState.WRITABLE
                   for pool, group in zip(self._pools, ids) for i in group):
                raise PermissionError("write requires exclusively owned, unsealed IDs")
            self._writing.add(lease)
        try:
            yield ids
        finally:
            with self._lock:
                if self.device != "cpu":
                    self._write_events[lease] = self._fence(None)
                self._writing.remove(lease)

    def _reader(self, ids, source=None):
        lease = Lease(self)
        self._adjust(ids, active=1, seal=True)
        self._live[lease] = ids
        if source in self._write_events:
            self._write_events[lease] = self._write_events[source]
        return lease

    def share(self, lease: Lease, kv_pages=None, state_slots=None) -> Lease:
        with self._lock:
            return self._reader(self._selection(lease, kv_pages, state_slots), lease)

    def reserve_cow(self, lease: Lease, *, kv_pages=None, state_slots=None) -> CopyReservation | None:
        """Reserve private IDs and hold the selected source through the caller's copy or compute."""
        with self._lock:
            ids = self._selection(lease, kv_pages, state_slots)
            if not any(ids):
                raise ValueError("empty copy selection")
            destination = self.reserve(Demand(len(ids.kv_pages), len(ids.state_slots)))
            if destination is None:
                return None
            return CopyReservation(self._reader(ids, lease), destination)

    def _rollback_unsubmitted(self, lease: Lease):
        """Undo an acquisition that never left the allocator transaction.

        No kernel has seen these IDs. Producer fences on the original cached
        mark remain intact, and the failed round creates no new GPU work.
        """
        with self._lock:
            if lease in self._writing:
                raise RuntimeError("cannot roll back a submitted write")
            self._adjust(self._live.pop(lease), active=-1)
            self._write_events.pop(lease, None)
            self._released.notify_all()

    def release(self, lease: Lease, *, event=None) -> bool:
        with self._lock:
            if lease not in self._live:
                return False
            ids = self._available(lease)
            fence = self._fence(event)
            if fence is not None:
                self._pending.append((fence, ids))
            self._adjust(ids, active=-1, pending=int(fence is not None))
            self._write_events.pop(lease, None)
            del self._live[lease]
            self._released.notify_all()
            return True

    def share_into(self, destination: Lease, source: Lease, offset: int, shared: tuple[int, ...]):
        """Insert a sealed range from a live source into a private block lease."""
        with self._lock:
            private = self._available(destination)
            parent = self._available(source).state_slots
            slots = private.state_slots
            if (not shared or not 0 <= offset <= len(slots)
                    or parent[offset:offset + len(shared)] != shared
                    or not set(slots).isdisjoint(shared)):
                raise ValueError("invalid shared block range")
            combined = slots[:offset] + shared + slots[offset:]
            self._adjust(ResourceIDs(state_slots=shared), active=1, seal=True)
            self._live[destination] = private._replace(state_slots=combined)

    def publish(self, key, lease: Lease, *, event=None) -> bool:
        """Seal cached IDs permanently for this allocation. Scratch remains private."""
        with self._lock:
            ids = self._selection(lease, None, None)
            if not any(ids):
                raise ValueError("cannot cache an empty prefix")
            if isinstance(key, ManagedPrefix):
                key.validate_binding(self, lease, ids)
            else:
                self._policy.validate(key)
            if key in self._cache:
                return False
            fence = self._fence(event)
            if isinstance(key, ManagedPrefix):
                key.update_cache_refs(removing=False)
            if fence is not None:
                self._publishing[key] = fence
            self._cache[key] = ids
            self._adjust(ids, cached=1, pending=int(fence is not None), seal=True)
            return True

    def lookup(self, key) -> Lease | None:
        with self._lock:
            event = self._publishing.get(key)
            if isinstance(key, ManagedPrefix) and key in self._cache:
                # A later round may already be queued on another stream. The reader waits
                # on the producer event via _ids(), without synchronizing the CPU.
                reader = self._reader(self._cache[key])
                if event is not None:
                    self._write_events[reader] = event
                self._counters["hits"] += 1
                return reader
            if key not in self._cache or (event is not None and not event.query()):
                self._counters["misses"] += 1
                return None
            if event is not None:
                self._finish_publication(key)
            self._policy.touch(key)
            self._counters["hits"] += 1
            return self._reader(self._cache[key])

    def discard(self, key) -> bool:
        """Remove cache ownership. A producer still writing keeps its reference until completion."""
        with self._lock:
            if key not in self._cache:
                return False
            if isinstance(key, ManagedPrefix):
                key.update_cache_refs(removing=True)
            ids = self._cache.pop(key)
            event = self._publishing.pop(key, None)
            if event is not None:
                self._pending.append((event, ids))
            self._adjust(ids, cached=-1)
            return True

    def stats(self) -> dict:
        with self._lock:
            return snapshot(self)

    def check_invariants(self):
        """Expensive consistency check for tests and debugging."""
        with self._lock:
            for group in self.page_groups.values():
                group.check()
            assert self._writing.issubset(self._live)
            assert self._write_events.keys() <= self._live.keys()
            assert self._publishing.keys() <= self._cache.keys()
            pending = [ids for _, ids in self._pending] + [self._cache[k] for k in self._publishing]
            for j, pool in enumerate(self._pools):
                pool.check()
                owners = (("active", self._live.values()),
                          ("cached", self._cache.values()), ("pending", pending))
                for kind, groups in owners:
                    expected = Counter(i for ids in groups for i in ids[j])
                    assert expected == {i: getattr(r, kind) for i, r in pool.resources.items() if getattr(r, kind)}
