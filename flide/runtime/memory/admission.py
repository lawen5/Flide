"""Online execution plans and their short-lived physical reservations."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .budget import WorkspaceCapacityError
from .attention_metadata import PackedMaps
from .lease import Lease
from .checkpoint import PrefixCheckpoint

if TYPE_CHECKING:
    from ...formats.base import Plan
    from ..radix_arena import RadixNode


@dataclass(frozen=True, slots=True)
class ChunkLayout:
    chunk_size: int
    last: int
    tail_budget: int
    workspace_tokens: int
    private_blocks: int
    index_bytes: int = 0
    workspace_levels: int = 1
    tail_ranges: tuple[range, ...] = ()


@dataclass(frozen=True, slots=True)
class PackedLayout:
    """Capacity for a request or a grouped batch, including any planned writes."""
    tokens: int
    levels: int
    maps: PackedMaps
    limit: int


class PackedPlanner:
    """Reuse admitted capacities across sorting, splitting and optional saves."""

    def __init__(self, workspace, requests=()):
        self.workspace = workspace
        self.limits = {}
        for request in requests:
            for layout in (request.packed, request.cumulative):
                if layout is not None:
                    self.limits[layout.maps, layout.levels] = layout.limit

    def layout(self, tokens, levels, maps):
        key = maps, levels
        if key not in self.limits:
            self.limits[key] = maps.limit(self.workspace, levels)
        return PackedLayout(tokens, levels, maps, self.limits[key])


@dataclass(frozen=True, slots=True)
class RequestPlan:
    plan: Plan
    mark: PrefixCheckpoint | None = None
    chunk: ChunkLayout | None = None
    packed: PackedLayout | None = None
    cumulative: PackedLayout | None = None
    kv_node: RadixNode | None = None
    stream_blocks: int = 0

    @property
    def pooled_text(self):
        return self.plan.stream is None and (self.chunk is not None or self.packed is not None)


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    count: int  # Original queue entries, before merging identical prefixes.
    requests: tuple[RequestPlan, ...]
    merged: tuple | None = None


@dataclass(slots=True)
class ReservedRequest:
    request: RequestPlan
    writer: Lease | None = None
    match: tuple | None = None


@dataclass(frozen=True, slots=True)
class RoundInputs:
    requests: list[ReservedRequest]
    reads: dict[PrefixCheckpoint, Lease]
    merged: tuple | None = None

    def select(self, indices):
        return RoundInputs([self.requests[i] for i in indices], self.reads)


class RoundReservation(ExitStack):
    """Own readers and private histories until submission."""

    def __init__(self, plan, manager):
        super().__init__()
        self.plan = plan
        self._manager = manager
        self._aborted = False
        self.requests = [ReservedRequest(req) for req in plan.requests]
        self.reads = {}

    def pin_grouped(self, cache):
        handles = {}
        self.callback(self._release_grouped, cache, handles)
        for request in self.plan.requests:
            node = request.kv_node
            if node is not None and node.node_id not in handles:
                handle = cache.pin_grouped(node)
                if handle is None:
                    return False
                handles[node.node_id] = handle
        return True

    def _release_grouped(self, cache, handles):
        if handles:
            event = None if self._aborted else self._manager._fence(None)
            for handle in handles.values():
                cache.unpin_on_event(handle, event)

    def retain(self, lease):
        if lease is not None:
            self.callback(self._release, lease)
        return lease

    def _release(self, lease):
        if self._aborted:
            self._manager._rollback_unsubmitted(lease)
        else:
            lease.release()

    def _abort(self):
        self._aborted = True
        self.close()

    @property
    def inputs(self):
        return RoundInputs(self.requests, self.reads, self.plan.merged)


def wait_for_capacity(manager, *, retiring_only=False):
    """Scheduler backpressure. Sleep without the allocator lock, never on a specific stream.

    Online admission rechecks cancellation between waits. Synchronous chunk
    prefill may only wait for work already submitted, never its own live lease.
    """
    with manager._released:
        if not (manager._pending or manager._publishing):
            if retiring_only or not manager.busy_count():
                return False
            manager._released.wait(timeout=0.01)
            return True

        # CUDA events do not signal a Python condition. Probe all streams,
        # backing off between probes. Releases and result collection wake us
        # immediately. Bound the loop so cancellation is checked regularly.
        publishing = len(manager._publishing)
        for delay in (0.00025, 0.0005, 0.001, 0.002, 0.004):
            if manager.collect() or len(manager._publishing) < publishing:
                return True
            if manager._released.wait(timeout=delay):
                break
        manager.collect()
        return True


class RoundCapacity:
    """Reserve projected costs only. The GPU submission thread owns admission and launch."""

    def __init__(self, pool):
        self.pool = pool
        self.manager = pool.manager
        self.manager.collect()
        self._version = -1
        self._marks = set()
        self._pins = set()
        self.private = 0

    def add(self, mark, private):
        pinned = len(mark.blocks) if mark is not None else 0
        if pinned + private > self.pool.blocks:
            raise WorkspaceCapacityError(
                f"request needs {pinned} pinned and {private} private "
                f"blocks, pool limit {self.pool.blocks}")
        self.private += private
        if not self.private:
            # A read-only round already fits. Price its pins lazily if a
            # later request needs a private chunk history.
            if mark is not None:
                self._marks.add(mark)
            return True
        with self.manager._lock:
            blocks = self.manager._pools[1]
            # Concurrent retirement can make a previously busy prefix evictable.
            # Refresh only this round's pins when membership changed.
            if self._version != blocks.busy_version:
                self._version = blocks.busy_version
                self._pins = {i for m in self._marks for i in m.blocks if i not in blocks.busy}
            if mark is not None and mark not in self._marks:
                self._marks.add(mark)
                self._pins.update(i for i in mark.blocks if i not in blocks.busy)
            return len(blocks.busy) + len(self._pins) + self.private <= self.pool.blocks
