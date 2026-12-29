"""ID namespace owned and locked by HybridMemoryManager."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import islice

from .budget import PoolSpec


class ResourceState(str, Enum):
    FREE = "free"
    WRITABLE = "writable"
    SEALED = "sealed"
    CACHED_IDLE = "cached_idle"
    RETIRING = "retiring"


@dataclass(slots=True)
class Resource:
    active: int = 1
    cached: int = 0
    pending: int = 0
    sealed: bool = False

    @property
    def state(self):
        if self.active == 1 and not (self.sealed or self.cached or self.pending):
            return ResourceState.WRITABLE
        if self.active or (self.cached and self.pending):
            return ResourceState.SEALED
        if self.pending:
            return ResourceState.RETIRING
        return ResourceState.CACHED_IDLE


class IdAllocator:
    def __init__(self, spec: PoolSpec, first: int):
        self.spec = spec
        self.first = self.next_id = first
        self.recycled: set[int] = set()
        self.resources: dict[int, Resource] = {}
        # Count a physical ID once, even when many readers or fences hold it.
        # Idle cache references alone never prevent reclamation.
        self.busy: set[int] = set()
        self.busy_version = 0

    @property
    def free(self):
        return self.spec.capacity - len(self.resources)

    def state(self, i: int):
        if type(i) is not int or not self.first <= i < self.first + self.spec.capacity:
            raise ValueError("invalid physical ID")
        return self.resources[i].state if i in self.resources else ResourceState.FREE

    def plan(self, count: int) -> tuple[int, ...]:
        if count > self.free:
            raise RuntimeError("reservation exceeded preflight capacity")
        reused = tuple(islice(self.recycled, count))
        stop = self.next_id + count - len(reused)
        return reused + tuple(range(self.next_id, stop))

    def claim(self, ids):
        self.resources.update({i: Resource() for i in ids})
        self.recycled.difference_update(ids)
        if ids:
            self.busy.update(ids)
            self.busy_version += 1
            self.next_id = max(self.next_id, ids[-1] + 1)

    def undo(self, ids, previous_next):
        self.next_id = previous_next
        self.busy.difference_update(ids)
        self.busy_version += 1
        for i in ids:
            self.resources.pop(i, None)
            if i < previous_next:
                self.recycled.add(i)

    def adjust(self, ids, *, active=0, cached=0, pending=0, seal=False):
        if not ids:
            return
        before = len(self.busy)
        delta = active + pending
        for i in ids:
            resource = self.resources[i]
            resource.active += active
            resource.cached += cached
            resource.pending += pending
            resource.sealed |= seal
            if delta > 0 and resource.active + resource.pending == delta:
                self.busy.add(i)
            elif delta < 0 and not (resource.active or resource.pending):
                self.busy.remove(i)
            if not (resource.active or resource.cached or resource.pending):
                del self.resources[i]
                self.recycled.add(i)
        # All IDs get the same delta, so membership can only change in one
        # direction. Moving active references to pending leaves it unchanged.
        if len(self.busy) != before:
            self.busy_version += 1

    def restore(self, ids):
        """Undo a provisional eviction. Cached IDs always remain sealed."""
        for i in ids:
            self.recycled.discard(i)
            if i not in self.resources:
                self.resources[i] = Resource(active=0, sealed=True)
            self.resources[i].cached += 1

    def check(self):
        assert self.first <= self.next_id <= self.first + self.spec.capacity
        assert len(self.recycled) + len(self.resources) == self.next_id - self.first
        assert self.recycled.isdisjoint(self.resources)
        assert self.busy == {i for i, r in self.resources.items() if r.active or r.pending}
        assert all(self.first <= i < self.next_id for i in self.recycled)
        for i, r in self.resources.items():
            assert self.first <= i < self.next_id
            assert min(r.active, r.pending, r.cached) >= 0
            assert r.active + r.pending + r.cached > 0
            assert r.sealed or (r.cached == 0 and r.active + r.pending == 1)
