"""Checkpoint ownership and atomic publication for the unified pool."""
from __future__ import annotations

from .allocator import ResourceState
from .lease import ResourceIDs
from .prefix import ManagedPrefix


class PrefixCheckpoint(ManagedPrefix):
    """Opaque cache payload. Owns a complete lease for one checkpoint."""

    def __init__(self, pool, position, writer, blocks):
        self.pool = pool
        self.position = position
        self._writer = writer
        self.blocks = blocks
        self.shared_blocks = 0

    @property
    def _slot(self):
        return self.blocks[0]

    @property
    def arena_bytes(self):
        return len(self.blocks) * self.pool.block_bytes

    def idle(self):
        return self.pool.manager.state("state_slots", self._slot) == ResourceState.CACHED_IDLE

    def inherit_kv(self, source):
        """Share whole KV pages after the private writes have been sealed."""
        manager = self.pool.manager
        start = len(self.pool.layers)
        stop = start + self.shared_blocks
        with manager._lock:
            private = self.blocks[:start] + self.blocks[stop:]
            if (self.shared_blocks <= 0 or stop > len(self.blocks)
                    or len(self.blocks) != self.pool.required(self.position)
                    or manager.ids(self._writer) != ResourceIDs(state_slots=private)):
                raise ValueError("invalid shared KV ownership")
            manager.share_into(self._writer, source, start, self.blocks[start:stop])

    def validate_binding(self, manager, lease, ids):
        if (self.pool.manager is not manager or self._writer is not lease
                or ids != ResourceIDs(state_slots=self.blocks)):
            raise ValueError("invalid state checkpoint owner")

    def update_cache_refs(self, *, removing):
        duplicate = self.pool.duplicate_bytes(self, removing=removing)
        self.pool.cache.shared_kv_bytes += -duplicate if removing else duplicate

    def commit(self):
        if self._writer is None or not self.pool.manager.publish(self, self._writer):
            raise RuntimeError("invalid checkpoint publication")
        self._writer = None

    def discard(self):
        self.pool.manager.discard(self)


class StreamCheckpoint(PrefixCheckpoint):
    """A private live stream has no entry or shared-byte credit in the prefix tree."""

    def update_cache_refs(self, *, removing):
        pass


def commit_marks(states):
    """Publish an insertion as a unit, before exposing any of its marks in the prefix index."""
    marks = [m for m in states if isinstance(m, PrefixCheckpoint)]
    if not marks:
        return
    pool = marks[0].pool
    with pool.manager._lock:
        if any(m.pool is not pool or m._writer is None for m in marks):
            raise RuntimeError("expected unpublished checkpoints from one pool")
        try:
            for mark in marks:
                mark.commit()
        except BaseException:
            # Include the failing key in case publication raised after acquiring its cache ref.
            # The caller's ExitStack owns the writers until the insertion finishes.
            for mark in marks:
                mark.discard()
            raise
        pool.saved += len(marks)
        pool.saved_tokens += sum(mark.position for mark in marks)
