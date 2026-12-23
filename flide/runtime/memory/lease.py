"""An ID is an address. A live lease is the capability to use or share it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .manager import HybridMemoryManager


class ResourceIDs(NamedTuple):
    kv_pages: tuple[int, ...] = ()
    state_slots: tuple[int, ...] = ()
    workspace_blocks: tuple[int, ...] = ()


@dataclass(eq=False, frozen=True, slots=True)
class Lease:
    _manager: HybridMemoryManager

    @property
    def read_only(self) -> bool:
        """Whether this lease has no writable IDs left. Mixed leases require per-ID checks."""
        return self._manager.read_only(self)

    def is_writable(self, pool: str, physical_id: int) -> bool:
        return self._manager.is_writable(self, pool, physical_id)

    def write(self, selection: ResourceIDs | None = None):
        """Guard validation through write submission. Defaults to the whole lease."""
        return self._manager.write(self, selection)

    @property
    def ids(self) -> ResourceIDs:
        return self._manager.ids(self)

    def share(self, *, kv_pages=None, state_slots=None) -> Lease:
        """Retain a read-only selection, by physical ID. Never share scratch storage."""
        return self._manager.share(self, kv_pages, state_slots)

    def release(self, *, event=None) -> bool:
        """Drop ownership once. CUDA defaults to an event on the current device stream."""
        return self._manager.release(self, event=event)

    def __enter__(self):
        self._manager.ids(self)
        return self

    def __exit__(self, *exc):
        self.release()


@dataclass(frozen=True, slots=True)
class CopyReservation:
    """A pinned source and a fresh destination in matching order. No tensor copy is implied."""
    source: Lease
    destination: Lease

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.source.release()
        finally:
            self.destination.release()
