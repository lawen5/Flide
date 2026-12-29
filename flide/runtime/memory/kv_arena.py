"""Grouped, contiguous KV views for attention-only session graphs."""
from __future__ import annotations

import math

from .allocator import IdAllocator
from .budget import PoolSpec, WorkspaceCapacityError
from .spec import MemorySpec


PAGE = 64   # rows a KVArena hands out at a time


class KVArena:
    """Preallocated attention KV storage grouped by layer kind (full or sliding).
    One row holds one position's keys and values across all layers of its kind.
    Entries keep row indices for in-place graph reads and writes. Each group
    reserves one extra page for padding writes."""

    @classmethod
    def from_spec(cls, spec: MemorySpec, nbytes: int, device):
        layers, shares = spec.page_groups()
        # Graph capture uses zero usable pages and still needs the padding rows.
        padding = PAGE * spec.row_bytes
        if 0 < nbytes < padding:
            raise WorkspaceCapacityError(f"KV padding needs {padding} bytes, budget is {nbytes}")
        return cls(layers, max(0, nbytes - padding), device, spec.dtype, shares)

    @classmethod
    def from_manager(cls, spec, manager):
        layers, shares = spec.page_groups()
        return cls(layers, 0, manager.device, spec.dtype, shares, groups=manager.page_groups)

    def __init__(self, layers: dict, nbytes: int, device, dtype, shares: dict, *, groups=None):
        """Low-level constructor. nbytes is usable space before padding pages."""
        import torch

        self.device = torch.device(device)
        self.kind = {i: k for i, (k, _, _) in layers.items()}
        elem = dtype.itemsize
        self.row_bytes: dict[str, int] = {}
        for k, ks, vs in layers.values():
            self.row_bytes[k] = self.row_bytes.get(k, 0) + (math.prod(ks) + math.prod(vs)) * elem
        self.pages = {k: max(0, int(nbytes * shares.get(k, 0.0)) // (b * PAGE)) for k, b in self.row_bytes.items()}
        if groups is not None:
            if groups.keys() != self.row_bytes.keys() or any(
                    groups[k].spec.unit_bytes != PAGE * b for k, b in self.row_bytes.items()):
                raise ValueError("KV page groups differ from the model layout")
            self.pages = {k: g.spec.capacity for k, g in groups.items()}
        self.capacity = sum(n * PAGE * self.row_bytes[k] for k, n in self.pages.items())
        size = self.capacity + PAGE * sum(self.row_bytes.values())
        self.storage = torch.zeros(size // elem, device=self.device, dtype=dtype)
        self.K, self.V = {}, {}
        offset = 0
        for i, (k, ks, vs) in layers.items():
            n = (self.pages[k] + 1) * PAGE
            for target, shape in ((self.K, ks), (self.V, vs)):
                end = offset + n * math.prod(shape)
                target[i] = self.storage[offset:end].view(n, *shape)
                offset = end
        self._groups = groups if groups is not None else {k: IdAllocator(PoolSpec(n, PAGE * self.row_bytes[k]), 0)
                        for k, n in self.pages.items()}

    @property
    def free_pages(self):
        """Compatibility snapshot. Allocation itself needs no list of all free IDs."""
        return {k: list(reversed(g.plan(g.free))) for k, g in self._groups.items()}

    def stats(self):
        return dict(allocated_bytes=self.storage.nbytes, usable_bytes=self.capacity,
                    groups={k: dict(pages=self.pages[k], free_pages=g.free, page_bytes=g.spec.unit_bytes)
                            for k, g in self._groups.items()})

    def dump(self, kind: str) -> int:
        """The first row of the pool's padding page."""
        return self.pages[kind] * PAGE

    def fits(self, need: dict):
        """Check absolute capacity before evicting any useful cached prefix."""
        return all(0 <= n <= self.pages.get(k, 0) * PAGE for k, n in need.items())

    def alloc(self, need: dict):
        """Rows for `need` (kind -> count) in position order, or None when a pool has too few free pages."""
        import numpy as np

        if not self.fits(need):
            return None
        want = {k: -(-n // PAGE) for k, n in need.items() if k in self._groups}
        if any(p > self._groups[k].free for k, p in want.items()):
            return None
        # SessionCache serializes updates. Build every group's rows before
        # claiming any ID so a failed allocation leaves all groups unchanged.
        ids = {k: self._groups[k].plan(p) for k, p in want.items()}
        out = {}
        for k, n in need.items():
            pages = np.asarray(ids.get(k, ()), dtype=np.int64)
            out[k] = (pages[:, None] * PAGE + np.arange(PAGE)).reshape(-1)[:n]
        for k, pages in ids.items():
            self._groups[k].claim(pages)
        return out

    def free(self, rows: dict) -> None:
        for k, r in rows.items():
            if len(r):
                self._groups[k].adjust((r[::PAGE] // PAGE).tolist(), active=-1)
