"""Saved backbone states: an entry of a prefix's states and keys (`Entry`), and the device store some backbones keep
saved keys and values in (`KVArena`, `ArenaRows`). The session cache (runtime/session.py), the backbones and the vLLM
hookup (integrations/vllm_kv.py) share them."""
from __future__ import annotations

from .runtime.memory.kv_arena import PAGE, KVArena  # noqa: F401 (public store interface)


def _bytes(x) -> int:
    if hasattr(x, "arena_bytes"):
        return x.arena_bytes
    if isinstance(x, dict):
        return sum(_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_bytes(v) for v in x)
    return x.numel() * x.element_size() if hasattr(x, "numel") else 0


class ArenaRows:
    """The rows of a KVArena an entry holds: per kind, row indices in the order of the positions they keep (a full
    layer's from position 0 to the save point, a sliding layer's the last `window` before it). Indexing by layer gives
    that layer's (K, V), as an entry's `kv` dict does."""

    borrowed = False

    def __init__(self, arena: KVArena, rows: dict):
        import torch

        self.arena = arena
        self.rows = rows
        self.dev = {k: torch.from_numpy(r).to(arena.device) for k, r in rows.items()}
        self.arena_bytes = sum(len(r) * arena.row_bytes[k] for k, r in rows.items())

    def covers_from_zero(self, saved: int) -> bool:
        """A truncated sliding window cannot reconstruct an earlier window."""
        return bool(self.rows) and all(len(self.rows.get(k, ())) == saved for k in self.arena.row_bytes)

    def prefix(self, length: int) -> ArenaRows:
        """Borrow the first rows of a complete history. The caller pins the owning entry."""
        return _PrefixRows(self, length)

    def __getitem__(self, layer: int):
        a = self.arena
        idx = self.dev[a.kind[layer]]
        return a.K[layer].index_select(0, idx), a.V[layer].index_select(0, idx)

    def read_into(self, layer: int, keys, values, end: int) -> None:
        """Gather the saved window directly into the end of a job's prefix."""
        import torch

        a = self.arena
        idx = self.dev[a.kind[layer]]
        start = end - idx.numel()
        torch.index_select(a.K[layer], 0, idx, out=keys[start:end])
        torch.index_select(a.V[layer], 0, idx, out=values[start:end])

    def write(self, layer: int, K, V) -> None:
        a = self.arena
        idx = self.dev[a.kind[layer]]
        a.K[layer].index_copy_(0, idx, K)
        a.V[layer].index_copy_(0, idx, V)

    def free(self) -> None:
        if self.rows:
            self.arena.free(self.rows)
            self.rows, self.dev = {}, {}


class _PrefixRows(ArenaRows):
    """Read-only views into an existing entry's host and device indices."""

    borrowed = True

    def __init__(self, owner, length):
        self.arena = owner.arena
        self._owner = owner
        self._rows = {k: ids[:length] for k, ids in owner.rows.items()}
        self._dev = {k: ids[:length] for k, ids in owner.dev.items()}
        self.arena_bytes = sum(len(r) * self.arena.row_bytes[k] for k, r in self._rows.items())

    @property
    def rows(self):
        return self._rows if self._owner is not None and self._owner.rows else {}

    @property
    def dev(self):
        return self._dev if self._owner is not None and self._owner.rows else {}

    def write(self, layer, K, V):
        raise RuntimeError("cannot overwrite a borrowed KV prefix")

    def free(self):
        self._owner = None
        self._rows, self._dev = {}, {}


class Views(dict):
    """Saved tensors by layer that are rows of a few blocks of one device allocation (the qwen3_5 session graphs save
    them so, with copies grouped by block): a dict as any entry's, its bytes counted once (`arena_bytes`, as the rows
    of a KVArena count theirs)."""

    def __init__(self, items, nbytes: int):
        super().__init__(items)
        self.arena_bytes = nbytes


class Entry:
    """A prefix and the backbone state at some of its positions: states[pos] holds what the backbone needs to
    continue from pos (for qwen3_5: "S" and "conv" per linear-attention layer); kv[layer] the full-attention keys
    and values of the whole prefix."""

    def __init__(self, tokens, states: dict, kv: dict):
        self.tokens = list(tokens)
        self.states = states
        self.kv = kv
        self.bytes = _bytes(states) + _bytes(kv)

# SPDX-License-Identifier: Apache-2.0
