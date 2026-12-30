"""Device-independent cache shapes supplied by a loaded backbone."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .block_pool import BlockIO


@dataclass(frozen=True, slots=True)
class AttentionSpec:
    """One stored layer. Layers sharing another layer's KV omit their own entry."""
    layer: int
    shape: tuple[int, int]  # heads, head dimension, for each of K and V
    window: int | None = None

    @property
    def group(self):
        return "full" if self.window is None else "sliding"

    @property
    def elements(self):
        return 2 * math.prod(self.shape)


@dataclass(frozen=True, slots=True)
class RecurrentSpec:
    """A recurrent matrix and its native-precision convolution history share one block."""
    layer: int
    state: tuple[int, ...]
    conv: tuple[int, int]


@dataclass(frozen=True, slots=True)
class MemorySpec:
    """Layout only. No model or live device tensors are retained.

    Each workspace tuple gives bytes per input token, prefix level and dense
    context token for one operation. Sequential operations reuse the same bytes.
    """
    dtype: torch.dtype
    attention: tuple[AttentionSpec, ...]
    recurrent: tuple[RecurrentSpec, ...] = ()
    workspace: tuple[tuple[int, int, int], ...] = ()
    max_levels: int | None = None
    mark_dtype: str = "fp32"
    io_type: type[BlockIO] | None = None
    packed_inputs: bool = False  # workspace rows include the packed input columns
    min_levels: int = 1  # recurrent slots for one cold request, before additional branches

    def __post_init__(self):
        if self.min_levels < 1 or (self.max_levels is not None and self.min_levels > self.max_levels):
            raise ValueError("invalid minimum recurrent workspace levels")
        if self.mark_dtype not in ("fp32", "bf16"):
            raise ValueError("expected resolved fp32 or bf16 state precision")
        layers = self.attention + self.recurrent
        if len({s.layer for s in layers}) != len(layers):
            raise ValueError("duplicate cache layer")
        if any(d <= 0 for s in self.attention for d in s.shape) or any(
                d <= 0 for s in self.recurrent for d in s.state + s.conv):
            raise ValueError("cache dimensions must be positive")
        windows = {s.window for s in self.attention if s.window is not None}
        if len(windows) > 1 or any(w < 0 for w in windows):
            raise ValueError("expected a single nonnegative sliding window")
        if self.workspace and (not any(r for r, _, _ in self.workspace)
                               or any(min(term) < 0 for term in self.workspace)):
            raise ValueError("invalid workspace dimensions")

    @property
    def paged(self):
        """Native per-group row indices for a KV-only session store."""
        return bool(self.attention) and not self.recurrent and self.io_type is None

    @classmethod
    def grouped(cls, dtype, attention, token_bytes):
        """Packed attention stages a contiguous prefix alongside its live projections."""
        attention = tuple(attention)
        widths = cls.context_widths(attention)
        return cls(dtype, attention, workspace=((token_bytes, 0, sum(widths.values()) * dtype.itemsize),),
                   packed_inputs=True)

    @staticmethod
    def context_widths(attention):
        # A shared Gemma layer can still read the last full KV while a
        # sliding layer is running. Each kind needs its own reusable buffer.
        widths = {}
        for layer in attention:
            widths[layer.group] = max(widths.get(layer.group, 0), layer.elements)
        return widths

    @property
    def row_bytes(self):
        return sum(s.elements for s in self.attention) * self.dtype.itemsize

    def state_bytes(self, s):
        return math.prod(s.state) * (2 if self.mark_dtype == "bf16" else 4), math.prod(s.conv) * self.dtype.itemsize

    @property
    def slot_bytes(self):
        return sum(sum(self.state_bytes(s)) for s in self.recurrent)

    def block_layout(self):
        """Layer-contiguous KV planes and recurrent states share a physical block size."""
        if not self.row_bytes or any(s.window is not None for s in self.attention):
            raise ValueError("shared KV/state blocks require full attention")
        alignment = math.lcm(256, self.row_bytes)
        size = max((sum(self.state_bytes(s)) for s in self.recurrent), default=64 * self.row_bytes)
        block = math.ceil(size / alignment) * alignment
        return block, block // self.row_bytes

    @property
    def accumulator_bytes(self):
        """FP32 states carried across chunks when checkpoints are stored in BF16."""
        if self.mark_dtype != "bf16":
            return 0
        return sum(math.prod(s.state) * 4 for s in self.recurrent)

    def page_groups(self):
        """Plan contiguous KV arrays for backends with per-group row indices."""
        if self.recurrent or not self.attention:
            raise ValueError("paged KV storage requires attention-only cache specs")
        layers = {s.layer: (s.group, s.shape, s.shape) for s in self.attention}
        # At twice the sliding window both groups should fill together.
        weights = {}
        for s in self.attention:
            weight = 2 if s.window is None else int(s.window > 0)
            weights[s.group] = weights.get(s.group, 0) + weight * s.elements
        total = sum(weights.values())
        if not total:
            raise ValueError("no cacheable attention rows")
        return layers, {k: n / total for k, n in weights.items()}
