"""Fixed physical layouts for a single device. All sizes are bytes."""
from __future__ import annotations

from dataclasses import dataclass


def _count(n: int) -> None:
    if type(n) is not int or not 0 <= n <= 2**31 - 1:
        raise ValueError("resource counts must be nonnegative signed int32 values")


@dataclass(frozen=True)
class Demand:
    kv_pages: int = 0
    state_slots: int = 0
    workspace_blocks: int = 0

    def __post_init__(self):
        for n in self.counts:
            _count(n)

    @property
    def counts(self):
        return self.kv_pages, self.state_slots, self.workspace_blocks


@dataclass(frozen=True)
class PoolSpec:
    capacity: int
    unit_bytes: int

    def __post_init__(self):
        _count(self.capacity)
        if type(self.unit_bytes) is not int or self.unit_bytes < 0 or (self.capacity and not self.unit_bytes):
            raise ValueError("a nonempty pool needs a positive integer unit size")


@dataclass(frozen=True)
class MemoryBudget:
    """Usable capacities. A nonempty KV pool additionally pays for dump page zero."""
    total_bytes: int
    kv_pages: PoolSpec = PoolSpec(0, 0)
    state_slots: PoolSpec = PoolSpec(0, 0)
    workspace_blocks: PoolSpec = PoolSpec(0, 0)

    def __post_init__(self):
        if type(self.total_bytes) is not int or self.total_bytes < 0:
            raise ValueError("total_bytes must be a nonnegative integer")
        if self.planned_bytes > self.total_bytes:
            raise ValueError(f"layout needs {self.planned_bytes} bytes, budget is {self.total_bytes}")

    @property
    def pools(self):
        return self.kv_pages, self.state_slots, self.workspace_blocks

    @property
    def planned_bytes(self):
        dump = self.kv_pages.unit_bytes if self.kv_pages.capacity else 0
        return dump + sum(p.capacity * p.unit_bytes for p in self.pools)

    @classmethod
    def for_qwen35(cls, backbone, total_bytes: int, *, state_slots: int,
                   workspace_blocks: int = 0, block_bytes: int = 0):
        """Budget FP32 GDN and native conv checkpoints first, then fit 64-token KV pages."""
        from ...states import PAGE

        elem = backbone.dtype.itemsize
        slot_bytes = row_bytes = 0
        for i, layer in enumerate(backbone.layers):
            if backbone.layer_types[i] == "linear_attention":
                m = layer.linear_attn
                slot_bytes += 4 * m.num_v_heads * m.head_k_dim * m.head_v_dim
                slot_bytes += elem * (2 * m.key_dim + m.value_dim) * m.conv1d.weight.shape[-1]
            else:
                row_bytes += 2 * elem * backbone._w[i]["heads"][1] * layer.self_attn.head_dim
        states = PoolSpec(state_slots, slot_bytes)
        workspace = PoolSpec(workspace_blocks, block_bytes)
        remaining = total_bytes - state_slots * slot_bytes - workspace_blocks * block_bytes
        page_bytes = PAGE * row_bytes
        pages = max(0, remaining // page_bytes - 1) if page_bytes else 0
        return cls(total_bytes, PoolSpec(pages, page_bytes), states, workspace)
