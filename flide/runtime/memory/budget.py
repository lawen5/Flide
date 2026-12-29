"""Fixed physical layouts for a single device. All sizes are bytes."""
from __future__ import annotations

from dataclasses import dataclass


class WorkspaceCapacityError(RuntimeError):
    """A shared workspace cannot fit this forward."""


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
    # Attention-only graphs need a separate contiguous row space per attention kind.
    page_groups: tuple[tuple[str, PoolSpec], ...] = ()
    # Fixed workspace tail, independent of the ID-addressable pools.
    accumulator_bytes: int = 0
    # Packed tokens covered by the transient allocation probe on every rank.
    profiled_tokens: int | None = None
    # Fixed subregions of workspace_blocks. Neither is an extra allocation.
    input_tokens: int = 0
    index_bytes: int = 0

    def __post_init__(self):
        if type(self.total_bytes) is not int or self.total_bytes < 0:
            raise ValueError("total_bytes must be a nonnegative integer")
        if type(self.accumulator_bytes) is not int or self.accumulator_bytes < 0:
            raise ValueError("accumulator_bytes must be a nonnegative integer")
        _count(self.input_tokens)
        if type(self.index_bytes) is not int or self.index_bytes < 0 or self.index_bytes % 8:
            raise ValueError("index_bytes must be a nonnegative multiple of eight")
        if self.input_tokens or self.index_bytes:
            from ...backbones.pack import PACKED_INPUT_BYTES
            workspace = self.workspace_blocks
            if self.input_tokens * PACKED_INPUT_BYTES + self.index_bytes > workspace.capacity * workspace.unit_bytes:
                raise ValueError("packed inputs and indices exceed the workspace")
        if len(dict(self.page_groups)) != len(self.page_groups):
            raise ValueError("duplicate KV page group")
        if self.planned_bytes > self.total_bytes:
            raise ValueError(f"layout needs {self.planned_bytes} bytes, budget is {self.total_bytes}")

    @property
    def pools(self):
        return self.kv_pages, self.state_slots, self.workspace_blocks

    @property
    def planned_bytes(self):
        dump = self.kv_pages.unit_bytes if self.kv_pages.capacity else 0
        dump += sum((p.capacity + 1) * p.unit_bytes for _, p in self.page_groups)
        return dump + self.accumulator_bytes + sum(p.capacity * p.unit_bytes for p in self.pools)

    @classmethod
    def for_qwen35(cls, backbone, total_bytes: int, *, state_slots: int,
                   workspace_blocks: int = 0, block_bytes: int = 0):
        """Compatibility for callers of the original separate-pool budget API."""
        return cls.for_spec(backbone.memory_spec(), total_bytes, state_slots=state_slots,
                            workspace_blocks=workspace_blocks, block_bytes=block_bytes)

    @classmethod
    def for_spec(cls, spec, total_bytes: int, *, state_slots: int,
                 workspace_blocks: int = 0, block_bytes: int = 0):
        """Budget recurrent checkpoints first, then fit KV pages and a dump page."""
        from ...states import PAGE

        slot_bytes, row_bytes = spec.slot_bytes, spec.row_bytes
        states = PoolSpec(state_slots, slot_bytes)
        workspace = PoolSpec(workspace_blocks, block_bytes)
        remaining = total_bytes - state_slots * slot_bytes - workspace_blocks * block_bytes
        page_bytes = PAGE * row_bytes
        pages = max(0, remaining // page_bytes - 1) if page_bytes else 0
        return cls(total_bytes, PoolSpec(pages, page_bytes), states, workspace)
