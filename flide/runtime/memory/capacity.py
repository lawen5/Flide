"""Startup capacity planning for model-declared GPU workspaces and cache groups."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .budget import MemoryBudget, PoolSpec, WorkspaceCapacityError
from .attention_metadata import chunk_map_bytes


@dataclass(frozen=True)
class DeviceProfile:
    free: int
    total: int
    transient_peak: int
    graph_reserved: int
    sample_tokens: int

    def available(self, keep=0.0):
        # free is measured AFTER weights, graphs and allocator cleanup. Do
        # not add inactive split segments or charge resident allocations twice.
        return max(0, self.free - self.transient_peak - int(self.total * keep))


@dataclass(frozen=True)
class Capacity:
    budget: MemoryBudget
    max_prefix: int
    max_forward: int
    max_levels: int


def rank_budget(profiles, manual, keep):
    """Identical shard layouts use the same physical IDs up to the smallest rank's limit."""
    limits = [p.available(0 if manual is not None else keep) for p in profiles]
    if manual is not None and manual > min(limits):
        raise WorkspaceCapacityError(
            f"--session-cache-gb requests {manual} bytes, only {min(limits)} bytes "
            f"available on rank {limits.index(min(limits))} after profiling")
    return manual if manual is not None else min(limits), limits


def plan_capacity(*, available, layout, block, rows, layers, state_slots, tokens,
                  chunk, model_limit, requested, minimum=None, accumulator_bytes=0, workspace_peak=0, indexed=False):
    """Plan separate scratch and history allocations within one upper bound. A non-None minimum enables persistent checkpoints.

    A prefix bound describes a cold text prefix with a short suffix. The
    scheduler checks actual suffix lengths and simultaneous readers separately.
    """
    from .workspace import layer_bytes, layer_token_limit

    def workspace(n, levels=1):
        return math.ceil(layer_bytes(layout, n, levels) / block)

    def history(n):
        return layers + math.ceil(n / rows)

    # A format may cap the sum of all branches above the model's per-path limit.
    if requested and model_limit:
        requested = min(requested, model_limit)
    # One request at a time owns the workspace across all of its chunks.
    # Charge its FP32 states once, before rounding history and scratch to blocks.
    if not chunk:
        accumulator_bytes = 0
    if accumulator_bytes > available:
        raise WorkspaceCapacityError(f"FP32 accumulator needs {accumulator_bytes} bytes, budget is {available}")
    count = (available - accumulator_bytes) // block
    levels = min(tokens, state_slots or tokens)
    # Use actual scratch high-water instead of assuming every input token
    # simultaneously owns a recurrent state. Keep the one-level bound for
    # shapes (e.g. a long uninterrupted prefix) not present in the probe.
    batch = max(workspace(tokens), math.ceil(workspace_peak / block))
    if chunk and indexed:
        length = min(count * rows, model_limit or count * rows, requested or count * rows)
        maps = chunk_map_bytes(length, rows, chunk)
        floor = math.ceil((layer_bytes(layout, chunk + 2, 1) + maps) / block)
    else:
        floor = workspace(chunk + 2 if chunk else max(2, requested or 0))
    required = 0 if minimum is None else history(max(1, minimum))
    if chunk:
        required = max(required, history(max(chunk + 1, (requested or 0) - 1)))
    if count < required + floor:
        raise WorkspaceCapacityError(
            f"pool has {count} blocks, needs at least {required} history and {floor} workspace blocks"
            + (f" for --prefill-chunk {chunk}" if chunk else ""))
    if minimum is None:
        # Reserve enough history for the requested/model length when possible.
        target = requested or model_limit
        desired = (history(target) if target else count) if chunk else 0
        scratch = min(max(batch, floor), max(floor, count - desired))
        data = min(count - scratch, desired)
    else:
        # Constrained budgets run smaller microbatches, never borrow cache
        # pages for an indivisible branch or silently reduce a fixed chunk.
        scratch = min(count - required, max(floor, min(batch, count // 2)))
        data = count - scratch
    forward = layer_token_limit(layout, scratch * block)
    # Actual concurrency can be smaller than the backbone's numerical limit.
    for row, state, _ in layout:
        if state:
            levels = min(levels, (scratch * block - 4096) // (row + state))
    if chunk:
        kv_blocks = data - layers
        prefix = kv_blocks * rows
        if prefix < chunk + 1:
            raise WorkspaceCapacityError(
                f"--prefill-chunk {chunk} cannot fit its history and workspace in {count} blocks")
    else:
        prefix = forward - 1
    if model_limit:
        prefix = min(prefix, model_limit - 1)
    if requested and requested > prefix + 1:
        raise WorkspaceCapacityError(
            f"--max-request-tokens {requested} exceeds the cold text capacity {prefix+1} tokens")
    budget = MemoryBudget(available, state_slots=PoolSpec(data, block),
                          workspace_blocks=PoolSpec(scratch, block), accumulator_bytes=accumulator_bytes)
    return Capacity(budget, prefix, forward, levels)


def plan_grouped(spec, available, minimum, *, tokens, model_limit, requested, workspace_peak):
    """Size a packed workspace, then grouped KV pages including each graph dump page.

    Workspace-only backbones have no page groups. Saving is optional at runtime,
    but an enabled cache must be able to retain at least one threshold prefix.
    """
    from .kv_arena import PAGE
    from .workspace import layer_bytes, layer_token_limit

    unit = 4096
    groups, required, shares = {}, {}, {}
    if minimum is not None:
        _, shares = spec.page_groups()
        for layer in spec.attention:
            size = layer.elements * spec.dtype.itemsize * PAGE
            groups[layer.group] = groups.get(layer.group, 0) + size
        window = next((s.window for s in spec.attention if s.window is not None), 0)
        required = {k: math.ceil((min(window, minimum) if k == "sliding" else max(1, minimum)) / PAGE)
                    for k in groups}
    reserve = sum((required[k] + 1) * size for k, size in groups.items())
    floor = min(requested, model_limit) if requested and model_limit else requested
    target = max(workspace_peak, layer_bytes(spec.workspace, max(tokens, floor or 0), 1))
    scratch = min((available - reserve) // unit, math.ceil(target / unit))
    forward = layer_token_limit(spec.workspace, scratch * unit)
    if forward < max(2, floor or 0) or scratch * unit < workspace_peak:
        raise WorkspaceCapacityError(
            f"pool budget {available} bytes cannot fit {reserve} KV bytes and "
            f"workspace for {max(2, floor or 0)} tokens")
    extra = available - reserve - scratch * unit
    pages = tuple((k, PoolSpec(required[k] + int(extra * shares[k]) // size, size))
                  for k, size in groups.items())
    budget = MemoryBudget(available, workspace_blocks=PoolSpec(scratch, unit), page_groups=pages)
    return Capacity(budget, min(forward, model_limit or forward) - 1, forward, tokens)


@torch.inference_mode()
def profile_batch(bb, spec, tokens, workspace_limit=None):
    """Grow scratch on one pass, then measure external allocations on a fresh batch."""
    from .workspace import LayerWorkspace

    from ...backbones.pack import PACKED_INPUT_BYTES, Job, pack
    from ...formats.base import Read
    dev = bb.device
    # Use a packed mix of short sequences to exercise the token budget
    # without an artificial quadratic attention pass over a single prompt.
    jobs = max(1, min(spec.max_levels or tokens, tokens // 2, (tokens + 1023) // 1024))
    ws = LayerWorkspace(dev, 0, layout=spec.workspace, profiling=True,
                        packed_inputs=spec.packed_inputs)
    if workspace_limit is not None:
        while jobs > 1 and ws.token_limit(workspace_limit, jobs) < tokens:
            jobs //= 2
    length, extra = divmod(tokens, jobs)

    def probe():
        batch = pack([Job([1] * (length + (i < extra) - 1), [[1]], [(Read(None),)])
                      for i in range(jobs)], dev, input_buffer=ws.input_buffer(tokens * PACKED_INPUT_BYTES))
        bb.forward(batch)

    previous = getattr(bb, "layer_workspace", None)
    bb.layer_workspace = ws
    try:
        probe()
        ws.lock_capacity()
        torch.cuda.synchronize(dev)
        baseline = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        probe()
        torch.cuda.synchronize(dev)
        if ws.overflows or ws.bypasses:
            raise WorkspaceCapacityError("profiling bypassed the measured layer workspace")
        peak = max(0, torch.cuda.max_memory_allocated(dev) - baseline)
        return peak, dict(workspace_peak_bytes=ws.peak, workspace_growths=ws.growths,
                          operator_peak_bytes=ws.operator_peaks, operator_allocations=ws.operator_allocations)
    finally:
        bb.layer_workspace = previous
