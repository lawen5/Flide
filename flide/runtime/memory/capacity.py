"""Startup capacity planning for model-declared GPU workspaces and cache groups."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch

from .budget import MemoryBudget, PoolSpec, WorkspaceCapacityError
from .attention_metadata import chunk_map_bytes


# Target one three-span tree row, one run descriptor and one write
# destination per live token. Admission uses the actual shape and fanout.
_INDEX_BYTES_PER_TOKEN = 3 * 2 * 4 + 4 * 4 + 8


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

    def profile_tokens(self, tokens, chunk, model_limit, requested):
        """Cover both a packed batch and the largest indivisible text path.

        A long prefix may span many chunks. Only its single-forward limit
        matters here, including a suffix that can exceed the batch budget.
        Model and format limits apply per request, not to a packed batch.
        """
        single = min(self.max_forward, model_limit or self.max_forward, requested or self.max_forward)
        return min(self.max_forward, max(tokens, chunk + 2, single))

    def after_profile(self, sampled, chunk):
        # Scratch high-water for several concurrent levels can leave room
        # for a longer single sequence. External activations were measured
        # only up to sampled, even when that larger shape fits in scratch.
        forward = min(self.max_forward, sampled)
        budget = replace(self.budget, profiled_tokens=sampled, input_tokens=min(self.budget.input_tokens, forward))
        return replace(self, budget=budget, max_forward=forward, max_levels=min(self.max_levels, forward),
                       max_prefix=self.max_prefix if chunk else min(self.max_prefix, forward - 1))


def rank_budget(profiles, manual, keep):
    """Identical shard layouts use the same physical IDs up to the smallest rank's limit."""
    limits = [p.available(0 if manual is not None else keep) for p in profiles]
    if manual is not None and manual > min(limits):
        raise WorkspaceCapacityError(
            f"--session-cache-gb requests {manual} bytes, only {min(limits)} bytes "
            f"available on rank {limits.index(min(limits))} after profiling")
    return manual if manual is not None else min(limits), limits


def _level_limit(layout, limit, budget):
    """Each live prefix level needs at least one token and its per-level state."""
    from ...backbones.pack import PACKED_INPUT_BYTES

    row_input = PACKED_INPUT_BYTES if budget.input_tokens else 0
    scratch = budget.workspace_blocks
    available = scratch.capacity * scratch.unit_bytes - budget.index_bytes - budget.input_tokens * row_input - 4096
    for row, state, _ in layout:
        if row - row_input + state > 0:
            limit = min(limit, available // (row - row_input + state))
    return limit


def plan_capacity(*, available, layout, block, rows, layers, state_slots, tokens,
                  chunk, model_limit, requested, minimum=None, accumulator_bytes=0, workspace_peak=0, indexed=False,
                  stream_bytes=0, min_levels=1):
    """Plan separate scratch and history allocations within one upper bound. A non-None minimum enables persistent checkpoints.

    A prefix bound describes a cold text prefix with a short suffix. The
    scheduler checks actual suffix lengths and simultaneous readers separately.
    """
    from .workspace import layer_bytes, layer_token_limit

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
    required = 0 if minimum is None else history(max(1, minimum))
    if chunk:
        required = max(required, history(max(chunk + 1, (requested or 0) - 1)))
    target = requested or model_limit
    desired = count
    # Streams need local state even when cross-request reuse is off.
    # Use only space left after provisioning the normal forward.
    stream_blocks = max(0, stream_bytes // block)
    if minimum is None:
        desired = (history(target) if target else count) if chunk else 0
    single = chunk + 2 if chunk else max(2, requested or 0)
    # Price the same cold request when reserving blocks and when deriving
    # the input capacity. Extra input rows also take space away from states.
    floor_bytes = layer_bytes(layout, single, min_levels)
    # Both the layout and the probe include packed inputs. Only the address
    # tables are additional. One request must be able to read all its pages
    # and append a full chunk even when the preferred batch does not fit.
    batch_bytes = max(floor_bytes, layer_bytes(layout, tokens, min_levels), workspace_peak)

    def indices(scratch, live=0):
        if not indexed or (minimum is None and not chunk and not stream_blocks):
            return 0
        pages = max(0, min(count - scratch, max(desired, stream_blocks)) - layers)
        length = min(pages * rows, model_limit - 1) if model_limit else pages * rows
        # A chunk appends every live row to the table. A partial hit can
        # also carry a live span (two extra int32 words) without a write.
        if chunk:
            mandatory = chunk_map_bytes(length, rows, chunk)
        else:
            mandatory = (4 * (3 + math.ceil(length / rows)) + 7) & ~7
        if not live or (minimum is None and not stream_blocks):
            return mandatory
        # Allow one int32 ID per physical KV page. A large fanout can
        # repeat IDs and is split according to its actual PackedMaps.
        return max(mandatory, (4 * pages + _INDEX_BYTES_PER_TOKEN * live + 7) & ~7)

    def workspace(size, live=0):
        # Trading one history block for scratch can shrink the page table.
        # Find the smallest feasible whole-block reservation, including at
        # the last byte of a tight manual budget.
        lo = math.ceil(size / block)
        hi = math.ceil((size + indices(lo, live)) / block)
        while lo < hi:
            mid = (lo + hi) // 2
            if mid * block >= size + indices(mid, live):
                hi = mid
            else:
                lo = mid + 1
        return lo

    live = max(tokens, single)
    floor = workspace(floor_bytes)
    batch = workspace(batch_bytes, live)
    if count < required + floor:
        raise WorkspaceCapacityError(
            f"pool has {count} blocks, needs at least {required} history and {floor} workspace blocks"
            + (f" for --prefill-chunk {chunk}" if chunk else ""))
    if minimum is None:
        # Reserve enough history for the requested/model length when possible.
        scratch = min(max(batch, floor), max(floor, count - desired))
    else:
        # Constrained budgets run smaller microbatches, never borrow cache
        # pages for an indivisible branch or silently reduce a fixed chunk.
        scratch = min(count - required, max(floor, min(batch, count // 2)))
    data = min(count - scratch, max(desired, stream_blocks))
    if not required and data <= layers:
        data = 0
    if indexed and minimum is not None and scratch < batch:
        # A tight manual pool may not fit the requested microbatch. Scale
        # optional writes with the runnable size rather than leaving only
        # enough indices for reads, which could prevent any future hits.
        per_token = tuple((row + _INDEX_BYTES_PER_TOKEN, state, kv) for row, state, kv in layout)
        pages = max(0, data - layers)
        live = min(live, max(single, layer_token_limit(per_token, scratch * block - pages * 4, min_levels)))
    spare = (scratch * block - floor_bytes) // 8 * 8
    maps = min(spare, indices(scratch, live))
    forward = layer_token_limit(layout, scratch * block - maps, min_levels)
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
                          workspace_blocks=PoolSpec(scratch, block), accumulator_bytes=accumulator_bytes,
                          input_tokens=forward if indexed else 0, index_bytes=maps)
    return Capacity(budget, prefix, forward, _level_limit(layout, min(levels, forward), budget))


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
    # One cold batch can save all its prefixes. A cache hit can use bytes
    # left over from shorter live projections to stage more history.
    length = max(tokens, floor or 0)
    target = max(workspace_peak, layer_bytes(spec.workspace, length, spec.min_levels, length if groups else 0))
    scratch = min((available - reserve) // unit, math.ceil(target / unit))
    forward = layer_token_limit(spec.workspace, scratch * unit, spec.min_levels, include_stream=bool(groups))
    if forward < max(2, floor or 0) or scratch * unit < workspace_peak:
        raise WorkspaceCapacityError(
            f"pool budget {available} bytes cannot fit {reserve} KV bytes and "
            f"workspace for {max(2, floor or 0)} tokens")
    extra = available - reserve - scratch * unit
    pages = tuple((k, PoolSpec(required[k] + int(extra * shares[k]) // size, size))
                  for k, size in groups.items())
    budget = MemoryBudget(available, workspace_blocks=PoolSpec(scratch, unit), page_groups=pages,
                          input_tokens=forward if spec.packed_inputs else 0)
    levels = _level_limit(spec.workspace, min(tokens, forward), budget)
    return Capacity(budget, min(forward, model_limit or forward) - 1, forward, levels)


@torch.inference_mode()
def profile_batch(bb, spec, tokens, workspace_limit=None, *, index_bytes=0):
    """Grow scratch on one pass, then measure external allocations on a fresh batch."""
    from .workspace import LayerWorkspace

    from ...backbones.pack import PACKED_INPUT_BYTES, Job, pack
    from ...formats.base import Read
    dev = bb.device
    inputs = tokens if spec.packed_inputs else 0
    ws = LayerWorkspace(dev, inputs * PACKED_INPUT_BYTES + index_bytes, layout=spec.workspace,
                        profiling=True, packed_inputs=spec.packed_inputs, input_tokens=inputs, index_bytes=index_bytes)
    profile_job = getattr(bb, "workspace_profile_job", None)
    if profile_job is not None:
        jobs = [profile_job(tokens)]
    else:
        # Exercise the token budget without a quadratic pass over a single prompt.
        count = max(1, min(spec.max_levels or tokens, tokens // 2, (tokens + 1023) // 1024))
        if workspace_limit is not None:
            while count > 1 and ws.token_limit(workspace_limit, count) < tokens:
                count //= 2
        length, extra = divmod(tokens, count)
        jobs = [Job([1] * (length + (i < extra) - 1), [[1]], [(Read(None),)]) for i in range(count)]

    def probe():
        batch = pack(jobs, dev, input_buffer=ws.input_buffer(tokens * PACKED_INPUT_BYTES))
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
        # The final plan recomputes the index region for its actual page
        # count. Keep the measured input and operator bytes, not the old map.
        operators = {name: max(0, size - index_bytes) for name, size in ws.operator_peaks.items()}
        return peak, dict(workspace_peak_bytes=max(0, ws.peak - index_bytes), workspace_growths=ws.growths,
                          operator_peak_bytes=operators, operator_allocations=ws.operator_allocations)
    finally:
        bb.layer_workspace = previous
