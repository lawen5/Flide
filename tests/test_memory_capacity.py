from types import SimpleNamespace

import pytest
import torch

from flide.runtime.memory.budget import WorkspaceCapacityError
from flide.runtime.memory.capacity import DeviceProfile, plan_capacity


def capacity(**changes):
    args = dict(available=128 * 8192, layout=((32, 2048, 0), (48, 0, 8)),
                block=8192, rows=16, layers=2, state_slots=512, tokens=1024,
                chunk=128, model_limit=4096, requested=None)
    return plan_capacity(**{**args, **changes})


def test_resident_weights_and_graphs_are_not_subtracted_twice():
    sample = DeviceProfile(free=8000, total=10000, transient_peak=500, graph_reserved=1500,
                           sample_tokens=1024)
    assert sample.available() == 7500
    assert sample.available(.1) == 6500
    assert sample.available(.9) == 0


@pytest.mark.parametrize("minimum", [None, 256])
def test_capacity_matches_last_cold_chunk_and_whole_blocks(minimum):
    plan = capacity(available=132 * 8192 - 1, minimum=minimum)
    assert plan.budget.planned_bytes == 131 * 8192
    # One layer needs ceil((130 * 32 + 2048 + 4096) / 8192) = 2 blocks.
    data = plan.budget.state_slots.capacity
    assert plan.max_prefix == (data - 2) * 16
    assert capacity(available=132 * 8192 - 1, minimum=minimum,
                    requested=plan.max_prefix + 1).max_prefix >= plan.max_prefix
    # Shrinking dedicated workspace can reclaim some blocks. Even with just
    # two scratch blocks, two state blocks and an 8 KiB accumulator leave 123 KV pages.
    with pytest.raises(WorkspaceCapacityError):
        capacity(minimum=minimum, requested=123 * 16 + 2, accumulator_bytes=8192)
    with pytest.raises(WorkspaceCapacityError):
        capacity(minimum=minimum, available=12 * 8192)


def test_one_layer_without_chunking_and_no_checkpoint_reservation():
    plan = capacity(chunk=0, available=10**9)
    assert plan.budget.state_slots.capacity == 0
    assert plan.budget.workspace_blocks.capacity == 7
    assert plan.budget.planned_bytes == 7 * 8192
    assert plan.max_levels == 25
    assert plan.max_prefix == 1108
    measured = capacity(chunk=0, available=10**9, workspace_peak=132 * 8192 + 1)
    assert measured.budget.workspace_blocks.capacity == 133
    assert measured.max_levels == 512 and measured.max_prefix == 4095
    assert capacity(chunk=0, available=8192).max_forward == 64
    with pytest.raises(WorkspaceCapacityError):
        capacity(chunk=0, available=8192, requested=65)


def test_cache_minimum_accumulator_and_model_limit():
    size = 2 * 8192 + 512
    plan = capacity(minimum=256, accumulator_bytes=size)
    assert plan.budget.accumulator_bytes == size
    assert plan.budget.planned_bytes == 125 * 8192 + size
    assert plan.max_prefix == (plan.budget.state_slots.capacity - 2) * 16
    assert capacity(chunk=0, accumulator_bytes=size).budget.accumulator_bytes == 0
    with pytest.raises(WorkspaceCapacityError, match="accumulator"):
        capacity(available=size - 1, accumulator_bytes=size)
    assert capacity(model_limit=512).max_prefix == 511
    with pytest.raises(WorkspaceCapacityError, match="history"):
        capacity(minimum=4096)


@pytest.mark.parametrize("minimum", [None, 1024])
def test_option_workspace_fits_full_budget_and_checks_extra_instructions(minimum):
    from flide.backbones.pack import pack
    from flide.backbones.qwen35.decoder import Qwen35
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.memory.block_pool import BlockPool
    from flide.runtime.radix_arena import RadixKVArena
    from flide.runtime.schedule import schedule

    # Zev 4B: rounding a one-level workspace to 119 blocks leaves only
    # 4095 token rows for the two internal nodes of a single question.
    bb = Qwen35Options.__new__(Qwen35Options)
    bb.device, bb.dtype = torch.device("cpu"), torch.bfloat16
    linear = SimpleNamespace(num_v_heads=32, head_k_dim=128, head_v_dim=128, key_dim=2048,
                             value_dim=4096, conv1d=SimpleNamespace(weight=torch.empty(1, 4)))
    bb.layers = [SimpleNamespace(linear_attn=linear, self_attn=SimpleNamespace(head_dim=256))] * 32
    bb.layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 8
    bb._w = [{"heads": (16, 4), "inter": 9216}] * 32
    spec = bb.memory_spec()
    assert Qwen35.memory_spec(bb).min_levels == 1 and spec.min_levels == 2
    engine = Engine.__new__(Engine)
    engine.backbone, engine._memory_spec = bb, spec
    engine.prefill_chunk, engine.budget = 0, 4096
    engine.sessions = RadixKVArena(0, min_tokens=minimum, final_only=True) if minimum else None
    cap = BlockPool.capacity_plan(spec, 1 << 30, minimum, tokens=4096, chunk=0,
                                  model_limit=262144, requested=None)
    assert cap.budget.workspace_blocks.capacity == 120
    engine._pool_plan = cap
    engine._init_planned_pool(cap.budget)
    ws = bb.layer_workspace
    assert ws.token_limit(ws.storage.nbytes, 2) == cap.max_forward >= 4096
    plan = Plan([1] * 4077, [[1] * 19], (Read(None),), attention="causal_options",
                segments=[((6, 3, 3, 3, 3),)])
    assert engine.admit_round([plan]) == 1
    batch, = schedule([plan], 4096, workspace=ws)
    assert batch.layout.levels == 2 and batch.tokens == 4096
    with ws.batch(pack([batch.pieces[0].job], "cpu")):
        assert ws.borrowed == 1

    # Same token count, but three instructions share one indivisible decision.
    plan.segments = [((3, 3),) * 3]
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        engine.admit_round([plan])
    with pytest.raises(WorkspaceCapacityError, match="decision group 0 needs 4096 tokens with 4 recurrent slots"):
        schedule([plan], 4096, workspace=ws)


@pytest.mark.parametrize("chunk", [0, 64])
def test_minimum_levels_apply_to_mandatory_workspace(chunk):
    opts = dict(chunk=chunk, requested=66, tokens=128, block=1024, indexed=True,
                layout=((128, 1024, 0),), min_levels=2)
    cap = capacity(**opts)
    assert cap.max_forward >= 128
    # 66 live rows, 2 states and the fixed overhead require 15 blocks,
    # including the chunk map when enabled. A 64-token chunk needs 7 history blocks.
    exact = (15 + (7 if chunk else 0)) * 1024
    assert capacity(**opts, available=exact).max_forward >= 66
    with pytest.raises(WorkspaceCapacityError, match="history"):
        capacity(**opts, available=exact - 1)


@pytest.mark.parametrize("tokens", [4, 4096, 4130])
def test_workspace_probe_uses_option_forward(monkeypatch, tokens):
    from flide.backbones.pack import OptionBatch
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.runtime.memory import MemorySpec
    from flide.runtime.memory.capacity import profile_batch
    from flide.runtime.schedule import levels

    spec = MemorySpec(torch.bfloat16, (), workspace=((96, 256, 0),), min_levels=2, packed_inputs=True)
    bb = Qwen35Options.__new__(Qwen35Options)
    bb.device = torch.device("cpu")
    probes = []

    def forward(batch):
        assert isinstance(batch, OptionBatch) and batch.n_tokens == tokens
        assert levels(batch.jobs[0]) == batch.layout.internal == spec.min_levels
        assert len(batch.layout.read_nodes) == len(batch.layout.parents) - batch.layout.internal
        probes.append(bb.layer_workspace.locked)

    bb.forward = forward
    for name in ("synchronize", "reset_peak_memory_stats", "memory_allocated", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    profile_batch(bb, spec, tokens)
    assert probes == [False, True]


def test_model_context_applies_per_path_before_launch():
    from flide.runtime.engine import Engine, Plan, Read

    eng = Engine.__new__(Engine)
    eng._model_context = 64
    eng._check_context(Plan([2]*62, [[3, 4], [5, 6]], (Read(None),)))
    with pytest.raises(WorkspaceCapacityError, match="context limit 64"):
        eng._check_context(Plan([2]*62, [[3, 4], [5, 6, 7]], (Read(None),)))


def _profile_engine(monkeypatch, *, budget=64, requested=None, model_limit=4096, chunk=0, tp=False,
                    workspace_peak=0, oom_above=None):
    """Use the real planner and CPU pools, faking only the device measurements."""
    from flide.runtime.engine import Engine
    from flide.runtime.memory import AttentionSpec, MemorySpec, RecurrentSpec

    eng = Engine.__new__(Engine)
    eng.budget, eng._budget_given = budget, False
    eng._requested_tokens, eng._model_context = requested, model_limit
    eng.sessions, eng.prefill_chunk, eng._tp_pool = None, chunk, tp
    eng.backbone = SimpleNamespace(device=torch.device("cpu"), chunked_prefill=bool(chunk))
    layers = (RecurrentSpec(1, (1, 8, 8), (3, 16)),) if chunk else ()
    eng._memory_spec = MemorySpec(torch.bfloat16, (AttentionSpec(0, (1, 8)),), layers,
                                  workspace=((128, 0, 0),), packed_inputs=True)
    probes = []

    def probe(bb, spec, tokens, limit, *, index_bytes=0):
        probes.append((tokens, limit))
        bb.probed_index_bytes = index_bytes
        if oom_above is not None and tokens > oom_above:
            raise torch.OutOfMemoryError("probe exceeds device capacity")
        return tokens * 256, {"workspace_peak_bytes": workspace_peak}

    def profile_shards(spec, tokens, limit, *, index_bytes=0):
        return probe(eng.backbone, spec, tokens, limit, index_bytes=index_bytes), [
            (3 << 20, 4 << 20, tokens * 512, workspace_peak)]

    eng.backbone.profile_shards = profile_shards
    eng.backbone.install_shards = lambda spec, budget, install: install(budget)
    monkeypatch.setattr("flide.runtime.memory.capacity.profile_batch", probe)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (3 << 20, 4 << 20))
    return eng, probes


@pytest.mark.parametrize("manual", [None, 1 << 20])
@pytest.mark.parametrize("tp", [False, True])
@pytest.mark.parametrize("requested,expected", [(512, 512), (16384, 4096), (32, 64)])
def test_probe_covers_indivisible_request_and_packed_budget(monkeypatch, manual, tp, requested, expected):
    eng, probes = _profile_engine(monkeypatch, requested=requested, tp=tp)
    eng._plan_runtime_pool(manual, (0, 0), (0, 0))
    assert probes == [(expected, 4096 + expected * 128 if manual else None)]
    profile = eng.pool_profile
    assert profile["sample_tokens"] == profile["max_forward_tokens"] == expected
    assert profile["tp_size"] == (2 if tp else 1)
    assert profile["transient_peak_bytes"] == expected * 256
    if tp:
        assert profile["rank_available_bytes"][1] == (3 << 20) - expected * 512 - profile["safety_bytes"]


def test_large_request_probe_can_rule_out_manual_budget_on_another_rank(monkeypatch):
    eng, probes = _profile_engine(monkeypatch, requested=4096, tp=True)
    with pytest.raises(WorkspaceCapacityError, match="available on rank 1"):
        eng._plan_runtime_pool(2 << 20, (0, 0), (0, 0))
    assert [tokens for tokens, _ in probes] == [4096]


@pytest.mark.parametrize("manual", [None, 1 << 20])
@pytest.mark.parametrize("tp", [False, True])
def test_chunk_probe_covers_one_forward_not_whole_history(monkeypatch, manual, tp):
    eng, probes = _profile_engine(monkeypatch, requested=4096, chunk=128, tp=tp)
    eng._plan_runtime_pool(manual, (0, 0), (0, 0))
    assert len(probes) == 1
    assert 130 <= probes[0][0] == eng._pool_plan.max_forward < 256
    assert eng._pool_plan.max_prefix == 4095
    assert eng.backbone.probed_index_bytes == eng._pool_plan.budget.index_bytes > 0


def test_unset_request_bound_probes_rounded_capacity_and_caps_extra_scratch(monkeypatch):
    eng, probes = _profile_engine(monkeypatch, budget=65, workspace_peak=32768)
    eng._plan_runtime_pool(None, (0, 0), (0, 0))
    # The theoretical three scratch pages fit 96 tokens. Additional measured
    # scratch cannot safely fund a longer forward with unmeasured activations.
    assert probes == [(96, None)]
    ws = eng.backbone.layer_workspace
    assert ws.storage.nbytes == 32768
    assert ws.token_limit(ws.storage.nbytes) == eng._pool_plan.max_forward == 96
    assert eng._pool_plan.max_prefix == 95
    with pytest.raises(WorkspaceCapacityError, match="profiled limit 96"):
        with ws.borrow(97, 1):
            pass


def test_automatic_budget_oom_stops_at_unsplittable_floor(monkeypatch):
    eng, probes = _profile_engine(monkeypatch, budget=256, requested=192, oom_above=160)
    with pytest.raises(torch.OutOfMemoryError, match="probe exceeds"):
        eng._plan_runtime_pool(None, (0, 0), (0, 0))
    assert probes == [(256, None), (192, None)]


@pytest.mark.parametrize("available,expected", [(96, True), (2, False)])
def test_largest_option_graph_needs_two_states_without_increasing_budget(monkeypatch, available, expected):
    from flide.backbones.qwen35.option_graphs import OptionGraphs
    from flide.runtime.memory import AttentionSpec, MemorySpec, RecurrentSpec

    eng, _ = _profile_engine(monkeypatch, budget=128)
    eng._memory_spec = MemorySpec(torch.bfloat16, (AttentionSpec(0, (1, 8)),),
                                  (RecurrentSpec(1, (1, 32, 32), (4, 16)),),
                                  workspace=((128, 4096, 0),), packed_inputs=True)
    graphs = eng.option_graphs = OptionGraphs(paged=False)
    # Exercise the real probe and final pool planning without CUDA capture.
    def fits(bb, shape):
        ws = bb.layer_workspace
        return ws.token_limit(ws.storage.nbytes, graphs.slots) >= shape[0]

    monkeypatch.setattr(graphs, "_record", fits)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (available << 20, 128 << 20))
    graphs.profile(eng.backbone, eng._memory_spec, eng.budget)
    eng._plan_runtime_pool(1 << 20, (0, 0), (0, 0))
    assert eng.budget == 128
    assert fits(eng.backbone, (128, 8)) is expected
    assert bool(graphs.budget_bytes) is expected
    assert not graphs.graph_plan.failed


def test_workspace_is_allocated_before_session_graph_binding(monkeypatch):
    from flide.runtime.memory.block_pool import BlockPool

    eng, _ = _profile_engine(monkeypatch)
    eng.sessions = SimpleNamespace(min_tokens=64)
    make_workspace = BlockPool.make_workspace
    order = []

    def allocate(pool, spec):
        ws = make_workspace(pool, spec)
        order.append("workspace")
        return ws

    monkeypatch.setattr(BlockPool, "make_workspace", allocate)
    monkeypatch.setattr(eng, "_bind_store", lambda store: order.append("graphs"))
    eng._plan_runtime_pool(1 << 20, (0, 0), (0, 0))
    assert order == ["workspace", "graphs"]


@pytest.mark.parametrize("manual,free", [(None, 190), (32, 190), (32, 60), (None, 60), (32, 109), (None, 97)])
def test_hit_graph_headroom_is_separate_from_manual_pool_and_optional(monkeypatch, manual, free):
    from flide.backbones import graph_plan
    from flide.backbones.qwen35.prefix_hit_graphs import PrefixHitGraphs

    mib = 1 << 20
    eng, _ = _profile_engine(monkeypatch, budget=128, chunk=64)
    eng.hit_graphs = PrefixHitGraphs()
    probe = eng.hit_graphs.graph_plan = graph_plan.GraphPlan("cpu", [64, 32, 16, 8], retain=False)
    snapshots = iter((160, 112, 112, 96))
    monkeypatch.setattr(graph_plan, "_memory", lambda device: (next(snapshots, 96) * mib, 0, 0))
    probe.profile(lambda _: True)
    monkeypatch.setattr(eng.hit_graphs, "_record", lambda bb, n: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free * mib, 200 * mib))
    eng._plan_runtime_pool(None if manual is None else manual * mib, (0, 0), (0, 0))
    profile = eng.pool_profile
    allowance = profile["hit_graph_budget_bytes"]
    assert allowance == eng.hit_graphs.budget_bytes
    assert probe._floor == profile["transient_peak_bytes"] + profile["safety_bytes"]
    assert profile["graph_sample_count"] == 2 and profile["graph_planned_count"] == 4
    assert profile["graph_estimate_bytes"] == 96 * mib
    expected, skipped = {190: (96, 0), 60: (0, 4), 109: (64, 2), 97: (64, 2)}[free]
    assert allowance == expected * mib and probe.skipped == skipped
    available = free * mib - profile["transient_peak_bytes"] - profile["safety_bytes"] - allowance
    assert profile["rank_available_bytes"] == [available]
    assert profile["budget_bytes"] == (manual * mib if manual else available)
    assert profile["committed_bytes"] <= profile["budget_bytes"]


@pytest.mark.parametrize("streaming", [False, True])
def test_single_device_reserves_history_only_for_live_formats_without_cache_or_chunks(monkeypatch, streaming):
    # Keep the recurrent spec, then switch chunking off before startup.
    eng, _ = _profile_engine(monkeypatch, chunk=64)
    eng.prefill_chunk = 0
    eng.stream_bytes = 128 << 10
    eng.format = SimpleNamespace(live_streams=streaming)
    eng._plan_runtime_pool(1 << 20, (0, 0), (0, 0))
    profile = eng.pool_profile
    assert not profile["prefix_caching"]
    assert eng._uses_stream_pool() is streaming
    assert bool(profile["index_capacity_bytes"]) == streaming
    assert bool(profile["cache_bytes"]) == streaming
    assert profile["cache_bytes"] <= eng.stream_bytes
    assert profile["committed_bytes"] <= 1 << 20


def test_metadata_is_inside_workspace_budget():
    from flide.runtime.memory.budget import MemoryBudget, PoolSpec

    blocks = PoolSpec(1, 1024)
    budget = MemoryBudget(1024, workspace_blocks=blocks, input_tokens=20, index_bytes=64)
    assert budget.planned_bytes == 1024
    with pytest.raises(ValueError, match="exceed the workspace"):
        MemoryBudget(1024, workspace_blocks=blocks, input_tokens=20, index_bytes=72)
    with pytest.raises(ValueError, match="multiple of eight"):
        MemoryBudget(1024, workspace_blocks=blocks, index_bytes=4)


@pytest.mark.parametrize("minimum", [None, 64])
@pytest.mark.parametrize("chunk", [0, 64])
def test_fixed_inputs_and_maps_charge_only_their_own_bytes(minimum, chunk):
    from flide.runtime.memory.attention_metadata import PackedMaps, chunk_map_bytes
    from flide.runtime.memory.workspace import layer_bytes

    layout = ((112, 512, 0), (128, 0, 32))
    cap = capacity(indexed=True, minimum=minimum, chunk=chunk, layout=layout, tokens=256)
    budget = cap.budget
    scratch = budget.workspace_blocks.capacity * budget.workspace_blocks.unit_bytes
    assert budget.input_tokens == cap.max_forward
    assert budget.index_bytes % 8 == 0
    assert bool(budget.index_bytes) == bool(minimum or chunk)
    assert layer_bytes(layout, cap.max_forward, 1) + budget.index_bytes <= scratch
    assert layer_bytes(layout, cap.max_forward + 1, 1) + budget.index_bytes > scratch
    assert cap.max_levels == (scratch - 4096 - 48 * cap.max_forward - budget.index_bytes) // (64 + 512)
    if minimum:
        hit = PackedMaps.prefix(cap.max_prefix, cap.max_prefix, (), 16)
        assert hit.nbytes <= budget.index_bytes
    if chunk:
        assert chunk_map_bytes(cap.max_prefix, 16, chunk) <= budget.index_bytes
    limited = cap.after_profile(128, chunk)
    assert limited.max_forward == limited.budget.input_tokens == min(cap.max_forward, 128)
    assert limited.budget.planned_bytes == budget.planned_bytes


def test_last_chunk_fits_with_exact_map_budget():
    from flide.runtime.memory.attention_metadata import chunk_map_bytes

    # Eight data pages plus two recurrent blocks. The 66-token compute
    # needs 12544 B, and one page header, eight page IDs and 64 writes
    # need 552 B. The remaining 216 B stay in the rounded workspace.
    options = dict(indexed=True, layout=((128, 0, 0),), chunk=64, block=1024, tokens=128,
                   requested=129, model_limit=512, accumulator_bytes=512)
    total = (10 + 13) * 1024 + 512
    cap = capacity(available=total, **options)
    assert cap.max_prefix == 128 and cap.max_forward >= 66
    assert cap.budget.index_bytes == chunk_map_bytes(128, 16, 64) == 552
    assert cap.budget.planned_bytes == total
    with pytest.raises(WorkspaceCapacityError, match="history"):
        capacity(available=total - 1, **options)


def test_minimum_table_fits_one_partial_prefix_hit():
    from flide.runtime.memory.attention_metadata import PackedMaps

    # Seven scratch blocks leave exactly 16 bytes for the longest possible
    # partial hit: a header, a live span and the only physical KV page.
    options = dict(indexed=True, chunk=0, minimum=16, block=1024, available=10 * 1024, requested=32)
    cap = capacity(layout=((64, 1008, 0),), **options)
    assert cap.budget.index_bytes == PackedMaps.prefix(17, 16, (), 16).nbytes == 16
    with pytest.raises(WorkspaceCapacityError, match="history"):
        capacity(layout=((64, 1016, 0),), **options)


def test_tight_pool_can_still_save_a_prefix_below_the_batch_budget():
    from flide.runtime.memory.attention_metadata import PackedMaps

    cap = capacity(indexed=True, layout=((128, 0, 0),), chunk=0, minimum=128,
                   available=32 * 8192, tokens=8192)
    assert 129 <= cap.max_forward < 8192
    assert PackedMaps.prefix(128, 0, (128,), 16).nbytes <= cap.budget.index_bytes


@pytest.mark.parametrize("minimum", [None, 64])
def test_grouped_layout_reserves_inputs_without_block_tables(minimum):
    from flide.runtime.memory import AttentionSpec, MemorySpec
    from flide.runtime.memory.block_pool import BlockPool

    spec = MemorySpec.grouped(torch.float32, [AttentionSpec(0, (1, 8))], 128)
    cap = BlockPool.capacity_plan(spec, 1 << 20, minimum, tokens=256, chunk=0,
                                  model_limit=1024, requested=None)
    assert cap.budget.input_tokens == cap.max_forward == 256
    assert cap.budget.index_bytes == 0
    assert cap.budget.workspace_blocks.capacity * 4096 == 4096 + 256 * (128 + (64 if minimum else 0))


@pytest.mark.parametrize("index_bytes", [0, 256])
def test_profile_shards_measure_the_same_fixed_regions_once(monkeypatch, index_bytes):
    from flide.runtime.memory import MemorySpec
    from flide.runtime.memory.tp import worker_memory
    from flide.runtime.memory.workspace import reuse_workspace
    from flide.runtime.tp import TPBackbone

    class Probe:
        device = torch.device("cpu")

        @reuse_workspace
        def forward(self, batch, *, scratch):
            assert scratch.input_tokens == batch.n_tokens == 16
            assert scratch.index_capacity == index_bytes
            assert batch.input_ids.data_ptr() == scratch.inputs.data_ptr()
            scratch.empty(16, 16, device=self.device, dtype=torch.uint8)

    class Ranks:
        _local = Probe()

        def _memory(self, command, *args, local):
            assert args[3] == index_bytes
            return local(), [worker_memory(Probe(), command, *args)]

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 300)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8192, 16384))
    spec = MemorySpec(torch.float32, (), workspace=((64, 0, 0),), packed_inputs=True)
    (peak, stats), ranks = TPBackbone.profile_shards(Ranks(), spec, 16, None, index_bytes=index_bytes)
    assert peak == 200 and ranks == [(8192, 16384, 200, 1024)]
    assert stats["workspace_peak_bytes"] == stats["operator_peak_bytes"]["forward"] == 1024
