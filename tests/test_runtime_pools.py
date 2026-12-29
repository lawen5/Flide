"""End-to-end pool and prefix contracts on tiny, locally generated checkpoints."""
from types import SimpleNamespace

import pytest
import torch

from flide.formats.base import Format, Plan, Read
from flide.runtime.engine import Engine


class _Text(Format):
    name = "tiny"

    def __init__(self, model_dir, max_request_tokens=None):
        pass

    def load_heads(self, backbone):
        return {}


def _grouped_engine():
    from flide.runtime.memory import AttentionSpec, MemorySpec
    from flide.runtime.memory.block_pool import BlockPool
    from flide.runtime.radix_arena import RadixKVArena

    eng = Engine.__new__(Engine)
    eng.backbone = SimpleNamespace(device=torch.device("cpu"), num_layers=3)
    eng.budget, eng.prefill_chunk = 256, 0
    eng.experimental_prefix_tree = True
    eng.sessions = RadixKVArena(0, min_tokens=64, final_only=True)
    layers = [AttentionSpec(0, (1, 8)), AttentionSpec(1, (1, 4), 32), AttentionSpec(2, (1, 8))]
    eng._memory_spec = MemorySpec.grouped(torch.float32, layers, 128)
    cap = BlockPool.capacity_plan(eng._memory_spec, 1 << 20, 64, tokens=eng.budget, chunk=0,
                                  model_limit=4096, requested=None)
    eng._init_planned_pool(cap.budget)
    return eng


def test_shared_pages_still_need_one_dense_prefix_per_packed_job():
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.memory.workspace import layer_bytes
    from flide.runtime.schedule import schedule
    from flide.states import Entry

    eng = _grouped_engine()
    ws = eng.backbone.layer_workspace
    prefix = [1] * 131
    rows = eng.sessions.reserve({"full": 131, "sliding": 32})
    eng.sessions.insert(Entry(prefix, {131: {}}, rows))
    plans = [Plan(prefix, [[n]], (Read(None),)) for n in range(12)]
    sessions = eng._sessions_for(plans)
    assert len(sessions) == len(plans) and all(s["start"] == 131 for s in sessions.values())
    # Full and sliding layers use separate buffers. The second full layer reuses the first.
    assert ws.layout == ((128, 0, 96),)
    assert ws.input_capacity == ws.input_tokens * 48
    assert ws.index_capacity == 0
    cap = (ws.storage.nbytes - ws.input_capacity - 4096) // (80 + 131 * 96)
    assert 1 < cap < len(plans)
    assert eng.plan_round(plans).count == cap
    batches = schedule(plans, eng.budget, sessions, workspace=ws, indexed=False)
    assert sum(mb.tokens for mb in batches) == len(plans)
    assert max(mb.tokens for mb in batches) == cap
    for mb in batches:
        assert mb.maps.rows == mb.tokens * len(prefix)
        assert layer_bytes(ws.compute_layout, mb.tokens, len(mb.pieces), mb.maps.rows) <= ws.scratch.nbytes
    # An exact fit and a one-byte shortfall must produce the same decision online and offline.
    exact = ws.input_capacity + layer_bytes(ws.compute_layout, 2, 2, 262)
    for size, expected in ((exact, 2), (exact - 1, 1)):
        ws.storage = ws.storage[:size]
        assert eng.plan_round(plans).count == expected
        assert schedule(plans, eng.budget, sessions, workspace=ws, indexed=False)[0].tokens == expected
    ws.storage = ws.storage[:ws.input_capacity + layer_bytes(ws.compute_layout, 1, 1, 131) - 1]
    with pytest.raises(WorkspaceCapacityError):
        eng.plan_round(plans)
    with pytest.raises(WorkspaceCapacityError):
        schedule(plans, eng.budget, sessions, workspace=ws, indexed=False)
    eng.sessions.clear()
    eng.memory_manager.check_invariants()


def test_independent_sequences_charge_staged_kv_during_admission():
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.memory.workspace import layer_bytes
    from flide.runtime.schedule import schedule

    eng = _grouped_engine()
    ws = eng.backbone.layer_workspace
    plan = Plan([], [[1] * 64, [2] * 128], (Read(None, positions=(0,)),))
    # A causal job uses its last token as the branch and stages all earlier rows.
    exact = ws.metadata_bytes + layer_bytes(ws.compute_layout, 128, 1, 127)
    ws.storage = ws.storage[:exact]
    assert eng.admit_round([plan]) == 1
    assert len(schedule([plan], eng.budget, workspace=ws, indexed=False)) == 2
    ws.storage = ws.storage[:-1]
    with pytest.raises(WorkspaceCapacityError):
        eng.plan_round([plan])
    with pytest.raises(WorkspaceCapacityError):
        schedule([plan], eng.budget, workspace=ws, indexed=False)


def test_dense_kv_offsets_fit_int32_even_with_spare_workspace():
    from flide.runtime.memory.attention_metadata import PackedMaps

    ws = _grouped_engine().backbone.layer_workspace
    # A metadata-only tensor models a large device without allocating the storage.
    ws.storage = torch.empty(32 << 30, dtype=torch.uint8, device="meta")
    limit = (2**31 - 1) // 8  # Eight elements per row of the widest K or V plane.
    assert PackedMaps(rows=limit).limit(ws, 1) > 0
    assert PackedMaps(rows=limit + 1).limit(ws, 1) == 0


def test_grouped_context_survives_projection_and_reads_sliding_window_into_place():
    from flide.backbones.pack import PACKED_INPUT_BYTES, context_kv

    eng = _grouped_engine()
    ws = eng.backbone.layer_workspace
    saved = eng.sessions.reserve({"full": 131, "sliding": 32})
    saved.write(1, torch.full((32, 1, 4), 7.), torch.full((32, 1, 4), 8.))
    with ws.borrow(4, 1, 131):
        inputs = ws.input_buffer(4 * PACKED_INPUT_BYTES).fill_(9)
        buffers = ws.grouped_kv(131)
        buffers["full"].fill_(1)
        buffers["sliding"].zero_()
        x = torch.ones(4, 1, 4)
        keys, values = context_kv(buffers["sliding"], 131, x, x)
        saved.read_into(1, keys, values, 131)
        ws.projection(torch.ones(4, 4), torch.ones(20, 4), torch.zeros(20))
        assert inputs.eq(9).all() and buffers["full"].eq(1).all()
        assert keys[:-32].eq(0).all() and values[:-32].eq(0).all()
        assert keys[-32:].eq(7).all() and values[-32:].eq(8).all()
        assert keys.untyped_storage().data_ptr() == ws.storage.data_ptr()
        assert values.untyped_storage().data_ptr() == ws.storage.data_ptr()
    saved.free()


def _tiny_checkpoint(tmp_path, kind, monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    if kind == "gemma4":
        from test_gemma4_residual import tiny
        model = tiny("cpu")
    else:
        config, ctor = (Qwen2Config, Qwen2ForCausalLM) if kind == "qwen2" else (Qwen3Config, Qwen3ForCausalLM)
        model = ctor(config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=64))
    model.save_pretrained(tmp_path)
    monkeypatch.setattr("flide.runtime.engine.formats.detect", lambda *args: _Text)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_grouped_long_cold_forward_and_repeated_session_graph_merges(tmp_path, monkeypatch):
    _tiny_checkpoint(tmp_path, "qwen2", monkeypatch)
    eng = Engine(str(tmp_path), device="cuda:0", dtype="float32", budget=128, max_request_tokens=2048,
                 capture=2048, backbone_options={"cuda_graphs": True},
                 experimental_prefix_tree=True, session_cache_gb=0.03125)
    assert eng.pool_profile["sample_tokens"] == eng.pool_profile["max_forward_tokens"] == 2048
    long = Plan([1] * 2047, [[2]], (Read(None),))
    assert eng.run_plans([long])[1]["tokens"] == 2048
    short = Plan([1] * 1024, [[3]], (Read(None),))
    blocks = eng.runtime_pool.stats()["kv_blocks"]
    borrowed, stats = eng.run_plans([short])
    assert stats["tokens"] == 1
    assert eng.runtime_pool.stats()["kv_blocks"] == blocks
    eng.flush_caches()
    cold = eng.run_plans([short])[0]
    torch.testing.assert_close(torch.tensor(borrowed), torch.tensor(cold), atol=1e-4, rtol=1e-4)
    for n, tails in [(512, [[5], [6]]), (1024, [[], [5], [6]])]:
        plans = [Plan([1] * n + tail, [[2]], (Read(None),)) for tail in tails]
        eng.flush_caches()
        reference = eng.run_plans(plans, _merge=False)[0]
        eng.flush_caches()
        for _ in range(2):
            got, paths = eng.forward(plans, mode="batch")
            assert paths == ["graph"] * len(plans)
            torch.testing.assert_close(torch.tensor(got), torch.tensor(reference), atol=1e-4, rtol=1e-4)
            if n == 512:
                assert eng.runtime_pool.stats()["kv_blocks"] == 0
        eng.memory_manager.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
@pytest.mark.parametrize("kind", ["qwen2", "gemma4", "qwen3"])
@pytest.mark.parametrize("reuse", [False, True])
def test_attention_pool(tmp_path, kind, reuse, monkeypatch):
    _tiny_checkpoint(tmp_path, kind, monkeypatch)
    eng = Engine(str(tmp_path), device="cuda:0", dtype="float32", budget=256, capture=256 if reuse else False,
                 backbone_options={"cuda_graphs": True},
                 experimental_prefix_tree=reuse, session_cache_gb=0.015625, session_min_tokens=64)
    pool = eng.runtime_pool
    ws = eng.backbone.layer_workspace
    assert ws.locked and ws.pool is pool and eng.pool_profile["prefix_caching"] == reuse
    assert eng.pool_profile["committed_bytes"] == ws.storage.nbytes + pool.nbytes <= 16 << 20
    assert (eng.sessions is not None) == reuse
    assert (pool.store is not None) == reuse
    plan = Plan(list(range(131)), [[2, 4, 7]], (Read(None),))
    ref, first = eng.run_plans([plan])
    result, second = eng.run_plans([plan])
    assert first["tokens"] == 134 and second["tokens"] == (3 if reuse else 134)
    assert ws.input_uses >= 2 and ws.slices > ws.input_uses
    torch.testing.assert_close(torch.tensor(result), torch.tensor(ref), atol=1e-4, rtol=1e-4)
    if not reuse:
        repeated = Plan(plan.prefix, plan.suffixes, (Read(None, positions=(-1,) * 268),))
        many, _ = eng.run_plans([repeated])
        rows = torch.tensor(many)
        torch.testing.assert_close(rows, torch.tensor(ref).expand_as(rows), atol=1e-4, rtol=1e-4)
        assert not ws.misses and not ws.overflows
    if reuse:
        assert eng.sessions.store is pool.store
        assert pool.store._groups is eng.memory_manager.page_groups
        assert pool.stats()["kv_blocks"] > 0
        # Force the packed path. Repeated hits share the stored KV but must
        # split their dense prefix buffers into workspace-sized launches.
        plans = [plan] * 16
        limit = eng.plan_round(plans).count
        assert 1 < limit < len(plans)
        got, stats = eng.run_plans(plans, _merge=False)
        assert stats["micro_batches"] == (len(plans) + limit - 1) // limit
        assert stats["tokens"] == 3 * len(plans)
        torch.testing.assert_close(torch.tensor(got), torch.tensor(ref * len(plans)), atol=1e-4, rtol=1e-4)
        assert not ws.misses and not ws.overflows
        round_plan = eng.plan_round([plan, plan])
        node = round_plan.requests[0].kv_node
        assert node is not None and round_plan.count == 2
        with pool.reserve_round(round_plan) as reserved:
            assert node.pin_count == 1
            launched = eng.forward_launch([plan, plan], mode="batch", reserved=reserved.inputs)
        eng.forward_collect(launched)
        torch.cuda.synchronize()
        eng.sessions.reap_events()
        assert node.pin_count == 0
        eng.flush_caches()
        assert pool.stats()["kv_blocks"] == 0
        graph = eng.backbone.request_graphs()
        assert graph is not None
        cold = eng._graph_hidden(plan)
        assert cold is not None and eng._session_peek(plan) == 131
        warm = eng._graph_hidden(plan)
        torch.testing.assert_close(cold, warm, atol=1e-4, rtol=1e-4)
    eng.memory_manager.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_qwen4_workspace_only(tmp_path, monkeypatch):
    import transformers
    from flide import settings

    if not hasattr(transformers, "Qwen4TextConfig"):
        pytest.skip("Qwen4 model definitions required")
    monkeypatch.setattr(settings, "batch_invariant", False)
    config = transformers.Qwen4TextConfig(
        vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, hc_lowrank=32,
        indexer_budget=64, indexer_n_heads=2, indexer_head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
        layer_types=["linear_attention", "indexed_attention"])
    transformers.Qwen4ForCausalLM(config).save_pretrained(tmp_path)
    monkeypatch.setattr("flide.runtime.engine.formats.detect", lambda *args: _Text)
    eng = Engine(str(tmp_path), device="cuda:0", budget=128, capture=False, session_cache_gb=0.0625)
    ws = eng.backbone.layer_workspace
    assert eng.sessions is None and not eng.runtime_pool.nbytes and ws.locked
    for length in (32, 100):
        plan = Plan(list(range(length)), [[10, 24]], (Read(None),))
        with monkeypatch.context() as patch:
            patch.setattr(eng.backbone, "layer_workspace", None)
            reference, _ = eng.run_plans([plan])
        actual, _ = eng.run_plans([plan])
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(reference), atol=0, rtol=0)
    assert ws.input_uses == 2 and ws.slices > 2
    with pytest.raises(ValueError, match="does not support prefix reuse"):
        Engine(str(tmp_path), device="cuda:0", budget=128, capture=False, experimental_prefix_tree=True)
