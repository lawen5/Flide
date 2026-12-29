"""End-to-end pool and prefix contracts on tiny, locally generated checkpoints."""
import pytest
import torch

from flide.formats.base import Format, Plan, Read
from flide.runtime.engine import Engine


class _Text(Format):
    name = "tiny"

    def __init__(self, model_dir):
        pass

    def load_heads(self, backbone):
        return {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
@pytest.mark.parametrize("kind", ["qwen2", "gemma4", "qwen3"])
@pytest.mark.parametrize("reuse", [False, True])
def test_attention_pool(tmp_path, kind, reuse, monkeypatch):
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
    eng = Engine(str(tmp_path), device="cuda:0", dtype="float32", budget=256, capture=False,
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
    if reuse:
        assert eng.sessions.store is pool.store
        assert pool.store._groups is eng.memory_manager.page_groups
        assert pool.stats()["kv_blocks"] > 0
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
