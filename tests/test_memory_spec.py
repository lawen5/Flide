"""Backbone contracts, page groups and block layouts without model weights."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from flide.backbones import get
from flide.runtime.diagnostics import diagnostics
from flide.runtime.engine import Engine
from flide.runtime.memory import AttentionSpec, HybridMemoryManager, MemorySpec, RecurrentSpec
from flide.runtime.memory.budget import WorkspaceCapacityError
from flide.runtime.memory.block_pool import BlockPool
from flide.runtime.radix_arena import RadixKVArena
from flide.runtime.session import SessionCache
from flide.states import Entry, KVArena, PAGE


def test_unregistered_backbone_needs_only_spec_for_block_planning():
    spec = MemorySpec(torch.bfloat16, (AttentionSpec(9, (1, 8)),),
                      (RecurrentSpec(3, (2, 4, 8), (4, 16)),), ((32, 128, 0),), max_levels=13)
    plan = BlockPool.capacity_plan(spec, 1 << 20, 64, tokens=256, chunk=64,
                                     model_limit=4096, requested=None)
    assert plan.max_levels == 13
    engine = Engine.__new__(Engine)
    engine.backbone = SimpleNamespace(device="cpu")
    engine._memory_spec = spec
    engine.sessions = RadixKVArena(1 << 20, min_tokens=64, final_only=True)
    engine.prefill_chunk = 0
    engine._init_planned_pool(plan.budget)
    pool = engine.state_pool
    assert engine.runtime_pool is pool
    assert pool.nbytes + engine.backbone.layer_workspace.storage.nbytes == plan.budget.planned_bytes
    assert pool.layers == {3: 0}
    assert pool._states[3].shape[1:] == (2, 4, 8)
    assert pool.kv[9][0].stride(0) == pool.block_bytes // spec.dtype.itemsize
    assert pool.kv[9][0].stride(1) == 8
    assert pool._conv[3].data_ptr() == pool.storage.data_ptr() + 256
    assert engine.backbone.layer_workspace.storage.data_ptr() != pool.storage.data_ptr()
    with ExitStack() as stack, pool.prepare([(0, 65)], {}, stack) as io:
        assert len(io.marks[0, 65][0].blocks) == 1 + (65 + pool.rows - 1) // pool.rows
    assert pool.stats()["free_blocks"] == pool.blocks


@pytest.mark.parametrize("kind", ["qwen2", "qwen3", "qwen3_moe"])
def test_attention_only_backbones_allocate_no_recurrent_state(kind):
    bb = get(kind).__new__(get(kind))
    bb.device, bb.dtype = "cpu", torch.bfloat16
    bb.config = SimpleNamespace(num_key_value_heads=2)
    bb.head_dim, bb.num_layers = 8, 3
    spec = bb.memory_spec()
    assert spec.slot_bytes == 0 and spec.paged
    assert spec.row_bytes == 3 * 2 * 2 * 8 * 2
    page = PAGE * spec.row_bytes
    arena = bb.kv_arena(4 * page + 1)
    assert arena.storage.nbytes == 4 * page
    assert arena.pages == {"full": 3}
    assert arena.dump("full") == 3 * PAGE
    assert bb.kv_arena(0).storage.nbytes == page
    with pytest.raises(WorkspaceCapacityError):
        bb.kv_arena(page - 1)
    for tensor in (*arena.K.values(), *arena.V.values()):
        assert tensor.is_contiguous()
        assert tensor.untyped_storage().data_ptr() == arena.storage.data_ptr()
    arena.K[0].fill_(4)
    assert not arena.V[0].count_nonzero()
    assert not arena.K[1].count_nonzero()


def test_grouped_store_admission_is_atomic_and_shared_layers_omitted():
    cls = get("gemma4")
    bb = cls.__new__(cls)
    bb.device, bb.dtype = "cpu", torch.bfloat16
    bb.config = SimpleNamespace(num_attention_heads=4, sliding_window=64)
    bb.lm = SimpleNamespace(layers=[
        SimpleNamespace(self_attn=SimpleNamespace(is_sliding=sliding, is_kv_shared_layer=shared,
                                                 num_key_value_groups=2, head_dim=8))
        for sliding, shared in [(False, False), (True, False), (True, True)]])
    spec = bb.memory_spec()
    assert [s.layer for s in spec.attention] == [0, 1]
    page = 2 * 2 * 8 * 2 * PAGE
    engine = Engine.__new__(Engine)
    engine._memory_spec = spec
    engine.backbone = SimpleNamespace(device="cpu")  # no model-provided arena factory
    engine.sessions = SessionCache(5 * page)
    assert engine._attach_store(5 * page) == 3 * page
    arena = engine.sessions.store
    assert arena.pages == {"full": 2, "sliding": 1}
    assert arena.alloc({"full": 1, "sliding": 65}) is None
    assert arena.stats()["groups"]["full"]["free_pages"] == 2
    r = arena.alloc(bb.session_rows(120))
    assert len(r["full"]) == 120 and len(r["sliding"]) == 64
    assert arena.alloc(bb.session_rows(1)) is None
    arena.free(r)
    stats = diagnostics(engine)["memory"]["kv_store"]
    assert stats["allocated_bytes"] == 5 * page
    assert stats["groups"]["sliding"]["free_pages"] == 1
    for group in arena._groups.values():
        group.check()


def test_bad_spec_cannot_alias_layers_or_plan_the_wrong_storage():
    att = AttentionSpec(0, (1, 2))
    with pytest.raises(ValueError, match="duplicate"):
        MemorySpec(torch.float16, (att, att))
    with pytest.raises(ValueError, match="full attention"):
        MemorySpec(torch.float16, (AttentionSpec(0, (1, 2), 128),)).block_layout()
    spec = MemorySpec(torch.float16, (att,), (RecurrentSpec(1, (16, 16), (4, 16)),))
    with pytest.raises(ValueError, match="attention-only"):
        KVArena.from_spec(spec, 1 << 18, "cpu")
    wrong = MemorySpec(torch.float16, (att,))
    manager = HybridMemoryManager(BlockPool.plan(wrong, 1 << 18, 64))
    with pytest.raises(ValueError, match="block size"):
        BlockPool(spec, manager, None)


def test_bf16_chunk_workspace_survives_fragmented_history_and_scratch_rewinds():
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.budget import Demand

    spec = MemorySpec(torch.float16, (AttentionSpec(0, (1, 8)),),
                      tuple(RecurrentSpec(i, (2, 8, 8), (4, 8)) for i in (1, 2)),
                      workspace=((32, 0, 0),), mark_dtype="bf16")
    # 16 scratch blocks, a 1024-byte accumulator and 22 history blocks.
    cap = BlockPool.capacity_plan(spec, 40 * 512, 64, tokens=128, chunk=64,
                                    model_limit=1024, requested=None)
    eng = Engine.__new__(Engine)
    eng._memory_spec, eng._pool_plan = spec, cap
    eng.budget, eng.prefill_chunk = 128, 64
    eng.sessions = RadixKVArena(0, min_tokens=64, final_only=True)
    eng.backbone = SimpleNamespace(device="cpu", chunked_prefill=True)
    eng._init_planned_pool(cap.budget)
    pool, ws = eng.runtime_pool, eng.backbone.layer_workspace
    assert pool.blocks == 22 and ws.accumulator_bytes == 1024
    assert pool.nbytes + ws.allocated_bytes == cap.budget.planned_bytes == 40 * 512
    assert ws.stats()["allocated_bytes"] == pool.stats()["workspace_bytes"] == 18 * 512
    assert ws.stats()["limit_bytes"] == 16 * 512
    assert ws.accumulator[1].data_ptr() == ws.storage.data_ptr() + ws.storage.nbytes
    assert ws.accumulator[2].data_ptr() == ws.accumulator[1].data_ptr() + 512
    with ExitStack() as active:
        with pool.prepare([(0, 64)], {}, active) as owner:
            mark = owner.marks[0, 64][0]
        eng.sessions.insert(Entry([1] * 64, {64: mark}, {}))
    assert len(mark.blocks) == 6
    with ExitStack() as active:
        # Leave only IDs 6, 8, ..., 20 free. No two free IDs are neighbors.
        leases = [pool.manager.reserve(Demand(state_slots=1)) for _ in range(16)]
        for index, lease in enumerate(leases):
            if index % 2:
                active.enter_context(lease)
            else:
                lease.release()
        request = Plan([2] * 96, [[3]], (Read(None),))
        plan = eng.plan_round([request])
        assert plan.count == 1
        with pool.reserve_round(plan) as reservation:
            item = reservation.requests[0]
            assert set(item.writer.ids.state_slots) == set(range(6, 22, 2))
            assert pool.stats()["free_blocks"] == 0
            assert eng.sessions.peek_state([1] * 64) is mark
            assert eng.sessions.evictions == 0

            def first_chunk(batch):
                io = batch.cache["state_io"]
                assert io.intermediate and io.accumulator is ws.accumulator
                io.accumulator[1].fill_(7)
                io.accumulator[2].fill_(9)

            eng.backbone.forward = first_chunk
            with eng._append_prefill(pool, request, None, {}, item.request.chunk, item.writer) as (session, _):
                final = session["resume"].append_io
                assert final.append_start == 64 and not final.intermediate
                assert final.accumulator is ws.accumulator
                ws.empty(ws.storage.nbytes, device=ws.storage.device, dtype=torch.uint8).zero_()
                assert final.accumulator[1].eq(7).all() and final.accumulator[2].eq(9).all()
                with pytest.raises(WorkspaceCapacityError):
                    ws.empty(1, device=ws.storage.device, dtype=torch.uint8)
            assert eng.sessions.peek_state([1] * 64) is mark and eng.sessions.evictions == 0
    eng.sessions.clear()
    assert pool.stats()["free_blocks"] == pool.blocks
    pool.manager.check_invariants()


def test_qwen4_declares_workspace_without_inheriting_checkpoint_support():
    assert get("qwen3_5").unified_prefix
    cls = get("qwen4")
    assert not cls.unified_prefix
    bb = cls.__new__(cls)
    bb.dtype, bb.layer_types = torch.bfloat16, ["full_attention"]
    bb.layers = [SimpleNamespace(self_attn=SimpleNamespace(head_dim=64))]
    bb._w = [{"heads": (4, 2), "inter": 1024}]
    spec = bb.memory_spec()
    assert spec.workspace and not spec.attention and not spec.recurrent
    assert not cls.session_states
    cap = BlockPool.capacity_plan(spec, 8 << 20, None, tokens=128, chunk=0, model_limit=1024, requested=None)
    assert cap.budget.workspace_blocks.capacity > 0 and cap.budget.state_slots.capacity == 0


def test_impossible_save_preserves_existing_pages_and_hits():
    spec = MemorySpec(torch.bfloat16, (AttentionSpec(0, (1, 8)),))
    cache = SessionCache(0, min_tokens=1)
    cache.attach(KVArena.from_spec(spec, 2 * PAGE * spec.row_bytes, "cpu"))
    saved = cache.reserve({"full": PAGE})
    cache.insert(Entry(range(PAGE), {PAGE: {}}, saved))
    assert cache.reserve({"full": PAGE + 1}) is None
    assert cache.evictions == 0 and cache.peek(list(range(PAGE + 1))) == PAGE
    cache.clear()
    assert cache.store.stats()["groups"]["full"]["free_pages"] == 1


def test_grouped_admission_protects_matches_and_rolls_back_stale_reads():
    from flide.runtime.memory.admission import ExecutionPlan, RequestPlan

    spec = MemorySpec(torch.float16, (AttentionSpec(0, (1, 8)),),
                      workspace=((32, 0, 0),))
    cache = RadixKVArena(0, min_tokens=64, final_only=True)
    # Two usable full-attention pages and one dump page.
    plan = BlockPool.capacity_plan(spec, 8192 + 3 * PAGE * spec.row_bytes, 64, tokens=128,
                                     chunk=0, model_limit=4096, requested=None)
    pool = BlockPool(spec, cache.init_memory_manager(plan.budget), cache)
    cache.attach(pool.store)
    assert pool.store.pages == {"full": 2}

    def publish(token):
        rows = cache.reserve({"full": PAGE})
        tokens = [token] * PAGE
        cache.insert(Entry(tokens, {PAGE: {}}, rows))
        return cache.peek_grouped(tokens)[1]

    first, second = publish(1), publish(2)
    read = RequestPlan(None, kv_node=first)
    with pool.reserve_round(ExecutionPlan(2, (read, read))):
        assert first.pin_count == 1
        third = publish(3)
        assert third is not None and cache.peek([1] * PAGE) == PAGE and cache.peek([2] * PAGE) == 0
    assert first.pin_count == 0
    stale = RequestPlan(None, kv_node=second)
    assert pool.reserve_round(ExecutionPlan(2, (read, stale))) is None
    assert first.pin_count == 0
    cache.clear()
    assert pool.stats()["free_blocks"] == 2
    pool.manager.check_invariants()
