"""Local shard addressing and rank negotiation without a multi-GPU requirement."""
from contextlib import ExitStack
from dataclasses import replace
import multiprocessing as mp
import pickle
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.pack import Job, pack
from flide.backbones.qwen35.gdn_io import GatedDeltaIO
from flide.formats.base import Read
from flide.runtime.memory import AttentionSpec, HybridMemoryManager, MemorySpec, RecurrentSpec
from flide.runtime.memory.tp import ShardBatch, worker_memory
from flide.runtime.memory.block_pool import BlockPool
from flide.runtime.tp import TPBackbone, _Link
from flide.states import ArenaRows, Entry


def _layout(mixed):
    if not mixed:
        return MemorySpec(torch.bfloat16, (AttentionSpec(0, (2, 8)), AttentionSpec(1, (1, 8), 32)),
                          workspace=((256, 0, 0),), packed_inputs=True)
    return MemorySpec(torch.bfloat16, (AttentionSpec(0, (2, 8)),),
                      (RecurrentSpec(1, (2, 8, 8), (4, 32)),), ((256, 512, 0),),
                      mark_dtype="bf16", io_type=GatedDeltaIO, packed_inputs=True)


def _budget(spec, chunk=0):
    return BlockPool.capacity_plan(spec, 1 << 20, 64, tokens=256, chunk=chunk,
                                     model_limit=1024, requested=None).budget


def _worker(pipe, spec):
    bb = SimpleNamespace(device="cpu", memory_spec=lambda _: spec)
    while (msg := pipe.recv()) is not None:
        target, name, args, _ = msg
        if name == "inspect":
            ws = getattr(bb, "layer_workspace", None)
            value = ws.pool.nbytes + ws.allocated_bytes if ws else 0
        else:
            assert target == "memory"
            value = worker_memory(bb, name, *args)
        pipe.send(("ok", value))


@pytest.mark.parametrize("mixed", [False, True])
def test_worker_layout_install_and_rollback(mixed):
    spec = _layout(mixed)
    budget = _budget(spec, chunk=64 if mixed else 0)
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_worker, args=(child, spec))
    proc.start()
    bb = TPBackbone(SimpleNamespace(), _Link([parent], [proc]))
    try:
        bb.check_layout(spec)
        with pytest.raises(ValueError, match="matching"):
            bb.check_layout(_layout(not mixed))
        bb.install_shards(spec, budget, lambda _: None)
        assert bb._memory("inspect")[1] == [budget.planned_bytes]

        def fail(_):
            bb.layer_workspace = object()
            raise RuntimeError("out of space")

        with pytest.raises(RuntimeError, match="out of space"):
            bb.install_shards(spec, budget, fail)
        assert bb.layer_workspace is None
        assert bb._memory("inspect")[1] == [0]
    finally:
        bb.close()
    assert proc.exitcode == 0


def test_grouped_worker_forwards_local_kv_by_page_id():
    spec = _layout(False)
    primary, replica = [BlockPool(spec, HybridMemoryManager(_budget(spec)), None) for _ in range(2)]
    need = {"full": 67, "sliding": 32}
    src = ArenaRows(primary.store, primary.store.alloc(need))
    dst = ArenaRows(primary.store, primary.store.alloc({"full": 80, "sliding": 32}))
    replica.store.K[1].fill_(9)
    entry = Entry((), {67: {}}, src)
    job = Job(list(range(80)), [[1]], [(Read(None),)], start=67, resume=entry, marks=(80,))
    batch = pack([job], "cpu")
    batch.saved[0] = {"states": {80: {}}, "kv": dst}
    payload = pickle.loads(pickle.dumps(ShardBatch.encode(batch)))
    assert payload.jobs[0].resume is None and len(payload.sources[0]["full"][1]) == 2
    other = payload.unpack(replica.make_workspace(spec))
    assert other.resumes[0][1].kv[1][0].eq(9).all()
    other.saved[0]["kv"].write(1, *other.resumes[0][1].kv[1])
    assert dst[1][0].eq(0).all()
    assert other.saved[0]["kv"][1][0].eq(9).all()


def test_option_worker_restores_mixed_roots_on_local_shard():
    spec = _layout(True)
    primary, replica = [BlockPool(spec, HybridMemoryManager(_budget(spec)), None) for _ in range(2)]
    ws = replica.make_workspace(spec)
    with ExitStack() as active:
        with primary.prepare([(0, 5)], {}, active, required=True) as saved:
            mark = saved.marks[0, 5][0]
        entry = Entry((), {5: mark}, {})
        job = Job([1] * 7, [[2, 3, 4]], [(Read("pointer", positions=(-1, -2)),)],
                  option_groups=(((1, 1),),))
        # An extension and an exact hit share the same source. The cold root saves independently.
        jobs = [replace(job, start=5, resume=entry, marks=(7,)),
                replace(job, start=5, prefix=[1] * 5, resume=entry), replace(job, marks=(7,))]
        batch = pack(jobs, "cpu", indexed_context=True)
        with primary.prepare([(0, 7), (2, 7)], {mark: mark._writer}, active,
                             resumes=batch.resumes, required=True) as io:
            batch.cache["state_io"] = io
            msg = pickle.loads(pickle.dumps(ShardBatch.encode(batch)))
            assert msg.levels == 6 and all(j.resume is None for j in msg.jobs)
            other = msg.unpack(ws)
            remote = other.cache["state_io"]
            assert other.layout.parents == batch.layout.parents and other.layout.cu == batch.layout.cu
            assert remote.pool is replica and replica.storage.data_ptr() != primary.storage.data_ptr()
            io.packed(batch)
            remote.packed(other)
            assert remote.option_pages == io.option_pages
            assert torch.equal(remote.block_table, io.block_table)
            assert torch.equal(remote.slot_mapping, io.slot_mapping)
            for local, packed in ((io, batch), (remote, other)):
                ids, cold = local.resume_ids(packed.resumes)
                assert cold == -1 and ids.keys() == {0, 1}
                assert [local.table(1)[ids[i]].item() for i in range(2)] == [mark.blocks[0]] * 2
                for key, (_, slot) in local.marks.items():
                    assert local.state_table(1)[slot].item() == io.marks[key][0].blocks[0]
    primary.manager.check_invariants()


def test_chunk_worker_keeps_ids_and_uses_its_own_workspace():
    spec = _layout(True)
    budget = _budget(spec, chunk=64)
    primary, replica = [BlockPool(spec, HybridMemoryManager(budget), None) for _ in range(2)]
    ws, remote_ws = primary.make_workspace(spec), replica.make_workspace(spec)
    with ExitStack() as active, ws.borrow(65, 1), remote_ws.borrow(65, 1):
        scratch = ws.accumulator
        with primary.prepare([(0, 140)], {}, active, required=True) as owner:
            owner.accumulator = scratch
            mark = owner.marks[0, 140][0]
            with owner.append(mark, None, 64) as (_, previous):
                entry = Entry((), {64: previous}, {})
            with owner.append(mark, previous, 128) as (io, _):
                job = Job(list(range(128)), [[1]], [(Read(None),)], start=64, resume=entry, marks=(128,))
                batch = pack([job], "cpu", indexed_context=True)
                batch.cache["state_io"] = io
                io.resume_ids(batch.resumes)
                io.packed(batch)
                other = pickle.loads(pickle.dumps(ShardBatch.encode(batch))).unpack(remote_ws)
                remote = other.cache["state_io"]
                remote.resume_ids(other.resumes)
                remote.packed(other)
                assert remote.append_start == 64 and remote.intermediate
                assert torch.equal(remote.table(1), io.table(1))
                assert torch.equal(remote.state_table(1), io.state_table(1))
                assert torch.equal(remote.block_table, io.block_table)
                assert torch.equal(remote.slot_mapping, io.slot_mapping)
                assert remote.accumulator[1].data_ptr() != scratch[1].data_ptr()
                assert remote.accumulator is remote_ws.accumulator
                assert remote.accumulator[1].data_ptr() == remote_ws.storage.data_ptr() + remote_ws.storage.nbytes
    primary.manager.check_invariants()


def test_rank_budget_uses_weakest_shard_and_reports_manual_failures():
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.memory.capacity import DeviceProfile, rank_budget

    ranks = [DeviceProfile(8000, 10000, 500, 200, 128), DeviceProfile(7900, 10000, 1200, 300, 128)]
    assert rank_budget(ranks, None, .1) == (5700, [6500, 5700])
    assert rank_budget(ranks, 6400, .1) == (6400, [7500, 6700])
    with pytest.raises(WorkspaceCapacityError, match="rank 1"):
        rank_budget(ranks, 6701, .1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_replay_local_shard_with_real_hybrid_kernels(monkeypatch, precision):
    """Replay rank-zero metadata against independent physical storage on the same device."""
    import copy
    import os
    from flide.runtime.engine import Engine, Plan

    path = os.getenv("FLIDE_TEST_KNOWLINE")
    if not path:
        pytest.skip("KnowLine weights required")
    eng = Engine(path, format="knowline", device="cuda:0", budget=256, capture=False, prefill_chunk=128,
                 experimental_prefix_tree=True, session_min_tokens=64, session_cache_gb=0.125,
                 session_mark_dtype=precision)
    bb = eng.backbone
    replica = copy.copy(bb)
    worker_memory(replica, "install", eng._memory_spec, eng._pool_plan.budget)
    assert replica.layer_workspace.pool.storage.data_ptr() != eng.runtime_pool.storage.data_ptr()
    original = bb.forward
    seen = []

    def paired(batch, pad_to=None):
        meta = pickle.loads(pickle.dumps(ShardBatch.encode(batch)))
        remote = meta.run(replica, pad_to)
        local = original(batch, pad_to=pad_to)
        for key in local:
            torch.testing.assert_close(local[key], remote[key], atol=0, rtol=0)
        seen.append((bool(meta.sources), bool(meta.targets)))
        return local

    monkeypatch.setattr(bb, "forward", paired)
    plan = Plan(list(range(351)), [[3, 10, 11]], (Read(None),))
    eng.run_plans([plan])
    assert (True, True) in seen
    seen.clear()
    _, stats = eng.run_plans([plan])
    assert seen == [(True, False)] and stats["tokens"] == 3

    # Exercise the stream protocol on separate physical allocations without
    # requiring a second device or a distributed process group.
    from flide.formats.base import Stream
    eng.flush_caches()
    eng._tp_pool = True
    seen.clear()
    parts = [Plan(list(range(64)), [list(range(n, n + 32))], (Read(None),),
                  stream=Stream("paired", end=n == 128)) for n in (64, 96, 128)]
    out, _ = eng.run_plans(parts)
    assert [r[1] for r in out] == [64, 96, 128]
    assert seen == [(False, True), (True, True), (True, False)]
    assert not eng.streams.stats()["streams"]
    torch.cuda.synchronize()
    eng.memory_manager.collect()
    assert eng.runtime_pool.stats()["free_blocks"] == eng.runtime_pool.blocks
    # More output rows than input rows should leave the FFN within its original bound.
    repeated = Plan([7] * 63, [[11]], (Read(None, positions=(-1,) * 300),))
    result, _ = eng.run_plans([repeated])
    rows = torch.tensor(result[0][0][0])
    assert rows.size(0) == 300
    torch.testing.assert_close(rows, rows[:1].expand_as(rows), atol=0, rtol=0)
    assert not eng.backbone.layer_workspace.overflows
    if precision == "fp32":
        # A single-device dense snapshot provides an independent continuation reference.
        eng._tp_pool = False
        monkeypatch.setattr(eng, "_uses_stream_pool", lambda: False)
        monkeypatch.setattr(bb, "forward", original)
        monkeypatch.setattr(bb, "request_graphs", lambda: None)
        dense = [Plan(p.prefix, p.suffixes, p.reads, stream=Stream("dense", end=p.stream.end)) for p in parts]
        reference, _ = eng.run_plans(dense)
        for actual, expected in zip(out, reference):
            torch.testing.assert_close(torch.tensor(actual[0]), torch.tensor(expected[0]), rtol=0, atol=0)
