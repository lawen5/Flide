"""Admission and lease lifetimes for segmented requests on a managed backbone."""
import pickle
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.qwen35.gdn_io import GatedDeltaIO
from flide.formats.base import Plan, Read, Stream
from flide.runtime.engine import Engine
from flide.runtime.memory import AttentionSpec, HybridMemoryManager, MemorySpec, RecurrentSpec
from flide.runtime.memory.block_pool import BlockPool
from flide.runtime.memory.budget import WorkspaceCapacityError
from flide.runtime.memory.tp import ShardBatch


def _engine(blocks=32, *, tp=True):
    spec = MemorySpec(torch.float32, (AttentionSpec(0, (1, 8)),),
                      (RecurrentSpec(1, (1, 8, 8), (4, 8)),), ((256, 512, 64),),
                      io_type=GatedDeltaIO, packed_inputs=True)
    size = blocks * spec.block_layout()[0]
    cap = BlockPool.capacity_plan(spec, 1 << 20, None, tokens=128, chunk=0, model_limit=512,
                                  requested=None, stream_bytes=size if tp else 0)
    pool, replica = [BlockPool(spec, HybridMemoryManager(cap.budget), None) for _ in range(2)]
    assert pool.blocks == (blocks if tp else 0)
    ws, remote_ws = pool.make_workspace(spec), replica.make_workspace(spec)
    eng = Engine.__new__(Engine)
    eng.runtime_pool, eng.memory_manager = pool, pool.manager
    eng._slots = eng.streams = eng.sessions = eng.state_pool = None
    eng._tp_pool, eng._model_context, eng.stream_bytes = tp, 512, size
    eng.live_paths = {"packed": 0, "graph": 0}
    eng.budget, eng.prefill_chunk = 128, 0

    def forward(batch):
        wire = pickle.loads(pickle.dumps(ShardBatch.encode(batch)))
        assert wire.jobs[0].resume is None
        with remote_ws.borrow(batch.n_tokens, wire.levels):
            other = wire.unpack(remote_ws)
            for b, local, rank in ((batch, ws, 1), (other, remote_ws, 2)):
                io = b.cache["state_io"]
                io.packed(b, local)
                for _, entry, pos in b.resumes:
                    mark = entry.states[pos]
                    assert mark.blocks == wire.sources[0]
                    assert local.pool._states[1][mark.blocks[0]].eq(rank * pos).all()
                for (job, pos), (target, _) in io.marks.items():
                    assert target.blocks == wire.targets[job, pos][0]
                    local.pool._states[1][target.blocks[0]].fill_(rank * pos)
                    b.saved[job] = {"states": {pos: target}, "kv": {}}
        return {layer: batch.input_ids[rows, None] for layer, rows in batch.reads.items()}

    eng.backbone = SimpleNamespace(device=pool.device, chunked_prefill=True, layer_workspace=ws,
                                   num_layers=2, forward=forward)
    return eng


def _part(key, count, *, end=False, layer=None):
    return Plan(list(range(12)), [list(range(21, 21 + count))], (Read(None, layer),), stream=Stream(key, end))


def test_pinned_stream_uses_local_state_and_releases_after_last_part():
    eng = _engine()
    pool = eng.runtime_pool
    first = _part("s", 11, layer=1)
    assert eng.plan_round([first, first]).count == 1 and eng.streams is None
    assert eng.cost(first) == 24
    out = eng.run_plans([first])[0][0]
    assert out == [[[[31.0]]], 12]
    held = eng.streams.get("s")[2].states[22]
    second = _part("s", 17)
    assert eng.cost(second) == 19
    plan = eng.plan_round([second])
    req, = plan.requests
    assert req.mark is held and req.packed.tokens == 19
    assert req.stream_blocks == pool.required(39) - 22 // pool.rows
    with pool.reserve_round(plan) as reserved:
        assert reserved.requests[0].writer is not None
        launch = eng.forward_launch([second], mode="batch", reserved=reserved.inputs)
        assert launch.live[0] == [[[[37.0]]], 23]
        saved = eng.streams.get("s")[2].states[39]
        assert saved.shared_blocks == 22 // pool.rows
        assert saved.blocks[1:1 + saved.shared_blocks] == held.blocks[1:1 + saved.shared_blocks]
    assert pool.stats()["cached_blocks"] == pool.required(39)
    assert not pool.manager.busy_count()
    assert eng.run_plans([_part("s", 2, end=True)])[0][0] == [[[[22.0]]], 40]
    assert pool.stats()["free_blocks"] == pool.blocks
    pool.manager.check_invariants()


def test_failed_live_forward_keeps_committed_snapshot_and_rolls_back(monkeypatch):
    eng = _engine()
    pool = eng.runtime_pool
    eng.run_plans([_part("s", 11)])
    before = eng.streams.get("s")
    free = pool.stats()["free_blocks"]

    def fail(_):
        raise RuntimeError("test failure")

    with monkeypatch.context() as patch:
        patch.setattr(eng.backbone, "forward", fail)
        with pytest.raises(RuntimeError, match="test failure"):
            eng.run_plans([_part("s", 9)])
    assert eng.streams.get("s") is before and pool.stats()["free_blocks"] == free
    eng.run_plans([_part("s", 9)])
    eng.flush_caches()
    assert pool.stats()["free_blocks"] == pool.blocks
    pool.manager.check_invariants()


def test_stream_pressure_and_admission_do_not_change_lru():
    eng = _engine(8)
    eng.run_plans([_part("a", 11), _part("b", 11)])
    assert eng.runtime_pool.stats()["free_blocks"] == 0
    eng.plan_round([_part("a", 1, end=True)])
    assert list(eng.streams.held) == ["a", "b"]
    eng.run_plans([_part("c", 11)])
    with pytest.raises(ValueError, match="went to make room"):
        eng.plan_round([_part("a", 1)])
    assert list(eng.streams.held) == ["b", "c"]
    with pytest.raises(WorkspaceCapacityError, match="pinned"):
        eng.plan_round([_part("c", 55)])
    eng.memory_manager.check_invariants()


def test_optional_writes_never_evict_streams_but_mandatory_history_can():
    from contextlib import ExitStack

    eng = _engine(8)
    eng.run_plans([_part("a", 11), _part("b", 11)])
    pool = eng.runtime_pool
    with ExitStack() as stack:
        with pool.prepare([(0, 22)], {}, stack) as io:
            assert not io.marks
        assert list(eng.streams.held) == ["a", "b"]
        with pool.prepare([(0, 22)], {}, stack, required=True) as io:
            assert (0, 22) in io.marks
        assert list(eng.streams.held) == ["b"]
    eng.flush_caches()
    assert pool.stats()["free_blocks"] == pool.blocks


@pytest.mark.parametrize("tp", [False, True])
def test_stream_admission_isolates_oversized_part_and_counts_entire_context(tp):
    eng = _engine(tp=tp)
    valid = Plan([1, 2], [[3]], (Read(None),))
    oversized = _part("s", 480)
    assert eng.plan_round([valid, oversized]).count == 1
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        eng.plan_round([oversized])
    assert eng.streams is None
    if tp:
        eng.run_plans([_part("s", 11)])
        eng._model_context = 24
        assert eng.plan_round([_part("s", 1)]).count == 1
        with pytest.raises(WorkspaceCapacityError, match="model context limit"):
            eng.plan_round([_part("s", 2)])


def test_live_capacity_exception_requires_the_exact_captured_graph():
    from flide.backbones.qwen35.graphs import RequestGraphs

    eng = _engine(tp=False)
    graphs = RequestGraphs.__new__(RequestGraphs)
    graphs.bb, graphs.graphs = SimpleNamespace(midloop=None), {}
    eng._diagnostic_graphs = graphs
    large = _part("s", 480)
    part = eng._stream_part(large, preview=True)
    length = graphs.live_shape([part["graph"]])
    assert length is not None
    graphs.graphs["flat", length] = object()
    with pytest.raises(WorkspaceCapacityError):
        eng.plan_round([large])
    graphs.graphs["sflat", length] = object()
    assert eng.plan_round([large]).count == 1
    assert eng.streams is None
    with pytest.raises(WorkspaceCapacityError):
        eng._stream_request(part)


def test_tp_stream_with_no_history_blocks_fails_before_forward():
    eng = _engine(blocks=0)
    with pytest.raises(WorkspaceCapacityError, match="history blocks"):
        eng.plan_round([_part("s", 1)])
    assert eng.plan_round([_part("s", 1, end=True)]).count == 1
    assert eng.streams is None


# SPDX-License-Identifier: Apache-2.0
