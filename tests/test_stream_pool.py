"""Admission and lease lifetimes for segmented requests on a managed backbone."""
import copy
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


def _engine(blocks=32, *, tp=True, streaming=False):
    spec = MemorySpec(torch.float32, (AttentionSpec(0, (1, 8)),),
                      (RecurrentSpec(1, (1, 8, 8), (4, 8)),), ((256, 512, 64),),
                      io_type=GatedDeltaIO, packed_inputs=True)
    size = blocks * spec.block_layout()[0]
    cap = BlockPool.capacity_plan(spec, 1 << 20, None, tokens=128, chunk=0, model_limit=512,
                                  requested=None, stream_bytes=size if tp or streaming else 0)
    pool, replica = [BlockPool(spec, HybridMemoryManager(cap.budget), None) for _ in range(2)]
    assert pool.blocks == (blocks if tp or streaming else 0)
    ws, remote_ws = pool.make_workspace(spec), replica.make_workspace(spec)
    eng = Engine.__new__(Engine)
    eng.format = SimpleNamespace(live_streams=streaming)
    eng._memory_spec = spec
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


@pytest.mark.parametrize("tp", [False, True])
def test_pinned_stream_uses_local_state_and_releases_after_last_part(tp):
    eng = _engine(tp=tp, streaming=True)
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


@pytest.mark.parametrize("tp", [False, True])
def test_failed_live_forward_keeps_committed_snapshot_and_rolls_back(monkeypatch, tp):
    eng = _engine(tp=tp, streaming=True)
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


def test_shared_backbone_can_reclaim_another_engines_idle_stream():
    a = _engine(8, tp=False, streaming=True)
    b = copy.copy(a)  # Same backbone, independent stream tables, as in Engine._join.
    pool = a.runtime_pool
    a.run_plans([_part("same", 11)])
    b.run_plans([_part("same", 11)])
    assert len(pool.streams) == 2 and pool.stats()["free_blocks"] == 0
    assert b.run_plans([_part("same", 1)])[0][0][1] == 23
    with pytest.raises(ValueError, match="went to make room"):
        a.streams.get("same")
    assert len(pool.streams) == 1
    b.flush_caches()
    assert not pool.streams and pool.stats()["free_blocks"] == pool.blocks
    pool.manager.check_invariants()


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


@pytest.mark.parametrize("tp", [False, True])
def test_stream_with_no_history_blocks_fails_before_forward(tp):
    eng = _engine(blocks=0, tp=tp, streaming=True)
    with pytest.raises(WorkspaceCapacityError, match="history blocks"):
        eng.plan_round([_part("s", 1)])
    assert eng.plan_round([_part("s", 1, end=True)]).count == 1
    assert eng.streams is None


def test_admitted_stream_is_protected_from_earlier_budget_eviction():
    eng = _engine(tp=False, streaming=True)
    eng.stream_bytes = 4 * eng.runtime_pool.block_bytes
    eng.run_plans([_part("a", 11)])
    got, _ = eng.run_plans([_part("b", 11), _part("a", 2, end=True)])
    assert [v[1] for v in got] == [12, 23]
    assert list(eng.streams.held) == ["b"]
    eng.memory_manager.check_invariants()


@pytest.mark.parametrize("tp", [False, True])
def test_zero_stream_budget_rejects_only_parts_requiring_retention(tp):
    eng = _engine(tp=tp, streaming=True)
    eng.stream_bytes = 0  # Other uses of the shared pool can still have physical blocks.
    with pytest.raises(WorkspaceCapacityError, match="--stream-cache-gb"):
        eng.run_plans([_part("s", 1)])
    assert eng.streams is None and not eng.runtime_pool.streams
    assert eng.plan_round([_part("s", 1, end=True)]).count == 1
    assert eng.runtime_pool.stats()["free_blocks"] == eng.runtime_pool.blocks
    eng.memory_manager.check_invariants()


@pytest.mark.parametrize("tp", [False, True])
def test_stream_retention_includes_inherited_pages_and_preserves_previous_snapshot(tp):
    eng = _engine(tp=tp, streaming=True)
    pool = eng.runtime_pool
    eng.stream_bytes = pool.required(25) * pool.block_bytes - 1
    eng.run_plans([_part("s", 11)])
    before = eng.streams.get("s")
    # The private writer for 25 tokens fits, but the two inherited pages would
    # put the retained snapshot one byte over the budget.
    assert (pool.required(25) - 22 // pool.rows) * pool.block_bytes < eng.stream_bytes
    invalid = _part("s", 3)
    with pool._reserve(pool.stats()["free_blocks"]):
        with pytest.raises(WorkspaceCapacityError, match="--stream-cache-gb"):
            eng.plan_round([invalid])
    with pytest.raises(WorkspaceCapacityError, match="--stream-cache-gb"):
        eng.run_plans([invalid])
    assert eng.streams.get("s") is before
    assert eng.streams.used == pool.required(22) * pool.block_bytes
    assert pool.stats()["cached_blocks"] == pool.required(22)
    assert eng.run_plans([_part("s", 3, end=True)])[0][0][1] == 23
    assert pool.stats()["free_blocks"] == pool.blocks
    pool.manager.check_invariants()


def test_stream_retention_trims_only_after_all_admitted_continuations():
    eng = _engine(tp=False, streaming=True)
    pool = eng.runtime_pool
    eng.stream_bytes = 8 * pool.block_bytes
    eng.run_plans([_part("a", 11), _part("b", 11)])
    assert eng.streams.used == eng.stream_bytes
    parts = [_part("a", 3), _part("b", 3)]
    assert eng.plan_round(parts).count == 2
    got, _ = eng.run_plans(parts)
    assert [v[1] for v in got] == [23, 23]
    assert list(eng.streams.held) == ["b"]
    assert eng.streams.used == pool.required(25) * pool.block_bytes <= eng.stream_bytes
    with pytest.raises(ValueError, match="went to make room"):
        eng.plan_round([_part("a", 1)])
    assert pool.stats()["cached_blocks"] == pool.required(25)
    pool.manager.check_invariants()


def test_stream_publication_rejects_oversized_checkpoint_before_replacing_old_one():
    from contextlib import ExitStack
    from flide.runtime.session import Entry

    eng = _engine(tp=False, streaming=True)
    pool = eng.runtime_pool
    eng.stream_bytes = 4 * pool.block_bytes
    eng.run_plans([_part("s", 11)])
    previous = eng.streams.get("s")
    with ExitStack() as stack:
        with pool.writable_marks([(0, 25)], {}, stack, required=True, stream=True) as marks:
            target = marks[0, 25][0]
        with pytest.raises(WorkspaceCapacityError, match="--stream-cache-gb"):
            eng.streams.put("s", previous[0], list(range(26)), Entry(range(25), {25: target}, {}))
    assert eng.streams.get("s") is previous and list(pool.streams) == [previous[2].states[22]]
    assert pool.stats()["free_blocks"] == pool.blocks - pool.required(22)
    pool.manager.check_invariants()


def test_stream_writes_reclaim_idle_streams_before_idle_prefixes_and_pin_all_readers():
    from contextlib import ExitStack
    from flide.runtime.radix_arena import RadixKVArena
    from flide.runtime.session import Entry

    eng = _engine(12, tp=False, streaming=True)
    pool = eng.runtime_pool
    pool.cache = RadixKVArena(pool.nbytes, min_tokens=1, final_only=True)
    prefix = list(range(22))
    with ExitStack() as stack:
        with pool.prepare([(0, 22)], {}, stack) as io:
            mark = io.marks[0, 22][0]
        pool.cache.insert(Entry(prefix, {22: mark}, {}))
    eng.run_plans([_part("reader", 11), _part("idle", 11)])
    assert pool.stats()["free_blocks"] == 0
    # Although "reader" is oldest, it is pinned before the first writer runs.
    got, _ = eng.run_plans([_part("new", 11), _part("reader", 1, end=True)])
    assert [v[1] for v in got] == [12, 23]
    assert list(eng.streams.held) == ["new"]
    assert pool.cache.peek_state(prefix) is mark
    # Once all other stream blocks are pinned, fall back to the idle prefix.
    eng.run_plans([_part("another", 11)])
    got, _ = eng.run_plans([_part("new", 1), _part("another", 1, end=True)])
    assert [v[1] for v in got] == [23, 23]
    assert pool.cache.peek_state(prefix) is None
    assert list(eng.streams.held) == ["new"]
    pool.manager.check_invariants()


def test_stream_budget_rejection_does_not_block_next_online_part():
    from flide.runtime.online import Batcher

    eng = _engine(tp=False, streaming=True)
    eng.stream_bytes = 4 * eng.runtime_pool.block_bytes
    eng.run_plans([_part("s", 11)])
    eng.format.for_thread = lambda: eng.format
    batcher = Batcher(eng, planners=1)
    batcher._planned(2)
    invalid = batcher.forward(_part("s", 3))
    valid = batcher.forward(_part("s", 1, end=True))
    with pytest.raises(WorkspaceCapacityError, match="--stream-cache-gb"):
        invalid.result(timeout=3)
    assert valid.result(timeout=3)[0][1] == 23
    assert batcher.memory_rejections == 1 and batcher.memory_waits == batcher.runtime_capacity_errors == 0
    assert not eng.runtime_pool.streams
    eng.memory_manager.check_invariants()


# SPDX-License-Identifier: Apache-2.0
