"""Admission and lease lifetimes for segmented requests on a managed backbone."""
import copy
import os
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
    graphs.graphs["live", length] = object()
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


@pytest.fixture
def live_capture(monkeypatch):
    """Use real admission, staging selection and warmup decisions without a GPU."""
    from contextlib import nullcontext
    from flide.backbones.qwen35 import graphs

    class Graph:
        pass

    eng = _engine(tp=False, streaming=True)
    g = graphs.RequestGraphs.__new__(graphs.RequestGraphs)
    g.bb, g.device, g.pool = SimpleNamespace(midloop=None), torch.device("cpu"), object()
    g.graphs, g.failed, g.live = {("flat", 128): Graph()}, set(), None
    g.P = g.pos_start = g.lens = g.clen = g.clen2 = torch.zeros(1)
    calls, failures = [], set()

    def stage(reqs, length, *, targets):
        assert targets == [None] and reqs[0][2:] == (None, 0, None)

    def body(length, *, sess, live):
        assert sess and live is g.live
        calls.append((live.pool.blocks, length))
        if calls[-1] in failures:
            raise RuntimeError("simulated live capture failure")

    g._stage_sflat, g._flat = stage, body
    monkeypatch.setattr(graphs, "capturing", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    eng._diagnostic_graphs = g
    eng.backbone.request_graphs = lambda: g
    return eng, g, calls, failures


def test_live_profile_samples_two_shapes_and_warms_missing_shapes_on_binding(live_capture):
    import weakref

    eng, g, calls, _ = live_capture
    pool = eng.runtime_pool
    g.capture_live(eng._memory_spec, max_tokens=310)
    assert g.graph_plan.sampled == (("live", 320), ("live", 256))
    assert calls == [(1, 320), (1, 320), (1, 256), (1, 256)]
    probe = weakref.ref(g.live.pool)
    old = [weakref.ref(g.graphs[key]) for key in g.graph_plan.sampled]
    table = g.live
    g.lock_capture()
    g.bind_live(pool)
    assert probe() is None and all(graph() is None for graph in old)
    assert g.live is table and g.live.pool is pool
    # Sampled rungs can record immediately. New rungs need both an eager
    # forward for kernel initialization and the forward inside capture.
    assert calls[4:] == [(pool.blocks, n) for n in (320, 256, 192, 192, 128, 128)]
    assert set(g.graphs) == {("flat", 128), ("live", 128), ("live", 192), ("live", 256), ("live", 320)}
    g.bind_live(pool)
    assert not g.capture(("live", 384)) and len(calls) == 10


@pytest.mark.parametrize("all_failed", [False, True])
def test_failed_live_binding_falls_back_to_packed_without_late_capture(live_capture, all_failed):
    eng, g, calls, failures = live_capture
    pool = eng.runtime_pool
    g.capture_live(eng._memory_spec, max_tokens=256)
    failures.update((pool.blocks, n) for n in ((128, 192, 256) if all_failed else (128,)))
    g.lock_capture()
    g.bind_live(pool)
    assert (g.live is None) == all_failed
    assert ("flat", 128) in g.graphs and ("live", 128) not in g.graphs
    before = len(calls)
    assert eng.run_plans([_part("s", 11)])[0][0][1] == 12
    assert eng.live_paths == {"packed": 1, "graph": 0} and len(calls) == before
    pool.manager.check_invariants()


def test_empty_history_pool_releases_live_probes(live_capture):
    eng, g, calls, _ = live_capture
    g.capture_live(eng._memory_spec, max_tokens=128)
    g.lock_capture()
    g.bind_live(_engine(blocks=0).runtime_pool)
    assert g.live is None and set(g.graphs) == {("flat", 128)}
    assert calls == [(1, 128), (1, 128)]


def test_failed_probe_and_unfunded_shape_are_not_retried_in_serving(live_capture):
    eng, g, calls, failures = live_capture
    failures.add((1, 256))
    g.capture_live(eng._memory_spec, max_tokens=256)
    assert g.graph_plan.sampled == (("live", 192),)
    g.graph_plan.reserve(0)
    g.lock_capture()
    g.bind_live(eng.runtime_pool)
    assert set(g.graphs) == {("flat", 128), ("live", 192)}
    assert g.graph_plan.skipped == 1
    eng.run_plans([_part("s", 11)])
    assert eng.live_paths == {"packed": 1, "graph": 0}
    assert calls == [(1, 256), (1, 192), (1, 192), (eng.runtime_pool.blocks, 192)]


def test_graph_only_admission_pins_and_writes_without_packed_scratch():
    from flide.backbones.qwen35.graphs import RequestGraphs

    eng = _engine(blocks=128, tp=False, streaming=True)
    graphs = RequestGraphs.__new__(RequestGraphs)
    graphs.bb, graphs.graphs = SimpleNamespace(midloop=None), {}
    eng._diagnostic_graphs = graphs
    eng.backbone.request_graphs = lambda: graphs
    first = _part("s", 11)
    eng.run_plans([first])  # missing graph executes packed, using the same writer
    previous = eng.streams.get("s")
    big = _part("s", 400)
    part = eng._stream_part(big, preview=True)
    length = graphs.live_shape([part["graph"]])
    graphs.graphs["live", length] = object()
    request, = eng.plan_round([big]).requests
    assert request.packed is None and request.mark is previous[2].states[22]
    assert request.stream_blocks == eng.runtime_pool.required(422) - 22 // eng.runtime_pool.rows

    def fail(parts, *, targets):
        assert not request.mark.idle() and targets[0].position == 422
        raise RuntimeError("replay failed")

    graphs.run_live = fail
    with pytest.raises(RuntimeError, match="replay failed"):
        eng.run_plans([big])
    assert eng.streams.get("s") is previous
    assert eng.runtime_pool.stats()["cached_blocks"] == len(request.mark.blocks)
    assert not eng.memory_manager.busy_count()
    eng.memory_manager.check_invariants()


@pytest.mark.parametrize("tail", [0, 3])
def test_graph_stages_ids_and_only_copies_valid_tail_rows(tail):
    from flide.backbones.qwen35.live import LiveTable
    from flide.runtime.memory.checkpoint import StreamCheckpoint
    from flide.runtime.memory_profile import MemoryProfile

    pool = _engine().runtime_pool
    profile = pool.memory_profile = MemoryProfile()
    rows = pool.rows
    table = LiveTable(pool, 2, 512, 128)
    pool.storage.zero_()
    pool.storage[6].fill_(7)
    pool.storage[2].fill_(9)
    before = pool.storage.clone()
    start = rows + tail
    source = StreamCheckpoint(pool, start, None, (1, 6, 2) if tail else (1, 6))
    target = StreamCheckpoint(pool, start + 1, None, (3, 6, 4))
    target.shared_blocks = 1
    entry = SimpleNamespace(states={start: source})
    parts = [(range(start + 2), [], None, entry, start, start + n) for n in (1, 2)]
    table.stage(parts, [target, None], [0, 1], [3, 4])
    assert table.mapping.tolist() == [[1, 1, 3, 0]]
    assert table.dest.tolist() == [2, -1, -1, -1, -1, -1]
    assert table.table[:9].tolist() == [9, start + 1, 3, 11, start, 1, 0, 0, 0]
    assert table.table[9:12 + bool(tail)].tolist() == [6, 4, 6] + ([2] if tail else [])
    for plane in pool.kv[0]:
        assert torch.equal(plane[4, :tail], plane[2, :tail])
        assert not plane[4, tail:].any()
    assert torch.equal(pool.storage[:4], before[:4]) and torch.equal(pool.storage[5:], before[5:])
    assert profile.copies["kv_cow"] == tail * sum(x[0, 0].nbytes for x in pool.kv[0])
    assert sum(profile.copies.values()) == profile.copies["kv_cow"]
    table.stage(parts[1:], [None], [0], [2])
    assert table.dest.eq(-1).all() and table.windows.eq(-1).all()
    assert sum(profile.copies.values()) == profile.copies["kv_cow"]


@pytest.mark.parametrize("invariant,tree", [(False, False), (True, False), (False, True)])
@pytest.mark.skipif(not torch.cuda.is_available() or not os.getenv("FLIDE_TEST_KNOWLINE"),
                    reason="requires CUDA and a local hybrid checkpoint")
def test_live_graph_and_packed_roundtrip_without_dense_snapshots(monkeypatch, invariant, tree):
    from flide import settings
    from flide.formats.base import Format
    from flide.runtime.memory.checkpoint import StreamCheckpoint

    monkeypatch.setattr(settings, "batch_invariant", invariant)
    monkeypatch.setattr(Format, "live_streams", True)
    monkeypatch.setenv("FLIDE_MEMORY_PROFILE", "1")
    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0",
                 capture=128, budget=512, prefill_chunk=128, session_cache_gb=.2,
                 backbone_options={"cuda_graphs": True}, session_mark_dtype="bf16" if tree else "fp32",
                 experimental_prefix_tree=tree, batch_invariant=invariant)
    graphs = eng._diagnostic_graphs
    assert ("live", 128) in graphs.graphs and graphs.live.pool is eng.runtime_pool
    assert not graphs.capture(("sflat", 128)) and not graphs.capture(("live", 256))
    assert graphs.sess is None and not graphs.K and not graphs.S
    # Exercise both directions with two independent streams, including shared pages and COW.
    def run(prefix):
        values = []
        for n, layer, end in ((100, None, False), (1, 1, False), (3, None, False), (1, None, True)):
            parts = [_part(prefix + key, n, layer=layer, end=end) for key in ("a", "b")]
            parts[1].suffixes[0][-1] = 821
            out, _ = eng.run_plans(parts)
            values.append([x[0] for x in out])
            if not end and prefix == "pool":
                entry = eng.streams.get("poola")[2]
                assert not entry.kv and isinstance(entry.states[len(entry.tokens)], StreamCheckpoint)
            if tree and not end and prefix == "dense":
                # The legacy reference always stores FP32. Round the saved
                # recurrent states at exactly the same BF16 boundaries.
                with torch.inference_mode():
                    for key in ("a", "b"):
                        entry = eng.streams.get(prefix + key)[2]
                        for state in entry.states[len(entry.tokens)]["S"].values():
                            state.copy_(state.bfloat16())
        return values

    profile = eng.runtime_pool.memory_profile
    with monkeypatch.context() as patch:
        patch.setattr(graphs, "_sflat_entry", lambda *a, **kw: pytest.fail("dense snapshot allocated"))
        actual = run("pool")
    assert eng.live_paths == {"graph": 6, "packed": 2}
    assert graphs.sess is None and not graphs.K and not graphs.S
    pool = eng.runtime_pool
    copied_rows = 2 * (111 % pool.rows + 112 % pool.rows)
    assert profile.copies["kv_cow"] == copied_rows * sum(t[0, 0].nbytes for pair in pool.kv.values() for t in pair)
    assert sum(profile.copies.values()) == profile.copies["kv_cow"]
    if invariant:
        # Different launch sizes are bit comparable only in invariant mode.
        monkeypatch.setattr(eng.backbone, "request_graphs", lambda: None)
        monkeypatch.setattr(eng, "_diagnostic_graphs", None)
        expected = run("packed")
        assert eng.live_paths == {"graph": 6, "packed": 10}
    else:
        # Use the legacy graph as a same-shape reference in a separate stream store.
        monkeypatch.setattr(eng, "_uses_stream_pool", lambda: False)
        monkeypatch.setattr(eng, "streams", None)
        monkeypatch.setattr(graphs, "capture_locked", False)
        assert graphs.capture(("sflat", 128))
        expected = run("dense")
        assert profile.copies["kv_restore"] > 0 and profile.copies["gdn_restore"] > 0
    for left, right in zip(actual, expected):
        torch.testing.assert_close(torch.tensor(left), torch.tensor(right), rtol=0, atol=0)
    torch.cuda.synchronize()
    eng.memory_manager.collect()
    assert eng.runtime_pool.stats()["free_blocks"] == eng.runtime_pool.blocks
    eng.memory_manager.check_invariants()


# SPDX-License-Identifier: Apache-2.0
