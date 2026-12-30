"""Sampling, KV sizing and replay-only dispatch for prefix hit graphs."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from flide.backbones import graph_plan
from flide.backbones.graph_plan import GraphPlan
from flide.backbones.pack import Job, PACKED_INPUT_BYTES, pack
from flide.backbones.qwen35 import prefix_hit_graphs as hits
from flide.backbones.qwen35.gdn_io import GatedDeltaIO
from flide.formats.base import Read
from flide.runtime.memory import AttentionSpec, MemorySpec, RecurrentSpec
from flide.runtime.memory.checkpoint import PrefixCheckpoint
from flide.runtime.memory.workspace import LayerWorkspace
from flide.states import Entry

MiB = 1 << 20


@pytest.mark.parametrize("retain", [True, False])
def test_estimate_counts_resident_samples_once_and_replaces_discarded_probes(monkeypatch, retain):
    free = 128 * MiB
    attempts = []
    monkeypatch.setattr(graph_plan, "_memory", lambda device: (free, 0, 0))

    def record(n):
        nonlocal free
        attempts.append(n)
        free -= (30 if n == 16 else 4) * MiB
        return True

    plan = GraphPlan("cpu", [16, 8, 4, 2, 1], retain=retain)
    plan.profile(record)
    assert attempts == [16, 8] and plan.sampled == (16, 8)
    assert plan.estimate_bytes == 46 * MiB
    assert plan.additional_bytes == (12 if retain else 46) * MiB
    plan.bind(record)
    assert attempts[2:] == [16, 8, 4, 2, 1]
    with pytest.raises(RuntimeError):
        plan.bind(record)
    with pytest.raises(RuntimeError):
        plan.profile(record)


def test_session_graphs_can_exceed_estimate_with_free_memory(monkeypatch):
    free = 128 * MiB
    recorded = set()
    monkeypatch.setattr(graph_plan, "_memory", lambda device: (free, 0, 0))

    def capture(n):
        nonlocal free
        free -= 3 * MiB if n >= 4 else 7 * MiB
        recorded.add(n)
        return True

    plan = GraphPlan("cpu", (8, 4, 2, 1))
    plan.profile(capture)
    recorded.clear()
    plan.bind(capture, discard=recorded.remove)
    assert recorded == {8, 4, 2, 1} and plan.skipped == 0
    assert plan.used_bytes == 20 * MiB > plan.budget_bytes


def test_retain_transient_floor_on_real_binding(monkeypatch):
    snapshots = iter([96, 80, 80, 76, 60, 44, 60])
    monkeypatch.setattr(graph_plan, "_memory", lambda device: (next(snapshots) * MiB, 0, 0))
    plan = GraphPlan("cpu", (8, 4))
    plan.profile(lambda _: True)
    plan.reserve(0, floor=48 * MiB)
    dropped = []
    plan.bind(lambda _: True, discard=dropped.append)
    assert dropped == [8] and plan.skipped == 2
    assert plan.used_bytes == 0 and plan.peak_capture_bytes == 16 * MiB


@pytest.mark.parametrize("delayed_release", [False, True])
def test_only_discard_until_floor_is_restored(monkeypatch, delayed_release):
    free = 100 * MiB
    monkeypatch.setattr(graph_plan, "_memory", lambda device: (free, 0, 0))
    plan = GraphPlan("cpu", (8, 4, 2, 1), retain=False)
    plan.profile(lambda _: True)
    plan.reserve(8 * MiB, floor=80 * MiB)
    kept, dropped = [], []

    def capture(n):
        nonlocal free
        kept.append(n)
        free -= (16 if n == 2 else 3) * MiB
        return True

    def discard(n):
        nonlocal free
        assert kept.pop() == n
        dropped.append(n)
        if not delayed_release or len(dropped) == 2:
            free += 16 * MiB

    plan.bind(capture, discard=discard)
    assert kept == ([8] if delayed_release else [8, 4])
    assert dropped == ([2, 4] if delayed_release else [2])
    assert plan.skipped == 4 - len(kept)
    assert plan.used_bytes == 6 * MiB
    assert free >= 80 * MiB


@pytest.fixture
def scenario(monkeypatch):
    pool = SimpleNamespace(block_bytes=256, workspace_blocks=0, device="cpu", layers={0: 0},
                           rows=64, blocks=8, storage=torch.empty(8, 256))
    ws = LayerWorkspace("cpu", 16384, pool, ((64, 0, 0),), packed_inputs=True,
                        input_tokens=16, index_bytes=16)
    graphs = hits.PrefixHitGraphs()
    state = SimpleNamespace(free=128 * MiB, growth=8 * MiB, error=None, pools=[], eager=0, graphs=graphs)
    shared_output = torch.zeros(16, dtype=torch.long)
    spec = MemorySpec(torch.bfloat16, (AttentionSpec(1, (1, 8)),),
                      (RecurrentSpec(0, (1, 8, 8), (4, 16)),), workspace=ws.layout, packed_inputs=True)

    def capture(graph, handle, mode):
        state.pools.append(handle)
        state.graph = graph
        return nullcontext()

    def forward(batch):
        io = batch.cache["state_io"]
        if not batch.cache.get("hit_graph"):
            io.packed(batch, ws)
            state.eager += 1
            return {0: batch.input_ids.clone()}
        if "attn" not in batch.cache:
            batch.cache["attn"] = True
        else:
            pytest.fail("capture reused stale attention ranges from warmup")
        result = shared_output[:batch.n_tokens]
        if hasattr(state, "graph"):
            if state.error:
                raise state.error("capture failed")
            state.free -= state.growth
            state.graph.replay = lambda: result.copy_(batch.input_ids)
            del state.graph
        return {0: result}

    bb = SimpleNamespace(device="cpu", layer_workspace=ws, forward=forward, _gdn_layout=lambda batch: {})
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", SimpleNamespace)
    monkeypatch.setattr(hits, "capturing", capture)
    monkeypatch.setattr(graph_plan, "_memory", lambda device: (state.free, 0, 0))

    def run(n, token=7):
        mark = PrefixCheckpoint(pool, 128, None, (0, 7, 3))
        entry = Entry([1] * 128, {128: mark}, {})
        job = Job(entry.tokens, [[token] * n], [(Read(None),)], start=128, resume=entry)
        with ws.borrow(n, 0):
            batch = pack([job], "cpu", indexed_context=True, input_buffer=ws.input_buffer(n * PACKED_INPUT_BYTES))
            io = batch.cache["state_io"] = GatedDeltaIO(pool, [mark], {})
            result = graphs.run(bb, batch, io)
            assert batch.jobs and batch.resumes and not batch.saved and io.reads == {mark: 0}
            assert "hit_graph" not in batch.cache
            assert result[0].tolist() == [token] * n
            return result[0]

    state.run = run
    state.bb = bb
    graphs.profile(bb, spec, 8)
    assert graphs.graph_plan.sampled == (8, 4) and not graphs.graphs
    assert len(state.pools) == 2 and bb.layer_workspace is ws
    return state


def test_first_hit_replays_and_preserves_outputs_across_shapes(scenario):
    s, g = scenario, scenario.graphs
    g.bind(s.bb)
    assert tuple(g.graphs) == (8, 4, 2, 1)
    assert s.pools[0] is s.pools[1] and s.pools[0] is not s.pools[2]
    assert all(pool is s.pools[2] for pool in s.pools[2:])
    first, second = s.run(8), s.run(4, 9)
    s.run(8, 42)
    assert first.tolist() == [7] * 8 and second.tolist() == [9] * 4
    assert g.replays == 3 and g.used_bytes == g.budget_bytes == 32 * MiB
    for _ in range(3):
        s.run(3)
    assert s.eager == 3 and len(s.pools) == 6


@pytest.mark.parametrize("free", [0, 7])
def test_unfunded_graphs_never_record_at_request_time(scenario, free):
    s, g = scenario, scenario.graphs
    g.graph_plan.reserve(free * MiB)
    g.bind(s.bb)
    for _ in range(3):
        s.run(8)
    assert s.eager == 3 and g.budget_skips == 4 and len(s.pools) == 2


def test_partial_budget_keeps_only_funded_shapes(scenario):
    s, g = scenario, scenario.graphs
    assert g.graph_plan.reserve(31 * MiB) == 24 * MiB
    g.bind(s.bb)
    assert tuple(g.graphs) == (8, 4, 2) and g.budget_skips == 1
    s.run(8)
    s.run(1)
    assert g.replays == s.eager == 1 and len(s.pools) == 5


def test_binding_stops_before_crossing_serving_floor(scenario):
    s, g = scenario, scenario.graphs
    s.growth = 16 * MiB
    g.graph_plan.reserve(32 * MiB, floor=s.free - 39 * MiB)
    g.bind(s.bb)
    assert g.used_bytes == g.budget_bytes == 32 * MiB
    assert tuple(g.graphs) == (8, 4) and g.budget_skips == 2
    assert len(s.pools) == 4
    s.run(8)
    s.run(2)
    assert g.replays == s.eager == 1


def test_underestimated_graphs_still_replay_with_headroom(scenario):
    s, g = scenario, scenario.graphs
    s.growth = 17 * MiB
    g.bind(s.bb)
    s.run(8)
    s.run(1)
    assert g.used_bytes == 68 * MiB and g.budget_bytes == 32 * MiB
    assert g.budget_skips == g.graph_plan.skipped == 0
    assert len(g.graphs) == 4 and g.replays == 2 and s.eager == 0


def test_capture_oom_keeps_earlier_graphs_and_stops(scenario, monkeypatch):
    s, g = scenario, scenario.graphs
    record = g._record

    def run(bb, n):
        if n == 4:
            s.error = torch.OutOfMemoryError
        return record(bb, n)

    monkeypatch.setattr(g, "_record", run)
    g.bind(s.bb)
    assert tuple(g.graphs) == (8,) and g.budget_skips == 2
    assert g.capture_failures == 1 and g.graph_plan.failed == {4}
    s.error = None
    s.run(8)
    s.run(4)
    assert g.replays == s.eager == 1


@pytest.mark.parametrize("error", [RuntimeError, torch.OutOfMemoryError])
def test_startup_failure_does_not_retry_during_inference(scenario, error):
    s, g = scenario, scenario.graphs
    s.error = error
    g.bind(s.bb)
    attempts = len(s.pools)
    assert not g.graphs and g.capture_failures
    s.error = None
    for _ in range(3):
        s.run(8)
    assert len(s.pools) == attempts and not g.replays and s.eager == 3
