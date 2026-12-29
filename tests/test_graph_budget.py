"""Ordinary CUDA graph capacity is frozen before runtime profiling, including on TP workers."""
from contextlib import nullcontext
import threading
from types import SimpleNamespace

import pytest
import torch

from flide import settings
from flide.backbones.base import FlatGraphs
from flide.backbones.gemma4.graphs import GemmaGraphs
from flide.backbones.qwen2.graphs import Qwen2Graphs
from flide.backbones.qwen2.session_graphs import SessionGraphs
from flide.backbones.qwen35.graphs import RequestGraphs
from flide.backbones.qwen4.graphs import Qwen4Graphs
from flide.runtime import engine, online
from flide.runtime.memory.tp import worker_memory
from flide.runtime.tp import TPBackbone


class _Graphs(FlatGraphs):
    flat_max = 8192

    def __init__(self):
        self.graphs = {}
        self.calls = []

    def flat_graph_key(self, items):
        return "graphs", items[0]

    def capture_flat(self, max_tokens=None):
        self.calls.append(("flat", max_tokens))
        self.graphs[max_tokens or self.flat_max] = object()

    def capture_graph_key(self, key):
        pytest.fail("TP may not capture a late shape")

    def capture_all(self, max_tokens=None):
        pass

    def warm_sessions(self, max_tokens):
        self.calls.append(("sessions", max_tokens))

    def run_flat(self, items):
        return items[0]


@pytest.fixture(autouse=True)
def ordinary_products(monkeypatch):
    monkeypatch.setattr(settings, "batch_invariant", False)


@pytest.mark.parametrize("capture", [False, 128])
@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
def test_engine_locks_only_managed_graphs_before_sampling(monkeypatch, capture, device):
    class Family:
        name, dtype, backbones, backbone_options = "demo", "bfloat16", (), {}
        merge_lora, whole_stream = False, 0
        run_dir = staticmethod(lambda path: path)

        def __init__(self, *a, **kw):
            pass

        def load_heads(self, bb):
            return {}

    def noop(*a, **kw):
        pass

    graphs = _Graphs()
    spec = SimpleNamespace(workspace=((128, 0, 0),), attention=(1,))
    bb = SimpleNamespace(device=device, dtype=torch.bfloat16, memory_spec=lambda _: spec,
                         request_graphs=lambda: graphs)
    monkeypatch.setattr(engine.platforms, "get", noop)
    monkeypatch.setattr(engine.backbones, "get", lambda _: SimpleNamespace(load=lambda *a, **k: bb))
    monkeypatch.setattr(engine.formats, "detect", lambda *_: Family)
    monkeypatch.setattr(engine, "resolve_model", lambda path: path)
    monkeypatch.setattr(engine, "model_config", lambda _: SimpleNamespace(model_type="qwen2"))
    for name in ("eager_tokens", "check_cuda", "check_torch", "refuse_length_rope", "refuse_quantization"):
        monkeypatch.setattr(engine, name, noop)
    monkeypatch.setattr(engine, "_gib", lambda _: (0, 0, 0))
    monkeypatch.setattr(engine.gpu, "choose_blas", noop)
    monkeypatch.setattr(engine, "launcher", SimpleNamespace(install=noop, older=noop))
    monkeypatch.setattr(engine, "kcache", SimpleNamespace(seed=noop, tune=noop, no_bundle=noop, progress=noop))
    monkeypatch.setattr(torch.cuda, "empty_cache", noop)

    def profile(*args):
        assert graphs.capture_locked
        graphs.calls.append(("profile", None))

    monkeypatch.setattr(engine.Engine, "_plan_runtime_pool", profile)
    monkeypatch.setattr(engine.Engine, "warmup", noop)
    engine.Engine("demo", device=device, capture=capture, budget=512, experimental_prefix_tree=device != "cpu")
    if device == "cpu":
        assert not graphs.capture_locked
        assert graphs.calls == ([("flat", capture)] if capture else [])
        return
    before = [("flat", capture), ("sessions", capture)] if capture else []
    assert graphs.calls == before + [("profile", None)]


@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize("explicit", [None, 256])
def test_online_budget_is_not_expanded_after_profiling(monkeypatch, locked, explicit):
    graphs = _Graphs()
    if locked:
        graphs.lock_capture()
    bb = SimpleNamespace(request_graphs=lambda: graphs)
    eng = SimpleNamespace(backbone=bb, budget=512, sessions=None)
    monkeypatch.setattr(online, "PlannerPool", lambda *_: None)
    monkeypatch.setattr(online.Batcher, "_loop", lambda self: None)
    batcher = online.Batcher(eng, max_round_tokens=explicit)
    assert batcher.max_round_tokens == (explicit or (eng.budget if locked else graphs.flat_max))
    assert graphs.calls == ([] if locked else [("flat", None)])


def test_tp_lock_reaches_every_rank_and_late_requests_need_no_control_traffic():
    local, remote = _Graphs(), _Graphs()
    peer = SimpleNamespace(request_graphs=lambda: remote)
    control, replays = [], []

    def exchange(name, args, local):
        control.append((name, args))
        return local(), [worker_memory(peer, name, *args)]

    link = SimpleNamespace(lock=threading.RLock(), exchange=exchange,
                           send=lambda target, name, args, kwargs: replays.append(name))
    graphs = TPBackbone(SimpleNamespace(request_graphs=lambda: local), link).request_graphs()
    graphs.capture_flat(max_tokens=128)
    graphs.lock_capture()
    assert local.capture_locked and remote.capture_locked
    count = len(control)
    assert graphs.run_flat([128]) == 128
    assert graphs.run_flat([256]) is None
    graphs.capture_flat()
    assert replays == ["run_flat"] and len(control) == count
    assert local.calls == remote.calls == [("flat", 128)]


@pytest.mark.parametrize("kind", [RequestGraphs, Qwen4Graphs])
def test_unseen_qwen_shape_falls_back_without_body_or_buffer_allocation(kind):
    graphs = kind.__new__(kind)
    graphs.graphs = {}
    graphs.bb = SimpleNamespace(causal_len=8, midloop=None)
    graphs.lock_capture()
    items = [(list(range(64)), [[66, 67]])]
    key = graphs.flat_graph_key(items)
    assert key[1][1] == 128
    assert graphs.run_flat(items) is None
    assert not graphs.capture(("branch", 2, 16))
    graphs.graphs[key[1]] = SimpleNamespace(replay=lambda: None)
    graphs.out_flat = torch.tensor([123])
    graphs._stage_flat = lambda *_: None
    assert graphs.run_flat(items).item() == 123


def test_gemma_ordinary_and_block_shapes_are_separate():
    g = GemmaGraphs.__new__(GemmaGraphs)
    g.graphs, g.bgraphs, g.igraphs = {64: object()}, {}, {}
    g.failed, g.bfailed, g.ifailed = set(), set(), set()
    g.lock_capture()
    assert g.capture(64)
    assert not g.capture(128)
    assert not g.capture(64, blocks=True)
    assert not g.capture(64, blocks=True, images=True)


@pytest.mark.parametrize("limited", [False, True])
def test_gemma_samples_both_families_then_binds_once_within_budget(limited):
    g = GemmaGraphs.__new__(GemmaGraphs)
    cold, real = object(), object()
    g.bb = SimpleNamespace(device="cpu", kv_arena=lambda _: cold)
    g.sgraphs, g.sfailed = {}, set()
    g.sb = None
    g.window, g.ladder = 1024, (64, 128, 192, 256, 512)
    attempts = []

    def capture(shape, *, warmup=True):
        attempts.append((g.store, shape, warmup))
        if shape != ("fs", 64, 1024):
            g.sgraphs[shape] = g.store
            return True
        return False

    g._capture_s = capture
    g.warm_sessions(max_tokens=256)
    plan = g.graph_plan
    assert plan.sampled == (("s", 256, 16384, 4096), ("fs", 256, 4096))
    assert attempts == [(cold, shape, True) for shape in plan.sampled]
    assert len(plan.shapes) > 2 and all(s[1] <= 256 for s in plan.shapes)
    if limited:
        plan.reserve(0)
    g.lock_capture()
    g.set_store(real, SimpleNamespace())
    expected = plan.sampled if limited else plan.shapes
    assert attempts[2:] == [(real, shape, shape not in plan.sampled) for shape in expected]
    assert plan.skipped == len(plan.shapes) - len(expected)
    assert set(g.sgraphs) == set(expected) - {("fs", 64, 1024)}
    assert all(v is real for v in g.sgraphs.values())
    for missing in (("fs", 512, 1024), ("fs", 64, 1024)):
        g.sflat_shape = lambda _: missing
        assert g.run_sflat([([1], [[2]], None, 0, 1)]) is None
    assert len(attempts) == 2 + len(expected)


@pytest.mark.parametrize("failed_samples", [0, 1, 2])
def test_qwen2_samples_then_binds_without_losing_ordinary_or_full_reads(monkeypatch, failed_samples):
    g = Qwen2Graphs.__new__(Qwen2Graphs)
    cold, real = object(), object()
    g.backbone = SimpleNamespace(kv_arena=lambda _: cold)
    g.graphs = {g._flat_key(32): object(), g._flat_key(32, True): object()}
    g.failed = set()
    g.device, g.lock = "cpu", threading.Lock()
    g.done = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=lambda _: None))

    def init(self, graphs, store, sessions):
        self.graphs, self.store, self.cache = graphs, store, sessions
        self.indices = object()

    monkeypatch.setattr(SessionGraphs, "__init__", init)
    attempts = []

    def record(key, *args, warmup):
        attempts.append((g.sessions.store, key[:2], warmup))
        if len(attempts) > failed_samples and key[:2] != (32, 512):
            g.graphs[key] = g.sessions.store
            return g.sessions.store

    g._record = record
    g.warm_sessions(max_tokens=256)
    indices = g.sessions.indices
    plan = g.graph_plan
    assert plan.shapes[:2] == ((256, 16384), (256, 512))
    assert attempts == [(cold, shape, True) for shape in plan.shapes[:2]]
    assert plan.sampled == plan.shapes[failed_samples:2]
    assert len(plan.shapes) > 2 and all(s[0] <= 256 for s in plan.shapes)
    g.lock_capture()
    g.set_store(real, object())
    bound = plan.shapes[failed_samples:] if plan.sampled else ()
    assert attempts[2:] == [(real, shape, shape not in plan.sampled) for shape in bound]
    captured = {(*shape, False) for shape in bound if shape != (32, 512)}
    assert g.sessions.indices is indices and all(g.graphs[k] is real for k in captured)
    assert len(g.graphs) == len(captured) + 2
    assert g._capture(32) is not None and g._capture(32, full=True) is not None
    assert g._capture(96) is None and g.run_flat([([1] * 60, [[2]], None)]) is None
    assert g.run_sflat([([1], [[2]], None, 0, 1)]) is None
    assert len(attempts) == 2 + len(bound)


@pytest.mark.parametrize("kind", [Qwen2Graphs, GemmaGraphs])
def test_optional_session_buffers_do_not_block_packed_execution(kind, monkeypatch):
    def allocation_failure(*_):
        raise torch.OutOfMemoryError("session buffer")

    g = kind.__new__(kind)
    bb = SimpleNamespace(device="cpu", kv_arena=allocation_failure)
    g.graph_plan, g.sessions = None, None
    if kind is GemmaGraphs:
        g.bb, g.store = bb, None
        g.sgraphs, g.sfailed = {}, set()
        g.window, g.ladder = 1024, (64, 128)
        g.bmax, g.best = 16, None
    else:
        g.backbone, g.device, g.lock = bb, "cpu", threading.Lock()
        g.graphs, g.failed = {}, set()
        g.done = SimpleNamespace(synchronize=lambda: None)
        monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=lambda _: None))
    g.warm_sessions(max_tokens=128)
    assert g.graph_plan is None
    g.lock_capture()
    g.set_store(object(), object())
    assert g.run_sflat([([1], [[2]], None, 0, 1)]) is None
