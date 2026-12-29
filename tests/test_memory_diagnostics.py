"""Allocator diagnostics stay read-only and report the serving device and graph pool."""
import asyncio
import json
import queue
import threading
from types import SimpleNamespace

import pytest
import torch

from flide.api.server import create_app
from flide.api.frontend import RemoteBatcher, dispatch
from flide.runtime.diagnostics import diagnostics


def engine(device="cuda:1"):
    graphs = SimpleNamespace(graphs={("flat", 128): object(), ("flat", 256): object(),
                                     ("sflat", 128): object()}, pool=(9, 1), failed={("seq", 64)})
    return SimpleNamespace(backbone=SimpleNamespace(device=device), _diagnostic_graphs=graphs,
                           sessions=None, format=SimpleNamespace(name="fake", aliases=(), meta_key="meta"))


@pytest.fixture
def cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("diagnostics must not synchronize, free memory, or reset counters")

    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    values = {"allocated_bytes.all.current": 100, "reserved_bytes.all.current": 400,
              "active_bytes.all.current": 120, "inactive_split_bytes.all.current": 30,
              "allocated_bytes.all.peak": 200, "reserved_bytes.all.peak": 500,
              "num_alloc_retries": 2, "num_ooms": 1}

    def stats(device):
        assert device == 1
        return values

    monkeypatch.setattr(torch.cuda, "memory_stats", stats)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (600, 1024) if device == 1 else forbidden())
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: .5)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", forbidden)
    return monkeypatch


def test_lightweight_stats_do_not_snapshot_or_mutate(cuda):
    result = diagnostics(engine())
    assert result["memory"]["allocated_bytes"] == 100
    assert result["memory"]["reserved_unallocated_bytes"] == 300
    assert result["memory"]["device_used_bytes"] == 424
    assert result["memory"]["oom_count"] == 1
    assert result["memory"]["allocator_limit_bytes"] == 512
    assert result["cuda_graphs"] == {"count": 3, "by_kind": {"flat": 2, "sflat": 1},
                                     "failed_count": 1, "pool_id": [9, 1]}


def test_hit_graph_counters_keep_device_diagnostics(cuda):
    eng = engine()
    eng.hit_graphs = SimpleNamespace(graphs={3: object()}, replays=5, budget_bytes=128,
                                     used_bytes=64, peak_capture_bytes=42, budget_skips=1, capture_failures=0)
    result = diagnostics(eng)
    assert result["memory"]["available"] and result["memory"]["device"] == "cuda:1"
    assert result["cuda_graphs"]["hit_graph_used_bytes"] == 64
    assert result["cuda_graphs"]["hit_graph_budget_skips"] == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_pool_snapshot_filters_device_and_pool(cuda, legacy):
    calls = []

    def snapshot(**kwargs):
        calls.append(kwargs)
        if legacy and kwargs:
            raise TypeError("older snapshot signature")
        return [dict(device=d, segment_pool_id=p, total_size=n, allocated_size=a, active_size=b)
                for d, p, n, a, b in [(1, (9, 1), 80, 20, 30), (1, (9, 1), 40, 10, 20),
                                      (0, (9, 1), 999, 999, 999), (1, (0, 0), 500, 100, 100)]]

    cuda.setattr(torch.cuda, "memory_snapshot", snapshot)
    result = diagnostics(engine(), memory_details=True)
    assert calls[0] == {"mempool_id": (9, 1), "include_traces": False}
    assert len(calls) == (2 if legacy else 1)
    assert result["cuda_graphs"]["pool_memory"] == {
        "source": "allocator_snapshot", "segments": 2, "reserved_bytes": 120,
        "allocated_bytes": 30, "active_bytes": 50, "inactive_bytes": 70}
    assert len(result["cuda_graphs"]["shapes"]) == 3


def test_cpu_does_not_touch_cuda_allocator(cuda):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU diagnostics must not query CUDA")

    cuda.setattr(torch.cuda, "memory_stats", forbidden)
    cuda.setattr(torch.cuda, "mem_get_info", forbidden)
    assert diagnostics(engine("cpu"))["memory"]["available"] is False


def test_stats_endpoint_passes_details_to_serving_batcher(cuda):
    model = engine()

    class Batcher:
        def stats(self, *, memory_details=False):
            return {"requests": 7, **diagnostics(model, memory_details=memory_details)}

    cuda.setattr(torch.cuda, "memory_snapshot", lambda **kwargs: [])
    app = create_app(model, model_name="m", batcher=Batcher())
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/stats")
    result = json.loads(asyncio.run(endpoint(memory_details=True)).body)
    assert result["requests"] == 7
    assert result["cuda_graphs"]["pool_memory"]["reserved_bytes"] == 0
    assert result["memory"]["device"] == "cuda:1"


def test_details_survive_frontend_control_channel(cuda):
    model = engine()
    cuda.setattr(torch.cuda, "memory_snapshot", lambda **kwargs: [])

    class Batcher:
        engine = model

        def _planned(self, n):
            assert n == 0

        def stats(self, *, memory_details=False):
            return diagnostics(model, memory_details=memory_details)

    class Inbox(queue.Queue):
        def get(self):
            value = super().get()
            if value is None:
                raise EOFError
            return value

    family = SimpleNamespace(for_thread=lambda: family)
    requests, replies = queue.Queue(), Inbox()
    worker = threading.Thread(target=dispatch, args=(Batcher(), requests, [replies]), daemon=True)
    worker.start()
    remote = RemoteBatcher(family, 0, [requests], replies, planners=1)
    try:
        assert "pool_memory" not in remote.stats().result(timeout=2)["cuda_graphs"]
        result = remote.stats(memory_details=True).result(timeout=2)
        assert result["cuda_graphs"]["count"] == 3
        assert result["cuda_graphs"]["pool_memory"]["reserved_bytes"] == 0
    finally:
        requests.put(("frontend_exit", 0))
        worker.join(timeout=2)
        replies.put(None)
        remote._planners._pool.shutdown(wait=True)


def test_profile_counts_rows_snapshots_and_maxima_without_retaining_tensors():
    import weakref
    from flide.runtime.memory_profile import MemoryProfile

    profile = MemoryProfile()
    k = torch.zeros((6, 2), dtype=torch.float16)
    v = torch.zeros((6, 3), dtype=torch.float32)
    ref = weakref.ref(k)
    profile.peak("qkv", k, v)
    profile.peak("qkv", v)
    profile.restore(k, v, 2)
    profile.snapshot(k, [v], {0: (k, v)})
    before = profile.stats()
    profile.restore(k, v, 1)
    del k
    assert ref() is None
    assert before["temporary_peak_bytes"]["qkv"] == 96
    assert before["copy_bytes"]["kv_restore"] == 32
    assert profile.copies["kv_restore"] == 48
    assert profile.copies["kv_snapshot"] == 96
    assert profile.copies["gdn_snapshot"] == 24
    assert profile.copies["conv_snapshot"] == 72


@pytest.mark.parametrize("radix", [True, False])
def test_decoder_details_count_fused_storage_once_and_split_marks(radix):
    from flide.runtime.memory_profile import MemoryProfile
    from flide.states import Entry, Views

    model = engine("cpu")
    layer = torch.nn.Linear(3, 4, bias=False)
    model.backbone = SimpleNamespace(
        device="cpu", layers=[layer, torch.nn.Identity()], layer_types=["linear_attention", "full_attention"],
        _w=[{"in": layer.weight[:2]}, {"qkv": torch.zeros(5, dtype=torch.float16)}],
        memory_profile=MemoryProfile())
    mark = {"S": {0: torch.zeros(8, dtype=torch.bfloat16)}, "conv": {0: [torch.zeros(3)]}}
    states = {64: mark}
    kv = Views({1: (torch.zeros(4), torch.zeros(4))}, 32)
    if radix:
        leaf = SimpleNamespace(children={}, mark_states={}, kv_payload=kv)
        node = SimpleNamespace(children={1: leaf}, mark_states=states, kv_payload=None)
        model.sessions = SimpleNamespace(root=SimpleNamespace(children={0: node}))
    else:
        model.sessions = SimpleNamespace(entries={0: Entry([], states, kv)})
    light = diagnostics(model)["memory"]
    assert "decoder" not in light and light["copy_bytes"]["kv_restore"] == 0
    details = diagnostics(model, memory_details=True)["memory"]["decoder"]
    assert details["totals"] == dict(weight_bytes=58, kv_bytes=32, gdn_bytes=16, conv_bytes=12)
    assert details["layers"][0]["kv_bytes"] == details["layers"][1]["conv_bytes"] == 0
    assert json.loads(json.dumps(details)) == details


def test_radix_copy_accounting_tracks_only_cloned_views():
    from flide.runtime.memory_profile import MemoryProfile
    from flide.runtime.radix_arena import _own

    profile = MemoryProfile()
    x = torch.zeros(512)
    assert _own(x, profile) is x
    assert profile.copies["radix_kv_clone"] == 0
    assert _own(x[:8], profile).data_ptr() != x.data_ptr()
    assert profile.copies["radix_kv_clone"] == 32
