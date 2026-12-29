"""Cross-rank graph negotiation without a CUDA runtime."""
import multiprocessing as mp
import threading
from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from flide import settings
from flide.backbones.base import FlatGraphs
from flide.backbones.gemma4.graphs import GemmaGraphs
from flide.backbones.qwen2.graphs import Qwen2Graphs
from flide.backbones.qwen35.graphs import RequestGraphs
from flide.runtime.memory.tp import worker_memory
from flide.runtime.tp import TPBackbone, _Link


class _Graphs(FlatGraphs):
    def __init__(self, *ready, fail=False):
        self.graphs = dict.fromkeys(ready)
        self.fail = fail
        self.captures = []
        self.replays = []

    def flat_graph_key(self, items, media=None):
        return "graphs", ("media" if media else "flat", items[0])

    def capture_graph_key(self, key):
        self.captures.append(key)
        if not self.fail:
            self.graphs[key[1]] = object()

    def run_flat(self, items, **options):
        key = self.flat_graph_key(items, **options)
        assert key[1] in self.graphs
        self.replays.append(key)
        return key


@contextmanager
def _shards(local, remote):
    parent, child = mp.Pipe()
    peer = SimpleNamespace(request_graphs=lambda: remote)
    link = _Link([parent], [], timeout=2)
    bb = TPBackbone(SimpleNamespace(request_graphs=lambda: local), link)
    control = []

    def worker():
        try:
            while (call := child.recv()) is not None:
                target, name, args, kwargs = call
                if target == "memory":
                    control.append((name, args))
                    try:
                        result = worker_memory(peer, name, *args)
                    except Exception as exc:
                        child.send(("error", str(exc)))
                    else:
                        child.send(("ok", result))
                else:
                    assert target == "graphs"
                    getattr(remote, name)(*args, **kwargs)
        except EOFError:
            pass

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        yield bb, control
    finally:
        link.close()
        thread.join(timeout=2)
        child.close()
        assert not thread.is_alive()


def test_unsupported_peer_disables_graphs_once():
    with _shards(_Graphs(), None) as (bb, control):
        assert bb.request_graphs() is None
        assert bb.request_graphs() is None
        assert len(control) == 1


@pytest.mark.parametrize("owner", [0, 1])
def test_partially_captured_shape_never_dispatches_or_recaptures(owner):
    shards = [_Graphs(), _Graphs()]
    shards[owner].graphs["flat", 64] = object()
    with _shards(*shards) as (bb, control):
        g = bb.request_graphs()
        assert not g.can_replay_flat([64])
        assert g.run_flat([64]) is None
        assert len(control) == 1
    assert not any(s.captures or s.replays for s in shards)


@pytest.mark.parametrize("failed", [False, True])
def test_lazy_capture_negotiated_once_before_any_replay(failed):
    local, peer = _Graphs(), _Graphs(fail=failed)
    with _shards(local, peer) as (bb, control):
        g = bb.request_graphs()
        key = ("graphs", ("media", 32))
        assert not g.can_replay_flat([32], media=["image"])
        for _ in range(3):
            assert g.run_flat([32], media=["image"]) == (None if failed else key)
            assert g.can_replay_flat([32], media=["image"]) == (not failed)
        assert control == [("graph_keys", ()), ("graph_keys", ("capture_keys", (key,), {}))]
    assert local.captures == peer.captures == [key]
    assert local.replays == peer.replays == ([] if failed else [key] * 3)


def test_capture_exception_stops_every_rank():
    local, peer = _Graphs(), _Graphs()

    def broken_capture(_):
        raise RuntimeError("broken capture")

    peer.capture_graph_key = broken_capture
    with _shards(local, peer) as (bb, _):
        g = bb.request_graphs()
        with pytest.raises(RuntimeError, match="rank 1.*broken capture"):
            g.run_flat([128])
        assert bb._link.closed
    assert not local.replays and not peer.replays


@pytest.mark.parametrize("backend", [Qwen2Graphs, RequestGraphs, GemmaGraphs])
@pytest.mark.parametrize("fail_at", [1, 2], ids=["warmup", "capture"])
def test_capture_failure_only_falls_back_on_single_rank(monkeypatch, backend, fail_at):
    # Exercise the real exception handlers, with CPU stand-ins for the graph and model.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(f"{backend.__module__}.capturing", lambda *args: nullcontext())
    error = torch.OutOfMemoryError if fail_at == 1 else RuntimeError

    def body(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise error("failed during graph setup")

    g = backend.__new__(backend)
    g.graphs, g.failed, g.pool = {}, set(), None
    if backend is Qwen2Graphs:
        g.backbone = SimpleNamespace(config=SimpleNamespace(model_type="qwen2"))
        capture = partial(g._record, 64, lambda: None, body)
    elif backend is RequestGraphs:
        g._sequence_buffers = lambda: None
        g.P = g.pos_start = g.lens = g.clen = g.clen2 = torch.zeros(())
        g._body = lambda shape: body
        capture = partial(g.capture, ("seq", 64))
    else:
        g._stage_dummy, g._body = lambda length: None, body
        capture = partial(g.capture, 64)

    calls = 0
    monkeypatch.setattr(f"{backend.__module__}.world", lambda: 2)
    with pytest.raises(error, match="failed during graph setup"):
        capture()
    assert not g.failed and not g.graphs
    calls = 0
    monkeypatch.setattr(f"{backend.__module__}.world", lambda: 1)
    assert not capture()
    assert g.failed and not g.graphs


def _sequence_graphs():
    g = RequestGraphs.__new__(RequestGraphs)
    g.bb = SimpleNamespace(midloop=None)
    g.seq_ladder, g.batch_ladder, g.width_ladder = [8, 16], [2], [4, 8]
    g.kmax, g.bmax, g.branch_tokens = 16, 2, 16
    g.graphs, g.failed, g.calls = {}, set(), []

    def capture(shape):
        g.calls.append(("capture", shape))
        g.graphs[shape] = SimpleNamespace(replay=lambda: g.calls.append(("replay", shape)))
        return True

    g.capture = capture
    g._stage_sequence = lambda ids, length: None
    g._run_branches = lambda chunks, shapes: shapes
    return g


def test_sequence_and_branch_shapes_are_captured_together_before_replay():
    local, peer = _sequence_graphs(), _sequence_graphs()
    prefix, branches = [1] * 6, [[2], [3], [4], [5], [6] * 7]
    with _shards(local, peer) as (bb, control):
        g = bb.request_graphs()
        assert g.run(prefix, branches, lazy=False) is None
        assert g.run(prefix, branches) == [(2, 4), (2, 4), (2, 8)]
        assert g.run(prefix, branches, lazy=False) == [(2, 4), (2, 4), (2, 8)]
        assert g.run(prefix * 4, branches) is None
        assert len(control) == 2
    assert local.calls == peer.calls
    assert [key for method, key in local.calls[:3] if method == "capture"] == [
        ("seq", 8), ("branch", 2, 4), ("branch", 2, 8)]
    assert local.sequence_graph_shapes(prefix, [[1] * 6], media=True) == [("mseq", 16)]


@pytest.mark.parametrize("name,expected", [
    ("graphs", (False, False)), ("bgraphs", (True, False)), ("igraphs", (True, True)),
])
def test_gemma_capture_preserves_cache_type(name, expected):
    g = GemmaGraphs.__new__(GemmaGraphs)
    calls = []
    g.capture = lambda length, blocks, images: calls.append((length, blocks, images))
    g.capture_graph_key((name, 128))
    assert calls == [(128, *expected)]


def test_qwen2_capture_keeps_full_read_mode_and_completion_event(monkeypatch):
    g = Qwen2Graphs.__new__(Qwen2Graphs)
    calls = []
    g.lock, g.device = threading.Lock(), "cpu"
    g.done = SimpleNamespace(record=lambda: calls.append("done"))
    g._capture = lambda size, full: calls.append((size, full))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=lambda _: calls.append("wait")))
    key = "graphs", g._flat_key(32, True)
    g.capture_graph_key(key)
    assert calls == ["wait", (32, True), "done"]
    monkeypatch.setattr(settings, "batch_invariant", not settings.batch_invariant)
    with pytest.raises(ValueError, match="product mode"):
        g.capture_graph_key(key)


def test_online_second_bulk_capture_skips_partial_but_can_add_new_keys():
    class Bulk(_Graphs):
        def capture_flat(self, max_tokens=None):
            self.capture_graph_key(("graphs", ("flat", 32)))

    local, peer = Bulk(), Bulk(fail=True)
    with _shards(local, peer) as (bb, control):
        g = bb.request_graphs()
        g.capture_flat(max_tokens=32)
        peer.fail = False
        g.capture_flat()  # Batcher.__init__
        assert len(control) == 2
        assert g.run_flat([32]) is None
        assert g.run_flat([64]) == ("graphs", ("flat", 64))
    assert local.captures == peer.captures == [("graphs", ("flat", 32)), ("graphs", ("flat", 64))]


def test_gemma_does_not_time_one_ranks_graph(monkeypatch):
    from flide.backbones.gemma4 import graphs

    monkeypatch.setattr(graphs, "world", lambda: 2)
    votes = []

    def vote(ready, op):
        assert op == torch.distributed.ReduceOp.MIN
        votes.append(ready.item())
        ready.zero_()  # the other rank failed to capture

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    g = GemmaGraphs.__new__(GemmaGraphs)
    g.bb = SimpleNamespace(device="cpu")
    g.ladder, g.pick, g.cost, g.graphs = (64,), 128, {}, {64: object()}
    g.capture = lambda _: True
    g._time = lambda *_: pytest.fail("cannot time a graph missing on a peer")
    g.capture_flat()
    assert votes == [1]


@pytest.mark.parametrize("inference", [False, True])
def test_capture_preserves_inference_and_context(inference):
    from contextvars import ContextVar

    scope = ContextVar("scope", default=None)
    state = []

    class Local(_Graphs):
        def capture_graph_key(self, key):
            state.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled(), scope.get()))
            super().capture_graph_key(key)

    with _shards(Local(), _Graphs()) as (bb, _):
        scope.set("batch")
        with torch.inference_mode(inference), torch.no_grad():
            bb.request_graphs().run_flat([32])
    assert state == [(inference, False, "batch")]


def test_worker_exit_aborts_while_caller_holds_dispatch_lock():
    done = threading.Event()
    sentinel, trigger = mp.Pipe(duplex=False)
    proc = SimpleNamespace(sentinel=sentinel.fileno(), is_alive=lambda: False,
                           join=lambda timeout: done.set())
    link = _Link([], [proc])
    try:
        with link.lock:
            link.watch_workers()
            trigger.send("exit")
            assert done.wait(1)
            assert link.closed
        with pytest.raises(RuntimeError, match="shut down"):
            link.send("graphs", "run_flat", (), {})
    finally:
        link.close()
        trigger.close()
        sentinel.close()


def _stop_reading(pipe):
    pipe.send("ready")
    threading.Event().wait(30)


def test_normal_dispatch_times_out_with_a_live_worker_and_full_pipe():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_stop_reading, args=(child,), daemon=True)
    proc.start()
    child.close()
    link = _Link([parent], [proc], timeout=30)
    try:
        link.exchange("startup")
        link.watch_workers()
        link.timeout = 0.1
        first = []
        link.conns.insert(0, SimpleNamespace(send=first.append, close=lambda: None))
        with pytest.raises(TimeoutError, match=r"dispatch of graphs.run_flat timed out"):
            link.send("graphs", "run_flat", (bytes(8 << 20),), {})
        assert len(first) == 1  # partial broadcast cannot be retried
        assert link.closed and parent.closed and not proc.is_alive()
        assert not link._writer.is_alive()
        with pytest.raises(RuntimeError, match="shut down"):
            link.send("bb", "forward", (), {})
    finally:
        link.abort()


def test_ordered_one_way_dispatch_reuses_local_writer():
    parent, peer = mp.Pipe()
    link = _Link([parent], [], timeout=1)
    try:
        for n in range(16):
            link.send("bb", "shard_forward", (n,), {})
            if n == 0:
                writer = link._writer
            assert link._writer is writer
        # No worker has read or replied yet.
        assert [peer.recv() for _ in range(16)] == [
            ("bb", "shard_forward", (n,), {}) for n in range(16)]
        link.close()
        assert peer.recv() is None and not writer.is_alive()
    finally:
        link.close()
        peer.close()


@pytest.mark.parametrize("in_flight", [False, True])
def test_shutdown_cannot_block_on_full_pipe_or_active_dispatch(in_flight):
    entered, released = threading.Event(), threading.Event()
    sent, errors = [], []

    def block(message):
        sent.append(message)
        entered.set()
        released.wait(5)

    link = _Link([SimpleNamespace(send=block, close=released.set)], [], timeout=0.1)

    def dispatch():
        try:
            link.send("graphs", "run_flat", (), {})
        except RuntimeError as exc:
            errors.append(str(exc))

    if in_flight:
        link.timeout = 5
        thread = threading.Thread(target=dispatch, daemon=True)
        thread.start()
        assert entered.wait(1)
    closer = threading.Thread(target=link.close, daemon=True)
    closer.start()
    try:
        closer.join(1)
        assert not closer.is_alive() and released.is_set()
        assert not link._writer.is_alive()
        if in_flight:
            thread.join(1)
            assert errors and "shut down" in errors[0]
            assert sent == [("graphs", "run_flat", (), {})]
        else:
            assert sent == [None]
    finally:
        released.set()
        link.abort()
