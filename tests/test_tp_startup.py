"""Startup failures, graph availability and stream checkpoint transport across TP ranks."""
from contextlib import ExitStack
import multiprocessing as mp
import os
import pickle
import threading
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.base import FlatGraphs
from flide.backbones.pack import Job, pack
from flide.backbones.qwen35.gdn_io import GatedDeltaIO
from flide.formats.base import Plan, Read, Stream
from flide.runtime.memory import AttentionSpec, HybridMemoryManager, MemorySpec, RecurrentSpec
from flide.runtime.memory.block_pool import BlockPool
from flide.runtime.memory.tp import ShardBatch, worker_memory
from flide.runtime.tp import TPBackbone, _Link
from flide.states import Entry


def test_worker_failure_interrupts_rank_zero_and_an_earlier_unresponsive_rank(monkeypatch):
    from flide.runtime.memory import capacity

    local_started = threading.Event()
    aborted = threading.Event()
    resumed = threading.Event()

    def fake_collective(*args, **kwargs):
        local_started.set()
        if aborted.wait(5):
            resumed.set()

    monkeypatch.setattr(capacity, "profile_batch", fake_collective)
    parent, blocked = mp.Pipe()
    other, failed = mp.Pipe()
    link = _Link([parent, other], [], timeout=2)
    link.group = SimpleNamespace(abort=aborted.set)
    bb = TPBackbone(SimpleNamespace(device="cpu"), link)

    def report_oom():
        failed.recv()
        local_started.wait(2)
        failed.send(("error", "allocation failed"))

    reporter = threading.Thread(target=report_oom, daemon=True)
    reporter.start()
    try:
        with pytest.raises(RuntimeError, match="rank 2 failed during pool profile: allocation failed"):
            bb.profile_shards(None, 64, None)
        assert resumed.wait(1)
        with pytest.raises(RuntimeError, match="shut down"):
            bb._memory("inspect")
    finally:
        blocked.close()
        failed.close()
        reporter.join(1)
        bb.close()


def test_rank_zero_failure_does_not_wait_for_unsubmitted_collectives():
    parent, worker = mp.Pipe()
    link = _Link([parent], [], timeout=1)

    def oom():
        raise torch.OutOfMemoryError("before all-reduce")

    try:
        with pytest.raises(torch.OutOfMemoryError, match="before all-reduce"):
            link.exchange("profile", local=oom)
        assert link.closed and parent.closed
    finally:
        worker.close()
        link.close()


def _hung_worker(pipe):
    pipe.send("ready")
    pipe.recv()
    threading.Event().wait(30)


def test_timeout_terminates_silent_worker_and_closes_control_pipe():
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    proc = context.Process(target=_hung_worker, args=(child,), daemon=True)
    proc.start()
    child.close()
    link = _Link([parent], [proc], timeout=30)
    try:
        link.exchange("startup")
        link.timeout = 0.1
        with pytest.raises(TimeoutError, match=r"profile timed out waiting for ranks \[1\]"):
            link.exchange("profile", local=lambda: 123)
        assert not proc.is_alive() and parent.closed
    finally:
        link.abort()


def test_startup_eof_reports_rank():
    parent, worker = mp.Pipe()
    worker.close()
    link = _Link([parent], [], timeout=2)
    with pytest.raises(RuntimeError, match="rank 1 failed during pool startup"):
        link.exchange("startup")
    assert link.closed


class _Graphs(FlatGraphs):
    def __init__(self):
        self.graphs = {}

    def flat_graph_key(self, items):
        return "graphs", ("flatw", items[0])

    def capture_whole(self, *, max_tokens):
        self.graphs["flatw", max_tokens] = object()

    def live_shape(self, items):
        raise AssertionError("live snapshots must run with physical IDs")


def test_graph_admission_requires_matching_remote_capture():
    local, remote = _Graphs(), _Graphs()
    bb = SimpleNamespace(request_graphs=lambda: local)
    peer = SimpleNamespace(request_graphs=lambda: remote)
    master, worker = mp.Pipe()
    link = _Link([master], [], timeout=2)
    calls = []

    def worker_loop():
        while (command := worker.recv()) is not None:
            target, name, args, kwargs = command
            calls.append(name)
            if target == "memory":
                worker.send(("ok", worker_memory(peer, name, *args)))
            elif target == "graphs":
                getattr(remote, name)(*args, **kwargs)

    thread = threading.Thread(target=worker_loop, daemon=True)
    thread.start()
    try:
        graphs = TPBackbone(bb, link).request_graphs()
        assert not hasattr(graphs, "live_shape")
        local.capture_whole(max_tokens=32)
        assert not graphs.can_replay_flat([32])
        graphs.capture_whole(max_tokens=32)
        assert graphs.can_replay_flat([32])
        assert graphs.can_replay_flat([32])
        assert calls.count("graph_keys") == 2
    finally:
        link.close()
        thread.join(1)
        worker.close()


@pytest.mark.parametrize("recurrent", [False, True])
def test_dense_snapshots_rejected_before_dispatch(recurrent):
    entry = Entry((1, 2), {2: {}}, {})
    job = Job([1, 2, 3], [[4]], [(Read(None),)], start=2, resume=entry)
    batch = pack([job], "cpu", indexed_context=recurrent)
    if recurrent:
        batch.cache["state_io"] = SimpleNamespace(pool=object())
    with pytest.raises(ValueError, match="tensor parallel"):
        ShardBatch.encode(batch)


def test_first_unpooled_mark_rejected_before_saving_a_local_only_snapshot():
    batch = pack([Job([1, 2, 3], [[3]], [(Read(None),)], marks=(2,))], "cpu")
    with pytest.raises(ValueError, match="pooled destinations"):
        ShardBatch.encode(batch)


def test_stream_worker_uses_local_snapshot_and_shared_physical_ids():
    spec = MemorySpec(torch.float16, (AttentionSpec(0, (1, 8)),),
                      (RecurrentSpec(1, (1, 8, 8), (4, 8)),), ((256, 256, 0),),
                      io_type=GatedDeltaIO, packed_inputs=True)
    cap = BlockPool.capacity_plan(spec, 1 << 20, 16, tokens=256, chunk=0,
                                  model_limit=512, requested=None)
    primary, replica = [BlockPool(spec, HybridMemoryManager(cap.budget), None) for _ in range(2)]
    ws = replica.make_workspace(spec)
    with ExitStack() as active:
        with primary.prepare([(0, 35)], {}, active, required=True, stream=True) as io:
            first = io.marks[0, 35][0]
            replica._states[1][first.blocks[0]].fill_(7)
        entry = Entry(tuple(range(35)), {35: first}, {})
        job = Job(list(range(70)), [[69]], [(Read(None),)], start=35, resume=entry, marks=(69,))
        batch = pack([job], "cpu", indexed_context=True)
        with primary.prepare([(0, 69)], {first: first._writer}, active,
                             resumes=batch.resumes, required=True, stream=True) as io:
            batch.cache["state_io"] = io
            target = io.marks[0, 69][0]
            packet = pickle.loads(pickle.dumps(ShardBatch.encode(batch)))
            assert packet.jobs[0].resume is None
            assert packet.targets[0, 69] == (target.blocks, 35 // primary.rows)

            def forward(other, pad_to):
                source = other.resumes[0][1].states[35]
                assert source.pool is replica and source.blocks == first.blocks
                assert source.pool._states[1][source.blocks[0]].eq(7).all()
                remote = other.cache["state_io"]
                remote.packed(other, ws)
                assert remote.marks[0, 69][0].blocks == target.blocks
                assert remote.slot_mapping.numel() == 69 - 35
                assert other.input_ids.data_ptr() == ws.inputs.data_ptr()

            packet.run(SimpleNamespace(layer_workspace=ws, forward=forward), None)
    primary.manager.check_invariants()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not os.getenv("FLIDE_TEST_KNOWLINE"),
                    reason="requires two CUDA devices and KnowLine weights")
def test_real_tp_budgeted_flat_capture_and_replay():
    from flide.runtime.engine import Engine

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", budget=256,
                 backbone_options={"tp": 2, "cuda_graphs": True}, capture=128, session_cache_gb=0.2)
    try:
        graphs = eng.backbone.request_graphs()
        items = [(list(range(64)), [[66, 67]])]
        assert graphs is not None and graphs.capture_locked and graphs.can_replay_flat(items)
        larger = [(list(range(160)), [[66, 67]])]
        assert graphs.run_flat(larger) is None and not graphs.can_replay_flat(larger)
        first = graphs.run_flat(items)
        assert first is not None and graphs.can_replay_flat(items)
        other = graphs.run_flat([(list(range(64)), [[69, 70]])])
        again = graphs.run_flat(items)
        assert torch.isfinite(first).all() and not torch.equal(first, other)
        torch.testing.assert_close(first, again, rtol=0, atol=0)
    finally:
        eng.backbone.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not os.getenv("FLIDE_TEST_KNOWLINE"),
                    reason="requires two CUDA devices and KnowLine weights")
def test_real_tp_profile_and_two_stream_parts():
    from flide.runtime.engine import Engine

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", budget=256,
                 backbone_options={"tp": 2, "cuda_graphs": False}, capture=False,
                 experimental_prefix_tree=True, session_cache_gb=0.125, session_min_tokens=64)
    try:
        assert eng.pool_profile["tp_size"] == 2
        plans = [Plan(list(range(64)), [list(range(i, i+32))], (Read(None),),
                      stream=Stream("paired", end=i == 96)) for i in (64, 96)]
        first, second = eng.run_plans(plans)[0]
        assert first[1] == 64 and second[1] == 96
        assert not eng.streams.stats()["streams"]
    finally:
        eng.backbone.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
