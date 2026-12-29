import os

import pytest
import torch

from flide.runtime.memory.workspace import LayerWorkspace, reuse_workspace


def test_workspace_scope_alignment_and_overflow():
    class Model:
        layer_workspace = LayerWorkspace("cpu", 264)

        @reuse_workspace
        def layer(self, scratch=torch):
            device = torch.device("cpu")
            a = scratch.empty(3, device=device, dtype=torch.bfloat16)
            b = scratch.empty(2, device=device, dtype=torch.float32)
            c = scratch.empty(1, device=device, dtype=torch.float32)
            a.fill_(4)
            b.fill_(5)
            c.fill_(6)
            assert a.tolist() == [4]*3 and b.tolist() == [5]*2
            return a.data_ptr(), b.data_ptr()

    model = Model()
    ws = model.layer_workspace
    ptr = ws.storage.data_ptr()
    assert model.layer() == model.layer() == (ptr, ptr + 256)
    assert ws.peak == 264 and ws.overflows == 2
    with ws.lock:
        assert model.layer()[0] != ptr
    assert ws.bypasses == 1


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
def test_workspace_no_session():
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.diagnostics import diagnostics

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 budget=2048, backbone_options={"cuda_graphs": False})
    assert eng.sessions is None and eng.state_pool is None
    assert eng.pool_profile["allocator"] == "torch"
    ws = eng.backbone.layer_workspace
    assert eng.runtime_pool.nbytes == 0
    assert eng.pool_profile["committed_bytes"] == ws.storage.nbytes
    assert ws.locked and eng.pool_profile["workspace_growths"] > 0
    ptr = ws.storage.data_ptr()
    plans = [Plan(list(range(n)), [[45, 32, 20], [88, 92]], (Read(None),)) for n in (128, 1071, 257)]
    def run():
        return [eng.forward([p], mode="packed") for p in plans]
    run()
    def measured():
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        result = run()
        torch.cuda.synchronize()
        return result, torch.cuda.memory_stats()["allocation.all.allocated"] - before
    got, reused = measured()
    stats = diagnostics(eng)["memory"]["layer_workspace"]
    assert stats["slices"] > 0 and stats["fallback_allocations"] == 0
    assert stats["input_uses"] == 6 and stats["peak_input_bytes"] == (1071 + 5) * 48
    assert ws.storage.data_ptr() == ptr != eng.runtime_pool.storage.data_ptr()
    assert stats["borrowed"] == 6 and stats["missed_leases"] == 0 and not stats["shared"]
    eng.memory_manager.collect()
    assert eng.runtime_pool.stats()["free_blocks"] == eng.runtime_pool.blocks
    eng.memory_manager.check_invariants()
    eng.backbone.layer_workspace = None
    expected, regular = measured()
    assert got == expected
    print("workspace", stats, "allocations", reused, regular)
    assert reused < regular


def test_workspace_ignores_allocator_history(monkeypatch):
    from types import SimpleNamespace
    from flide.backbones.qwen35.memory_spec import workspace_size

    bb = SimpleNamespace(device=torch.device("cuda:0"), dtype=torch.bfloat16,
                         layer_types=["full_attention"], _w=[{"heads": (4, 2)}],
                         layers=[SimpleNamespace(self_attn=SimpleNamespace(head_dim=128))])
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: pytest.fail("allocator-dependent sizing"))
    assert workspace_size(bb, 4096) == 4096 * (5 * 4 + 3 * 2) * 128 * 2 + 4096


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
@pytest.mark.parametrize("tree", [False, True])
def test_workspace_pressure_splits_and_chunks(tree):
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.memory.workspace import WorkspaceCapacityError, layer_bytes

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=tree, session_cache_gb=0.1 if tree else 0, prefill_chunk=192,
                 max_request_tokens=2048 if not tree else None,
                 budget=2048, backbone_options={"cuda_graphs": False})
    ws = eng.backbone.layer_workspace
    plans = [Plan(list(range(i, i + n)), [[33, 12]], (Read(None),))
             for i, n in enumerate((180, 190, 700))]
    eng.prefill_chunk = 0
    expected = eng.run_plans(plans)[0]
    ws.storage = ws.storage[:layer_bytes(ws.layout, 256, 1)]
    eng.prefill_chunk = 192
    before = ws.borrowed
    got, stats = eng.run_plans(plans)
    assert stats["micro_batches"] == 3 and ws.borrowed - before == 3
    assert ws.pool.chunk_tokens > 0
    torch.testing.assert_close(torch.tensor(got), torch.tensor(expected), atol=0.1, rtol=0.05)
    if tree:
        assert eng.forward(plans, mode="batch")[0] == got
        long = Plan(list(range(1152)), [[33, 12]], (Read(None),))
        eng.run_plans([long])
        assert eng.sessions.match(long.prefix)[1] == len(long.prefix)
        borrowed = ws.borrowed
        eng.run_plans([long])
        assert ws.borrowed == borrowed + 1 and eng.state_pool.resumed
    with pytest.raises(WorkspaceCapacityError, match="limit"):
        eng.run_plans([Plan([1], [[2]*400], (Read(None),))])
    assert ws.overflows == ws.bypasses == 0
    eng.memory_manager.check_invariants()


def test_profile_grows_per_operator_and_lock_keeps_stable_address():
    from flide.runtime.memory.budget import WorkspaceCapacityError

    class Model:
        layer_workspace = LayerWorkspace("cpu", 0, profiling=True)

        @reuse_workspace
        def mixer(self, n, scratch=torch):
            a = scratch.empty(64, device=torch.device("cpu"), dtype=torch.float32)
            a.fill_(3)
            b = scratch.empty(n, device=torch.device("cpu"), dtype=torch.float32)
            b.fill_(9)
            assert a.eq(3).all() and b.eq(9).all()
            return b.data_ptr()

        @reuse_workspace
        def projection(self, scratch=torch):
            return scratch.empty(5, device=torch.device("cpu"), dtype=torch.float32).data_ptr()

    model = Model()
    ws = model.layer_workspace
    model.mixer(72)
    ptr = model.projection()
    assert ws.growths == 2 and ws.operator_peaks == {"mixer": 544, "projection": 20}
    ws.lock_capacity()
    assert model.mixer(72) == ptr + 256
    with pytest.raises(WorkspaceCapacityError):
        model.mixer(73)
    assert model.projection() == ptr
    assert ws.growths == 2 and ws.overflows == 0


def test_packed_columns_survive_scratch_rewind():
    from flide.backbones.pack import PACKED_INPUT_BYTES, Job, pack
    from flide.formats.base import Read

    class Model:
        layer_workspace = LayerWorkspace("cpu", 4096, packed_inputs=True, input_tokens=16)

        @reuse_workspace
        def layer(self, scratch=torch):
            scratch.empty(17, device=torch.device("cpu"), dtype=torch.float32).fill_(42)
            with scratch.temporary(128, device=torch.device("cpu"), dtype=torch.int64) as tmp:
                tmp.fill_(11)
            later = scratch.empty(16, device=torch.device("cpu"), dtype=torch.int32)
            assert later.data_ptr() == tmp.data_ptr()
            later.fill_(-1)

    model = Model()
    ws = model.layer_workspace
    for n in (7, 13, 3):
        jobs = [Job(list(range(n)), [[1, 2], [3]], [(Read(None),)] * 2, marks=(2, n))]
        expected = pack(jobs, "cpu")
        inputs = ws.input_buffer(expected.n_tokens * PACKED_INPUT_BYTES)
        got = pack(jobs, "cpu", input_buffer=inputs)
        assert got.input_ids.data_ptr() == ws.storage.data_ptr()
        model.layer()
        model.layer()
        for field in ("input_ids", "positions", "job", "branch", "key_ranges"):
            torch.testing.assert_close(getattr(got, field), getattr(expected, field))
    assert ws.stats()["input_uses"] == 3 and ws.overflows == 0


def test_prefix_hit_graph_shares_eager_inputs_and_block_table(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from flide.backbones.pack import PACKED_INPUT_BYTES, Job, pack
    from flide.backbones.qwen35.gdn_io import GatedDeltaIO
    from flide.backbones.graph_plan import GraphPlan
    from flide.backbones.qwen35.prefix_hit_graphs import PrefixHitGraphs
    from flide.formats.base import Read
    from flide.runtime.memory.checkpoint import PrefixCheckpoint
    from flide.states import Entry

    pool = SimpleNamespace(block_bytes=256, workspace_blocks=0, device="cpu", layers={0: 0},
                           rows=64, blocks=8, storage=torch.empty(8, 256))

    def workspace():
        return LayerWorkspace("cpu", 16384, pool, ((64, 0, 0),), packed_inputs=True,
                              input_tokens=16, index_bytes=256)

    def forward(batch):
        io = batch.cache["state_io"]
        if batch.cache.get("hit_graph"):
            for field in ("input_ids", "positions", "job", "branch", "key_ranges"):
                assert getattr(batch, field).untyped_storage() is bb.layer_workspace.inputs.untyped_storage()
            assert io.block_table.data_ptr() == bb.layer_workspace.indices.data_ptr()
        else:
            io.packed(batch, bb.layer_workspace)
        return {"ids": batch.input_ids, "pages": bb.layer_workspace.indices[:12].view(torch.int32),
                "state": io.mapping}

    bb = SimpleNamespace(device="cpu", layer_workspace=workspace(), forward=forward,
                         _gdn_layout=lambda batch: {}, _attn_meta=lambda batch: None)
    captures = []

    # The fake graph writes all captured scratch. Its output views expose
    # exactly what the captured kernels would read after another pack().
    def capture():
        captures.append(bb.layer_workspace)
        return SimpleNamespace(replay=bb.layer_workspace.scratch.zero_)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", capture)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr("flide.backbones.qwen35.prefix_hit_graphs.capturing", lambda *a: nullcontext())
    graphs = PrefixHitGraphs()
    graphs.graph_plan = GraphPlan("cpu", [8], retain=False)
    graphs.graph_plan.profile(lambda _: True)
    graphs.bind(bb)
    assert tuple(graphs.graphs) == (8,)
    uploaded = bb.layer_workspace.table_uploaded_bytes

    def run(token, blocks, n=8):
        ws = bb.layer_workspace
        mark = PrefixCheckpoint(pool, 128, None, blocks)
        entry = Entry([1] * 128, {128: mark}, {})
        job = Job(entry.tokens, [[token] * n], [(Read(None),)], start=128, resume=entry)
        with ws.borrow(n, 0):
            batch = pack([job], "cpu", indexed_context=True, input_buffer=ws.input_buffer(n * PACKED_INPUT_BYTES))
            io = batch.cache["state_io"] = GatedDeltaIO(pool, [mark], {})
            result = graphs.run(bb, batch, io) if n == 8 else bb.forward(batch)
            assert result["ids"].tolist() == [token] * n
            assert result["pages"].tolist() == [1, *blocks[1:]]
            assert result["state"].item() == blocks[0]

    run(1, (0, 7, 3))  # first hit already replays the startup graph
    run(2, (0, 7, 3))
    run(3, (2, 7, 4), n=16)  # eager changes the final page
    run(4, (1, 7, 4))  # replay reads the same table and a different GDN state
    run(5, (0, 7, 3))  # only the last page needs uploading
    assert graphs.replays == 4 and bb.layer_workspace.table_uploaded_bytes - uploaded == 8 + 4 + 4
    assert captures == [bb.layer_workspace]
    bb.layer_workspace = workspace()
    run(6, (2, 5, 3))  # rebinding must never replay the old addresses
    assert len(captures) == 1 and graphs.replays == 4


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
def test_alternating_prefix_hit_graph_and_eager_forward(monkeypatch):
    from flide.runtime.engine import Engine, Plan, Read

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0",
                 experimental_prefix_tree=True, session_cache_gb=0.2, budget=2048,
                 backbone_options={"cuda_graphs": True})
    ws = eng.backbone.layer_workspace
    prefix = list(range(1024))
    short = Plan(prefix, [[7] * 8], (Read(None),))
    long = Plan(prefix, [[8] * 129], (Read(None),))  # above the hit graph limit
    graphs = eng.hit_graphs
    assert graphs.graph_plan.sampled == (128, 64) and 8 in graphs.graphs
    monkeypatch.setattr(graphs, "_record", lambda *args: pytest.fail("late recording"))
    eng.run_plans([short])  # populate the prefix
    with monkeypatch.context() as patch:
        patch.setattr(eng, "hit_graphs", None)
        expected_short = eng.run_plans([short])[0]
    assert eng.run_plans([short])[0] == expected_short
    expected_long = eng.run_plans([long])[0]
    uploaded = ws.table_uploaded_bytes
    reused = ws.table_reused_bytes
    assert eng.run_plans([short])[0] == expected_short
    assert eng.hit_graphs.replays == 2
    assert eng.run_plans([long])[0] == expected_long
    assert ws.table_uploaded_bytes == uploaded
    assert ws.table_reused_bytes - reused == 2 * (1 + (len(prefix) + ws.pool.rows - 1) // ws.pool.rows) * 4
    # Change the number of pages and the read row, then shrink the table.
    for n, position in ((1319, -1), (1319, -3), (1024, -2)):
        plan = Plan(list(range(n)), [[position + 11] * 8], (Read(None, positions=(position,)),))
        with monkeypatch.context() as patch:
            patch.setattr(eng, "hit_graphs", None)
            eng.run_plans([plan])
            expected = eng.run_plans([plan])[0]
        assert eng.run_plans([plan])[0] == expected
    assert graphs.replays == 5
    for plan in (Plan(prefix, [[2] * 7], (Read(None),)), Plan(prefix, [[2] * 8], (Read(None, layer=1),)),
                 Plan(prefix, [[2] * 8], (Read(None, positions=(-2, -1)),)),
                 Plan(prefix, [[2] * 4, [3] * 4], (Read(None),))):
        with monkeypatch.context() as patch:
            patch.setattr(eng, "hit_graphs", None)
            expected = eng.run_plans([plan])[0]
        assert eng.run_plans([plan])[0] == expected
    assert graphs.replays == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_owned_residual_updates_both_inputs(dtype):
    from flide.kernels.pointwise import rms_norm

    h = torch.randn(37, 1024, device="cuda", dtype=dtype)
    d = torch.randn_like(h, dtype=torch.bfloat16)
    w = torch.randn_like(d[0])
    expected = rms_norm(h, w, 1e-6, residual=d, dtype=d.dtype)
    got = rms_norm(h, w, 1e-6, residual=d, dtype=d.dtype, inplace=True)
    assert got[0] is h and got[1] is d
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # Shared storage cannot hold two independent outputs.
    before = h.clone()
    a, b = rms_norm(h, w, 1e-6, residual=h.view_as(h), inplace=True)
    assert a.data_ptr() != b.data_ptr() and torch.equal(h, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("gate", ["silu", "sigmoid"])
def test_qwen4_gdn_output_uses_shared_workspace(gate):
    from types import SimpleNamespace
    from flide.backbones.qwen4.decoder import Qwen4

    bb = Qwen4.__new__(Qwen4)
    bb.gdn_gate = gate
    o = torch.randn(17, 8, 128, device="cuda", dtype=torch.bfloat16)
    z = torch.randn_like(o.flatten(1))
    m = SimpleNamespace(norm=SimpleNamespace(weight=torch.randn_like(o[0, 0]), eps=1e-6))
    ws = LayerWorkspace(o.device, z.nbytes)
    expected = bb._gdn_out(o, z, m)
    actual = bb._gdn_out(o, z, m, ws)
    assert actual.data_ptr() == ws.storage.data_ptr()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["int8", "fp8", "fp8_invariant", "fp8_block"])
def test_quantized_projection_workspace(kind, monkeypatch):
    from flide import settings
    from flide.backbones.qwen35.ops import project
    from flide.kernels import fp8, fp8_block, int8

    device = torch.device("cuda", torch.cuda.current_device())
    if not (int8 if kind == "int8" else fp8).supported(device):
        pytest.skip("requires supported quantized products")
    monkeypatch.setattr(settings, "batch_invariant", kind == "fp8_invariant")
    ws = LayerWorkspace(device, 1 << 20)
    x = torch.randn(37, 256, dtype=torch.bfloat16, device=device)
    for tail in (0, 32):
        w = torch.randn(512 + tail, 256, dtype=x.dtype, device=device)
        if kind == "fp8_block":
            weight = fp8_block.Fp8BlockWeight(w[:512].to(fp8.FP8), torch.ones(4, 2, device=device),
                                              w[512:] if tail else None, x.dtype)
        else:
            cls = int8.Int8Weight if kind == "int8" else fp8.Fp8Weight
            weight = cls.from_weight(w, tail)
        ws.offset = 0
        out = project(x, weight, ws)
        assert out.data_ptr() == ws.storage.data_ptr() and ws.offset == out.nbytes
        torch.testing.assert_close(out, weight(x), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["int8", "fp8", "fp8_invariant", "fp8_block"])
def test_quantized_ffn_graph_replay(kind, monkeypatch):
    """FFN outputs survive scratch reuse with PyTorch managing the quantized activations."""
    from flide import settings
    from flide.backbones.qwen35.ops import ffn
    from flide.kernels import fp8, fp8_block, int8

    device = torch.device("cuda", torch.cuda.current_device())
    if not (int8 if kind == "int8" else fp8).supported(device):
        pytest.skip("requires supported quantized products")
    monkeypatch.setattr(settings, "batch_invariant", kind == "fp8_invariant")
    n = 256

    def weight(rows):
        w = torch.randn(rows, n, device=device, dtype=torch.bfloat16)
        if kind == "fp8_block":
            return fp8_block.Fp8BlockWeight(w.to(fp8.FP8), torch.ones(rows // 128, 2, device=device), None, w.dtype)
        return (int8.Int8Weight if kind == "int8" else fp8.Fp8Weight).from_weight(w)

    weights = dict(inter=n, gate_up=weight(2 * n), down=weight(n))
    ws = LayerWorkspace(device, 3 * n * 2 * 257 + 4096)
    ws.lock_capacity()
    for count in (1, 37, 257):
        x = torch.randn(count, n, device=device, dtype=torch.bfloat16)
        ws.offset = 0
        y = ffn(weights, x, ws)
        ws.storage.zero_()
        torch.testing.assert_close(y, ffn(weights, x), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    ws.offset = 0
    with torch.cuda.graph(graph):
        output = ffn(weights, x, ws)
    for _ in range(2):
        ws.storage.fill_(93)
        x.normal_()
        graph.replay()
        torch.testing.assert_close(output, ffn(weights, x), rtol=0, atol=0)


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
def test_residual_ownership_and_intermediate_reads(monkeypatch):
    from flide.backbones.pack import Job, pack
    from flide.runtime.engine import Engine, Read

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0",
                 capture=False, budget=512)
    bb = eng.backbone
    reads = (Read(None, 0), Read(None, 1), Read(None, 4), Read(None))
    batch = pack([Job(list(range(131)), [[8, 9], [10]], [reads, reads])], bb.device)
    actual = bb.forward(batch)
    with monkeypatch.context() as patch:
        patch.setattr(bb, "_reuse_residual", lambda _: False)
        expected = bb.forward(batch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    batch.embeds = bb.lm.embed_tokens(batch.input_ids)
    original = batch.embeds.clone()
    torch.testing.assert_close(bb.forward(batch), expected, rtol=0, atol=0)
    assert torch.equal(original, batch.embeds)
    batch = pack([Job(list(range(131)), [[8, 9]], [(Read(None),)])], bb.device)
    monkeypatch.setattr(bb, "midloop", (2, [(1, 3)]))
    actual = bb.forward(batch)
    monkeypatch.setattr(bb, "_reuse_residual", lambda _: False)
    torch.testing.assert_close(actual, bb.forward(batch), rtol=0, atol=0)


def test_index_storage_preserves_layer_capacity_when_sharing_changes():
    from types import SimpleNamespace

    import numpy as np

    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.memory.workspace import layer_bytes

    layout = ((64, 32, 8),)
    size = layer_bytes(layout, 2, 1) + 24
    pool = SimpleNamespace(block_bytes=256, workspace_blocks=0)
    ws = LayerWorkspace("cpu", size, pool, layout, packed_inputs=True, input_tokens=2, index_bytes=24)
    # The actual write has an extra row beyond the admission estimate.
    with ws.borrow(2, 1, index_bytes=16):
        columns = ws.input_buffer(2 * 48)
        routes = ws.index_tensor(np.arange(3, dtype=np.int64))
        assert routes.data_ptr() == columns.data_ptr() + columns.nbytes
        assert ws.stats()["peak_index_bytes"] == 24
        with pytest.raises(WorkspaceCapacityError, match="available 24"):
            ws.index_tensor(np.arange(1, dtype=np.int64))
        assert routes.tolist() == [0, 1, 2]
    with pytest.raises(WorkspaceCapacityError, match="layer workspace"):
        with ws.borrow(2, 1, index_bytes=25):
            pytest.fail("must reject before borrowing scratch")
