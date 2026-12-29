"""Check compact write maps against token-by-token reference addresses."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.pack import Job, PACKED_INPUT_BYTES, pack
from flide.formats.base import Read
from flide.runtime.memory import AttentionSpec, HybridMemoryManager, MemorySpec, RecurrentSpec
from flide.runtime.memory.attention_metadata import PackedMaps, chunk_map_bytes
from flide.runtime.memory.block_pool import BlockPool
from flide.runtime.memory.workspace import LayerWorkspace
from flide.states import Entry


def test_workspace_reuses_only_valid_table_prefixes():
    pool = SimpleNamespace(block_bytes=256, workspace_blocks=0)
    ws = LayerWorkspace("cpu", 16384, pool, ((64, 0, 0),), packed_inputs=True,
                        input_tokens=2, index_bytes=256)
    ids = (20, 40, 37, 8)

    def upload(blocks, n, columns=48):
        with ws.borrow(columns // PACKED_INPUT_BYTES, 1):
            ws.input_buffer(columns).fill_(13)
            table = ws.block_table((1,), ((blocks, 0, n),))
            assert table.data_ptr() == ws.indices.data_ptr()
            assert table.tolist() == [1, *blocks[:n]]
            return ws.table_uploaded_bytes

    assert upload(ids, 2) == 12
    assert upload(ids, 4) == 20  # only two new page IDs
    assert upload(tuple(list(ids)), 4) == 20
    assert ws.table_reused_bytes == 32
    # Both scratch and changing input shapes leave the resident table intact.
    with ws.borrow(1, 1):
        ws.offset = 0
        ws.empty(256, device=ws.storage.device, dtype=torch.uint8).zero_()
    assert upload(ids, 4) == 20
    assert upload(ids, 4, columns=96) == 20
    assert upload((1, 2, 3, 4), 4) == 36
    assert upload((1, 2, 3, 7), 4) == 40  # only the changed last page
    assert upload(ids, 4, columns=96) == 56


def test_budget_for_shared_cuts_and_cow():
    full = PackedMaps.prefix(4096, 0, (4096,), 90)
    assert full.writes == 4096 and full.runs == 1
    assert full.nbytes == 200 + 8 * 4096
    append = PackedMaps.prefix(4196, 4096, (4196,), 90)
    assert append.writes == 100 and append.nbytes == 1000
    shared = PackedMaps.prefix(4096, 0, (2048, 4096), 90)
    assert shared.writes == 4096 + 2048 % 90
    assert shared.runs == 3
    assert chunk_map_bytes(8192, 90, 2048) == 376 + 2048 * 8


def test_fixed_inputs_indices_and_scratch_are_disjoint_across_chunks():
    from flide.runtime.memory.budget import WorkspaceCapacityError

    pool = SimpleNamespace(block_bytes=256, workspace_blocks=0)
    ws = LayerWorkspace("cpu", 16384, pool, ((64, 0, 0),), packed_inputs=True,
                        input_tokens=16, index_bytes=256)
    assert ws.inputs.nbytes + ws.indices.nbytes + ws.scratch.nbytes == ws.allocated_bytes
    pages = tuple(range(80))
    with ws.borrow(16, 1):
        for tokens, count in ((16, 1), (12, 3), (8, 3)):
            inputs = ws.input_buffer(tokens * PACKED_INPUT_BYTES).fill_(13)
            table = ws.block_table((1,), ((pages, 0, count),))
            slots = ws.slot_mapping(tokens).fill_(41)
            assert inputs.data_ptr() == ws.inputs.data_ptr()
            assert table.data_ptr() == ws.indices.data_ptr()
            assert slots.data_ptr() == ws.slots.data_ptr()
            ws.scratch.fill_(99)
            assert inputs.eq(13).all() and slots.eq(41).all()
            assert table.tolist() == [1, *pages[:count]]
        assert ws.table_uploaded_bytes == 16
        assert ws.table_reused_bytes == 24
        # Fill past the usual slot location and use the remaining space for
        # a small write. A longer write must not reach the scratch region.
        ws.input_buffer(48)
        table = ws.block_table((1,), ((pages, 0, 59),))
        with pytest.raises(WorkspaceCapacityError, match="available 256"):
            ws.slot_mapping(3)
        slots = ws.slot_mapping(2).fill_(42)
        assert slots.data_ptr() == table.data_ptr() + table.nbytes
        assert table.tolist() == [1, *pages[:59]] and ws.scratch.eq(99).all()
        assert ws.index_bytes == 256
        with pytest.raises(WorkspaceCapacityError, match="packed input"):
            ws.input_buffer(ws.input_capacity + 1)
    with pytest.raises(WorkspaceCapacityError, match="input rows"), ws.borrow(17, 1):
        pytest.fail("oversize inputs must be rejected before the forward")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA kernels"))])
@pytest.mark.parametrize("selected", [(35, 42, 519), (35, 519), (42, 519), (519,)])
def test_fork_destinations_and_cow(device, selected):
    spec = MemorySpec(torch.float16, (AttentionSpec(0, (1, 8)),),
                      (RecurrentSpec(1, (1, 8, 8), (4, 8)),),
                      workspace=((64, 0, 0),), packed_inputs=True)
    cap = BlockPool.capacity_plan(spec, 1 << 20, 16, tokens=1024, chunk=0,
                                    model_limit=2048, requested=None)
    pool = BlockPool(spec, HybridMemoryManager(cap.budget, device=device), None)
    assert pool.rows == 16
    ws = pool.make_workspace(spec)
    kp, vp = pool.kv[0]

    def idx(slots):
        slots = torch.as_tensor(slots, device=device)
        return slots // pool.rows, slots % pool.rows

    def rows(mark):
        return [mark.blocks[1 + pos // pool.rows] * pool.rows + pos % pool.rows
                for pos in range(mark.position)]

    with ExitStack() as active:
        with pool.prepare([(0, 19)], {}, active) as seed:
            parent = seed.marks[0, 19][0]
            kp[idx(rows(parent))] = 7
            vp[idx(rows(parent))] = 9
        entry = Entry((), {19: parent}, {})
        job = Job(list(range(519)), [[1]], [(Read(None),)], start=19, resume=entry, marks=(35, 42, 519))
        bounds = PackedMaps.job(job, pool.rows)
        with ws.borrow(job.tokens, 3, index_bytes=bounds.nbytes):
            batch = pack([job], pool.device, indexed_context=True,
                         input_buffer=ws.input_buffer(job.tokens * PACKED_INPUT_BYTES))
            with pool.prepare([(0, pos) for pos in selected], {parent: parent._writer}, active,
                              resumes=batch.resumes) as io:
                io.resume_ids(batch.resumes)
                io.packed(batch, ws)
                slots = io.slot_mapping
                assert slots.ndim == 1 and slots.dtype == torch.int64
                assert slots.untyped_storage().data_ptr() == ws.storage.data_ptr()
                assert ws.index_bytes <= bounds.nbytes
                expected = []
                for pos in selected:
                    mark = io.marks[0, pos][0]
                    physical = rows(mark)
                    assert kp[idx(physical[16:19])].eq(7).all()
                    assert vp[idx(physical[16:19])].eq(9).all()
                    expected.extend(physical[max(19, mark.shared_blocks * pool.rows):])
                assert slots.tolist() == expected and len(set(expected)) == len(expected)
                if slots.is_cuda:
                    data = torch.arange(job.tokens, device=device, dtype=kp.dtype)
                    k = data[:, None, None].expand(-1, 1, 8).contiguous()
                    io.store(0, k, k + 1)
                    for pos in selected:
                        ids = rows(io.marks[0, pos][0])
                        assert torch.equal(kp[idx(ids[19:])], k[:pos-19])
                        assert torch.equal(vp[idx(ids[19:])], k[:pos-19] + 1)
                assert kp[idx(rows(parent))].eq(7).all() and vp[idx(rows(parent))].eq(9).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA kernels"))])
def test_layer_planes_share_block_and_copy_only_valid_tail(device):
    from flide.runtime.memory_profile import decoder_memory

    shapes = [(1, 8), (1, 8), (2, 8), (1, 4)]
    spec = MemorySpec(torch.float16, tuple(AttentionSpec(i, shape) for i, shape in enumerate(shapes)),
                      (RecurrentSpec(4, (1, 8, 8), (4, 8)),))
    budget = BlockPool.plan(spec, 1 << 16, 1)
    pool = BlockPool(spec, HybridMemoryManager(budget, device=device), None)
    page = pool.rows
    length = page + 3
    pool.storage.zero_()
    assert len(pool.kv_planes) == 3
    assert pool.block_bytes == page * spec.row_bytes
    with ExitStack() as stack:
        with pool.prepare([(0, length)], {}, stack) as seed:
            parent = seed.marks[0, length][0]
            src = parent.blocks[-1]
            offset = src * pool.block_bytes
            for i, (k, v) in pool.kv.items():
                for j, plane in enumerate((k, v)):
                    assert plane.shape == (pool.blocks, page, *shapes[i])
                    assert plane[src].is_contiguous()
                    assert plane[src].data_ptr() == pool.storage.data_ptr() + offset
                    offset += plane[src].nbytes
                    plane[src].fill_(2*i+j+1)
            assert offset == (src+1) * pool.block_bytes
        entry = Entry((), {length: parent}, {})
        resumes = [(0, entry, length)]
        with pool.prepare([(0, length+2)], {parent: parent._writer}, stack, resumes=resumes) as io:
            dst = io.marks[0, length+2][0].blocks[-1]
            assert dst != src
            io.packed(SimpleNamespace(ctx={"segments": [[(length, length+2, 0)]]}, resumes=resumes))
            for i, pair in pool.kv.items():
                for j, plane in enumerate(pair):
                    assert plane[dst, :3].eq(2*i+j+1).all()
                    assert plane[dst, 3:].eq(0).all()
                if io.slot_mapping.is_cuda:
                    data = pair[0].new_full((2, *shapes[i]), 100+i)
                    io.store(i, data, -data)
                    assert torch.equal(pair[0][dst, 3:5], data)
                    assert torch.equal(pair[1][dst, 3:5], -data)
            for i, pair in pool.kv.items():
                for j, plane in enumerate(pair):
                    assert plane[src].eq(2*i+j+1).all()
                    assert plane[dst, :3].eq(2*i+j+1).all()
                    assert plane[dst, 5:].eq(0).all()
        engine = SimpleNamespace(sessions=SimpleNamespace(entries={0: entry}))
        bb = SimpleNamespace(layers=[torch.nn.Identity()] * 5, layer_types=["attn"] * 4 + ["gdn"], _w=[{}]*5)
        assert decoder_memory(engine, bb)["totals"]["kv_bytes"] == length * spec.row_bytes
    pool.manager.check_invariants()
