from itertools import accumulate

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GDN kernels require CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_gdn_reads_shared_prefix_states(dtype):
    from flide.kernels.gdn import flat

    lengths = [23, 95, 134, 1]
    tokens = sum(lengths)
    cu_cpu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
    cu = cu_cpu.cuda()
    indices = torch.tensor([2, 0, 2, 1], device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(42)
    opts = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
    q = torch.randn((1, tokens, 16, 128), **opts)
    k = torch.randn(q.shape, **opts)
    v = torch.randn((1, tokens, 32, 128), **opts)
    g = torch.randn((1, tokens, 32), **opts)
    beta = torch.randn(g.shape, **opts)
    states = torch.randn((3, 32, 128, 128), device="cuda", generator=generator) * 0.025
    saved = states.clone()
    chunks = torch.tensor([(i, j) for i, length in enumerate(lengths)
                           for j in range((length + 63) // 64)], device="cuda", dtype=torch.int32)
    args = (torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1),
            v, g, beta.sigmoid(), torch.zeros(32, device="cuda"), torch.full((32,), -4.0, device="cuda"),
            cu, chunks, (len(lengths),), indices[:0].int())
    expected, expected_final = flat(*args, states.index_select(0, indices),
                                    torch.arange(len(lengths), device="cuda", dtype=torch.int32))
    output, final = flat(*args, states, indices.int())

    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    torch.testing.assert_close(final, expected_final, atol=0, rtol=0)
    torch.testing.assert_close(states, saved, atol=0, rtol=0)

    # Read a shared row twice and mix in a cold slot. Only two private destinations may change.
    src = torch.tensor([2, -1, 2, 1], dtype=torch.int32, device="cuda")
    dst = torch.tensor([4, -1, 3, -1], dtype=torch.int32, device="cuda")
    pool = torch.cat([states, torch.zeros_like(states)]).to(dtype)
    dense = pool.index_select(0, indices).float()
    dense[1].zero_()
    expected, expected_final = flat(*args, dense, torch.arange(4, device="cuda", dtype=torch.int32))
    output, final = flat(*args, pool, src, checkpoint=(pool, dst), indexed=True)
    assert torch.equal(output, expected)
    assert torch.equal(final, expected_final)
    assert torch.equal(pool[:3], saved.to(dtype))
    assert torch.equal(pool[4], expected_final[0].to(dtype))
    assert torch.equal(pool[3], expected_final[2].to(dtype))
    assert not pool[5].count_nonzero()

    # Two complete prefix hits, each feeding two question branches. A zero-row
    # prefix must pass its saved state to both branches without touching the pool.
    resume_ids = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    owners = torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.int32)
    before = pool.clone()
    branch_cu = torch.cat((cu.new_zeros(2), cu))
    branch_chunks = chunks.clone()
    branch_chunks[:, 0] += 2
    output, final = flat(*args[:7], branch_cu, branch_chunks, (2,), owners, pool, resume_ids, indexed=True)
    expected, _ = flat(*args, pool.float(), resume_ids[owners.long()])
    assert torch.equal(final, pool[resume_ids.long()].float())
    assert torch.equal(output, expected)
    assert torch.equal(pool, before)
    dense = pool[resume_ids.long()].float()
    output, final = flat(*args[:7], branch_cu, branch_chunks, (2,), owners, dense,
                         torch.arange(2, device="cuda", dtype=torch.int32), forward_empty=True)
    assert torch.equal(final, dense)
    assert torch.equal(output, expected)

    # All four queries read their checkpoints in place. The pool rows are
    # padded (as in the block allocator) and the logical IDs are permuted.
    padded = torch.empty((pool.shape[0], pool[0].numel() + 64), device="cuda", dtype=dtype)
    storage = padded[:, :-64].view_as(pool)
    storage.copy_(pool)
    table = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    direct, ht = flat(*args[:9], (), 1 - owners, storage, indexed=True, table=table, direct_branches=True)
    assert ht is None
    assert torch.equal(direct, expected)
    assert torch.equal(storage, before)

    # The first sequence now extends a cached prefix. Its first branch
    # consumes ht[0], and the other two read different cached states.
    ids = torch.tensor([-1, 0, 1], device="cuda", dtype=torch.int32)
    mixed, ht = flat(*args[:9], (1,), ids, storage, ids[2:], indexed=True,
                     table=table, direct_branches=True)
    initial = pool[[2, 2, 1, 2]].float()
    initial[1].copy_(ht[0])
    ref, finals = flat(*args, initial, torch.arange(4, device="cuda", dtype=torch.int32))
    assert torch.equal(ht, finals[:1])
    assert torch.equal(mixed, ref)
    assert torch.equal(storage, before)
