from itertools import accumulate

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GDN kernels require CUDA")
def test_packed_gdn_reads_shared_prefix_states():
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
