"""Exact attention metadata stays correct while lengths share one compiled kernel."""
import pytest
import torch

from flide.kernels.attention_backends import _prepare_exact

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="metadata kernels require CUDA")


def inputs(tokens, capacity, mode="dual"):
    rows = torch.arange(tokens, dtype=torch.int32)
    ranges = torch.stack((rows * 0, rows * 0 + capacity, rows // 17 * 17, rows + 1))
    if mode == "empty":
        ranges.zero_()
    elif mode == "invalid":
        ranges[1, tokens // 2] = capacity + 1
    elif mode == "window":
        ranges[0] = (rows - 31).clamp_min(0)
        ranges[1] = (rows + 1).clamp_max(capacity)
    tiles = torch.zeros((triton_tiles := (tokens + 63) // 64) + 1, 10, dtype=torch.int32)
    tiles[:triton_tiles, 0] = torch.arange(triton_tiles) * 64
    tiles[:triton_tiles, 1] = (tiles[:triton_tiles, 0] + 64).clamp_max(tokens)
    return ranges.cuda(), tiles.cuda()


def launch(ranges, rows, capacity):
    tokens, count = ranges.shape[1], rows.shape[0]
    options = dict(device=ranges.device, dtype=torch.int32)
    table = torch.empty(count, 10, **options)
    cuq, cuk = torch.empty(count + 1, **options), torch.empty(count + 1, **options)
    used, lengths = torch.empty(count, **options), torch.empty(count, **options)
    covered = torch.zeros(tokens, device=ranges.device, dtype=torch.uint8)
    kernel = _prepare_exact[(count,)](ranges, rows, table, cuq, cuk, used, lengths, covered,
                                      tokens, capacity, tokens, count, ranges.stride(1), ranges.stride(0))
    return kernel, (table, cuq, cuk, used, lengths, covered)


def source_bounds(lo, hi):
    nonempty = [(a, b) for a, b in zip(lo, hi) if a < b]
    if not nonempty:
        return [0, 0, 0, 0]
    begin, end = min(a for a, _ in nonempty), max(b for _, b in nonempty)
    full_begin = begin + max(max(lo) - begin + 63, 0) // 64 * 64
    full_end = full_begin + max(min(hi) - full_begin, 0) // 64 * 64
    if len(nonempty) != len(lo) or full_end <= full_begin:
        full_begin = full_end = end
    return [begin, full_begin, full_end, end]


def reference(ranges, rows, capacity):
    ranges, rows = ranges.cpu(), rows.cpu()
    tokens = ranges.shape[1]
    table, cuq, cuk, used, lengths = [], [], [], [], []
    covered = [0] * tokens
    for lo, hi, *_ in rows.tolist():
        positions = list(range(max(0, lo), min(hi, lo + 64, tokens)))
        a, b, c, d = [r[positions].tolist() for r in ranges]
        valid = 0 <= lo < hi <= tokens and hi - lo <= 64
        valid &= all(not (x < y and (x < 0 or y > limit))
                     for left, right, limit in ((a, b, capacity), (c, d, tokens))
                     for x, y in zip(left, right))
        first = source_bounds(a, b) if valid else [0] * 4
        second = source_bounds(c, d) if valid else [0] * 4
        table.append([lo, hi, *first, *second])
        cuq.append(max(lo, 0)); cuk.append(first[0])
        used.append(hi - lo if valid else 0)
        lengths.append(first[3] - first[0] + second[3] - second[0])
        for q in positions:
            covered[q] = int(valid)
    cuq.append(tokens); cuk.append(0)
    return (table, cuq, cuk, used, lengths, covered)


@pytest.mark.parametrize("tokens", [1, 2, 63, 64, 65, 257, 1024])
@pytest.mark.parametrize("mode", ["dual", "window", "empty", "invalid"])
def test_metadata_matches_cpu_reference(tokens, mode):
    capacity = tokens + 17
    ranges, rows = inputs(tokens, capacity, mode)
    _, outputs = launch(ranges, rows, capacity)
    expected = reference(ranges, rows, capacity)
    assert [value.cpu().tolist() for value in outputs] == list(expected)


def test_lengths_and_capacities_reuse_compiled_kernel():
    hashes = set()
    for tokens in (1, 2, 15, 16, 63, 64, 65, 127, 257, 1024, 4097):
        for capacity in (1, tokens, tokens + 17):
            ranges, rows = inputs(tokens, capacity)
            kernel, _ = launch(ranges, rows, capacity)
            hashes.add(kernel.hash)
    assert len(hashes) == 1, f"lengths generated {len(hashes)} kernel variants"


def test_metadata_graph_replay_reads_changed_ranges_and_tiles():
    tokens, capacity = 257, 512
    ranges, rows = inputs(tokens, capacity)
    for _ in range(2):
        launch(ranges, rows, capacity)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, outputs = launch(ranges, rows, capacity)
    for mode in ("dual", "invalid", "empty", "window"):
        changed, changed_rows = inputs(tokens, capacity, mode)
        changed_rows[-2, :2] = 0
        ranges.copy_(changed); rows.copy_(changed_rows)
        graph.replay()
        expected = reference(ranges, rows, capacity)
        assert [value.cpu().tolist() for value in outputs] == list(expected)


def test_partial_backend_coverage_preserves_generic_rows(monkeypatch):
    """A backend can fill only part of a tile. Never overwrite those rows on fallback."""
    from types import SimpleNamespace

    from flide.kernels import attention as attn, attention_backends

    t, d = 137, 64
    q = torch.randn(t, 4, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(t, 2, d, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    pos = torch.arange(t, device="cuda", dtype=torch.int32)
    zero = torch.zeros_like(pos)
    tok = (zero, zero, pos)
    qr = torch.stack((zero, zero, zero, pos + 1))
    cfg = dict(attn.config(q.device, q.dtype, d), GLUON=False)
    tiles = attn.block_ranges(*qr, cfg["BLOCK_M"], cfg["BLOCK_N"], exact=True)
    args = (q, k, v, k, v, tok, tok, tok, tiles, d ** -0.5)
    ref = attn.attention(*args, cfg=cfg, qranges=qr)
    mask = (pos % 3 == 0) | (pos < 65)
    meta = SimpleNamespace(covered=mask.byte())
    sentinel = torch.full_like(q, -123)
    monkeypatch.setattr(attention_backends, "optimized_attention", lambda *args: sentinel)
    out = torch.empty_like(q)
    assert attn.attention(*args, cfg={**cfg, "GLUON": True}, qranges=qr, out=out, backend_metadata=meta) is out
    assert torch.equal(out[mask], sentinel[mask])
    assert torch.equal(out[~mask], ref[~mask])
