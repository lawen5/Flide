"""Indexed Q/K projections for a decision followed by its options."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["capacity"])
def _project(X, W, B, TASKS, OUT, capacity, H: tl.constexpr, D: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # TASKS = [number of queries, total reads, query rows..., key rows...].
    # Separate the tiles at the group boundary so each tile loads one weight.
    nq = tl.load(TASKS)
    valid = tl.load(TASKS + 1)
    tile = tl.program_id(0)
    q_tiles = (nq + BM - 1) // BM
    query = tile < q_tiles
    start = tl.where(query, tile * BM, nq + (tile - q_tiles) * BM)
    stop = tl.where(query, nq, valid)
    offsets = start + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    if tile >= q_tiles:
        # The graph reuses OUT across different batch sizes. Only K tiles
        # own padding, including when the startup probe has no options.
        pad = (offsets >= valid) & (offsets < capacity)
        tl.store(OUT + offsets[:, None].to(tl.int64) * D + cols[None, :], 0.,
                 pad[:, None] & (cols[None, :] < D))
    if start >= stop:
        return

    live = offsets < stop
    rows = tl.load(TASKS + 2 + offsets, live, other=0).to(tl.int64)
    weights = cols.to(tl.int64) + tl.where(query, 0, D)
    acc = tl.full((BM, BN), 0., tl.float32)
    for base in range(0, H, BK):
        k = base + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * H + k[None, :], live[:, None] & (k[None, :] < H), other=0.)
        w = tl.load(W + weights[None, :] * H + k[:, None], (cols[None, :] < D) & (k[:, None] < H), other=0.)
        acc = tl.dot(x.to(tl.float32), w, acc, input_precision="ieee")
    bias = tl.load(B + weights, cols < D, other=0.)
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc + bias[None, :],
             live[:, None] & (cols[None, :] < D))


def project(hidden, weight, bias, tasks):
    """Scatter one FP32 projection per live read back to the original row order."""
    capacity, width = hidden.shape
    dim = weight.shape[0] // 2
    assert weight.shape == (2 * dim, width) and bias.shape == (2 * dim,)
    assert tasks.shape == (capacity + 2,) and tasks.dtype == torch.int32
    assert all(t.is_contiguous() for t in (hidden, weight, bias, tasks))
    out = torch.empty((capacity, dim), device=hidden.device, dtype=torch.float32)
    bm, bn, bk = 16, 64, 32
    # At most one extra tile for the independent Q and K tails.
    grid = (triton.cdiv(capacity, bm) + 1, triton.cdiv(dim, bn))
    _project[grid](hidden, weight, bias, tasks, out, capacity, width, dim, bm, bn, bk)
    return out


# SPDX-License-Identifier: Apache-2.0
