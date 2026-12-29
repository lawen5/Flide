"""Generate KV destinations once per forward. Reuse them for every attention layer."""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _make_slots(TABLE, RUNS, DEST, count, total, base, offset, PAGE: tl.constexpr, TILE: tl.constexpr):
    # Each run describes consecutive rows in both the logical KV and input stream.
    run = tl.program_id(0)
    if RUNS is not None:
        begin = tl.load(RUNS + 4 * run)
        end = tl.load(RUNS + 4 * (run + 1), mask=run + 1 < count, other=total)
        base = tl.load(RUNS + 4 * run + 2)
        offset = tl.load(RUNS + 4 * run + 3)
    else:
        begin = 0
        end = total
    for start in range(tl.program_id(1) * TILE, end - begin, tl.num_programs(1) * TILE):
        row = start + tl.arange(0, TILE)
        valid = row < end - begin
        pos = offset + row
        block = tl.load(TABLE + base + pos // PAGE, mask=valid, other=0)
        tl.store(DEST + begin + row, block.to(tl.int64) * PAGE + pos % PAGE, mask=valid)


def make_slots(table, descriptors, slots, runs, page):
    """Single-run appends need only two scalar arguments alongside the block table."""
    count = len(runs)
    longest = max((runs[i + 1][0] if i + 1 < count else len(slots)) - r[0]
                  for i, r in enumerate(runs))
    tiles = min(triton.cdiv(longest, 256), max(1, 1024 // count))
    _make_slots[(count, tiles)](table, descriptors, slots, count, len(slots),
                                runs[0][2], runs[0][3], page, 256)


@triton.jit
def _store(K, V, KP, VP, DST, RUNS, count, first, sk, sv, block_stride,
           PAGE: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    # Slots are shared by all layers. The view's base selects the layer,
    # and the stride skips the other layers when crossing a page boundary.
    slot = tl.load(DST + row)
    if slot < 0:
        return
    dst = (slot // PAGE) * block_stride + (slot % PAGE) * WIDTH
    if RUNS is None:
        src = row + first
    else:
        # Forks can reuse the same projection in several destinations. Find
        # its source run without materializing another per-token address array.
        low = 0
        high = count
        while high - low > 1:
            mid = low + (high - low) // 2
            before = tl.load(RUNS + 4 * mid) <= row
            low = tl.where(before, mid, low)
            high = tl.where(before, high, mid)
        src = tl.load(RUNS + 4 * low + 1) + (row - tl.load(RUNS + 4 * low))
    k = tl.load(K + src.to(tl.int64) * sk + col, mask=col < WIDTH, other=0.)
    v = tl.load(V + src.to(tl.int64) * sv + col, mask=col < WIDTH, other=0.)
    tl.store(KP + dst + col, k, mask=col < WIDTH)
    tl.store(VP + dst + col, v, mask=col < WIDTH)


def store_cache(k, v, kp, vp, slots, first, runs):
    width = k.shape[1] * k.shape[2]
    assert k.stride(1) == v.stride(1) == k.shape[2] and k.stride(2) == v.stride(2) == 1
    assert kp.ndim == vp.ndim == 4 and kp.stride() == vp.stride() and kp.stride(1) == width
    _store[(len(slots), triton.cdiv(width, 256))](
        k, v, kp, vp, slots, runs, len(runs) if runs is not None else 0,
        first, k.stride(0), v.stride(0), kp.stride(0), kp.shape[1], width, 256)

@triton.jit
def _live_slots(TABLE, JOB, POS, SLOTS, N: tl.constexpr, PAGE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = row < N
    job = tl.load(JOB + row, valid, 0)
    pos = tl.load(POS + row, valid, 0)
    # Terminal streams have no writable prefix. Padding has a zero-length header.
    base = tl.load(TABLE + job * 3)
    end = tl.load(TABLE + job * 3 + 1)
    write = valid & (pos < end)
    block = tl.load(TABLE + base + pos // PAGE, write, 0)
    slot = block.to(tl.int64) * PAGE + pos % PAGE
    tl.store(SLOTS + row, tl.where(write, slot, -1), valid)


def live_slots(table, jobs, positions, slots, page):
    """One graph-sized slot vector reused by every layer, including mixed terminal and saving parts."""
    _live_slots[(triton.cdiv(len(slots), 256),)](table, jobs, positions, slots, len(slots), page, 256)
