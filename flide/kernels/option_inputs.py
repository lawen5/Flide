"""Expand breadth-first option metadata into fixed-address CUDA graph inputs."""
import triton
import triton.language as tl


@triton.jit
def expand_options(DATA, IDS, POS, SRC, RANGES, CU, PARENTS, BOUNDS, CHUNK_NODES,
                   STARTS, DEST, BASE, TABLE, SLOTS, WINDOW,
                   READ_NODES, READS, DECISIONS, TASKS, READ_LIMIT: tl.constexpr,
                   T: tl.constexpr, STEPS: tl.constexpr,
                   PAGE: tl.constexpr, BLOCK: tl.constexpr,
                   TILE_FLAGS=None, BLOCK_M: tl.constexpr = 0):
    n = tl.load(DATA)
    roots = tl.load(BOUNDS + 1)
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = x < n

    # Upper bound skips empty (fully cached) roots. Padding is a separate
    # leaf. Each chunk starts at its first token, other entries are empty.
    node = tl.full((BLOCK,), 0, tl.int32)
    end = tl.load(BOUNDS + 3) + node
    for _ in tl.static_range(STEPS):
        mid = (node + end) // 2
        right = tl.load(CU + mid) <= x
        node = tl.where(right, mid, node)
        end = tl.where(right, end, mid)
    # Lanes past T must not treat the last leaf's parent as a root.
    # Keep [n, T) on its own padding leaf for the recurrent chunks.
    node = tl.where(x < T, node, 0)
    lo = tl.load(CU + node).to(tl.int32)
    local = x - lo
    tl.store(CHUNK_NODES + x, tl.where(local % 64 == 0, node, -1), x < T)

    internal = tl.load(BOUNDS + 2)
    nodes = tl.load(DATA + 1)
    ids = DATA + 3
    sources = ids + n
    leaf_groups = sources + nodes
    groups = leaf_groups + (nodes - internal)
    src_start = tl.load(sources + node, live, other=0)
    tl.store(IDS + x, tl.load(ids + src_start + local, live, other=0), x < T)

    # A read identifies a leaf. Its last token supplies the hidden state,
    # and the first read of its group supplies the pointer query.
    valid = tl.load(DATA + 2)
    active = x < valid
    leaf_id = tl.load(READ_NODES + x, active, other=internal)
    owner = tl.load(leaf_groups + (leaf_id - internal), active, other=0)
    query = tl.load(groups + 6 * owner + 5, active, other=0)
    if TILE_FLAGS is not None:
        # Padding forms a separate run. Of the reordered read rows, only
        # a decision immediately followed by its first option shares a tile.
        tl.store(TILE_FLAGS + x, local % BLOCK_M == 0, x < T)
        prev = tl.load(READ_NODES + x - 1, active & (x > 0), other=-1)
        decision_id = tl.load(groups + 6 * owner, active, other=0)
        first_option = tl.load(groups + 6 * owner + 4, active, other=0)
        pair = (prev == decision_id) & (tl.load(CU + leaf_id, active, other=0) == first_option)
        begin = tl.where(active, ~pair, (x - valid) % BLOCK_M == 0)
        tl.store(TILE_FLAGS + T + x, begin, x < READ_LIMIT)
    last = tl.load(CU + leaf_id + 1, active, other=1) - 1
    tl.store(READS + x, last, x < READ_LIMIT)
    tl.store(DECISIONS + x, query, x < READ_LIMIT)
    if TASKS is not None:
        # Leaves and reads are both grouped in branch order. Each group
        # contributes one Q, so x has owner + 1 preceding Qs if it is a K.
        nq = tl.load(leaf_groups + (nodes - internal - 1)) + 1
        if tl.program_id(0) == 0:
            tl.store(TASKS, nq)
            tl.store(TASKS + 1, valid)
        task = tl.where(x == query, owner, nq + x - owner - 1)
        tl.store(TASKS + 2 + task, x, active)

    # Recover the two ancestors. Shared decisions inherit GDN from the
    # root but attend to all instructions and options of their own group.
    leaf = (node >= internal) & live
    group = tl.load(leaf_groups + (node - internal), leaf, other=0)
    meta = groups + 6 * group
    decision = node == tl.load(meta, leaf, other=-1)
    parent = tl.load(PARENTS + node, leaf, other=0)
    inst = tl.where(leaf, parent, node)
    root = tl.load(PARENTS + inst, inst >= roots, other=0)
    root = tl.where(inst < roots, inst, root)
    root_lo = tl.load(CU + root).to(tl.int32)
    root_hi = tl.load(CU + root + 1).to(tl.int32)
    start = tl.load(STARTS + root, live, other=0)
    inst_lo = tl.load(CU + inst).to(tl.int32)
    inst_hi = tl.load(CU + inst + 1).to(tl.int32)
    pos = start + local + tl.where(node >= roots, root_hi - root_lo, 0)
    pos += tl.where(leaf, inst_hi - inst_lo, 0)
    pos = tl.where(decision, tl.load(meta + 1, decision, other=0), pos)
    tl.store(POS + x, tl.where(live, pos, 0), x < T)

    # Span zero belongs to cached KV in paged graphs. All other bounds
    # refer to the live stream. Padded queries attend to themselves only.
    if TABLE is not None:
        base = tl.load(BASE + root, live, other=0) * PAGE
        cached = live & (start > 0)
        tl.store(RANGES + x, tl.where(cached, base, 0), x < T)
        tl.store(RANGES + T + x, tl.where(cached, base + start, 0), x < T)
        spans = RANGES + 2 * T
    else:
        spans = RANGES
        tl.store(RANGES + 6 * T + x, 0, x < T)
        tl.store(RANGES + 7 * T + x, 0, x < T)
    have_root = root_hi > root_lo
    a = tl.where(have_root, root_lo, 0)
    b = tl.where(node < roots, x + 1, tl.where(have_root, root_hi, 0))
    c = tl.where(node >= roots, inst_lo, 0)
    d = tl.where(leaf, inst_hi, tl.where(node >= roots, x + 1, 0))
    c = tl.where(decision, tl.load(meta + 2, decision, other=0), c)
    d = tl.where(decision, tl.load(meta + 3, decision, other=0), d)
    e = tl.where(decision, tl.load(meta + 4, decision, other=0), lo)
    tl.store(spans + x, tl.where(live, a, x), x < T)
    tl.store(spans + T + x, tl.where(live, b, x + 1), x < T)
    tl.store(spans + 2 * T + x, tl.where(live, c, 0), x < T)
    tl.store(spans + 3 * T + x, tl.where(live, d, 0), x < T)
    tl.store(spans + 4 * T + x, tl.where(leaf, e, 0), x < T)
    tl.store(spans + 5 * T + x, tl.where(leaf, x + 1, 0), x < T)
    tl.store(RANGES + 8 * T + x, 0, x < T)
    tl.store(RANGES + 9 * T + x, 0, x < T)

    # A tap can cross the option and instruction boundaries, then read
    # the root's saved convolution history. Ignore unrelated sibling rows.
    for d in tl.static_range(1, 4):
        cur = node
        src = x - d
        begin = lo
        for _ in tl.static_range(2):
            cross = (src < begin) & (cur >= roots)
            parent = tl.load(PARENTS + cur, cross, other=0)
            prev = tl.load(CU + parent + 1).to(tl.int32)
            src = tl.where(cross, prev - (begin - src), src)
            cur = tl.where(cross, parent, cur)
            begin = tl.load(CU + cur).to(tl.int32)
        resume = tl.load(PARENTS + cur)
        start = tl.load(STARTS + cur, cur < roots, other=0)
        history = tl.where((resume >= 0) & (start >= begin - src), T + 4 * resume + 4 + src - begin, -1)
        idx = tl.where(src < begin, history, src)
        tl.store(SRC + (d - 1) * T + x, tl.where(live, idx, -1), x < T)

    if SLOTS is not None:
        write = tl.load(DEST + node, node < roots, other=-1) >= 0
        base = tl.load(BASE + node, write, other=0)
        pos = tl.load(STARTS + node, write, other=0) + local
        page = tl.load(TABLE + base + pos // PAGE, write, other=0)
        tl.store(SLOTS + x, tl.where(write, page.to(tl.int64) * PAGE + pos % PAGE, -1), x < T)
        # A short extension retains the tail of the old window.
        save = tl.load(DEST + x, x < roots, other=-1) >= 0
        length = tl.load(STARTS + x, save, other=0)
        slot = tl.load(PARENTS + x, save, other=-1)
        left = tl.load(CU + x, save, other=0).to(tl.int32)
        right = tl.load(CU + x + 1, save, other=0).to(tl.int32)
        for j in tl.static_range(4):
            row = right - 4 + j
            old = tl.where((slot >= 0) & (length >= left - row), T + 4 * slot + 4 + row - left, -1)
            tl.store(WINDOW + 4 * x + j, tl.where(row >= left, row, old), save)


@triton.jit
def compact_chunks(NODES, CU, CHUNKS, T: tl.constexpr, SCAN: tl.constexpr):
    """One stable scan per replay. Row zero holds the number of live pairs.
    Empty roots have no chunks. The padding leaf has to produce finite rows.
    """
    x = tl.arange(0, SCAN)
    node = tl.load(NODES + x, x < T, other=-1)
    valid = node >= 0
    first = tl.load(CU + node, valid, other=0).to(tl.int32)
    idx = tl.cumsum(valid.to(tl.int32), axis=0)
    tl.store(CHUNKS + 2 * idx, node, valid)
    tl.store(CHUNKS + 2 * idx + 1, (x - first) // 64, valid)
    tl.store(CHUNKS, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def compact_tiles(FLAGS, TILES, READ_TILES, T: tl.constexpr, READ_LIMIT: tl.constexpr, SCAN: tl.constexpr):
    """Scan full and read rows once per replay. Mask the scan past each capacity."""
    reads = tl.program_id(0) == 1
    n = tl.where(reads, READ_LIMIT, T)
    out = tl.where(reads, READ_TILES, TILES)
    x = tl.arange(0, SCAN)
    first = tl.load(FLAGS + tl.program_id(0) * T + x, x < n, other=0).to(tl.int32)
    idx = tl.cumsum(first, axis=0)
    count = tl.sum(first, axis=0)
    tl.store(out + idx, x, first != 0)
    tl.store(out, count)
    tl.store(out + count + 1, n)


# SPDX-License-Identifier: Apache-2.0
