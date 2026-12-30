"""Startup-captured isolated-option graphs for cold and paged batches."""
import logging
from bisect import bisect_left
from types import SimpleNamespace

import torch

from ... import settings
from ...formats.base import Read
from ...kernels.attention import _config
from ...kernels.attention_tree import TreeTiles
from ...kernels.option_inputs import compact_chunks, compact_tiles, expand_options
from ...runtime.option_tree import grouped_projection, option_layout
from ..pack import Job
from ..parallel import capturing
from .gdn_io import GatedDeltaIO
from .prefix_hit_graphs import PooledGraphs

log = logging.getLogger("flide.graphs")


class OptionInputs:
    """Compact breadth-first nodes. Only internal nodes consume recurrent state."""

    def __init__(self, ws, length, paged, slots, head=None, read_limit=None, tile_size=0):
        self.pool = pool = ws.pool
        self.length = length
        self.head = head
        self.plan = SimpleNamespace(has_cached_span0=paged, page_size=pool.rows)
        self.slots = slots
        # Each root has at least one instruction. Only a cached root can be
        # empty. Every other node, readout and live chunk needs a token.
        self.roots = roots = slots // 2
        self.count = length + roots + 1  # isolated padding leaf
        device = pool.device
        self.ids, self.positions = torch.empty(2, length, device=device, dtype=torch.long)
        self.src = torch.empty(3, length, device=device, dtype=torch.int32)
        self.ranges = torch.empty(10, length, device=device, dtype=torch.int32)
        self.chunk_nodes = torch.empty(length, device=device, dtype=torch.int32)
        self.chunks = torch.empty(length + 1, 2, device=device, dtype=torch.long)
        self.read_limit = read_limit or length
        self.reads, self.decisions = torch.empty(2, self.read_limit, device=device, dtype=torch.long)
        self.tasks = (torch.empty(self.read_limit + 2, device=device, dtype=torch.int32)
                      if grouped_projection(head, self.read_limit) else None)
        self.header = 2 * (self.count + 1) + self.read_limit + self.count + 4 + 3 * roots
        capacity = self.header + 3 + length + 2 * self.count + 6 * slots
        self.data = torch.empty(capacity, device=device, dtype=torch.int32)
        # Both slots start on an int64 boundary for the cumulative offsets.
        self.host = torch.empty((2, capacity + capacity % 2), dtype=torch.int32, pin_memory=self.data.is_cuda)
        self.columns = [tuple(x.numpy() for x in self.views(row)) for row in self.host]
        self.payloads = self.host[:, self.header:].numpy()
        self.pending = [torch.cuda.Event() if self.data.is_cuda else None for _ in self.host]
        self.next_host = 0
        cu, self.read_nodes, parents, bounds, self.starts, self.dest, self.base = self.views(self.data)
        self.io = self.window = None
        if paged:
            self.io = GatedDeltaIO(pool, [], {})
            self.io.indexed = True
            self.io.mapping = torch.empty(len(pool.layers), 2 * roots, device=device, dtype=torch.int32)
            self.io.slot_mapping = torch.empty(length, device=device, dtype=torch.long)
            self.io.first_row, self.io.source_runs = 0, None
            self.window = torch.empty(4 * roots, device=device, dtype=torch.long)
            windows = torch.arange(roots, device=device, dtype=torch.int32)[:, None].repeat(1, 3)
            self.io.writes = self.dest, windows
            # BlockIO packs this table first in the leased index partition.
            self.io.block_table = ws.indices.view(torch.int32)
        self.layout = dict(cu=cu, chunks=self.chunks, first=None, h0=parents, src=self.src,
                           levels=(slots,), level_bounds=bounds, state_io=self.io, saves=[], cold=True,
                           window=self.window)
        self.tile_size = tile_size
        self.tile_flags = self.tiles = self.read_tiles = None
        if tile_size:
            self.tile_flags = torch.empty(length + self.read_limit, device=device, dtype=torch.uint8)
            self.tiles = torch.empty(length + 2, device=device, dtype=torch.int32)
            self.read_tiles = torch.empty(self.read_limit + 2, device=device, dtype=torch.int32)
            self.layout["attention_tiles"] = (TreeTiles(self.tiles, tile_size, persistent=True),
                                              TreeTiles(self.read_tiles, tile_size, persistent=True))

    def views(self, data):
        end = 2 * (self.count + 1)
        return (data[:end].view(torch.long),
                *data[end:self.header].split((self.read_limit, self.count, 4, self.roots, self.roots, self.roots)))

    def stage(self, flat, resumes, io):
        n = flat.packed_tokens
        roots, internal = len(flat.jobs), flat.internal
        nodes, count = len(flat.parents), len(flat.read_nodes)
        if n > self.length or internal > self.slots or not 0 < count <= self.read_limit:
            return 0
        if io is not None and (io.accumulator is not None or io.external):
            return 0
        marks = io.marks if io is not None else {}
        sources = {}
        if resumes or marks:
            if (self.io is None or io is None or self.pool is not io.pool or io.mapping is None
                    or io.mapping.shape[1] > self.io.mapping.shape[1] or io.block_table is None
                    or io.block_table.data_ptr() != self.io.block_table.data_ptr()
                    or io.block_table.numel() > self.io.block_table.numel()):
                return 0
            for j, pos in marks:
                if j >= roots or pos != len(flat.jobs[j].prefix) or pos <= flat.jobs[j].start:
                    return 0
            sources, _ = io.resume_ids(resumes)
            if resumes and not io.indexed:
                return 0
            self.io.mapping[:, :io.mapping.shape[1]].copy_(io.mapping)

        # Each host slot is reusable when its H2D copy finishes. The graph
        # reads only the device buffer after that point.
        idx = self.next_host
        event = self.pending[idx]
        if event is not None and not event.query():
            event.synchronize()
        cu, rows, parents, bounds, starts, dest, base = self.columns[idx]
        cu[:nodes + 1] = flat.cu
        cu[nodes + 1:] = self.length
        parents[:nodes] = flat.parents
        parents[nodes] = 0  # padding leaf
        bounds[:] = 0, roots, internal, nodes + int(n < self.length)
        dest.fill(-1)
        base.fill(0)
        for j, job in enumerate(flat.jobs):
            parents[j] = sources.get(j, -1)
            starts[j] = job.start
            if job.start:
                base[j] = io.option_pages[j]
                if int(base[j]) * self.pool.rows + job.start > 2**31 - 1:
                    raise ValueError("option tree page offsets exceed int32")
        for (j, _), (_, slot) in marks.items():
            dest[j], base[j] = slot, io.option_pages[j]
        rows[:count] = flat.read_nodes

        # The variable payload contains the unpermuted token IDs, one source
        # per node, one group ID per leaf and six scalars per decision.
        data = self.payloads[idx]
        data[:3] = n, nodes, count
        flat.write_ids(data[3:3+n])
        at = 3 + n
        data[at:at+nodes] = flat.sources
        at += nodes
        data[at:at+nodes-internal] = flat.leaf_groups
        at += nodes - internal
        end = at + 6 * len(flat.groups)
        data[at:end].reshape(-1, 6)[:] = flat.groups
        size = self.header + end
        self.data[:size].copy_(self.host[idx, :size], non_blocking=True)
        if event is not None:
            event.record(torch.cuda.current_stream(self.data.device))
        self.next_host = 1 - idx
        return count

    def expand(self):
        t = self.length
        io = self.io
        if io is not None:
            io.writes[1][:, 2].copy_(self.dest)
        expand_options[((t + 127) // 128,)](
            self.data[self.header:], self.ids, self.positions, self.src, self.ranges,
            self.layout["cu"], self.layout["h0"], self.layout["level_bounds"], self.chunk_nodes,
            self.starts, self.dest, self.base, io.block_table if io else None,
            io.slot_mapping if io else None, self.window, self.read_nodes, self.reads, self.decisions,
            self.tasks, self.read_limit, t, self.count.bit_length(), self.pool.rows, 128,
            self.tile_flags, self.tile_size)
        scan = 1 << (t - 1).bit_length()
        compact_chunks[(1,)](self.chunk_nodes, self.layout["cu"], self.chunks, t, scan)
        if self.tile_size:
            compact_tiles[(2,)](self.tile_flags, self.tiles, self.read_tiles, t, self.read_limit, scan)

    def forward(self, bb):
        self.expand()
        h = bb.lm.embed_tokens(self.ids)
        cos, sin = bb.lm.rotary_emb(h[None], self.positions.view(1, 1, self.length).expand(3, 1, self.length))
        h = bb._tree_layers(h, cos[0], sin[0], self.plan, self.layout, self.reads, self.ranges,
                            None, [], {}, {}, self.io)
        if self.head is None:
            return h
        if self.tasks is not None:
            return self.head.score_options(h, self.decisions, self.tasks)
        return self.head.score_options(h, self.decisions)


# Four intervals per doubling through 1024, then one graph every 256
# tokens. Use the same grid for capture and dispatch even on partial binds.
def _token_sizes(limit):
    small = (n for base in (32, 64, 128, 256, 512) for n in range(base, base * 2, base // 4))
    return tuple(n for n in small if n <= limit) + tuple(range(1024, limit + 1, 256))


class OptionGraphs(PooledGraphs):
    default_capture = 8192
    token_sizes = _token_sizes(default_capture)
    history = 0
    slots = 2  # Minimum probe: one state and one instruction.
    max_levels = None

    def __init__(self, *, paged):
        super().__init__()
        self.paged = paged
        self.head = None

    # A separate read axis bounds last-layer Q/FFN and pointer padding.
    # Factor-eight steps keep the number of startup captures small.
    read_sizes = (8, 64, 512)

    @property
    def lengths(self):
        return tuple(reversed(self.token_sizes))

    def _capture_lengths(self, max_tokens):
        self.token_sizes = _token_sizes(max_tokens)
        return self.lengths

    def _shapes(self, lengths):
        # Probe dense shapes first, then prioritize common small readouts.
        dense = [(t, t) for t in lengths]
        small = [(t, r) for r in self.read_sizes for t in lengths if r < t]
        return dense[:2] + small + dense[2:]

    def _record(self, bb, shape):
        length, reads = shape
        ws = bb.layer_workspace
        if self.paged and (not ws.pool.blocks or not ws.index_capacity):
            return False
        # The scheduler caps simultaneous states. A larger token bucket may
        # leave less room for states in the same fixed layer workspace.
        lo, hi = 0, min(length, self.max_levels if self.max_levels is not None else length)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if length <= ws.token_limit(ws.storage.nbytes, mid):
                lo = mid
            else:
                hi = mid - 1
        if lo < self.slots:
            return False
        try:
            with torch.cuda.device(bb.device), ws.borrow(length, lo):
                block = _config(bb.device, bb.dtype, bb.config.head_dim)["BLOCK_M"] if settings.batch_invariant else 0
                inputs = OptionInputs(ws, length, self.paged, lo, self.head, reads, block)
                job = Job([1] * (length - 3), [[1, 1, 1]], [(Read(None),)], option_groups=(((1, 1),),))
                inputs.stage(option_layout([job]), [], None)
                inputs.forward(bb)
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                with capturing(graph, self._pool, "thread_local"):
                    outputs = inputs.forward(bb)
                self.graphs[shape] = graph, inputs, outputs, ws
                return True
        except torch.OutOfMemoryError:
            raise
        except RuntimeError as exc:
            self.capture_failures += 1
            log.warning("Skipping option graph for %s: %s", shape, str(exc)[:200])
            return False

    def run(self, bb, flat, resumes, io, batch=None):
        # Never jump over a missing bucket to a much larger capture.
        index = bisect_left(self.token_sizes, flat.packed_tokens)
        if index == len(self.token_sizes):
            return None
        length = self.token_sizes[index]
        reads = next((r for r in self.read_sizes if len(flat.read_nodes) <= r < length), length)
        saved = self.graphs.get((length, reads))
        if (saved is None or saved[3] is not bb.layer_workspace
                or saved[3].pool is not saved[1].pool):
            return None
        graph, inputs, output, _ = saved
        cache = batch.cache if batch is not None else {}
        if inputs.head is not cache.get("option_head") or (io is not None and io.marks and batch is None):
            return None
        count = inputs.stage(flat, resumes, io)
        if not count:
            return None
        graph.replay()
        self.replays += 1
        if io is not None and io.marks:
            for (j, pos), (mark, _) in io.marks.items():
                batch.saved[j] = {"pos": pos, "states": {pos: mark}, "kv": {}}
        if inputs.head is not None:
            # Engine enqueues the host copy before releasing the workspace.
            return output[:count]
        return output[:count].clone()


# SPDX-License-Identifier: Apache-2.0
