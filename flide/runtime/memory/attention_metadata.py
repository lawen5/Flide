"""Forward-lived attention indices, in addition to the packed input columns."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .checkpoint import PrefixCheckpoint


def _aligned(size):
    return (size + 7) & ~7


def _table_bytes(words, writes, runs):
    # Single-run writes pass scalar offsets. Otherwise one int32 quadruple per run.
    if not writes:
        return 4 * words
    return _aligned(4 * words) + (16 * runs if runs > 1 else 0) + 8 * writes


@dataclass(frozen=True, slots=True)
class PackedMaps:
    """Bound page IDs, write destinations and source runs for a packed forward."""

    jobs: int = 0
    rows: int = 0
    external: int = 0
    writes: int = 0
    runs: int = 0
    pages: int = 0
    spans: int = 0
    needed: bool = False

    @classmethod
    def prefix(cls, length, start, marks, page, *, dense=False):
        cuts = sorted({m for m in marks if start < m <= length})
        # Every saved fork shares all full pages with its successor. Dropping
        # a cut removes its partial-page duplication. The original segments
        # are still in the packed stream and may be used by a later save.
        origin = 0 if dense else start
        breaks = ([start] if dense else []) + cuts
        last = origin
        pages = writes = runs = 0
        for pos in cuts:
            lo = max(origin, last // page * page)
            writes += pos - lo
            runs += bisect_right(breaks, pos) - bisect_right(breaks, lo)
            if pos != cuts[-1]:
                pages += (pos + page - 1) // page - lo // page
            last = pos
        pages += (last + page - 1) // page
        spans = int(start < length) + sum(m < length for m in cuts) + int(dense)
        return cls(1, length, start if dense else 0, writes, runs, pages, spans, bool(start or writes))

    @classmethod
    def job(cls, job, page):
        dense = bool(job.start and not isinstance(job.resume.states[job.start], PrefixCheckpoint))
        return cls.prefix(len(job.prefix), job.start, job.marks, page, dense=dense)

    def __add__(self, other):
        return PackedMaps(self.jobs + other.jobs, self.rows + other.rows, self.external + other.external,
                          self.writes + other.writes, self.runs + other.runs, self.pages + other.pages,
                          max(self.spans, other.spans), self.needed or other.needed)

    @property
    def words(self):
        return self.pages + self.jobs * (1 + 2 * self.spans)

    @property
    def nbytes(self):
        return _table_bytes(self.words, self.writes, self.runs) if self.needed else 0

    def limit(self, ws, levels):
        if self.rows > 2**31 - 1 or (self.needed and max(self.words, self.writes) > 2**31 - 1):
            return 0
        available = ws.storage.nbytes
        if self.rows and getattr(ws.pool, "store", None) is not None:
            # Packed KV-only attention materializes one prefix per job,
            # even when every job is reading the same physical pages.
            if self.rows > ws.pool.max_context_rows:
                return 0
            return ws.token_limit(available, levels, self.rows)
        if self.external:
            # External snapshots follow the live stream. Cached pool pages
            # remain directly addressable and need no per-layer staging.
            return ws.token_limit(available, levels, self.external, include_stream=True, index_bytes=self.nbytes)
        return ws.token_limit(available, levels, index_bytes=self.nbytes)


def chunk_map_bytes(length, page, chunk):
    """One growing page table, one run of new rows. Tail COW uses no slots."""
    return _table_bytes(1 + (length + page - 1) // page, chunk, 1)


def tree_map_bytes(plan, save_nodes, page):
    roots = {node.cached_page_base: node.cached_start for node in plan.nodes if node.cached_start}
    pages = sum((n + page - 1) // page for n in roots.values())
    saves = set(save_nodes)
    writes = runs = 0
    for nid in saves:
        node = plan.nodes[nid]
        end = node.pos_start + node.stream_hi - node.stream_lo
        path = [node]
        parent_end = 0
        while node.parent_id >= 0:
            node = plan.nodes[node.parent_id]
            path.append(node)
            if not parent_end and node.node_id in saves:
                parent_end = node.pos_start + node.stream_hi - node.stream_lo
        lo = max(node.cached_start, parent_end // page * page)
        if end > lo:
            writes += end - lo
            pages += (end + page - 1) // page - lo // page
            runs += sum(n.stream_hi > n.stream_lo and n.pos_start + n.stream_hi - n.stream_lo > lo
                        for n in path)
    return _aligned(plan.key_ranges.nbytes) + _table_bytes(pages, writes, runs)
