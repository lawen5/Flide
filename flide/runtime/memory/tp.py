"""Tensor-parallel memory protocol. Rank zero owns IDs, workers own only local shard data."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from ...backbones.pack import Job, PACKED_INPUT_BYTES, pack
from ...states import ArenaRows, Entry
from .manager import HybridMemoryManager
from .kv_arena import PAGE
from .checkpoint import PrefixCheckpoint
from .block_pool import BlockPool


def capture_graphs(graphs, method, args, kwargs):
    """Capture before any rank replays. Only method arguments or shape IDs cross the pipe."""
    if method == "capture_keys":
        for key in args:
            graphs.capture_graph_key(key)
    else:
        return getattr(graphs, method)(*args, **kwargs)


def worker_memory(bb, command, *args):
    """Synchronous startup operations. No weight or activation tensors cross the pipe."""
    if command == "layout":
        return bb.memory_spec(*args)
    if command == "graph_keys":
        graphs = bb.request_graphs()
        if args:
            capture_graphs(graphs, *args)
        return graphs.captured_flat_keys() if graphs is not None else None
    if command == "profile":
        from .capacity import profile_batch
        spec, tokens, limit, index_bytes = args
        peak, stats = profile_batch(bb, spec, tokens, limit, index_bytes=index_bytes)
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(bb.device)
        return free, total, peak, stats["workspace_peak_bytes"]
    if command == "install":
        spec, budget = args
        pool = BlockPool(spec, HybridMemoryManager(budget, device=bb.device), None)
        bb.layer_workspace = pool.make_workspace(spec)
        return
    if command == "drop":
        bb.layer_workspace = None
        return
    raise ValueError(f"unknown memory operation {command}")


def _pages(rows):
    if not isinstance(rows, ArenaRows):
        raise ValueError("tensor parallel KV snapshots require pooled ArenaRows on every rank")
    return {k: (len(ids), (ids[::PAGE] // PAGE).astype(np.int32)) for k, ids in rows.rows.items()}


def _rows(store, groups):
    rows = {k: (ids.astype(np.int64)[:, None] * PAGE + np.arange(PAGE)).reshape(-1)[:n]
            for k, (n, ids) in groups.items()}
    return ArenaRows(store, rows)


@dataclass
class ShardBatch:
    """A packed launch with page IDs instead of Entries, CUDA tensors or live Leases."""

    jobs: list[Job]
    marks: dict
    sources: dict
    targets: dict
    recurrent: bool
    levels: int
    append_start: int = 0
    intermediate: bool = False
    uses_accumulator: bool = False

    @classmethod
    def encode(cls, batch):
        from ..schedule import levels
        count = sum(map(levels, batch.jobs))
        io = batch.cache.get("state_io")
        jobs = [replace(job, resume=None) if job.resume is not None else job for job in batch.jobs]
        if io is None:
            sources = {j: _pages(entry.kv) for j, entry, _ in batch.resumes}
            targets = {j: _pages(save["kv"]) for j, save in batch.saved.items()}
            if batch.marks.keys() - targets.keys():
                raise ValueError("tensor parallel checkpoint writes require pooled destinations")
            return cls(jobs, batch.marks, sources, targets, False, count)
        sources = {}
        for j, entry, pos in batch.resumes:
            mark = entry.states.get(pos)
            if not isinstance(mark, PrefixCheckpoint) or mark.pool is not io.pool or mark.position != pos:
                raise ValueError("tensor parallel resume requires a local pooled PrefixCheckpoint")
            sources[j] = mark.blocks
        targets = {key: (mark.blocks, mark.shared_blocks) for key, (mark, _) in io.marks.items()}
        return cls(jobs, batch.marks, sources, targets, True, count, io.append_start, io.intermediate,
                   io.accumulator is not None)

    def unpack(self, ws, inputs=None):
        pool = ws.pool
        jobs = list(self.jobs)
        reads = []
        for j, source in self.sources.items():
            pos = jobs[j].start
            if self.recurrent:
                mark = PrefixCheckpoint(pool, pos, None, source)
                reads.append(mark)
                entry = Entry((), {pos: mark}, {})
            else:
                entry = Entry((), {pos: {}}, _rows(pool.store, source))
            jobs[j] = replace(jobs[j], resume=entry)
        batch = pack(jobs, pool.device, indexed_context=self.recurrent, input_buffer=inputs)
        batch.marks = self.marks
        if not self.recurrent:
            for j, groups in self.targets.items():
                batch.saved[j] = {"states": {max(self.marks[j]): {}}, "kv": _rows(pool.store, groups)}
            return batch
        targets = {}
        for key, (blocks, shared) in self.targets.items():
            mark = PrefixCheckpoint(pool, key[1], None, blocks)
            mark.shared_blocks = shared
            targets[key] = (mark, blocks[0])
        io = pool.io_type(pool, reads, targets)
        io.append_start, io.intermediate = self.append_start, self.intermediate
        if self.uses_accumulator:
            if ws.accumulator is None:
                raise RuntimeError("missing local FP32 accumulator for chunked prefill")
            io.bind_accumulator(ws.accumulator)
        batch.cache["state_io"] = io
        return batch

    def run(self, bb, pad_to):
        ws = bb.layer_workspace
        tokens = sum(job.tokens for job in self.jobs)
        context = sum(len(job.prefix) for job in self.jobs) if ws.pool.store is not None else 0
        with ws.borrow(tokens, self.levels, context):
            batch = self.unpack(ws, ws.input_buffer(tokens * PACKED_INPUT_BYTES))
            return bb.forward(batch, pad_to=pad_to)
