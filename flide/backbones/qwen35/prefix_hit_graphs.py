"""Bounded CUDA graphs for repeatedly observed, fully cached text shapes."""
from collections import OrderedDict
import torch


class PrefixHitGraphs:
    def __init__(self):
        self.graphs = {}
        self.seen = OrderedDict()
        self.replays = 0

    @torch.inference_mode()
    def run(self, bb, batch, io):
        # The caller holds both the read leases and the workspace stream lock.
        # Keep every tensor read by the captured graph alive. Only the suffix
        # token IDs and the two physical address tables change between replays.
        job = batch.jobs[0]
        key = (job.start, tuple(map(len, job.suffixes)),
               tuple(tuple((r.head, r.layer, tuple(r.positions)) for r in branch) for branch in job.reads))
        saved = self.graphs.get(key)
        if saved is None:
            if len(self.graphs) >= 4:
                return bb.forward(batch)
            if key not in self.seen:
                self.seen[key] = True
                if len(self.seen) > 64:
                    self.seen.popitem(last=False)
                return bb.forward(batch)
            # A packed batch borrows these columns only until this forward
            # ends. Give the graph static inputs once, before deriving views.
            for field in ("input_ids", "positions", "job", "branch", "key_ranges"):
                setattr(batch, field, getattr(batch, field).clone())
            # Materialize CPU-derived metadata before entering capture.
            io.bind(bb._gdn_layout(batch), batch.saved)
            io.packed(batch)
            io.graph_pages = io._pages(job.resume.states[job.start])
            bb._attn_meta(batch)
            batch.cache["hit_graph"] = True
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(bb.device), torch.cuda.graph(graph, capture_error_mode="thread_local"):
                outputs = bb.forward(batch)
            self.graphs[key] = (graph, batch, outputs)
            # The static descriptors must never own live checkpoint leases.
            batch.jobs = []
            batch.resumes = []
            io.reads.clear()
        else:
            graph, static, outputs = saved
            old = static.cache["state_io"]
            static.input_ids.copy_(batch.input_ids)
            old.mapping.copy_(io.mapping)
            mark = job.resume.states[job.start]
            pages = io._pages(mark)
            if pages != old.graph_pages:
                first = next(i for i, (a, b) in enumerate(zip(old.graph_pages, pages)) if a != b)
                old.block_table[1+first:].copy_(torch.tensor(pages[first:], dtype=torch.int32, device="cpu"))
                old.graph_pages = pages
        graph.replay()
        self.replays += 1
        # Heads can keep on-device outputs across another replay.
        return {layer: y.clone() for layer, y in outputs.items()}
