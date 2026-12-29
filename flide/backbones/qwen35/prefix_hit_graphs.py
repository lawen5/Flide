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
        # The caller holds the read leases and workspace stream lock through
        # packing, replay and the output copies.
        ws = getattr(bb, "layer_workspace", None)
        if (ws is None or ws.pool is None or ws.pool is not io.pool or not ws.packed_inputs
                or batch.input_ids.data_ptr() != ws.inputs.data_ptr()):
            return bb.forward(batch)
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
        # pack() has refreshed all five columns. Stage the page IDs through
        # the same resident table as eager forwards, including on replay.
        io.packed(batch, ws)
        buffers = (ws.scratch, io.pool.storage, batch.input_ids, batch.positions,
                   batch.job, batch.branch, batch.key_ranges, io.block_table)
        # Captured kernels retain their original addresses. is_set_to checks
        # storage, offset, size and stride without reading device contents.
        if saved is None or not all(a.is_set_to(b) for a, b in zip(buffers, saved[3])):
            # Materialize CPU-derived metadata before entering capture.
            io.bind(bb._gdn_layout(batch), batch.saved)
            bb._attn_meta(batch)
            batch.cache["hit_graph"] = True
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(bb.device), torch.cuda.graph(graph, capture_error_mode="thread_local"):
                outputs = bb.forward(batch)
            self.graphs[key] = (graph, batch, outputs, buffers)
            # The static descriptors must never own live checkpoint leases.
            batch.jobs = []
            batch.resumes = []
            io.reads.clear()
        else:
            graph, static, outputs, _ = saved
            static.cache["state_io"].mapping.copy_(io.mapping)
        graph.replay()
        self.replays += 1
        # Heads can keep on-device outputs across another replay.
        return {layer: y.clone() for layer, y in outputs.items()}
