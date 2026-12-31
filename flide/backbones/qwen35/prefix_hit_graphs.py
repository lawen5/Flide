"""Startup planning for CUDA graphs bound to a pooled Qwen workspace."""
import logging

import torch

from ...formats.base import FINAL, Read
from ...runtime.memory.checkpoint import PrefixCheckpoint
from ...states import Entry
from ..graph_plan import GraphPlan
from ..pack import PACKED_INPUT_BYTES, Job, pack
from ..parallel import capturing
from .gdn_io import GatedDeltaIO

log = logging.getLogger("flide.graphs")

# Packed columns have offsets proportional to the suffix length. Exact sizes
# avoid padding or rearranging the caller's input buffer on every replay.
_LENGTHS = (128, 64, 32, 16, 8, 4, 2, 1)
_HISTORY = 3  # Three convolution predecessors make the GDN layout independent of prefix length.


class PooledGraphs:
    """Probe representative shapes, then capture against the final workspace only once."""

    def __init__(self):
        self.graphs = {}
        self.replays = self.capture_failures = self.budget_skips = 0
        self.budget_bytes = self.used_bytes = self.peak_capture_bytes = 0
        self.graph_plan = self._pool = None
        self.workspace_bytes = 0

    def _clear(self):
        self.graphs.clear()
        self._pool = None

    def _capture_lengths(self, max_tokens):
        return [n for n in self.lengths if n <= max_tokens]

    def _shapes(self, lengths):
        return lengths

    @torch.inference_mode()
    def profile(self, bb, spec, max_tokens, *, model_limit=None, request_limit=None):
        """Probe with a single read-only block. Never retain the temporary addresses."""
        from ...runtime.memory.block_pool import BlockPool
        from ...runtime.memory.manager import HybridMemoryManager
        from ...runtime.memory.workspace import LayerWorkspace, layer_bytes

        if self.graph_plan is not None:
            raise RuntimeError("pooled graph shapes already planned")
        for limit in (model_limit, request_limit):
            if limit:
                max_tokens = min(max_tokens, limit - self.history)
        lengths = self._capture_lengths(max_tokens)
        self.graph_plan = GraphPlan(bb.device, self._shapes(lengths), retain=False)
        previous = getattr(bb, "layer_workspace", None)
        try:
            if lengths:
                budget = BlockPool.plan(spec, spec.block_layout()[0], None)
                probe = BlockPool(spec, HybridMemoryManager(budget, device=bb.device), None)
                probe.storage.zero_()
                size = layer_bytes(spec.workspace, lengths[0], self.slots) + 16
                bb.layer_workspace = LayerWorkspace(bb.device, size, probe, spec.workspace, packed_inputs=True,
                                                    input_tokens=lengths[0], index_bytes=16)
            self.graph_plan.profile(lambda n: self._record(bb, n))
            if self.graph_plan.sampled and self.slots > 1:
                # The normal batch target accounts for only one state. The
                # final pool adds its own index region, unlike the probe.
                self.workspace_bytes = layer_bytes(spec.workspace, lengths[0], self.slots)
        except torch.OutOfMemoryError:
            # Optional graphs must never prevent the mandatory workspace from fitting.
            self.capture_failures += 1
            self.graph_plan = GraphPlan(bb.device, (), retain=False)
            self.graph_plan.profile(None)
        finally:
            bb.layer_workspace = previous
            self._clear()

    @torch.inference_mode()
    def bind(self, bb):
        plan = self.graph_plan
        self.budget_bytes = plan.budget_bytes
        plan.bind(lambda n: self._record(bb, n), discard=self.graphs.pop)
        if plan.capture_oom:
            self.capture_failures += 1
            log.warning("Out of memory during CUDA graph binding. Retained %d graphs.", len(self.graphs))
        self.peak_capture_bytes = plan.peak_capture_bytes
        self.used_bytes = plan.used_bytes
        log.info("Pooled CUDA graphs: %d captured, %d bytes used, %d planned (delta %+d), %d skipped",
                 len(self.graphs), self.used_bytes, self.budget_bytes,
                 self.used_bytes - self.budget_bytes, plan.skipped)
        self.budget_skips = plan.skipped


class PrefixHitGraphs(PooledGraphs):
    """Exact-size single-branch text hits on a paged prefix."""

    lengths = _LENGTHS
    history = _HISTORY
    slots = 1

    def _record(self, bb, length):
        ws = bb.layer_workspace
        pool = ws.pool
        # All rows read the same placeholder block before serving starts.
        # Three predecessors are sufficient for the causal convolution. The
        # absolute position and attention ranges are inputs to the graph.
        start = _HISTORY
        pages = (start + pool.rows - 1) // pool.rows
        index_bytes = 4 * (1 + pages)
        if not pool.blocks or length > ws.input_tokens or ws.index_capacity < index_bytes:
            return False
        mark = PrefixCheckpoint(pool, start, None, (0,) * (len(pool.layers) + pages))
        entry = Entry([1] * start, {start: mark}, {})
        job = Job(entry.tokens, [[1] * length], [(Read(None),)], start=start, resume=entry)
        try:
            with torch.cuda.device(bb.device), ws.borrow(length, 0, index_bytes=index_bytes):
                batch = pack([job], bb.device, indexed_context=True,
                             input_buffer=ws.input_buffer(length * PACKED_INPUT_BYTES))
                io = GatedDeltaIO(pool, [mark], {})
                batch.cache.update(state_io=io, hit_graph=True)
                io.packed(batch, ws)
                io.bind(bb._gdn_layout(batch), batch.saved)
                bb.forward(batch)
                # Recompute positions and tile bounds inside capture so that
                # a replay can attend to a different number of cached pages.
                batch.cache.pop("attn", None)
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                with capturing(graph, self._pool, "thread_local"):
                    outputs = bb.forward(batch)
                self.graphs[length] = graph, batch, outputs, ws
                return True
        except torch.OutOfMemoryError:
            raise
        except RuntimeError as exc:
            self.capture_failures += 1
            log.warning("Skipping prefix hit graph for %d tokens: %s", length, str(exc)[:200])
            return False

    @torch.inference_mode()
    def run(self, bb, batch, io):
        """Read-only dispatch. An unplanned shape always takes the ordinary forward."""
        saved = self.graphs.get(batch.n_tokens)
        ws = getattr(bb, "layer_workspace", None)
        if (saved is None or ws is not saved[3] or ws.pool is not io.pool
                or batch.n_jobs != 1 or batch.n_branches != 1 or batch.n_prefix_tokens
                or batch.jobs[0].start < _HISTORY or batch.jobs[0].blocks or batch.embeds is not None or io.marks
                or len(batch.reads) != 1 or FINAL not in batch.reads or batch.reads[FINAL].numel() != 1
                or not batch.input_ids.is_set_to(saved[1].input_ids)):
            return bb.forward(batch)

        graph, static, outputs, _ = saved
        target = static.cache["state_io"]
        io.packed(batch, ws)
        # The table can grow or shrink. Its address remains fixed, and the
        # exact number of pages to read follows the current packed key ranges.
        if (io.span_count or io.external or io.block_table.data_ptr() != target.block_table.data_ptr()
                or io.mapping is None or io.mapping.shape != target.mapping.shape):
            ws._reset_forward()
            return bb.forward(batch)
        target.mapping.copy_(io.mapping)
        static.reads[FINAL].copy_(batch.reads[FINAL])
        graph.replay()
        self.replays += 1
        return {layer: y.clone() for layer, y in outputs.items()}


# SPDX-License-Identifier: Apache-2.0
