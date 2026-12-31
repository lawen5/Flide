"""Qwen3.5 with isolated option branches, selected by the Zev format."""
from __future__ import annotations

from dataclasses import replace
from itertools import accumulate

import numpy as np
import torch

from ... import settings
from ...formats.base import FINAL, Read
from ...kernels.attention import _config
from ...kernels.attention_tree import TreeTiles
from ...runtime.memory.budget import WorkspaceCapacityError
from ...runtime.memory.workspace import with_workspace
from ...runtime.option_tree import OptionLayout, OptionNodes, option_tree
from ..pack import Job, OptionBatch, PackedBatch
from .decoder import Qwen35, _gdn_chunks


def _option_tiles(layout: OptionLayout, block: int, device) -> tuple[TreeTiles, TreeTiles]:
    """One run per node: all queries in it have identical key span origins.
    Empty cached roots contribute no tile. Final reads can reorder leaves.
    """
    starts = [x for lo, hi in zip(layout.cu, layout.cu[1:]) for x in range(lo, hi, block)]
    # A decision and its first option share all span origins, even when
    # the decision sees more instructions. Keep adjacent pairs together.
    first = {decision: start for decision, _, _, _, start, _ in layout.groups}
    rows = layout.read_nodes
    reads = [i for i, node in enumerate(rows) if not i or first.get(rows[i - 1]) != layout.cu[node]]
    offsets = torch.tensor([len(starts), *starts, layout.packed_tokens, len(reads), *reads, len(rows)],
                           dtype=torch.int32, device=device)
    full, last = offsets.split((len(starts) + 2, len(reads) + 2))
    return TreeTiles(full, block), TreeTiles(last, block)


class Qwen35Options(Qwen35):
    """Use the usual decoder for causal prefill chunks and a tree for option groups."""

    option_attention = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forward_counts = {"graph": 0, "packed": 0}

    def memory_spec(self, mark_dtype="fp32"):
        # The root and the instruction both feed children, even without caching.
        return replace(super().memory_spec(mark_dtype), min_levels=2)

    @staticmethod
    def workspace_profile_job(tokens: int) -> Job:
        # Keep one root and one instruction. Split long probes into isolated
        # leaves to avoid a quadratic attention pass over the whole budget.
        if tokens < 4:
            raise WorkspaceCapacityError("isolated options need a root, instruction, option and decision")
        span = 1024
        prefix = min(span, tokens - 3)
        remaining = tokens - prefix - 2  # instruction and decision
        spans = tuple(min(span, remaining - i) for i in range(0, remaining, span))
        ends = (end - remaining - 2 for end in accumulate(spans))
        return Job([1] * prefix, [[1] * (tokens - prefix)], [(Read(None, positions=(-1, *ends)),)],
                   option_groups=(((1, *spans),),))

    @staticmethod
    def option_graph_runner(*, paged):
        from .option_graphs import OptionGraphs

        return OptionGraphs(paged=paged)

    @torch.inference_mode()
    @with_workspace
    def forward(self, b: PackedBatch | OptionBatch, pad_to: int | None = None) -> dict:
        if not isinstance(b, OptionBatch):
            result = super().forward(b, pad_to=pad_to)
            self.forward_counts["packed"] += 1
            return result
        io = b.cache.get("state_io")
        if io is None and (b.resumes or b.marks):
            raise ValueError("causal_options needs pooled prefix state")
        graphs = getattr(self, "option_graphs", None)
        layout = b.layout
        pending = None
        if io is not None:
            ws = getattr(self, "layer_workspace", None)
            pending = io.packed(b, ws if ws is not None and ws.pool is not None else None,
                                defer_slots=graphs is not None)
        if graphs is not None and (hidden := graphs.run(self, layout, b.resumes, io, b)) is not None:
            self.forward_counts["graph"] += 1
            if "option_head" in b.cache:
                b.cache["option_logits"] = hidden
                return {}
            return {FINAL: hidden}
        if pending is not None:
            io.prepare_slots(*pending)
        kwargs = {}
        if settings.batch_invariant and self.device.type == "cuda":
            block = _config(self.device, self.dtype, self.config.head_dim)["BLOCK_M"]
            kwargs["attention_tiles"] = _option_tiles(layout, block, self.device)
        if io is None:
            tree = option_tree(b.jobs, layout=layout)
            hidden, _ = self.forward_tree(tree, **kwargs)
        else:
            tree = option_tree(b.jobs, layout=layout, page_offsets=getattr(io, "option_pages", ()),
                               page_size=io.pool.rows)
            hidden, saved = self.forward_tree(tree, resumes={j: (e, n) for j, e, n in b.resumes},
                                              save_nodes=[j for j, _ in io.marks], state_io=io, **kwargs)
            b.saved.update(saved)
        self.forward_counts["packed"] += 1
        return {FINAL: hidden}

    @staticmethod
    def _gdn_tree_layout(plan, resume_items, save_nodes, device, state_io=None):
        nodes = plan.nodes
        if not isinstance(nodes, OptionNodes):
            return Qwen35._gdn_tree_layout(plan, resume_items, save_nodes, device, state_io)

        # resume_ids determines whether every state is addressable in the pool.
        resume_idx, cold = state_io.resume_ids(resume_items) if state_io is not None else ({}, 0)
        if resume_items and (state_io is None or not state_io.indexed):
            return Qwen35._gdn_tree_layout(plan, resume_items, save_nodes, device, state_io)
        # The indexed recurrence retains an empty root slot for a full hit.
        # Its children inherit both the cached state and convolution history.
        src, tails = nodes.conv_indices(resume_idx)
        cu = nodes.cu.astype(np.int64)
        first = [resume_idx.get(i, cold) for i in range(nodes.roots)]
        saves = [(i, int(nodes.starts[i] + cu[i+1] - cu[i]), i) for i in save_nodes]
        return dict(src=torch.from_numpy(src).to(device), cu=torch.from_numpy(cu).to(device),
                    chunks=_gdn_chunks(cu, device), cold=cold in first,
                    levels=(nodes.roots, nodes.internal - nodes.roots),
                    h0=torch.from_numpy(nodes.parents[nodes.roots:]).to(device),
                    first=torch.tensor(first, dtype=torch.int32, device=device) if resume_items else None,
                    saves=saves, use_gdn_tree_fallback=False, plan=None,
                    window=torch.as_tensor(tails[list(save_nodes)].reshape(-1), dtype=torch.long,
                                           device=device) if saves else None)

    @staticmethod
    def _tree_maps(plan, state_io, resume_items, save_chains, maps):
        if not isinstance(plan.nodes, OptionNodes):
            return Qwen35._tree_maps(plan, state_io, resume_items, save_chains, maps)
        # The option batch already prepared its KV table. Eight int32 ranges
        # fit after the two int64 input columns in the same workspace lease.
        src = torch.from_numpy(plan.key_ranges)
        if maps is not None and maps.packed_inputs:
            start = 16 * plan.packed_tokens
            ranges = maps.inputs[start:start + src.nbytes].view(torch.int32).view_as(src)
            ranges.copy_(src)
        else:
            ranges = src.to(state_io.pool.device)
        return ranges, state_io.block_table


# SPDX-License-Identifier: Apache-2.0
