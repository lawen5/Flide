"""Breadth-first option metadata shared by eager execution and CUDA graphs."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..states import PAGE
from .tree_plan import TreeLevel, TreeNode, TreePlan


def grouped_projection(head, capacity):
    select = getattr(head, "use_grouped_projection", None)
    return select is not None and select(capacity)


def option_indices(head, owners, hidden):
    """Eager equivalent of expand_options. Upload both indices in one copy."""
    import torch

    grouped = grouped_projection(head, len(hidden))
    decisions, queries, keys = [], [], []
    for _, _, count in owners:
        start = len(decisions)
        decisions.extend([start] * count)
        if grouped:
            queries.append(start)
            keys.extend(range(start + 1, start + count))
    if not grouped:
        return (torch.tensor(decisions, device=hidden.device),)
    n = len(decisions)
    indices = torch.tensor([*decisions, len(queries), n, *queries, *keys],
                           dtype=torch.int32, device=hidden.device)
    return indices[:n], indices[n:]


@dataclass(slots=True)
class OptionLayout:
    """One offset and parent per node. Token storage stays with the jobs until upload."""

    jobs: list
    internal: int
    cu: list[int]
    parents: list[int]
    sources: list[int]  # start in the input before breadth-first permutation
    leaf_groups: list[int]
    # Each group records its decision node, rotary position, instruction span,
    # first option token and starting read index.
    groups: list[tuple[int, int, int, int, int, int]]
    read_nodes: list[int]

    @property
    def packed_tokens(self):
        return self.cu[-1]

    def write_ids(self, out):
        """Write each suffix once, including the options in their original storage order."""
        at = 0
        for job in self.jobs:
            size = len(job.prefix) - job.start
            if size:
                out[at:at + size] = job.prefix[job.start:] if job.start else job.prefix
                at += size
        for job in self.jobs:
            for branch in job.suffixes:
                out[at:at + len(branch)] = branch
                at += len(branch)


def option_layout(jobs) -> OptionLayout:
    """Build just the flat node columns. No per-token positions, masks or TreeNodes."""
    parents = [-1] * len(jobs)
    cu, sources = [0], []
    for job in jobs:
        sources.append(cu[-1])
        cu.append(cu[-1] + len(job.prefix) - job.start)
    branches = []
    source = cu[-1]
    for j, job in enumerate(jobs):
        for branch, group, reads in zip(job.suffixes, job.option_groups, job.reads, strict=True):
            first, offset = len(parents), 0
            for spans in group:
                if len(spans) < 2 or min(spans) < 1:
                    raise ValueError("empty instruction or option in causal_options")
                parents.append(j)
                sources.append(source + offset)
                cu.append(cu[-1] + spans[0])
                offset += sum(spans)
            if not group or offset + 1 != len(branch):
                raise ValueError("causal_options lengths do not cover the branch")
            branches.append((j, first, group, len(branch), reads))
            source += len(branch)

    internal = len(parents)
    groups, leaf_groups, read_nodes = [], [], []
    for j, first, group, size, reads in branches:
        start, offset, longest = cu[-1], 0, 0
        first_leaf = len(parents)
        ends = {}
        for i, spans in enumerate(group, first):
            offset += spans[0]
            for length in spans[1:]:
                parents.append(i)
                sources.append(sources[first] + offset)
                cu.append(cu[-1] + length)
                offset += length
                ends[offset - size - 1] = len(parents) - 1
                longest = max(longest, spans[0] + length)
        decision = len(parents)
        parents.append(j if len(group) > 1 else first)
        sources.append(sources[first] + offset)
        cu.append(cu[-1] + 1)
        leaf_groups.extend([len(groups)] * (len(parents) - first_leaf))
        groups.append((decision, len(jobs[j].prefix) + longest, cu[first], cu[first + len(group)],
                       start, len(read_nodes)))
        ends[-1] = decision
        for read in reads:
            for pos in read.positions:
                if pos not in ends:
                    raise ValueError("causal_options reads must select decision or option ends")
                read_nodes.append(ends[pos])
    return OptionLayout(jobs, internal, cu, parents, sources, leaf_groups, groups, read_nodes)


@dataclass(slots=True)
class OptionNodes(Sequence):
    """Expose TreeNode views only to consumers that need an individual node."""

    ids: np.ndarray
    cu: np.ndarray
    parents: np.ndarray
    starts: np.ndarray
    roots: int
    internal: int
    pages: Sequence

    def __len__(self):
        return len(self.parents)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        i = range(len(self))[index]
        lo, hi = int(self.cu[i]), int(self.cu[i + 1])
        parent, start = int(self.parents[i]), int(self.starts[i])
        depth = int(i >= self.roots) + int(i >= self.internal)
        nd = TreeNode(i, depth, parent, self.ids[lo:hi], lo, hi, start, parent,
                      i if i < self.internal else -1, i >= self.internal)
        if depth == 0 and start:
            nd.cached_start, nd.cached_page_base = start, self.pages[i]
        return nd

    def conv_indices(self, resume_ids):
        """Resolve the first three inputs of each node level by level.

        The remaining tokens use consecutive predecessors. Only roots and
        instructions need to pass a four-row window on to their children.
        """
        total = len(self.ids)
        taps = np.arange(1, 4, dtype=np.int32)
        src = np.arange(total, dtype=np.int32)[None, :] - taps[:, None]
        history = np.full((self.roots, 4), -1, dtype=np.int32)
        for j, slot in resume_ids.items():
            size = min(4, int(self.starts[j]))
            end = total + 4 * (slot + 1)
            if size:
                history[j, -size:] = np.arange(end - size, end)
        tails = np.empty((self.internal, 4), dtype=np.int32)
        for a, b in ((0, self.roots), (self.roots, self.internal), (self.internal, len(self))):
            if a:
                history = tails[self.parents[a:b]]
            lo, hi = self.cu[a:b], self.cu[a + 1:b + 1]
            for offset in range(3):
                live = lo + offset < hi
                src[offset:, lo[live] + offset] = history[live, 3:offset:-1].T
            if b <= self.internal:
                rows = hi[:, None] + np.arange(-4, 0, dtype=np.int32)
                prev = np.minimum(rows - lo[:, None], -1)
                tails[a:b] = np.where(rows >= lo[:, None], rows, np.take_along_axis(history, prev, axis=1))
        return src, tails


def option_tree(jobs, *, page_offsets=(), page_size=PAGE, layout=None) -> TreePlan:
    """Materialize the generic tree only for eager execution."""
    flat = layout if layout is not None else option_layout(jobs)
    total = flat.packed_tokens
    roots, internal = len(jobs), flat.internal
    cu = np.asarray(flat.cu, dtype=np.int32)
    parents = np.asarray(flat.parents, dtype=np.int32)
    sizes = np.diff(cu)
    node = np.repeat(np.arange(len(parents), dtype=np.int32), sizes)
    local = np.arange(total, dtype=np.int32) - cu[node]
    raw = np.empty(total, dtype=np.int32)
    flat.write_ids(raw)
    ids = raw[np.asarray(flat.sources, dtype=np.int32)[node] + local]
    starts = np.zeros(len(parents), dtype=np.int64)
    starts[:roots] = [j.start for j in jobs]
    levels = []
    paged = any(job.start for job in jobs)
    shift = 2 if paged else 0
    ranges = np.zeros((6 + shift, total), dtype=np.int32)
    root_ids = np.arange(len(parents), dtype=np.int32)
    for depth, (a, b) in enumerate(((0, roots), (roots, internal), (internal, len(parents)))):
        if depth:
            p = parents[a:b]
            starts[a:b] = starts[p] + sizes[p]
            root_ids[a:b] = root_ids[p]
        writes = np.arange(a, b, dtype=np.int32) if depth < 2 else np.full(b-a, -1, dtype=np.int32)
        levels.append(TreeLevel(depth, list(range(a, b)), int(cu[a]), int(cu[b]), cu[a:b+1] - cu[a],
                                parents[a:b], writes, depth == 2))
        rows = slice(cu[a], cu[b])
        cur = node[rows]
        for d in range(depth, -1, -1):
            span = shift + 2 * d
            ranges[span, rows] = np.where(sizes[cur], cu[cur], 0)
            ranges[span + 1, rows] = cu[cur] + local[rows] + 1 if d == depth else np.where(sizes[cur], cu[cur+1], 0)
            # A shared decision is a direct child of its root in the
            # recurrent tree. Its attention still has all three spans.
            if d == 2:
                cur = parents[cur]
            elif d == 1:
                cur = root_ids[cur]

    if paged:
        bases = np.array([page_offsets[j] * page_size if job.start else 0 for j, job in enumerate(jobs)],
                         dtype=np.int64)
        if (bases + starts[:roots] > np.iinfo(np.int32).max).any():
            raise ValueError("option tree page offsets exceed int32")
        root = root_ids[node]
        ranges[0], ranges[1] = bases[root], bases[root] + starts[root]

    branch_ids, read_rows = [[] for _ in jobs], [[] for _ in jobs]
    for decision, pos, lo, hi, start, _ in flat.groups:
        starts[decision] = pos
        branch_ids[root_ids[decision]].append(decision)
        ranges[shift+2:shift+5, cu[decision]] = lo, hi, start
    for leaf in flat.read_nodes:
        read_rows[root_ids[leaf]].append(flat.cu[leaf+1] - 1)
    nodes = OptionNodes(ids, cu, parents, starts, roots, internal, page_offsets)
    return TreePlan(ids, starts[node] + local, None, ranges, np.empty(0, dtype=np.int32), paged,
                    nodes, levels, branch_ids, read_rows, internal, total, total, 3 + int(paged), page_size)


# SPDX-License-Identifier: Apache-2.0
