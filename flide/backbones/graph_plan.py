"""Startup sampling for graph families that need the final KV storage addresses."""
from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

import torch

from .parallel import world

_MIN_GRAPH_BYTES = 1 << 20


def _memory(device):
    if device is None or torch.device(device).type != "cuda":
        return 1 << 62, 0, 0
    torch.cuda.synchronize(device)
    return (torch.cuda.mem_get_info(device)[0], torch.cuda.memory_reserved(device),
            torch.cuda.memory_allocated(device))


def _growth(before, after):
    return max(0, before[0] - after[0], after[1] - before[1], after[2] - before[2])


class GraphPlan:
    """Measure the two largest representatives, then bind planned shapes once at startup.

    Retained probes are already included in the device snapshot. A throwaway
    probe (e.g. using a temporary packed workspace) must reserve the full estimate.
    """

    def __init__(self, device, shapes, *, retain=True):
        self.device = device
        self.shapes = tuple(dict.fromkeys(shapes))
        self.retain = retain
        self.sampled = ()
        self.failed = set()
        self.estimate_bytes = self.additional_bytes = 0
        self.used_bytes = self.peak_capture_bytes = self.skipped = 0
        self.capture_oom = False
        self._profiled = self._bound = False
        self._floor = 0

    def profile(self, capture):
        if self._profiled:
            raise RuntimeError("graph plan already sampled")
        self._profiled = True
        increments = []
        for shape in self.shapes[:2]:
            before = _memory(self.device)
            if not capture(shape):
                self.failed.add(shape)
                continue
            increments.append(_growth(before, _memory(self.device)))
            self.sampled += (shape,)
        # The first graph also pays for shared buffers. Even if the allocator
        # reuses a whole segment, allow for per-graph executable storage.
        self._resident = sum(increments) if self.retain else 0
        costs = [0 if self.retain else max(n, _MIN_GRAPH_BYTES) for n in increments]
        if increments:
            costs.extend([max(_MIN_GRAPH_BYTES, increments[-1])] * (len(self.shapes) - 2))
        # Each entry is the additional budget required to keep a prefix of
        # the capture order. Unsuccessful probes are never retried.
        self._costs = tuple(accumulate(costs, initial=0))
        self.additional_bytes = self._costs[-1]
        self.estimate_bytes = self._resident + self.additional_bytes
        self.reserve(self.additional_bytes)

    def reserve(self, available, *, floor=0):
        """Select only whole shapes. Leave unused headroom for KV and other plans."""
        self._floor = floor
        self._count = bisect_right(self._costs, max(0, available)) - 1
        extra = self._costs[self._count]
        self.budget_bytes = self._resident + extra
        return extra

    def bind(self, capture, *, discard=None):
        if not self._profiled or self._bound:
            raise RuntimeError("graph binding requires a fresh sampled plan")
        self._bound = True
        candidates = [s for s in self.shapes if s not in self.failed]
        self.skipped = len(candidates)
        if not self._count:
            return
        baseline = current = _memory(self.device)
        kept = []
        for i, shape in enumerate(candidates[:self._count]):
            # The estimate sized the KV pool. At binding time use the actual
            # free space above the serving floor, even if earlier graphs cost
            # more than expected. Retained probes have zero additional cost.
            cost = self._costs[i + 1] - self._costs[i]
            if current[0] < self._floor + cost:
                break
            self.skipped -= 1
            try:
                success = capture(shape)
            except torch.OutOfMemoryError:
                if world() > 1:
                    raise  # Another rank may still be in a collective.
                self.capture_oom = True
                success = False
            if success:
                kept.append(shape)
            else:
                self.failed.add(shape)
            after = _memory(self.device)
            self.peak_capture_bytes = max(self.peak_capture_bytes, _growth(current, after))
            current = after
            if self.capture_oom or current[0] < self._floor:
                break

        # Shared pools may retain allocations after a graph is dropped.
        # Recheck free memory after each eviction, newest graph first.
        while current[0] < self._floor and kept and discard is not None:
            discard(kept.pop())
            self.skipped += 1
            if self.device is not None and torch.device(self.device).type == "cuda":
                torch.cuda.empty_cache()
            current = _memory(self.device)
        self.used_bytes = _growth(baseline, current)


# SPDX-License-Identifier: Apache-2.0
