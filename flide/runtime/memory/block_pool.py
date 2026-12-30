"""One block namespace for working and persistent recurrent states and attention rows."""
from __future__ import annotations

import math
from collections import OrderedDict
from itertools import groupby
from contextlib import ExitStack, contextmanager
from types import MappingProxyType

import numpy as np
import torch

from .allocator import ResourceState
from .admission import ExecutionPlan, RoundReservation, wait_for_capacity
from .budget import Demand, MemoryBudget, PoolSpec, WorkspaceCapacityError
from .checkpoint import PrefixCheckpoint, StreamCheckpoint
from .capacity import plan_capacity, plan_grouped
from .spec import MemorySpec


class BlockPool:
    """A mark owns one lease. Its first IDs address GDN+conv, the rest address KV."""

    @staticmethod
    def plan(spec: MemorySpec, total, minimum):
        """Block-only layouts for callers that manage their workspace separately."""
        block, rows = spec.block_layout()
        count = total // block
        if not count or (minimum is not None and count < len(spec.recurrent) + math.ceil(max(1, minimum) / rows)):
            return None
        return MemoryBudget(total, state_slots=PoolSpec(count, block))

    @staticmethod
    def capacity_plan(spec: MemorySpec, available, minimum, *, tokens, chunk, model_limit, requested,
                      workspace_peak=0, stream_bytes=0):
        if spec.paged or not spec.attention:
            if chunk:
                raise ValueError("this layout has no chunk history")
            return plan_grouped(spec, available, minimum, tokens=tokens, model_limit=model_limit,
                                requested=requested, workspace_peak=workspace_peak)
        block, rows = spec.block_layout()
        return plan_capacity(available=available, layout=spec.workspace, block=block,
                             rows=rows, layers=len(spec.recurrent), state_slots=spec.max_levels, tokens=tokens,
                             chunk=chunk, model_limit=model_limit, requested=requested,
                             minimum=minimum, accumulator_bytes=spec.accumulator_bytes, workspace_peak=workspace_peak,
                             indexed=spec.packed_inputs, stream_bytes=stream_bytes, min_levels=spec.min_levels)

    def __init__(self, spec: MemorySpec, manager, cache):
        self.manager, self.cache, self.mark_dtype = manager, cache, spec.mark_dtype
        self.io_type = spec.io_type or BlockIO
        self.device = torch.device(manager.device)
        self.memory_profile = None
        self.saved = self.saved_tokens = self.resumed = self.skipped = 0
        self.store = None
        # Engines sharing this backbone can use the same stream key independently.
        self.streams = OrderedDict()  # StreamCheckpoint -> (owning Streams, local key)
        if spec.paged or not spec.attention:
            from .kv_arena import KVArena, PAGE

            self.block_bytes = manager.budget.workspace_blocks.unit_bytes
            self.rows = PAGE
            if manager.page_groups:
                self.store = KVArena.from_manager(spec, manager)
                self.context_widths = spec.context_widths(spec.attention)
                # Dense attention addresses one K or V plane with int32 element offsets.
                self.max_context_rows = (2**31 - 1) // (max(self.context_widths.values()) // 2)
        else:
            self.block_bytes, self.rows = spec.block_layout()
        self.layers = {s.layer: j for j, s in enumerate(spec.recurrent)}
        self.layer_bytes = {s.layer: spec.state_bytes(s) for s in spec.recurrent}
        if any(p.capacity and p.unit_bytes != self.block_bytes
               for p in (manager.budget.state_slots, manager.budget.workspace_blocks)):
            raise ValueError("planned block size differs from cache spec")
        self.blocks = manager.budget.state_slots.capacity
        if self.blocks > 2**31:
            raise ValueError("physical block IDs exceed int32")
        self.capacity = self.blocks // self.required(max(1, cache.min_tokens)) if cache is not None else 0
        self.workspace_blocks = manager.budget.workspace_blocks.capacity
        self.accumulator_bytes = manager.budget.accumulator_bytes
        if self.accumulator_bytes and self.accumulator_bytes != spec.accumulator_bytes:
            raise ValueError("planned FP32 accumulator differs from the model layout")
        # Workspace bytes are budgeted separately and owned by LayerWorkspace.
        self.storage = (self.store.storage if self.store is not None else
                        torch.empty((self.blocks, self.block_bytes), device=self.device, dtype=torch.uint8))
        self.arena = self.storage
        self.nbytes = self.arena.nbytes
        self.chunk_tokens = self.chunk_fallbacks = self.chunk_rejections = 0
        self._states, self._conv, self.kv = {}, {}, {}
        if not self.blocks:  # Whole prefill without cross-request caching needs only scratch.
            return
        state_type = torch.bfloat16 if spec.mark_dtype == "bf16" else torch.float32
        for layer in spec.recurrent:
            i = layer.layer
            s, c = self.layer_bytes[i]
            self._states[i] = self.storage[:, :s].view(state_type).view(self.blocks, *layer.state)
            self._conv[i] = self.storage[:, s:s+c].view(spec.dtype).view(self.blocks, *layer.conv)
        # One physical block holds either a recurrent state or all attention
        # layers. Within a KV block each layer has contiguous K and V planes.
        data = self.storage.view(spec.dtype)
        self.kv_planes = []
        off = 0
        for shape, group in groupby(spec.attention, key=lambda layer: layer.shape):
            layers = list(group)
            width = math.prod(shape)
            end = off + len(layers) * 2 * self.rows * width
            planes = data[:, off:end].view(self.blocks, 2 * len(layers), self.rows, width)
            self.kv_planes.append(planes)
            for j, layer in enumerate(layers):
                self.kv[layer.layer] = planes[:, 2*j:2*j+2].view(
                    self.blocks, 2, self.rows, *shape).unbind(1)
            off = end
        assert off == data.shape[1]

    def copy_cached(self, source, mark, start, end):
        """Copy only valid tail rows, once per group of equal-shaped layers."""
        page = self.rows
        while start < end:
            block, offset = divmod(start, page)
            idx = len(self.layers) + block
            src, dst = source.blocks[idx], mark.blocks[idx]
            size = min(end - start, page - offset)
            if src == dst:
                raise ValueError("cannot overwrite a shared KV page")
            rows = slice(offset, offset + size)
            for planes in self.kv_planes:
                view = planes[dst, :, rows]
                view.copy_(planes[src, :, rows])
                if self.memory_profile is not None:
                    self.memory_profile.copies["kv_cow"] += view.nbytes
            start += size

    def make_workspace(self, spec):
        from .workspace import LayerWorkspace
        budget = self.manager.budget
        return LayerWorkspace(self.device, self.workspace_blocks * self.block_bytes,
                              self, spec.workspace, packed_inputs=spec.packed_inputs,
                              input_tokens=budget.input_tokens, index_bytes=budget.index_bytes,
                              accumulator_layers=spec.recurrent if self.accumulator_bytes else ())

    def required(self, pos):
        return len(self.layers) + (pos + self.rows - 1) // self.rows

    def duplicate_bytes(self, mark, *, removing=False):
        """Discount KV references beyond the first, including after the original owner leaves."""
        with self.manager._lock:
            resources = self.manager._pools[1].resources
            return self.block_bytes * sum(resources[i].cached > int(removing)
                                          for i in mark.blocks[len(self.layers):])

    def reserve_round(self, plan: ExecutionPlan) -> RoundReservation | None:
        """Acquire everything mandatory before optional saves can consume blocks.

        No capacity waits under the lock. A miss unwinds the entire acquisition
        before the scheduler can wait, retry or admit a smaller round.
        """
        with self.manager._lock:
            reservation = RoundReservation(plan, self.manager)
            ready = False
            try:
                if self.store is not None:
                    if not reservation.pin_grouped(self.cache):
                        return None
                    ready = True
                    return reservation
                for req in plan.requests:
                    mark = req.mark
                    if mark is None or mark in reservation.reads:
                        continue
                    if mark.pool is not self:
                        raise ValueError("foreign checkpoint in execution plan")
                    reader = reservation.retain(self.manager.lookup(mark))
                    if reader is None:
                        return None
                    reservation.reads[mark] = reader
                for item in reservation.requests:
                    layout = item.request.chunk
                    count = layout.private_blocks if layout else item.request.stream_blocks
                    if count:
                        item.writer = reservation.retain(self._reserve_history(
                            count, stream=bool(item.request.stream_blocks)))
                        if item.writer is None:
                            return None
                ready = True
                return reservation
            finally:
                if not ready:
                    reservation._abort()

    def acquire(self, pos, shared=0):
        count = self.required(pos) - shared
        if count <= 0 or count > self.blocks:
            return None
        return self._reserve(count)

    def _reserve_history(self, count, *, stream=False):
        """Only mandatory writes may reclaim streams. Stream writers prefer idle
        streams over prefixes, chunk histories prefer idle prefixes over streams.
        All readers in the round are pinned before any writer reaches this point.
        """
        with self.manager._lock:
            blocks = self.manager._pools[1]
            if blocks.free >= count or not self.streams:
                return self._reserve(count)
            if not stream:
                writer = self._reserve(count)
                if writer is not None:
                    return writer
            else:
                self.manager.collect()
            if count > self.blocks - self.manager.busy_count():
                return None
            while blocks.free < count:
                victim = next((owner for mark, owner in self.streams.items() if mark.idle()), None)
                if victim is None:
                    break
                streams, key = victim
                streams.evict_idle(key)
                if not stream:
                    writer = self._reserve(count)
                    if writer is not None:
                        return writer
            return self._reserve(count) if stream else None

    def _reserve(self, count):
        demand = Demand(state_slots=count)
        writer = self.manager.reserve(demand)
        if writer is not None or self.cache is None:
            return writer
        # A large extension can have its entire source pinned. Avoid flushing
        # unrelated sessions if even evicting all idle marks would not suffice.
        with self.manager._lock:
            blocks = self.manager._pools[1]
            available = blocks.free
            seen = {}
            for mark in self.manager._cache:
                if (isinstance(mark, PrefixCheckpoint) and mark.pool is self
                        and not isinstance(mark, StreamCheckpoint)
                        and blocks.state(mark._slot) == ResourceState.CACHED_IDLE):
                    for block in mark.blocks:
                        resource = blocks.resources[block]
                        if resource.state == ResourceState.CACHED_IDLE:
                            seen[block] = seen.get(block, 0) + 1
                            available += seen[block] == resource.cached
                    if available >= count:
                        break
            if available < count:
                return None
        while writer is None and self.cache.evict_state():
            writer = self.manager.reserve(demand)
        return writer

    def pin(self, resumes, stack, pinned=None):
        """Pin every matched checkpoint before any microbatch may evict a later one's entry."""
        # A long run of cache hits may never call reserve(), which normally polls retirement.
        self.manager.collect()
        reads = {}
        for _, entry, pos in resumes:
            mark = entry.states[pos]
            if isinstance(mark, PrefixCheckpoint) and mark not in reads:
                if mark.pool is not self or mark.position != pos:
                    raise ValueError("foreign or misplaced state checkpoint")
                reader = pinned.get(mark) if pinned is not None else None
                if reader is None:
                    reader = self.manager.lookup(mark)
                    if reader is None:
                        raise RuntimeError("stale state checkpoint")
                    stack.callback(reader.release)
                _ = reader.ids  # wait on the publishing stream before the forward
                reads[mark] = reader
                self.resumed += 1
        return reads

    @contextmanager
    def prepare(self, requests, reads, stack, *, resumes=(), tree=None, required=False, reserved=None, stream=False):
        """Keep writers alive through insertion. Close their write guards before publishing."""
        with self.writable_marks(requests, reads, stack, resumes=resumes, tree=tree, required=required,
                                 reserved=reserved, stream=stream) as marks:
            io = self.io_type(self, reads, marks)
            try:
                yield io
            finally:
                io._active = False

    @contextmanager
    def writable_marks(self, requests, reads, stack, *, resumes=(), tree=None, required=False, reserved=None, stream=False):
        """Guard private destinations, including graph writes that need no device-side block map."""
        marks = {}
        # In a tree, reserve ancestors first so descendants can share their full blocks.
        requests = list(requests)
        if reserved is not None and (not required or len(requests) != 1):
            raise ValueError("a reserved writer requires one private history")
        forks = tree is None and self.workspace_blocks and len({j for j, _ in requests}) < len(requests)
        requests.sort(key=lambda pair: pair[1], reverse=tree is None and not forks)
        sources = {j: e.states[pos] for j, e, pos in resumes}
        inherit = []
        if any(pos <= 0 for _, pos in requests):
            raise ValueError("checkpoint position must be positive")
        failed_nodes = set()
        if len(set(requests)) != len(requests):
            raise ValueError("duplicate state checkpoint")
        with ExitStack() as guards:
            for key, pos in requests:
                source = sources.get(key)
                if tree is not None:
                    node = tree.nodes[key]
                    while node.parent_id >= 0:
                        node = tree.nodes[node.parent_id]
                        if node.node_id in failed_nodes:
                            failed_nodes.add(key)
                            break
                        if node.node_id in sources:
                            source = sources[node.node_id]
                            break
                    # The descendant budget assumes its saved ancestor's full
                    # pages. Do not duplicate them if that save was skipped.
                    if key in failed_nodes:
                        self.skipped += 1
                        continue
                count = 0
                if isinstance(source, PrefixCheckpoint):
                    if source.pool is not self or source.position > pos:
                        raise ValueError("invalid KV prefix")
                    count = source.position // self.rows
                needed = self.required(pos) - count
                writer = reserved
                if writer is None:
                    writer = self._reserve_history(needed, stream=stream) if required else self.acquire(pos, count)
                if required and writer is None:
                    while writer is None and needed <= self.blocks:
                        # A collector can finish between a failed reservation
                        # and this check. Always retry once before rejecting.
                        retry = wait_for_capacity(self.manager, retiring_only=True)
                        writer = self._reserve_history(needed, stream=stream)
                        if not retry:
                            break
                    if writer is None:
                        raise WorkspaceCapacityError(
                            f"chunked prefill for {pos} tokens needs {needed} private KV/state blocks, "
                            f"pool limit {self.blocks} blocks, insufficient free blocks after eviction")
                if writer is None:
                    if tree is not None:
                        failed_nodes.add(key)
                    self.skipped += 1
                    continue
                if reserved is None:
                    stack.callback(writer.release)
                blocks = guards.enter_context(writer.write()).state_slots
                if len(blocks) != self.required(pos) - count:
                    raise RuntimeError("reserved history does not match the planned prefix")
                checkpoint = StreamCheckpoint if stream else PrefixCheckpoint
                mark = checkpoint(self, pos, writer, blocks)
                if count:
                    offset = len(self.layers)
                    prefix = source.blocks[offset:offset + count]
                    mark.blocks = blocks[:offset] + prefix + blocks[offset:]
                    mark.shared_blocks = count
                    inherit.append((mark, source._writer or reads[source]))
                if tree is not None or forks:
                    sources[key] = mark
                marks[key, pos] = mark, blocks[0]
            yield marks
        # Only private blocks are writable during the forward. Once all guards
        # close, attach the read-only prefix to each lease in topological order.
        for mark, source_lease in inherit:
            mark.inherit_kv(source_lease)

    def stats(self):
        with self.manager._lock:
            marks = [m for m in self.manager._cache if isinstance(m, PrefixCheckpoint) and m.pool is self]
            logical = sum(len(m.blocks) - len(self.layers) for m in marks)
            kv = len({i for m in marks for i in m.blocks[len(self.layers):]})
            # Count physical IDs, including temporary writers. In-flight GPU
            # work keeps a block busy until the manager retires its event.
            blocks = self.manager._pools[1]
            free = blocks.free
            active = len(blocks.busy)
            cached = self.blocks - free - active
            queried = self.cache.queried_tokens if self.cache is not None else 0
            hit_rate = self.cache.saved_tokens / queried if queried else 0.0
        if self.store is not None:
            groups = self.store.stats()["groups"]
            total = sum(g["pages"] for g in groups.values())
            free = sum(g["free_pages"] for g in groups.values())
            used = sum((g["pages"] - g["free_pages"]) * g["page_bytes"] for g in groups.values())
            return dict(mode="grouped", allocated_bytes=self.nbytes, total_blocks=total,
                        free_blocks=free, kv_blocks=total - free, kv_used_bytes=used,
                        prefix_hit_rate=hit_rate, groups=groups,
                        workspace_bytes=self.workspace_blocks * self.block_bytes)
        return dict(mode="unified", capacity=self.capacity, allocated_bytes=self.nbytes,
                    block_bytes=self.block_bytes, blocks=self.blocks, free_blocks=free,
                    total_blocks=self.blocks, active_blocks=active, cached_blocks=cached,
                    usage=active / self.blocks if self.blocks else 0.0, prefix_hit_rate=hit_rate,
                    workspace_blocks=self.workspace_blocks,
                    workspace_bytes=self.workspace_blocks * self.block_bytes + self.accumulator_bytes,
                    accumulator_bytes=self.accumulator_bytes,
                    cache_bytes=self.storage.nbytes, chunk_tokens=self.chunk_tokens,
                    chunk_fallbacks=self.chunk_fallbacks, chunk_rejections=self.chunk_rejections,
                    cached_entries=len(marks), state_blocks=len(marks)*len(self.layers), kv_blocks=kv,
                    kv_saved_blocks=logical-kv, kv_used_bytes=kv*self.block_bytes,
                    min_tokens=self.cache.min_tokens if self.cache is not None else None, mark_dtype=self.mark_dtype,
                    avg_saved_prefix_tokens=self.saved_tokens / self.saved if self.saved else None,
                    saved=self.saved, resumed=self.resumed, skipped=self.skipped)


class BlockIO:
    """Layer mappings and scatter destinations for a single forward."""

    def __init__(self, pool, reads, marks):
        self.pool = pool
        self._active = True
        self.append_start = 0
        self.accumulator = self.state_mapping = None
        self.intermediate = False
        # Compact logical IDs for this forward. No global GPU map is mutated
        # while earlier streams are reading the arena.
        ids = {m: j for j, m in enumerate(reads)}
        for m, _ in marks.values():
            ids.setdefault(m, len(ids))
        self.reads = {m: ids[m] for m in reads}
        self.marks = MappingProxyType({k: (m, ids[m]) for k, (m, _) in marks.items()})
        self.mapping = torch.tensor([m.blocks[:len(pool.layers)] for m in ids],
                                    dtype=torch.int32, device=pool.device).T.contiguous() if ids else None

    def table(self, i):
        return self.mapping[self.pool.layers[i]] if self.mapping is not None else None

    def state_table(self, i):
        if self.state_mapping is None:
            return self.table(i)
        return self.state_mapping[self.pool.layers[i]]

    def physical(self, i, mark):
        return mark.blocks[self.pool.layers[i]]

    def _pages(self, mark):
        # Chunk views may already own the allocation for the entire request.
        offset = len(self.pool.layers)
        count = (mark.position + self.pool.rows - 1) // self.pool.rows
        return mark.blocks[offset:offset + count]

    def _tensor(self, array, workspace):
        if workspace is not None:
            return workspace.index_tensor(array)
        return torch.as_tensor(array, device=self.pool.device)

    @contextmanager
    def append(self, mark, previous, end):
        """A single writer grows a private KV tail. Only the first
        extension of a cached source needs to copy its partial page."""
        self._check_active()
        start = previous.position if previous is not None else 0
        if not 0 <= start < end <= mark.position or (0, mark.position) not in self.marks:
            raise ValueError("invalid prefill boundary")
        view = PrefixCheckpoint(self.pool, end, mark._writer, mark.blocks)
        view.shared_blocks = mark.shared_blocks
        local = type(self)(self.pool, [previous] if previous is not None else (), {(0, end): (view, 0)})
        if previous is not None and previous._writer is mark._writer:
            local.append_start = start
        if self.accumulator is not None:
            local.intermediate = end < mark.position
            local.bind_accumulator(self.accumulator)
        try:
            yield local, view
        finally:
            local._active = False

    def bind_accumulator(self, accumulator):
        self.accumulator = accumulator
        self.state_mapping = self.mapping.clone()
        if self.append_start:
            self.state_mapping[:, 0].zero_()
        if self.intermediate:
            self.state_mapping[:, -1].zero_()

    def packed(self, b, workspace=None, *, defer_slots=False):
        """Pack page offsets and live spans. Only external KV needs staging."""
        self.block_table = self.slot_mapping = None
        self.external = []
        if b.ctx is None:
            return
        sources = {}
        segments = list(b.ctx["segments"])
        for j, entry, pos in b.resumes:
            state = entry.states[pos]
            if isinstance(state, PrefixCheckpoint):
                sources[j] = state
            else:
                if not self.external:
                    self.stream_rows = b.n_tokens
                    self.staged_rows = self.stream_rows
                segments[j] = [(0, pos, self.staged_rows), *segments[j]]
                self.external.append((entry, pos, self.staged_rows))
                self.staged_rows += pos

        targets = sources.copy()
        writes = []
        for (j, pos), (mark, _) in self.marks.items():
            writes.append((mark, sources.get(j), segments[j]))
            if j not in targets or targets[j].position < pos:
                targets[j] = mark
        live = []
        for j, parts in enumerate(segments):
            cached = targets[j].position if j in targets else 0
            live.append([(max(cached, lo), off + max(cached - lo, 0)) for lo, hi, off in parts if hi > max(lo, cached)])
        self.span_count = max(map(len, live), default=0)
        width = 1 + 2 * self.span_count
        header = []
        sections, offsets = [], {}
        base = len(live) * width
        for j, parts in enumerate(live):
            header.append(base)
            for pair in parts:
                header.extend(pair)
            header.extend((2**31 - 1, 0) * (self.span_count - len(parts)))
            if j in targets:
                mark = targets[j]
                offsets[mark] = base
                begin = len(self.pool.layers)
                count = (mark.position + self.pool.rows - 1) // self.pool.rows
                sections.append((mark.blocks, begin, begin + count))
                base += count
        if getattr(b, "jobs", None) and b.jobs[0].option_groups:
            self.option_pages = header[::width]
        return self._writes(writes, workspace, header, sections, offsets, base, defer_slots=defer_slots)

    def stage_external(self, layer, k, v, scratch):
        """Keep branch offsets unchanged. Pooled history stays in the page table."""
        if not self.external:
            return k, v
        pair = [scratch.empty(self.staged_rows, *x.shape[1:], device=x.device, dtype=x.dtype) for x in (k, v)]
        for dst, src in zip(pair, (k, v)):
            dst[:self.stream_rows].copy_(src[:self.stream_rows])
        for entry, length, offset in self.external:
            if self.pool.memory_profile is not None:
                self.pool.memory_profile.restore(*entry.kv[layer], length)
            for dst, src in zip(pair, entry.kv[layer]):
                dst[offset:offset+length].copy_(src[:length])
        return pair

    def tree(self, plan, resumes, chains, workspace=None):
        self.block_table = self.slot_mapping = None
        ranges = plan.key_ranges
        sections = []
        count = 0
        if resumes:
            shifts = np.zeros(len(plan.page_table), dtype=np.int64)
            roots = {plan.nodes[nid].cached_page_base: entry.states[pos] for nid, entry, pos in resumes}
            for base, mark in sorted(roots.items()):
                shifts[base] = count * self.pool.rows - base * plan.page_size
                begin = len(self.pool.layers)
                pages = (mark.position + self.pool.rows - 1) // self.pool.rows
                sections.append((mark.blocks, begin, begin + pages))
                count += pages
            if count * self.pool.rows > np.iinfo(np.int32).max:
                raise ValueError("tree page offsets exceed int32")
            if shifts.any():
                ranges = ranges.copy()
                active = ranges[1] > ranges[0]
                ranges[:2, active] += shifts[ranges[0, active] // plan.page_size]
        self.tree_ranges = (workspace.index_tensor(ranges, tail=True) if workspace is not None
                            else torch.as_tensor(ranges, device=self.pool.device))
        writes = []
        for nid, (pos, spans, resume) in chains.items():
            source = resume[0].states[resume[1]] if resume else None
            cursor = source.position if source else 0
            parts = []
            for lo, hi in spans:
                parts.append((cursor, cursor + hi - lo, lo))
                cursor += hi - lo
            writes.append((self.marks[nid, pos][0], source, parts))
        self._writes(writes, workspace, [], sections, {}, count)

    def _writes(self, writes, workspace, header, sections, offsets, base, *, defer_slots=False):
        """One compact record per live span. The longest save reuses its read table."""
        page = self.pool.rows
        runs = []
        size = 0
        for mark, source, parts in writes:
            pos = max(self.append_start, mark.shared_blocks * page)
            end = mark.position
            if source is not None and pos < source.position:
                self.pool.copy_cached(source, mark, pos, source.position)
                pos = source.position
            if pos >= end:
                continue
            table = offsets.get(mark)
            if table is None:
                # Tree and intermediate saves need only their private page IDs.
                first, stop = pos // page, (end + page - 1) // page
                layer_count = len(self.pool.layers)
                sections.append((mark.blocks, layer_count + first, layer_count + stop))
                table = base - first
                base += stop - first
            for lo, hi, off in parts:
                if pos >= end:
                    break
                if hi <= pos or hi == lo:
                    continue
                if lo > pos:
                    raise ValueError("missing live KV segment")
                stop = min(end, hi)
                runs.append((size, off + pos - lo, table + pos // page, pos % page))
                size += stop - pos
                pos = stop
            if pos != end:
                raise ValueError("KV source length differs from checkpoint position")

        if base:
            if workspace is not None:
                self.block_table = workspace.block_table(tuple(header), tuple(sections))
            else:
                ids = list(header)
                for blocks, begin, end in sections:
                    ids.extend(blocks[begin:end])
                self.block_table = torch.tensor(ids, device=self.pool.device, dtype=torch.int32)
        if not size:
            return
        if max(size, base) > 2**31 - 1:
            raise ValueError("KV write offsets exceed int32")
        if defer_slots:
            # Option graphs generate their own destinations from the same
            # table. Keep the spans for eager execution if replay declines.
            return size, runs, workspace
        self.prepare_slots(size, runs, workspace)

    def prepare_slots(self, size, runs, workspace):
        self._check_active()
        page = self.pool.rows
        descriptors = self._tensor(np.asarray(runs, dtype=np.int32), workspace) if len(runs) > 1 else None
        self.first_row = runs[0][1]
        self.source_runs = (None if all(src == self.first_row + out for out, src, _, _ in runs)
                            else descriptors)
        self.slot_mapping = (workspace.slot_mapping(size) if workspace is not None
                             else torch.empty(size, dtype=torch.int64, device=self.pool.device))
        if self.slot_mapping.is_cuda:
            from ...kernels.kv_write import make_slots
            make_slots(self.block_table, descriptors, self.slot_mapping, runs, page)
        else:
            # CPU reference for allocator and scheduler tests.
            for i, (begin, _, table, off) in enumerate(runs):
                end = runs[i + 1][0] if i + 1 < len(runs) else size
                pos = torch.arange(off, off + end - begin, device=self.pool.device)
                blocks = self.block_table[table + pos // page].long()
                self.slot_mapping[begin:end] = blocks * page + pos % page

    def store(self, i, k, v):
        self._check_active()
        if self.slot_mapping is not None:
            from ...kernels.kv_write import store_cache
            store_cache(k, v, *self.pool.kv[i], self.slot_mapping, self.first_row, self.source_runs)

    def resume_ids(self, resumes):
        """Use physical IDs for both GDN and conv when all resumed states live in the pool."""
        self.indexed = bool(resumes) and all(isinstance(entry.states[pos], PrefixCheckpoint)
                                             for _, entry, pos in resumes)
        if self.indexed:
            return {j: self.reads[entry.states[pos]] for j, entry, pos in resumes}, -1
        return {j: r for r, (j, _, _) in enumerate(resumes)}, len(resumes)

    def _check_active(self):
        if not self._active:
            raise RuntimeError("expired state write guard")
