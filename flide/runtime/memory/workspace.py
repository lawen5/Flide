"""Shared layer scratch, stream ordering and workspace leases for eager inference."""
from contextlib import contextmanager
from functools import wraps
import math
import threading

import torch

from .budget import Demand, WorkspaceCapacityError


class LayerWorkspace:
    """One allocation per workspace, reused across sequential layer operations.

    During warmup slices can outgrow storage. Previous slices retain their own
    storage until their last use. Serving workspaces have an immutable limit.
    """

    def __init__(self, device, size, pool=None, layout=None, *, profiling=False, packed_inputs=False,
                 accumulator_layers=()):
        self.pool = pool
        self.layout = layout
        self.borrowed = self.misses = self.peak_blocks = 0
        self._local = threading.local()
        if profiling and pool is not None:
            raise ValueError("workspace growth is restricted to profiling")
        self.packed_inputs = packed_inputs
        self.profiling = profiling
        self.locked = pool is not None
        self.growths = 0
        self.input_uses = self.input_bytes = self.index_bytes = 0
        self._last_table = None
        self.table_uploaded_bytes = self.table_reused_bytes = 0
        self.operator_peaks = {}
        self.operator_allocations = None
        # The tail outlives layer rewinds and input/index buffer resets. Its
        # views share the same submission lock and stream fence as scratch.
        self.accumulator_bytes = pool.accumulator_bytes if accumulator_layers else 0
        storage = torch.empty(size + self.accumulator_bytes, dtype=torch.uint8, device=device)
        self.storage = storage[:size]
        self.accumulator = None
        if accumulator_layers:
            self.accumulator = {}
            tail = storage[size:].view(torch.float32)
            offset = 0
            for layer in accumulator_layers:
                end = offset + math.prod(layer.state)
                self.accumulator[layer.layer] = tail[offset:end].view(1, *layer.state)
                offset = end
            if offset != tail.numel():
                raise ValueError("FP32 accumulator does not match workspace layout")
        if pool is not None and pool.workspace_blocks:
            self._lease = pool.manager.reserve(Demand(workspace_blocks=pool.workspace_blocks))
            if self._lease is None:
                raise RuntimeError("workspace already reserved")
        self._submit = threading.RLock()
        self._last_use = None
        self.stream = torch.cuda.current_stream(device) if self.storage.is_cuda else None
        self.lock = threading.Lock()
        self.offset = self.peak = self.slices = self.overflows = self.bypasses = 0

    def lock_capacity(self):
        """Freeze the probe before measuring PyTorch allocations outside it."""
        with self.lock:
            if self.profiling and self.stream is not None:
                self.operator_allocations = {}
            self.profiling = False
            self.locked = True

    def measure_operator(self, fn, *args, **kwargs):
        """Count allocation traffic during the locked probe, including tensors freed inside the op."""
        device = self.storage.device
        before = torch.cuda.memory_stats(device)
        result = fn(*args, **kwargs, scratch=self)
        after = torch.cuda.memory_stats(device)
        item = self.operator_allocations.setdefault(fn.__name__, dict(calls=0, allocations=0, bytes=0))
        item["calls"] += 1
        for field, counter in (("allocations", "allocation.all.allocated"), ("bytes", "allocated_bytes.all.allocated")):
            item[field] += after.get(counter, 0) - before.get(counter, 0)
        return result

    def token_limit(self, capacity, slots=1, context=0, *, include_stream=False):
        return layer_token_limit(self.layout, capacity, slots, context, include_stream=include_stream)

    def blocks_for(self, tokens, slots=1):
        return math.ceil(layer_bytes(self.layout, tokens, slots) / self.pool.block_bytes)

    def batch(self, batch, *, direct=False, index_bytes=0):
        if hasattr(batch, "packed_tokens"):
            return self.borrow(int(batch.packed_tokens), len(batch.nodes), index_bytes=index_bytes)
        from ..schedule import levels

        context = 0
        if batch.ctx is not None and not direct:
            if batch.cache.get("state_io") is not None or "index" not in batch.ctx:
                from .checkpoint import PrefixCheckpoint
                external = sum(pos for _, entry, pos in batch.resumes
                               if not isinstance(entry.states[pos], PrefixCheckpoint))
                context = batch.n_tokens + external if external else 0
            else:
                context = batch.ctx["len"]
        return self.borrow(batch.n_tokens, sum(map(levels, batch.jobs)), context, index_bytes=index_bytes)

    @contextmanager
    def borrow(self, tokens, slots, context=0, *, index_bytes=0):
        """Lease once per forward. Layer-local offsets rewind in stream order."""
        if self.pool is None or getattr(self._local, "scope", False):
            yield
            return
        pool = self.pool
        if self.stream is not None and torch.cuda.is_current_stream_capturing():
            yield
            return
        scratch = layer_bytes(self.layout, tokens, slots, context)
        size = scratch + index_bytes
        buf = self.storage
        if size > buf.nbytes:
            self.misses += 1
            raise WorkspaceCapacityError(f"layer workspace needs {size} bytes, limit {buf.nbytes} bytes")
        with self._submit:
            stream = torch.cuda.current_stream(pool.device) if self.stream is not None else None
            if self._last_use is not None and self._last_stream != stream:
                stream.wait_event(self._last_use)
            self._local.scope = True
            self._local.input_bytes = self._local.columns = 0
            # Publication may share fewer pages than projected. Bound the
            # actual tables by all space left after protecting layer scratch
            # (including the packed input columns), never by the estimate.
            self._local.index_budget = self.storage.nbytes - scratch
            self.borrowed += 1
            self.peak_blocks = max(self.peak_blocks, math.ceil(size / pool.block_bytes))
            try:
                yield
            finally:
                self._local.input_bytes = 0
                self._local.scope = False
                if stream is not None:
                    if self._last_use is None:
                        self._last_use = torch.cuda.Event()
                    self._last_use.record(stream)
                    self._last_stream = stream

    def input_buffer(self, size):
        """Replace the previous batch's columns in stream order, before layer scratch."""
        if not self.packed_inputs or (self.pool is not None and not getattr(self._local, "scope", False)):
            return None
        self.offset = 0
        data = self.empty(size, device=self.storage.device, dtype=torch.uint8)
        self._local.input_bytes = self._local.columns = size
        self.input_uses += 1
        self.input_bytes = max(self.input_bytes, size)
        return data

    def index_tensor(self, array):
        """Copy a CPU address table behind the inputs, live across layer rewinds."""
        src = torch.from_numpy(array)
        out = self.index_buffer(src.numel(), src.dtype).view(src.shape)
        out.copy_(src)
        return out

    def _invalidate_table(self, start, end):
        if self._last_table is not None:
            lo, hi, _, _ = self._last_table
            if start < hi and end > lo:
                self._last_table = None

    def index_buffer(self, count, dtype):
        """Output for device-written indices, protected from layer rewinds."""
        if not getattr(self._local, "scope", False):
            raise RuntimeError("attention indices require a workspace lease")
        # Only int32/int64 tables. Align the next table to eight bytes.
        start = (self._local.input_bytes + 7) & ~7
        end = start + count * dtype.itemsize
        used = end - self._local.columns
        budget = self._local.index_budget
        if used > budget:
            raise WorkspaceCapacityError(f"attention indices need {used} bytes, available {budget}")
        if end > self.storage.nbytes:
            raise WorkspaceCapacityError(f"attention indices need {end} bytes, limit {self.storage.nbytes}")
        self._invalidate_table(start, end)
        out = self.storage[start:end].view(dtype)
        self._local.input_bytes = end
        self.index_bytes = max(self.index_bytes, used)
        self.peak = max(self.peak, end)
        return out

    def block_table(self, header, sections):
        """Reuse a resident table while its workspace range is intact.

        Each section is (immutable block IDs, begin, end). A growing chunk
        shares the same tuple and only needs the newly visible page IDs.
        """
        import numpy as np

        count = len(header) + sum(end - begin for _, begin, end in sections)
        previous = self._last_table
        out = self.index_buffer(count, torch.int32)
        end = self._local.input_bytes
        start = end - out.nbytes
        reused = 0
        if previous is not None and previous[0] == start and previous[2] == header:
            reused = len(header)
            for (old, a, b), (new, c, d) in zip(previous[3], sections):
                n = min(b - a, d - c)
                if old is not new or a != c:
                    if old[a:a+n] != new[c:c+n]:
                        reused += next(i for i in range(n) if old[a+i] != new[c+i])
                        break
                reused += n
                if b - a != d - c:
                    break
        if reused < count:
            data = np.empty(count - reused, dtype=np.int32)
            cursor = len(header)
            if not reused:
                data[:cursor] = header
            for ids, begin, stop in sections:
                size = stop - begin
                if cursor + size > reused:
                    data[max(0, cursor-reused):cursor+size-reused] = ids[begin+max(0, reused-cursor):stop]
                cursor += size
            out[reused:].copy_(torch.from_numpy(data))
        self._last_table = (start, end, header, sections)
        self.table_uploaded_bytes += 4 * (count - reused)
        self.table_reused_bytes += 4 * reused
        return out

    def projection(self, x, weight, bias=None):
        """QKV projections expire at the end of each attention layer."""
        from ...kernels.fp8 import mm_into
        from ... import settings

        self.offset = getattr(self._local, "input_bytes", 0)
        out = self.empty(x.shape[0], weight.shape[0], device=x.device, dtype=x.dtype)
        if bias is not None and not settings.batch_invariant:
            return torch.addmm(bias, x, weight.T, out=out)
        mm_into(x, weight, out)
        return out if bias is None else out.add_(bias)

    @contextmanager
    def temporary(self, *shape, device, dtype):
        """Reuse a short-lived projection buffer later in the same operator."""
        saved = self.offset
        try:
            yield self.empty(*shape, device=device, dtype=dtype)
        finally:
            self.offset = saved

    def empty(self, *shape, device, dtype):
        if self.pool is not None and not getattr(self._local, "scope", False):
            raise RuntimeError("workspace slice requested outside a forward")
        size = math.prod(shape) * dtype.itemsize
        start = (self.offset + 255) // 256 * 256
        end = start + size
        buf = self.storage
        if self.profiling and device == buf.device and end > buf.nbytes:
            self.storage = buf = torch.empty(end, device=device, dtype=torch.uint8)
            self.growths += 1
        if end > buf.nbytes or device != buf.device:
            if self.locked or self.profiling:
                raise WorkspaceCapacityError(f"layer workspace slice needs {end} bytes on {device}, "
                                             f"lease has {buf.nbytes} bytes on {buf.device}")
            self.overflows += 1
            return torch.empty(*shape, device=device, dtype=dtype)
        self._invalidate_table(start, end)
        self.offset = end
        self.peak = max(self.peak, end)
        if self.profiling:
            self._op_peak = max(getattr(self, "_op_peak", 0), end)
        self.slices += 1
        return buf[start:end].view(dtype).view(*shape)

    @property
    def allocated_bytes(self):
        return self.storage.nbytes + self.accumulator_bytes

    def stats(self):
        return dict(allocated_bytes=self.allocated_bytes, accumulator_bytes=self.accumulator_bytes,
                    shared=False, fixed=self.locked,
                    locked=self.locked, limit_bytes=self.storage.nbytes,
                    peak_blocks=self.peak_blocks, borrowed=self.borrowed, missed_leases=self.misses,
                    peak_bytes=self.peak, slices=self.slices, input_uses=self.input_uses,
                    peak_input_bytes=self.input_bytes, peak_index_bytes=self.index_bytes,
                    table_uploaded_bytes=self.table_uploaded_bytes, table_reused_bytes=self.table_reused_bytes,
                    fallback_allocations=self.overflows, bypassed_layers=self.bypasses)


def with_workspace(fn):
    """Also cover direct forwards, temporary prefill chunks and live stream parts."""
    @wraps(fn)
    def run(self, *args, **kwargs):
        ws = getattr(self, "layer_workspace", None)
        if ws is None or ws.pool is None or getattr(ws._local, "scope", False):
            return fn(self, *args, **kwargs)
        batch = args[0] if args else kwargs.get("b", kwargs.get("batch", kwargs.get("plan")))
        with ws.batch(batch):
            return fn(self, *args, **kwargs)
    return run


def reuse_workspace(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        ws = getattr(self, "layer_workspace", None)
        if ws is None:
            return fn(self, *args, **kwargs)
        if ws.pool is not None:
            if not getattr(ws._local, "scope", False):
                if ws.stream is not None and torch.cuda.is_current_stream_capturing():
                    ws.bypasses += 1
                    return fn(self, *args, **kwargs)
                raise RuntimeError("pooled eager layer requires a workspace lease")
            ws.lock.acquire()
        elif ((ws.stream is not None and (torch.cuda.current_stream(ws.storage.device) != ws.stream
                                        or torch.cuda.is_current_stream_capturing()))
                or not ws.lock.acquire(blocking=False)):
            ws.bypasses += 1
            return fn(self, *args, **kwargs)
        try:
            ws.offset = getattr(ws._local, "input_bytes", 0)
            if ws.profiling:
                ws._op_peak = ws.offset
            if ws.operator_allocations is not None:
                return ws.measure_operator(fn, self, *args, **kwargs)
            return fn(self, *args, **kwargs, scratch=ws)
        finally:
            if ws.profiling:
                name = fn.__name__
                ws.operator_peaks[name] = max(ws.operator_peaks.get(name, 0), ws._op_peak)
            ws.lock.release()
    return run


def layer_bytes(layout, tokens, slots, context=0):
    return max(tokens * row + slots * state + context * kv for row, state, kv in layout) + 4096


def layer_token_limit(layout, capacity, slots=1, context=0, *, include_stream=False):
    return min((capacity - 4096 - slots * state - context * kv) // (row + kv if include_stream else row)
               for row, state, kv in layout if row)
