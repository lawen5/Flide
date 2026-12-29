"""Tensor parallelism over the GPUs of one machine.

Every rank holds the whole model except the decoder's projections, which are cut by heads (attention and Gated
DeltaNet) and by columns (MLP): the products that read a layer's input keep their rank's output rows, the products
that write the residual stream (MLP down, Gated DeltaNet out, attention o) keep the matching input columns and add
their partial sums across ranks (one all-reduce each, inside the CUDA graphs too). Everything else (embeddings,
norms, the vision tower, the head) is the same on every rank, so every rank computes the same residual stream.

Rank 0 is the engine. A packed forward sends jobs and physical IDs to the other ranks. Graph capture is coordinated
before replay, so a shape available on only some ranks can fall back to packed execution on all of them. Calls are
serialized by a lock, so threads cannot reorder collectives between ranks.
"""
from __future__ import annotations

import inspect
import logging
import queue
import socket
import threading
import time
import traceback
from contextvars import copy_context
from datetime import timedelta
from importlib import metadata
from multiprocessing.connection import wait

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .. import backbones, settings
from ..backbones.parallel import RowParallel, capture_mode, split, world  # noqa: F401
from ..kernels import launcher
from . import kcache
from ..backbones.pack import pack
from .radix_arena import StepPlan

log = logging.getLogger("flide.tp")
GROUP = "flide.tp"   # entry points: a device type's tensor-parallel launcher, from its backbone plugin
# Match the NCCL process-group timeout. A missing control reply also needs
# a deadline when no GPU collective was reached at all.
_TP_TIMEOUT = 600

MIRRORED_GRAPH_CALLS = {"run", "run_flat", "run_sflat", "run_media", "run_session", "capture", "capture_all",
                        "capture_flat", "capture_whole", "capture_sessions", "capture_sflat", "capture_tree",
                        "reset", "restore", "extend", "lock_capture", "capture_graph_key"}
_REPLAYS = {"run_flat", "run", "run_media"}


def _on_stream(device, fn):
    """Run supervised work with the caller's context, grad mode and CUDA stream."""
    context = copy_context()
    inference = torch.is_inference_mode_enabled()
    grad = torch.is_grad_enabled()
    device = torch.device(device)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None

    def run():
        with torch.inference_mode(inference), torch.set_grad_enabled(grad):
            if stream is None:
                return fn()
            with torch.cuda.device(device), torch.cuda.stream(stream):
                return fn()

    return lambda: context.run(run)


class _Mirror:
    def __init__(self, local, link):
        object.__setattr__(self, "_local", local)
        object.__setattr__(self, "_link", link)

    def __getattr__(self, name):
        return getattr(self._local, name)

    def __setattr__(self, name, value):
        setattr(self._local, name, value)


class _GraphMirror(_Mirror):
    """Only replay shapes captured on every shard. Ordinary replays need no replies."""

    def __init__(self, local, link, device, peers):
        super().__init__(local, link)
        object.__setattr__(self, "_device", device)
        object.__setattr__(self, "_attempted", set())
        self._sync_keys(peers)

    def _sync_keys(self, peers):
        local = self._local.captured_flat_keys()
        object.__setattr__(self, "_agreed", local.intersection(*peers))
        # A shape already present on just one rank cannot be captured again.
        # That rank would skip the collectives the others need to record it.
        captured = local.union(*peers)
        object.__setattr__(self, "_partial", captured - self._agreed)
        self._attempted.update(captured)

    def _capture(self, method, args, kwargs):
        from .memory.tp import capture_graphs

        if self._local.capture_locked and method.startswith("capture"):
            return False if method == "capture" else None
        if self._partial and method not in ("capture_keys", "reset", "lock_capture"):
            # The online batcher can request a second bulk capture. A shard
            # missing a previous shape must never revisit it on its own.
            # New shapes can still be negotiated individually on first use.
            log.warning("skipped TP %s after %d partial graph captures", method, len(self._partial))
            return False if method == "capture" else None
        call = method, args, kwargs
        local = _on_stream(self._device, lambda: capture_graphs(self._local, *call))
        result, peers = self._link.exchange("graph_keys", call, local=local)
        self._sync_keys(peers)
        return False if method == "capture" and self._partial else result

    def can_replay_flat(self, items, **options):
        with self._link.lock:
            key = self._local.flat_graph_key(items, **options)
            return key in self._agreed and key[1] in getattr(self._local, key[0])

    def _prepare(self, name, args, kwargs):
        g = self._local
        if name == "run_flat":
            key = g.flat_graph_key(*args, **kwargs)
            keys = [key] if key is not None else ()
            lazy = True
        else:
            prefix = args[0] if args else kwargs["prefix"]
            suffixes = args[1] if len(args) > 1 else kwargs["suffixes"]
            at = 5 if name == "run_media" else 2
            lazy = args[at] if len(args) > at else kwargs.get("lazy", True)
            if hasattr(g, "sequence_graph_shapes"):
                shapes = g.sequence_graph_shapes(prefix, suffixes, media=name == "run_media")
                keys = [("graphs", shape) for shape in shapes]
            else:  # Gemma's run() delegates to one flat graph.
                key = g.flat_graph_key([(prefix, suffixes)])
                keys = [key] if key is not None else ()
        if not keys:
            return False
        if all(k in self._agreed for k in keys):
            return all(k[1] in getattr(g, k[0]) for k in keys)
        missing = tuple(dict.fromkeys(k for k in keys if k not in self._agreed))
        if (g.capture_locked or not lazy or not hasattr(g, "capture_graph_key")
                or any(k in self._attempted or k[1] in getattr(g, k[0]) for k in missing)):
            return False
        self._capture("capture_keys", missing, {})
        self._attempted.update(missing)
        return all(k in self._agreed and k[1] in getattr(g, k[0]) for k in keys)

    def __getattr__(self, name):
        if name in ("live_shape", "run_live", "can_replay_live"):
            # Live graph snapshots contain rank-local tensors. Stream through
            # ShardBatch's physical IDs until these graphs accept block tables.
            raise AttributeError(name)
        attr = getattr(self._local, name)
        if name not in MIRRORED_GRAPH_CALLS or not callable(attr):
            return attr

        def call(*args, **kwargs):
            with self._link.lock:
                if name.startswith("capture") or name in ("reset", "lock_capture"):
                    return self._capture(name, args, kwargs)
                if name in _REPLAYS and not self._prepare(name, args, kwargs):
                    return None
                if name in ("run", "run_media"):
                    # Capture was agreed above. A missing entry after dispatch
                    # is a rank failure, never permission to capture again.
                    at = 5 if name == "run_media" else 2
                    if len(args) > at:
                        args = (*args[:at], False)
                    else:
                        kwargs["lazy"] = False
                self._link.send("graphs", name, args, kwargs)
                try:
                    result = attr(*args, **kwargs)
                    if name in _REPLAYS and result is None:
                        raise RuntimeError(f"rank 0 missed an agreed graph during {name}")
                    return result
                except BaseException:
                    # Other ranks may already be waiting in the graph's collectives.
                    self._link.abort()
                    raise
        return call


class TPBackbone(_Mirror):
    def __init__(self, local, link: "_Link"):
        super().__init__(local, link)
        object.__setattr__(self, "_graphs", None)
        object.__setattr__(self, "_graphs_ready", False)

    def _memory(self, command, *args, local=None):
        return self._link.exchange(command, args, local)

    def check_layout(self, spec):
        _, layouts = self._memory("layout", spec.mark_dtype)
        if any(other != spec for other in layouts):
            raise ValueError("tensor parallel shards require matching cache and workspace layouts")

    def profile_shards(self, spec, tokens, limit, *, index_bytes=0):
        from .memory.capacity import profile_batch
        bb = self._local

        def profile():
            return profile_batch(bb, spec, tokens, limit, index_bytes=index_bytes)

        return self._memory("profile", spec, tokens, limit, index_bytes, local=_on_stream(bb.device, profile))

    def install_shards(self, spec, budget, install):
        previous = getattr(self._local, "layer_workspace", None)
        try:
            self._memory("install", spec, budget)
            install(budget)
        except BaseException:
            self._local.layer_workspace = previous
            if not self._link.closed:
                self._memory("drop")
            raise

    def forward(self, b, pad_to=None):
        with self._link.lock:
            if getattr(getattr(self._local, "layer_workspace", None), "pool", None) is not None:
                from .memory.tp import ShardBatch
                self._link.send("bb", "shard_forward", (ShardBatch.encode(b),), {"pad_to": pad_to})
            else:
                self._link.send("bb", "forward", (b.jobs,), {"pad_to": pad_to})
            try:
                return self._local.forward(b, pad_to=pad_to)
            except BaseException:
                self._link.abort()
                raise

    def request_graphs(self):
        if not self._graphs_ready:
            with self._link.lock:
                if not self._graphs_ready:
                    device = getattr(self._local, "device", "cpu")
                    local, peers = self._memory("graph_keys", local=_on_stream(device, self._local.request_graphs))
                    if local is not None and all(p is not None for p in peers):
                        object.__setattr__(self, "_graphs", _GraphMirror(local, self._link, device, peers))
                    object.__setattr__(self, "_graphs_ready", True)
        return self._graphs

    def radix_apply_step_plan(self, step_plan) -> None:
        """Broadcast Rank 0's compact chronological int32 RadixKVArena StepPlan to all worker ranks in lockstep."""
        payload = (
            step_plan.ops,
            step_plan.page_table,
            step_plan.write_pages,
            step_plan.mark_slots,
            getattr(step_plan, "step_id", 0),
            bool(getattr(step_plan, "reset", False)),
        )
        with self._link.lock:
            self._link.send("bb", "radix_apply_step_plan", (payload,), {})
            local_fn = getattr(self._local, "radix_apply_step_plan", None)
            if callable(local_fn):
                local_fn(step_plan)

    def close(self) -> None:
        self._link.close()


class _Link:
    def __init__(self, conns, procs, *, timeout=_TP_TIMEOUT):
        self.conns = conns
        self.procs = procs
        self.lock = threading.RLock()
        self.timeout = timeout
        self.closed = False
        self._shutdown_lock = threading.Lock()
        self._writer = None
        self._outbox = queue.SimpleQueue()
        self._sent = queue.SimpleQueue()
        self.group = None

    def watch_workers(self):
        """Notice an asynchronous replay failure even if rank 0 is in a collective."""
        sentinels = {p.sentinel: rank for rank, p in enumerate(self.procs, 1)}

        def watch():
            dead = wait(sentinels)
            if not self.closed:
                log.error("tensor parallel workers exited unexpectedly: %s", [sentinels[s] for s in dead])
                self.abort()

        if sentinels:
            threading.Thread(target=watch, name="flide-tp-watch", daemon=True).start()

    def _begin_shutdown(self):
        # The supervisor must be able to stop peers while the calling thread
        # still holds the dispatch lock inside a failed collective.
        with self._shutdown_lock:
            if self.closed:
                return False
            self.closed = True
            return True

    def _write_loop(self):
        """A living worker can stop reading. Keep blocking pipe writes off the dispatch thread."""
        while (write := self._outbox.get()) is not None:
            try:
                write()
            except BaseException as exc:
                self._sent.put(exc)
                return
            finally:
                del write  # never retain the previous batch while idle
            self._sent.put(None)

    def _broadcast(self, message, timeout):
        # The dispatch lock permits exactly one outstanding write. Completion
        # is local to this process. No per-request worker reply is needed.
        def write():
            for conn in self.conns:
                conn.send(message)

        # Media tensors may use CUDA IPC. Serialize on the producing stream.
        if message is not None and torch.cuda.is_initialized():
            write = _on_stream(torch.cuda.current_device(), write)
        with self._shutdown_lock:
            if self.closed and message is not None:
                raise RuntimeError("tensor parallel workers have shut down")
            if self._writer is None:
                writer = threading.Thread(target=self._write_loop, name="flide-tp-write", daemon=True)
                writer.start()
                self._writer = writer
            self._outbox.put(write)
        try:
            error = self._sent.get(timeout=timeout)
        except queue.Empty:
            operation = "shutdown" if message is None else f"{message[0]}.{message[1]}"
            raise TimeoutError(f"tensor parallel dispatch of {operation} timed out after {timeout}s") from None
        if error is not None:
            raise error

    def send(self, target, name, args, kwargs) -> None:
        with self.lock:
            if self.closed:
                raise RuntimeError("tensor parallel workers have shut down")
            try:
                self._broadcast((target, name, args, kwargs), self.timeout)
            except BaseException:
                # A partial broadcast leaves peers expecting different collectives.
                self.abort()
                raise

    def exchange(self, command, args=(), local=None):
        """Supervise startup operations with one deadline for all ranks.

        Rank zero can itself be blocked in a collective after a peer OOM.
        Keep the supervisor outside both CUDA and the blocking pipe calls.
        Normal inference still uses ordered, one-way submissions.
        """
        with self.lock:
            if self.closed:
                raise RuntimeError("tensor parallel workers have shut down")
            replies = queue.Queue()
            deadline = time.monotonic() + self.timeout
            results = [None] * (len(self.conns) + 1)
            pending = set(range(0 if local else 1, len(results)))

            def run(rank):
                try:
                    if not rank:
                        value = local()
                    else:
                        conn = self.conns[rank - 1]
                        if command == "startup":
                            value = conn.recv()
                            if value != "ready":
                                raise RuntimeError(value[1] if isinstance(value, tuple) else value)
                        else:
                            conn.send(("memory", command, args, {}))
                            status, value = conn.recv()
                            if status != "ok":
                                raise RuntimeError(value)
                    replies.put((rank, value, None))
                except BaseException as exc:
                    replies.put((rank, None, exc))

            try:
                for rank in pending:
                    threading.Thread(target=run, args=(rank,), daemon=True,
                                     name=f"flide-tp-{command}-{rank}").start()
                while pending:
                    try:
                        rank, value, error = replies.get(timeout=max(0, deadline - time.monotonic()))
                    except queue.Empty:
                        raise TimeoutError(f"tensor parallel {command} timed out waiting for ranks "
                                           f"{sorted(pending)} after {self.timeout}s") from None
                    if error is not None:
                        if rank == 0:
                            raise error
                        raise RuntimeError(f"rank {rank} failed during pool {command}: {error}") from error
                    results[rank] = value
                    pending.remove(rank)
            except BaseException:
                self.abort()
                raise
            return results[0], results[1:]

    def abort(self):
        """A failed collective invalidates the whole group and its pending replies."""
        if not self._begin_shutdown():
            return
        # The worker watcher or a concurrent close may have interrupted send().
        self._sent.put(RuntimeError("tensor parallel workers have shut down"))
        if self.group is not None:
            # Never wait indefinitely on a CUDA driver while handling a timeout.
            thread = threading.Thread(target=self._abort_group, name="flide-tp-abort", daemon=True)
            thread.start()
        for proc in self.procs:
            if proc.is_alive():
                proc.terminate()
        self._reap(2)
        if self.group is not None:
            thread.join(timeout=1)

    def _abort_group(self):
        try:
            self.group.abort()
            if dist.is_initialized() and dist.group.WORLD is self.group:
                dist.destroy_process_group(self.group)
        except Exception:
            log.exception("failed to tear down tensor parallel process group")

    def _reap(self, timeout):
        self._outbox.put(None)
        deadline = time.monotonic() + timeout
        for proc in self.procs:
            proc.join(timeout=max(0, deadline - time.monotonic()))
        for proc in self.procs:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1)
        for conn in self.conns:
            conn.close()
        if self._writer is not None:
            self._writer.join(timeout=0.1)

    def close(self) -> None:
        # Never send a stop marker in the middle of a partial broadcast or
        # wait on a lock held by a thread stuck in a collective.
        if not self.lock.acquire(blocking=False):
            self.abort()
            return
        try:
            if not self._begin_shutdown():
                return
            timeout = min(30, self.timeout)
            deadline = time.monotonic() + timeout
            try:
                self._broadcast(None, timeout)
            except OSError:
                # A full or disconnected pipe cannot deliver the stop marker.
                deadline = 0
            finally:
                self._reap(max(0, deadline - time.monotonic()))
        finally:
            self.lock.release()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank: int, size: int, port: int, device: torch.device) -> None:
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size,
                            device_id=device, timeout=timedelta(seconds=_TP_TIMEOUT))


def _worker(rank, size, port, model_type, model_dir, device, dtype, options, batch_invariant, conn,
            experimental_prefix_tree=False, session_mark_dtype="fp32", attention_backend="triton"):
    settings.batch_invariant = batch_invariant
    settings.experimental_prefix_tree = experimental_prefix_tree
    settings.session_mark_dtype = session_mark_dtype
    settings.attention_backend = attention_backend
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s tp{rank} %(name)s %(message)s")
    launcher.install()
    kcache.seed()
    try:
        device = torch.device(device)
        _init(rank, size, port, device)
        bb = backbones.get(model_type).load(model_dir, device=str(device), dtype=dtype, tp=(rank, size), **options)
        kcache.tune()
        conn.send("ready")
    except Exception:
        conn.send(("error", traceback.format_exc()))
        raise
    objs = {"bb": bb}
    with torch.inference_mode():
        while True:
            try:
                msg = conn.recv()
            except EOFError:   # rank 0 exited without closing
                break
            if msg is None:
                break
            target, name, args, kwargs = msg
            try:
                if target == "memory":
                    from .memory.tp import worker_memory
                    try:
                        result = worker_memory(bb, name, *args)
                    except Exception:
                        conn.send(("error", traceback.format_exc()))
                    else:
                        conn.send(("ok", result))
                elif target == "bb" and name == "shard_forward":
                    args[0].run(bb, **kwargs)
                elif target == "bb" and name == "forward":
                    bb.forward(pack(args[0], bb.device), **kwargs)
                elif target == "bb" and name == "radix_apply_step_plan":
                    raw = args[0]
                    ops, pt, wp, ms = raw[:4]
                    step_id = int(raw[4]) if len(raw) > 4 else 0
                    reset = bool(raw[5]) if len(raw) > 5 else False
                    fn = getattr(bb, "radix_apply_step_plan", None)
                    if callable(fn):
                        fn(StepPlan(ops, pt, wp, ms, step_id=step_id, reset=reset))
                else:
                    if target == "graphs" and target not in objs:
                        objs[target] = bb.request_graphs()
                    out = getattr(objs[target], name)(*args, **kwargs)
                    if target == "graphs" and name in _REPLAYS and out is None:
                        raise RuntimeError(f"rank {rank} missed an agreed graph during {name}")
                    del out
            except Exception:
                log.error("tensor parallel rank %d failed in %s.%s:\n%s", rank, target, name, traceback.format_exc())
                raise


def plugin_launcher(kind: str):
    """The tensor-parallel launcher a package registers for a device type other than CUDA: the entry point of `GROUP`
    named after the type, called as `launch` is."""
    for ep in metadata.entry_points(group=GROUP):
        if ep.name == kind:
            return ep.load()
    raise ValueError(f"tensor parallel on {kind}: no package registers a {GROUP} entry point named {kind!r}")


def launch(
    model_type: str,
    model_dir: str,
    device: str,
    dtype: str,
    size: int,
    options: dict,
    experimental_prefix_tree: bool = False,
    session_mark_dtype: str = "fp32",
) -> TPBackbone:
    """Rank 0's backbone on `device` and size - 1 worker processes on the next GPUs, every one holding its shard. On
    another accelerator, the launcher its plugin registers (`plugin_launcher`)."""
    dev0 = torch.device(device)
    if dev0.type != "cuda":
        launcher_fn = plugin_launcher(dev0.type)
        if experimental_prefix_tree:
            params = inspect.signature(launcher_fn).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            extra = {}
            if has_var_kw or "experimental_prefix_tree" in params:
                extra["experimental_prefix_tree"] = True
            if has_var_kw or "session_mark_dtype" in params:
                extra["session_mark_dtype"] = session_mark_dtype
            if extra:
                return launcher_fn(model_type, model_dir, device, dtype, size, options, **extra)
        return launcher_fn(model_type, model_dir, device, dtype, size, options)
    first = dev0.index or 0
    if first + size > torch.cuda.device_count():
        raise ValueError(f"tensor parallel over {size} GPUs from cuda:{first}: only {torch.cuda.device_count()} visible")
    port = _free_port()
    ctx = mp.get_context("spawn")
    link = _Link([], [])
    try:
        for r in range(1, size):
            a, b = ctx.Pipe()
            link.conns.append(a)
            p = ctx.Process(target=_worker, args=(r, size, port, model_type, model_dir, f"cuda:{first + r}", dtype,
                                                 options, settings.batch_invariant, b, bool(experimental_prefix_tree),
                                                 session_mark_dtype, settings.attention_backend), daemon=True)
            try:
                p.start()
            finally:
                b.close()  # the parent must see EOF if the worker exits before replying
            link.procs.append(p)
        _init(0, size, port, dev0)
        link.group = dist.group.WORLD
        local = backbones.get(model_type).load(model_dir, device=device, dtype=dtype, tp=(0, size), **options)
        link.exchange("startup")
        link.watch_workers()
    except BaseException:
        link.abort()
        raise
    log.info("tensor parallel over %d GPUs (cuda:%d to cuda:%d)", size, first, first + size - 1)
    return TPBackbone(local, link)

# SPDX-License-Identifier: Apache-2.0
