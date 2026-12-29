r"""Run paired cold and repeated bursts through a single CUDA engine's online scheduler.

    python -m benchmarks.memory_soak --model "$FLIDE_TEST_KNOWLINE" --format knowline \
        --prefix-tree --session-cache-gb 0.2 --prefill-chunk 256 --tokens 1024 1279 \
        --clients 2 --rounds 6 --sample-every 2 --no-cuda-graphs --require-eviction

Use --seconds 3600 in place of --rounds for a timed soak. Run each configuration in
a fresh process. Omit --prefix-tree for a cache-off control or --prefill-chunk for
whole prompts. Latency includes queueing and host output copies, excluding plan
creation, validation and synchronized sampling. Output is JSON Lines on stdout.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
import math
from queue import Empty, Queue
import random
import sys
from time import perf_counter

from flide.formats.base import Plan, Read
from flide.runtime.session import cache_size


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--format")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tp", type=int, default=1, help="number of local tensor parallel ranks")
    p.add_argument("--quantize", choices=("fp8", "int8"))
    p.add_argument("--batch-invariant", action="store_true", help="exercise reproducible products across batch shapes")
    graphs = p.add_mutually_exclusive_group()
    graphs.add_argument("--no-cuda-graphs", action="store_true")
    graphs.add_argument("--require-graph", action="store_true", help="fail if measured bursts never replay a graph")
    p.add_argument("--prefix-tree", action="store_true")
    p.add_argument("--session-cache-gb", type=cache_size, default="auto")
    p.add_argument("--session-min-tokens", type=int, default=1024)
    p.add_argument("--session-mark-dtype", choices=("auto", "bf16", "fp32"), default="auto")
    p.add_argument("--prefill-chunk", type=int, default=0)
    p.add_argument("--budget", type=int)
    p.add_argument("--tokens", nargs="+", type=int, default=[1024, 1279], help="rotating prefix lengths")
    p.add_argument("--clients", type=int, default=2, help="concurrent requests per burst")
    p.add_argument("--seed", type=int, default=0)
    stop = p.add_mutually_exclusive_group()
    stop.add_argument("--rounds", type=int, help="pairs of bursts (default 100)")
    stop.add_argument("--seconds", type=float, help="wall time after warmup, finish the current pair")
    p.add_argument("--sample-every", type=int, default=10, help="rounds between synchronized checks")
    p.add_argument("--timeout", type=float, default=180, help="maximum seconds per burst")
    p.add_argument("--require-eviction", action="store_true")
    p.add_argument("--max-growth-mib", type=float, default=64, help="allowed allocated growth after final flush")
    p.add_argument("--max-relative-error", type=float, default=0.1, help="relative L2 tolerance on hidden states")
    p.add_argument("--max-p99-ms", type=float, help="optional overall latency limit for the measured bursts")
    p.add_argument("--min-requests-per-s", type=float, help="optional overall throughput floor")
    a = p.parse_args(argv)
    if a.rounds is None and a.seconds is None:
        a.rounds = 100
    if any(v is not None and (v <= 0 or not math.isfinite(v)) for v in
           (*a.tokens, a.clients, a.rounds, a.seconds, a.timeout, a.sample_every, a.budget, a.tp,
            a.max_p99_ms, a.min_requests_per_s)):
        p.error("sizes, intervals and timeouts must be positive")
    if a.session_cache_gb != "auto" and not math.isfinite(a.session_cache_gb):
        p.error("cache budget must be finite")
    if a.session_min_tokens < 0 or a.prefill_chunk < 0 or a.prefill_chunk % 64:
        p.error("minimum tokens must be nonnegative and chunk size a nonnegative multiple of 64")
    if any(not math.isfinite(v) or v < 0 for v in (a.max_growth_mib, a.max_relative_error)):
        p.error("tolerances must be finite and nonnegative")
    if a.require_eviction and not a.prefix_tree:
        p.error("--require-eviction needs --prefix-tree")
    if a.prefix_tree and max(a.tokens) < a.session_min_tokens:
        p.error("at least one prefix must reach --session-min-tokens to test reuse")
    return a


def build(a):
    from flide.api.serve import build_batcher

    graphs = not a.no_cuda_graphs
    return build_batcher(dict(model=a.model, format=a.format, device=a.device, budget=a.budget,
                              capture=graphs, batch_invariant=a.batch_invariant,
                              backbone_options=dict(cuda_graphs=graphs, quantize=a.quantize, tp=a.tp),
                              experimental_prefix_tree=a.prefix_tree, session_cache_gb=a.session_cache_gb,
                              session_min_tokens=a.session_min_tokens, session_mark_dtype=a.session_mark_dtype,
                              prefill_chunk=a.prefill_chunk), {})


class Timing:
    """Keep a 0.01 ms histogram instead of retaining one record per request."""

    def __init__(self):
        self.latencies = Counter()
        self.paths = Counter()
        self.seconds = 0.0
        self.tokens = 0

    def report(self):
        n = self.latencies.total()
        result = dict(requests=n, seconds=self.seconds, requests_per_s=n / self.seconds,
                      logical_tokens_per_s=self.tokens / self.seconds, paths=dict(self.paths))
        seen = 0
        for bucket, count in sorted(self.latencies.items()):
            seen += count
            for q in (50, 99):
                if seen * 100 >= n * q:
                    result.setdefault(f"p{q}_ms", bucket / 100)
        return result


def burst(batcher, rows, timeout, timing):
    plans = [Plan(prefix, [suffix], (Read(None),)) for prefix, suffix in rows]
    if batcher.engine.sessions is not None:
        for plan in plans:
            batcher._attach_radix_meta(plan)
    # Synthetic token plans bypass the tokenizer. Balance forward()'s planning counter.
    batcher._planned(len(plans))
    completed = Queue()
    results = [None] * len(plans)
    start = perf_counter()
    for i, plan in enumerate(plans):
        sent = perf_counter()
        batcher.forward(plan).add_done_callback(
            lambda f, i=i, sent=sent: completed.put((i, sent, perf_counter(), f)))
    last = start
    for _ in plans:
        try:
            i, sent, done, future = completed.get(timeout=max(0, start + timeout - perf_counter()))
        except Empty:
            raise TimeoutError(f"burst exceeded {timeout}s") from None
        output, meta = future.result()
        last = max(done, last)
        timing.latencies[round((done - sent) * 100_000)] += 1
        timing.paths[meta["path"]] += 1
        timing.tokens += plans[i].tokens
        # Exactly one suffix, one final-layer read and one position.
        (((vector,),),) = output
        results[i] = vector
    timing.seconds += last - start
    return results


def relative_error(cold, repeated):
    if not cold or len(cold) != len(repeated):
        raise ValueError("empty or mismatched hidden states")
    norm = math.hypot(*cold)
    error = math.dist(cold, repeated)
    if not norm or not math.isfinite(norm) or not math.isfinite(error):
        raise ValueError("zero or nonfinite hidden state")
    return error / norm


def sample(batcher, synchronize, *, flushed=False):
    engine = batcher.engine
    synchronize(engine.device)
    manager = engine.memory_manager
    manager.collect()
    manager.check_invariants()
    stats = batcher.stats()
    memory = stats["memory"]
    pool, ws, ids = (memory[k] for k in ("state_pool", "layer_workspace", "id_manager"))
    committed = pool["allocated_bytes"] + ws["allocated_bytes"]
    if committed != ids["planned_bytes"] or committed > ids["total_bytes"]:
        raise RuntimeError("pool and workspace allocations disagree with the memory budget")
    # LayerWorkspace reserves every workspace ID for its whole lifetime.
    workspace = ids["pools"]["workspace_blocks"]
    if (ids["active_leases"] != int(workspace["capacity"] > 0)
            or workspace["active_refs"] != workspace["capacity"]
            or ids["pending_leases"] or ids["pending_publications"]):
        raise RuntimeError("unexpected leases after synchronization")
    admission = stats["memory_admission"]
    if admission["runtime_capacity_errors"] or admission["runtime_failures"]:
        raise RuntimeError(f"online execution errors: {admission}")
    if not ws["locked"] or ws["missed_leases"] or ws["fallback_allocations"] or pool.get("chunk_fallbacks"):
        raise RuntimeError("workspace unlocked, missed lease or allocation fallback detected")
    free, total = pool["free_blocks"], pool["total_blocks"]
    if not 0 <= free <= total or (flushed and (free != total or ids["cache_entries"])):
        raise RuntimeError(f"unexpected block count: free={free}, total={total}, flushed={flushed}")
    if pool["mode"] == "unified":
        if pool["active_blocks"] or free + pool["cached_blocks"] != total:
            raise RuntimeError("active blocks or inconsistent physical block accounting")
    elif any(not 0 <= g["free_pages"] <= g["pages"] for g in pool["groups"].values()):
        raise RuntimeError("invalid grouped KV page count")
    sessions = engine.sessions.stats() if engine.sessions is not None else {}
    return dict(**{k: memory[k] for k in ("allocated_bytes", "reserved_bytes", "inactive_split_bytes",
                                        "allocation_retries", "oom_count")},
                blocks=total, free_blocks=free, pool_bytes=pool["allocated_bytes"], budget_bytes=ids["total_bytes"],
                workspace_bytes=ws["allocated_bytes"], chunk_tokens=pool.get("chunk_tokens", 0),
                **{k: sessions.get(k, 0) for k in ("hits", "misses", "evictions", "saved_tokens", "queried_tokens")},
                requests=stats["requests"], rounds=stats["rounds"], admission=admission,
                graphs=stats["cuda_graphs"])


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def run(a, batcher, synchronize):
    if getattr(batcher.engine, "runtime_pool", None) is None:
        raise ValueError("this benchmark requires a managed CUDA model")
    rng = random.Random(a.seed)
    config = getattr(getattr(batcher.engine, "backbone", None), "config", None)
    vocab = min(8192, getattr(config, "vocab_size", None) or 8192)
    ids = range(100 if vocab > 256 else 0, vocab)
    timings = {"cold": Timing(), "repeat": Timing()}

    def pair(index, measure):
        rows = [(rng.choices(ids, k=a.tokens[(index + i) % len(a.tokens)]),
                 rng.choices(ids, k=8)) for i in range(a.clients)]
        first, second = (burst(batcher, rows, a.timeout, timings[key] if measure else Timing())
                         for key in timings)
        error = max(map(relative_error, first, second))
        if error > a.max_relative_error:
            raise ValueError(f"round {index + 1}, relative L2 error {error} exceeds {a.max_relative_error}")
        return error

    # Exercise each cold and cached path before taking the baseline.
    for i in range(2 * len(a.tokens)):
        pair(i, False)
    batcher.engine.flush_caches()
    base = sample(batcher, synchronize, flushed=True)
    emit(event="baseline", config=vars(a), profile=getattr(batcher.engine, "pool_profile", {}), **base)
    start = perf_counter()
    rounds, error = 0, 0.0
    while True:
        error = max(error, pair(rounds, True))
        rounds += 1
        done = rounds == a.rounds or (a.seconds is not None and perf_counter() - start >= a.seconds)
        if done or rounds % a.sample_every == 0:
            current = sample(batcher, synchronize)
            emit(event="sample", pairs=rounds, elapsed_s=perf_counter() - start, **current)
            for k in ("blocks", "pool_bytes", "workspace_bytes", "oom_count", "allocation_retries"):
                if current[k] != base[k]:
                    raise RuntimeError(f"{k} changed from {base[k]} to {current[k]}")
        if done:
            break
    elapsed = perf_counter() - start
    batcher.engine.flush_caches()
    end = sample(batcher, synchronize, flushed=True)
    delta = {k: current[k] - base[k] for k in ("requests", "rounds", "hits", "misses", "evictions",
                                              "saved_tokens", "queried_tokens", "chunk_tokens")}
    growth = {k: end[k] - base[k] for k in ("allocated_bytes", "reserved_bytes", "inactive_split_bytes")}
    errors = []
    if delta["requests"] != 2 * rounds * a.clients:
        errors.append("request count mismatch")
    if a.prefix_tree and not delta["saved_tokens"]:
        errors.append("no prefix reuse observed")
    if a.require_eviction and not delta["evictions"]:
        errors.append("no eviction observed")
    if a.prefill_chunk and max(a.tokens) > a.prefill_chunk and not delta["chunk_tokens"]:
        errors.append("no chunked prefill observed")
    delta["hit_replays"] = current["graphs"].get("hit_replays", 0) - base["graphs"].get("hit_replays", 0)
    replayed = delta["hit_replays"] > 0 or any(t.paths["graph"] for t in timings.values())
    if a.no_cuda_graphs and (end["graphs"]["count"] or end["graphs"].get("hit_graphs") or replayed):
        errors.append("unexpected CUDA Graph capture or replay")
    if a.require_graph and not replayed:
        errors.append("no CUDA Graph replay observed")
    if growth["allocated_bytes"] > a.max_growth_mib * 2**20:
        errors.append("post-flush allocated growth exceeds threshold")
    report = {key: timing.report() for key, timing in timings.items()}
    overall = Timing()
    for t in timings.values():
        overall.latencies.update(t.latencies)
        overall.paths.update(t.paths)
        overall.seconds += t.seconds
        overall.tokens += t.tokens
    measured = overall.report()
    if a.max_p99_ms is not None and measured["p99_ms"] > a.max_p99_ms:
        errors.append("P99 latency exceeds threshold")
    if a.min_requests_per_s is not None and measured["requests_per_s"] < a.min_requests_per_s:
        errors.append("throughput below threshold")
    emit(event="summary", ok=not errors, errors=errors, pairs=rounds, elapsed_s=elapsed,
         **measured, prefix_hit_rate=delta["saved_tokens"] / max(1, delta["queried_tokens"]),
         phases=report, counters=delta, max_relative_error=error, growth=growth, flushed=end)
    return int(bool(errors))


def main(argv=None):
    a = parse_args(argv)
    try:
        import torch

        with redirect_stdout(sys.stderr):
            batcher = build(a)
        try:
            return run(a, batcher, torch.cuda.synchronize)
        finally:
            if a.tp > 1:
                batcher.engine.backbone.close()
                if torch.distributed.is_initialized():
                    torch.distributed.destroy_process_group()
    except Exception as exc:
        emit(event="error", ok=False, error=type(exc).__name__, detail=str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
