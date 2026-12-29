"""CPU checks for the CUDA soak driver, including out-of-order online completions."""
from concurrent.futures import Future
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest

from benchmarks import memory_soak as soak


class Batcher:
    """Finish each burst backwards and hold one burst of reusable checkpoints."""

    def __init__(self, cached=True):
        self.pending = []
        self.cache = set()
        self.counters = dict(hits=0, misses=0, evictions=0, queried_tokens=0, saved_tokens=0)
        self.pool = dict(mode="unified", total_blocks=8, allocated_bytes=4096, active_blocks=0, chunk_tokens=0)
        self.memory = dict(state_pool=self.pool, allocated_bytes=8192, reserved_bytes=16384, inactive_split_bytes=0,
                           oom_count=0, allocation_retries=0,
                           layer_workspace=dict(locked=True, fallback_allocations=0, missed_leases=0,
                                                allocated_bytes=2048),
                           id_manager=dict(active_leases=1, pending_leases=0, pending_publications=0, cache_entries=0,
                                           planned_bytes=6144, total_bytes=8192,
                                           pools={"workspace_blocks": dict(capacity=4, active_refs=4)}))
        self.admission = dict(runtime_capacity_errors=0, runtime_failures=0)
        self.graphs = dict(count=0)
        self.requests = self.rounds = self.planning = self.checks = self.flushes = 0
        self.idle = False
        manager = SimpleNamespace(collect=self.collect, check_invariants=self.check)
        self.engine = SimpleNamespace(device="cpu", runtime_pool=self.pool, memory_manager=manager,
                                      sessions=SimpleNamespace(stats=lambda: self.counters) if cached else None,
                                      flush_caches=self.flush)

    def sync(self, device):
        assert device == "cpu" and not self.pending and self.planning == 0
        self.idle = True

    def collect(self):
        assert self.idle
        self.checks += 1

    def check(self):
        assert self.idle and self.checks

    def flush(self):
        self.flushes += 1
        self.cache.clear()

    def stats(self):
        self.pool.update(cached_blocks=len(self.cache), free_blocks=8 - len(self.cache))
        return dict(rounds=self.rounds, requests=self.requests, memory=self.memory, memory_admission=self.admission,
                    cuda_graphs=self.graphs)

    def _planned(self, n):
        self.planning += n

    def _attach_radix_meta(self, plan):
        plan.has_meta = True

    def forward(self, plan):
        self.idle = False
        future = Future()
        self.pending.append((future, plan))
        self.planning -= 1
        if self.planning == 0:
            self.rounds += 1
            for f, job in reversed(self.pending):
                self.requests += 1
                n = len(job.prefix)
                key = tuple(job.prefix)
                if self.engine.sessions is not None:
                    assert job.has_meta
                    self.counters["queried_tokens"] += n
                    if key in self.cache:
                        self.counters["saved_tokens"] += n
                        self.counters["hits"] += 1
                    else:
                        self.counters["misses"] += 1
                        if len(self.cache) == 2:
                            self.counters["evictions"] += 2
                            self.cache.clear()
                        self.cache.add(key)
                self.pool["chunk_tokens"] += n
                f.set_result(([[[[n, job.suffixes[0][-1]]]]], {"path": "packed"}))
            self.pending.clear()
        return future


def drive(batcher, *flags):
    args = soak.parse_args(["--model", "mock", "--tokens", "1024", "1279", *flags])
    with redirect_stdout(io.StringIO()) as out:
        status = soak.run(args, batcher, batcher.sync)
    return status, [json.loads(line) for line in out.getvalue().splitlines()]


class SoakTest(unittest.TestCase):
    def test_rotating_lengths_evictions_and_repeat(self):
        b = Batcher()
        code, rows = drive(b, "--rounds", "3", "--sample-every", "2", "--prefix-tree",
                           "--require-eviction", "--prefill-chunk", "256")
        self.assertEqual(code, 0)
        self.assertEqual([r["event"] for r in rows], ["baseline", "sample", "sample", "summary"])
        self.assertEqual((b.checks, b.flushes), (4, 2))
        summary = rows[-1]
        counts = summary["counters"]
        self.assertEqual((counts["requests"], counts["hits"], counts["evictions"]), (12, 6, 4))
        self.assertEqual(counts["saved_tokens"], 3 * (1024 + 1279))
        self.assertEqual(summary["flushed"]["free_blocks"], 8)
        self.assertEqual(summary["max_relative_error"], 0.0)
        self.assertEqual(summary["prefix_hit_rate"], 0.5)
        self.assertGreaterEqual(summary["p99_ms"], summary["p50_ms"])
        self.assertGreater(summary["requests_per_s"], 0)
        self.assertEqual(summary["phases"]["repeat"]["paths"], {"packed": 6})

    def test_timed_uncached_control(self):
        code, rows = drive(Batcher(cached=False), "--seconds", "0.000000001", "--clients", "3")
        self.assertEqual(code, 0)
        self.assertEqual(rows[-1]["counters"]["requests"], 6)
        self.assertEqual(rows[-1]["counters"]["saved_tokens"], 0)

    def test_growth_and_missing_eviction_fail(self):
        b = Batcher()

        def flush():
            b.flush()
            b.memory["allocated_bytes"] += 2 ** 20

        b.engine.flush_caches = flush
        status, rows = drive(b, "--rounds", "1", "--prefix-tree", "--require-eviction", "--max-growth-mib", "0")
        self.assertEqual(status, 1)
        self.assertEqual(rows[-1]["growth"]["allocated_bytes"], 2 ** 20)
        self.assertEqual(len(rows[-1]["errors"]), 2)

    def test_detection(self):
        b = Batcher()
        b.memory["id_manager"]["active_leases"] += 1
        with self.assertRaisesRegex(RuntimeError, "leases"):
            soak.sample(b, b.sync)
        b.memory["id_manager"]["active_leases"] -= 1
        b.memory["id_manager"]["pending_leases"] = 1
        with self.assertRaisesRegex(RuntimeError, "leases"):
            soak.sample(b, b.sync)
        b.memory["id_manager"]["pending_leases"] = 0
        b.memory["id_manager"]["total_bytes"] = 1024
        with self.assertRaisesRegex(RuntimeError, "budget"):
            soak.sample(b, b.sync)
        b.memory["id_manager"]["total_bytes"] = 8192
        b.pool["active_blocks"] = 1
        with self.assertRaisesRegex(RuntimeError, "active blocks"):
            soak.sample(b, b.sync)
        for bad in ([], [float("nan")], [float("inf")], [1, 2]):
            with self.assertRaises(ValueError):
                soak.relative_error([1], bad)
        self.assertEqual(soak.relative_error([3, 4], [3, 5]), 0.2)

    def test_runtime_failures_and_unexpected_graphs(self):
        b = Batcher()
        b.memory["layer_workspace"]["missed_leases"] = 1
        with self.assertRaisesRegex(RuntimeError, "missed lease"):
            soak.sample(b, b.sync)
        b.memory["layer_workspace"]["missed_leases"] = 0
        b.admission["runtime_capacity_errors"] = 1
        with self.assertRaisesRegex(RuntimeError, "execution errors"):
            soak.sample(b, b.sync)
        b.admission["runtime_capacity_errors"] = 0
        b.graphs["count"] = 1
        code, rows = drive(b, "--no-cuda-graphs", "--rounds", "1")
        self.assertEqual(code, 1)
        self.assertIn("unexpected CUDA Graph capture or replay", rows[-1]["errors"])
        # An existing graph alone does not prove replay during the measured bursts.
        code, rows = drive(b, "--require-graph", "--rounds", "1")
        self.assertEqual(code, 1)
        self.assertIn("no CUDA Graph replay observed", rows[-1]["errors"])

    def test_performance_limits(self):
        from unittest.mock import patch

        # The burst starts at t, the request is sent at t+1 and finishes at t+2.
        with patch.object(soak, "perf_counter", side_effect=map(float, range(100))):
            code, rows = drive(Batcher(), "--clients", "1", "--rounds", "1",
                               "--max-p99-ms", "999", "--min-requests-per-s", "1")
        result = rows[-1]
        self.assertEqual(code, 1)
        self.assertEqual(result["p99_ms"], 1000)
        self.assertEqual(result["requests_per_s"], 0.5)
        self.assertEqual(result["errors"], ["P99 latency exceeds threshold", "throughput below threshold"])

    def test_latency_ranks_and_options(self):
        timing = soak.Timing()
        timing.latencies.update(range(1, 101))
        timing.seconds = 1
        self.assertEqual(timing.report()["p50_ms"], 0.5)
        self.assertEqual(timing.report()["p99_ms"], 0.99)
        for flags in (["--seconds", "0"], ["--clients", "0"], ["--prefill-chunk", "1"],
                      ["--tp", "0"], ["--require-graph", "--no-cuda-graphs"], ["--max-p99-ms", "nan"],
                      ["--require-eviction"], ["--rounds", "1", "--seconds", "1"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                soak.parse_args(["--model", "mock", *flags])


if __name__ == "__main__":
    unittest.main()
