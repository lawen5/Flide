"""Measure cold and repeated System One requests against a dedicated FLIDE_MEMORY_PROFILE=1 server."""
import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    try:
        with urlopen(Request(url, data, {"Content-Type": "application/json"}), timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{exc.code}: {exc.read().decode()}") from exc


def measure(url, words, clients, repeats):
    def stats():
        sample = request(url + "/stats?memory_details=true")
        if "replicas" in sample or "copy_bytes" not in sample["memory"]:
            raise ValueError("Use one Qwen3.5 replica with FLIDE_MEMORY_PROFILE=1")
        return sample

    before = stats()
    tag = f"{uuid.uuid4().int:039d}"
    barrier = Barrier(clients)

    def send(i):
        body = {"state": f"#{tag}-{i}\n" + " blue" * words,
                "questions": {"color": {"type": "choice", "instructions": "Which color is repeated?",
                               "criteria": {"A": "blue", "B": "red"}}}}
        barrier.wait(timeout=30)
        start = time.perf_counter()
        try:
            result = request(url + "/v1/systemone", body)
        except (OSError, RuntimeError) as exc:
            return {"error": str(exc)}
        return {"ms": round(1000 * (time.perf_counter() - start), 2), "usage": result.get("usage")}

    with ThreadPoolExecutor(max_workers=clients) as pool:
        for step in range(repeats + 1):
            requests = list(pool.map(send, range(clients)))
            after = stats()
            memory = after["memory"]
            prev = before["memory"]
            delta = {k: v - prev["copy_bytes"][k] for k, v in memory["copy_bytes"].items()}
            for key in ("oom_count", "allocation_retries", "allocated_bytes", "reserved_bytes"):
                if key in memory:
                    delta[key] = memory[key] - prev[key]
            for key in ("kv_bytes", "gdn_bytes", "conv_bytes"):
                delta[key] = memory["decoder"]["totals"][key] - prev["decoder"]["totals"][key]
            delta["rounds"] = after["rounds"] - before["rounds"]
            for key in ("hits", "misses", "evictions"):
                if after.get("sessions"):
                    delta[key] = after["sessions"][key] - before["sessions"][key]
            yield dict(words=words, clients=clients, step=step, requests=requests, delta=delta, stats=after)
            before = after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--words", nargs="+", type=int, default=[256, 1024, 4096])
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if min(*args.words, *args.clients, args.repeats) < 1:
        parser.error("words, clients and repeats must be positive")
    for words in args.words:
        for clients in args.clients:
            for row in measure(args.url.rstrip("/"), words, clients, args.repeats):
                print(json.dumps(row), flush=True)
                if any("error" in item for item in row["requests"]):
                    raise SystemExit("Request failed. See JSONL for details and allocator counters.")


if __name__ == "__main__":
    main()
