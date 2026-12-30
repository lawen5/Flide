"""Read-only allocator and graph diagnostics. Never synchronize, collect, or empty caches."""
from __future__ import annotations

import time
from collections import Counter


def diagnostics(engine, *, memory_details: bool = False) -> dict:
    import torch

    backbone = engine.backbone
    # Calling request_graphs() here could lazily allocate a manager and its buffers.
    # The engine records the already-created manager during initialization instead.
    graphs = getattr(engine, "_diagnostic_graphs", None)
    captured = getattr(graphs, "graphs", {}) if graphs is not None else {}
    shapes = tuple(captured)
    pool = getattr(graphs, "pool", None)
    graph_stats = {
        "count": len(shapes),
        "by_kind": dict(Counter(str(s[0]) if isinstance(s, tuple) else "other" for s in shapes)),
        "failed_count": len(getattr(graphs, "failed", ())),
        "pool_id": list(pool) if pool is not None else None,
    }
    if memory_details:
        graph_stats["shapes"] = [list(s) if isinstance(s, tuple) else str(s) for s in shapes]
    # Plugins may use device names that PyTorch does not recognize.
    name = str(backbone.device)
    memory = {"device": name, "sampled_at": time.time(), "available": False}
    result = {"memory": memory, "cuda_graphs": graph_stats}
    for kind in ("hit", "option"):
        runner = getattr(engine, kind + "_graphs", None)
        if runner is None:
            continue
        graph_stats[kind + "_graphs"] = len(runner.graphs)
        graph_stats[kind + "_replays"] = runner.replays
        for field in ("budget_bytes", "used_bytes", "peak_capture_bytes", "budget_skips", "capture_failures"):
            if hasattr(runner, field):
                graph_stats[kind + "_graph_" + field] = getattr(runner, field)
        if hasattr(runner, "used_bytes") and hasattr(runner, "budget_bytes"):
            graph_stats[kind + "_graph_budget_delta_bytes"] = runner.used_bytes - runner.budget_bytes
    workspace = getattr(backbone, "layer_workspace", None)
    if workspace is not None:
        memory["layer_workspace"] = workspace.stats()
    store = getattr(getattr(engine, "sessions", None), "store", None)
    if store is not None and hasattr(store, "stats"):
        memory["kv_store"] = store.stats()
    state_pool = getattr(engine, "state_pool", None) or getattr(engine, "runtime_pool", None)
    if state_pool is not None:
        memory["state_pool"] = state_pool.stats()
    if getattr(engine, "pool_profile", None) is not None:
        memory["pool_profile"] = dict(engine.pool_profile)
    manager = getattr(engine, "memory_manager", None)
    if manager is not None:
        memory["id_manager"] = manager.stats()
    bb = getattr(backbone, "_local", backbone)
    profile = getattr(bb, "memory_profile", None)
    if profile is not None:
        memory.update(profile.stats())
    if memory_details and hasattr(bb, "memory_profile"):
        from .memory_profile import decoder_memory

        memory["decoder"] = decoder_memory(engine, bb)
    if name.split(":", 1)[0] != "cuda" or not torch.cuda.is_initialized():
        return result
    device = torch.device(name)
    index = device.index if device.index is not None else torch.cuda.current_device()
    stats = torch.cuda.memory_stats(index)
    free, total = torch.cuda.mem_get_info(index)
    allocated = stats.get("allocated_bytes.all.current", 0)
    reserved = stats.get("reserved_bytes.all.current", 0)
    memory.update(
        available=True, allocated_bytes=allocated, reserved_bytes=reserved,
        reserved_unallocated_bytes=reserved - allocated,
        active_bytes=stats.get("active_bytes.all.current", 0),
        inactive_split_ratio=stats.get("inactive_split_bytes.all.current", 0) / reserved if reserved else 0.0,
        inactive_split_bytes=stats.get("inactive_split_bytes.all.current", 0),
        peak_allocated_bytes=stats.get("allocated_bytes.all.peak", 0),
        peak_reserved_bytes=stats.get("reserved_bytes.all.peak", 0),
        allocation_retries=stats.get("num_alloc_retries", 0),
        oom_count=stats.get("num_ooms", 0),
        device_free_bytes=free, device_total_bytes=total, device_used_bytes=total - free,
        allocator_backend=torch.cuda.get_allocator_backend(),
        allocator_limit_bytes=int(total * torch.cuda.get_per_process_memory_fraction(index)),
    )
    if memory_details and pool is not None:
        # Pool-filtered, trace-free snapshots are supported by recent PyTorch. Older
        # releases can still filter their public full snapshot by segment_pool_id.
        try:
            segments = torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False)
        except TypeError:
            segments = torch.cuda.memory_snapshot()
        segments = [s for s in segments if s["device"] == index
                    and tuple(s.get("segment_pool_id", ())) == tuple(pool)]
        pool_reserved = sum(s["total_size"] for s in segments)
        pool_allocated = sum(s["allocated_size"] for s in segments)
        pool_active = sum(s["active_size"] for s in segments)
        graph_stats["pool_memory"] = {
            "source": "allocator_snapshot", "segments": len(segments),
            "reserved_bytes": pool_reserved, "allocated_bytes": pool_allocated,
            "active_bytes": pool_active, "inactive_bytes": pool_reserved - pool_active,
        }
    return result
