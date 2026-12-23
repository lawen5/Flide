"""Read-only snapshots. A physical ID contributes to exactly one state."""
from collections import Counter

from .allocator import ResourceState
from .lease import ResourceIDs


def snapshot(manager):
    pools = {}
    for name, pool in zip(ResourceIDs._fields, manager._pools):
        counts = Counter(r.state for r in pool.resources.values())
        counts[ResourceState.FREE] = pool.free
        pending = counts[ResourceState.RETIRING]
        refs = {attr: sum(getattr(r, attr) for r in pool.resources.values())
                for attr in ("active", "cached", "pending")}
        pools[name] = dict(capacity=pool.spec.capacity, unit_bytes=pool.spec.unit_bytes,
                           free=pool.free, in_use=len(pool.resources) - pending, pending=pending,
                           states={state.value: counts[state] for state in ResourceState},
                           references=sum(refs.values()), active_refs=refs["active"],
                           cache_refs=refs["cached"], pending_refs=refs["pending"])
    return dict(total_bytes=manager.budget.total_bytes, planned_bytes=manager.budget.planned_bytes,
                unassigned_bytes=manager.budget.total_bytes - manager.budget.planned_bytes,
                active_leases=len(manager._live), pending_leases=len(manager._pending),
                cache_entries=len(manager._cache), pending_publications=len(manager._publishing),
                prefix_policy=type(manager._policy).__name__,
                pools=pools, **manager._counters)
