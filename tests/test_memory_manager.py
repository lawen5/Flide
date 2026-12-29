"""ID ownership, admission and delayed retirement without model kernels."""
import asyncio
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.qwen35.memory_spec import memory_spec

from flide.runtime.diagnostics import diagnostics
from flide.runtime.engine import Engine
from flide.runtime.memory import Demand, HybridMemoryManager, Lease, MemoryBudget, PoolSpec, ResourceIDs


def manager(kv=4, states=2, workspace=2, device="cpu"):
    return HybridMemoryManager(MemoryBudget(4096, PoolSpec(kv, 64), PoolSpec(states, 128),
                                            PoolSpec(workspace, 256)), device=device)


def check(m, *, empty=False):
    m.check_invariants()
    stats = m.stats()
    for p in stats["pools"].values():
        assert p["capacity"] == p["in_use"] + p["pending"] + p["free"]
        if empty:
            assert p["capacity"] == p["free"]
            assert p["references"] == 0
    if empty:
        assert stats["active_leases"] == stats["pending_leases"] == stats["cache_entries"] == 0


class Event:
    ready = False

    def query(self):
        return self.ready


def test_qwen35_plan_matches_knowline_p0_and_includes_dump_page():
    linear = SimpleNamespace(num_v_heads=16, head_k_dim=128, head_v_dim=128, key_dim=2048,
                             value_dim=2048, conv1d=SimpleNamespace(weight=torch.empty(1, 4)))
    bb = SimpleNamespace(layers=[SimpleNamespace(linear_attn=linear, self_attn=SimpleNamespace(head_dim=256))] * 24,
                         layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6,
                         _w=[{"heads": (8, 2)}] * 24, dtype=torch.bfloat16, device="cpu")
    slot = 18874368 + 884736
    page = 64 * 12288
    assert memory_spec(bb).row_bytes == 12288
    from flide.runtime.memory.block_pool import BlockPool
    plan = BlockPool.plan(memory_spec(bb, "fp32"), 10 << 30, 1024)
    assert plan.planned_bytes <= 10 << 30
    assert plan.state_slots.unit_bytes == 90 * 12288
    assert BlockPool.plan(memory_spec(bb, "fp32"), (18 + 12) * 90 * 12288 - 1, 1024) is None
    assert BlockPool.plan(memory_spec(bb, "fp32"), (18 + 12) * 90 * 12288, 1024) is not None
    assert BlockPool.plan(memory_spec(bb, "bf16"), 10 << 30, 1024).state_slots.unit_bytes < plan.state_slots.unit_bytes
    total = 2 * slot + 6 * page + 512 + 17
    bb.memory_spec = lambda: memory_spec(bb)
    budget = MemoryBudget.for_qwen35(bb, total, state_slots=2, workspace_blocks=2, block_bytes=256)
    assert budget.pools == (PoolSpec(5, page), PoolSpec(2, slot), PoolSpec(2, 256))
    engine = Engine.__new__(Engine)
    engine.backbone = bb
    assert "id_manager" not in diagnostics(engine)["memory"]
    m = engine.init_memory_manager(budget)
    with pytest.raises(RuntimeError):
        engine.init_memory_manager(budget)
    stats = json.loads(json.dumps(diagnostics(engine)))["memory"]["id_manager"]
    assert stats["unassigned_bytes"] == 17
    assert stats == m.stats()
    with pytest.raises(ValueError):
        MemoryBudget(budget.planned_bytes - 1, *budget.pools)


@pytest.mark.parametrize("n", [-1, True, 1.5, 2**31])
def test_invalid_counts(n):
    with pytest.raises(ValueError):
        Demand(state_slots=n)
    with pytest.raises(ValueError):
        PoolSpec(n, 1)
    with pytest.raises(ValueError):
        PoolSpec(1, 0)


def test_batch_exhaustion_and_stale_handles():
    m = manager()
    assert m.reserve_batch([]) == ()
    assert m.reserve_batch([Demand(2, 1, 2), Demand(1, 1, 1)]) is None
    check(m, empty=True)
    a, b = m.reserve_batch([Demand(3, 1, 1), Demand(1, 1, 1)])
    assert a.ids == ResourceIDs((1, 2, 3), (0,), (0,))
    assert b.ids == ResourceIDs((4,), (1,), (1,))
    assert m.reserve(Demand(1)) is None
    assert b.release()
    c = m.reserve(Demand(1, 1, 1))
    assert c.ids == ResourceIDs((4,), (1,), (1,))
    assert not b.release() and not Lease(m).release()
    with pytest.raises(ValueError):
        b.share()
    with pytest.raises(ValueError):
        m.publish("stale", b)
    with pytest.raises(ValueError):
        manager().share(c)
    a.release()
    c.release()
    check(m, empty=True)


def test_reader_keeps_selected_ids_and_never_scratch():
    m = manager()
    with m.reserve(Demand(4, 2, 2)) as a:
        for bad in ([1, 1], [0], [True], [5]):
            with pytest.raises(ValueError):
                a.share(kv_pages=bad)
        r = a.share(kv_pages=[4, 2], state_slots=[0])
    assert r.ids == ResourceIDs((4, 2), (0,), ()) and r.read_only
    with m.reserve(Demand(2, 1, 2)) as b:
        assert set(b.ids.kv_pages) == {1, 3}
        assert b.ids.state_slots == (1,)
        assert m.reserve(Demand(1)) is None
    r.release()
    check(m, empty=True)


def test_independent_events_for_shared_ids_and_out_of_order_completion():
    m = manager(1)
    a = m.reserve(Demand(1, 1))
    b = a.share()
    slow, fast = Event(), Event()
    a.release(event=slow)
    b.release(event=fast)
    assert m.stats()["pools"]["kv_pages"]["pending"] == 1
    fast.ready = True
    assert m.collect() == 1
    assert m.reserve(Demand(1)) is None
    check(m)
    slow.ready = True
    with m.reserve(Demand(1)) as c:
        assert c.ids.kv_pages == (1,)
    check(m, empty=True)


def test_admission_retires_later_stream_without_waiting_on_first():
    from flide.runtime.memory.admission import wait_for_capacity

    m = manager(states=3)
    slow, fast = Event(), Event()  # neither has a synchronize() method
    first = m.reserve(Demand(state_slots=2))
    second = m.reserve(Demand(state_slots=1))
    slot = second.ids.state_slots
    first.release(event=slow)
    second.release(event=fast)
    assert m.busy_count() == 3
    fast.ready = True
    assert wait_for_capacity(m)
    assert not slow.ready and m.busy_count() == 2
    with m.reserve(Demand(state_slots=1)) as reused:
        assert reused.ids.state_slots == slot
        assert m.busy_count() == 3
    assert m.busy_count() == 2
    slow.ready = True
    assert m.collect() == 1 and not m.busy_count()
    check(m, empty=True)


def test_shared_block_range_validates_ownership_and_retirement():
    m = manager(states=5)
    src = m.reserve(Demand(state_slots=3))
    dst = m.reserve(Demand(state_slots=2))
    shared = src.ids.state_slots[1:]
    original = dst.ids
    with pytest.raises(ValueError):
        m.share_into(dst, src, 1, shared[::-1])
    assert dst.ids == original
    m.share_into(dst, src, 1, shared)
    with pytest.raises(ValueError):
        m.share_into(dst, src, 1, shared)
    assert m.busy_count() == 5 and not dst.is_writable("state_slots", shared[0])
    event = Event()
    src.release(event=event)
    assert m.busy_count() == 5
    event.ready = True
    m.collect()
    assert m.busy_count() == 4
    dst.release()
    check(m, empty=True)


def test_event_query_failure_does_not_drop_references():
    m = manager()
    first, second = Event(), Event()
    second.query = lambda: 1 / 0
    for event in (first, second):
        m.reserve(Demand(1)).release(event=event)
    first.ready = True
    with pytest.raises(ZeroDivisionError):
        m.collect()
    check(m)
    assert m.stats()["pending_leases"] == 2
    second.query = lambda: True
    assert m.collect() == 2
    check(m, empty=True)


def test_publication_fence_and_discard_during_write():
    m = manager(1)
    event = Event()
    with m.reserve(Demand(1)) as a:
        assert m.publish("a", a, event=event)
        assert not m.publish("a", a)
    assert m.lookup("a") is None
    assert m.reserve(Demand(1)) is None
    assert m.discard("a")
    assert not m.discard("a")
    assert m.reserve(Demand(1)) is None
    event.ready = True
    assert m.collect() == 1
    check(m, empty=True)


def test_lru_skips_pinned_and_rolls_back_on_injected_exception(monkeypatch):
    m = manager(3, 3)
    for key in "abc":
        with m.reserve(Demand(1, 1)) as a:
            m.publish(key, a)
    with m.lookup("a"):
        pass
    with m.lookup("b") as pinned:
        assert pinned.ids.kv_pages == (2,)
        assert m.reserve(Demand(3, 3)) is None
        assert m.stats()["evictions"] == 0
        with monkeypatch.context() as patch:
            claim = m._pools[2].claim

            def fail(ids):
                claim(ids)
                raise MemoryError

            patch.setattr(m._pools[2], "claim", fail)
            with pytest.raises(MemoryError):
                m.reserve(Demand(2, 2, 1))
        check(m)
        assert m.stats()["cache_entries"] == 3 and m.stats()["rollbacks"] == 1
        with m.reserve(Demand(1, 1)) as new:
            assert new.ids.kv_pages == (3,)
            assert m.lookup("c") is None
        assert m.stats()["evictions"] == 1
        assert m.discard("a") and m.discard("b")
    check(m, empty=True)


def test_shared_cache_pages_do_not_count_twice():
    m = manager(2)
    with m.reserve(Demand(2)) as a:
        m.publish("ab", a)
        with a.share(kv_pages=[1]) as first:
            m.publish("a", first)
    with m.reserve(Demand(2)):
        assert m.stats()["evictions"] == 2
    check(m, empty=True)


def test_cancellation_and_exception_cleanup():
    m = manager()
    with pytest.raises(RuntimeError):
        with m.reserve(Demand(4, 2, 2)):
            raise RuntimeError
    check(m, empty=True)

    async def run():
        with m.batch([Demand(2, 1, 1)] * 2):
            asyncio.current_task().cancel()
            await asyncio.sleep(0)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())
    check(m, empty=True)


def test_concurrent_owners_and_duplicate_release():
    m = manager(8, 4, 4)
    lock = threading.Lock()
    active = [set(), set(), set()]
    barrier = threading.Barrier(8)

    def worker(seed):
        rng = random.Random(seed)
        barrier.wait(timeout=10)
        for _ in range(300):
            with m.batch([Demand(rng.randint(1, 3), 1, 1)]) as batch:
                if batch is None:
                    continue
                lease, = batch
                with lock:
                    for used, ids in zip(active, lease.ids):
                        assert used.isdisjoint(ids)
                        used.update(ids)
                with lease.share():
                    check(m)
                with lock:
                    for used, ids in zip(active, lease.ids):
                        used.difference_update(ids)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, range(8)))
        lease = m.reserve(Demand(1))
        assert sum(pool.map(lambda _: lease.release(), range(100))) == 1
    check(m, empty=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_current_stream_retirement():
    m = manager(1, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with m.reserve(Demand(1, 1, 1)):
            torch.cuda._sleep(50_000_000)
    assert m.stats()["pending_leases"] == 1
    assert m.reserve(Demand(1)) is None
    stream.synchronize()
    assert m.collect() == 1
    check(m, empty=True)


def test_mixed_lifetimes_under_pressure():
    rng = random.Random(35)
    m = manager(12, 5, 3)
    live, events = [], []
    for _ in range(3000):
        key = rng.randrange(15)
        op = rng.randrange(9)
        if op < 2:
            lease = m.reserve(Demand(rng.randrange(1, 5), rng.randrange(2), rng.randrange(2)))
            if lease:
                live.append(lease)
        elif op == 2 and live:
            m.publish(key, rng.choice(live))
        elif op == 3:
            lease = m.lookup(key)
            if lease:
                live.append(lease)
        elif op == 4:
            m.discard(key)
        elif op == 5 and events:
            events.pop(rng.randrange(len(events))).ready = True
            m.collect()
        elif live:
            lease = live.pop(rng.randrange(len(live)))
            if op == 6:
                events.append(Event())
                lease.release(event=events[-1])
            else:
                lease.release()
        check(m)
    for lease in live:
        lease.release()
    for event in events:
        event.ready = True
    for key in range(15):
        m.discard(key)
    m.collect()
    assert m.stats()["evictions"] > 0 and m.stats()["rejected"] > 0
    check(m, empty=True)
