"""P1.1 write authority, copy reservations and Prefix Tree ownership."""
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from flide.runtime.engine import Engine
from flide.runtime.memory import Demand, HybridMemoryManager, MemoryBudget, PoolSpec, ResourceIDs, ResourceState
from flide.runtime.radix_arena import RadixKVArena


def budget(kv=3):
    return MemoryBudget(4096, PoolSpec(kv, 64), PoolSpec(2, 128), PoolSpec(1, 256))


class Event:
    ready = False

    def query(self):
        return self.ready


def test_seal_exact_selection_and_no_privilege_recovery():
    m = HybridMemoryManager(budget())
    a = m.reserve(Demand(2, 1, 1))
    selected = ResourceIDs((2,), (0,))
    with a.write() as ids:
        assert ids == a.ids
    with a.share(kv_pages=[2]) as reader:
        assert reader.ids == selected and reader.read_only
        assert not a.read_only
        assert not a.is_writable("kv_pages", 2)
        assert not a.is_writable("state_slots", 0)
        with pytest.raises(PermissionError), reader.write():
            pass
        with pytest.raises(ValueError), a.write(ResourceIDs((3,))):
            pass
        with a.write(ResourceIDs((1,), (), (0,))) as writable:
            assert writable.kv_pages == (1,)
    assert m.state("kv_pages", 2) == ResourceState.SEALED
    with pytest.raises(PermissionError), a.write(selected):
        pass
    a.release()
    with m.reserve(Demand(3)) as next_owner:
        assert next_owner.is_writable("kv_pages", 2)
        assert not a.is_writable("kv_pages", 2)
        with pytest.raises(ValueError), a.write(selected):
            pass
    m.check_invariants()


def test_idle_hit_uses_same_ids_and_pending_delays_reallocation():
    m = HybridMemoryManager(budget(1))
    with m.reserve(Demand(1)) as owner:
        assert m.publish("a", owner)
        assert owner.read_only
        with pytest.raises(PermissionError), owner.write():
            pass
    assert m.state("kv_pages", 1) == ResourceState.CACHED_IDLE
    p = m.stats()["pools"]["kv_pages"]
    assert (p["cache_refs"], p["active_refs"], p["pending_refs"]) == (1, 0, 0)
    reader = m.lookup("a")
    assert reader.ids.kv_pages == (1,)
    assert m.state("kv_pages", 1) == ResourceState.SEALED
    assert m.discard("a")
    assert reader.read_only
    event = Event()
    reader.release(event=event)
    assert m.state("kv_pages", 1) == ResourceState.RETIRING
    assert m.reserve(Demand(1)) is None
    event.ready = True
    assert m.collect() == 1
    assert m.state("kv_pages", 1) == ResourceState.FREE
    m.check_invariants()


def test_cow_reserves_private_destination_and_pins_source_through_cancel():
    m = HybridMemoryManager(budget(2))
    a = m.reserve(Demand(2, 1))
    assert m.reserve_cow(a) is None
    assert a.is_writable("state_slots", 0)
    with pytest.raises(InterruptedError):
        with m.reserve_cow(a, kv_pages=[]) as copy:
            assert copy.source.read_only
            assert not a.is_writable("state_slots", 0)
            assert a.is_writable("kv_pages", 1)
            a.release()
            assert m.reserve(Demand(state_slots=1)) is None
            with copy.destination.write() as dst:
                assert dst.state_slots == (1,) and copy.source.ids.state_slots == (0,)
            raise InterruptedError
    m.check_invariants()
    assert m.stats()["active_leases"] == 0


def test_concurrent_share_publish_and_release_cannot_race_submission():
    m = HybridMemoryManager(budget())
    owner = m.reserve(Demand(1))
    entered = threading.Event()
    finish = threading.Event()

    def writer():
        with owner.write():
            entered.set()
            assert finish.wait(5)

    with ThreadPoolExecutor(2) as pool:
        job = pool.submit(writer)
        try:
            assert entered.wait(5)
            for op in (owner.share, owner.release, lambda: m.publish("a", owner), lambda: m.reserve_cow(owner)):
                with pytest.raises(RuntimeError, match="in progress"):
                    op()
            with pytest.raises(RuntimeError), owner.write():
                pass
        finally:
            finish.set()
        job.result()
        with owner.share():
            with pytest.raises(PermissionError):
                pool.submit(writer).result()
    owner.release()
    m.check_invariants()


def radix(kv):
    tree = RadixKVArena(4096, page_bytes=64)
    engine = Engine.__new__(Engine)
    engine.backbone = SimpleNamespace(device="cpu")
    engine.sessions = tree
    m = engine.init_memory_manager(budget(kv))
    assert m.stats()["prefix_policy"] == "RadixPrefixPolicy"
    return tree, m


def test_radix_policy_respects_promotions_pins_and_failed_transaction(monkeypatch):
    tree, m = radix(3)
    a, b, c = [tree.insert_prefix([i] * 64) for i in range(3)]
    for node in (a, b, c):
        with m.reserve(Demand(1)) as lease:
            m.publish(node, lease)
    # Promote the oldest via a real token hit; pin the second. Only C can be evicted first.
    h = tree.match_and_pin([0] * 65)
    tree.unpin_on_event(h)
    pin = tree.match_and_pin([1] * 65)
    assert m.reserve(Demand(3)) is None
    with monkeypatch.context() as patch:
        def fail(ids):
            raise MemoryError
        patch.setattr(m._pools[2], "claim", fail)
        with pytest.raises(MemoryError):
            m.reserve(Demand(1))
    assert m.stats()["pools"]["kv_pages"]["states"]["cached_idle"] == 3
    with m.reserve(Demand(1)) as fresh:
        assert fresh.ids.kv_pages == (3,)
        assert m.lookup(c) is None
        with m.lookup(a) as reader:
            assert reader.read_only
        depth, reader = tree.lookup_ids(pin)
        assert depth == 64 and reader.ids.kv_pages == (2,)
        reader.release()
    tree.unpin_on_event(pin)
    tree.clear()
    assert m.stats()["cache_entries"] == 0
    assert m.stats()["pools"]["kv_pages"]["free"] == 3
    m.check_invariants()


def test_tree_eviction_invalidates_binding_without_revoking_live_reader():
    tree, m = radix(1)
    node = tree.insert_prefix([1] * 64)
    with m.reserve(Demand(1)) as owner:
        m.publish(node, owner)
    reader = m.lookup(node)
    assert tree._evict_one_leaf()
    assert m.lookup(node) is None and m.reserve(Demand(1)) is None
    assert reader.read_only
    reader.release()
    with m.reserve(Demand(1)) as other:
        with pytest.raises(ValueError):
            m.publish(node, other)
        assert not other.read_only
    m.check_invariants()


def test_partial_edge_never_exposes_unmatched_tail_or_stale_node_after_split():
    tree, m = radix(2)
    leaf = tree.insert_prefix([1] * 128)
    with m.reserve(Demand(2)) as lease:
        m.publish(leaf, lease)
    partial = tree.match_and_pin([1] * 64 + [2])
    assert tree.lookup_ids(partial) is None
    tree.insert_prefix([1] * 64 + [2] * 64)
    tree.unpin_on_event(partial)
    full = tree.match_and_pin([1] * 129)
    depth, reader = tree.lookup_ids(full)
    assert depth == 128 and reader.ids.kv_pages == (1, 2)
    tree.unpin_on_event(full)
    tree.clear()
    assert m.lookup(leaf) is None and reader.read_only
    reader.release()
    m.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_cow_values_isolated_and_event_retirement():
    m = HybridMemoryManager(budget(), device="cuda")
    slots = torch.zeros((2, 8), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with m.reserve(Demand(state_slots=1)) as owner:
            with owner.write() as ids:
                slots[ids.state_slots[0]].fill_(5)
            with m.reserve_cow(owner) as copy:
                src = copy.source.ids.state_slots[0]
                with copy.destination.write() as dst:
                    slots[dst.state_slots[0]].copy_(slots[src]).add_(1)
            with pytest.raises(PermissionError), owner.write():
                pass
    stream.synchronize()
    assert slots[:, 0].tolist() == [5, 6]
    assert m.collect() == 3
    m.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_guarded_cuda_writer_orders_cross_stream_read_and_release():
    m = HybridMemoryManager(budget(1), device="cuda")
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    page = torch.zeros((2, 16), device="cuda")
    producer.wait_stream(torch.cuda.current_stream())
    owner = m.reserve(Demand(1))
    with torch.cuda.stream(producer):
        with owner.write() as ids:
            torch.cuda._sleep(30_000_000)
            page[ids.kv_pages[0]].fill_(42)
        reader = owner.share()
    with torch.cuda.stream(consumer):
        result = page[reader.ids.kv_pages[0]].clone()
        owner.release()
        reader.release()
    consumer.synchronize()
    assert result.tolist() == [42] * 16
    m.collect()
    assert m.state("kv_pages", 1) == ResourceState.FREE
    m.check_invariants()


def test_pending_publication_is_not_idle_or_reclaimable():
    m = HybridMemoryManager(budget(1))
    fence = Event()
    with m.reserve(Demand(1)) as owner:
        assert m.publish("unready", owner, event=fence)
    assert m.state("kv_pages", 1) == ResourceState.SEALED
    assert m.lookup("unready") is None
    assert m.reserve(Demand(1)) is None
    m.check_invariants()
    fence.ready = True
    m.collect()
    assert m.state("kv_pages", 1) == ResourceState.CACHED_IDLE
    with m.lookup("unready") as reader:
        assert reader.ids.kv_pages == (1,)
    assert m.discard("unready")
    m.check_invariants()
