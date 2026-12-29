"""CPU checks for compressed edges, row ownership and the last child of a fork."""
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flide.backbones.pack import Job, pack
from flide.formats.base import Plan, Read
from flide.runtime.engine import Engine
from flide.runtime.memory import AttentionSpec, HybridMemoryManager, MemorySpec, RecurrentSpec
from flide.runtime.memory.block_pool import BlockPool
from flide.runtime.memory.tp import ShardBatch
from flide.runtime.radix_arena import RadixKVArena, hash_blocks
from flide.states import Entry, KVArena


def _hybrid():
    spec = MemorySpec(torch.float16, (AttentionSpec(0, (1, 8)),),
                      (RecurrentSpec(1, (1, 8, 8), (4, 8)),))
    cache = RadixKVArena(1 << 16, min_tokens=64, final_only=True, record_steps=True)
    manager = cache.init_memory_manager(BlockPool.plan(spec, cache.budget, 64))
    return BlockPool(spec, manager, cache)


def _save_state(pool, tokens):
    n = len(tokens)
    with ExitStack() as stack:
        with pool.prepare([(0, n)], {}, stack) as io:
            state = io.marks[0, n][0]
        pool.cache.insert(Entry(tokens, {n: state}, {}))


def test_eviction_prunes_empty_ancestors_and_recycles_logical_pages():
    pool = _hybrid()
    cache = pool.cache
    for i in range(16):
        common = [i] * 64
        for a, b in [(2, 3), (1, 4), (1, 5)]:
            _save_state(pool, common + [a] * 64 + [b] * 64)
        assert cache.match(common) == (None, 0)  # GDN requires a real checkpoint.
        assert cache.match(common + [1] * 64 + [5] * 64)[1] == 192
        assert cache.stats()["nodes"] == 5
        for _ in range(3):
            assert cache.evict_state()
        assert not cache.evict_state()
        assert not cache.root.children and not cache._probation and not cache._protected
        assert cache._protected_bytes == cache.used == 0
        assert cache.evictions == (i + 1) * 3
        assert sorted(cache.free_pages) == list(range(1, 7))
        assert cache._next_logical_page == 7
        assert pool.stats()["free_blocks"] == pool.blocks
        pool.manager.check_invariants()
    assert sorted(op for op in cache._step_ops if op > 0) == sorted(-op for op in cache._step_ops if op < 0)


def test_pinned_empty_fork_waits_for_event_and_compatibility_pin():
    pool = _hybrid()
    cache = pool.cache
    for tail in (2, 3):
        _save_state(pool, [1] * 64 + [tail] * 64)
    pin = cache.match_and_pin([1] * 64)
    node = pin.deepest_node
    node.compat_entry_ids.add(42)
    cache.pinned.add(42)
    done = False
    cache.unpin_on_event(pin, lambda: done)
    assert cache.evict_state() and cache.evict_state()
    assert node.pin_count == 1 and node.is_leaf
    assert cache.reap_events() == 0
    done = True
    assert cache.reap_events() == 1
    assert cache.stats()["nodes"] == 1 and not node.pin_count
    cache.unpin()
    assert not cache.root.children and not cache._pending_prunes
    assert sorted(cache.free_pages) == [1, 2, 3]


def _grouped(rows=4096, *, window=None, minimum=64):
    layers = {0: ("full", (1,), (1,))}
    if window is not None:
        layers[1] = ("sliding", (1,), (1,))
    cache = RadixKVArena(0, min_tokens=minimum, final_only=True)
    shares = {k: 1 / len(layers) for k, _, _ in layers.values()}
    cache.attach(KVArena(layers, rows * 8 * len(layers), "cpu", torch.float32, shares))
    return cache


def _save_rows(cache, tokens, window=None):
    n = len(tokens)
    need = {"full": n}
    if window is not None:
        need["sliding"] = min(n, window)
    rows = cache.reserve(need)
    assert rows is not None
    data = torch.tensor(tokens, dtype=torch.float32).view(-1, 1)
    for i, kind in cache.store.kind.items():
        values = data[n-need[kind]:].view(need[kind], *cache.store.K[i].shape[1:])
        rows.write(i, values, -values)
    return cache.insert(Entry(tokens, {n: {}}, rows))


def test_late_short_save_attaches_rows_and_mark_on_the_first_insert():
    cache = _grouped(minimum=1024)
    tokens = list(range(2048))
    long = _save_rows(cache, tokens)
    short = _save_rows(cache, tokens[:1024])
    mid = next(iter(cache.root.children.values()))
    assert 1024 in mid.mark_states and mid.kv_payload is short.kv
    assert cache.match(tokens[:1024])[0].kv is short.kv
    assert cache.match(tokens)[0].kv is long.kv
    assert _save_rows(cache, tokens[:1024]).kv is short.kv
    assert cache.used == (2048 + 1024) * 8
    cache.clear()
    assert not short.kv.rows and not long.kv.rows
    assert cache.store.stats()["groups"]["full"]["free_pages"] == 64


def test_aligned_prefix_borrows_only_verified_rows_and_pins_the_owner():
    cache = _grouped(rows=2048, minimum=1024)
    tokens = list(range(2048))
    long = _save_rows(cache, tokens)
    query = tokens[:1024] + [99] * 64
    hashes = hash_blocks(tokens)  # forced collision in the first divergent block
    pos, node = cache.peek_grouped(query, hashes)
    assert pos == cache.peek(query, require_mark=True) == 1024
    assert node.kv_payload is long.kv
    assert cache.peek(tokens[:960] + [99] * 64) == 0
    assert cache.queried_tokens == 0
    entry, start = cache.match(query, precomputed_hashes=hashes)
    assert start == 1024 and entry.states == {1024: {}}
    assert id(entry) in node.compat_entry_ids
    second, _ = cache.match(tokens[:1536])
    assert {id(entry), id(second)} <= node.compat_entry_ids
    second_id = id(second)
    del second
    assert second_id not in node.compat_entry_ids
    assert cache.stats()["nodes"] == 1 and cache.used == 2048 * 8
    assert np.shares_memory(entry.kv.rows["full"], long.kv.rows["full"])
    assert entry.kv.dev["full"].data_ptr() == long.kv.dev["full"].data_ptr()
    assert entry.kv[0][0].flatten().tolist() == tokens[:1024]
    with pytest.raises(RuntimeError, match="borrowed"):
        entry.kv.write(0, None, None)
    with pytest.raises(ValueError, match="borrowed"):
        cache.insert(entry)
    assert cache.reserve({"full": 64}, keep=[entry]) is None
    cache.pinned.add(id(entry))
    assert cache.reserve({"full": 64}) is None
    cache.unpin()
    rows = cache.reserve({"full": 64})
    assert rows is not None and not entry.kv.rows and not long.kv.rows
    assert cache.pin_grouped(node) is None
    rows.free()


def test_shared_fork_uses_and_protects_a_descendant_through_eviction():
    cache = _grouped(rows=256)
    shared = list(range(64))
    for i in (100, 200):
        _save_rows(cache, shared + [i] * 64)
    pos, node = cache.peek_grouped(shared)
    assert pos == 64 and node.depth_tokens == 128
    pin = cache.pin_grouped(node)
    assert node.pin_count == node.parent.pin_count == 1
    assert cache._evict_one_leaf() and not cache._evict_one_leaf()
    entry, start = cache.match(shared)
    assert start == 64 and entry.kv[0][0].flatten().tolist() == shared
    entry.kv.free()
    assert node.kv_payload.rows
    cache.unpin_on_event(pin)
    assert cache._evict_one_leaf()
    assert not cache.root.children and cache.used == 0


def test_shared_fork_replaces_its_source_on_eviction():
    cache = _grouped(rows=256)
    shared = list(range(64))
    for i in (100, 200):
        _save_rows(cache, shared + [i] * 64)
    _, old = cache.peek_grouped(shared)
    assert cache._evict_one_leaf()
    pos, new = cache.peek_grouped(shared)
    assert pos == 64 and new is not old
    assert cache.pin_grouped(old) is None
    assert cache.match(shared)[0].kv[0][0].flatten().tolist() == shared


def test_sliding_window_must_cover_the_earlier_history():
    cache = _grouped(window=64)
    tokens = list(range(128))
    long = _save_rows(cache, tokens, 64)
    assert cache.peek_grouped(tokens[:64]) == (0, None)
    assert cache.peek(tokens[:64]) == 0 and cache.match(tokens[:64]) == (None, 0)
    assert cache.match(tokens)[0].kv is long.kv
    assert long.kv[1][0].flatten().tolist() == tokens[64:]
    short = _save_rows(cache, tokens[:64], 64)
    assert cache.match(tokens[:64])[0].kv is short.kv
    cache.clear()
    # A longer child with a truncated window cannot replace its parent's rows.
    parent = _save_rows(cache, tokens[:64], 64)
    _save_rows(cache, tokens, 64)
    assert cache.match(tokens[:64])[0].kv is parent.kv


def test_prefix_view_matches_admission_and_tp_row_lengths():
    spec = MemorySpec.grouped(torch.float32, (AttentionSpec(0, (1, 1)), AttentionSpec(1, (1, 1), 128)), 64)
    budget = BlockPool.capacity_plan(spec, 1 << 20, 64, tokens=256, chunk=0,
                                     model_limit=1024, requested=None).budget
    cache = RadixKVArena(0, min_tokens=64, final_only=True)
    pool = BlockPool(spec, cache.init_memory_manager(budget), cache)
    cache.attach(pool.store)
    engine = Engine.__new__(Engine)
    engine.sessions, engine.runtime_pool = cache, pool
    engine.experimental_prefix_tree = True
    engine.backbone = SimpleNamespace(layer_workspace=pool.make_workspace(spec))
    engine.prefill_chunk, engine.budget, engine.state_pool = 0, 256, None
    tokens = list(range(99))
    _save_rows(cache, tokens, 128)
    plan = Plan(tokens[:64] + [111], [[1]], (Read(None),))
    admitted = engine.plan_round([plan])
    request, = admitted.requests
    assert request.packed.tokens == 2
    with pool.reserve_round(admitted) as reservation:
        assert request.kv_node.pin_count == 1
        session = engine._sessions_for([plan], reservation.inputs)[0]
        entry = session["resume"]
        assert session["start"] == 64 and id(entry) in request.kv_node.compat_entry_ids
        keys, values = torch.empty(64, 1, 1), torch.empty(64, 1, 1)
        entry.kv.read_into(1, keys, values, 64)
        assert keys.flatten().tolist() == tokens[:64] and torch.equal(values, -keys)
        job = Job(plan.prefix, plan.suffixes, [(Read(None),)], start=64, resume=entry)
        shard = ShardBatch.encode(pack([job], "cpu"))
        assert all(n == 64 and len(pages) == 1 for n, pages in shard.sources[0].values())
        worker = BlockPool(spec, HybridMemoryManager(budget), None)
        worker.store.storage.copy_(pool.store.storage)
        other = shard.unpack(worker.make_workspace(spec))
        for i in (0, 1):
            assert other.resumes[0][1].kv[i][0].flatten().tolist() == tokens[:64]
    assert request.kv_node.pin_count == 0
    pool.manager.check_invariants()


# SPDX-License-Identifier: Apache-2.0
