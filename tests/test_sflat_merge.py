"""Grouped KV ownership during session graph replays, using the CPU arena."""
from types import SimpleNamespace

import pytest
import torch

from flide.formats.base import Plan, Read
from flide.runtime.engine import Engine
from flide.runtime.radix_arena import RadixKVArena
from flide.states import Entry, KVArena


class _Graphs:
    def __init__(self, cache):
        self.cache = cache
        self.saves = []
        self.reads = []
        self.fail_read = False

    def sflat_shape(self, items):
        return (4096, 4096)

    def run_sflat(self, items):
        snaps = []
        for _, _, entry, start, mark in items:
            if start:
                assert len(entry.kv.rows["full"]) == start
                self.reads.append(entry.kv)
                if self.fail_read:
                    raise RuntimeError("follower failed")
            rows = self.cache.reserve({"full": mark}) if mark else None
            if rows is not None:
                self.saves.append(rows)
            snaps.append([(mark, ({mark: {}}, rows))] if rows is not None else [])
        return torch.ones(len(items), 1), snaps


def _engine():
    cache = RadixKVArena(0, min_tokens=1024, final_only=True)
    cache.attach(KVArena({0: ("full", (1,), (1,))}, 65536, "cpu", torch.float32, {"full": 1.0}))
    graphs = _Graphs(cache)
    engine = object.__new__(Engine)
    engine.sessions = cache
    engine.experimental_prefix_tree = True
    engine.backbone = SimpleNamespace(request_graphs=lambda: graphs)
    return engine, graphs


def _run(engine, n, tails):
    plans = [Plan([1] * n + tail, [[2]], (Read(None),)) for tail in tails]
    return engine._run_sflat(plans, {}, engine._merge_groups(plans))


def test_short_trunk_is_shared_only_within_the_round():
    engine, graphs = _engine()
    cache = engine.sessions
    free = cache.store.free_pages
    for _ in range(2):
        assert set(_run(engine, 512, [[5], [6]])) == {0, 1}
        assert graphs.reads[-1] is graphs.saves[-1]
        assert not cache.root.children and not cache.pinned
        assert cache.store.free_pages == free
    assert len(graphs.reads) == 2


def test_short_trunk_is_released_when_a_follower_fails():
    engine, graphs = _engine()
    free = engine.sessions.store.free_pages
    graphs.fail_read = True
    with pytest.raises(RuntimeError, match="follower failed"):
        _run(engine, 512, [[5], [6]])
    assert not graphs.saves[0].rows and not engine.sessions.pinned
    assert engine.sessions.store.free_pages == free


def test_duplicate_trunk_uses_the_published_rows():
    engine, graphs = _engine()
    cache = engine.sessions
    free = cache.store.free_pages
    # A standalone request saves the very same prefix as the next pair's carrier.
    assert set(_run(engine, 1024, [[], [5], [6]])) == {0, 1, 2}
    first, duplicate = graphs.saves[:2]
    assert graphs.reads == [first] and not duplicate.rows
    assert cache.match([1] * 1024)[0].kv is first
    assert not cache.pinned
    cache.clear()
    assert cache.store.free_pages == free


def test_cached_trunk_survives_carrier_extension():
    engine, graphs = _engine()
    cache = engine.sessions
    rows = cache.reserve({"full": 1024})
    cache.insert(Entry([1] * 1024, {1024: {}}, rows))
    assert set(_run(engine, 1024, [[5], [6]])) == {0, 1}
    assert graphs.reads == [rows, rows] and rows.rows
    assert not cache.pinned


def test_republishing_an_existing_entry_keeps_its_rows():
    engine, _ = _engine()
    cache = engine.sessions
    free = cache.store.free_pages
    rows = cache.reserve({"full": 1024})
    entry = Entry([1] * 1024, {1024: {}}, rows)
    cache.insert(entry)
    assert cache.insert(entry) is entry
    assert cache.match(entry.tokens)[0].kv is rows and rows.rows
    cache.clear()
    assert cache.store.free_pages == free


def test_rejected_trunk_does_not_schedule_a_read_of_freed_rows():
    engine, graphs = _engine()
    engine.sessions.set_budget(0)
    assert set(_run(engine, 1024, [[5], [6]])) == {0}
    assert not graphs.saves[0].rows and not graphs.reads
    assert not engine.sessions.pinned


# SPDX-License-Identifier: Apache-2.0
