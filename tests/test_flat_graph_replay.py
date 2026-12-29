"""CPU checks for the exact graphs available to online admission."""
from types import SimpleNamespace

import pytest
import torch

from flide import settings
from flide.backbones.gemma4.graphs import GemmaGraphs
from flide.backbones.lfm2.graphs import Lfm2Graphs
from flide.backbones.lfm3.graphs import Lfm3Graphs
from flide.backbones.qwen2.graphs import FULL, Qwen2Graphs
from flide.backbones.qwen35.graphs import RequestGraphs
from flide.backbones.qwen4.graphs import Qwen4Graphs


@pytest.fixture(autouse=True)
def ordinary_products(monkeypatch):
    monkeypatch.setattr(settings, "batch_invariant", False)


def test_qwen2_replay_checks_product_mode_and_full_read_graph(monkeypatch):
    g = Qwen2Graphs.__new__(Qwen2Graphs)
    item = ([1] * 142, [[1]], None, True, (141,))
    g.graphs = {(192, False): object()}
    assert g.can_replay_flat([item])
    assert g._capture(*g.flat_shape([item])) is g.graphs[192, False]
    assert not g.can_replay_flat([item, item])
    assert not g.can_replay_flat([([1], [[2]], object())])
    whole = ([1] * 23, [[2]], None, False, tuple(range(24)))
    g.graphs[32, False] = object()
    assert not g.can_replay_flat([whole])
    g.graphs[32, False, FULL] = object()
    assert g.can_replay_flat([whole])
    assert g._capture(*g.flat_shape([whole])) is g.graphs[32, False, FULL]
    monkeypatch.setattr(settings, "batch_invariant", True)
    assert not g.can_replay_flat([item])
    assert not g.can_replay_flat([whole])


def test_qwen35_whole_read_runs_alone():
    g = RequestGraphs.__new__(RequestGraphs)
    normal = ([1] * 15, [[2]], None)
    whole = (*normal, False, tuple(range(16)))
    length = g.flat_shape([whole])
    assert length is not None
    g.graphs = {("flat", length): object()}
    assert not g.can_replay_flat([whole])
    calls = []
    g.graphs["flatw", length] = SimpleNamespace(replay=lambda: calls.append("replay"))
    g.out_whole = torch.arange(length)
    g._stage_flat = lambda *args: calls.append("stage")
    assert g.can_replay_flat([whole])
    assert not g.can_replay_flat([whole, normal])
    assert calls == []
    assert g.run_flat([whole]).tolist() == list(range(16))
    assert calls == ["stage", "replay"]


@pytest.mark.parametrize("cls", [RequestGraphs, GemmaGraphs])
def test_fixed_branch_slots_cannot_read_arbitrary_positions(cls, monkeypatch):
    g = cls.__new__(cls)
    g.ladder, g.bmax, g.best = (64,), 8, None
    item = ([1] * 8, [[2]], None, True, (7,))
    monkeypatch.setattr(settings, "batch_invariant", True)
    assert g.flat_graph_key([item]) is None
    assert g.run_flat([item]) is None


def test_qwen4_sparse_graph_depends_on_longest_path():
    g = Qwen4Graphs.__new__(Qwen4Graphs)
    g.bb, g.media = SimpleNamespace(causal_len=16), False
    short = ([1] * 14, [[2, 3], [4, 5]], None)
    long = ([1] * 16, [[2, 3]], None)
    length = g.flat_shape([long])
    assert length == g.flat_shape([short]) and length is not None
    calls = []
    g.graphs = {("flat", length): SimpleNamespace(replay=lambda: calls.append("flat"))}
    g._stage_flat = lambda *args: None
    g.out_flat = torch.arange(length)
    assert g.can_replay_flat([short])
    assert not g.can_replay_flat([long])
    g.graphs["flats", length] = SimpleNamespace(replay=lambda: calls.append("flats"))
    assert g.can_replay_flat([long])
    assert not g.can_replay_flat([(*long, "prefix")])
    assert not g.can_replay_flat([(*long, False, tuple(range(18)))])
    assert not g.can_replay_flat([(*long[:2], object())])
    assert g.run_flat([long]).numel() == 1
    assert g.run_flat([short]).numel() == 2
    assert calls == ["flats", "flat"]


def test_gemma_uses_distinct_attention_graphs():
    g = GemmaGraphs.__new__(GemmaGraphs)
    g.ladder, g.bmax, g.best, g.media = (64,), 8, None, True
    g.bb = SimpleNamespace(bidir=True, no_window=False)
    g.graphs, g.bgraphs, g.igraphs = {64: object()}, {}, {}
    g.bfailed = g.ifailed = set()
    item = ([1] * 8, [[2]], None)
    independent = (*item, True, (7,))
    image = (*item[:2], object(), True)
    assert g.can_replay_flat([item])
    assert not g.can_replay_flat([independent])
    calls = []
    g.bgraphs[64] = SimpleNamespace(replay=lambda: calls.append("blocks"))
    assert g.can_replay_flat([independent])
    assert g.can_replay_flat([(*item, "prefix")])
    assert not g.can_replay_flat([image])
    assert not g.can_replay_flat([(*item, True, (5, 6))])
    g.igraphs[64] = SimpleNamespace(replay=lambda: calls.append("images"))
    assert g.can_replay_flat([image])
    g._stage = lambda *args: None
    g.out = torch.arange(8)
    g.run_flat([independent])
    g.run_flat([image])
    assert calls == ["blocks", "images"]


@pytest.mark.parametrize("cls", [Lfm2Graphs, Lfm3Graphs])
def test_lfm_flat_requires_causal_last_token_reads(cls):
    g = cls.__new__(cls)
    g.ladder, g.bmax, g.media = (64,), 8, False
    g.graphs = {64: object()}
    item = ([1], [[2]], None)
    assert g.can_replay_flat([item])
    assert not g.can_replay_flat([(*item, True)])
    assert not g.can_replay_flat([(*item, False, (0,))])
    assert not g.can_replay_flat([([1] * 64, [[2]], None)])
    assert not g.can_replay_flat([])

# SPDX-License-Identifier: Apache-2.0
