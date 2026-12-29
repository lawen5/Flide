"""Exercise packed final reads on CPU with small deterministic layer operations."""
from types import SimpleNamespace

import pytest
import torch

from flide import settings
from flide.backbones import qwen2
from flide.backbones.gemma4 import Gemma4
from flide.backbones.pack import Job, pack
from flide.backbones.qwen35 import decoder
from flide.formats.base import FINAL, Read
from flide.runtime.memory.workspace import LayerWorkspace


@pytest.fixture(params=[False, True], ids=["selected", "repeated"])
def batch(request):
    reads = (Read("a", positions=(-1, -2)),)
    if request.param:
        reads += (Read("b", positions=(0, -1, 0)),)
    b = pack([Job([1], [[2, 3]], [reads])], "cpu")
    assert b.reads[FINAL].tolist() == ([2, 1, 0, 2, 0] if request.param else [2, 1])
    b.embeds = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    return b


@pytest.mark.parametrize("tree", [False, True])
def test_qwen35_final_layer_fits_locked_workspace(batch, tree, monkeypatch):
    bb = decoder.Qwen35.__new__(decoder.Qwen35)
    bb.num_layers, bb.layer_types, bb._w = 1, ["full_attention"], [{}]
    bb.tp, bb.float32_residual, bb.xdtype = None, False, torch.float32
    norm = SimpleNamespace(weight=None, eps=1e-6)
    bb.layers = [SimpleNamespace(input_layernorm=norm, post_attention_layernorm=norm)]
    bb.lm = SimpleNamespace(norm=torch.nn.Identity())
    ws = bb.layer_workspace = LayerWorkspace("cpu", batch.embeds.nbytes)
    ws.lock_capacity()
    monkeypatch.setattr(settings, "batch_invariant", False)
    monkeypatch.setattr(decoder, "rms", lambda x, *args: x)
    monkeypatch.setattr(decoder, "add_rms", lambda h, d, *args, **kwargs: (h + d, h + d))

    def ffn(w, x, scratch):
        return scratch.empty(*x.shape, device=x.device, dtype=x.dtype).copy_(x)

    monkeypatch.setattr(decoder, "ffn", ffn)
    rows_seen = []

    def mix(layer, w, x, i, rows):
        rows_seen.append(rows)
        return x if rows is None else x[rows]

    out = bb._forward_layers(batch.embeds, 1, batch.reads, None, mix, tree=tree)
    rows = batch.reads[FINAL]
    assert rows_seen[0] is (rows if rows.numel() <= batch.n_tokens else None)
    assert ws.peak == min(rows.numel(), batch.n_tokens) * batch.embeds[0].nbytes
    assert ws.overflows == 0
    torch.testing.assert_close(out[FINAL], 4 * batch.embeds[rows], rtol=0, atol=0)


def test_qwen2_final_query_rows(batch, monkeypatch):
    bb = qwen2.Qwen2.__new__(qwen2.Qwen2)
    bb.num_layers, bb.qkv_widths, bb.head_dim, bb.attn_cfg = 1, (2, 2, 2), 2, {}
    attn = SimpleNamespace(scaling=1, o_proj=SimpleNamespace(bias=None))
    layer = SimpleNamespace(input_layernorm=None, self_attn=attn, post_attention_layernorm=None)
    bb.lm = SimpleNamespace(rotary_emb=lambda *args: (batch.embeds[None],) * 2, layers=[layer], norm=None)
    identity = torch.eye(2)
    bb.projections = [(identity.repeat(3, 1), None, identity, None, None, None)]
    bb.last_qkv, bb.last_bias = (identity, identity.repeat(2, 1)), (None, None)
    bb._tiles = lambda *args: None
    bb._ffn = lambda x, mlp: x
    monkeypatch.setattr(qwen2, "_norm", lambda m, h, d=None: h if d is None else (h + d, h + d))
    monkeypatch.setattr(qwen2, "rotary", lambda x, *args: x)
    monkeypatch.setattr(qwen2, "_project", torch.nn.functional.linear)
    queries = []

    def attention(q, *args, **kwargs):
        queries.append(q.shape[0])
        return q

    monkeypatch.setattr(qwen2.attention, "attention", attention)
    out = bb.forward(batch)
    rows = batch.reads[FINAL]
    assert queries == [min(rows.numel(), batch.n_tokens)]
    torch.testing.assert_close(out[FINAL], 4 * batch.embeds[rows], rtol=0, atol=0)


def test_gemma_final_query_rows(batch):
    bb = Gemma4.__new__(Gemma4)
    bb.num_layers = 1
    bb._experts = lambda: None
    bb.attention_meta = lambda *args: {"full_attention": SimpleNamespace(ctx=None)}
    bb.embed = lambda ids: (ids, batch.embeds)
    rows_seen = []

    def dec(emb, *args, rows=None, **kwargs):
        rows_seen.append(rows)
        return (emb if rows is None else emb[rows]), {}

    dec.final = lambda x: x
    bb.decoder = lambda: dec
    out = bb.forward(batch)
    rows = batch.reads[FINAL]
    assert rows_seen[0] is (rows if rows.numel() <= batch.n_tokens else None)
    torch.testing.assert_close(out[FINAL], batch.embeds[rows], rtol=0, atol=0)

# SPDX-License-Identifier: Apache-2.0
