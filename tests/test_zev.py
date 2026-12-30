"""Zev text forks, grouped decisions, calibrated pointer readout and option graphs."""
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from flide.backbones.pack import pack
from flide.formats.base import Plan, Read
from flide.formats.schema import SystemOneRequest
from flide.runtime.merge import group
from flide.runtime.option_tree import option_layout, option_tree
from flide.runtime.schedule import levels, schedule

kev = pytest.importorskip("flide_kev")


class Tokenizer:
    init_kwargs = {"jevany_token_schema": "v1"}
    unk_token_id = -1

    def convert_tokens_to_ids(self, token):
        return kev.V1.index(token)

    def __call__(self, text, **kw):
        return SimpleNamespace(input_ids=list(map(ord, text)))


@pytest.fixture
def zev(tmp_path):
    rng = torch.Generator().manual_seed(3)
    head = {}
    for key, width, out in (("q", 7, 16), ("k", 7, 16), ("residual.first", 24, 5),
                            ("residual.second", 5, 5), ("residual.out", 5, 1)):
        head[key + ".weight"] = torch.randn(out, width, generator=rng) * .2
        head[key + ".bias"] = torch.randn(out, generator=rng) * .2
    torch.save(dict(head=head, head_dim=16, pointer_heads=8, decision_mode="pointer", global_decision=True,
                    attention_mode="causal_options", temperature=1.7), tmp_path / "head.pt")
    return kev.Zev(str(tmp_path), Tokenizer())


def request(**questions):
    return SystemOneRequest(state="s", questions=questions)


def candidate(text, query="q"):
    return dict(type="noul", instructions=dict(query=query, candidate_passage=text, candidate_title=text))


def visible(tree, row):
    return [i for lo, hi in tree.key_ranges[:, row].reshape(-1, 2) for i in range(lo, hi)]


def test_standalone_detection_and_multihead_residual(zev, tmp_path):
    assert kev.Zev.detect(str(tmp_path), None, None)
    assert not kev.JevAny.detect(str(tmp_path), None, None)
    assert kev.Zev.run_dir(str(tmp_path)) == str(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="standalone"):
        kev.Zev.run_dir(str(tmp_path))
    h = torch.arange(28).view(4, 7).float() / 14
    w = zev.meta["head"]

    def linear(name, x):
        return F.linear(x, w[name + ".weight"], w[name + ".bias"])

    q, k = linear("q", h[0]), linear("k", h[1:])
    scores = torch.einsum("hd,nhd->nh", q.view(8, 2), k.view(3, 8, 2)) / 2**.5
    x = F.gelu(linear("residual.first", torch.cat([k * q, scores], dim=1)))
    correction = linear("residual.out", x + F.gelu(linear("residual.second", x)))[:, 0]
    head = zev.load_heads(SimpleNamespace(device="cpu"))["pointer"]
    rows = head(h)
    packed = head.score_options(h, torch.tensor([0, 0, 2, 2]))
    assert packed.shape == (4, 1)
    for part in (slice(0, 2), slice(2, 4)):
        torch.testing.assert_close(zev.logits(packed[part]), zev.logits(rows[part]))
    torch.testing.assert_close(zev.logits(rows), (k @ q / 4 + correction) / 1.7)


def test_option_forks_attention_rotary_and_read_order(zev):
    req = request(q=dict(type="choice", instructions="q", criteria={"a": "", "long": ""}))
    plan = zev.plan(req)
    job = schedule([plan], 256)[0].pieces[0].job
    tree = option_tree([job])
    root, instruction, long, short, decision = tree.nodes
    assert [long.parent_id, short.parent_id, decision.parent_id] == [instruction.node_id] * 3
    assert long.pos_start == short.pos_start == instruction.stream_hi
    assert decision.pos_start == long.pos_start + len(long.tokens)
    assert visible(tree, short.stream_lo) == [*range(instruction.stream_hi), short.stream_lo]
    assert visible(tree, decision.stream_lo) == list(range(tree.n_tokens))
    assert tree.branch_read_pos == [[decision.stream_lo, short.stream_hi-1, long.stream_hi-1]]
    assert levels(job) == tree.num_state_slots == 2


def test_shared_decision_follows_state_and_only_joins_matching_candidates(zev):
    req = request(a=candidate("A"), b=candidate("B", "other"), c=candidate("long C"))
    plan = zev.plan(req)
    assert list(map(len, plan.segments)) == [2, 1]
    job = schedule([plan], 512)[0].pieces[0].job
    tree = option_tree([job])
    shared, separate = (tree.nodes[i] for i in tree.branch_node_ids[0])
    assert shared.parent_id == 0 and separate.parent_id == 3
    assert visible(tree, shared.stream_lo) == [*range(tree.nodes[2].stream_hi),
                                               *range(tree.nodes[4].stream_lo, shared.stream_hi)]
    assert shared.stream_lo not in visible(tree, separate.stream_lo)
    assert levels(job) == 4
    logits = [torch.tensor([0., 6., 4., 0.]), torch.tensor([1., 1.])]
    zev.logits = lambda rows: rows
    response, _ = zev.finish(req, plan, [[z] for z in logits])
    assert list(response.answers) == ["a", "b", "c"]
    assert response.answers["a"].noul > .99
    assert response.answers["b"].noul == .5
    assert response.answers["c"].noul < .02


def test_split_preserves_groups_and_batch_isolation(zev):
    p = zev.plan(request(a=candidate("A"), b=candidate("B"), c=candidate("C", "other")))
    first, second = schedule([p], len(p.prefix) + len(p.suffixes[0]))
    for mb in (first, second):
        piece, = mb.pieces
        index, = piece.branches
        assert piece.job.option_groups == (p.segments[index],)
    assert len(group([p, p])) == 2
    jobs = [piece.job for piece in schedule([p, p], 1024)[0].pieces]
    tree = option_tree(jobs)
    for j, rows in enumerate(tree.branch_read_pos):
        for row in rows:
            assert tree.nodes[j].stream_lo in visible(tree, row)
            assert tree.nodes[1-j].stream_lo not in visible(tree, row)
    ordinary = Plan([1], [[2]], (Read(None),))
    assert len(schedule([p, ordinary], 1024)) == 2


def test_only_zev_selects_option_decoder(zev, monkeypatch, tmp_path):
    pytest.importorskip("triton")
    from flide.backbones.qwen35 import decoder
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.backbones.qwen4 import Qwen4

    base = decoder.Qwen35
    config = SimpleNamespace(model_type="qwen3_5_text", get_text_config=lambda: None)
    monkeypatch.setattr(decoder.transformers.AutoConfig, "from_pretrained", lambda *a, **kw: config)
    monkeypatch.setattr(decoder, "build", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(base, "__init__", lambda self, *a, **kw: None)
    special = base.load(str(tmp_path), device="cpu", loader="none", **zev.backbone_options)
    ordinary = base.load(str(tmp_path), device="cpu", loader="none", vision=False)
    assert type(special) is Qwen35Options and special.option_attention
    assert type(ordinary) is base
    for other in (ordinary, Qwen4):
        assert not getattr(other, "option_attention", False)
        assert not hasattr(other, "option_graph_runner")
    # A causal prefill chunk still uses the original packed forward.
    monkeypatch.setattr(base, "forward", lambda self, b, pad_to=None: (b, pad_to))
    assert special.forward("chunk", pad_to=32) == ("chunk", 32)


def test_decoder_uses_tree_parent_slots_and_conv_history(zev):
    pytest.importorskip("triton")
    from flide.backbones.qwen35.options import Qwen35Options

    p = zev.plan(request(a=candidate("A"), b=candidate("B")))
    batch = pack([schedule([p], 512)[0].pieces[0].job], "cpu")

    def forward_tree(tree):
        layout = Qwen35Options._gdn_tree_layout(tree, [], [], "cpu")
        assert layout["levels"] == (1, 2)
        assert layout["h0"].tolist() == [0, 0, 1, 1, 2, 2, 0]
        assert layout["src"][:, -1].tolist() == [1, 0, -1]
        return torch.tensor(tree.branch_read_pos[0]), {}

    bb = SimpleNamespace(forward_tree=forward_tree)
    got = Qwen35Options.forward(bb, batch)[None]
    assert len(got) == 5 and got[0] == batch.n_tokens - 1


def test_engine_collects_interleaved_groups_after_shortest_first(zev):
    from flide.runtime.engine import Engine

    req = request(a=candidate("A"), b=candidate("B", "other"), c=candidate("long C"))
    p = zev.plan(req)
    engine = Engine.__new__(Engine)
    engine._slots = engine.sessions = None
    engine.prefill_chunk = 0
    engine.budget = len(p.prefix) + max(map(len, p.suffixes))
    launched = []

    def forward(batch, **kw):
        # The first read is a decision. The remaining rows form independent pairs.
        width = batch.groups[0].end
        launched.append(width)
        scores = [0., 1., 1.] if width == 3 else [0., 0., 6., 4., 0.]
        return {None: torch.tensor(scores).unsqueeze(1)}

    engine.backbone = SimpleNamespace(option_attention=True, device=torch.device("cpu"), forward=forward)
    engine.heads = {"pointer": lambda h: h}
    zev.logits = lambda rows: torch.tensor(rows[1:]).flatten()
    outputs, stats = engine.run_plans([p])
    assert launched == [3, 5] and stats["micro_batches"] == 2
    response, _ = zev.finish(req, p, outputs[0])
    assert [a.noul for a in response.answers.values()] == pytest.approx([.997527, .5, .017986])



@pytest.fixture
def option_interpreter(monkeypatch):
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction
    from flide.backbones.qwen35 import option_graphs

    fn = option_graphs.expand_options
    if not isinstance(fn, InterpretedFunction):
        monkeypatch.setattr(option_graphs, "expand_options", InterpretedFunction(fn.fn))


@pytest.fixture
def pointer_interpreter(monkeypatch):
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction
    from flide.kernels import pointer

    if not isinstance(pointer._project, InterpretedFunction):
        monkeypatch.setattr(pointer, "_project", InterpretedFunction(pointer._project.fn))
    return pointer


@pytest.mark.parametrize("counts,capacity", [([1], 64), ([5, 3, 13], 21), ([3] * 19, 64), ([4] * 16, 64)])
def test_indexed_projection_tiles(pointer_interpreter, counts, capacity):
    from flide.runtime.option_tree import option_indices

    rng = torch.Generator().manual_seed(41)
    h = torch.randn(capacity, 37, generator=rng).half()
    weight = torch.randn(2 * 71, 37, generator=rng)
    bias = torch.randn(2 * 71, generator=rng)
    valid = sum(counts)
    head = SimpleNamespace(use_grouped_projection=lambda _: True)
    owners = [(i, 0, n) for i, n in enumerate(counts)]
    decisions, tasks = option_indices(head, owners, h[:valid])
    padded = F.pad(tasks, (0, capacity - valid), value=-1)
    h[valid:] = float("nan")
    got = pointer_interpreter.project(h, weight, bias, padded)
    q, k = F.linear(h[:valid].float(), weight, bias).chunk(2, dim=-1)
    expected = torch.where((torch.arange(valid) == decisions)[:, None], q, k)
    torch.testing.assert_close(got[:valid], expected)
    assert not got[valid:].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_pointer_replay_changes_group_sizes(zev, monkeypatch):
    from flide import settings
    from flide.runtime.option_tree import option_indices

    head = zev.load_heads(SimpleNamespace(device="cuda"))["pointer"]
    monkeypatch.setattr(settings, "batch_invariant", True)
    assert not head.use_grouped_projection(64)
    monkeypatch.setattr(settings, "batch_invariant", False)
    assert not head.use_grouped_projection(8) and head.use_grouped_projection(64)
    h = torch.randn(64, 7, dtype=torch.bfloat16, device="cuda")
    decisions = torch.zeros(64, dtype=torch.long, device="cuda")
    tasks = torch.zeros(66, dtype=torch.int32, device="cuda")
    tasks[:2].fill_(1)  # startup probe with only a decision row
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        head.score_options(h, decisions, tasks)
    with torch.cuda.graph(graph, stream=stream):
        out = head.score_options(h, decisions, tasks)
    for counts in ([4] * 16, [5, 3], [3] * 19):
        n = sum(counts)
        owners = [(i, 0, count) for i, count in enumerate(counts)]
        lookup, packed = option_indices(head, owners, h)
        # Leave the previous frame's task tail intact.
        tasks[:n + 2].copy_(packed)
        decisions[:n].copy_(lookup)
        graph.replay()
        expected = head.score_options(h[:n], decisions[:n])
        options = packed[2 + len(counts):].long()
        torch.testing.assert_close(out[options], expected[options], rtol=1e-4, atol=1e-5)


def test_graph_replay_refreshes_mixed_roots_and_conv_offsets(zev, option_interpreter):
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.backbones.qwen35.gdn_io import GatedDeltaIO
    from flide.backbones.qwen35.option_graphs import OptionGraphs, OptionInputs
    from flide.runtime.memory.checkpoint import PrefixCheckpoint
    from flide.runtime.memory.workspace import LayerWorkspace
    from flide.states import Entry

    pool = SimpleNamespace(device=torch.device("cpu"), rows=4, layers={0: 0, 1: 1},
                           workspace_blocks=0, block_bytes=256)
    ws = LayerWorkspace("cpu", 131072, pool, ((64, 32, 0),), index_bytes=81920)
    bb = SimpleNamespace(layer_workspace=ws, _gdn_tree_layout=Qwen35Options._gdn_tree_layout)
    graphs = OptionGraphs(paged=True)
    p = zev.plan(request(q=dict(type="choice", instructions="foo", criteria={"a": "", "long": ""})))
    p.prefix = list(range(20))
    job = schedule([p], 512)[0].pieces[0].job
    # Two requests share a shape while the first one's cache pages change.
    t = max(32, 1 << (2 * (job.tokens - len(p.prefix)) + 2).bit_length())
    static = OptionInputs(ws, t, True, slots=4, read_limit=8)
    out = torch.zeros(8, dtype=torch.long)

    def replay():
        static.expand()
        out.copy_(static.ids[static.reads])

    graphs.graphs[t, 8] = SimpleNamespace(replay=replay), static, out, bb.layer_workspace
    seen = []
    for block, start in ((13, 20), (27, 65537)):
        pages = (start + pool.rows - 1) // pool.rows
        mark = PrefixCheckpoint(pool, start, None, tuple(range(block, block + 2 + pages)))
        entry = Entry([1] * start, {start: mark}, {})
        cold = replace(job, prefix=[2] * (1 + len(seen)))
        hit = replace(job, prefix=entry.tokens, start=start, resume=entry)
        batch = pack([hit, cold], "cpu", indexed_context=True)
        io = GatedDeltaIO(pool, [mark], {})
        with ws.borrow(t, 4):
            io.packed(batch, ws)
        tree = option_tree(batch.jobs, page_offsets=io.option_pages, page_size=pool.rows)
        expected = torch.as_tensor(tree.input_ids, dtype=torch.long)[sum(tree.branch_read_pos, [])]
        result = graphs.run(bb, batch.layout, batch.resumes, io)
        torch.testing.assert_close(result, expected)
        seen.append(result)
        assert static.io.mapping[:, 0].tolist() == [block, block + 1]
        assert static.io.block_table.data_ptr() == io.block_table.data_ptr()
        assert static.io.block_table.nbytes == ws.index_capacity
        assert static.layout["level_bounds"].tolist() == [0, 2, 4, len(tree.nodes) + 1]
        assert static.layout["h0"][:4].tolist() == [0, -1, 0, 1]
        assert static.layout["cu"][:3].tolist() == [0, 0, len(cold.prefix)]
        assert static.src[:, len(cold.prefix)].tolist() == [t + 3, t + 2, t + 1]
        assert torch.equal(static.ranges[:8, :tree.n_tokens], torch.from_numpy(tree.key_ranges))
        assert not static.ranges[8:].any()
        assert not static.ranges[:2, tree.branch_read_pos[1]].any()
        assert static.positions[len(cold.prefix)] == start
        assert not static.ids[tree.n_tokens:].any()
        assert (static.src[:, tree.n_tokens:] == -1).all()
        io.marks = {(0, start): (mark, 0)}
        assert graphs.run(bb, batch.layout, batch.resumes, io) is None
    assert graphs.replays == 2
    assert seen[0].data_ptr() != seen[1].data_ptr()
    io.marks = {}
    io.block_table = io.block_table.clone()
    assert graphs.run(bb, batch.layout, batch.resumes, io) is None
    bb.layer_workspace = object()
    assert graphs.run(bb, batch.layout, batch.resumes, io) is None


def test_engine_scores_each_decision_once(zev, option_interpreter):
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.backbones.qwen35.option_graphs import OptionGraphs, OptionInputs
    from flide.runtime.engine import Engine
    from flide.runtime.memory.workspace import LayerWorkspace

    plan = zev.plan(request(a=candidate("A"), b=candidate("B", "other"), c=candidate("long C")))
    engine = Engine.__new__(Engine)
    engine._slots = engine.sessions = None
    engine.prefill_chunk, engine.budget = 0, 512
    pool = SimpleNamespace(device=torch.device("cpu"), rows=4, workspace_blocks=0, block_bytes=256)
    ws = LayerWorkspace("cpu", 131072, pool, ((96, 32, 0),), packed_inputs=True, input_tokens=512)
    bb = engine.backbone = SimpleNamespace(option_attention=True, device=pool.device, layer_workspace=ws)
    engine.heads = zev.load_heads(bb)
    head = engine.heads["pointer"]
    bb.forward = lambda batch, **kw: Qwen35Options.forward(bb, batch)
    t = max(32, 1 << (plan.tokens - 1).bit_length())
    rows = torch.randn(t, 7)
    bb.forward_tree = lambda tree: (rows[sum(tree.branch_read_pos, [])], {})
    eager, _ = engine.run_plans([plan])
    assert [len(branch[0]) for branch in eager[0]] == [5, 3]
    graphs = bb.option_graphs = OptionGraphs(paged=False)
    inputs = OptionInputs(ws, t, False, 4, head, 8)
    out = torch.empty(8, 1)

    def replay():
        inputs.expand()
        out.copy_(head.score_options(rows[inputs.reads], inputs.decisions))

    graphs.graphs[t, 8] = SimpleNamespace(replay=replay), inputs, out, ws
    scored, _ = engine.run_plans([plan])
    assert graphs.replays == 1
    for actual, ref in zip(scored[0], eager[0], strict=True):
        assert len(actual[0][0]) == 1
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(ref))


def test_option_checkpoints_and_borrowed_scores(zev, option_interpreter, monkeypatch):
    from triton.runtime.interpreter import InterpretedFunction
    from flide.backbones.pack import Job
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.backbones.qwen35.gdn_io import GatedDeltaIO
    from flide.backbones.qwen35.option_graphs import OptionGraphs, OptionInputs
    from flide.kernels import gdn, kv_write
    from flide.runtime.memory.checkpoint import PrefixCheckpoint
    from flide.runtime.memory.workspace import LayerWorkspace
    from flide.states import Entry

    for mod, name in ((gdn, "_checkpoint_windows"), (kv_write, "_store")):
        fn = getattr(mod, name)
        if not isinstance(fn, InterpretedFunction):
            monkeypatch.setattr(mod, name, InterpretedFunction(fn.fn))
    pool = SimpleNamespace(device=torch.device("cpu"), rows=4, layers={0: 0, 1: 1},
                           workspace_blocks=0, block_bytes=256, memory_profile=None)
    copies = []
    pool.copy_cached = lambda *args: copies.append(args)
    ws = LayerWorkspace("cpu", 131072, pool, ((64, 32, 0),), index_bytes=8192)
    head = zev.load_heads(pool)["pointer"]
    static = OptionInputs(ws, 32, True, 6, head, 8)
    graphs = OptionGraphs(paged=True)
    bb = SimpleNamespace(layer_workspace=ws, option_graphs=graphs)
    buffers = static.host.data_ptr()
    hidden = torch.arange(32 * 7).view(32, 7).float() / 100
    out = torch.empty(8, 1)

    def replay():
        static.expand()
        out.copy_(head.score_options(hidden[static.reads], static.decisions))

    graphs.graphs[32, 8] = SimpleNamespace(replay=replay), static, out, ws
    saved = PrefixCheckpoint(pool, 5, None, (2, 3, 4, 5))
    entry = Entry([1] * 5, {5: saved}, {})
    extended = PrefixCheckpoint(pool, 7, None, (6, 7, 4, 8))
    extended.shared_blocks = 1
    fresh = PrefixCheckpoint(pool, 2, None, (9, 10, 11))
    job = Job([1, 1], [[2, 3, 4]], [(Read("pointer", positions=(-1, -2)),)], option_groups=(((1, 1),),))
    jobs = [replace(job, prefix=[1]*7, start=5, resume=entry, marks=(7,)),
            replace(job, prefix=[1]*5, start=5, resume=entry), replace(job, marks=(2,))]
    batch = pack(jobs, "cpu", indexed_context=True)
    io = GatedDeltaIO(pool, [saved], {(2, 2): (fresh, 0), (0, 7): (extended, 0)})
    batch.cache.update(state_io=io, option_head=head)
    with ws.borrow(32, 6):
        assert Qwen35Options.forward(bb, batch) == {}
    assert copies == [(saved, extended, 4, 5)]
    assert batch.saved[0]["states"] == {7: extended} and batch.saved[2]["states"] == {2: fresh}
    assert 1 not in batch.saved and io.slot_mapping is None
    result = batch.cache["option_logits"]
    assert result.data_ptr() == out.data_ptr() and result.shape == (6, 1)
    tree = option_tree(jobs, page_offsets=io.option_pages, page_size=4)
    eager = Qwen35Options._gdn_tree_layout(tree, batch.resumes, [0, 2], "cpu", io)
    src = eager["src"]
    torch.testing.assert_close(static.src[:, :tree.n_tokens], torch.where(src >= tree.n_tokens,
                                                                         src + 32 - tree.n_tokens, src))
    projected = head(hidden[sum(tree.branch_read_pos, [])])
    for start in (0, 2, 4):
        torch.testing.assert_close(zev.logits(result[start:start+2]), zev.logits(projected[start:start+2]))
    assert static.dest.tolist() == [2, -1, 1]
    assert static.io.slot_mapping.tolist() == [33, 34, 44, 45] + [-1] * 28
    assert static.window[:4].tolist() == [34, 35, 0, 1]
    assert static.window[8:].tolist() == [-1, -1, 2, 3]

    # Exercise real store kernels with non-identity physical layer maps.
    p = torch.arange(32 * 4).view(32, 4).float()
    conv = torch.full((12, 4, 4), -1.)
    pool._conv, pool._states = {1: conv}, {1: torch.zeros(12, 1)}
    conv[3].fill_(42)
    static.io.save_windows(1, p, static.layout, conv)
    torch.testing.assert_close(conv[7], torch.cat((conv[3, 2:], p[:2])))
    torch.testing.assert_close(conv[10], torch.cat((torch.zeros(2, 4), p[2:4])))
    assert (conv[3] == 42).all()
    pool.kv = {4: torch.full((2, 12, 4, 1, 4), -1.)}
    static.io.store(4, p[:, None], p[:, None] + 1)
    k, v = pool.kv[4].view(2, 48, 4)
    assert (k[:, 0] >= 0).sum() == 4
    torch.testing.assert_close(k[[33, 34, 44, 45]], p[:4])
    torch.testing.assert_close(v[[33, 34, 44, 45]], p[:4] + 1)
    # Reuse both pinned buffers. No old destinations can survive a read-only replay.
    for _ in range(2):
        assert static.stage(option_layout([job]), [], None) == 2
        static.expand()
        assert (static.io.slot_mapping == -1).all() and (static.dest == -1).all()
        assert (static.io.writes[1][:, 2] == -1).all()
        assert static.host.data_ptr() == buffers


@pytest.mark.parametrize("paged", [False, True])
def test_graph_cold_input_and_shape_fallback(zev, paged, option_interpreter):
    pytest.importorskip("triton")
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.backbones.qwen35.option_graphs import OptionGraphs, OptionInputs

    pool = SimpleNamespace(device=torch.device("cpu"), rows=16, layers={0: 0})
    p = zev.plan(request(a=candidate("A"), b=candidate("B")))
    job = schedule([p], 512)[0].pieces[0].job
    tree = option_tree([job])
    n = tree.packed_tokens
    ws = SimpleNamespace(pool=pool, indices=torch.empty(128, dtype=torch.uint8))
    static = OptionInputs(ws, 512, paged, slots=3)
    assert static.stage(option_layout([job]), [], None) == 5
    static.expand()
    shift = 2 if paged else 0
    assert torch.equal(static.ranges[shift:6+shift, :n], torch.from_numpy(tree.key_ranges))
    assert not static.ranges[:shift].any()
    expected = Qwen35Options._gdn_tree_layout(tree, [], [], "cpu")
    torch.testing.assert_close(static.src[:, :n], expected["src"])
    assert static.layout["h0"][:8].tolist() == [-1, 0, 0, 1, 1, 2, 2, 0]
    assert static.layout["level_bounds"].tolist() == [0, 1, 3, 9]
    assert static.layout["cu"][-2:].tolist() == [512, 512]
    assert static.stage(option_layout([job] * 2), [], None) == 0
    assert OptionGraphs(paged=paged).run(Qwen35Options, option_layout([job]), [], None) is None


def test_graph_read_capacity_is_independent_of_prefix_length(option_interpreter, monkeypatch):
    from flide.backbones.pack import Job, OptionBatch
    from flide.backbones.qwen35 import options
    from flide.backbones.qwen35.option_graphs import OptionGraphs, OptionInputs
    from flide.runtime.memory.workspace import LayerWorkspace

    # 4096 live tokens, four options in API order different from their packed order.
    read = Read(None, positions=(-1, -2, -5, -3, -4))
    job = Job(list(range(4090)), [[10, 11, 12, 13, 14, 15]], [(read,)],
              option_groups=(((1, 1, 1, 1, 1),),))
    batch = pack([job], "cpu")
    assert isinstance(batch, OptionBatch) and batch.n_tokens == 4096
    pool = SimpleNamespace(device="cpu", rows=8, workspace_blocks=0, block_bytes=256)
    ws = LayerWorkspace("cpu", 1 << 20, pool, ((96, 32, 0),))
    graphs = OptionGraphs(paged=False)
    inputs = OptionInputs(ws, 4096, False, 2, read_limit=8)
    bb = SimpleNamespace(layer_workspace=ws, option_graphs=graphs)
    graphs.graphs[4096, 8] = SimpleNamespace(replay=inputs.expand), inputs, inputs.reads, ws
    monkeypatch.setattr(options, "option_tree", lambda *a, **kw: pytest.fail("rebuilt the eager tree"))
    result = options.Qwen35Options.forward(bb, batch)[None]
    assert result.tolist() == [4095, 4094, 4091, 4093, 4092]
    assert inputs.reads.numel() == inputs.decisions.numel() == 8
    assert inputs.decisions.tolist() == [0] * 8
    assert inputs.positions[-5:].tolist() == [4091] * 4 + [4092]


def test_graph_read_groups_and_boundary_history(zev, option_interpreter, pointer_interpreter, monkeypatch):
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.backbones.qwen35.option_graphs import OptionInputs

    p = zev.plan(request(a=candidate("A"), b=candidate("B", "other"), c=candidate("long C")))
    jobs = [piece.job for piece in schedule([p, p], 1024)[0].pieces]
    batch = pack(jobs, "cpu")
    tree = option_tree(jobs)
    ws = SimpleNamespace(pool=SimpleNamespace(device="cpu", rows=8))
    head = zev.load_heads(SimpleNamespace(device="cpu"))["pointer"]
    monkeypatch.setattr(head, "use_grouped_projection", lambda capacity: capacity >= 64)
    inputs = OptionInputs(ws, 512, False, 8, head, read_limit=64)
    assert inputs.stage(batch.layout, [], None) == 16
    inputs.expand()
    assert inputs.decisions[:16].tolist() == [0]*5 + [5]*3 + [8]*5 + [13]*3
    assert not inputs.decisions[16:].any()
    assert inputs.tasks[:18].tolist() == [4, 16, 0, 5, 8, 13, 1, 2, 3, 4, 6, 7, 9, 10, 11, 12, 14, 15]
    h = torch.randn(64, 7)
    actual = head.score_options(h, inputs.decisions, inputs.tasks)
    merged = head.score_options(h[:16], inputs.decisions[:16])
    options = inputs.tasks[6:18].long()
    torch.testing.assert_close(actual[options], merged[options])
    assert inputs.reads[:16].tolist() == sum(tree.branch_read_pos, [])
    n = tree.n_tokens
    assert inputs.ids[:n].tolist() == tree.input_ids.tolist()
    assert inputs.positions[:n].tolist() == tree.positions.tolist()
    assert torch.equal(inputs.ranges[:6, :n], torch.from_numpy(tree.key_ranges))
    # The shared decision bypasses its instructions for GDN only. Compare
    # the flat convolution path with the original generic tree algorithm.
    reference = Qwen35Options._gdn_tree_layout(replace(tree, nodes=list(tree.nodes)), [], [], "cpu")
    flat = Qwen35Options._gdn_tree_layout(tree, [], [], "cpu")
    torch.testing.assert_close(flat["src"], reference["src"])
    torch.testing.assert_close(inputs.src[:, :n], reference["src"])
    small = OptionInputs(ws, 512, False, 8, head, read_limit=8)
    assert small.tasks is None and small.stage(batch.layout, [], None) == 0


def test_graph_node_counts_follow_workspace_and_tokens(option_interpreter):
    pytest.importorskip("triton")
    from flide.backbones.pack import Job
    from flide.backbones.qwen35.option_graphs import OptionInputs

    # Five roots, twenty instructions and 85 leaves. All parents share exactly 25 states.
    group = ((1, 1, 1, 1, 1),) * 4
    reads = (Read(None, positions=(-1, *(i - 21 for i in range(20) if i % 5))),)
    job = Job([1], [list(range(21))], [reads], option_groups=(group,))
    tree = option_tree([job] * 5)
    ws = SimpleNamespace(pool=SimpleNamespace(device="cpu", rows=8))
    inputs = OptionInputs(ws, 128, False, slots=tree.num_state_slots)
    assert inputs.stage(option_layout([job] * 5), [], None) == 85
    layout = inputs.layout
    assert layout["level_bounds"].tolist() == [0, 5, 25, 111]
    assert layout["h0"][5:110].tolist() == [node.parent_id for node in tree.nodes[5:]]
    assert layout["cu"][1:111].tolist() == [node.stream_hi for node in tree.nodes]
    inputs.expand()
    assert inputs.reads[:85].tolist() == sum(tree.branch_read_pos, [])
    # Reusing this graph for a single job must reset all live boundaries.
    small = option_layout([job])
    assert inputs.stage(small, [], None) == 17
    assert layout["level_bounds"].tolist() == [0, 1, 5, 23]
    inputs.expand()
    chunks = layout["chunks"]
    assert chunks[chunks[:, 0] != inputs.count - 1].tolist() == [[i, 0] for i in range(23)] + [[22, 1]]


@pytest.mark.parametrize("cached", [True, False])
def test_compact_tree_recurrence_matches_separate_levels(cached, monkeypatch):
    """Run Triton on CPU, including an empty resumed root and a grid smaller than the leaf count."""
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction
    from flide.kernels import gdn

    for module, name in ((gdn.tl, "cdiv"), (gdn.tl, "zeros"), (gdn, "_slot_x"),
                         (gdn, "_pooled_xo"), (gdn, "_tree_xo")):
        fn = getattr(module, name)
        if not isinstance(fn, InterpretedFunction):
            monkeypatch.setattr(module, name, InterpretedFunction(fn.fn))

    rng = torch.Generator().manual_seed(42)
    q, k = torch.randn(2, 12, 1, 64, generator=rng).half() / 8
    v = torch.randn(12, 2, 32, generator=rng).half()
    args = (q, k, v, torch.eye(64).repeat(1, 2, 1)[:12].half(), torch.rand(12, 2, generator=rng),
            torch.randn(12, 2, generator=rng) * .1)
    cu = torch.tensor([0, 0 if cached else 2, 4, 5, 7, 9, 10, 12])
    bounds = torch.tensor([0, 2, 4, 7], dtype=torch.int32)
    parents = torch.tensor([0, -1, 0, 1, 2, 3, 0], dtype=torch.int32)
    state = torch.randn(3, 2, 64, 32, generator=rng) if cached else None
    expected, actual = torch.zeros_like(v), torch.zeros_like(v)
    reference, ht = torch.zeros(2, 4, 2, 64, 32)
    dims = (1, 2, 64, 32, 64, 32)
    target = torch.full((3, 2, 64, 32), -1.)
    dest = torch.tensor([-1, 0], dtype=torch.int32)
    for level in range(3):
        start, end = bounds[level:level + 2].tolist()
        table = torch.tensor([2], dtype=torch.int32) if cached and level == 0 else None
        gdn._pooled_xo[(1, (end-start)*2)](
            *args, expected, reference if level else state, parents[start:end],
            reference[start:end] if level < 2 else None, cu[start:end+1], .125,
            None, None, table, None, ht.stride(0), 0, None, *dims)
        gdn._tree_xo[(3, 1)](*args, actual, ht if level else state, parents, ht if level < 2 else None,
                             cu, bounds[level:], .125, table, ht.stride(0), *dims,
                             target if not level else None, dest if not level else None, target.stride(0))
    slot = 2 if cached else 0
    torch.testing.assert_close(target[slot], ht[1])
    assert (target[1] == -1).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(ht, reference, atol=0, rtol=0)
    if cached:
        torch.testing.assert_close(ht[0], state[2])


def test_option_graph_startup_binds_final_pool_only(monkeypatch, zev, option_interpreter):
    pytest.importorskip("triton")
    from contextlib import nullcontext
    from flide.backbones.qwen35 import option_graphs as module
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.runtime.diagnostics import diagnostics
    from flide.runtime.memory.block_pool import BlockPool
    from flide.runtime.memory.manager import HybridMemoryManager
    from flide.runtime.memory.spec import AttentionSpec, MemorySpec, RecurrentSpec
    from flide.runtime.memory.workspace import LayerWorkspace

    spec = MemorySpec(torch.bfloat16, (AttentionSpec(1, (1, 8)),),
                      (RecurrentSpec(0, (1, 8, 8), (4, 16)),), workspace=((96, 256, 0),), packed_inputs=True)
    budget = BlockPool.plan(spec, 16384, None)
    pool = BlockPool(spec, HybridMemoryManager(budget, device="cpu"), None)
    ws = LayerWorkspace(pool.device, 32768, pool, spec.workspace, packed_inputs=True, input_tokens=64,
                        index_bytes=2048)
    seen = []
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", SimpleNamespace)
    monkeypatch.setattr(module, "capturing", lambda *args: nullcontext())

    def layers(h, cos, sin, plan, lay, reads, ranges, pages, items, chains, saved, io):
        seen.append(io.pool)
        assert h[reads[0]] == 1
        return h[reads, None].expand(-1, 7).float()

    lm = SimpleNamespace(embed_tokens=lambda ids: ids, rotary_emb=lambda h, pos: (pos, pos))
    bb = SimpleNamespace(device=pool.device, layer_workspace=ws, lm=lm, _tree_layers=layers,
                         _gdn_tree_layout=Qwen35Options._gdn_tree_layout)
    graphs = module.OptionGraphs(paged=True)
    graphs.head = zev.load_heads(bb)["pointer"]
    graphs.profile(bb, spec, 64)
    assert bb.layer_workspace is ws and not graphs.graphs
    assert seen and all(p is not pool for p in seen)
    seen.clear()
    graphs.max_levels = 48
    graphs.bind(bb)
    assert sorted(graphs.graphs) == [(32, 8), (32, 32), (64, 8), (64, 64)]
    assert graphs.graphs[64, 8][2].shape == (8, 1)
    assert graphs.graphs[32, 32][2].shape == (32, 1)
    assert graphs.graphs[32, 32][1].slots == 32
    assert graphs.graphs[64, 64][1].slots == 48
    assert graphs.graphs[32, 32][1].io.block_table.data_ptr() == ws.indices.data_ptr()
    assert graphs.graphs[64, 64][1].io.block_table.data_ptr() == ws.indices.data_ptr()
    assert seen and all(p is pool for p in seen)
    stats = diagnostics(SimpleNamespace(backbone=bb, option_graphs=graphs))["cuda_graphs"]
    assert stats["option_graphs"] == 4 and stats["option_replays"] == 0


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_ZEV") or not torch.cuda.is_available(),
                    reason="requires CUDA and a standalone Zev checkpoint")
def test_zev_paged_cuda_graph_matches_eager():
    from flide.runtime.engine import Engine

    eng = Engine(os.environ["FLIDE_TEST_ZEV"], format="zev", capture=512, budget=1024,
                 experimental_prefix_tree=True, session_min_tokens=128, session_cache_gb=0.5,
                 backbone_options={"cuda_graphs": True})
    graphs = eng.option_graphs
    assert graphs.graphs
    for state in (" red", " blue"):
        req = SystemOneRequest(state=state * 192, questions=dict(a=candidate("A"), b=candidate("longer B")))
        p = eng.format.plan(req)
        assert len(p.prefix) >= 128
        before = graphs.replays
        cold, _ = eng.run_plans([p])
        assert graphs.replays == before + 1
        hit, stats = eng.run_plans([p])
        assert stats["tokens"] == p.tokens - len(p.prefix)
        assert graphs.replays == before + 2
        eng.backbone.option_graphs = None
        eager, _ = eng.run_plans([p])
        eng.backbone.option_graphs = graphs
        for reference in (cold, eager):
            torch.testing.assert_close(torch.tensor(hit), torch.tensor(reference), atol=.03, rtol=.03)
    eng.memory_manager.check_invariants()


# SPDX-License-Identifier: Apache-2.0
