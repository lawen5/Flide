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

Zev = pytest.importorskip("flide_zev").Zev
V1 = pytest.importorskip("_pointer").V1


class Tokenizer:
    init_kwargs = {"jevany_token_schema": "v1"}
    unk_token_id = -1

    def convert_tokens_to_ids(self, token):
        return V1.index(token)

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
    return Zev(str(tmp_path), Tokenizer())


def request(**questions):
    return SystemOneRequest(state="s", questions=questions)


def candidate(text, query="q"):
    return dict(type="noul", instructions=dict(query=query, candidate_passage=text, candidate_title=text))


def visible(tree, row):
    return [i for lo, hi in tree.key_ranges[:, row].reshape(-1, 2) for i in range(lo, hi)]


def test_zev_plugin_entry_point():
    from importlib.metadata import entry_points

    plugins = entry_points(group="flide.formats")
    if "kev" not in plugins.names:
        pytest.skip("Flide plugins are not installed")
    assert plugins["zev"].value == "flide_zev:Zev"
    assert plugins["zev"].load() is Zev


def test_zev_request_limit_reaches_planners(zev):
    from flide.api.serve import _family_options

    req = request(a=candidate("A"), b=candidate("B"), c=candidate("C", "other"))
    size = zev.plan(req).tokens
    assert zev.max_request_tokens == 65536
    options = _family_options(Zev, {"max_request_tokens": size, "max_branch_tokens": 1})
    assert options == {"max_request_tokens": size}
    limited = Zev(zev.model_dir, Tokenizer(), **options).for_thread()
    assert limited.max_request_tokens == size
    assert limited.plan(req).tokens == size
    req.state += "x"
    with pytest.raises(ValueError, match=f"over the {size}-token limit"):
        limited.plan(req)
    assert zev.plan(req).tokens == size + 1
    req.state += "x" * (65536 - size)
    with pytest.raises(ValueError, match="over the 65536-token limit"):
        zev.plan(req)
    extended = Zev(zev.model_dir, Tokenizer(), max_request_tokens=65537)
    assert extended.plan(req).tokens == 65537


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_zev_invalid_request_limit(zev, limit):
    with pytest.raises(ValueError, match="max_request_tokens"):
        Zev(zev.model_dir, Tokenizer(), max_request_tokens=limit)


def test_zev_many_questions_are_scheduled_once(zev):
    req = request(**{f"q{i}": dict(type="noul", instructions=str(i)) for i in range(129)})
    plan = zev.plan(req)
    batches = schedule([plan], 256)
    assert len(batches) > 1
    branches = [i for batch in batches for piece in batch.pieces for i in piece.branches]
    assert sorted(branches) == list(range(129))
    assert not any(hasattr(type(zev), name) for name in (
        "max_questions", "max_state", "max_row", "max_images", "pixel_budget", "processor"))


def test_zev_large_shared_decision_stays_together(zev):
    req = request(**{f"q{i}": candidate(str(i)) for i in range(65)}, extra=candidate("x", "other"))
    plan = zev.plan(req)
    assert list(map(len, plan.segments)) == [65, 1]
    first, second = schedule([plan], len(plan.prefix) + len(plan.suffixes[0]))
    for batch in (first, second):
        piece, = batch.pieces
        index, = piece.branches
        assert piece.job.option_groups == (plan.segments[index],)
    assert {first.pieces[0].branches[0], second.pieces[0].branches[0]} == {0, 1}


@pytest.mark.parametrize("field", ["images", "media"])
def test_zev_rejects_media(zev, field):
    req = SystemOneRequest(state="s", questions={"q": candidate("x")}, **{field: ["file"]})
    with pytest.raises(ValueError, match="text only"):
        zev.plan(req)


def test_zev_question_validation(zev):
    with pytest.raises(ValueError, match="false and true"):
        zev.plan(request(q=dict(type="noul", criteria={"other": "x"})))
    with pytest.raises(ValueError, match="two levels"):
        zev.plan(request(q=dict(type="score", criteria=["one"])))


def test_jevany_keeps_its_question_limit(zev, tmp_path):
    from flide_kev import JevAny

    meta = dict(zev.meta, pointer_heads=1, attention_mode="causal")
    torch.save(meta, tmp_path / "head.pt")
    model = JevAny(str(tmp_path), Tokenizer())
    questions = {f"q{i}": dict(type="noul", instructions="x") for i in range(64)}
    assert len(model.plan(request(**questions)).suffixes) == 64
    with pytest.raises(ValueError, match="maximum is 64"):
        model.plan(request(**questions, extra=candidate("x")))


def test_standalone_detection_and_multihead_residual(zev, tmp_path):
    from flide_kev import JevAny

    assert Zev.detect(str(tmp_path), None, None)
    assert not JevAny.detect(str(tmp_path), None, None)
    assert Zev.run_dir(str(tmp_path)) == str(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="standalone"):
        Zev.run_dir(str(tmp_path))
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
    assert special.forward_counts == {"packed": 1, "graph": 0}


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

    bb = SimpleNamespace(forward_tree=forward_tree, forward_counts=dict(graph=0, packed=0))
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
def option_interpreter(monkeypatch, isolated_triton_core):
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction
    from flide.backbones.qwen35 import option_graphs
    from flide.kernels import option_inputs

    for module, name in ((option_inputs.tl, "sum"), (option_inputs.tl, "cumsum"),
                         (option_graphs, "expand_options"), (option_graphs, "compact_chunks")):
        fn = getattr(module, name)
        if not isinstance(fn, InterpretedFunction):
            monkeypatch.setattr(module, name, InterpretedFunction(fn.fn))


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
    branches = 2 * (job.tokens - len(p.prefix))
    t = max(32, 1 << branches.bit_length())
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
        cold = replace(job, prefix=[2] * (t - branches))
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
        assert static.layout["level_bounds"].tolist() == [0, 2, 4, len(tree.nodes)]
        assert_chunks(static, batch.layout.cu)
        assert static.layout["h0"][:4].tolist() == [0, -1, 0, 1]
        assert static.layout["cu"][:3].tolist() == [0, 0, len(cold.prefix)]
        assert static.src[:, len(cold.prefix)].tolist() == [t + 3, t + 2, t + 1]
        assert torch.equal(static.ranges[:8, :tree.n_tokens], torch.from_numpy(tree.key_ranges))
        assert not static.ranges[8:].any()
        assert not static.ranges[:2, tree.branch_read_pos[1]].any()
        assert static.positions[len(cold.prefix)] == start
        assert tree.n_tokens == t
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
    bb = engine.backbone = SimpleNamespace(option_attention=True, device=pool.device, layer_workspace=ws,
                                           forward_counts=dict(graph=0, packed=0))
    engine.heads = zev.load_heads(bb)
    head = engine.heads["pointer"]
    bb.forward = lambda batch, **kw: Qwen35Options.forward(bb, batch)
    t = max(32, 1 << (plan.tokens - 1).bit_length())
    plan.prefix.extend([1] * (t - plan.tokens))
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

    assert bb.forward_counts == {"packed": 1, "graph": 0}
    before = engine._inside_counts()
    assert engine._run_one(plan)[1] == "packed"  # no capture
    graphs.graphs[t, 8] = SimpleNamespace(replay=replay), inputs, out, ws
    scored, path = engine._run_one(plan)
    assert path == "graph" and graphs.replays == 1
    assert engine._inside_path(before) == "packed"  # mixed execution
    assert engine._run_one(plan)[1] == "graph"
    assert bb.forward_counts == {"packed": 2, "graph": 2}
    # A one-token shortfall can reuse this bucket.
    shorter = replace(plan, prefix=plan.prefix[:-1])
    assert shorter.tokens == t - 1 and engine._run_one(shorter)[1] == "graph"
    # Same token count, but nine reads require a larger capture.
    wide = zev.plan(request(q=dict(type="choice", instructions="q", criteria={str(i): "" for i in range(8)})))
    wide.prefix.extend([1] * (t - wide.tokens))
    assert wide.tokens == t and engine._run_one(wide)[1] == "packed"
    assert bb.forward_counts == {"packed": 3, "graph": 3}
    for actual, ref in zip(scored, eager[0], strict=True):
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
    bb = SimpleNamespace(layer_workspace=ws, option_graphs=graphs, forward_counts=dict(graph=0, packed=0))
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
    # Four live prefix tokens and 28 branch tokens fill the 32-token capture.
    hit = replace(job, prefix=entry.tokens, start=5, resume=entry,
                  suffixes=[[2] * 20 + [3, 4]], option_groups=(((20, 1),),))
    jobs = [replace(job, prefix=[1]*7, start=5, resume=entry, marks=(7,)), hit, replace(job, marks=(2,))]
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


@pytest.mark.parametrize("capacity", [32, 40, 64, 128, 160, 256])
def test_graph_root_load_bounds(capacity, option_interpreter, monkeypatch):
    from triton.runtime.interpreter import _interpreter
    from flide.backbones.pack import Job
    from flide.backbones.qwen35.option_graphs import OptionInputs

    pool = SimpleNamespace(device=torch.device("cpu"), rows=8, layers={0: 0})
    ws = SimpleNamespace(pool=pool, indices=torch.zeros(16, dtype=torch.int32))
    inputs = OptionInputs(ws, capacity, True, slots=2, read_limit=8)
    # STARTS and BASE are views into a larger allocation. Bad loads in inactive
    # lanes can read the next column without changing any visible output.
    load = _interpreter.load
    columns = {inputs.starts.data_ptr(), inputs.base.data_ptr()}
    seen = set()

    def checked_load(ptrs, mask, *args):
        first = int(ptrs.flat[0])
        if first in columns and mask.any():
            seen.add(first)
            assert (ptrs[mask] == first).all()  # only root zero exists
        return load(ptrs, mask, *args)

    monkeypatch.setattr(_interpreter, "load", checked_load)
    for n in (capacity - 1, capacity, capacity // 2 + 1):
        job = Job([1] * (n - 3), [[2, 3, 4]], [(Read(None, positions=(-1, -2)),)],
                  option_groups=(((1, 1),),))
        tree = option_tree([job])
        assert inputs.stage(option_layout([job]), [], None) == 2
        seen.clear()
        inputs.expand()
        assert seen == columns
        assert inputs.positions[:n].tolist() == tree.positions.tolist()
        assert torch.equal(inputs.ranges[2:8, :n], torch.from_numpy(tree.key_ranges))
        assert inputs.reads[:2].tolist() == tree.branch_read_pos[0]
        assert (inputs.src[:, n:] == -1).all()
        assert_chunks(inputs, tree.nodes.cu.tolist())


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
    bb = SimpleNamespace(layer_workspace=ws, option_graphs=graphs, forward_counts=dict(graph=0, packed=0))
    graphs.graphs[4096, 8] = SimpleNamespace(replay=inputs.expand), inputs, inputs.reads, ws
    # A missing 2304 graph must not send 2064 tokens to the 4096 graph.
    shorter = replace(job, prefix=job.prefix[:2058])
    assert shorter.tokens == 2064
    assert graphs.run(bb, option_layout([shorter]), [], None) is None
    assert graphs.replays == 0
    padded = OptionInputs(ws, 2304, False, 2, read_limit=8)
    graphs.graphs[2304, 8] = SimpleNamespace(replay=padded.expand), padded, padded.reads, ws
    assert graphs.run(bb, option_layout([shorter]), [], None).tolist() == [2063, 2062, 2059, 2061, 2060]
    assert graphs.replays == 1
    assert graphs.run(bb, option_layout([replace(job, prefix=job.prefix + [1])]), [], None) is None
    monkeypatch.setattr(options, "option_tree", lambda *a, **kw: pytest.fail("rebuilt the eager tree"))
    result = options.Qwen35Options.forward(bb, batch)[None]
    assert result.tolist() == [4095, 4094, 4091, 4093, 4092]
    assert bb.forward_counts == {"packed": 0, "graph": 1}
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


def assert_chunks(inputs, cu):
    from flide.backbones.qwen35.decoder import _gdn_chunks
    import numpy as np

    if cu[-1] < inputs.length:
        cu = [*cu, inputs.length]
    expected = _gdn_chunks(np.asarray(cu), "cpu")
    count = int(inputs.chunks[0, 0])
    assert count == len(expected)
    torch.testing.assert_close(inputs.chunks[1:count + 1], expected)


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
    assert_chunks(inputs, tree.nodes.cu.tolist())
    # Reusing this graph for a single job must reset all live boundaries.
    small = option_layout([job])
    assert inputs.stage(small, [], None) == 17
    assert layout["level_bounds"].tolist() == [0, 1, 5, 23]
    inputs.expand()
    assert_chunks(inputs, small.cu)


@pytest.fixture
def isolated_triton_core():
    # Nested interpreter calls (e.g. tl.zeros) can leave language.core
    # pointing at CPU implementations when CUDA JIT tests follow them.
    from unittest.mock import patch

    core = pytest.importorskip("triton.language.core")
    with patch.dict(vars(core)):
        yield


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("width", [32, 64])
def test_compact_tree_recurrence_matches_separate_levels(cached, width, monkeypatch, isolated_triton_core):
    """Cover empty hits, split root columns, short/long children and a grid smaller than the leaf count."""
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction
    from flide.kernels import gdn

    for module, name in ((gdn.tl, "cdiv"), (gdn.tl, "zeros"), (gdn, "_slot_x"),
                         (gdn, "_pooled_xo"), (gdn, "_tree_slot"), (gdn, "_tree_xo")):
        fn = getattr(module, name)
        if not isinstance(fn, InterpretedFunction):
            monkeypatch.setattr(module, name, InterpretedFunction(fn.fn))

    rng = torch.Generator().manual_seed(42)
    q, k = torch.randn(2, 42, 1, 64, generator=rng).half() / 8
    v = torch.randn(42, 2, width, generator=rng).half()
    args = (q, k, v, torch.eye(64).repeat(1, 2, 1)[:42].half(), torch.rand(42, 2, generator=rng),
            torch.randn(42, 2, generator=rng) * .1)
    cu = torch.tensor([0, 0 if cached else 2, 4, 20, 37, 38, 40, 42])
    bounds = torch.tensor([0, 2, 4, 7], dtype=torch.int32)
    parents = torch.tensor([0, -1, 0, 1, 2, 3, 0], dtype=torch.int32)
    state = torch.randn(3, 2, 64, width, generator=rng) if cached else None
    expected, actual = torch.zeros_like(v), torch.zeros_like(v)
    reference, ht = torch.zeros(2, 4, 2, 64, width)
    dims = (1, 2, 64, width, 64, 32)
    target = torch.full((3, 2, 64, width), -1.)
    dest = torch.tensor([-1, 0], dtype=torch.int32)
    for level in range(3):
        start, end = bounds[level:level + 2].tolist()
        table = torch.tensor([2], dtype=torch.int32) if cached and level == 0 else None
        gdn._pooled_xo[(width // 32, (end-start)*2)](
            *args, expected, reference if level else state, parents[start:end],
            reference[start:end] if level < 2 else None, cu[start:end+1], .125,
            None, None, table, None, ht.stride(0), 0, None, *dims)
        grid = (9 if level == 0 else 3, width // 32)
        gdn._tree_xo[grid](*args, actual, ht if level else state, parents, ht if level < 2 else None,
                             cu, bounds[level:], .125, table, ht.stride(0), *dims,
                             target if not level else None, dest if not level else None, target.stride(0), ROOT=level == 0)
    slot = 2 if cached else 0
    torch.testing.assert_close(target[slot], ht[1])
    assert (target[1] == -1).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(ht, reference, atol=0, rtol=0)
    if cached:
        torch.testing.assert_close(ht[0], state[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_gdn_graph_reuses_chunk_table_across_tree_shapes():
    """Change both the number of live chunks and the level boundaries at replay."""
    import numpy as np
    from flide.backbones.qwen35.decoder import _gdn_chunks
    from flide.kernels import gdn
    from flide.kernels.option_inputs import compact_chunks

    t = 512
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(37)

    def rand(*shape, dtype=torch.float16):
        return torch.randn(*shape, device=device, dtype=dtype, generator=rng) * .02

    args = (*rand(2, 1, t, 4, 128), rand(1, t, 8, 128), rand(1, t, 8),
            rand(1, t, 8, dtype=torch.float32).sigmoid(), rand(8, dtype=torch.float32) - 3, rand(8))
    state = rand(1, 8, 128, 128, dtype=torch.float32)
    nodes, parents = torch.zeros(2, t, device=device, dtype=torch.int32)
    bounds = torch.empty(4, device=device, dtype=torch.int32)
    cu = torch.empty(t + 1, device=device, dtype=torch.long)
    chunks = torch.empty(t + 1, 2, device=device, dtype=torch.long)

    def forward():
        compact_chunks[(1,)](nodes, cu, chunks, t, t)
        return gdn.flat(*args, cu, chunks, (4,), parents, resume=state, indexed=True, level_bounds=bounds)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for i, (sizes, internal) in enumerate((([1] * t, 2), ([0, 16, 17, 65, 414], 4), ([129, 64, 319], 2))):
            offsets = np.cumsum([0, *sizes])
            pairs = _gdn_chunks(offsets, device)
            n = len(sizes)
            cu[:n + 1].copy_(torch.from_numpy(offsets))
            bounds.copy_(torch.tensor([0, 1, internal, n]))
            parents[1:internal] = 0
            parents[internal:n] = internal - 1
            nodes.fill_(-1)
            nodes[cu[pairs[:, 0]] + 64 * pairs[:, 1]] = pairs[:, 0].int()
            expected, states = gdn.flat(*args, cu[:n + 1], pairs, (1, internal - 1), parents[1:n],
                                        resume=state, resume_idx=parents[:1], indexed=True)
            if i == 0:
                forward()
                with torch.cuda.graph(graph, stream=stream):
                    output, ht = forward()
            graph.replay()
            assert int(chunks[0, 0]) == len(pairs)
            assert torch.equal(chunks[1:len(pairs) + 1], pairs)
            assert torch.equal(output, expected)
            assert torch.equal(ht[:internal], states)


@pytest.mark.parametrize("limit,largest,count", [
    (31, None, 0), (4096, 4096, 110), (8191, 7936, 170), (8192, 8192, 174), (16384, 16384, 302),
])
def test_option_graph_grid_is_local_and_respects_limit(limit, largest, count):
    pytest.importorskip("triton")
    from flide.backbones.qwen35.option_graphs import OptionGraphs

    graphs = OptionGraphs(paged=False)
    lengths = graphs._capture_lengths(limit)
    shapes = graphs._shapes(lengths)
    assert len(shapes) == len(set(shapes)) == count
    assert max(lengths, default=None) == largest
    assert all(r <= t <= limit for t, r in shapes)
    assert graphs.run(None, SimpleNamespace(packed_tokens=limit + 1), [], None) is None
    assert OptionGraphs(paged=True).lengths[0] == OptionGraphs.default_capture == 8192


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
    assert sorted(graphs.graphs) == [(n, r) for n in (32, 40, 48, 56, 64) for r in (8, n)]
    assert graphs.graphs[64, 8][2].shape == (8, 1)
    assert graphs.graphs[32, 32][2].shape == (32, 1)
    assert graphs.graphs[32, 32][1].slots == 32
    assert graphs.graphs[64, 64][1].slots == 48
    assert graphs.graphs[32, 32][1].io.block_table.data_ptr() == ws.indices.data_ptr()
    assert graphs.graphs[64, 64][1].io.block_table.data_ptr() == ws.indices.data_ptr()
    assert seen and all(p is pool for p in seen)
    stats = diagnostics(SimpleNamespace(backbone=bb, option_graphs=graphs))["cuda_graphs"]
    assert stats["option_graphs"] == 10 and stats["option_replays"] == 0
    assert stats["option_graph_budget_delta_bytes"] == graphs.used_bytes - graphs.budget_bytes


def _zev_graph_plan(eng, word, prefix_tokens):
    # Keep the live suffix at 64 tokens so a full prefix hit can also replay.
    questions = dict(a=candidate("A"), b=candidate("longer B"))
    state = word * (prefix_tokens - 1)
    p = eng.format.plan(SystemOneRequest(state=state, questions=questions))
    questions["a"]["instructions"]["candidate_passage"] += " blue" * (64 - (p.tokens - len(p.prefix)))
    p = eng.format.plan(SystemOneRequest(state=state, questions=questions))
    assert len(p.prefix) == prefix_tokens and p.tokens == prefix_tokens + 64
    return p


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
        p = _zev_graph_plan(eng, state, 192)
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


@pytest.mark.parametrize("block", [32, 64, 128])
@pytest.mark.parametrize("capacity", [512, 640])
def test_graph_compacts_option_tiles(block, capacity, option_interpreter, monkeypatch, isolated_triton_core):
    from triton.runtime.interpreter import InterpretedFunction
    from flide.backbones.pack import Job
    from flide.backbones.qwen35 import option_graphs
    from flide.backbones.qwen35.options import _option_tiles

    fn = option_graphs.compact_tiles
    if not isinstance(fn, InterpretedFunction):
        monkeypatch.setattr(option_graphs, "compact_tiles", InterpretedFunction(fn.fn))

    ws = SimpleNamespace(pool=SimpleNamespace(device="cpu", rows=8))
    inputs = option_graphs.OptionInputs(ws, capacity, False, 8, read_limit=512, tile_size=block)
    # Reuse the same buffers for exact fits, multi-block padding and empty roots.
    for size, copies, positions, group in (
        (243, 2, (-1, -7, -2), ((2, 5, 5),)),
        (0, 1, (-1, -2, -7), ((2, 5, 5),)),  # reordered reads
        (129, 3, (-1, -7, -2), ((2, 5, 5),)),
        (80, 2, (-1, -8, -2), ((1, 5), (1, 5))),  # shared decision
    ):
        job = Job([1] * size, [[2] * 13], [(Read(None, positions=positions),)], option_groups=(group,))
        layout = option_layout([job] * copies)
        assert inputs.stage(layout, [], None) == 3 * copies
        inputs.expand()
        assert_chunks(inputs, layout.cu)
        tree = option_tree(layout.jobs, layout=layout)
        reads = [row for group_rows in tree.branch_read_pos for row in group_rows]
        for eager, graph, ranges, limit in zip(
            _option_tiles(layout, block, "cpu"), inputs.layout["attention_tiles"],
            (tree.key_ranges, tree.key_ranges[:, reads]), (capacity, inputs.read_limit), strict=True,
        ):
            assert graph.persistent and not eager.persistent
            n = ranges.shape[1]
            offsets = graph.offsets[1:2 + int(graph.offsets[0])]
            expected = eager.offsets[1:-1].tolist() + [*range(n, limit, block), limit]
            assert offsets.tolist() == expected
            assert 0 < offsets.diff().min() <= offsets.diff().max() <= block
            for lo, hi in zip(expected, expected[1:]):
                if lo < n:
                    origins = ranges[::2, lo:hi]
                    assert (origins == origins[:, :1]).all()
        # Reordered reads put the second option after the decision.
        assert int(inputs.read_tiles[2]) == (1 if positions[1] == -2 else 2)


@pytest.mark.parametrize("mode", ["candidate", "compact", "persistent"])
def test_invariant_tree_attention_rebases_key_blocks(monkeypatch, isolated_triton_core, mode):
    """The leading 23 unrelated keys must not move the 104-key request's reductions."""
    pytest.importorskip("triton")
    from triton.runtime.interpreter import InterpretedFunction
    from flide.kernels import attention_tree as tree

    for module, names in (
        (tree.tl, ("zeros", "min", "max", "sum")),
        (tree, ("_attend_source", "_attend_full", "_attend_span_live", "_attention_tree_tiled",
                "_attention_tree_persistent")),
    ):
        for name in names:
            fn = getattr(module, name)
            if not isinstance(fn, InterpretedFunction):
                monkeypatch.setattr(module, name, InterpretedFunction(fn.fn))

    rng = torch.Generator().manual_seed(83)
    d = 256
    q = torch.randn(3, 1, d, generator=rng).half()
    k, v = torch.randn(2, 104, 1, d, generator=rng).half()

    def run(prefix):
        queries = torch.cat([q, q]) if prefix else q
        keys, values = (F.pad(x, (0, 0, 0, 0, prefix, 0)) for x in (k, v))
        n = len(queries)
        ranges = torch.zeros(10, n, dtype=torch.int32)
        ranges[1, :-3] = prefix
        ranges[0, -3:] = prefix
        ranges[1, -3:] = prefix + torch.tensor([100, 102, 104])
        out = torch.full_like(queries, float("nan"))
        kernel, blocks, tiles = tree._attention_tree_tiled, n, None
        if mode != "candidate":
            blocks = n // 3
            tiles = torch.tensor([blocks, *range(0, n + 1, 3)], dtype=torch.int32)
        if mode == "persistent":
            kernel, blocks = tree._attention_tree_persistent, 1
            tiles = F.pad(tiles, (0, 8), value=-1)  # stale capacity must be ignored
        kernel[(blocks, 1)](
            queries, keys, values, keys, values, torch.zeros(1, dtype=torch.int32), ranges, out,
            1.4426950408889634 / d**.5, n, 0, 0, *queries.stride()[:2], *keys.stride()[:2],
            *values.stride()[:2], 0, d, d, 0, d, d, *out.stride()[:2],
            G=1, D=d, PAGE_SIZE=64, BLOCK_M=128, BLOCK_N=64,
            SPAN0_PAGED=False, HAS_SPAN3=True, HAS_SPAN4=True, INVARIANT=True, TILES=tiles)
        assert out.isfinite().all()
        return out[-3:]

    torch.testing.assert_close(run(23), run(0), atol=0, rtol=0)


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_ZEV") or not torch.cuda.is_available(),
                    reason="requires CUDA and a standalone Zev checkpoint")
def test_zev_invariant_eager_and_replay(monkeypatch):
    from flide import settings
    from flide.runtime.engine import Engine

    monkeypatch.setattr(settings, "batch_invariant", True)
    eng = Engine(os.environ["FLIDE_TEST_ZEV"], format="zev", capture=512, budget=1024,
                 experimental_prefix_tree=True, session_min_tokens=128, session_cache_gb=0.5,
                 batch_invariant=True, session_mark_dtype="fp32", backbone_options={"cuda_graphs": True})
    graphs = eng.option_graphs

    red = _zev_graph_plan(eng, " red", 192)
    blue = _zev_graph_plan(eng, " blue", 129)
    longer = _zev_graph_plan(eng, " red", 256)
    assert longer.prefix[:192] == red.prefix

    def run(plans, cached=0, *, clear=False):
        if clear:
            eng.sessions.clear()
        before = graphs.replays
        outputs, stats = eng.run_plans(plans)
        assert stats["micro_batches"] == 1
        assert stats["tokens"] == sum(p.tokens for p in plans) - cached
        # Mixed 257 and cold 449 pad to 320 and 512. Hits still use their live rows.
        assert graphs.replays - before == int(eng.backbone.option_graphs is not None)
        eng.memory_manager.check_invariants()
        return [torch.tensor(o) for o in outputs]

    # Compare both schedules with the independent per-row candidate path.
    from flide.backbones.qwen35 import options

    assert graphs.graphs and all(inputs.tile_size for _, inputs, _, _ in graphs.graphs.values())
    eng.backbone.option_graphs = None
    with monkeypatch.context() as original:
        original.setattr(options, "_option_tiles", lambda *args: None)
        a, b, c = [run([p], clear=True)[0] for p in (red, blue, longer)]
    for runner in (None, graphs):
        eng.backbone.option_graphs = runner
        torch.testing.assert_close(run([red, blue], clear=True), [a, b], rtol=0, atol=0)
        cached = len(red.prefix) + len(blue.prefix)
        torch.testing.assert_close(run([blue, red], cached), [b, a], rtol=0, atol=0)
        torch.testing.assert_close(run([red], clear=True), [a], rtol=0, atol=0)
        torch.testing.assert_close(run([red, blue], 192), [a, b], rtol=0, atol=0)
        torch.testing.assert_close(run([longer], 192), [c], rtol=0, atol=0)

    # Compare a split request with independently planned questions in eager mode.
    req = request(**{f"q{i}": dict(type="noul", instructions=str(i)) for i in range(65)})
    plan = eng.format.plan(req)
    eng.backbone.option_graphs = None
    singles = [eng.format.plan(request(**{key: q})) for key, q in req.questions.items()]
    reference, _ = eng.run_plans(singles, budget=128)
    eng.backbone.option_graphs = graphs
    before = graphs.replays
    (outputs,), stats = eng.run_plans([plan], budget=256)
    assert stats["micro_batches"] > 1 and graphs.replays > before
    torch.testing.assert_close(torch.tensor(outputs), torch.tensor([o[0] for o in reference]), atol=0, rtol=0)
    response, _ = eng.format.finish(req, plan, outputs)
    assert list(response.answers) == list(req.questions)
    assert response.usage.output_tokens == 65
    eng.memory_manager.check_invariants()


# SPDX-License-Identifier: Apache-2.0
