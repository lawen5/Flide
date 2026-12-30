import os
import random
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from flide.backbones.qwen35.memory_spec import memory_spec

from flide.runtime.memory.block_pool import BlockPool
from flide.runtime.radix_arena import RadixKVArena
from flide.runtime.session import Entry, SessionCache


def make_pool(count=1, device="cpu", mark_dtype="fp32", final_only=True, page_size=64):
    # Each fixture checkpoint needs two recurrent blocks and one KV block.
    m = SimpleNamespace(num_v_heads=2, head_k_dim=128, head_v_dim=16, key_dim=4, value_dim=8,
                        conv1d=SimpleNamespace(weight=torch.empty(16, 1, 4)))
    bb = SimpleNamespace(layers=[SimpleNamespace(linear_attn=m)] * 2 +
                         [SimpleNamespace(self_attn=SimpleNamespace(head_dim=1))],
                         layer_types=["linear_attention"] * 2 + ["full_attention"],
                         _w=[{}, {}, {"heads": (1, 1)}], device=device, dtype=torch.bfloat16)
    total = count * 3 * (256 + 4096 * (2 if mark_dtype == "bf16" else 4))
    budget = BlockPool.plan(memory_spec(bb, mark_dtype), total, 128)
    cache = RadixKVArena(total + 64 * 4096, min_tokens=128, device=device, page_size=page_size,
                         page_bytes=None if final_only else 4096, final_only=final_only)
    manager = cache.init_memory_manager(budget)
    return BlockPool(memory_spec(bb, mark_dtype), manager, cache)


def test_pool_admission_and_reader_lifetime():
    pool = make_pool()
    assert pool.nbytes == pool.manager.budget.planned_bytes == 3 * (256 + 4096 * 4)
    assert pool._states[0].dtype == torch.float32
    assert pool._conv[0].dtype == torch.bfloat16
    address = pool._states[0].data_ptr()
    with ExitStack() as stack:
        with pool.prepare([(0, 256), (0, 512)], {}, stack) as io:
            assert list(io.marks) == [(0, 512)]
            mark, slot = io.marks[0, 512]
            pool._states[0][slot].fill_(42)
        with pytest.raises(RuntimeError, match="expired"):
            io.layer(0, [], None)
        entry = Entry(range(513), {512: mark}, {})
        pool.cache.insert(entry)
    with ExitStack() as stack:
        reads = pool.pin([(0, entry, 512), (1, entry, 512)], stack)
        assert reads[mark].ids.state_slots == mark.blocks
        with pool.manager.lookup(mark) as reader:
            with pytest.raises(PermissionError), reader.write():
                pass
        with pool.prepare([(0, 768)], reads, stack) as io:
            assert not io.marks
        assert pool.cache.peek(list(range(513)), require_mark=True) == 512
        pool.cache.clear()
        assert pool.manager.lookup(mark) is None
        with pool.prepare([(0, 768)], {}, stack) as io:
            assert not io.marks
        assert (pool._states[0][slot] == 42).all()
    with ExitStack() as stack, pool.prepare([(0, 768)], {}, stack) as io:
        assert io.marks[0, 768][1] == slot
        assert pool._states[0].data_ptr() == address
    assert pool.manager.stats()["pools"]["state_slots"]["free"] == pool.blocks
    pool.manager.check_invariants()


def test_pool_evict_and_failed_forward():
    pool = make_pool()
    with ExitStack() as stack:
        with pool.prepare([(0, 256)], {}, stack) as io:
            mark, slot = io.marks[0, 256]
        pool.cache.insert(Entry(range(257), {256: mark}, {}))
    for requests in ([(0, 0)], [(0, 256)] * 2):
        with pytest.raises(ValueError), ExitStack() as stack, pool.prepare(requests, {}, stack):
            pass
    assert pool.cache.peek(list(range(257)), require_mark=True) == 256
    with pytest.raises(RuntimeError, match="aborted"), ExitStack() as stack:
        with pool.prepare([(0, 512)], {}, stack) as io:
            assert io.marks[0, 512][1] == slot
            assert pool.manager.lookup(mark) is None
            raise RuntimeError("aborted")
    assert pool.manager.stats()["pools"]["state_slots"]["free"] == pool.blocks
    pool.manager.check_invariants()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and FLIDE_TEST_KNOWLINE pointing to KnowLine weights")
@pytest.mark.parametrize("tree,chunk,precision", [
    (False, 0, "auto"), (True, 0, "auto"), (False, 256, "auto"), (True, 0, "bf16"),
])
def test_pooled_forward_matches_tensor_snapshots(tree, chunk, precision, monkeypatch):
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.memory_profile import _payloads

    def engine(use_tree):
        return Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                      backbone_options={"cuda_graphs": False}, experimental_prefix_tree=use_tree, prefill_chunk=chunk,
                      session_cache_gb=0.5, session_min_tokens=128,
                      session_mark_dtype=precision)

    rng = random.Random(0)

    def tokens(n):
        return [rng.randrange(100, 30000) for _ in range(n)]

    def plan(prefix):
        return Plan(prefix, [tokens(7), tokens(9)], (Read(None),))

    # Build the dense oracle explicitly. A budget alone no longer selects
    # snapshot storage. The packed oracle needs arbitrary terminal cuts.
    with monkeypatch.context() as patch:
        def dense_workspace(self, budget):
            from flide.runtime.memory.workspace import LayerWorkspace, layer_bytes
            layout = self._memory_spec.workspace
            self.runtime_pool = None
            self.backbone.layer_workspace = LayerWorkspace(self.backbone.device, layer_bytes(layout, self.budget, 1),
                                                            layout=layout, packed_inputs=True)
        patch.setattr(Engine, "_init_planned_pool", dense_workspace)
        ref = engine(tree)
    if not tree:
        ref.sessions = SessionCache(1 << 29, min_tokens=128)
        ref.sessions.marks = lambda n, start=0: (n,) if start < n and n >= 128 else ()
    eng = engine(True)
    pool = eng.state_pool
    assert pool.mark_dtype == ("fp32" if precision == "auto" else precision)
    prefix = tokens(512)
    batch = [plan(prefix + tokens(320)), plan(prefix + tokens(320))]
    shared = prefix + tokens(256)
    rounds = ([batch, [plan(shared + tokens(320)), plan(shared + tokens(320))]] if tree else
              [[plan(prefix + tokens(48))], [*batch, plan(tokens(597))], [plan(prefix + tokens(1290))]])
    if not tree and not chunk:
        # The dense cache has no trie. Give it the same verified boundary
        # so both engines run identical GEMM shapes on the third round.
        dense_sessions = ref._sessions_for

        def with_fork(plans):
            sessions = dense_sessions(plans)
            if len(plans) == 3:
                sessions[0]["marks"] = (512, 832)
            return sessions

        monkeypatch.setattr(ref, "_sessions_for", with_fork)
    for index, plans in enumerate(rounds):
        mode = "batch" if tree else "packed"
        if index == 2 and not chunk:
            assert eng._session_peek(plans[0]) == ref._session_peek(plans[0]) == 512
        assert eng.forward(plans, mode=mode) == ref.forward(plans, mode=mode)
        if tree:
            assert eng.tree_way == "packed", index
        checked = 0
        if tree:
            pairs = ((a[0], b[0]) for a, b in zip(_payloads(ref.sessions), _payloads(eng.sessions), strict=True))
        else:
            pairs = []
            for entry in ref.sessions.entries.values():
                for expected, state in entry.states.items():
                    hit, pos = eng.sessions.match(entry.tokens[:expected])
                    assert pos == expected
                    pairs.append(({pos: state}, {pos: hit.states[pos]}))
        for orig, states in pairs:
            assert states.keys() == orig.keys()
            for pos, mark in states.items():
                with pool.manager.lookup(mark) as reader:
                    blocks = reader.ids.state_slots
                    for i, h in orig[pos]["S"].items():
                        slot = blocks[pool.layers[i]]
                        assert torch.equal(pool._states[i][slot], h)
                        assert torch.equal(pool._conv[i][slot], torch.cat(orig[pos]["conv"][i]).T)
                        checked += 1
        assert checked
    saved = pool.saved
    for p in rounds[-1]:
        assert eng.cost(p) == sum(map(len, p.suffixes))
    eng.forward(rounds[-1], mode=mode)
    assert pool.saved == saved
    assert pool.resumed and not pool.skipped
    if not chunk and eng.backbone.memory_profile:
        copies = eng.backbone.memory_profile.copies
        assert copies["gdn_snapshot"] == copies["conv_snapshot"] == 0
    eng.flush_caches()
    torch.cuda.synchronize()
    pool.manager.collect()
    pool.manager.check_invariants()
    assert pool.manager.stats()["pools"]["state_slots"]["free"] == pool.blocks


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and FLIDE_TEST_KNOWLINE pointing to KnowLine weights")
@pytest.mark.parametrize("tree", [False, True])
def test_small_budget_saturation(tree):
    from flide.runtime.engine import Engine, Plan, Read

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=True, session_cache_gb=0.054, session_min_tokens=128)
    pool = eng.state_pool
    for offset in (100, 200, 300):
        def run(length):
            plan = Plan(list(range(offset, offset + length)), [[10, 11]], (Read(None),))
            return eng.forward([plan], mode="batch" if tree else "packed")[0]

        run(560)
        assert pool.saved == offset // 100
        entry, pos = eng.sessions.match(list(range(offset, offset + 560)))
        idx = entry.states[pos].blocks[pool.layers[0]]
        before = pool._states[0][idx].clone(), pool._conv[0][idx].clone()
        assert run(880) == run(880)
        assert torch.equal(before[0], pool._states[0][idx])
        assert torch.equal(before[1], pool._conv[0][idx])
        assert pool.skipped and pool.resumed
        pool.manager.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pending_checkpoint_waits_on_consumer_stream():
    pool = make_pool(device="cuda")
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer), ExitStack() as stack:
        with pool.prepare([(0, 256)], {}, stack) as io:
            mark, slot = io.marks[0, 256]
            torch.cuda._sleep(30_000_000)
            pool._states[0][slot].fill_(42)
            pool._conv[0][slot].fill_(7)
        entry = Entry(range(257), {256: mark}, {})
        pool.cache.insert(entry)
    with torch.cuda.stream(consumer), ExitStack() as stack:
        reads = pool.pin([(0, entry, 256)], stack)
        pool.cache.clear()
        states = pool._states[0][reads[mark].ids.state_slots[0]].clone()
        conv = pool._conv[0][reads[mark].ids.state_slots[0]].clone()
    consumer.synchronize()
    producer.synchronize()
    assert (states == 42).all() and (conv == 7).all()
    pool.manager.collect()
    assert pool.manager.stats()["pools"]["state_slots"]["free"] == pool.blocks
    pool.manager.check_invariants()


def test_reclaim_idle_marks_above_markless_leaf():
    pool = make_pool(3, final_only=False)
    tree = pool.cache
    for tokens, positions in [(list(range(576)), (256, 512)), (list(range(512)) + [99] * 320, (768,))]:
        with ExitStack() as stack:
            with pool.prepare([(0, p) for p in positions], {}, stack) as io:
                marks = {p: io.marks[0, p][0] for p in positions}
            tree.insert_prefix(tokens, mark_states=marks)
    trunk, = tree.root.children.values()
    assert len(trunk.children) == 2 and len(trunk.mark_states) == 2
    with ExitStack() as stack, pool.prepare([(0, p) for p in (256, 512, 768)], {}, stack) as io:
        assert len(io.marks) == 3
        assert not trunk.mark_states
        assert tree.peek(list(range(577)), require_mark=True) == 0
        assert tree.peek(list(range(577))) == 576
    pool.manager.check_invariants()
    assert pool.manager.stats()["pools"]["state_slots"]["free"] == pool.blocks


@pytest.mark.parametrize("case", ["terminal", "leaf", "existing", "extension", "reserved"])
@pytest.mark.parametrize("after_publish", [False, True])
def test_second_publication_failure_rolls_back(monkeypatch, case, after_publish):
    pool = make_pool(2, final_only=case == "terminal")
    cache = pool.cache
    if case in ("existing", "extension"):
        cache.insert_prefix(range(512 if case == "existing" else 256))
    before = (cache.used, set(cache.free_pages))
    calls = 0
    publish = pool.manager.publish

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            if after_publish:
                assert publish(*args, **kwargs)
            raise RuntimeError("injected failure")
        return publish(*args, **kwargs)

    monkeypatch.setattr(pool.manager, "publish", fail_second)
    with pytest.raises(RuntimeError, match="injected failure"), ExitStack() as stack:
        with pool.prepare([(0, 256), (0, 512)], {}, stack) as io:
            marks = {p: io.marks[0, p][0] for p in (256, 512)}
        if case == "reserved":
            pages = cache.reserve_pages(8)
            cache.insert_prefix(range(512), pages=pages, pages_reserved=True, mark_states=marks)
        else:
            cache.insert(Entry(range(512), marks, {}))
    assert pool.manager.stats()["cache_entries"] == 0
    assert pool.saved == 0
    assert cache.match(list(range(513))) == (None, 0)
    if case == "terminal":
        # Logical IDs are minted lazily. All eight must be reusable on rollback.
        assert cache.used == before[0] and sorted(cache.free_pages) == list(range(1, 9))
    else:
        assert (cache.used, set(cache.free_pages)) == before
    cache.clear()
    pool.manager.check_invariants()
    assert pool.manager.stats()["pools"]["state_slots"]["free"] == pool.blocks


def test_internal_reclaim_respects_pins_and_live_readers():
    pool = make_pool(2, final_only=False)
    tree = pool.cache
    with ExitStack() as stack:
        with pool.prepare([(0, 256), (0, 512)], {}, stack) as io:
            marks = {p: io.marks[0, p][0] for p in (256, 512)}
        trunk = tree.insert_prefix(range(512), mark_states=marks)
    tree.insert_prefix(range(576))
    handle = tree.match_and_pin(range(512), require_mark=True)
    assert not tree.evict_state()
    tree.unpin_on_event(handle)
    with pool.manager.lookup(marks[256]) as reader:
        assert tree.evict_state()
        assert trunk.mark_states == {256: marks[256]}
        assert not tree.evict_state()
        assert reader.read_only
    assert tree.evict_state()
    assert not tree.evict_state()
    assert pool.manager.stats()["pools"]["state_slots"]["free"] == pool.blocks
    pool.manager.check_invariants()

def test_direct_branches_compact_prefix_slots_and_preserve_checkpoints():
    from flide.backbones.pack import Job, pack
    from flide.backbones.qwen35.decoder import Qwen35
    from flide.formats.base import Read
    from flide.runtime.schedule import Piece, group, levels

    pool = make_pool()
    prefix = list(range(128))
    with ExitStack() as stack:
        with pool.prepare([(0, 128)], {}, stack) as io:
            mark = io.marks[0, 128][0]
        entry = Entry(prefix, {128: mark}, {})
        pool.cache.insert(entry)
    hit = Job(prefix, [[7], [8, 9]], [(Read(None),)] * 2, start=128, resume=entry)
    partial = Job(prefix + [17, 18], [[10]], [(Read(None),)], start=128, resume=entry, marks=(129, 130))
    cold = Job([23, 24], [[11]], [(Read(None),)])
    jobs = [hit, partial, cold, hit]
    assert list(map(levels, jobs)) == [0, 2, 1, 0]
    pieces = [Piece(j, list(range(len(job.suffixes))), job) for j, job in enumerate(jobs)]
    assert len(group(pieces, 128, slots=3)) == 1

    with ExitStack() as stack:
        b = pack(jobs, "cpu", indexed_context=True)
        reads = pool.pin(b.resumes, stack)
        with pool.prepare([], reads, stack) as io:
            b.cache["state_io"] = io
            lay = Qwen35._gdn_layout(b)
            assert lay["direct_branches"]
            assert lay["levels"] == (2, 1)
            assert lay["first"].tolist() == [0, -1]
            assert lay["saves"] == [(1, 129, 0), (1, 130, 2)]
            # Parent of the second live level, then six branch sources.
            assert lay["h0"].tolist() == [0, 0, 0, -3, -2, 0, 0]
            assert lay["cu"].tolist() == [0, 1, 3, 4, 5, 7, 8, 9, 10, 12]


def test_dense_resume_reuses_single_state_and_zeros_only_cold_slot():
    from flide.backbones.qwen35.gdn_io import dense_resume

    state = torch.randn(2, 4, 8)
    parts = [torch.randn(n, 4) for n in (4, 4, 8)]
    entry = Entry(range(8), {8: {"S": {0: state}, "conv": {0: parts}}}, {})
    resumes = [(0, entry, 8)]
    p = torch.empty(0)
    from flide.runtime.memory_profile import MemoryProfile

    profile = MemoryProfile()
    initial, history = dense_resume(0, resumes, p, 16, cold=False, profile=profile)
    assert profile.copies["conv_restore"] == history.nbytes
    assert profile.copies["gdn_restore"] == 0
    assert initial.shape == (1, *state.shape)
    assert initial.data_ptr() == state.data_ptr()
    assert torch.equal(history, torch.cat(parts).T)
    initial, history = dense_resume(0, resumes, p, 16, cold=True, profile=profile)
    assert profile.copies["conv_restore"] == 2 * history.nbytes
    assert profile.copies["gdn_restore"] == state.nbytes
    assert torch.equal(initial[0], state)
    assert not initial[1].count_nonzero()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
def test_mixed_kv_and_state_match_dense_with_interior_save():
    from flide.backbones.pack import Job, pack
    from flide.formats.base import FINAL, Read
    from flide.runtime.engine import Engine

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 backbone_options={"cuda_graphs": False}, experimental_prefix_tree=True, budget=1024,
                 session_cache_gb=0.5, session_min_tokens=128)
    bb, pool = eng.backbone, eng.state_pool
    prefix = list(range(128))

    def job(tail, entry=None, marks=()):
        return Job(prefix + tail, [[15, 16]], [(Read(None),)], start=128 if entry else 0, resume=entry, marks=marks)

    seed = pack([job([], marks=(128,))], bb.device)
    bb.forward(seed)
    dense = Entry(prefix, **seed.saved[0])
    with ExitStack() as stack:
        seed = pack([job([], marks=(128,))], bb.device, indexed_context=True)
        with pool.prepare([(0, 128)], {}, stack) as io:
            seed.cache["state_io"] = io
            bb.forward(seed)
        pooled = Entry(prefix, **seed.saved[0])
        pool.cache.insert(pooled)

    def batch(source):
        return pack([job([201, 202, 203], source, (130,)), job([], dense), job([204])], bb.device)

    ref = batch(dense)
    expected = bb.forward(ref)[FINAL]
    mixed = batch(pooled)
    with ExitStack() as stack:
        reads = pool.pin(mixed.resumes, stack)
        with pool.prepare([(0, 130)], reads, stack, resumes=mixed.resumes) as io:
            mixed.cache["state_io"] = io
            assert torch.equal(bb.forward(mixed)[FINAL], expected)
            assert io.block_table is not None and io.staged_rows == mixed.n_tokens + 128
            assert io.external == [(dense, 128, mixed.n_tokens)]
            mark = mixed.saved[0]["states"][130]
            for i, pair in ref.saved[0]["kv"].items():
                for src, dest in zip(pair, pool.kv[i]):
                    blocks = list(mark.blocks[len(pool.layers):])
                    assert torch.equal(src[:130], dest[blocks].flatten(0, 1)[:130])
            state = ref.saved[0]["states"][130]
            for i, s in state["S"].items():
                slot = io.physical(i, mark)
                assert torch.equal(s, pool._states[i][slot])
                assert torch.equal(torch.cat(state["conv"][i]).T, pool._conv[i][slot])


@pytest.mark.parametrize("page_size", [16, 64])
def test_bf16_pool_storage_and_mixed_resume(page_size):
    pool = make_pool(page_size=page_size, mark_dtype="bf16")
    assert pool.nbytes == pool.manager.budget.planned_bytes == 3 * (256 + 4096 * 2)
    assert pool._states[0].dtype == torch.bfloat16
    assert pool.stats()["mark_dtype"] == "bf16"
    with ExitStack() as stack, pool.prepare([], {}, stack) as io:
        state = torch.full_like(pool._states[0][0], 1.0001, dtype=torch.float32)
        transient = {"S": {0: state}, "conv": {0: [torch.zeros(16, 4)]}}
        resumes = [(0, Entry(range(257), {256: transient}, {}), 256)]
        io.resume_ids(resumes)
        io.writes = None
        initial, _, _ = io.layer(0, resumes, torch.empty(0))
        assert initial.dtype == torch.float32
        assert torch.equal(initial[0], state)


@pytest.mark.parametrize("page_size", [16, 64])
def test_terminal_admission_and_partial_page_match(page_size):
    pool = make_pool(4, page_size=page_size, final_only=True)
    cache = pool.cache
    cache.min_tokens = 1024
    assert cache.marks(1023) == ()
    assert cache.marks(1024) == (1024,)
    assert cache.marks(1031) == (1031,)
    assert cache.marks(1031, 1031) == ()
    for n in (1024, 1031, 1033):
        with ExitStack() as stack:
            with pool.prepare([(0, n)], {}, stack) as io:
                mark, _ = io.marks[0, n]
            cache.insert(Entry(list(range(n)), {n: mark}, {}))
        assert cache.match(list(range(n)))[1] == n
        assert cache.match(list(range(n + 100)))[1] == n
    assert cache.match(list(range(1031)) + [12345] * 4)[1] == 1031
    assert cache.match(list(range(1030)) + [12345] * 4)[1] == 1024
    cache.clear()
    assert cache.match(list(range(1100)))[1] == 0


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
def test_terminal_exact_hit_runs_only_questions(monkeypatch):
    from flide import settings
    monkeypatch.setattr(settings, "batch_invariant", True)
    monkeypatch.setenv("FLIDE_MEMORY_PROFILE", "1")
    from flide.runtime.engine import Engine, Plan, Read

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=True, session_cache_gb=0.5, batch_invariant=True)
    assert eng.sessions.min_tokens == 1024
    def plan(length, offset):
        return Plan(list(range(offset, offset + length)), [[10, 11], [22, 23, 24]], (Read(None),))

    plans = [plan(1023, 100), plan(1024, 200), plan(1071, 300)]
    cold, _ = eng.run_plans(plans)
    assert eng.state_pool.saved == 2
    assert eng.cost(plan(1100, 300)) == 1105  # invariant mode cannot move chunk boundaries
    assert [eng.cost(p) for p in plans] == [1028, 5, 5]
    warm, stats = eng.run_plans(plans)
    assert stats["tokens"] == 1038
    assert warm == cold
    profile = eng.backbone.memory_profile
    assert profile.peaks["gdn_states"] > 0
    profile.peaks["gdn_states"] = 0
    assert eng.run_plans(plans[1:])[0] == cold[1:]
    assert profile.peaks["gdn_states"] == 0
    assert eng.state_pool.saved == 2

    eng.flush_caches()
    eng.run_plans([plans[1], plans[1]])
    assert eng.state_pool.saved == 3


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
@pytest.mark.parametrize("budget", [None, "auto", 0.5])
def test_auto_state_capacity(budget, monkeypatch):
    from flide.runtime.engine import Engine, Plan, Read

    # Bound the automatic budget on shared GPU hosts. Exercise both explicit and measured totals.
    total = 512 << 20
    monkeypatch.setattr("flide.runtime.memory.capacity.DeviceProfile.available", lambda self, keep=0: total)
    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=True, **({} if budget is None else {"session_cache_gb": budget}))
    pool = eng.state_pool
    profile = eng.pool_profile
    assert profile["budget_bytes"] == total
    assert profile["prefix_caching"] and isinstance(eng.sessions, RadixKVArena)
    eng.warmup()
    assert not pool.saved and not pool.resumed
    assert profile["mode"] == ("manual" if budget == 0.5 else "auto")
    assert profile["transient_peak_bytes"] > 0
    assert (profile["safety_bytes"] == 0) == (budget == 0.5)
    assert profile["allocator"] == "torch"
    ws = eng.backbone.layer_workspace
    assert profile["cache_bytes"] == pool.nbytes == pool.storage.nbytes
    assert profile["workspace_bytes"] == ws.storage.nbytes
    assert profile["committed_bytes"] == pool.nbytes + ws.storage.nbytes
    assert 0 <= total - profile["committed_bytes"] < pool.block_bytes
    assert profile["workspace_growths"] > 0 and ws.locked
    assert ws.operator_allocations is None  # No allocator polling on the serving path.
    assert profile["operator_allocations"]["_gated_delta"]["calls"] == len(pool.layers)
    assert profile["operator_allocations"]["_attention_fused"]["calls"] == len(pool.kv)
    assert max(profile["operator_peak_bytes"].values()) == profile["workspace_peak_bytes"]
    arena_ptr = pool.arena.data_ptr()
    assert pool.storage.data_ptr() == arena_ptr
    assert ws.storage.untyped_storage().data_ptr() != pool.storage.untyped_storage().data_ptr()
    assert pool.capacity > 7
    assert pool.nbytes == eng.sessions.budget <= total
    plan = Plan(list(range(1071)), [[10, 11]], (Read(None),))
    eng.run_plans([plan])
    assert eng.cost(plan) == 2
    stats = pool.stats()
    assert stats["mode"] == "unified"
    assert eng.runtime_pool is pool is eng.backbone.layer_workspace.pool
    assert eng.backbone.layer_workspace.borrowed > 0
    assert stats["avg_saved_prefix_tokens"] == 1071
    assert 1071 * 12288 <= stats["kv_used_bytes"] < 1071 * 12288 + pool.block_bytes
    eng.run_plans([plan])
    assert pool.arena.data_ptr() == arena_ptr


def make_unified_pool(blocks=10, *, page_size=64):
    m = SimpleNamespace(num_v_heads=2, head_k_dim=2, head_v_dim=4, key_dim=4, value_dim=8,
                        conv1d=SimpleNamespace(weight=torch.empty(16, 1, 4)))
    bb = SimpleNamespace(layers=[SimpleNamespace(linear_attn=m)] * 2 +
                         [SimpleNamespace(self_attn=SimpleNamespace(head_dim=4))],
                         layer_types=["linear_attention"] * 2 + ["full_attention"],
                         _w=[{}, {}, {"heads": (1, 1)}], device="cpu", dtype=torch.bfloat16)
    total = blocks * 256
    cache = RadixKVArena(total, min_tokens=1, page_size=page_size, final_only=True)
    budget = BlockPool.plan(memory_spec(bb, "fp32"), total, 1)
    mgr = cache.init_memory_manager(budget)
    pool = BlockPool(memory_spec(bb), mgr, cache)
    return pool, cache, mgr


@pytest.mark.parametrize("page_size", [16, 64])
def test_pool_usage_and_token_hit_rate(page_size):
    from flide.runtime.diagnostics import diagnostics

    pool, cache, mgr = make_unified_pool(page_size=page_size)
    engine = SimpleNamespace(backbone=SimpleNamespace(device="cpu"), state_pool=pool,
                             sessions=cache, memory_manager=mgr)

    def check(active, cached, free, rate):
        stats = diagnostics(engine)["memory"]["state_pool"]
        assert stats["total_blocks"] == stats["blocks"] == active + cached + free == 10
        assert (stats["active_blocks"], stats["cached_blocks"], stats["free_blocks"]) == (active, cached, free)
        assert stats["usage"] == active / 10
        assert stats["prefix_hit_rate"] == rate

    prefix = [7] * 64
    check(0, 0, 10, 0.0)
    assert cache.match(prefix)[1] == 0
    with ExitStack() as stack:
        with pool.prepare([(0, 64)], {}, stack) as io:
            mark = io.marks[0, 64][0]
            check(6, 0, 4, 0.0)
        cache.insert(Entry(prefix, {64: mark}, {}))
    check(0, 6, 4, 0.0)
    assert cache.peek(prefix) == 64
    assert cache.match(prefix + [8] * 64)[1] == 64
    assert cache.stats()["queried_tokens"] == 192
    with mgr.lookup(mark), mgr.lookup(mark):
        check(6, 0, 4, 64 / 192)
    check(0, 6, 4, 64 / 192)
    assert cache.match(prefix)[1] == 64
    cache.clear()
    check(0, 0, 10, 128 / 256)


def test_chunk_cold_restart_does_not_count_unused_prefix():
    from flide.runtime.engine import Engine, Plan, Read

    pool, cache, _ = make_unified_pool(blocks=12)
    eng = Engine.__new__(Engine)
    eng.backbone = SimpleNamespace(device="cpu")
    eng.state_pool, eng.sessions = pool, cache
    eng.experimental_prefix_tree, eng.prefill_chunk = True, 64
    prefix = [7] * 64
    with ExitStack() as stack:
        with pool.prepare([(0, 64)], {}, stack) as io:
            mark = io.marks[0, 64][0]
        cache.insert(Entry(prefix, {64: mark}, {}))
    # All 12 blocks fit a cold 160-token request, but not a pinned source as well.
    plan = Plan(prefix + [8] * 96, [[9]], (Read(None),))
    assert cache.peek_state(plan.prefix) is mark
    assert eng._sessions_for([plan])[0]["start"] == 0
    assert cache.queried_tokens == 160
    assert pool.stats()["prefix_hit_rate"] == 0.0


@pytest.mark.parametrize("page_size", [16, 64])
def test_unified_blocks_change_roles_and_pin_whole_entry(page_size):
    pool, cache, mgr = make_unified_pool(page_size=page_size)
    assert pool.rows == 16
    assert pool.storage.data_ptr() == pool.kv[2][0].data_ptr() == pool._states[0].data_ptr()

    def save(pos, token):
        with ExitStack() as stack:
            with pool.prepare([(0, pos)], {}, stack) as io:
                if not io.marks:
                    return None
                mark, _ = io.marks[0, pos]
            cache.insert(Entry([token]*pos, {pos: mark}, {}))
        mgr.check_invariants()
        return mark

    long = save(128, 1)
    assert pool.stats()["free_blocks"] == 0
    assert save(129, 9) is None  # oversize request must not flush the cache
    with ExitStack() as stack:
        entry, pos = cache.match([1]*128)
        pool.pin([(0, entry, pos)], stack)
        assert save(8, 2) is None
        assert mgr.state("state_slots", long.blocks[-1]).value == "sealed"
    small = [save(8, t) for t in (2, 3, 4)]
    assert mgr.lookup(long) is None
    assert set(long.blocks[2:]) & {b for mark in small for b in mark.blocks[:2]}
    assert pool.stats()["state_blocks"] == 6
    assert pool.stats()["kv_blocks"] == 3
    assert cache.used == 9 * 256
    with ExitStack() as stack:
        entry, pos = cache.match([2]*8)
        pool.pin([(0, entry, pos)], stack)
        assert save(128, 5) is None
        assert pool.stats()["cached_entries"] == 3
    assert save(128, 5) is not None
    assert cache.match([5]*128)[1] == 128
    cache.clear()
    assert pool.stats()["free_blocks"] == 10
    mgr.check_invariants()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
@pytest.mark.parametrize("tree,chunk,precision", [(False, 0, "fp32"), (True, 0, "bf16"), (False, 256, "fp32"), (False, 0, "bf16")])
def test_shared_matches_unshared_checkpoints(tree, chunk, precision, monkeypatch):
    if not tree and precision == "bf16":
        monkeypatch.setenv("FLIDE_ATTENTION", "triton")
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.memory_profile import _payloads

    monkeypatch.setenv("FLIDE_MEMORY_PROFILE", "1")
    def engine():
        return Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                      experimental_prefix_tree=True, prefill_chunk=chunk,
                      session_cache_gb=0.5, session_min_tokens=128, session_mark_dtype=precision)
    ref, eng = engine(), engine()
    # Keep independent KV copies in the reference engine.
    prepare = ref.state_pool.prepare
    def independent(*args, **kwargs):
        return prepare(*args, **{**kwargs, "resumes": (), "tree": None})
    monkeypatch.setattr(ref.state_pool, "prepare", independent)
    pool = eng.state_pool
    def plan(pre):
        return Plan(pre, [[45, 32, 20], [88, 92]], (Read(None),))

    common = list(range(512))
    a = common + [37]*255
    b = common + [77]*147
    rounds = [[plan(a), plan(b)], [plan(common+[99]*150), plan(common+[93]*200)],
              [plan(a), plan(b+[123]), plan([65]*500)], [plan(b+[123])]]
    seen_shared = False
    for step, plans in enumerate(rounds):
        mode = "batch" if tree else "packed"
        got, want = eng.forward(plans, mode=mode), ref.forward(plans, mode=mode)
        for (states, _), (expected, _) in zip(_payloads(eng.sessions), _payloads(ref.sessions), strict=True):
            assert states.keys() == expected.keys()
            for pos, mark in states.items():
                seen_shared |= mark.shared_blocks > 0
                for i, j in pool.layers.items():
                    idx = expected[pos].blocks[j]
                    assert torch.equal(pool._states[i][mark.blocks[j]], ref.state_pool._states[i][idx]), (step, pos, i)
                    assert torch.equal(pool._conv[i][mark.blocks[j]], ref.state_pool._conv[i][idx]), (step, pos, i)
                pages = torch.tensor(mark.blocks[len(pool.layers):], device=pool.device)
                ref_pages = torch.tensor(expected[pos].blocks[len(pool.layers):], device=pool.device)
                for i, pair in pool.kv.items():
                    for x, y in zip(pair, ref.state_pool.kv[i]):
                        assert torch.equal(x[pages].flatten(0, 1)[:pos],
                                           y[ref_pages].flatten(0, 1)[:pos]), (step, pos, i)
        assert got == want, step
        pool.manager.check_invariants()
    assert pool.resumed and seen_shared
    if tree:
        assert pool.stats()["kv_saved_blocks"] > 0
    if not chunk:
        copies = eng.backbone.memory_profile.copies
        assert copies["kv_restore"] == copies["kv_snapshot"] == 0

@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("length", [64, 67])
def test_kv_fork_tail_and_eviction(page_size, length):
    # Two private states per mark and 16 KV rows per block. The budget
    # cannot fit even two of the three checkpoints without sharing.
    pool, cache, mgr = make_unified_pool(page_size=page_size, blocks=12 + int(length > 64))
    prefix = [11] * length
    with ExitStack() as stack:
        with pool.prepare([(0, length)], {}, stack) as io:
            parent = io.marks[0, length][0]
        cache.insert(Entry(prefix, {length: parent}, {}))
    with ExitStack() as stack:
        entry, pos = cache.match(prefix)
        assert pos == length
        resumes = [(i, entry, pos) for i in range(2)]
        reads = pool.pin(resumes, stack)
        with pool.prepare([(0, 80), (1, 80)], reads, stack, resumes=resumes) as io:
            children = [io.marks[i, 80][0] for i in range(2)]
            assert all(m.shared_blocks == 4 for m in children)
            assert all(m.blocks[2:6] == parent.blocks[2:6] for m in children)
            assert len({m.blocks[-1] for m in children} | set(parent.blocks)) == len(parent.blocks) + 2
            segments = [[(pos, 80, i * (80 - pos))] for i in range(2)]
            batch = SimpleNamespace(ctx={"segments": segments}, resumes=resumes)
            io.indexed = True
            io.packed(batch)
            dst = io.slot_mapping
            for j, child in enumerate(children):
                assert io.block_table[2+j*5:2+(j+1)*5].tolist() == list(child.blocks[2:])
            assert len(dst) == len(dst.unique()) == 2 * (80 - length)
            assert io.source_runs is None and io.first_row == 0
            assert not set((dst // pool.rows).tolist()).intersection(parent.blocks)
        for i, m in enumerate(children):
            cache.insert(Entry(prefix + [i+20]*(80-length), {80: m}, {}))
    assert pool.stats()["kv_saved_blocks"] == 8
    assert pool.stats()["cached_blocks"] == pool.blocks
    with mgr.lookup(children[0]), mgr.lookup(children[1]):
        # Each child has seven blocks, including four shared with its sibling.
        stats = pool.stats()
        assert stats["active_blocks"] == 10
        assert stats["cached_blocks"] == pool.blocks - 10
        assert stats["usage"] == 10 / pool.blocks
    assert cache.used == pool.nbytes
    assert cache.evict_state()
    assert pool.stats()["kv_saved_blocks"] == 4
    assert cache.used == (pool.blocks - pool.stats()["free_blocks"]) * pool.block_bytes
    mgr.check_invariants()
    cache.clear()
    assert cache.used == cache.shared_kv_bytes == 0
    assert pool.stats()["free_blocks"] == pool.blocks
    mgr.check_invariants()


def test_shared_kv_survives_parent_eviction_and_aborted_publication(monkeypatch):
    pool, cache, mgr = make_unified_pool(blocks=14)
    prefix = [1]*64
    with ExitStack() as stack:
        with pool.prepare([(0, 64)], {}, stack) as io:
            parent = io.marks[0, 64][0]
        cache.insert(Entry(prefix, {64: parent}, {}))
    with ExitStack() as stack:
        entry, pos = cache.match(prefix)
        roots = [(0, entry, pos), (1, entry, pos)]
        reads = pool.pin(roots, stack)
        with pool.prepare([(0, 80), (1, 80)], reads, stack, resumes=roots) as io:
            good, bad = (io.marks[i, 80][0] for i in range(2))
        cache.insert(Entry(prefix + [2]*16, {80: good}, {}), parent=entry)
        publish = mgr.publish

        def fail_after_publish(key, writer):
            assert publish(key, writer)
            raise RuntimeError("injected")

        monkeypatch.setattr(mgr, "publish", fail_after_publish)
        with pytest.raises(RuntimeError, match="injected"):
            cache.insert(Entry(prefix + [3]*16, {80: bad}, {}))
        assert cache.shared_kv_bytes == 4 * pool.block_bytes
        assert mgr.lookup(bad) is None
    with mgr.lookup(good) as reader:
        # A live child pins shared KV, but its idle parent can be evicted.
        assert cache.evict_state()
        assert mgr.lookup(parent) is None and cache.shared_kv_bytes == 0
        assert reader.ids.state_slots[2:6] == parent.blocks[2:]
        cache.clear()
        assert pool.stats()["free_blocks"] == pool.blocks - len(good.blocks)
    assert pool.stats()["free_blocks"] == pool.blocks
    mgr.check_invariants()


def test_active_workspace_and_cache_have_independent_storage():
    from flide.runtime.memory.workspace import LayerWorkspace, reuse_workspace

    pool, cache, mgr = make_unified_pool(blocks=24)

    class Decoder:
        layer_workspace = LayerWorkspace(pool.device, pool.nbytes, pool, ((16, 32, 0),))

        @reuse_workspace
        def layer(self, scratch=torch):
            tmp = scratch.empty(16, device=pool.device, dtype=torch.float32)
            tmp.fill_(7)
            return tmp.data_ptr()

    bb = Decoder()
    ws = bb.layer_workspace
    with ExitStack() as stack:
        with ws.borrow(8, 1):
            first = bb.layer()
            assert bb.layer() == first == ws.storage.data_ptr() != pool.storage.data_ptr()
            with pool.prepare([(0, 64)], {}, stack) as io:
                mark = io.marks[0, 64][0]
                assert min(mark.blocks) == 0
                pool.storage[list(mark.blocks)] = 23
                assert bb.layer() == first
            cache.insert(Entry([1]*64, {64: mark}, {}))
        assert pool.stats()["free_blocks"] == pool.blocks - len(mark.blocks)
    with pytest.raises(RuntimeError, match="abort"), ws.borrow(8, 1):
        assert bb.layer() == first
        raise RuntimeError("abort")
    assert pool.storage[list(mark.blocks)].eq(23).all()
    assert pool.stats()["free_blocks"] == pool.blocks - len(mark.blocks)
    cache.clear()
    assert pool.stats()["free_blocks"] == pool.blocks
    mgr.check_invariants()


@pytest.mark.parametrize("page_size", [16, 64])
def test_runtime_priority_preserves_pinned_checkpoint(page_size):
    pool, cache, mgr = make_unified_pool(page_size=page_size, blocks=13)
    entries = []
    for token in (1, 2):
        with ExitStack() as stack:
            with pool.prepare([(0, 64)], {}, stack) as io:
                mark = io.marks[0, 64][0]
            entry = Entry([token]*64, {64: mark}, {})
            cache.insert(entry)
            entries.append(entry)
    assert pool.stats()["free_blocks"] == 1
    with ExitStack() as stack:
        pool.pin([(0, entries[0], 64)], stack)
        assert pool._reserve(8) is None
        assert pool.stats()["cached_entries"] == 2
        with pool._reserve(7) as active:
            assert set(active.ids.state_slots) == set(range(6, 13))
            assert pool.stats()["cached_entries"] == 1
            assert cache.match([1]*64)[1] == 64
            assert cache.match([2]*64)[1] == 0
            mgr.check_invariants()
    assert pool.stats()["free_blocks"] == 7
    cache.clear()
    assert pool.stats()["free_blocks"] == pool.blocks
    mgr.check_invariants()


def test_locked_workspace_never_spills():
    from flide.runtime.memory.workspace import LayerWorkspace, WorkspaceCapacityError

    pool, _, mgr = make_unified_pool(blocks=24)
    ws = LayerWorkspace(pool.device, pool.nbytes, pool, ((16, 32, 8),))
    assert ws.token_limit(pool.nbytes, 1, 128) == 62
    with pytest.raises(WorkspaceCapacityError, match="limit"), ws.borrow(63, 1, 128):
        pytest.fail("oversize context was admitted")
    with pool._reserve(pool.blocks), ws.borrow(8, 1):
        assert pool.stats()["free_blocks"] == 0
    with ws.borrow(8, 1):
        with pytest.raises(WorkspaceCapacityError, match="slice"):
            ws.empty(ws.storage.nbytes + 1, device=pool.device, dtype=torch.uint8)
    assert ws.stats()["fallback_allocations"] == 0
    assert pool.stats()["free_blocks"] == pool.blocks
    mgr.check_invariants()


def test_required_history_waits_for_retiring_lease_only_under_pressure():
    pool, _, mgr = make_unified_pool(blocks=24)
    pool.cache = None
    class Fence:
        ready = False
        polls = 0

        def query(self):
            self.polls += 1
            self.ready = self.polls >= 5
            return self.ready

        def synchronize(self):
            pytest.fail("must not synchronize the submission thread")

    fence = Fence()
    pool._reserve(16).release(event=fence)
    stats = pool.stats()
    assert stats["prefix_hit_rate"] == 0.0
    assert stats["active_blocks"] == 16 and stats["usage"] == 16 / 24
    with ExitStack() as active:
        with pool.prepare([(0, 96)], {}, active, required=True):
            assert not fence.ready
            assert pool.stats()["usage"] == 1.0
        with pool.prepare([(0, 224)], {}, active, required=True):
            assert fence.ready
    assert pool.stats()["usage"] == 0.0
    mgr.check_invariants()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine")
def test_oversize_branch_preserves_prefix_cache():
    from flide.runtime.engine import Engine, Plan, Read

    for gib in (.05, .071):
        eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                     experimental_prefix_tree=True, session_cache_gb=gib, prefill_chunk=256)
        pool = eng.state_pool
        prefix = list(range(1024))
        short = Plan(prefix, [[11, 21]], (Read(None),))
        eng.run_plans([short])
        assert eng.cost(short) == 2
        ws = eng.backbone.layer_workspace
        assert pool.storage.nbytes + ws.storage.nbytes <= gib * 2**30
        assert pool.storage.untyped_storage().data_ptr() != ws.storage.untyped_storage().data_ptr()
        assert eng.run_plans([short])[1]["tokens"] == 2
        if gib == .071:
            from flide.runtime.memory.budget import WorkspaceCapacityError

            large = Plan(prefix[:700], [[1]*1100], (Read(None),))
            for run in (eng.admit_round, eng.run_plans):
                with pytest.raises(WorkspaceCapacityError, match="limit"):
                    run([large])
                assert eng.cost(short) == 2
        pool.manager.check_invariants()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine")
def test_serial_and_mixed_forks_and_hit_graphs(monkeypatch):
    from flide import settings
    from flide.runtime.engine import Engine, Plan, Read

    monkeypatch.setattr(settings, "batch_invariant", False)
    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=8,
                 experimental_prefix_tree=True, session_cache_gb=.5, backbone_options={"cuda_graphs": True})
    graphs, eng.hit_graphs = eng.hit_graphs, None
    assert 2 in graphs.graphs
    plans = [Plan(list(range(2048)) + [i]*128, [[7, i]], (Read(None),)) for i in range(4)]
    for p in plans[:2]:
        eng.forward([p], mode="batch")
    assert eng._session_peek(plans[3]) == 2048
    eng.flush_caches()
    hot = Plan([91]*1024, [[78]], (Read(None),))
    eng.forward([hot], mode="batch")
    mixed = eng.forward([hot] + plans[:3], mode="batch")[0]
    assert eng._session_peek(plans[3]) == 2048
    assert mixed[0] == eng.forward([hot], mode="packed")[0][0]
    # A graph must reload both address tables and the live tokens.
    expected = [eng.run_plans([p])[0] for p in plans[:2]]
    eng.hit_graphs = graphs
    for i in [0, 0, 1, 0]:
        if i == 1:
            # Reuse the input region for a different shape between graph replays.
            eng.run_plans([Plan([31]*91, [[11]*7], (Read(None),))])
        assert eng.run_plans([plans[i]])[0] == expected[i]
    assert eng.hit_graphs.replays == 4
    eng.memory_manager.check_invariants()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine")
@pytest.mark.parametrize("precision", ["fp32", "bf16", None])
def test_append_prefill_short_tail_and_private_state(precision, monkeypatch):
    from flide.runtime.engine import Engine, Plan, Read

    monkeypatch.setenv("FLIDE_MEMORY_PROFILE", "1")
    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=bool(precision), session_mark_dtype=precision or "auto",
                 prefill_chunk=256, session_cache_gb=.5)
    plan = Plan(list(range(1025)), [[45, 32, 20]], (Read(None),))
    got = eng.run_plans([plan])[0]
    pool = eng.runtime_pool
    assert pool.chunk_tokens == 1024 and pool.chunk_fallbacks == 0
    copies = eng.backbone.memory_profile.copies
    assert copies["kv_restore"] == copies["kv_snapshot"] == 0
    if precision:
        assert eng.cost(plan) == 3
    else:
        assert eng.sessions is eng.state_pool is pool.cache is None
        assert eng.cost(plan) == plan.tokens
        assert eng.pool_profile["mode"] == "manual" and eng.pool_profile["budget_bytes"] == 512 << 20
        torch.cuda.synchronize()
        pool.manager.collect()
        assert pool.stats()["free_blocks"] == pool.blocks > 0
    eng.flush_caches()
    # Only an engine without a pool may use the dense reference path.
    with monkeypatch.context() as patch:
        patch.setattr(eng.backbone, "layer_workspace", None)
        patch.setattr(eng, "state_pool", None)
        patch.setattr(eng, "sessions", None)
        assert eng.run_plans([plan])[0] == got
    pool.manager.check_invariants()


def test_required_chunk_writer_waits_then_rejects_live_blocks():
    from flide.runtime.memory.budget import WorkspaceCapacityError

    pool, _, mgr = make_unified_pool(blocks=8)

    class Fence:
        ready = False
        polls = 0

        def query(self):
            self.polls += 1
            self.ready = self.polls >= 5
            return self.ready

        def synchronize(self):
            pytest.fail("must not synchronize the submission thread")

    fence = Fence()
    pool.acquire(80).release(event=fence)
    with ExitStack() as stack, pool.prepare([(0, 64)], {}, stack, required=True) as io:
        assert fence.ready and (0, 64) in io.marks
        with pytest.raises(WorkspaceCapacityError, match="private KV/state"):
            with pool.prepare([(0, 64)], {}, stack, required=True):
                pytest.fail("an active writer must not be evicted")
        with pool.prepare([(0, 64)], {}, stack) as optional:
            assert not optional.marks
    assert pool.stats()["free_blocks"] == pool.blocks
    mgr.check_invariants()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine")
@pytest.mark.parametrize("precision", [None, "fp32", "bf16"])
def test_chunk_prefill_never_spills_and_splits_branches(precision, monkeypatch):
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=bool(precision), session_mark_dtype=precision or "auto",
                 prefill_chunk=256, session_cache_gb=.5 if precision else 0,
                 budget=8192, backbone_options={"cuda_graphs": False})
    pool = eng.runtime_pool
    monkeypatch.setattr(eng, "_prefill", lambda *a, **kw: pytest.fail("dense prefill with a unified pool"))
    n = (pool.blocks - len(pool.layers)) * pool.rows + 1
    assert pool.required(n) == pool.blocks + 1
    # The no-cache arena may hold the model's entire context. Exercise
    # rejection at the device boundary independently of the model bound.
    monkeypatch.setattr(eng, "_model_context", None)
    oversized = Plan([7]*n, [[33, 12]], (Read(None),))
    with pytest.raises(WorkspaceCapacityError):
        eng.admit_round([oversized])
    with pytest.raises(WorkspaceCapacityError, match="KV/state"):
        eng.run_plans([oversized])
    assert pool.stats()["chunk_rejections"] == 1
    assert pool.chunk_tokens == 0
    plan = Plan(list(range(1025)), [[45, 32, 20], [71, 99], [93, 94, 95]], (Read(None),))
    ws = eng.backbone.layer_workspace
    assert (ws.accumulator is not None) == (precision == "bf16")
    assert eng.pool_profile["accumulator_bytes"] == ws.accumulator_bytes
    assert eng.pool_profile["committed_bytes"] == pool.nbytes + ws.allocated_bytes
    if ws.accumulator:
        assert sum(v.nbytes for v in ws.accumulator.values()) == ws.accumulator_bytes
        assert all(v.dtype == torch.float32 for v in ws.accumulator.values())
    with pool._reserve(pool.blocks - 1):
        assert eng.admit_round([plan]) == 0
    torch.cuda.synchronize()
    assert eng.admit_round([plan]) == 1
    got, stats = eng.run_plans([plan], budget=3)
    assert stats["micro_batches"] == 3 and pool.chunk_tokens == len(plan.prefix)
    assert pool.chunk_fallbacks == 0
    if precision:
        assert eng.cost(plan) == 8
        # A complete cache hit needs no private KV, state or FP32 accumulator.
        from flide.runtime.memory.budget import Demand
        pool.manager.collect()
        with pool.manager.reserve(Demand(state_slots=pool.stats()["free_blocks"])):
            assert eng.admit_round([plan]) == 1
        assert eng.run_plans([plan], budget=3)[0] == got
    else:
        assert not pool.stats()["cached_entries"]
        for i, branch in enumerate(plan.suffixes):
            single = Plan(plan.prefix, [branch], plan.reads)
            assert eng.run_plans([single], budget=2)[0][0][0] == got[0][i]
    eng.flush_caches()
    torch.cuda.synchronize()
    pool.manager.collect()
    assert pool.stats()["free_blocks"] == pool.blocks
    pool.manager.check_invariants()


def test_runtime_pool_chunk_pressure_and_failed_suffix_release(monkeypatch):
    """Exercise pool admission and release without a GPU or model weights."""
    from flide.runtime.memory.workspace import LayerWorkspace
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    pool, _, mgr = make_unified_pool(blocks=39)
    pool.cache = None
    ws = LayerWorkspace(pool.device, 25 * pool.block_bytes, pool, ((16, 32, 8),))
    chunks = []

    def forward(batch, pad_to=None):
        assert "state_io" in batch.cache
        if pad_to is not None:
            raise RuntimeError("injected suffix failure")
        chunks.append(batch.n_prefix_tokens)

    eng = Engine.__new__(Engine)
    eng.backbone = SimpleNamespace(device=pool.device, chunked_prefill=True, layer_workspace=ws,
                                   num_layers=3, forward=forward)
    eng.budget, eng.prefill_chunk = 1024, 256
    eng.sessions = eng._slots = None
    monkeypatch.setattr(eng, "_prefill", lambda *a, **kw: pytest.fail("unexpected dense prefill"))
    for n in (993, 960):  # History alone exceeds the block budget.
        with pytest.raises(WorkspaceCapacityError, match="KV/state"):
            eng.run_plans([Plan([7]*n, [[1]], (Read(None),))])
    assert not chunks and pool.chunk_rejections == 2
    # A smaller chunk would fit, but admission cannot change the configured size.
    with pytest.raises(WorkspaceCapacityError, match="256-token"):
        eng.run_plans([Plan([7]*576, [[1]], (Read(None),))])
    assert not chunks
    eng.prefill_chunk = 128
    with pytest.raises(RuntimeError, match="injected suffix failure") as exc:
        eng.run_plans([Plan([7]*576, [[1]], (Read(None),))])
    assert exc.value and chunks == [128]*4
    assert pool.stats()["free_blocks"] == pool.blocks
    assert not pool.stats()["cached_entries"]
    mgr.check_invariants()


def test_option_state_reuse_and_extension():
    """Use real packed scheduling, pool leases and publication with a CPU attention oracle."""
    pytest.importorskip("triton")
    from flide.backbones.qwen35.options import Qwen35Options
    from flide.kernels.attention_tree import attention_tree_ref
    from flide.runtime.engine import Engine, Plan, Read
    from flide.runtime.memory.workspace import LayerWorkspace

    pool, cache, mgr = make_unified_pool(32)
    engine = Engine.__new__(Engine)
    engine.runtime_pool = engine.state_pool = pool
    engine.memory_manager, engine.sessions = mgr, cache
    engine.experimental_prefix_tree = True
    engine._slots = engine.hit_graphs = None
    engine.prefill_chunk, engine.budget = 0, 256
    ws = LayerWorkspace(pool.device, 65536, pool, ((96, 32, 8),), packed_inputs=True,
                        input_tokens=256, index_bytes=4096)
    log = []

    def run_layers(h, cos, sin, tree, lay, rows, ranges, pages, items, chains, saved, state_io, *args):
        assert not lay["use_gdn_tree_fallback"]
        assert torch.equal(ranges, torch.from_numpy(tree.key_ranges))
        log.append((tree.packed_tokens, [pos for _, _, pos in items], list(chains)))
        ids = h.float().view(-1, 1, 1).expand(-1, 1, 4)
        k, v = pool.kv[2]
        if state_io.slot_mapping is not None:
            for start, dest in enumerate(state_io.slot_mapping.tolist()):
                page, offset = divmod(dest, pool.rows)
                src = state_io.first_row + start
                k[page, offset] = v[page, offset] = ids[src]
        if items:
            assert lay["first"][0] == 0
            assert lay["src"][0, 0] == tree.packed_tokens + 3
        result = attention_tree_ref(ids * 0, ids, ids, ranges,
                                    k_pool=k.float() if items else None, v_pool=v.float() if items else None,
                                    page_table=pages, page_size=pool.rows)
        return result[rows, 0]

    lm = SimpleNamespace(embed_tokens=lambda ids: ids, rotary_emb=lambda h, pos: (pos, pos))
    bb = SimpleNamespace(device=pool.device, option_attention=True, layer_workspace=ws, lm=lm,
                         _gdn_tree_layout=Qwen35Options._gdn_tree_layout, _tree_layers=run_layers,
                         _tree_maps=Qwen35Options._tree_maps, forward_counts=dict(graph=0, packed=0))
    # A missing capture must still build eager slots after preparing the page table.
    from flide.backbones.qwen35.option_graphs import OptionGraphs
    bb.option_graphs = OptionGraphs(paged=True)
    bb.forward_tree = lambda *args, **kw: Qwen35Options.forward_tree(bb, *args, **kw)
    bb.forward = lambda batch, **kw: Qwen35Options.forward(bb, batch)
    engine.backbone = bb
    prefix = [1] * 19

    def run(state, query):
        p = Plan(state, [[query, 6, 7, 8]], (Read(None, positions=(-1, -3, -2)),),
                 attention="causal_options", segments=(((1, 1, 1),),))
        assert engine.admit_round([p]) == 1
        result, _ = engine.run_plans([p])
        mean = result[0][0][0][0][0]
        assert mean == pytest.approx((sum(state) + query + 21) / (len(state) + 4))
        mgr.check_invariants()

    run(prefix, 5)
    run(prefix, 9)
    run(prefix + [2] * 5, 4)
    run(prefix, 3)
    assert log == [(23, [], [0]), (4, [19], []), (9, [19], [0]), (4, [19], [])]
    assert pool.stats()["cached_entries"] == 2
    cache.clear()
    mgr.check_invariants()
    assert pool.stats()["free_blocks"] == pool.blocks


def _admission_engine():
    from flide.runtime.memory.workspace import LayerWorkspace
    from flide.runtime.engine import Engine

    eng = Engine.__new__(Engine)
    pool, _, mgr = make_unified_pool(blocks=39)
    pool.cache = None
    ws = LayerWorkspace(pool.device, 25 * pool.block_bytes, pool, ((16, 32, 8),))
    eng.backbone = SimpleNamespace(device=pool.device, chunked_prefill=True, layer_workspace=ws)
    eng.runtime_pool, eng.memory_manager = pool, mgr
    eng.sessions = eng.state_pool = eng._slots = None
    eng.budget, eng.prefill_chunk = 1024, 128
    return eng


@pytest.mark.parametrize("chunk", [0, 64])
def test_option_admission_splits_before_launch(chunk):
    """A wide request can exceed the combined GDN budget while each group fits."""
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.workspace import LayerWorkspace

    eng = _admission_engine()
    pool = eng.runtime_pool
    eng.prefill_chunk = chunk
    eng._pool_plan = SimpleNamespace(max_levels=38, max_prefix=512)
    ws = LayerWorkspace(pool.device, 32768, pool, ((96, 512, 0),), packed_inputs=True,
                        input_tokens=256, index_bytes=1024)
    eng.backbone.layer_workspace = ws
    eng.backbone.option_attention = True
    calls = []

    def forward(batch, **kw):
        if not batch.jobs[0].option_groups:
            return {}  # Prefill only. The mock suffix reads the branch IDs.
        assert len(batch.jobs) == 1
        job, = batch.jobs
        assert job.start == (len(job.prefix) if chunk else 0)
        depth = 1 + sum(map(len, job.option_groups))
        assert depth <= eng._pool_plan.max_levels
        assert job.tokens <= ws.token_limit(ws.storage.nbytes, depth)
        calls.append(len(job.suffixes))
        return {None: torch.tensor([[s[0]] for s in job.suffixes])}

    eng.backbone.forward = forward
    plan = Plan([1] * (129 if chunk else 2), [[i, 2, 3, 4] for i in range(64)], (Read(None),),
                attention="causal_options", segments=(((1, 1, 1),),) * 64)
    assert ws.token_limit(ws.storage.nbytes, 65) == 0
    admitted = eng.plan_round([plan])
    assert admitted.count == 1
    with pool.reserve_round(admitted) as reservation:
        finish = eng._launch_packed([plan], reserved=reservation.inputs)
    outputs, _ = finish()
    assert len(calls) > 1 and sum(calls) == 64
    assert [branch[0][0][0] for branch in outputs[0]] == list(range(64))
    assert not ws.misses and not pool.manager.busy_blocks()
    pool.manager.check_invariants()


def test_option_group_limits_and_optional_saves():
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.memory.workspace import LayerWorkspace
    from flide.runtime.schedule import schedule

    eng = _admission_engine()
    eng.prefill_chunk = 0
    eng._pool_plan = SimpleNamespace(max_levels=3)
    pool = eng.runtime_pool
    plan = Plan([1] * 8, [[2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12]], (Read(None),),
                attention="causal_options", segments=(((1, 1),), ((1, 1), (1, 1)), ((1, 1),)))
    session = {0: dict(start=0, resume=None, marks=(8,))}
    for index_bytes in (0, 256):
        ws = LayerWorkspace(pool.device, 16384, pool, ((96, 512, 0),), packed_inputs=True,
                            input_tokens=64, index_bytes=index_bytes)
        batches = schedule([plan], 1024, session, slots=3, workspace=ws)
        pieces = sorted((p for mb in batches for p in mb.pieces), key=lambda p: p.branches)
        assert [p.branches for p in pieces] == [[0], [1], [2]]
        assert [p.job.marks for p in pieces] == [(8,) if index_bytes else (), (), ()]
        assert pieces[1].job.option_groups == (plan.segments[1],)
    # All pieces, including fully cached ones, retain a root slot.
    from flide.runtime.memory.checkpoint import PrefixCheckpoint
    mark = PrefixCheckpoint(pool, 8, None, (0, 1, 2))
    hit = {0: dict(start=8, resume=Entry(plan.prefix, {8: mark}, {}), marks=())}
    batches = schedule([plan], 1024, hit, slots=3, workspace=ws)
    assert sorted((mb.tokens, mb.layout.levels) for mb in batches) == [(3, 2), (3, 2), (5, 3)]
    assert eng.admit_round([plan]) == 1
    eng._pool_plan.max_levels = 2
    with pytest.raises(WorkspaceCapacityError, match="decision group 1 needs 3 recurrent slots"):
        eng.plan_round([plan])
    with pytest.raises(WorkspaceCapacityError, match="decision group 1"):
        schedule([plan], 1024, slots=2)


def test_fixed_chunk_startup_and_round_admission():
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    eng = _admission_engine()
    eng._validate_chunk()
    eng.prefill_chunk = 640
    with pytest.raises(ValueError, match="--prefill-chunk 640"):
        eng._validate_chunk()
    eng.prefill_chunk = 128

    def plan(n, token=7):
        return Plan([token]*n, [[1]], (Read(None),))

    # Each distinct 320-token request uses 22 private blocks and reuses a separate 25-block workspace.
    assert eng.admit_round([plan(320), plan(320, 8)]) == 1
    assert eng.admit_round([plan(320), plan(320)]) == 2
    assert eng.admit_round([plan(192), plan(192, 8)]) == 2
    with pytest.raises(WorkspaceCapacityError, match="KV/state"):
        eng.admit_round([plan(960)])
    assert eng.admit_round([plan(192), plan(960)]) == 1
    with eng.runtime_pool._reserve(20):
        assert eng.admit_round([plan(320)]) == 0
    assert eng.admit_round([plan(320)]) == 1
    assert eng.runtime_pool.stats()["free_blocks"] == 39
    eng.prefill_chunk = 0
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        eng.admit_round([plan(960)])


@pytest.mark.parametrize("chunk", [0, 128])
def test_admission_checks_prefix_reads_before_launch(chunk):
    from flide.formats.base import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.schedule import schedule

    eng = _admission_engine()
    eng.prefill_chunk = chunk
    ws = eng.backbone.layer_workspace
    limit = ws.token_limit(ws.storage.nbytes)
    read = Read(None, positions=(0,))
    small = Plan([7] * 8, [[1]], (Read(None),))
    large = Plan([8] * limit, [[1]], (read,))
    assert eng.admit_round([small, large]) == 1
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        eng.plan_round([large])
    # Each branch fits with its prefix, even though the whole request does not.
    split = Plan([8] * (limit - 1), [[1], [2]], (read,))
    plan = eng.plan_round([split])
    req, = plan.requests
    assert req.chunk is req.mark is None and req.packed.limit == limit
    batches = schedule([split], eng.budget, workspace=ws, requests=plan.requests, indexed=False)
    assert [mb.tokens for mb in batches] == [limit, limit]


def test_admission_does_not_discount_ineligible_cached_prefix():
    from flide.formats.base import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    eng = _admission_engine()
    pool, cache, mgr = make_unified_pool(blocks=39)
    eng.backbone.layer_workspace.pool = eng.state_pool = eng.runtime_pool = pool
    eng.sessions = cache
    prefix = [7] * 192
    with ExitStack() as stack:
        with pool.prepare([(0, len(prefix))], {}, stack) as io:
            mark = io.marks[0, len(prefix)][0]
        cache.insert(Entry(prefix, {len(prefix): mark}, {}))
    hit = Plan(prefix, [[1]], (Read(None),))
    assert eng.plan_round([hit]).requests[0].mark is mark
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        eng.plan_round([Plan(prefix, [[1]], (Read(None, positions=(-2,)),))])
    assert not mgr.busy_blocks()
    mgr.check_invariants()


@pytest.mark.parametrize("media", ["positions", "offset", "vision"])
@pytest.mark.parametrize("cached", [False, True])
def test_media_uses_cold_capacity_without_plain_text_lookup(media, cached):
    from flide.formats.base import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    eng = _admission_engine()
    ws = eng.backbone.layer_workspace
    limit = ws.token_limit(ws.storage.nbytes)
    if cached:
        # A tree can resolve these keys, but the packed fallback cannot.
        eng.experimental_prefix_tree = eng.backbone.multimodal_radix_resume = True
        eng.sessions = SimpleNamespace(store=None)
    attr = {"positions": torch.arange(limit).expand(3, -1), "offset": 3, "vision": object()}[media]
    large = Plan([8] * limit, [[1]], (Read(None),), **{media: attr})
    large.media_keys = ("image",)
    small = Plan([7] * 8, [[11]], (Read(None),), offset=1)
    assert eng.plan_round([small, large]).count == 1
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        eng.plan_round([large])
    eng._model_context = 8
    with pytest.raises(WorkspaceCapacityError, match="model context limit"):
        eng.plan_round([small])
    eng._model_context = 9
    req, = eng.plan_round([small]).requests
    assert req.mark is req.chunk is None and req.packed.tokens == 9


@pytest.mark.parametrize("attention", ["causal", "blocks", "set"])
def test_admission_prices_independent_sequences_per_job(attention):
    from flide.formats.base import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.schedule import schedule

    eng = _admission_engine()
    ws = eng.backbone.layer_workspace
    limit = ws.token_limit(ws.storage.nbytes)
    # Block and set attention append a dummy branch to each independent job.
    length = limit - int(attention != "causal")

    def independent(n):
        segments = [(2, length), (2, n)] if attention == "set" else None
        return Plan([], [[7] * length, [8] * n], (Read(None, positions=(0,)),),
                    attention=attention, segments=segments)

    fits = independent(length)
    plan = eng.plan_round([fits])
    assert plan.count == 1
    batches = schedule([fits], eng.budget, workspace=ws, requests=plan.requests, indexed=False)
    assert [mb.tokens for mb in batches] == [limit, limit]
    with pytest.raises(WorkspaceCapacityError):
        eng.plan_round([independent(length + 1)])


def test_independent_sequences_require_a_captured_graph_for_the_actual_batch(monkeypatch):
    from flide import settings
    from flide.formats.base import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    monkeypatch.setattr(settings, "batch_invariant", False)
    eng = _admission_engine()
    ws = eng.backbone.layer_workspace
    length = ws.token_limit(ws.storage.nbytes)
    plan = Plan([], [[1] * length, [2] * length], (Read(None),), attention="blocks")
    graphs = SimpleNamespace(
        whole=lambda item: False, block_attention=True, alone_reads=True,
        flat_cost=lambda item: (len(item[0]) + 1,), flat_rung=lambda n, tokens: tokens,
        flat_shape=lambda items: sum(len(item[0]) + 1 for item in items),
        graphs={("flat", length + 1): object()})
    graphs.can_replay_flat = lambda items: ("flat", graphs.flat_shape(items)) in graphs.graphs
    eng._diagnostic_graphs = graphs
    with pytest.raises(WorkspaceCapacityError):
        eng.plan_round([plan])
    graphs.graphs["flat", 2 * (length + 1)] = object()
    assert eng.admit_round([plan]) == 1


@pytest.mark.parametrize("backend", ["qwen2", "gemma4"])
def test_oversize_sequence_uses_backend_graph_contract_and_runs_alone(backend, monkeypatch):
    from flide import settings
    from flide.backbones.gemma4.graphs import GemmaGraphs
    from flide.backbones.qwen2.graphs import Qwen2Graphs
    from flide.formats.base import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    monkeypatch.setattr(settings, "batch_invariant", False)
    eng = _admission_engine()
    ws = eng.backbone.layer_workspace
    length = ws.token_limit(ws.storage.nbytes)
    plan = Plan([], [[1] * length], (Read(None),), attention="blocks")
    small = Plan([7] * 8, [[11]], (Read(None),))
    if backend == "qwen2":
        graphs = Qwen2Graphs.__new__(Qwen2Graphs)
        graphs.graphs = {}
    else:
        graphs = GemmaGraphs.__new__(GemmaGraphs)
        graphs.ladder, graphs.bmax, graphs.best = (160, 320), 16, None
        graphs.graphs, graphs.bgraphs, graphs.igraphs = {}, {}, {}
    eng._diagnostic_graphs = graphs
    with pytest.raises(WorkspaceCapacityError):
        eng.plan_round([plan])
    cache, key = graphs.flat_graph_key(eng._alone_items(plan, graphs))
    getattr(graphs, cache)[key] = object()
    assert eng.plan_round([plan, small]).count == 1
    assert eng.plan_round([small, plan]).count == 1


def test_online_memory_admission_waits_and_rejects_before_launch(monkeypatch):
    from threading import Event
    from flide.runtime.engine import Plan, Read
    from flide.runtime.online import Batcher
    from flide.runtime.memory.budget import WorkspaceCapacityError

    eng = _admission_engine()
    submitted, blocked = [], Event()
    from flide.runtime.online import wait_for_capacity

    def observe_wait(manager):
        blocked.set()
        return wait_for_capacity(manager)

    def launch(plans, mode, *, reserved):
        assert len(reserved.requests[0].writer.ids.state_slots) == 22
        submitted.append([len(p.prefix) for p in plans])
        return plans

    monkeypatch.setattr("flide.runtime.online.wait_for_capacity", observe_wait)
    monkeypatch.setattr(eng, "forward_launch", launch)
    monkeypatch.setattr(eng, "forward_collect", lambda ps: ([None]*len(ps), ["packed"]*len(ps)))
    eng.format = SimpleNamespace(for_thread=lambda: None)
    batcher = Batcher(eng, planners=1, gather_ms=0)

    def send(n):
        batcher._planned(1)
        return batcher.forward(Plan([7]*n, [[1]], (Read(None),)))

    with eng.runtime_pool._reserve(20):
        cancelled = send(320)
        assert blocked.wait(3)
        assert cancelled.cancel()
        oversized = send(960)
        with pytest.raises(WorkspaceCapacityError):
            oversized.result(3)
        blocked.clear()
        valid = send(320)
        assert blocked.wait(3)
        assert not submitted and not valid.running()
    assert valid.result(3)[1]["round"] == 1
    assert submitted == [[320]]
    assert batcher.memory_waits == 2 and batcher.memory_rejections == 1
    assert batcher.memory_wait_s > 0
    assert not eng.memory_manager.busy_blocks()
    eng.memory_manager.check_invariants()


def test_online_oversize_media_does_not_fail_neighboring_requests(monkeypatch):
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.online import Batcher
    from flide.runtime.schedule import schedule

    eng = _admission_engine()
    eng.format = SimpleNamespace(for_thread=lambda: None)
    ws = eng.backbone.layer_workspace
    seen = []

    def launch(plans, mode, *, reserved):
        requests = [r.request for r in reserved.requests]
        schedule(plans, eng.budget, workspace=ws, requests=requests, indexed=False)
        seen.extend(p.prefix[0] for p in plans)
        return plans

    monkeypatch.setattr(eng, "forward_launch", launch)
    monkeypatch.setattr(eng, "forward_collect", lambda ps: ([p.prefix[0] for p in ps], ["packed"]*len(ps)))
    batcher = Batcher(eng, planners=1, window_ms=30, max_round_tokens=1024)
    batcher._planned(3)
    length = ws.token_limit(ws.storage.nbytes)
    a = batcher.forward(Plan([1]*100, [[11]], (Read(None),)))
    b = batcher.forward(Plan([2]*length, [[12]], (Read(None),), positions=torch.arange(length).expand(3, -1)))
    c = batcher.forward(Plan([3]*100, [[13]], (Read(None),)))
    with pytest.raises(WorkspaceCapacityError):
        b.result(3)
    assert a.result(3)[0] == 1 and c.result(3)[0] == 3
    assert sorted(seen) == [1, 3]
    assert batcher.memory_rejections == 1 and not batcher.runtime_capacity_errors


def test_admission_counts_only_distinct_pinned_blocks():
    from flide.runtime.memory.admission import RoundCapacity
    pool, cache, mgr = make_unified_pool(blocks=12)
    with ExitStack() as stack:
        with pool.prepare([(0, 64)], {}, stack) as io:
            mark, _ = io.marks[0, 64]
        cache.insert(Entry([9]*64, {64: mark}, {}))
    assert cache.peek_state([9]*64) is mark
    room = RoundCapacity(pool)
    assert room.add(mark, 3)
    assert room.add(mark, 3)
    assert not room.add(mark, 1)
    # Idle cache blocks may be reclaimed. A live reader keeps them pinned.
    assert RoundCapacity(pool).add(None, 12)
    with mgr.lookup(mark):
        assert not RoundCapacity(pool).add(None, 12)
    assert cache.peek_state([9]*64) is mark
    mgr.check_invariants()


def test_admission_refreshes_only_round_pins_after_concurrent_release(monkeypatch):
    from flide.runtime.memory.admission import RoundCapacity

    pool, cache, mgr = make_unified_pool(blocks=12)
    with ExitStack() as stack:
        with pool.prepare([(0, 64)], {}, stack) as io:
            mark = io.marks[0, 64][0]
        cache.insert(Entry([9]*64, {64: mark}, {}))
    monkeypatch.setattr(mgr, "busy_blocks", lambda: pytest.fail("full busy snapshot"))
    reader = mgr.lookup(mark)
    assert mgr.busy_count() == 6
    room = RoundCapacity(pool)
    assert room.add(mark, 0)
    assert room.add(mark, 2)
    reader.release()
    assert mgr.busy_count() == 0
    assert room.add(None, 4)
    assert not room.add(None, 1)  # six previously busy blocks are now pinned by the plan
    room = RoundCapacity(pool)
    assert room.add(mark, 2)
    with mgr.lookup(mark):
        assert room.add(None, 4)  # active and projected pins overlap
        assert not room.add(None, 1)
    mgr.check_invariants()


def test_admission_checks_captured_graph_and_pending_blocks():
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    eng = _admission_engine()
    graphs = SimpleNamespace(flat_shape=lambda items: 1024, whole=lambda item: False, graphs={})
    graphs.can_replay_flat = lambda items: ("flat", graphs.flat_shape(items)) in graphs.graphs
    eng._diagnostic_graphs = graphs
    eng._flat_item = lambda p, g: (p.prefix, p.suffixes, None)
    large = Plan([7]*960, [[1]], (Read(None),))
    with pytest.raises(WorkspaceCapacityError):
        eng.admit_round([large])
    graphs.graphs["flat", 1024] = object()
    assert eng.admit_round([large]) == 1
    graphs.graphs.clear()

    class Pending:
        ready = False

        def query(self):
            return self.ready

        def synchronize(self):
            self.ready = True

    event = Pending()
    eng.runtime_pool._reserve(20).release(event=event)
    short = Plan([7]*320, [[1]], (Read(None),))
    assert eng.admit_round([short]) == 0
    assert not event.ready
    from flide.runtime.memory.admission import wait_for_capacity
    wait_for_capacity(eng.memory_manager)
    assert not event.ready and eng.admit_round([short]) == 0
    event.ready = True
    assert eng.admit_round([short]) == 1
    eng.memory_manager.check_invariants()


@pytest.mark.parametrize("shortfall,expected", [(0, [3]), (1, [2, 1])])
def test_shared_prefix_admission_uses_workspace_bytes(shortfall, expected, monkeypatch):
    from flide.formats.base import FINAL, Plan, Read
    from flide.runtime.engine import Engine
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.memory.workspace import LayerWorkspace, layer_bytes, reuse_workspace

    pool, cache, mgr = make_unified_pool(blocks=300)
    prefix = list(range(4096))
    with ExitStack() as stack:
        with pool.prepare([(0, len(prefix))], {}, stack) as io:
            mark = io.marks[0, len(prefix)][0]
        cache.insert(Entry(prefix, {len(prefix): mark}, {}))
    plans = [Plan(prefix, [[i] * 32], (Read(None),)) for i in range(3)]
    layout = ((64, 32, 8),)
    table_bytes = 4 * (1 + len(prefix) // pool.rows)
    capacity = layer_bytes(layout, 96, 0) + table_bytes * 3
    ws = LayerWorkspace(pool.device, capacity - shortfall, pool, layout, packed_inputs=True,
                        input_tokens=96, index_bytes=table_bytes * 3 - shortfall)
    launches = []

    class Backbone:
        device = pool.device
        layer_workspace = ws
        num_layers = 3

        @reuse_workspace
        def layer(self, scratch=torch):
            scratch.empty(128, device=pool.device, dtype=torch.uint8).zero_()

        def forward(self, batch, pad_to=None):
            io = batch.cache["state_io"]
            io.resume_ids(batch.resumes)
            io.packed(batch, ws)
            launches.append(batch.n_jobs)
            assert io.block_table.untyped_storage().data_ptr() == ws.storage.data_ptr()
            self.layer()
            self.layer()
            assert io.block_table.dtype == torch.int32
            assert io.slot_mapping is None and io.span_count == 0
            pages = list(mark.blocks[len(pool.layers):])
            offsets = [batch.n_jobs + i * len(pages) for i in range(batch.n_jobs)]
            assert io.block_table.tolist() == offsets + pages * batch.n_jobs
            return {FINAL: batch.input_ids[batch.reads[FINAL]]}

    eng = Engine.__new__(Engine)
    eng.runtime_pool = eng.state_pool = pool
    eng.sessions, eng.backbone = cache, Backbone()
    eng.prefill_chunk, eng.budget = 0, 8192
    eng.experimental_prefix_tree = True
    eng.hit_graphs = eng._slots = None
    assert eng.admit_round(plans) == expected[0]
    assert cache.queried_tokens == 0
    eng.run_plans(plans, _merge=False)
    assert launches == expected
    assert ws.stats()["peak_index_bytes"] == table_bytes * expected[0]
    assert ws.overflows == ws.misses == 0
    # The reserved launch must use the exact same capacity, even when the
    # single and aggregate shapes need different numbers of pages.
    planned = eng.plan_round(plans)
    with pool.reserve_round(planned) as reservation, monkeypatch.context() as patch:
        patch.setattr(ws, "token_limit", lambda *args: pytest.fail("replanned a reserved exact hit"))
        eng._launch_packed(plans[:planned.count], reserved=reservation.inputs)
    assert launches.pop() == planned.count
    # Even with room for every query token, a missing page-table byte
    # must reject the single request before the next forward.
    single = layer_bytes(layout, 32, 0) + table_bytes
    eng.backbone.layer_workspace = LayerWorkspace(pool.device, single, pool, layout, packed_inputs=True,
                                                  input_tokens=32, index_bytes=table_bytes)
    assert eng.admit_round(plans) == 1
    eng.backbone.layer_workspace = LayerWorkspace(pool.device, single, pool, layout, packed_inputs=True,
                                                  input_tokens=32, index_bytes=table_bytes - 1)
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        eng.admit_round(plans)
    with pytest.raises(WorkspaceCapacityError, match="workspace limit"):
        eng.run_plans(plans[:1])
    assert launches == expected
    mgr.check_invariants()


def test_optional_checkpoint_dropped_before_workspace_overflow():
    from flide.formats.base import Plan, Read
    from flide.runtime.memory.workspace import LayerWorkspace, layer_bytes
    from flide.runtime.schedule import schedule

    pool, _, _ = make_unified_pool()
    layout = ((64, 32, 8),)
    ws = LayerWorkspace(pool.device, layer_bytes(layout, 65, 1), pool, layout, packed_inputs=True,
                        input_tokens=65, index_bytes=0)
    plan = Plan([1] * 64, [[2]], (Read(None),))
    session = {0: dict(start=0, marks=(64,), resume=None)}
    batch, = schedule([plan], 128, session, workspace=ws)
    assert not batch.pieces[0].job.marks and not batch.maps.nbytes
    assert session[0]["marks"] == (64,)


@pytest.mark.parametrize("fail_parent", [False, True])
def test_tree_write_budget_respects_shared_pages(monkeypatch, fail_parent):
    import numpy as np
    from flide.runtime.memory.attention_metadata import tree_map_bytes
    from flide.runtime.memory.workspace import LayerWorkspace

    pool, _, mgr = make_unified_pool(blocks=32)
    assert pool.rows == 16
    ws = LayerWorkspace(pool.device, 65536, pool, ((64, 0, 0),), index_bytes=4096)
    nodes = [SimpleNamespace(node_id=i, parent_id=parent, cached_start=0,
                             pos_start=pos, stream_lo=lo, stream_hi=hi)
             for i, (parent, pos, lo, hi) in enumerate([
                 (-1, 0, 0, 35), (0, 35, 35, 52), (0, 35, 52, 74), (-1, 0, 74, 96)])]
    plan = SimpleNamespace(nodes=nodes, key_ranges=np.zeros((2, 96), dtype=np.int32))
    chains = {0: (35, [(0, 35)], None), 1: (52, [(0, 35), (35, 52)], None),
              2: (57, [(0, 35), (52, 74)], None), 3: (22, [(74, 96)], None)}
    size = tree_map_bytes(plan, chains, pool.rows)
    if fail_parent:
        acquire = pool.acquire
        monkeypatch.setattr(pool, "acquire", lambda pos, shared: None if pos == 35 else acquire(pos, shared))

    requests = [(nid, chain[0]) for nid, chain in chains.items()]
    with ExitStack() as stack, ws.borrow(96, 4, index_bytes=size):
        with pool.prepare(requests, {}, stack, tree=plan) as io:
            saved = {nid: chains[nid] for nid, _ in io.marks}
            assert set(saved) == ({3} if fail_parent else set(chains))
            io.tree(plan, [], saved, ws)
            if fail_parent:
                assert len(io.slot_mapping) == 22 and ws.index_bytes < size
            else:
                assert len(io.slot_mapping) == 35 + (52 - 32) + (57 - 32) + 22
                assert ws.index_bytes == size
                assert io.marks[1, 52][0].shared_blocks == io.marks[2, 57][0].shared_blocks == 2
    mgr.check_invariants()


def test_mixed_context_and_tree_tables_share_workspace():
    from flide.backbones.pack import Job, PACKED_INPUT_BYTES, pack
    from flide.formats.base import Read
    from flide.runtime.memory.attention_metadata import PackedMaps, tree_map_bytes
    from flide.runtime.memory.workspace import LayerWorkspace
    from flide.runtime.tree_plan import TreeRequest, build_tree_plan

    pool, cache, mgr = make_unified_pool(blocks=24)
    prefix = list(range(64))
    with ExitStack() as stack:
        with pool.prepare([(0, 64)], {}, stack) as io:
            mark = io.marks[0, 64][0]
        hit = Entry(prefix, {64: mark}, {})
        cache.insert(hit)
    ws = LayerWorkspace(pool.device, 65536, pool, ((64, 32, 8),), packed_inputs=True,
                        input_tokens=96, index_bytes=4096)

    def in_workspace(tensor):
        assert tensor.untyped_storage().data_ptr() == ws.storage.data_ptr()

    # The pooled job stays paged, only the external snapshot is staged.
    dense = Entry(prefix, {64: {}}, {})
    jobs = [Job(prefix + [3], [[4]], [(Read(None),)], start=64, resume=hit, marks=(65,)),
            Job(prefix, [[5]], [(Read(None),)], start=64, resume=dense)]
    maps = sum((PackedMaps.job(j, pool.rows) for j in jobs), PackedMaps())
    with ExitStack() as stack, ws.borrow(3, 2, 3 + maps.external, index_bytes=maps.nbytes):
        batch = pack(jobs, pool.device, input_buffer=ws.input_buffer(3 * PACKED_INPUT_BYTES), indexed_context=True)
        reads = pool.pin(batch.resumes, stack)
        with pool.prepare([(0, 65)], reads, stack, resumes=batch.resumes) as io:
            io.resume_ids(batch.resumes)
            io.packed(batch, ws)
            for tensor in (io.block_table, io.slot_mapping):
                in_workspace(tensor)
            assert io.staged_rows == 67 and maps.external == 64
            assert io.block_table[6:10].tolist() == list(mark.blocks[len(pool.layers):])
            assert "index" not in batch.ctx and batch.ctx["meta"] is None
            assert ws.index_bytes <= maps.nbytes

    # A direct forward should admit the same mixed batch with exactly the
    # space budgeted for live projections and the external prefix.
    from flide.runtime.memory.workspace import layer_bytes
    from flide.runtime.schedule import levels
    size = layer_bytes(ws.layout, batch.n_tokens, sum(map(levels, jobs)), 67) + maps.nbytes
    tight = LayerWorkspace(pool.device, size, pool, ws.layout, packed_inputs=True,
                           input_tokens=batch.n_tokens, index_bytes=maps.nbytes)
    with tight.batch(batch, index_bytes=maps.nbytes):
        assert tight.misses == 0

    plan = build_tree_plan([TreeRequest(prefix + [1, 2], [[3]], start=64, cached_pages=[1])], page_size=64)
    resumes = [(0, hit, 64)]
    size = tree_map_bytes(plan, [0], pool.rows)
    with ExitStack() as stack, ws.batch(plan, index_bytes=size):
        reads = pool.pin(resumes, stack)
        with pool.prepare([(0, 66)], reads, stack, resumes=resumes, tree=plan) as io:
            ws.input_buffer(16 * plan.packed_tokens)
            io.tree(plan, resumes, {0: (66, [(0, 2)], (hit, 64))}, ws)
            for tensor in (io.tree_ranges, io.block_table, io.slot_mapping):
                in_workspace(tensor)
            assert io.block_table[:-1].tolist() == list(mark.blocks[len(pool.layers):])
            assert io.slot_mapping.tolist() == [io.block_table[-1].item() * pool.rows + i for i in range(2)]
            assert io.source_runs is None and io.first_row == 0
    mgr.check_invariants()


def test_round_reservation_rollback_and_retry(monkeypatch):
    from flide.runtime.engine import Plan, Read

    eng = _admission_engine()
    pool, mgr = eng.runtime_pool, eng.memory_manager
    plans = [Plan([i]*192, [[1]], (Read(None),)) for i in (7, 8)]
    plan = eng.plan_round(plans)
    assert plan.count == 2 and not mgr.busy_blocks()
    reserve = pool._reserve
    calls = []

    def fail_second(count):
        calls.append(count)
        if len(calls) == 2:
            return None
        return reserve(count)

    monkeypatch.setattr(pool, "_reserve", fail_second)
    assert pool.reserve_round(plan) is None
    assert calls == [14, 14] and not mgr.busy_blocks()
    mgr.check_invariants()
    with pool.reserve_round(plan) as r:
        assert len(mgr.busy_blocks()) == 28
        assert r.requests[0].writer is not r.requests[1].writer
    assert not mgr.busy_blocks()
    merged = eng.plan_round([plans[0], plans[0]])
    assert merged.count == 2 and len(merged.requests) == 1
    with pool.reserve_round(merged):
        assert len(mgr.busy_blocks()) == 14
    mgr.check_invariants()


def test_round_reservation_pin_once_and_rollback(monkeypatch):
    from flide.runtime.engine import Plan, Read

    eng = _admission_engine()
    pool, cache, mgr = make_unified_pool(blocks=39)
    eng.backbone.layer_workspace.pool = eng.state_pool = eng.runtime_pool = pool
    eng.sessions = cache
    prefix = [7]*64
    with ExitStack() as stack:
        with pool.prepare([(0, 64)], {}, stack) as io:
            mark = io.marks[0, 64][0]
        cache.insert(Entry(prefix, {64: mark}, {}))
    plan = eng.plan_round([Plan(prefix + [i]*160, [[1]], (Read(None),)) for i in (4, 5)])
    assert plan.count == 2
    with pool.reserve_round(plan) as r:
        assert list(r.reads) == [mark]
        assert len(mgr.busy_blocks()) == len(mark.blocks) + 2 * (pool.required(224) - 4)
        assert not cache.evict_state()
        assert cache.queried_tokens == 0
    assert not mgr.busy_blocks()
    with monkeypatch.context() as m:
        m.setattr(pool, "_reserve", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected")))
        with pytest.raises(RuntimeError, match="injected"):
            pool.reserve_round(plan)
    assert not mgr.busy_blocks() and cache.evict_state()
    assert pool.reserve_round(plan) is None  # stale snapshot
    mgr.check_invariants()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine")
@pytest.mark.parametrize("tree", [False, True])
def test_online_reserved_launch_matches_packed(tree, monkeypatch):
    from flide import settings
    from flide.runtime.engine import Engine, Plan, Read

    monkeypatch.setattr(settings, "batch_invariant", True)
    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=tree, session_cache_gb=.5 if tree else 0,
                 session_mark_dtype="bf16" if tree else "auto", prefill_chunk=256)
    prefix = list(range(1024))
    plans = [Plan(prefix + [i]*320, [[i, 12]], (Read(None),)) for i in [7, 8]]
    if not tree:
        plans.append(Plan(plans[0].prefix, [[99]], (Read(None),)))
    if tree:
        eng.run_plans([Plan(prefix, [[7]], (Read(None),))])
    pool = eng.runtime_pool
    torch.cuda.synchronize()
    plan = eng.plan_round(plans)
    assert plan.count == len(plans) and len(plan.requests) == 2
    with pool.reserve_round(plan) as r, monkeypatch.context() as m:
        assert len(r.reads) == int(tree)
        assert all(i.writer is not None for i in r.requests)
        assert bool(eng.backbone.layer_workspace.accumulator_bytes) == tree
        assert len(pool.manager.busy_blocks()) == (
            sum(len(i.writer.ids.state_slots) for i in r.requests) +
            sum(len(mark.blocks) for mark in r.reads))
        m.setattr(eng, "_chunk_layout", lambda *args: pytest.fail("duplicate chunk planning"))
        m.setattr(pool, "acquire", lambda *args: pytest.fail("duplicate writer allocation"))
        launched = eng.forward_launch(plans, mode="batch", reserved=r.inputs)
    got = eng.forward_collect(launched)[0]
    torch.cuda.synchronize()
    assert not pool.manager.busy_blocks()
    if tree:
        assert all(eng.cost(p) == len(p.suffixes[0]) for p in plans)
    assert got == eng.forward(plans, mode="batch")[0]
    pool.manager.check_invariants()


def test_cancel_during_reservation_replans_merged_batch(monkeypatch):
    from threading import Event
    from flide.runtime.engine import Plan, Read
    from flide.runtime.online import Batcher

    eng = _admission_engine()
    pool = eng.runtime_pool
    eng.format = SimpleNamespace(for_thread=lambda: None)
    acquired, resume = Event(), Event()
    reserve = pool.reserve_round
    attempts = []

    def pause(plan):
        r = reserve(plan)
        attempts.append(plan.count)
        if len(attempts) == 1:
            acquired.set()
            assert resume.wait(5)
        return r

    def launch(plans, mode, *, reserved):
        assert len(plans) == 1 and plans[0].suffixes == [[2]]
        assert reserved.merged is None
        assert len(pool.manager.busy_blocks()) == pool.required(320)
        return plans

    monkeypatch.setattr(pool, "reserve_round", pause)
    monkeypatch.setattr(eng, "forward_launch", launch)
    monkeypatch.setattr(eng, "forward_collect", lambda ps: ([2], ["packed"]))
    eng.budget = 1024
    batcher = Batcher(eng, planners=1, window_ms=50, max_round_tokens=322)
    batcher._planned(2)
    first, second = [batcher.forward(Plan([7]*320, [[i]], (Read(None),))) for i in (1, 2)]
    try:
        assert acquired.wait(3) and first.cancel()
    finally:
        resume.set()
    assert second.result(3)[0] == 2 and attempts == [2, 1]
    assert not pool.manager.busy_blocks()
    pool.manager.check_invariants()


def test_reservation_pressure_keeps_largest_queue_prefix(monkeypatch):
    import concurrent.futures as cf
    from flide.runtime.engine import Plan, Read
    from flide.runtime.online import Batcher, _Item

    eng = _admission_engine()
    eng.format = SimpleNamespace(for_thread=lambda: None)
    batcher = Batcher(eng, planners=1)
    pool = eng.runtime_pool
    reserve = pool.reserve_round
    monkeypatch.setattr(pool, "reserve_round", lambda plan: None if plan.count > 3 else reserve(plan))
    items = [_Item(Plan([i]*16, [[1]], (Read(None),)), cf.Future()) for i in range(4)]
    head, tail, reservation = batcher._admit(items)
    with reservation:
        assert head == items[:3] and tail == items[3:]
        assert reservation.plan.count == 3 and tail[0].future.cancel()
    assert batcher.memory_splits == 1 and batcher.runtime_failures == 0
    assert not pool.manager.busy_blocks()


def test_submission_failure_releases_without_replay(monkeypatch):
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError
    from flide.runtime.online import Batcher

    eng = _admission_engine()
    eng.format = SimpleNamespace(for_thread=lambda: None)
    pool, mgr = eng.runtime_pool, eng.memory_manager
    attempts, launches = [], []
    original = pool.reserve_round

    def reserve(plan):
        assert not mgr.busy_blocks()
        attempts.append(plan.count)
        return None if len(attempts) == 1 else original(plan)

    def launch(plans, mode, *, reserved):
        launches.append([plan.prefix[0] for plan in plans])
        assert len(mgr.busy_blocks()) == len(plans) * pool.required(192)
        if len(plans) == 2:
            raise WorkspaceCapacityError("injected workspace failure")
        return "ok"

    monkeypatch.setattr(pool, "reserve_round", reserve)
    monkeypatch.setattr(eng, "forward_launch", launch)
    monkeypatch.setattr(eng, "forward_collect", lambda result: ([result], ["packed"]))
    batcher = Batcher(eng, planners=1, window_ms=50, max_round_tokens=386)
    batcher._planned(2)
    items = [batcher.forward(Plan([i]*192, [[1]], (Read(None),))) for i in (1, 2)]
    for future in items:
        with pytest.raises(WorkspaceCapacityError, match="injected"):
            future.result(3)
    assert attempts == [2, 2] and launches == [[1, 2]]
    assert not mgr.busy_blocks()
    batcher._planned(1)
    assert batcher.forward(Plan([3]*192, [[1]], (Read(None),))).result(3)[0] == "ok"
    assert attempts == [2, 2, 1] and launches == [[1, 2], [3]]
    stats = batcher.stats()["memory_admission"]
    assert stats["reservation_failures"] == stats["runtime_capacity_errors"] == stats["runtime_failures"] == 1
    assert stats["splits"] == stats["rejections"] == 0
    assert not mgr.busy_blocks()
    mgr.check_invariants()


def test_packed_checks_later_microbatch_before_first_forward(monkeypatch):
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.budget import WorkspaceCapacityError

    eng = _admission_engine()
    eng.prefill_chunk = 0
    monkeypatch.setattr(eng.backbone, "forward", lambda *a, **kw: pytest.fail("partial launch"), raising=False)
    plans = [Plan([7]*16, [[1]], (Read(None),)), Plan([8]*320, [[1]], (Read(None),))]
    with pytest.raises(WorkspaceCapacityError, match="workspace token limit"):
        eng.run_plans(plans)
    assert not eng.memory_manager.busy_blocks()


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine")
def test_reserved_tree_and_packed_hit_share_one_reader(monkeypatch):
    from flide import settings
    from flide.runtime.engine import Engine, Plan, Read

    monkeypatch.setattr(settings, "batch_invariant", False)
    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0", capture=False,
                 experimental_prefix_tree=True, session_cache_gb=.5, prefill_chunk=256,
                 backbone_options={"cuda_graphs": False})
    prefix = list(range(1024))
    hot = Plan(prefix, [[7]], (Read(None),))
    eng.run_plans([hot])
    pool = eng.runtime_pool
    plans = [hot] + [Plan(prefix + [i]*320, [[7, i]], (Read(None),)) for i in (8, 9)]
    torch.cuda.synchronize()
    plan = eng.plan_round(plans)
    assert plan.count == 3
    before = pool.manager.stats()["hits"]
    queried = eng.sessions.queried_tokens
    with pool.reserve_round(plan) as r:
        assert len(r.reads) == 1
        launched = eng.forward_launch(plans, mode="batch", reserved=r.inputs)
        assert all(item.writer is None for item in r.requests)
    got = eng.forward_collect(launched)[0]
    assert len(got) == 3
    assert pool.manager.stats()["hits"] - before == 1
    assert eng.sessions.queried_tokens - queried == sum(len(p.prefix) for p in plans)
    assert all(eng.cost(p) == len(p.suffixes[0]) for p in plans)
    torch.cuda.synchronize()
    assert not pool.manager.busy_blocks()
    pool.manager.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("gluon", [False, True])
def test_paged_attention_interleaved_live_and_cached_jobs(gluon):
    from flide.backbones.pack import Job, pack
    from flide.formats.base import Read
    from flide.kernels import attention as kernel
    from flide.runtime.memory.attention_metadata import PackedMaps
    from flide.runtime.memory.checkpoint import PrefixCheckpoint
    from flide.runtime.memory.block_pool import BlockIO

    device = torch.device("cuda:0")
    if gluon and not kernel._gluon_ok(device, torch.bfloat16, 64):
        pytest.skip("Gluon attention unavailable")
    rng = torch.Generator(device=device).manual_seed(42)

    def rand(n):
        return torch.randn(n, 1, 64, dtype=torch.bfloat16, device=device, generator=rng)

    # A 73-token resume in nonconsecutive 17-token pages, with a poisoned tail.
    planes = torch.full((16, 6, 17, 64), float("nan"), device=device, dtype=torch.bfloat16)
    kp, vp = planes[:, 2:4].unsqueeze(-2).unbind(1)
    pool = SimpleNamespace(device=device, rows=17, layers={}, kv={0: (kp, vp)}, kv_planes=[planes])
    mark = PrefixCheckpoint(pool, 73, None, (3, 5, 1, 0, 2))
    entry = Entry(list(range(73)), {73: mark}, {})
    history = rand(73), rand(73)
    for dest, data in zip((kp, vp), history):
        for block, part in zip(mark.blocks, data.split(pool.rows)):
            dest[block, :len(part)] = part

    def job(n, cached, marks=()):
        return Job(list(range(n)), [[1, 2], [3]], [(Read(None),)] * 2, start=73 if cached else 0,
                   resume=entry if cached else None, marks=marks)

    # Two interior saves are skipped, leaving interleaved live segments.
    jobs = [job(73, True), job(149, True, (81, 115)), job(97, False, (45,)), job(92, True, (92,))]
    batch = pack(jobs, device, indexed_context=True)
    target = PrefixCheckpoint(pool, 92, None, (*mark.blocks[:4], 7, 6))
    target.shared_blocks = 4
    io = BlockIO(pool, [mark], {(3, 92): (target, 0)})
    io.resume_ids(batch.resumes)
    io.packed(batch)
    assert io.span_count == 3 and io.block_table.dtype == torch.int32
    assert io.slot_mapping.shape == (19,) and io.slot_mapping.dtype == torch.int64
    bound = sum((PackedMaps.job(job, pool.rows) for job in jobs), PackedMaps())
    assert io.block_table.nbytes + io.slot_mapping.nbytes <= bound.nbytes
    q, k, v = (rand(batch.n_tokens) for _ in range(3))
    io.store(0, k, v)

    def dense(old, live):
        contexts = []
        for j, job in enumerate(jobs):
            if job.start:
                contexts.append(old)
            contexts.append(live[(batch.job == j) & (batch.branch == -1)])
        return torch.cat(contexts)

    qr = batch.key_ranges.T
    ranges = kernel.block_ranges(*qr, 64, 64, exact=True, groups=batch.attn_runs)
    meta = batch.job.int(), batch.branch.int(), batch.positions.int()
    cfg = dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, GLUON=gluon)

    def run(keys, values, **kwargs):
        return kernel.attention(q, keys, values, k, v, meta, meta, meta, ranges, 1/8, cfg=cfg, qranges=qr, **kwargs)

    expected = run(dense(history[0], k), dense(history[1], v))
    actual = run(kp, vp, block_table=io.block_table, cache_page=pool.rows, live_spans=io.span_count)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_packed_schedule_reuses_admitted_capacities(monkeypatch):
    from flide.runtime.engine import Plan, Read
    from flide.runtime.memory.attention_metadata import PackedMaps
    from flide.runtime.schedule import schedule

    eng = _admission_engine()
    plans = [Plan([7] * n, [[1]], (Read(None),)) for n in (56, 24)]
    requests = eng.plan_round(plans).requests
    assert len(requests) == 2
    monkeypatch.setattr(PackedMaps, "limit", lambda *args: pytest.fail("recomputed admitted capacity"))
    batch, = schedule(plans, eng.budget, workspace=eng.backbone.layer_workspace, requests=requests, indexed=False)
    assert batch.layout == requests[-1].cumulative
    assert [piece.request for piece in batch.pieces] == [1, 0]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_paged_tree_rebases_distinct_roots_and_masks_unused_tails(device):
    from flide.kernels.attention_tree import attention_tree
    from flide.runtime.memory.attention_metadata import tree_map_bytes
    from flide.runtime.memory.checkpoint import PrefixCheckpoint
    from flide.runtime.memory.block_pool import BlockIO
    from flide.runtime.tree_plan import TreeRequest, build_tree_plan

    requests = [TreeRequest([i] * 66, [[1]], start=64, cached_pages=[i]) for i in (1, 2)]
    plan = build_tree_plan(requests, page_size=64)
    original = plan.key_ranges.copy()
    pool = SimpleNamespace(device=device, rows=17, layers={})
    roots = [node for node in plan.nodes if node.cached_start]
    assert len(roots) == 2
    entries = {}
    for root, blocks in zip(roots, [(2, 5, 7, 1), (4, 0, 3, 6)]):
        mark = PrefixCheckpoint(pool, 64, None, blocks)
        entries[root.node_id] = Entry([], {64: mark}, {})
    io = BlockIO(pool, [e.states[64] for e in entries.values()], {})
    io.tree(plan, [(nid, entry, 64) for nid, entry in entries.items()], {})
    assert (plan.key_ranges == original).all()
    assert io.block_table.numel() == 8
    assert io.tree_ranges.nbytes + io.block_table.nbytes <= tree_map_bytes(plan, [], pool.rows)
    for root in roots:
        cols = original[0] == root.cached_page_base * 64
        assert (io.tree_ranges[0, cols] == root.cached_page_base * 68).all()
        assert (io.tree_ranges[1, cols] == root.cached_page_base * 68 + 64).all()

    # Every tile sees both roots. Each unused tail contains NaNs.
    shape = (plan.packed_tokens, 1, 64)
    q = torch.zeros(shape, device=device, dtype=torch.bfloat16)
    planes = q.new_full((8, 6, pool.rows, 1, 64), float("nan"))
    kp, vp = planes[:, 2:4].unbind(1)
    for root in roots:
        for i, block in enumerate(entries[root.node_id].states[64].blocks):
            count = min(pool.rows, 64 - i * pool.rows)
            kp[block, :count] = 0
            vp[block, :count] = 1 + root.cached_page_base
    actual = attention_tree(q, q, q, io.tree_ranges, k_pool=kp, v_pool=vp, page_table=io.block_table,
                            page_size=pool.rows)
    sizes = (io.tree_ranges[1::2] - io.tree_ranges[::2]).sum(0)
    expected = (1 + io.tree_ranges[0] // 68) * 64 / sizes
    torch.testing.assert_close(actual, expected.to(q.dtype)[:, None, None].expand_as(actual), rtol=0, atol=0)


@pytest.mark.skipif(not os.getenv("FLIDE_TEST_KNOWLINE") or not torch.cuda.is_available(),
                    reason="requires CUDA and KnowLine weights")
@pytest.mark.parametrize("budget", [0, "auto", 0.5])
def test_pool_budget_without_prefix_tree_never_enables_sessions(budget, monkeypatch):
    from flide.runtime.engine import Engine, Plan, Read

    total = 512 << 20
    monkeypatch.setattr("flide.runtime.memory.capacity.DeviceProfile.available", lambda self, keep=0: total)
    monkeypatch.setattr(SessionCache, "__init__", lambda *a, **kw: pytest.fail("legacy cache initialized"))
    eng = Engine(os.environ["FLIDE_TEST_KNOWLINE"], format="knowline", device="cuda:0",
                 capture=False, budget=512, session_cache_gb=budget, session_min_tokens=64)
    pool = eng.runtime_pool
    assert eng.sessions is eng.state_pool is pool.cache is eng.hit_graphs is None
    assert eng.backbone.layer_workspace.pool is pool
    profile = eng.pool_profile
    assert not profile["prefix_caching"] and profile["budget_bytes"] == total
    assert profile["mode"] == ("manual" if budget == 0.5 else "auto")
    assert pool.blocks == profile["cache_bytes"] == 0
    assert 0 < profile["committed_bytes"] == profile["workspace_bytes"] < total
    eng.warmup()  # streamed offline inference must not submit oversized legacy probes
    plan = Plan(list(range(128)), [[12, 13]], (Read(None),))
    results = [eng.run_plans([plan]) for _ in range(2)]
    assert results[0][0] == results[1][0]
    assert all(stats["tokens"] == plan.tokens for _, stats in results)
    assert eng.cost(plan) == plan.tokens and pool.saved == pool.resumed == 0
