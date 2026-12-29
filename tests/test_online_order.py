"""The online batcher's order of requests, without a GPU: arrival order without the session cache; with it, the
soonest done first, a request costing more than twice its round so far kept for the next round, and a long request
not overtaken by short ones that come after it would be done.

    python tests/test_online_order.py
"""
import concurrent.futures as cf
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.runtime.online import Batcher, _Item, _Pending  # noqa: E402


class Plan:
    def __init__(self, name, tokens, cost):
        self.name, self.tokens, self.cost = name, tokens, cost


class Engine:
    def __init__(self, sessions):
        self.sessions = sessions

    def cost(self, plan):
        return plan.cost


def batcher(sessions, rate=0.0, max_tokens=8192):
    b = Batcher.__new__(Batcher)
    b.engine = Engine(sessions)
    b.window, b.gather, b._planning = 0.0, 0.002, 0
    b.max_round_tokens = max_tokens
    b._carry = None
    b.q = _Pending()
    b.ordered = sessions is not None
    b._waiting = []
    b._count = threading.Lock()
    b.runtime_capacity_errors = b.runtime_failures = 0
    b.reordered = b.starvation_protected = 0
    b._computed, b._busy, b._last = (int(rate), 1.0, 0.0) if rate else (0, 0.0, 0.0)
    return b


def put(b, name, t_in, tokens, cost):
    item = _Item(Plan(name, tokens, cost), cf.Future(), t_in=t_in)
    b.q.put(item)
    return item


def rounds(b):
    out = []
    while True:
        items = b._take_ordered(False) if b.ordered else b._take(False)
        if not items:
            return out
        out.append([it.plan.name for it in items])


def main():
    fails = 0

    def check(name, got, want):
        nonlocal fails
        ok = got == want
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else f' (got {got}, want {want})'}")

    # without the session cache: arrival order, rounds cut at the token budget
    b = batcher(None)
    put(b, "long", 0.00, 4000, 4000)
    put(b, "agent1", 0.10, 3000, 300)
    put(b, "agent2", 0.12, 3500, 400)
    check("no sessions: arrival order", rounds(b), [["long", "agent1"], ["agent2"]])

    # with it, before any round has run (no rate yet): arrival order too
    b = batcher(object())
    put(b, "long", 0.00, 4000, 4000)
    put(b, "agent1", 0.10, 3000, 300)
    check("sessions, no rate yet: arrival order", rounds(b)[0][0], "long")

    # at 10 000 tokens a second the long one is done at 0.40 s, the agents at 0.13 and 0.16 s: they go first, and the
    # long one (more than twice what their round holds) waits for the next round
    b = batcher(object(), rate=10_000)
    put(b, "long", 0.00, 4000, 4000)
    put(b, "agent1", 0.10, 3000, 300)
    put(b, "agent2", 0.12, 3500, 400)
    check("short steps go ahead of a long request", rounds(b), [["agent1", "agent2"], ["long"]])

    # an agent step that comes after the long one would be done does not overtake it; it joins its round
    b = batcher(object(), rate=10_000)
    put(b, "long", 0.00, 4000, 4000)
    put(b, "agent", 0.50, 3000, 300)
    check("a long request is not overtaken once due", rounds(b), [["long", "agent"]])

    # the token budget still cuts a round
    b = batcher(object(), rate=10_000, max_tokens=6000)
    put(b, "agent1", 0.00, 3000, 300)
    put(b, "agent2", 0.00, 3500, 300)
    check("the round budget holds", rounds(b), [["agent1"], ["agent2"]])

    # requests of similar cost share a round
    b = batcher(object(), rate=10_000)
    put(b, "one1", 0.00, 2000, 2000)
    put(b, "one2", 0.01, 3000, 3000)
    check("similar requests share a round", rounds(b), [["one1", "one2"]])

    # a request cancelled while it waits for its round leaves it (the client went away)
    b = batcher(object(), rate=10_000)
    put(b, "long", 0.00, 4000, 4000)
    gone = put(b, "agent1", 0.10, 3000, 300)
    put(b, "agent2", 0.12, 3500, 400)
    b._pull(0)
    gone.future.cancel()
    check("a cancelled request leaves the waiting list", rounds(b), [["agent2"], ["long"]])

    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0


def test_failed_launch_never_replays_independent_or_live_requests():
    from flide.runtime.memory.budget import WorkspaceCapacityError

    b = batcher(None)
    calls = []

    def launch(plans, mode):
        calls.append([p.name for p in plans])
        raise WorkspaceCapacityError("injected after launch")

    b.engine.forward_launch = launch
    for stream in (None, "live"):
        items = [put(b, name, 0, 1, 1) for name in ("long", "ok")]
        items[1].plan.stream = stream
        assert not list(b._launch_rounds(items))
        assert all(isinstance(it.future.exception(0), WorkspaceCapacityError) for it in items)
    assert calls == [["long", "ok"], ["long", "ok"]]
    assert b.runtime_capacity_errors == b.runtime_failures == 2


def test_collection_failure_does_not_replay():
    b = batcher(None)
    calls = []

    def collect(launched):
        calls.append(launched)
        raise RuntimeError("injected collection failure")

    b.engine.forward_collect = collect
    items = [put(b, name, 0, 1, 1) for name in ("first", "second")]
    b._deliver(items, "submitted", 0)
    assert calls == ["submitted"]
    assert all(isinstance(it.future.exception(0), RuntimeError) for it in items)
    assert b.runtime_failures == 1 and b.runtime_capacity_errors == 0


def test_rank_only_four_and_protect_after_one_submission():
    b = batcher(object(), rate=10000, max_tokens=100)
    head, second, third, fourth, fifth = [
        put(b, str(i), 0, 100, cost) for i, cost in enumerate((95, 80, 70, 20, 1))]
    selected = b._take_ordered(False)
    assert selected == [fourth]  # Fifth would have won an unbounded sort.
    assert head.bypasses == 0
    b._record_launch(selected)
    assert head.bypasses == 1 and b.reordered == 1
    put(b, "arrival", 0, 100, 1)
    protected = b._take_ordered(False)
    assert protected == [head]
    b._record_launch(protected)
    assert b.starvation_protected == 1
    assert b._take_ordered(False) == [fifth]


def test_deferred_head_refresh_and_cancellation():
    b = batcher(object(), rate=10000, max_tokens=300)
    a, b1, c = [put(b, name, 0, 100, cost) for name, cost in zip("abc", (80, 60, 70))]
    assert b._take_ordered(False) == [b1, c, a]
    # Only b fit. Restore FIFO for the remaining two before the next selection.
    b._waiting[:0] = [c, a]
    b._record_launch([b1])
    assert a.bypasses == 1
    a.future.cancel()
    c.plan.cost = 1
    put(b, "new", 0, 100, 20)
    assert b._take_ordered(False) == [c]
    assert c.cost == 1 and b.starvation_protected == 0


def test_bad_estimate_does_not_block_other_requests():
    b = batcher(object(), rate=10000, max_tokens=10)
    bad, good = [put(b, name, 0, 10, cost) for name, cost in (("bad", 9), ("good", 2))]
    b._pull(0)

    def estimate(plan):
        if plan is bad.plan:
            raise ValueError("invalid prefix")
        return plan.cost

    b.engine.cost = estimate
    assert b._take_ordered(False) == [good]
    assert isinstance(bad.future.exception(0), ValueError)


def test_pooled_requests_beyond_window_share_round():
    b = batcher(object(), rate=10000, max_tokens=12)
    b.engine.state_pool = object()
    items = [put(b, str(i), 0, 200, 2) for i in range(7)]
    assert b._take_ordered(False) == items[:6]
    assert b._take_ordered(False) == items[6:]
