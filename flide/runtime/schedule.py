"""Cut plans into micro-batches under a token budget.

Plans are sorted by token count so a micro-batch holds plans of similar size. A plan larger than the
budget is split by its suffixes into pieces that each carry the full prefix; a piece that still exceeds
the budget (one long branch, or a prefix longer than the budget with up to a budget of branches on it)
gets a micro-batch of its own. A backbone that keeps a recurrent state for every prefix level of a micro-batch
caps their number too (`group`'s `slots`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..formats.base import Plan, Read
from ..backbones.pack import Job
from .memory.admission import PackedLayout, PackedPlanner
from .memory.budget import WorkspaceCapacityError
from .memory.attention_metadata import PackedMaps
from .memory.checkpoint import PrefixCheckpoint


@dataclass
class Piece:
    request: int                 # index into the plans
    branches: list[int]          # branch indices of that plan carried by this piece
    job: Job
    layout: PackedLayout | None = None


@dataclass
class MicroBatch:
    pieces: list[Piece] = field(default_factory=list)
    tokens: int = 0
    layout: PackedLayout | None = None

    @property
    def maps(self):
        return self.layout.maps if self.layout else PackedMaps()


def plan_levels(plan: Plan, start=0, marks=(), *, dense=False) -> int:
    """Count recurrent slots before the plan is split into smaller jobs."""
    if plan.attention == "causal_options":
        # Even a completely cached state has a parent slot for its instructions.
        return 1 + sum(map(len, plan.segments))
    n = len(plan.prefix)
    return int(start < n or dense) + sum(start < m < n for m in marks)


def _piece(i: int, plan: Plan, branches: list[int], session: dict | None = None, first: bool = True) -> Piece:
    """`session` (start, resume, marks) resumes the prefix from a saved state; only the first piece of a plan
    saves states at the marks."""
    extra = {}
    if session:
        extra = {"start": session.get("start", 0), "resume": session.get("resume"),
                 "marks": session.get("marks", ()) if first else ()}
    if plan.attention == "causal_options":
        extra["option_groups"] = tuple(plan.segments[b] for b in branches)
    media = None if plan.branch_media is None else [plan.branch_media[b] for b in branches]
    job = Job(plan.prefix, [plan.suffixes[b] for b in branches], [plan.branch_reads(b) for b in branches],
              plan.vision, plan.positions, plan.offset, blocks=plan.attention == "blocks",
              prefix_two_way=plan.attention == "prefix", media=media, **extra)
    return Piece(i, branches, job)


def option_ranges(plan: Plan, budget: int, start: int, slots: int | None, planner: PackedPlanner | None,
                  maps: PackedMaps, *, first_maps: PackedMaps | None = None) -> tuple[range, ...]:
    """Pack whole decision groups. A cached root still occupies one recurrent slot.

    The token budget is a batching target. Only the workspace and slot limits
    are hard constraints, including for a group running alone.
    """
    live = len(plan.prefix) - start
    room = budget if live >= budget else budget - live
    # Most plans fit as a whole. Reuse the admitted limit in that case.
    total = plan.tokens - start
    depth = plan_levels(plan, start)
    if (total <= budget and (slots is None or depth <= slots)
            and (planner is None or total <= planner.layout(total, depth, first_maps or maps).limit)):
        return (range(len(plan.suffixes)),)

    left, tokens, depth = 0, 0, 1
    ranges = []
    for b, (suffix, group) in enumerate(zip(plan.suffixes, plan.segments, strict=True)):
        size, count = len(suffix), len(group)
        while True:
            rows, levels = live + tokens + size, depth + count
            metadata = first_maps if left == 0 and first_maps is not None else maps
            limit = planner.layout(rows, levels, metadata).limit if planner else None
            if ((slots is None or levels <= slots) and (limit is None or rows <= limit)
                    and (b == left or tokens + size <= room)):
                break
            if b == left:
                if slots is not None and levels > slots:
                    raise WorkspaceCapacityError(f"decision group {b} needs {levels} recurrent slots, limit {slots}")
                raise WorkspaceCapacityError(
                    f"decision group {b} needs {rows} tokens with {levels} recurrent slots, workspace limit {limit}")
            ranges.append(range(left, b))
            left, tokens, depth = b, 0, 1
        tokens += size
        depth += count
    ranges.append(range(left, len(plan.suffixes)))
    return tuple(ranges)


def option_pieces(i: int, plan: Plan, ranges: tuple[range, ...], session: dict | None) -> list[Piece]:
    return [_piece(i, plan, list(branches), session, first=branches.start == 0) for branches in ranges]


def _schedule_options(i, plan, budget, session, slots, planner, indexed):
    start = (session or {}).get("start", 0)
    maps = PackedMaps()
    first_maps = None
    if planner and indexed and session:
        page = planner.workspace.pool.rows
        dense = bool(start and not isinstance(session["resume"].states[start], PrefixCheckpoint))
        n = len(plan.prefix)
        maps = PackedMaps.prefix(n, start, (), page, dense=dense)
        if session["marks"]:
            # Only the first piece saves the state. Drop the optional write
            # if even its first group cannot carry the write metadata.
            first_maps = PackedMaps.prefix(n, start, session["marks"], page, dense=dense)
            first = planner.layout(n - start + len(plan.suffixes[0]), 1 + len(plan.segments[0]), first_maps)
            if first.tokens > first.limit:
                session = dict(session, marks=())
                first_maps = None
    ranges = option_ranges(plan, budget, start, slots, planner, maps, first_maps=first_maps)
    return option_pieces(i, plan, ranges, session)


def split_plan(i: int, plan: Plan, budget: int, session: dict | None = None) -> list[Piece]:
    if plan.branch_media is not None and (not plan.prefix or len(plan.branch_media) != len(plan.suffixes)):
        raise ValueError("media inside branches needs a prefix and one entry per branch")
    if not plan.prefix:
        if plan.attention == "prefix":
            raise ValueError("attention \"prefix\" needs a prefix")
        # sequences of their own: each is a job whose last token is its one branch; under block attention the whole
        # sequence is the job's prefix (one block) and a copy of its last token the branch, which nothing reads
        blocks = plan.attention in ("blocks", "set")
        if plan.vision is not None and plan.attention not in ("blocks", "set"):
            raise ValueError("a plan without a prefix takes media under block or set attention only")
        out = []
        for b, s in enumerate(plan.suffixes):
            if len(s) < 2:
                raise ValueError("a sequence of its own needs at least two tokens")
            if blocks:
                reads = tuple(Read(r.head, r.layer, tuple(p - 1 if p < 0 else p for p in r.positions))
                              for r in plan.branch_reads(b))
                vision = plan.vision[b] if isinstance(plan.vision, list) else plan.vision   # "set": one per sequence
                media = {} if vision is None else {"vision": vision, "positions": plan.positions[b],
                                                   "offset": plan.offset[b]}
                if plan.attention == "set":   # each sequence holds the request's media at its head
                    out.append(Piece(i, [b], Job(s, [s[-1:]], [reads], segments=tuple(plan.segments[b]), **media)))
                else:
                    out.append(Piece(i, [b], Job(s, [s[-1:]], [reads], blocks=True, **media)))
            else:
                out.append(Piece(i, [b], Job(s[:-1], [s[-1:]], [plan.branch_reads(b)])))
        return out
    if plan.tokens - (session or {}).get("start", 0) <= budget:
        return [_piece(i, plan, list(range(len(plan.suffixes))), session)]
    P = len(plan.prefix) - (session or {}).get("start", 0)
    # the branch tokens a piece takes on top of its prefix: what the budget leaves; a prefix that fills the budget alone
    # runs whole in every piece anyway, so a piece of one branch saves no memory and computes the prefix once per branch;
    # its pieces take up to a budget of branch tokens instead
    room = budget if P >= budget else budget - P
    pieces, cur, size = [], [], 0
    for b, s in enumerate(plan.suffixes):
        if cur and size + len(s) > room:
            pieces.append(_piece(i, plan, cur, session, first=not pieces))
            cur, size = [], 0
        cur.append(b)
        size += len(s)
    pieces.append(_piece(i, plan, cur, session, first=not pieces))
    return pieces


def schedule(plans: Sequence[Plan | None], budget: int, sessions: dict | None = None,
             slots: int | None = None, *, workspace=None, requests=(), indexed=True) -> list[MicroBatch]:
    planner = PackedPlanner(workspace, requests) if workspace is not None else None
    grouped = planner is not None and getattr(workspace.pool, "store", None) is not None
    pieces = []
    for i, p in enumerate(plans):
        if p is not None:
            session = (sessions or {}).get(i)
            if p.attention == "causal_options":
                pieces.extend(_schedule_options(i, p, budget, session, slots, planner, indexed))
                continue
            cap = budget
            layout = requests[i].packed if requests else None
            if grouped and p.prefix and layout is None:
                start = (session or {}).get("start", 0)
                layout = planner.layout(p.tokens - start, 1, PackedMaps(rows=len(p.prefix)))
            mandatory = layout
            if planner and indexed and not grouped and session:
                start, marks = session["start"], session["marks"]
                live = len(p.prefix) - start
                dense = bool(start and not isinstance(session["resume"].states[start], PrefixCheckpoint))
                required = live + max(map(len, p.suffixes))
                while True:
                    if mandatory and not marks:
                        layout = mandatory
                        limit = layout.limit
                        break
                    maps = PackedMaps.prefix(len(p.prefix), start, marks, workspace.pool.rows, dense=dense)
                    depth = plan_levels(p, start, marks, dense=dense)
                    layout = planner.layout(p.tokens - start, depth, maps)
                    limit = layout.limit
                    if required <= limit:
                        break
                    if not marks:
                        raise WorkspaceCapacityError(f"prefix and branch need {required} tokens, workspace limit {limit}")
                    # Drop optional forks first, then the terminal save. Reads stay pinned.
                    marks = marks[1:]
                    session = dict(session, marks=marks)
            if layout:
                live = len(p.prefix) - (session or {}).get("start", 0)
                cap = min(budget, layout.limit)
                if live >= cap and live + cap > layout.limit:
                    cap = layout.limit
            split = split_plan(i, p, cap, session)
            if p.prefix and planner:
                for piece in split:
                    # Only the first piece writes optional checkpoints.
                    selected = layout if piece is split[0] else mandatory
                    if selected and selected.tokens != piece.job.tokens:
                        selected = planner.layout(piece.job.tokens, selected.levels, selected.maps)
                    piece.layout = selected
            pieces.extend(split)
    return group(pieces, budget, slots, planner=planner, indexed=indexed)


def levels(job: Job) -> int:
    """Recurrent workspace slots. A complete pooled hit needs only its read lease."""
    if job.option_groups:
        return 1 + sum(map(len, job.option_groups))   # state plus each instruction
    if job.start and job.start == len(job.prefix) and isinstance(job.resume.states[job.start], PrefixCheckpoint):
        return 0
    return 1 + len({m for m in job.marks if job.start < m < len(job.prefix)})


def group(pieces: list[Piece], budget: int, slots: int | None = None, *, planner=None, indexed=True) -> list[MicroBatch]:
    """Validate all final shapes before the first launch, shortest pieces first."""
    batches: list[MicroBatch] = []
    cur = MicroBatch()
    held = 0
    for piece in sorted(pieces, key=lambda x: x.job.tokens):
        t = piece.job.tokens
        layout = piece.layout
        n = layout.levels if layout else 0
        if not layout and (planner or slots is not None):
            n = levels(piece.job)
        if planner and layout is None:
            if getattr(planner.workspace.pool, "store", None) is not None:
                maps = PackedMaps(rows=len(piece.job.prefix))
            else:
                maps = PackedMaps.job(piece.job, planner.workspace.pool.rows) if indexed else PackedMaps()
            layout = planner.layout(t, n, maps)
        if layout and t > layout.limit:
            raise WorkspaceCapacityError(f"layer workspace token limit {max(layout.limit, 0)}, "
                                         f"unsplittable piece needs {t}")
        candidate = layout
        if cur.pieces:
            full = (cur.tokens + t > budget or (slots is not None and held + n > slots)
                    or bool(piece.job.option_groups) != bool(cur.pieces[0].job.option_groups))
            if not full and planner:
                candidate = planner.layout(cur.tokens + t, held + n, cur.maps + layout.maps)
                full = candidate.tokens > candidate.limit
            if full:
                batches.append(cur)
                cur = MicroBatch()
                held = 0
                candidate = layout
        cur.layout = candidate
        cur.pieces.append(piece)
        cur.tokens += t
        held += n
    if cur.pieces:
        batches.append(cur)
    return batches

# SPDX-License-Identifier: Apache-2.0
