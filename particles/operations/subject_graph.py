# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The ``stitch`` pass's measurement of the subject graph (first step).

Two halves, run by two consolidation passes:

- :func:`run_structural` is the ``stitch`` pass's structural half. It reads the
  belief–subject join over the ACTIVE beliefs, measures the graph
  (:mod:`particles.core.subject_graph`), writes tonight's snapshot (the latest
  two are kept) and the first placement of each subject that has none and was
  created since the pass first ran. It runs store-wide on every run, never
  delta-scoped: one new belief can join two components.
- :func:`measure_graph` is what the ``measure`` pass records under the run
  record's ``graph`` key, read from tonight's snapshot, the first-placement
  record and the delete events.

The pass makes no model call and writes no rung verdict, card or link; those
are the second step's. Id-named subjects (``is_record_id_name``) and subjects
with no ACTIVE belief are not in the graph and are counted apart. Observer
scope is not read.

**When the pass first ran.** A subject created before the pass first ran has
no first placement. The first run's start is carried forward in every snapshot
as ``epoch``; a subject gets its row on the first night it is in the graph, if
it was created at or after the epoch. If every snapshot is dropped, the next
run starts a new epoch, and a subject created in the gap that had no row yet
gets none.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Collection, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.episode import EPISODE_KEY, reading_verdict
from particles.core.record_id import is_record_id_name
from particles.core.rung_ladder import EpisodeVerdict
from particles.core.status import Status
from particles.core.subject_graph import (
    SIZE_BUCKETS,
    STAKE_FLOOR,
    SubjectGraph,
    analyse,
    size_bucket,
    trivia,
)
from particles.operations.stitch import STITCH_ACTION_KEY, STITCH_PAYLOAD_KEY, run_candidates
from particles.store.event_store import (
    OperatorEventType,
    get_event,
    list_events_in_range,
    list_events_since,
)
from particles.store.particle_store import ParticleRow
from particles.store.subject_graph_store import (
    FirstPlacement,
    StoredSnapshot,
    add_first_placements,
    existing_placements,
    first_placements_since,
    latest_snapshots,
    write_snapshot,
)
from particles.store.subject_store import ParticleSubjectRow, SubjectRow

__all__ = [
    "GRAPH_PAYLOAD_KEY",
    "gather_graph",
    "RATE_WINDOW",
    "GraphMeasure",
    "StitchMeasure",
    "StitchRun",
    "measure_graph",
    "render_stitch_line",
    "run_structural",
]

#: The run record's key (additive).
GRAPH_PAYLOAD_KEY = "graph"
#: The window of the first-placement island rate.
RATE_WINDOW = timedelta(days=30)
#: The snapshot payload's format.
_FORMAT = 1
_CHUNK = 500


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


class StitchRun(BaseModel):
    """What the ``stitch`` pass did tonight, for the pass line."""

    run_id: str
    subjects_in_graph: int
    island_subject_share: float
    load_bearing: int
    load_bearing_10plus: int
    first_placements_written: int
    structural_seconds: float
    pass_seconds: float
    #: The candidate half: ``None`` when it did not run.
    identity_candidates: int | None = None
    mention_candidates: int | None = None
    regions_with_admitted_candidate: int | None = None
    cards_built: int | None = None
    judge_calls: int = 0
    candidate_seconds: float | None = None
    #: Why the judges were not asked tonight (a budget stop), or ``None``.
    judge_note: str | None = None


async def _gather(
    session: AsyncSession,
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[tuple[str, str, datetime]]]:
    """The ACTIVE join (graph subjects only, and every subject) and every subject row."""
    subjects = [
        (sid, name, _utc(created))
        for sid, name, created in (
            await session.execute(
                select(SubjectRow.id, SubjectRow.canonical_name, SubjectRow.created_at)
            )
        ).all()
    ]
    id_named = {sid for sid, name, _ in subjects if is_record_id_name(name)}
    known = {sid for sid, _, _ in subjects}
    rows = (
        await session.execute(
            select(ParticleSubjectRow.particle_id, ParticleSubjectRow.subject_id)
            .join(ParticleRow, ParticleRow.id == ParticleSubjectRow.particle_id)
            .where(ParticleRow.status == Status.ACTIVE.value)
        )
    ).all()
    in_graph: dict[str, list[str]] = defaultdict(list)
    named: dict[str, list[str]] = defaultdict(list)
    for pid, sid in rows:
        if sid not in known:
            continue  # a join row a missed delete left behind names nothing
        named[pid].append(sid)
        if sid not in id_named:
            in_graph[pid].append(sid)
    return dict(in_graph), dict(named), subjects


async def gather_graph(session: AsyncSession) -> dict[str, list[str]]:
    """The ACTIVE belief–subject join over the graph's subjects: what :func:`analyse` reads."""
    in_graph, _, _ = await _gather(session)
    return in_graph


async def _session_bound(session: AsyncSession, belief_ids: Collection[str]) -> set[str]:
    """Which of ``belief_ids`` carry a stored ``SESSION_BOUND`` episode reading."""
    ids = list(belief_ids)
    out: set[str] = set()
    for i in range(0, len(ids), _CHUNK):
        for pid, raw in (
            await session.execute(
                select(ParticleRow.id, ParticleRow.properties_json).where(
                    ParticleRow.id.in_(ids[i : i + _CHUNK])
                )
            )
        ).all():
            if not raw:
                continue
            try:
                properties = json.loads(raw)
            except ValueError:
                continue
            if (
                isinstance(properties, dict)
                and reading_verdict(properties.get(EPISODE_KEY)) is EpisodeVerdict.SESSION_BOUND
            ):
                out.add(pid)
    return out


def snapshot_payload(
    graph: SubjectGraph,
    *,
    epoch: datetime,
    id_named_subjects: int,
    subjects_without_beliefs: int,
    load_bearing_trivia: Collection[str],
) -> dict[str, Any]:
    """The snapshot row's payload: the measurement, in plain JSON."""
    return {
        "format": _FORMAT,
        "epoch": epoch.isoformat(),
        "subjects_in_graph": graph.subjects_in_graph,
        "beliefs_in_graph": graph.beliefs_in_graph,
        "subjects_without_beliefs": subjects_without_beliefs,
        "id_named_subjects": id_named_subjects,
        "components": graph.components,
        "main_body": sorted(graph.main_body),
        "main_body_beliefs": graph.main_body_beliefs,
        "islands": [[list(r.subjects), r.beliefs] for r in graph.islands],
        "pendant": [[r.held_by, list(r.subjects), r.beliefs] for r in graph.pendant],
        "pendant_regions": graph.pendant_regions,
        "stakes": {b: list(v) for b, v in sorted(graph.stakes.items())},
        "holders": {s: list(h) for s, h in sorted(graph.holders.items())},
        "load_bearing_trivia": sorted(load_bearing_trivia),
    }


async def run_structural(
    session: AsyncSession,
    *,
    run_id: str,
    started_at: datetime,
    now: datetime | None = None,
    ask_rungs: bool = False,
    judge_calls: int | None = None,
) -> StitchRun:
    """The ``stitch`` pass: measure, snapshot, first placements, and with ``ask_rungs`` the rungs.

    With ``ask_rungs``, the candidate half (:func:`particles.operations.stitch.run_candidates`)
    runs on the same graph and its result is written into the snapshot under
    ``stitch``; ``judge_calls`` caps its model calls.
    """
    begin = time.monotonic()
    taken_at = _utc(now or datetime.now(UTC))
    in_graph, named, subjects = await _gather(session)
    structural_start = time.monotonic()
    graph = analyse(in_graph)
    structural_seconds = time.monotonic() - structural_start

    heavy = graph.load_bearing_at_least(STAKE_FLOOR)
    id_named = {sid for sid, name, _ in subjects if is_record_id_name(name)}
    marked = {b for b in heavy if any(s in id_named for s in named.get(b, ()))}
    marked |= await _session_bound(session, [b for b in heavy if b not in marked])
    trivial = trivia(graph, marked)

    with_beliefs = {s for subjects_of in named.values() for s in subjects_of}
    without = sum(1 for sid, _, _ in subjects if sid not in with_beliefs and sid not in id_named)

    previous = [s for s in await latest_snapshots(session) if s.run_id != run_id]
    epoch = _epoch(previous, _utc(started_at))

    created = {sid: c for sid, _, c in subjects}
    candidates = [s for s in sorted(graph.main_body) if created.get(s, epoch) >= epoch]
    island_subjects = [s for r in graph.islands for s in r.subjects]
    candidates += [s for s in sorted(island_subjects) if created.get(s, epoch) >= epoch]
    placed = await existing_placements(session, candidates)
    written = await add_first_placements(
        session,
        (
            FirstPlacement(
                subject_id=s,
                run_id=run_id,
                placed_at=taken_at,
                placement="main_body" if s in graph.main_body else "island",
            )
            for s in candidates
            if s not in placed
        ),
    )

    payload = snapshot_payload(
        graph,
        epoch=epoch,
        id_named_subjects=len(id_named),
        subjects_without_beliefs=without,
        load_bearing_trivia=trivial,
    )
    candidate_run = None
    if ask_rungs:
        candidate_run, carded = await run_candidates(
            session,
            graph,
            in_graph,
            previous_carded=_carded_keys(previous),
            judge_calls=judge_calls,
        )
        payload[STITCH_PAYLOAD_KEY] = candidate_run.payload(carded)
    pass_seconds = time.monotonic() - begin
    payload["structural_seconds"] = round(structural_seconds, 3)
    payload["pass_seconds"] = round(pass_seconds, 3)
    payload["first_placements_written"] = written
    await write_snapshot(session, run_id=run_id, taken_at=taken_at, payload=payload)
    return StitchRun(
        run_id=run_id,
        subjects_in_graph=graph.subjects_in_graph,
        island_subject_share=graph.island_subject_share,
        load_bearing=len(graph.stakes),
        load_bearing_10plus=len(heavy),
        first_placements_written=written,
        structural_seconds=structural_seconds,
        pass_seconds=pass_seconds,
        identity_candidates=candidate_run.identity_candidates if candidate_run else None,
        mention_candidates=candidate_run.mention_candidates if candidate_run else None,
        regions_with_admitted_candidate=(
            candidate_run.regions_with_admitted_candidate if candidate_run else None
        ),
        cards_built=candidate_run.cards_built if candidate_run else None,
        judge_calls=candidate_run.judge_calls if candidate_run else 0,
        candidate_seconds=candidate_run.seconds if candidate_run else None,
    )


def _carded_keys(previous: list[StoredSnapshot]) -> set[str]:
    """The regions the newest earlier snapshot carded."""
    for snapshot in previous:
        block = snapshot.payload.get(STITCH_PAYLOAD_KEY)
        if isinstance(block, dict):
            return {
                c["key"]
                for c in block.get("carded", [])
                if isinstance(c, dict) and isinstance(c.get("key"), str)
            }
        return set()
    return set()


def _epoch(previous: list[StoredSnapshot], started_at: datetime) -> datetime:
    """When the pass first ran: carried in the newest earlier snapshot, else this run."""
    for snapshot in previous:
        raw = snapshot.payload.get("epoch")
        if isinstance(raw, str):
            try:
                return _utc(datetime.fromisoformat(raw))
            except ValueError:
                continue
    return started_at


class LeftMainBody(BaseModel):
    """Subjects in the main body at the previous snapshot and not at this one."""

    previous_run_id: str
    subjects: int
    #: Of them, those held on (at the previous snapshot) by a belief that is no
    #: longer ACTIVE or that an operator event since names, those named by a
    #: belief retired since, and those an event since names: a retirement,
    #: merge, link change or delete.
    held_by_changed: int
    #: Most of the previous main body is no longer in it: another component
    #: became the largest, so ``subjects`` counts a swap, not departures.
    main_body_replaced: bool = False


class IslandBucket(BaseModel):
    """Islands of one size bucket: how many, their subjects, and that share of the graph."""

    islands: int = 0
    subjects: int = 0
    share: float = 0.0


class StitchMeasure(BaseModel):
    """The candidate half's part of the ``graph`` key."""

    identity_candidates: int = 0
    mention_candidates: int = 0
    #: Per rung stamp: ``state`` (shadow or admitted) and its verdicts by
    #: region size bucket.
    verdicts: dict[str, dict[str, Any]] = {}
    cards_built: int = 0
    carded: int = 0
    judge_calls: int = 0
    judge_waiting: int = 0
    #: The owner's actions on stitch cards since the previous snapshot, by
    #: action (``merge``, ``link``, ``separate``), and how many of those or
    #: earlier ones were undone in that time.
    actions: dict[str, int] = {}
    undone: int = 0
    candidate_seconds: float = 0.0


class GraphMeasure(BaseModel):
    """The run record's ``graph`` key."""

    run_id: str
    subjects_in_graph: int
    subjects_without_beliefs: int
    id_named_subjects: int
    components: int
    main_body_subjects: int
    main_body_beliefs: int
    island_subject_share: float
    islands_by_bucket: dict[str, IslandBucket]
    pendant_regions: int
    pendant_subjects: int
    load_bearing: int
    load_bearing_10plus: int
    load_bearing_trivia: int
    first_placements_30d: int
    new_subject_island_rate_30d_raw: float | None
    new_subject_island_rate_30d: float | None
    first_placements_deleted_30d: dict[str, int]
    left_main_body: LeftMainBody | None
    regions_with_admitted_candidate: int = 0
    stitch: StitchMeasure | None = None
    structural_seconds: float
    pass_seconds: float

    def payload(self) -> dict[str, Any]:
        """The ``graph`` key's value."""
        return self.model_dump(mode="json")


def _rate(island: int, total: int) -> float | None:
    return island / total if total else None


async def measure_graph(
    session: AsyncSession, *, run_id: str, now: datetime | None = None
) -> GraphMeasure | None:
    """The ``graph`` key for the run ``run_id``, or ``None`` when it wrote no snapshot."""
    snapshots = await latest_snapshots(session)
    own = next((s for s in snapshots if s.run_id == run_id), None)
    if own is None:
        return None
    p = own.payload
    at = _utc(now or own.taken_at)
    since = at - RATE_WINDOW

    rows = [r for r in await first_placements_since(session, since) if r.placed_at <= at]
    island = sum(1 for r in rows if r.placement == "island")
    present = {r.subject_id for r in rows}
    deleted: dict[str, FirstPlacement] = {}
    for event in await list_events_in_range(
        session, event_type=OperatorEventType.SUBJECT_DELETED, since=since
    ):
        raw = (event.payload or {}).get("first_placement")
        if not isinstance(raw, Mapping):
            continue
        row = FirstPlacement.from_payload(raw)
        if row is None or not since <= row.placed_at <= at or row.subject_id in present:
            continue
        deleted[row.subject_id] = row  # a later delete of a restored subject names it again
    deleted_island = sum(1 for r in deleted.values() if r.placement == "island")

    islands = p.get("islands") or []
    in_graph = int(p.get("subjects_in_graph", 0))
    by_bucket = {b: IslandBucket() for b in SIZE_BUCKETS}
    island_subjects = 0
    for subjects, beliefs in islands:
        bucket = by_bucket[size_bucket(int(beliefs))]
        bucket.islands += 1
        bucket.subjects += len(subjects)
        island_subjects += len(subjects)
    for bucket in by_bucket.values():
        bucket.share = bucket.subjects / in_graph if in_graph else 0.0

    stakes: Mapping[str, list[int]] = p.get("stakes") or {}
    pendant = p.get("pendant") or []
    block = p.get(STITCH_PAYLOAD_KEY)
    stitch = (
        await _stitch_measure(session, own, snapshots, block) if isinstance(block, dict) else None
    )
    return GraphMeasure(
        run_id=run_id,
        subjects_in_graph=in_graph,
        subjects_without_beliefs=int(p.get("subjects_without_beliefs", 0)),
        id_named_subjects=int(p.get("id_named_subjects", 0)),
        components=int(p.get("components", 0)),
        main_body_subjects=len(p.get("main_body") or []),
        main_body_beliefs=int(p.get("main_body_beliefs", 0)),
        island_subject_share=island_subjects / in_graph if in_graph else 0.0,
        islands_by_bucket=by_bucket,
        pendant_regions=int(p.get("pendant_regions", 0)),
        pendant_subjects=sum(len(r[1]) for r in pendant),
        load_bearing=len(stakes),
        load_bearing_10plus=sum(1 for v in stakes.values() if v[1] >= STAKE_FLOOR),
        load_bearing_trivia=len(p.get("load_bearing_trivia") or []),
        first_placements_30d=len(rows),
        new_subject_island_rate_30d_raw=_rate(island, len(rows)),
        new_subject_island_rate_30d=_rate(island + deleted_island, len(rows) + len(deleted)),
        first_placements_deleted_30d={
            "main_body": len(deleted) - deleted_island,
            "island": deleted_island,
        },
        left_main_body=await _left_main_body(session, own, snapshots),
        regions_with_admitted_candidate=(
            int(block.get("regions_with_admitted_candidate", 0)) if isinstance(block, dict) else 0
        ),
        stitch=stitch,
        structural_seconds=float(p.get("structural_seconds", 0.0)),
        pass_seconds=float(p.get("pass_seconds", 0.0)),
    )


async def _stitch_measure(
    session: AsyncSession,
    own: StoredSnapshot,
    snapshots: list[StoredSnapshot],
    block: Mapping[str, Any],
) -> StitchMeasure:
    """The candidate half's counts, and the owner's actions on its cards since the last snapshot."""
    previous = next((s for s in snapshots if s.taken_at < own.taken_at), None)
    actions: dict[str, int] = {}
    undone = 0
    if previous is not None:
        events = [
            e
            for e in await list_events_since(session, since=previous.taken_at)
            if e.event_type is not OperatorEventType.CONSOLIDATION_RUN
            and _utc(e.occurred_at) <= own.taken_at
        ]
        stitched: dict[str, bool] = {}
        for event in events:
            payload = event.payload or {}
            action = payload.get(STITCH_ACTION_KEY)
            if isinstance(action, str):
                actions[action] = actions.get(action, 0) + 1
                stitched[event.event_id] = True
        for event in events:
            payload = event.payload or {}
            reversed_id = payload.get("reverses") or payload.get("undoes")
            if not isinstance(reversed_id, str):
                continue
            if reversed_id not in stitched:
                original = await get_event(session, reversed_id)
                stitched[reversed_id] = bool(
                    original is not None
                    and isinstance((original.payload or {}).get(STITCH_ACTION_KEY), str)
                )
            undone += stitched[reversed_id]
    verdicts = block.get("verdicts")
    return StitchMeasure(
        identity_candidates=int(block.get("identity_candidates", 0)),
        mention_candidates=int(block.get("mention_candidates", 0)),
        verdicts=verdicts if isinstance(verdicts, dict) else {},
        cards_built=int(block.get("cards_built", 0)),
        carded=len(block.get("carded") or []),
        judge_calls=int(block.get("judge_calls", 0)),
        judge_waiting=int(block.get("judge_waiting", 0)),
        actions=actions,
        undone=undone,
        candidate_seconds=float(block.get("candidate_seconds", 0.0)),
    )


async def _left_main_body(
    session: AsyncSession, own: StoredSnapshot, snapshots: list[StoredSnapshot]
) -> LeftMainBody | None:
    """Compare tonight's main body with the previous snapshot's; ``None`` with no previous one."""
    previous = next((s for s in snapshots if s.taken_at < own.taken_at), None)
    if previous is None:
        return None
    before = set(previous.payload.get("main_body") or [])
    left = before - set(own.payload.get("main_body") or [])
    replaced = len(left) * 2 > len(before)
    if not left:
        return LeftMainBody(previous_run_id=previous.run_id, subjects=0, held_by_changed=0)
    holders: Mapping[str, list[str]] = previous.payload.get("holders") or {}
    named: set[str] = set()
    for event in await list_events_since(session, since=previous.taken_at):
        if event.event_type is OperatorEventType.CONSOLIDATION_RUN:
            continue
        named.update(r.ref_id for r in event.refs)
    held_ids = {b for s in left for b in holders.get(s, [])}
    active = await _still_active(session, held_ids)
    # A cut made by retiring several beliefs of one block leaves no single
    # holder: the subjects those retirements named count too.
    retired_on = await _named_by_retired_since(session, left, previous.taken_at)
    changed = sum(
        1
        for subject in left
        if subject in named
        or subject in retired_on
        or any(b in named or b not in active for b in holders.get(subject, []))
    )
    return LeftMainBody(
        previous_run_id=previous.run_id,
        subjects=len(left),
        held_by_changed=changed,
        main_body_replaced=replaced,
    )


async def _named_by_retired_since(
    session: AsyncSession, subject_ids: Collection[str], since: datetime
) -> set[str]:
    """Which of ``subject_ids`` a belief retired at or after ``since`` names."""
    ids = list(subject_ids)
    out: set[str] = set()
    for i in range(0, len(ids), _CHUNK):
        out.update(
            (
                await session.execute(
                    select(ParticleSubjectRow.subject_id)
                    .join(ParticleRow, ParticleRow.id == ParticleSubjectRow.particle_id)
                    .where(
                        ParticleSubjectRow.subject_id.in_(ids[i : i + _CHUNK]),
                        ParticleRow.status != Status.ACTIVE.value,
                        ParticleRow.retired_at >= since,
                    )
                )
            ).scalars()
        )
    return out


async def _still_active(session: AsyncSession, belief_ids: Collection[str]) -> set[str]:
    """Which of ``belief_ids`` are still ACTIVE."""
    ids = list(belief_ids)
    out: set[str] = set()
    for i in range(0, len(ids), _CHUNK):
        out.update(
            (
                await session.execute(
                    select(ParticleRow.id).where(
                        ParticleRow.id.in_(ids[i : i + _CHUNK]),
                        ParticleRow.status == Status.ACTIVE.value,
                    )
                )
            ).scalars()
        )
    return out


def render_stitch_line(run: StitchRun) -> str:
    """The pass line: graph size, island share, load-bearing beliefs, rows written."""
    return (
        (
            f"{run.subjects_in_graph:,} subjects in the graph, "
            f"{run.island_subject_share:.1%} on islands, "
            f"{run.load_bearing:,} load-bearing ({run.load_bearing_10plus:,} holding 10+ beliefs), "
            f"{run.first_placements_written:,} first placement(s), "
            f"{run.structural_seconds:.1f}s structural"
        )
        + (
            ""
            if run.identity_candidates is None
            else (
                f"; {run.identity_candidates:,} identity and {run.mention_candidates:,} mention "
                f"candidate(s), {run.regions_with_admitted_candidate:,} region(s) with an admitted "
                f"candidate, {run.cards_built:,} new card(s), {run.judge_calls:,} judge call(s)"
            )
        )
        + (f"; judges not asked: {run.judge_note}" if run.judge_note else "")
    )
