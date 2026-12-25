# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The ``stitch`` pass's snapshot, first placements and ``graph`` key (first step)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from particles.core.episode import EPISODE_KEY
from particles.core.schema import Confidence, Particle, Subject, UncertaintyNature
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.operations.consolidation import ConsolidationReport, build_run_payload
from particles.operations.consolidation_metrics import graph_readings
from particles.operations.subject_graph import measure_graph, run_structural
from particles.store.event_store import EventRefKind, OperatorEventType, list_events
from particles.store.particle_store import ParticleRow, insert_particle
from particles.store.subject_graph_store import (
    SubjectFirstPlacementRow,
    SubjectGraphSnapshotRow,
    latest_snapshots,
)
from particles.store.subject_store import delete_subject, insert_subject, restore_deleted_subject

T0 = datetime(2026, 12, 1, tzinfo=UTC)


async def _subject(session: Any, name: str, created: datetime = T0) -> str:
    subject = Subject(canonical_name=name, asserted_by="operator", created_at=created)
    await insert_subject(session, subject)
    return subject.id


async def _subjects(session: Any, *names: str) -> list[str]:
    return [await _subject(session, n) for n in names]


async def _belief(
    session: Any, subject_ids: list[str], *, properties: dict[str, Any] | None = None
) -> str:
    p = Particle(
        content="A claim.",
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="general-extractor",
        subject_ids=subject_ids,
        properties=properties,
    )
    await insert_particle(session, p)
    await session.flush()
    return p.id


async def _placements(session: Any) -> dict[str, str]:
    rows = (await session.execute(select(SubjectFirstPlacementRow))).scalars()
    return {r.subject_id: r.placement for r in rows}


async def _run(session: Any, at: datetime) -> str:
    run_id = at.isoformat()
    await run_structural(session, run_id=run_id, started_at=at, now=at)
    await session.flush()
    return run_id


class TestStructuralHalf:
    @pytest.mark.asyncio
    async def test_snapshot_counts_and_exclusions(self, db_session: Any) -> None:
        a, b, c = await _subjects(db_session, "A", "B", "C")
        island = await _subject(db_session, "Lonely")
        rid = await _subject(db_session, "p-26e4eca9")
        await _subject(db_session, "Unused")
        await _belief(db_session, [a, b])
        await _belief(db_session, [b, c])
        await _belief(db_session, [island])
        await _belief(db_session, [a, rid])  # the id-named subject is not a node
        retired = await _belief(db_session, [island, a])
        row = await db_session.get(ParticleRow, retired)
        row.status = Status.SUPERSEDED.value

        run_id = await _run(db_session, T0 + timedelta(days=1))
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None
        assert measure.subjects_in_graph == 4
        assert measure.id_named_subjects == 1
        assert measure.subjects_without_beliefs == 1
        assert measure.components == 2
        assert measure.main_body_subjects == 3
        assert measure.main_body_beliefs == 3
        assert measure.island_subject_share == pytest.approx(0.25)
        assert measure.islands_by_bucket["1"].islands == 1
        assert measure.load_bearing == 2  # each cut belief holds one end on
        assert measure.left_main_body is None  # no earlier snapshot
        assert measure.regions_with_admitted_candidate == 0

    @pytest.mark.asyncio
    async def test_keeps_the_latest_two_snapshots(self, db_session: Any) -> None:
        a, b = await _subjects(db_session, "A", "B")
        await _belief(db_session, [a, b])
        for day in (1, 2, 3):
            await _run(db_session, T0 + timedelta(days=day))
        kept = await latest_snapshots(db_session, limit=10)
        assert [s.run_id for s in kept] == [
            (T0 + timedelta(days=3)).isoformat(),
            (T0 + timedelta(days=2)).isoformat(),
        ]
        assert all(s.payload["epoch"] == (T0 + timedelta(days=1)).isoformat() for s in kept)

    @pytest.mark.asyncio
    async def test_trivia_marks_session_bound_and_id_named(self, db_session: Any) -> None:
        a, b, c, d = await _subjects(db_session, *"ABCD")
        rid = await _subject(db_session, "p-0badc0de")
        # A cycle A-C-D, and B held on by one session-bound belief carrying 10.
        await _belief(db_session, [a, c])
        await _belief(db_session, [c, d])
        await _belief(db_session, [d, a])
        await _belief(db_session, [a, b], properties={EPISODE_KEY: "session_bound"})
        for _ in range(10):
            await _belief(db_session, [b])
        run_id = await _run(db_session, T0 + timedelta(days=1))
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None
        assert (measure.load_bearing_10plus, measure.load_bearing_trivia) == (1, 1)

        e = await _subject(db_session, "E")
        await _belief(db_session, [a, e, rid])  # names an id-named subject
        for _ in range(10):
            await _belief(db_session, [e])
        run_id = await _run(db_session, T0 + timedelta(days=2))
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None
        assert (measure.load_bearing_10plus, measure.load_bearing_trivia) == (2, 2)


class TestFirstPlacement:
    @pytest.mark.asyncio
    async def test_written_once_for_subjects_created_since_the_first_run(
        self, db_session: Any
    ) -> None:
        a, b = await _subjects(db_session, "A", "B")
        await _belief(db_session, [a, b])
        first = T0 + timedelta(days=1)
        await _run(db_session, first)
        assert await _placements(db_session) == {}  # created before the pass first ran

        c = await _subject(db_session, "C", created=first + timedelta(hours=1))
        lone = await _subject(db_session, "Lone", created=first + timedelta(hours=1))
        await _belief(db_session, [b, c])
        await _belief(db_session, [lone])
        await _run(db_session, first + timedelta(days=1))
        assert await _placements(db_session) == {c: "main_body", lone: "island"}

        # The island joins the main body; its first placement does not move.
        await _belief(db_session, [lone, a])
        third = await _run(db_session, first + timedelta(days=2))
        assert await _placements(db_session) == {c: "main_body", lone: "island"}
        measure = await measure_graph(db_session, run_id=third)
        assert measure is not None
        assert measure.first_placements_30d == 2
        assert measure.new_subject_island_rate_30d_raw == pytest.approx(0.5)
        assert measure.new_subject_island_rate_30d == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_a_delete_removes_the_row_names_it_and_the_gauge_counts_it_back(
        self, db_session: Any
    ) -> None:
        a = await _subject(db_session, "A")
        await _belief(db_session, [a])
        first = T0 + timedelta(days=1)
        await _run(db_session, first)
        lone = await _subject(db_session, "Lone", created=first + timedelta(hours=1))
        b = await _subject(db_session, "B", created=first + timedelta(hours=1))
        await _belief(db_session, [lone])
        await _belief(db_session, [a, b])
        await _run(db_session, first + timedelta(days=1))
        assert await _placements(db_session) == {lone: "island", b: "main_body"}

        await delete_subject(db_session, lone, actor="subjects-gc")
        assert await _placements(db_session) == {b: "main_body"}
        events = await list_events(
            db_session,
            ref_kind=EventRefKind.SUBJECT,
            ref_id=lone,
            event_type=OperatorEventType.SUBJECT_DELETED,
        )
        named = events[0].payload["first_placement"]
        assert (named["subject_id"], named["placement"]) == (lone, "island")

        third = await _run(db_session, datetime.now(UTC))
        measure = await measure_graph(db_session, run_id=third)
        assert measure is not None
        assert measure.new_subject_island_rate_30d_raw == pytest.approx(0.0)
        assert measure.new_subject_island_rate_30d == pytest.approx(0.5)
        assert measure.first_placements_deleted_30d == {"main_body": 0, "island": 1}

    @pytest.mark.asyncio
    async def test_undoing_a_delete_puts_the_row_back(self, db_session: Any) -> None:
        a, b = await _subjects(db_session, "A", "B")
        await _belief(db_session, [a, b])
        first = T0 + timedelta(days=1)
        await _run(db_session, first)
        lone = await _subject(db_session, "Lone", created=first + timedelta(hours=1))
        pid = await _belief(db_session, [lone])
        await _run(db_session, first + timedelta(days=1))
        deleted, _ = await delete_subject(db_session, lone)
        event = (
            await list_events(
                db_session,
                ref_kind=EventRefKind.SUBJECT,
                ref_id=lone,
                event_type=OperatorEventType.SUBJECT_DELETED,
            )
        )[0]
        await restore_deleted_subject(
            db_session,
            subject=deleted,
            particle_ids=[pid],
            actor="test",
            payload={"reverses": event.event_id},
            first_placement=event.payload["first_placement"],
        )
        assert await _placements(db_session) == {lone: "island"}


class TestLeftMainBody:
    @pytest.mark.asyncio
    async def test_counts_what_a_retirement_cut_off(self, db_session: Any) -> None:
        a, b, c, d = await _subjects(db_session, *"ABCD")
        # A cycle A-B-D is the main body's largest block; C hangs off B.
        await _belief(db_session, [a, b])
        await _belief(db_session, [b, d])
        await _belief(db_session, [d, a])
        cut = await _belief(db_session, [b, c])
        await _belief(db_session, [c])
        await _run(db_session, T0 + timedelta(days=1))
        row = await db_session.get(ParticleRow, cut)
        row.status = Status.SUPERSEDED.value
        await db_session.flush()
        run_id = await _run(db_session, T0 + timedelta(days=2))
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None and measure.left_main_body is not None
        assert measure.left_main_body.subjects == 1
        assert measure.left_main_body.held_by_changed == 1

    @pytest.mark.asyncio
    async def test_counts_a_cut_made_by_several_retirements(self, db_session: Any) -> None:
        a, b, x, c, d = await _subjects(db_session, *"ABXCD")
        # The main body's largest block is A-B-X; B-C-D is a second cycle
        # joined at the subject B, so no single belief holds D on.
        for pair in ([a, b], [b, x], [x, a], [b, c]):
            await _belief(db_session, pair)
        c_d = await _belief(db_session, [c, d])
        d_b = await _belief(db_session, [d, b])
        await _run(db_session, T0 + timedelta(days=1))
        for pid in (c_d, d_b):
            row = await db_session.get(ParticleRow, pid)
            row.status = Status.SUPERSEDED.value
            row.retired_at = T0 + timedelta(days=1, hours=1)
        await db_session.flush()
        run_id = await _run(db_session, T0 + timedelta(days=2))
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None and measure.left_main_body is not None
        assert measure.left_main_body.subjects == 1  # D has no belief left
        assert measure.left_main_body.held_by_changed == 1
        assert measure.left_main_body.main_body_replaced is False


class TestRecordAndGauges:
    @pytest.mark.asyncio
    async def test_the_graph_key_and_the_gauges(self, db_session: Any) -> None:
        a, b = await _subjects(db_session, "A", "B")
        lone = await _subject(db_session, "Lone")
        await _belief(db_session, [a, b])
        await _belief(db_session, [lone])
        run_id = await _run(db_session, T0 + timedelta(days=1))
        measure = await measure_graph(db_session, run_id=run_id)
        report = ConsolidationReport(store="default", actor="memory-consolidate", graph=measure)
        payload = build_run_payload(
            store="default",
            actor="memory-consolidate",
            scope="delta",
            watermark=None,
            started_at=T0,
            completed_at=T0,
            semantic_degraded=False,
            semantic_degraded_reason=None,
            providers={},
            passes=[],
            census={},
            graph=measure,
        )
        assert json.loads(json.dumps(payload))["graph"]["subjects_in_graph"] == 3
        readings = {r.name: r.value for r in graph_readings(report, "default")}
        assert readings == {
            "particles.consolidation.island_subject_share": pytest.approx(1 / 3),
            "particles.consolidation.load_bearing_10plus": 0.0,
            "particles.consolidation.regions_with_admitted_candidate": 0.0,
        }  # no first placement yet, so no island rate

    @pytest.mark.asyncio
    async def test_no_snapshot_no_key(self, db_session: Any) -> None:
        assert await measure_graph(db_session, run_id="never") is None
        assert (await db_session.execute(select(SubjectGraphSnapshotRow))).first() is None


class TestDbInitForce:
    def test_keeps_first_placements_and_drops_the_snapshots(self, cli_db: Path) -> None:
        import asyncio

        from particles.api.cli.db import _db_init_force
        from particles.db import session_scope

        async def _seed() -> None:
            async with session_scope() as session:
                a, b = await _subjects(session, "A", "B")
                await _belief(session, [a, b])
                await _run(session, T0 + timedelta(days=1))
                c = await _subject(session, "C", created=T0 + timedelta(days=1, hours=1))
                await _belief(session, [b, c])
                await _run(session, T0 + timedelta(days=2))
                await session.commit()

        async def _counts() -> tuple[int, int]:
            async with session_scope() as session:
                placements = len(await _placements(session))
                snapshots = len(await latest_snapshots(session, limit=10))
                return placements, snapshots

        asyncio.run(_seed())
        assert asyncio.run(_counts()) == (1, 2)
        asyncio.run(_db_init_force())
        assert asyncio.run(_counts()) == (1, 0)
