# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""``replace_subject_links``: the compare-and-set link write."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from particles.core.schema import Confidence, Particle, Subject, UncertaintyNature
from particles.core.scoring.confidence import CalibrationSource
from particles.store.particle_store import ParticleRow, get_particle, insert_particle
from particles.store.subject_store import (
    ParticleSubjectRow,
    SubjectLinksChanged,
    insert_subject,
    replace_subject_links,
)


async def _subjects(session: Any, *names: str) -> list[str]:
    ids = []
    for name in names:
        subject = Subject(canonical_name=name, asserted_by="operator")
        await insert_subject(session, subject)
        ids.append(subject.id)
    return ids


async def _belief(session: Any, subject_ids: list[str]) -> str:
    p = Particle(
        content="A claim.",
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="general-extractor",
        subject_ids=subject_ids,
    )
    await insert_particle(session, p)
    await session.flush()
    return p.id


async def _joined(session: Any, particle_id: str) -> set[str]:
    rows = await session.execute(
        select(ParticleSubjectRow.subject_id).where(ParticleSubjectRow.particle_id == particle_id)
    )
    return set(rows.scalars())


class TestReplaceSubjectLinks:
    @pytest.mark.asyncio
    async def test_keeps_join_rows_and_json_in_lockstep(self, db_session: Any) -> None:
        a, b, c = await _subjects(db_session, "A", "B", "C")
        pid = await _belief(db_session, [a, b])
        await replace_subject_links(db_session, pid, [a, b], [c, b])
        assert await _joined(db_session, pid) == {c, b}
        same = await get_particle(db_session, pid)
        assert same is not None and same.subject_ids == [c, b]

    @pytest.mark.asyncio
    async def test_an_empty_after_is_allowed(self, db_session: Any) -> None:
        (a,) = await _subjects(db_session, "A")
        pid = await _belief(db_session, [a])
        await replace_subject_links(db_session, pid, [a], [])
        assert await _joined(db_session, pid) == set()

    @pytest.mark.asyncio
    async def test_refuses_when_the_stored_links_differ(self, db_session: Any) -> None:
        a, b = await _subjects(db_session, "A", "B")
        pid = await _belief(db_session, [a])
        with pytest.raises(SubjectLinksChanged):
            await replace_subject_links(db_session, pid, [b], [])

    @pytest.mark.asyncio
    async def test_divergent_copies_are_named_as_needing_repair(self, db_session: Any) -> None:
        """Not reported as a concurrent edit, which a retry would never clear."""
        a, b = await _subjects(db_session, "A", "B")
        pid = await _belief(db_session, [a])
        db_session.add(ParticleSubjectRow(particle_id=pid, subject_id=b))
        await db_session.flush()
        with pytest.raises(ValueError, match="needs repair") as raised:
            await replace_subject_links(db_session, pid, [a], [])
        assert not isinstance(raised.value, SubjectLinksChanged)

    @pytest.mark.asyncio
    async def test_refuses_a_missing_subject_or_a_repeat(self, db_session: Any) -> None:
        (a,) = await _subjects(db_session, "A")
        pid = await _belief(db_session, [a])
        with pytest.raises(ValueError, match="not found"):
            await replace_subject_links(db_session, pid, [a], ["no-such-subject"])
        with pytest.raises(ValueError, match="repeats"):
            await replace_subject_links(db_session, pid, [a], [a, a])
        row = await db_session.get(ParticleRow, pid)
        assert row is not None
