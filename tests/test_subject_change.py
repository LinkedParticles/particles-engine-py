# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Changing or removing one subject link in place, and its Undo.

The operation keeps the belief: its id, confidence, provenance, utility
evidence, tags, relations and observer scope. It records one
``PARTICLE_SUBJECT_CHANGED`` event per write, and an Undo is a guarded inverse.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from particles.config import get_config
from particles.core.schema import (
    ClaimTerm,
    Confidence,
    Particle,
    ParticleType,
    ProvenanceRef,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    StructuredClaim,
    Subject,
    TermKind,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.subject_change import SubjectChangeConflict, SubjectChangeRefused
from particles.db import DEFAULT_STORE
from particles.operations.agent_write import assign_subject_belief
from particles.operations.lint import _check_no_subject_claims
from particles.operations.subject_change import change_subject, undo_subject_change
from particles.store.event_store import (
    EventRefKind,
    OperatorEventType,
    get_event,
    list_events,
    record_event,
)
from particles.store.particle_store import get_particle, insert_particle
from particles.store.relation_store import create_relation
from particles.store.subject_store import (
    get_subject,
    insert_subject,
    merge_subjects_many,
)
from particles.store.utility_store import get_reinforcement_scores, record_utility_events

ACTOR = "test:change-subject"


@pytest.fixture(autouse=True)
def _writes() -> None:
    get_config().mcp.write.asserter_identity = "mcp:test-agent"


async def _subject(session: Any, name: str, **fields: Any) -> Subject:
    subject = Subject(canonical_name=name, asserted_by="operator", **fields)
    await insert_subject(session, subject)
    return subject


async def _subjects(session: Any, *names: str) -> list[Subject]:
    return [await _subject(session, name) for name in names]


async def _belief(
    session: Any,
    subject_ids: list[str],
    *,
    content: str = "An extracted claim.",
    structured_subject: tuple[str, str | None] | None = None,
    calib: CalibrationSource = CalibrationSource.EXTRACTOR_DIRECT,
    particle_type: ParticleType = ParticleType.CLAIM,
) -> Particle:
    claim = None
    if structured_subject is not None:
        term, bound = structured_subject
        claim = StructuredClaim(
            subject=ClaimTerm(kind=TermKind.TOKEN, value=term),
            predicate=ClaimTerm(kind=TermKind.TOKEN, value="is"),
            object=ClaimTerm(kind=TermKind.LITERAL, value="x"),
            subject_id=bound,
            structurizer_id="test",
            structurizer_version="1.0.0",
        )
    p = Particle(
        content=content,
        confidence=Confidence(
            value=0.73, calibration_source=calib, calibration_ref="calib-ref-123"
        ),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="general-extractor",
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id="entry-1", snapshot_id="snap-1"
            )
        ],
        extractor_ref={"name": "general", "version": "1.0"},
        subject_ids=subject_ids,
        particle_type=particle_type,
        structured_claim=claim,
        tags=["kept-tag"],
    )
    await insert_particle(session, p)
    await session.flush()
    return p


async def _change(session: Any, particle_id: str, from_id: str, **kw: Any) -> Any:
    return await change_subject(
        session,
        store=DEFAULT_STORE,
        particle_id=particle_id,
        from_subject_id=from_id,
        actor=ACTOR,
        **kw,
    )


async def _undo(session: Any, particle_id: str, event_id: str) -> Any:
    return await undo_subject_change(
        session, store=DEFAULT_STORE, particle_id=particle_id, event_id=event_id, actor=ACTOR
    )


class TestChange:
    @pytest.mark.asyncio
    async def test_a_swap_keeps_the_belief(self, db_session: Any) -> None:
        wrong, right, other = await _subjects(db_session, *("Wrong", "Right", "Other"))
        target = await _belief(db_session, [wrong.id, other.id])
        partner = await _belief(db_session, [other.id], content="A partner claim.")
        await create_relation(
            db_session,
            target.id,
            partner.id,
            RelationType.CO_EVIDENTIAL,
            RelationCreatedBy.MANUAL_CLI,
        )
        await record_utility_events(db_session, "s-1", {target.id: "literal"})
        from datetime import UTC, datetime

        now = datetime.now(UTC)
        before_utility = await get_reinforcement_scores(db_session, [target.id], 30.0, now=now)
        assert before_utility

        result = await _change(db_session, target.id, wrong.id, to_subject_id=right.id)

        same = await get_particle(db_session, target.id)
        assert same is not None
        assert same.subject_ids == [right.id, other.id]
        assert same.content == target.content
        assert same.confidence.value == target.confidence.value
        assert same.confidence.calibration_ref == "calib-ref-123"
        assert same.provenance == target.provenance
        assert same.extractor_ref == target.extractor_ref
        assert same.tags == target.tags
        assert same.supersedes is None
        after_utility = await get_reinforcement_scores(db_session, [target.id], 30.0, now=now)
        assert after_utility == before_utility
        from particles.store.relation_store import get_relations_for_particle

        assert await get_relations_for_particle(db_session, target.id)
        assert result.before == [wrong.id, other.id]
        assert result.after == [right.id, other.id]
        assert (result.removed_subject_id, result.added_subject_id) == (wrong.id, right.id)
        assert result.added_subject_name == "Right"
        assert not await list_events(db_session, event_type=OperatorEventType.PARTICLE_SUPERSEDED)

    @pytest.mark.asyncio
    async def test_the_event_records_before_after_and_names(self, db_session: Any) -> None:
        wrong, right = await _subject(db_session, "Wrong"), await _subject(db_session, "Right")
        target = await _belief(db_session, [wrong.id])
        result = await _change(db_session, target.id, wrong.id, to_subject_id=right.id)

        event = await get_event(db_session, result.event_id)
        assert event is not None and event.event_type is OperatorEventType.PARTICLE_SUBJECT_CHANGED
        assert event.actor == ACTOR
        assert {(r.ref_kind, r.ref_id) for r in event.refs} == {
            (EventRefKind.PARTICLE, target.id),
            (EventRefKind.SUBJECT, wrong.id),
            (EventRefKind.SUBJECT, right.id),
        }
        payload = event.payload or {}
        assert payload["before"] == [wrong.id] and payload["after"] == [right.id]
        assert payload["removed"] == wrong.id and payload["added"] == right.id
        assert payload["names"] == {wrong.id: "Wrong", right.id: "Right"}
        assert payload["resolved_by"] == "id" and payload["undoes"] is None
        # The names were read when the change was written, so a later rename
        # does not rewrite the log.
        from particles.store.subject_store import SubjectRow

        row = await db_session.get(SubjectRow, right.id)
        row.canonical_name = "Renamed"
        await db_session.flush()
        again = await get_event(db_session, result.event_id)
        assert again is not None and (again.payload or {})["names"][right.id] == "Right"

    @pytest.mark.asyncio
    async def test_a_removal_keeps_the_emptied_subject(self, db_session: Any) -> None:
        """Ruling 4: a Subject the removal leaves with no beliefs is kept."""
        only, other = await _subject(db_session, "Only here"), await _subject(db_session, "Other")
        target = await _belief(db_session, [only.id, other.id])
        result = await _change(db_session, target.id, only.id, remove=True)
        assert result.after == [other.id] and not result.subjectless
        assert await get_subject(db_session, only.id) is not None

    @pytest.mark.asyncio
    async def test_removing_the_last_link_returns_it_to_the_subjectless_queue(
        self, db_session: Any
    ) -> None:
        """Ruling 5: lint reports the belief as NO_SUBJECT again."""
        only = await _subject(db_session, "Only")
        target = await _belief(db_session, [only.id])
        assert not any(
            f.particle_id == target.id for f in await _check_no_subject_claims(db_session)
        )
        result = await _change(db_session, target.id, only.id, remove=True)
        assert result.subjectless and result.after == []
        findings = await _check_no_subject_claims(db_session)
        assert any(f.particle_id == target.id for f in findings)

    @pytest.mark.asyncio
    async def test_a_resolver_written_link_changes_like_an_operator_one(
        self, db_session: Any
    ) -> None:
        """Ruling 2: every belief, whoever wrote the link (here the extractor)."""
        wrong, right = await _subject(db_session, "Wrong"), await _subject(db_session, "Right")
        target = await _belief(db_session, [wrong.id])
        assert target.asserted_by == "general-extractor"
        await _change(db_session, target.id, wrong.id, to_subject_id=right.id)
        same = await get_particle(db_session, target.id)
        assert same is not None and same.subject_ids == [right.id]

    @pytest.mark.asyncio
    async def test_refusals(self, db_session: Any) -> None:
        a, b = await _subject(db_session, "A"), await _subject(db_session, "B")
        target = await _belief(db_session, [a.id, b.id])
        with pytest.raises(SubjectChangeRefused, match="no link"):
            await _change(db_session, target.id, "missing", remove=True)
        with pytest.raises(SubjectChangeRefused, match="already linked"):
            await _change(db_session, target.id, a.id, to_subject_id=b.id)
        with pytest.raises(SubjectChangeRefused, match="exactly one"):
            await _change(db_session, target.id, a.id)
        with pytest.raises(SubjectChangeRefused, match="exactly one"):
            await _change(db_session, target.id, a.id, to_subject_id=b.id, remove=True)
        with pytest.raises(SubjectChangeRefused, match="non-empty"):
            await _change(db_session, target.id, a.id, to_subject_name="  ")
        with pytest.raises(ValueError, match="not found"):
            await _change(db_session, target.id, a.id, to_subject_id="no-such-subject")
        assert not await list_events(
            db_session, event_type=OperatorEventType.PARTICLE_SUBJECT_CHANGED
        )

    @pytest.mark.asyncio
    async def test_a_human_review_non_claim_is_refused(self, db_session: Any) -> None:
        a = await _subject(db_session, "A")
        target = await _belief(
            db_session,
            [a.id],
            calib=CalibrationSource.HUMAN_REVIEW,
            particle_type=ParticleType.REVIEW,
        )
        with pytest.raises(ValueError, match="HUMAN_REVIEW"):
            await _change(db_session, target.id, a.id, remove=True)

    @pytest.mark.asyncio
    async def test_by_name_resolves_through_the_resolver(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import particles.ingest.subject_resolver as sr

        wrong = await _subject(db_session, "Wrong")
        right = await _subject(db_session, "Right")
        target = await _belief(db_session, [wrong.id])
        monkeypatch.setattr(sr, "resolve_subject", AsyncMock(return_value=right))
        result = await _change(db_session, target.id, wrong.id, to_subject_name="right")
        assert result.after == [right.id]
        event = await get_event(db_session, result.event_id)
        assert event is not None
        assert (event.payload or {})["resolved_by"] == "name"
        assert (event.payload or {})["spelled"] == "right"

    @pytest.mark.asyncio
    async def test_the_structured_subject_follows_the_link(self, db_session: Any) -> None:
        wrong = await _subject(db_session, "Wrong")
        right = await _subject(db_session, "Right", aliases=["the right one"])
        target = await _belief(
            db_session, [wrong.id], structured_subject=("the right one", wrong.id)
        )
        await _change(db_session, target.id, wrong.id, to_subject_id=right.id)
        same = await get_particle(db_session, target.id)
        assert same is not None and same.structured_claim is not None
        # The term names the new Subject by an alias, so it rebinds.
        assert same.structured_claim.subject_id == right.id
        # The subject term itself is never rewritten.
        assert same.structured_claim.subject.value == "the right one"

        other = await _subject(db_session, "Unrelated")
        await _change(db_session, target.id, right.id, to_subject_id=other.id)
        same = await get_particle(db_session, target.id)
        assert same is not None and same.structured_claim is not None
        assert same.structured_claim.subject_id is None


class TestUndo:
    @pytest.mark.asyncio
    async def test_undo_of_a_swap(self, db_session: Any) -> None:
        a, b, c = await _subjects(db_session, *"ABC")
        target = await _belief(db_session, [a.id, b.id])
        change = await _change(db_session, target.id, a.id, to_subject_id=c.id)
        undo = await _undo(db_session, target.id, change.event_id)
        assert undo.after == [a.id, b.id] and undo.undoes == change.event_id
        same = await get_particle(db_session, target.id)
        assert same is not None and same.subject_ids == [a.id, b.id]
        event = await get_event(db_session, undo.event_id)
        assert event is not None and (event.payload or {})["undoes"] == change.event_id

    @pytest.mark.asyncio
    async def test_undo_of_a_removal_returns_the_link_to_its_position(
        self, db_session: Any
    ) -> None:
        a, b, c = await _subjects(db_session, *"ABC")
        target = await _belief(db_session, [a.id, b.id, c.id])
        change = await _change(db_session, target.id, b.id, remove=True)
        await _undo(db_session, target.id, change.event_id)
        same = await get_particle(db_session, target.id)
        assert same is not None and same.subject_ids == [a.id, b.id, c.id]

    @pytest.mark.asyncio
    async def test_undo_of_an_assign_makes_the_belief_subjectless(self, db_session: Any) -> None:
        picked = await _subject(db_session, "Picked")
        target = await _belief(db_session, [])
        assigned = await assign_subject_belief(
            db_session, store=DEFAULT_STORE, particle_id=target.id, subject_id=picked.id
        )
        assert assigned.event_id is not None and assigned.subject_id == picked.id
        undo = await _undo(db_session, target.id, assigned.event_id)
        assert undo.subjectless
        same = await get_particle(db_session, target.id)
        assert same is not None and same.subject_ids == []

    @pytest.mark.asyncio
    async def test_the_undo_event_names_every_subject_it_moved(self, db_session: Any) -> None:
        """An assign that linked two subjects: its Undo refs both, for ``--subject``."""
        one, two = await _subjects(db_session, "One", "Two")
        target = await _belief(db_session, [one.id, two.id])
        event = await record_event(
            db_session,
            actor="test",
            event_type=OperatorEventType.SUBJECTS_RELINKED,
            refs=[(EventRefKind.PARTICLE, target.id)],
            payload={"batch": False, "relinked": 1, "subject_ids": [one.id, two.id]},
        )
        undo = await _undo(db_session, target.id, event.event_id)
        written = await get_event(db_session, undo.event_id)
        assert written is not None
        subjects = {r.ref_id for r in written.refs if r.ref_kind is EventRefKind.SUBJECT}
        assert subjects == {one.id, two.id}

    @pytest.mark.asyncio
    async def test_an_older_assign_event_is_undoable(self, db_session: Any) -> None:
        """An assign written in today's relink payload shape, before this record."""
        picked = await _subject(db_session, "Picked")
        target = await _belief(db_session, [picked.id])
        event = await record_event(
            db_session,
            actor="http:/particles/{id}/subjects",
            event_type=OperatorEventType.SUBJECTS_RELINKED,
            refs=[(EventRefKind.PARTICLE, target.id), (EventRefKind.SUBJECT, picked.id)],
            payload={"batch": False, "relinked": 1, "subject_ids": [picked.id]},
        )
        await _undo(db_session, target.id, event.event_id)
        same = await get_particle(db_session, target.id)
        assert same is not None and same.subject_ids == []

    @pytest.mark.asyncio
    async def test_a_change_then_its_assign_in_turn(self, db_session: Any) -> None:
        first, second = await _subject(db_session, "First"), await _subject(db_session, "Second")
        target = await _belief(db_session, [])
        assigned = await assign_subject_belief(
            db_session, store=DEFAULT_STORE, particle_id=target.id, subject_id=first.id
        )
        change = await _change(db_session, target.id, first.id, to_subject_id=second.id)
        await _undo(db_session, target.id, change.event_id)
        assert assigned.event_id is not None
        await _undo(db_session, target.id, assigned.event_id)
        same = await get_particle(db_session, target.id)
        assert same is not None and same.subject_ids == []

    @pytest.mark.asyncio
    async def test_refused_after_another_writer_moved_the_links(self, db_session: Any) -> None:
        a, b, c = await _subjects(db_session, *"ABC")
        target = await _belief(db_session, [a.id])
        change = await _change(db_session, target.id, a.id, to_subject_id=b.id)
        await _change(db_session, target.id, b.id, to_subject_id=c.id)
        with pytest.raises(SubjectChangeConflict, match="changed since"):
            await _undo(db_session, target.id, change.event_id)

    @pytest.mark.asyncio
    async def test_refused_after_a_merge_moved_the_links(self, db_session: Any) -> None:
        a, b, merged = await _subjects(db_session, *("A", "B", "Merged"))
        target = await _belief(db_session, [a.id])
        change = await _change(db_session, target.id, a.id, to_subject_id=b.id)
        await merge_subjects_many(db_session, [b.id], merged.id)
        with pytest.raises(SubjectChangeConflict):
            await _undo(db_session, target.id, change.event_id)

    @pytest.mark.asyncio
    async def test_refused_once_undone(self, db_session: Any) -> None:
        a, b = await _subject(db_session, "A"), await _subject(db_session, "B")
        target = await _belief(db_session, [a.id])
        change = await _change(db_session, target.id, a.id, to_subject_id=b.id)
        await _undo(db_session, target.id, change.event_id)
        # Put the state back so only the "already undone" guard can refuse.
        await _change(db_session, target.id, a.id, to_subject_id=b.id)
        with pytest.raises(SubjectChangeRefused, match="already been undone"):
            await _undo(db_session, target.id, change.event_id)

    @pytest.mark.asyncio
    async def test_refused_for_a_batch_relink_another_belief_or_another_kind(
        self, db_session: Any
    ) -> None:
        a, b = await _subject(db_session, "A"), await _subject(db_session, "B")
        target = await _belief(db_session, [a.id])
        other = await _belief(db_session, [a.id], content="Another claim.")
        batch = await record_event(
            db_session,
            actor="subjects-relink-gated",
            event_type=OperatorEventType.SUBJECTS_RELINKED,
            refs=[(EventRefKind.PARTICLE, target.id)],
            payload={"batch": True, "links": {}},
        )
        with pytest.raises(SubjectChangeRefused, match="batch"):
            await _undo(db_session, target.id, batch.event_id)
        change = await _change(db_session, other.id, a.id, to_subject_id=b.id)
        with pytest.raises(SubjectChangeRefused, match="does not name this belief"):
            await _undo(db_session, target.id, change.event_id)
        tagged = await record_event(
            db_session,
            actor="x",
            event_type=OperatorEventType.PARTICLE_TAGGED,
            refs=[(EventRefKind.PARTICLE, target.id)],
        )
        with pytest.raises(SubjectChangeRefused, match="not a subject write"):
            await _undo(db_session, target.id, tagged.event_id)
        with pytest.raises(SubjectChangeRefused, match="No such event"):
            await _undo(db_session, target.id, "no-such-event")


class TestObserverScope:
    @pytest.mark.asyncio
    async def test_scope_does_not_move(self, db_session: Any) -> None:
        """(required): a swap, a removal and an Undo leave scope as it was."""
        from particles.store.observer_scope_join import load_scopes
        from tests._observer_scope import belief, project_source_tags, rescoped, source

        a, b = await _subject(db_session, "A"), await _subject(db_session, "B")
        mine = await belief(
            db_session,
            "A deploys on Fridays.",
            await source(db_session, "a", project_source_tags("-proj-a")),
            subject_ids=[a.id],
        )
        await rescoped(db_session)
        before = (await load_scopes(db_session, [mine]))[mine.id]

        async def scope_now() -> Any:
            fresh = await get_particle(db_session, mine.id)
            assert fresh is not None
            return (await load_scopes(db_session, [fresh]))[mine.id]

        change = await _change(db_session, mine.id, a.id, to_subject_id=b.id)
        assert await scope_now() == before
        await _undo(db_session, mine.id, change.event_id)
        assert await scope_now() == before
        await _change(db_session, mine.id, a.id, remove=True)
        assert await scope_now() == before
