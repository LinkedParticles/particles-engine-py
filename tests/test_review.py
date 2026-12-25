# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for operations/review.py — §9.6 annotation-only Review."""

from __future__ import annotations

import pytest

from particles.core.schema import (
    SCHEMA_VERSION,
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    ResolutionAction,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.store.particle_store import get_particle, insert_particle, update_particle_status


def _make_inconsistency(particle_a_id: str, particle_b_id: str) -> Particle:
    return Particle(
        content=f"INCONSISTENCY: conflict between {particle_a_id} and {particle_b_id}",
        confidence=Confidence(value=0.5, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="extract-pipeline",
        status=Status.INCONSISTENCY,
        schema_version=SCHEMA_VERSION,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=particle_a_id),
            ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=particle_b_id),
        ],
    )


def _make_active(content: str) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test-agent",
        status=Status.ACTIVE,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e1", snapshot_id="s1")
        ],
    )


def _make_quarantined(content: str) -> Particle:
    """A quarantined conflict loser, as the extract pipeline births it."""
    return Particle(
        content=content,
        confidence=Confidence(value=0.85, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test-agent",
        status=Status.PROVENANCE_STALE,
        status_reason=StatusReason.CONFLICT_PENDING,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e2", snapshot_id="s2")
        ],
        subject_ids=["subj-1"],
    )


@pytest.mark.asyncio
async def test_prefer_a_demotes_b(db_session: object) -> None:
    from particles.operations.review import resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_active("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    await insert_particle(session, pa)  # type: ignore[arg-type]
    await insert_particle(session, pb)  # type: ignore[arg-type]
    await insert_particle(session, inc)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    review = await resolve(session, inc.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]

    assert review.resolution == ResolutionAction.PREFER_A
    assert review.trust_statement_id is not None

    # B should be PROVENANCE_STALE; A should remain ACTIVE
    updated_b = await get_particle(session, pb.id)  # type: ignore[arg-type]
    updated_a = await get_particle(session, pa.id)  # type: ignore[arg-type]
    assert updated_b is not None and updated_b.status == Status.PROVENANCE_STALE
    assert updated_a is not None and updated_a.status == Status.ACTIVE


@pytest.mark.asyncio
async def test_both_valid_sets_aleatory(db_session: object) -> None:
    from particles.operations.review import resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("It may rain tomorrow.")
    pb = _make_active("It may not rain tomorrow.")
    inc = _make_inconsistency(pa.id, pb.id)
    await insert_particle(session, pa)  # type: ignore[arg-type]
    await insert_particle(session, pb)  # type: ignore[arg-type]
    await insert_particle(session, inc)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc.id, ResolutionAction.BOTH_VALID, "reviewer-1")  # type: ignore[arg-type]

    updated_a = await get_particle(session, pa.id)  # type: ignore[arg-type]
    updated_b = await get_particle(session, pb.id)  # type: ignore[arg-type]
    updated_inc = await get_particle(session, inc.id)  # type: ignore[arg-type]

    assert updated_a is not None and updated_a.uncertainty_nature == UncertaintyNature.ALEATORY
    assert updated_b is not None and updated_b.uncertainty_nature == UncertaintyNature.ALEATORY
    assert updated_inc is not None and updated_inc.status == Status.RETRACTED


@pytest.mark.asyncio
async def test_defer_leaves_inconsistency(db_session: object) -> None:
    from particles.operations.review import resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_active("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    await insert_particle(session, pa)  # type: ignore[arg-type]
    await insert_particle(session, pb)  # type: ignore[arg-type]
    await insert_particle(session, inc)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc.id, ResolutionAction.DEFER, "reviewer-1", note="Need more context")  # type: ignore[arg-type]

    updated_inc = await get_particle(session, inc.id)  # type: ignore[arg-type]
    assert updated_inc is not None and updated_inc.status == Status.INCONSISTENCY


@pytest.mark.asyncio
async def test_no_auto_cascade(db_session: object) -> None:
    """v0.2 Core: resolving one INCONSISTENCY does not auto-cascade to others."""
    from particles.operations.review import list_inconsistencies, resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_active("Claim B")
    pc = _make_active("Claim C")
    pd = _make_active("Claim D")
    inc1 = _make_inconsistency(pa.id, pb.id)
    inc2 = _make_inconsistency(pc.id, pd.id)

    for obj in [pa, pb, pc, pd, inc1, inc2]:
        await insert_particle(session, obj)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    # Resolve inc1; inc2 should remain untouched
    await resolve(session, inc1.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]
    remaining = await list_inconsistencies(session)  # type: ignore[arg-type]
    assert any(p.id == inc2.id for p in remaining), (
        "inc2 should still be INCONSISTENCY (no auto-cascade)"
    )
    # …and inc1 must have left the queue — the P4-3 assertion this test
    # historically lacked, which let resolved wrappers linger.
    assert not any(p.id == inc1.id for p in remaining), (
        "inc1 was resolved and must leave the review queue"
    )


# ---------------------------------------------------------------------------
# wrapper closure, quarantined-loser resolution, legacy wrappers.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action",
    [
        ResolutionAction.PREFER_A,
        ResolutionAction.PREFER_B,
        ResolutionAction.BOTH_VALID,
        ResolutionAction.DISCARD,
    ],
)
async def test_resolution_closes_wrapper(db_session: object, action: ResolutionAction) -> None:
    """Every non-DEFER resolution terminates its ticket: the wrapper is
    RETRACTED (CONFLICT_RESOLVED) and leaves list_inconsistencies (P4-3)."""
    from particles.operations.review import list_inconsistencies, resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_quarantined("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    for obj in [pa, pb, inc]:
        await insert_particle(session, obj)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc.id, action, "reviewer-1")  # type: ignore[arg-type]

    wrapper = await get_particle(session, inc.id)  # type: ignore[arg-type]
    assert wrapper is not None
    assert wrapper.status == Status.RETRACTED
    assert wrapper.status_reason == StatusReason.CONFLICT_RESOLVED
    remaining = await list_inconsistencies(session)  # type: ignore[arg-type]
    assert not any(p.id == inc.id for p in remaining)


@pytest.mark.asyncio
async def test_prefer_a_resolves_quarantined_loser_in_place(db_session: object) -> None:
    """PREFER_A over a quarantined B: B stays PROVENANCE_STALE, reason flips
    CONFLICT_PENDING → CONFLICT_RESOLVED (reason-only update, no transition)."""
    from particles.operations.review import resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_quarantined("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    for obj in [pa, pb, inc]:
        await insert_particle(session, obj)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]

    updated_b = await get_particle(session, pb.id)  # type: ignore[arg-type]
    assert updated_b is not None
    assert updated_b.status == Status.PROVENANCE_STALE
    assert updated_b.status_reason == StatusReason.CONFLICT_RESOLVED
    assert (await get_particle(session, pa.id)).status == Status.ACTIVE  # type: ignore[arg-type,union-attr]


@pytest.mark.asyncio
async def test_prefer_b_promotes_quarantined_loser(db_session: object) -> None:
    """PREFER_B mints a new ACTIVE particle from the quarantined row (Reindex
    pattern): fresh id, supersedes → B, content carried; B → SUPERSEDED."""
    from particles.operations.review import resolve
    from particles.store.particle_store import get_active_particles

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_quarantined("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    for obj in [pa, pb, inc]:
        await insert_particle(session, obj)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc.id, ResolutionAction.PREFER_B, "reviewer-1")  # type: ignore[arg-type]

    # A demoted; quarantined B superseded by the minted ACTIVE particle.
    assert (await get_particle(session, pa.id)).status == Status.PROVENANCE_STALE  # type: ignore[arg-type,union-attr]
    updated_b = await get_particle(session, pb.id)  # type: ignore[arg-type]
    assert updated_b is not None and updated_b.status == Status.SUPERSEDED
    assert updated_b.status_reason == StatusReason.CONFLICT_RESOLVED

    minted = [
        p
        for p in await get_active_particles(session)  # type: ignore[arg-type]
        if p.supersedes == pb.id
    ]
    assert len(minted) == 1
    assert minted[0].id != pb.id
    assert minted[0].content == "Claim B"
    assert minted[0].subject_ids == ["subj-1"]
    assert minted[0].status_reason is None


@pytest.mark.asyncio
async def test_both_valid_recovers_quarantined_b_as_queryable_active(db_session: object) -> None:
    """BOTH_VALID recovers claim B: a new ACTIVE particle with ALEATORY nature
    supersedes the quarantined row, so both claims are queryable."""
    from particles.operations.review import resolve
    from particles.store.particle_store import get_active_particles

    session = db_session  # type: ignore[assignment]
    pa = _make_active("It may rain tomorrow.")
    pb = _make_quarantined("It may not rain tomorrow.")
    inc = _make_inconsistency(pa.id, pb.id)
    for obj in [pa, pb, inc]:
        await insert_particle(session, obj)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc.id, ResolutionAction.BOTH_VALID, "reviewer-1")  # type: ignore[arg-type]

    updated_a = await get_particle(session, pa.id)  # type: ignore[arg-type]
    assert updated_a is not None and updated_a.uncertainty_nature == UncertaintyNature.ALEATORY
    assert updated_a.status == Status.ACTIVE

    minted = [
        p
        for p in await get_active_particles(session)  # type: ignore[arg-type]
        if p.supersedes == pb.id
    ]
    assert len(minted) == 1
    assert minted[0].content == "It may not rain tomorrow."
    assert minted[0].uncertainty_nature == UncertaintyNature.ALEATORY
    quarantined_after = await get_particle(session, pb.id)  # type: ignore[arg-type]
    assert quarantined_after is not None and quarantined_after.status == Status.SUPERSEDED


@pytest.mark.asyncio
async def test_re_resolving_resolved_wrapper_rejected(db_session: object) -> None:
    """A resolved wrapper cannot be resolved again."""
    from particles.operations.review import resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_quarantined("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    for obj in [pa, pb, inc]:
        await insert_particle(session, obj)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected INCONSISTENCY"):
        await resolve(session, inc.id, ResolutionAction.PREFER_B, "reviewer-1")  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [ResolutionAction.PREFER_A, ResolutionAction.DEFER])
async def test_legacy_dangling_b_wrapper_still_resolvable(
    db_session: object, action: ResolutionAction
) -> None:
    """Pre-ADR-0117 wrappers carry a dangling B ref (the candidate was never
    persisted). PREFER_A and DEFER must still work over them, falling back to
    excerpt-only knowledge of B."""
    from particles.operations.review import list_inconsistencies, resolve

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    inc = _make_inconsistency(pa.id, "00000000-dead-beef-0000-000000000000")
    await insert_particle(session, pa)  # type: ignore[arg-type]
    await insert_particle(session, inc)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    review = await resolve(session, inc.id, action, "reviewer-1")  # type: ignore[arg-type]
    assert review.resolution == action

    wrapper = await get_particle(session, inc.id)  # type: ignore[arg-type]
    assert wrapper is not None
    remaining = await list_inconsistencies(session)  # type: ignore[arg-type]
    if action == ResolutionAction.PREFER_A:
        assert wrapper.status == Status.RETRACTED
        assert not any(p.id == inc.id for p in remaining)
    else:  # DEFER leaves the wrapper open
        assert wrapper.status == Status.INCONSISTENCY
        assert any(p.id == inc.id for p in remaining)


@pytest.mark.asyncio
async def test_reviewer_trust_rank_is_configurable(db_session: object) -> None:
    """The PREFER trust statement's trust_rank reads config.trust.reviewer_trust_rank (P4-7)."""
    from particles.config import get_config
    from particles.operations.review import resolve
    from particles.store.trust_store import get_trust_statements_for_domain

    get_config().trust.reviewer_trust_rank = 0.65

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_active("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    await insert_particle(session, pa)  # type: ignore[arg-type]
    await insert_particle(session, pb)  # type: ignore[arg-type]
    await insert_particle(session, inc)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    review = await resolve(session, inc.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]

    stmts = await get_trust_statements_for_domain(session, "general")  # type: ignore[arg-type]
    stmt = next(s for s in stmts if s.statement_id == review.trust_statement_id)
    assert stmt.trust_rank == 0.65


# ---------------------------------------------------------------------------
# the statement is keyed so the write path can find it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prefer_a_statement_is_keyed_on_preferred_source_entry(db_session: object) -> None:
    """The reviewer statement names A's corpus entry, and the §6.4 layered
    lookup the ingest ladder consults returns the reviewer rank for it."""
    from particles.config import get_config
    from particles.core.schema import SourceRefType
    from particles.operations.review import resolve
    from particles.store.trust_store import get_layered_trust_rank, get_trust_statements_for_domain

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_active("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    for p in (pa, pb, inc):
        await insert_particle(session, p)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    review = await resolve(session, inc.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]

    stmts = await get_trust_statements_for_domain(session, "general")  # type: ignore[arg-type]
    stmt = next(s for s in stmts if s.statement_id == review.trust_statement_id)
    assert stmt.source_ref.type is SourceRefType.CORPUS_ENTRY
    assert stmt.source_ref.value == "e1"  # A's SOURCE provenance entry, not A's id
    assert pa.id in (stmt.basis or "")
    rank = await get_layered_trust_rank(session, "general", "e1", "WEB_PAGE", None, None)  # type: ignore[arg-type]
    assert rank == get_config().trust.reviewer_trust_rank


@pytest.mark.asyncio
async def test_prefer_b_statement_names_the_promoted_claims_source(db_session: object) -> None:
    from particles.operations.review import resolve
    from particles.store.trust_store import get_trust_statements_for_domain

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A")
    pb = _make_quarantined("Claim B")  # SOURCE entry e2
    inc = _make_inconsistency(pa.id, pb.id)
    for p in (pa, pb, inc):
        await insert_particle(session, p)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    review = await resolve(session, inc.id, ResolutionAction.PREFER_B, "reviewer-1")  # type: ignore[arg-type]

    stmts = await get_trust_statements_for_domain(session, "general")  # type: ignore[arg-type]
    stmt = next(s for s in stmts if s.statement_id == review.trust_statement_id)
    assert stmt.source_ref.value == "e2"


@pytest.mark.asyncio
async def test_two_reviews_preferring_one_source_count_as_two_confirmations(
    db_session: object,
) -> None:
    """The gate counts statements per (domain, ref) — reachable
    only when the ref is the entry two reviews can share."""
    from particles.operations.review import resolve
    from particles.store.trust_store import count_reviewer_confirmations

    session = db_session  # type: ignore[assignment]
    pa1, pa2 = _make_active("Claim A1"), _make_active("Claim A2")  # both from e1
    pb1, pb2 = _make_active("Claim B1"), _make_active("Claim B2")
    inc1, inc2 = _make_inconsistency(pa1.id, pb1.id), _make_inconsistency(pa2.id, pb2.id)
    for p in (pa1, pa2, pb1, pb2, inc1, inc2):
        await insert_particle(session, p)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    await resolve(session, inc1.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]
    await resolve(session, inc2.id, ResolutionAction.PREFER_A, "reviewer-2")  # type: ignore[arg-type]

    assert await count_reviewer_confirmations(session, "general", "CORPUS_ENTRY", "e1") == 2  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_prefer_without_source_provenance_writes_no_statement(db_session: object) -> None:
    """An agent-asserted preferred claim names no corpus entry: the review
    still closes the wrapper, records the judgment, and drives no cascade."""
    from particles.operations.review import resolve
    from particles.store.trust_store import get_trust_statements_for_domain

    session = db_session  # type: ignore[assignment]
    pa = _make_active("Claim A").model_copy(update={"provenance": []})
    pb = _make_active("Claim B")
    inc = _make_inconsistency(pa.id, pb.id)
    for p in (pa, pb, inc):
        await insert_particle(session, p)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[union-attr]

    review = await resolve(session, inc.id, ResolutionAction.PREFER_A, "reviewer-1")  # type: ignore[arg-type]

    assert review.trust_statement_id is None
    assert await get_trust_statements_for_domain(session, "general") == []  # type: ignore[arg-type]
    wrapper = await get_particle(session, inc.id)  # type: ignore[arg-type]
    assert wrapper is not None and wrapper.status is Status.RETRACTED
    loser = await get_particle(session, pb.id)  # type: ignore[arg-type]
    assert loser is not None and loser.status is Status.PROVENANCE_STALE


# -- DISCARD ------------------------------------------------------


async def _seed_pair(session: object, pa: Particle, pb: Particle) -> Particle:
    inc = _make_inconsistency(pa.id, pb.id)
    for obj in [pa, pb, inc]:
        await insert_particle(session, obj)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]
    return inc


@pytest.mark.asyncio
async def test_discard_retracts_both_sides_with_no_trust_verdict(db_session: object) -> None:
    """ACTIVE A and quarantined B both end RETRACTED / CONFLICT_RESOLVED; only
    A, which was believed, is stamped retired_at; no statement is written."""
    from particles.operations.review import resolve
    from particles.store.particle_store import ParticleRow
    from particles.store.trust_store import get_trust_statements_for_domain

    session = db_session  # type: ignore[assignment]
    pa, pb = _make_active("Claim A"), _make_quarantined("Claim B")
    inc = await _seed_pair(session, pa, pb)

    review = await resolve(
        session,  # type: ignore[arg-type]
        inc.id,
        ResolutionAction.DISCARD,
        "reviewer-1",
        note="transient session state",
    )

    assert review.resolution is ResolutionAction.DISCARD
    assert review.trust_statement_id is None
    assert review.note == "transient session state"
    assert await get_trust_statements_for_domain(session, "general") == []  # type: ignore[arg-type]
    for pid in (pa.id, pb.id):
        side = await get_particle(session, pid)  # type: ignore[arg-type]
        assert side is not None
        assert (side.status, side.status_reason) == (
            Status.RETRACTED,
            StatusReason.CONFLICT_RESOLVED,
        )
    row_a = await session.get(ParticleRow, pa.id)  # type: ignore[attr-defined]
    row_b = await session.get(ParticleRow, pb.id)  # type: ignore[attr-defined]
    assert row_a.retired_at is not None
    assert row_b.retired_at is None  # never believed, so never stamped
    wrapper = await get_particle(session, inc.id)  # type: ignore[arg-type]
    assert wrapper is not None and wrapper.status is Status.RETRACTED


@pytest.mark.asyncio
async def test_discard_audits_each_believed_retraction(db_session: object) -> None:
    """One PARTICLE_RETRACTED per believed side, carrying the note; none for a
    quarantined side; REVIEW_RESOLVED names every retracted id."""
    from particles.operations.review import resolve
    from particles.store.event_store import OperatorEventType, list_events

    session = db_session  # type: ignore[assignment]
    pa, pb = _make_active("Claim A"), _make_quarantined("Claim B")
    inc = await _seed_pair(session, pa, pb)

    await resolve(
        session,  # type: ignore[arg-type]
        inc.id,
        ResolutionAction.DISCARD,
        "reviewer-1",
        note="neither is worth keeping",
        actor="cli:review",
    )

    retracted = await list_events(
        session,  # type: ignore[arg-type]
        event_type=OperatorEventType.PARTICLE_RETRACTED,
    )
    assert len(retracted) == 1
    event = retracted[0]
    assert [r.ref_id for r in event.refs] == [pa.id]
    assert event.actor == "cli:review"
    assert event.reason == "neither is worth keeping"
    assert event.payload == {"via": "review", "inconsistency_particle_id": inc.id}

    (resolved,) = await list_events(
        session,  # type: ignore[arg-type]
        event_type=OperatorEventType.REVIEW_RESOLVED,
    )
    assert resolved.payload is not None
    assert resolved.payload["action"] == "DISCARD"
    assert resolved.payload["retracted_particle_ids"] == [pa.id, pb.id]
    assert resolved.payload["trust_statement_id"] is None


@pytest.mark.asyncio
async def test_discard_of_two_live_claims_retracts_both(db_session: object) -> None:
    from particles.operations.review import resolve
    from particles.store.event_store import OperatorEventType, list_events

    session = db_session  # type: ignore[assignment]
    pa, pb = _make_active("Claim A"), _make_active("Claim B")
    inc = await _seed_pair(session, pa, pb)

    await resolve(session, inc.id, ResolutionAction.DISCARD, "reviewer-1")  # type: ignore[arg-type]

    retracted = await list_events(
        session,  # type: ignore[arg-type]
        event_type=OperatorEventType.PARTICLE_RETRACTED,
    )
    assert sorted(r.ref_id for e in retracted for r in e.refs) == sorted([pa.id, pb.id])


@pytest.mark.asyncio
async def test_a_discarded_value_is_not_held_if_restated(db_session: object) -> None:
    """A discard is no verdict on the value, so neither side lands in the
    retired-value judgment set."""
    from particles.ingest.duplicate_suppression import is_judgment_retired
    from particles.operations.review import resolve

    session = db_session  # type: ignore[assignment]
    pa, pb = _make_active("Claim A"), _make_quarantined("Claim B")
    inc = await _seed_pair(session, pa, pb)

    await resolve(session, inc.id, ResolutionAction.DISCARD, "reviewer-1")  # type: ignore[arg-type]

    for pid in (pa.id, pb.id):
        side = await get_particle(session, pid)  # type: ignore[arg-type]
        assert side is not None
        assert not is_judgment_retired(side)


async def _census_record(session: object) -> tuple[Particle, Particle, Particle, Particle]:
    """A census record naming A1, A2 on one side and B on the other."""
    from particles.core.contradiction_disclosure import (
        ConfirmedPair,
        NoteLabel,
        Sides,
        build_census_record,
    )

    a1, a2, b = _make_active("Endpoint exists"), _make_active("It is live"), _make_active("404")
    for p in (a1, a2, b):
        await insert_particle(session, p)  # type: ignore[arg-type]
    record = build_census_record(
        sides=Sides(a=(a1.id, a2.id), b=(b.id,)),
        pairs=[
            ConfirmedPair(a=a1.id, b=b.id, same_source=False, reason="exists vs not found"),
            ConfirmedPair(a=a2.id, b=b.id, same_source=False, reason="live vs not found"),
        ],
        members={p.id: p for p in (a1, a2, b)},
        labels={p.id: NoteLabel("n.md", "2026-09-18") for p in (a1, a2, b)},
        sources={p.id: ["e1"] for p in (a1, a2, b)},
        trigger_entry_id="e1",
        trigger_snapshot_id="s1",
    )
    await insert_particle(session, record)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]
    return record, a1, a2, b


@pytest.mark.asyncio
async def test_prefer_b_on_a_census_record_demotes_every_member_of_side_a(
    db_session: object,
) -> None:
    """a record naming more than two claims resolves per side."""
    from particles.operations.review import resolve
    from particles.store.event_store import OperatorEventType, list_events

    session = db_session
    record, a1, a2, b = await _census_record(session)

    await resolve(session, record.id, ResolutionAction.PREFER_B, "owner")  # type: ignore[arg-type]

    for pid in (a1.id, a2.id):
        loser = await get_particle(session, pid)  # type: ignore[arg-type]
        assert loser is not None
        assert (loser.status, loser.status_reason) == (
            Status.PROVENANCE_STALE,
            StatusReason.CONFLICT_RESOLVED,
        )
    winner = await get_particle(session, b.id)  # type: ignore[arg-type]
    assert winner is not None and winner.status is Status.ACTIVE
    events = await list_events(session, event_type=OperatorEventType.REVIEW_RESOLVED)  # type: ignore[arg-type]
    named = {ref.ref_id for ref in events[0].refs}
    assert {record.id, a1.id, a2.id, b.id} <= named


@pytest.mark.asyncio
async def test_both_valid_and_discard_reach_every_member(db_session: object) -> None:
    from particles.operations.review import resolve

    session = db_session
    record, a1, a2, b = await _census_record(session)
    await resolve(session, record.id, ResolutionAction.BOTH_VALID, "owner")  # type: ignore[arg-type]
    for pid in (a1.id, a2.id, b.id):
        stored = await get_particle(session, pid)  # type: ignore[arg-type]
        assert stored is not None and stored.uncertainty_nature is UncertaintyNature.ALEATORY

    record2, c1, c2, d = await _census_record(session)
    await resolve(session, record2.id, ResolutionAction.DISCARD, "owner")  # type: ignore[arg-type]
    for pid in (c1.id, c2.id, d.id):
        stored = await get_particle(session, pid)  # type: ignore[arg-type]
        assert stored is not None and stored.status is Status.RETRACTED


@pytest.mark.asyncio
async def test_prior_reviews_follow_the_replacement_chain(db_session: object) -> None:
    """a DEFER note on a replaced census record is shown on its replacement."""
    from particles.core.contradiction_disclosure import REPLACES_KEY
    from particles.operations.review import prior_reviews, resolve
    from particles.store.particle_store import update_particle_status

    session = db_session
    old, a1, _a2, b = await _census_record(session)
    await resolve(
        session,  # type: ignore[arg-type]
        old.id,
        ResolutionAction.DEFER,
        "owner",
        note="check the GoatCounter docs first",
    )
    # The sweep closes the old record and opens a replacement naming it.
    await update_particle_status(
        session,  # type: ignore[arg-type]
        old.id,
        Status.RETRACTED,
        StatusReason.CONFLICT_RESOLVED,
    )
    new = _make_inconsistency(a1.id, b.id).model_copy(
        update={"properties": {"conflict:origin": "census", REPLACES_KEY: old.id}}
    )
    await insert_particle(session, new)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]

    history = await prior_reviews(session, new)  # type: ignore[arg-type]
    assert [(h.record_id, h.action, h.note) for h in history] == [
        (old.id, "DEFER", "check the GoatCounter docs first")
    ]
    assert await prior_reviews(session, old) == []  # type: ignore[arg-type]


#: Vectors for the held-claim search: B and C nearly the same direction, A apart.
_NEAR_B = [1.0, 0.0, 0.0, 0.0]
_NEAR_C = [0.99, 0.141, 0.0, 0.0]
_APART = [0.0, 0.0, 1.0, 0.0]


async def _held_with_a_claim_committed_meanwhile(session: object) -> tuple[Particle, ...]:
    """A record (A, quarantined B), then a claim C near B committed while B was held."""
    pa = _make_active("The widget ships in blue.")
    pb = _make_quarantined("The widget ships only in red.")
    inc = _make_inconsistency(pa.id, pb.id)
    await insert_particle(session, pa, _APART)  # type: ignore[arg-type]
    await insert_particle(session, pb, _NEAR_B)  # type: ignore[arg-type]
    await insert_particle(session, inc)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]
    pc = _make_active("The widget ships only in green.")
    await insert_particle(session, pc, _NEAR_C)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]
    return pa, pb, pc, inc


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [ResolutionAction.PREFER_B, ResolutionAction.BOTH_VALID])
async def test_a_resolution_never_mints_a_held_claim_beside_a_claim_committed_while_it_was_held(
    db_session: object, action: ResolutionAction
) -> None:
    """A resolution settles the record the claim was held behind, and no other
    (security review 2026-10-31-3, AF1): a claim §6.6 now pairs with the held one
    keeps it quarantined behind a new record naming both."""
    from particles.core.conflict_review import conflict_pair_ids
    from particles.operations.review import resolve
    from particles.store.event_store import OperatorEventType, list_events
    from particles.store.particle_store import get_active_particles

    session = db_session
    _pa, pb, pc, inc = await _held_with_a_claim_committed_meanwhile(session)

    await resolve(session, inc.id, action, "reviewer-1")  # type: ignore[arg-type]

    still = await get_particle(session, pb.id)  # type: ignore[arg-type]
    assert still is not None
    assert (still.status, still.status_reason) == (
        Status.PROVENANCE_STALE,
        StatusReason.CONFLICT_PENDING,
    )
    active = await get_active_particles(session)  # type: ignore[arg-type]
    assert not any(p.content == pb.content for p in active)
    closed = await get_particle(session, inc.id)  # type: ignore[arg-type]
    assert closed is not None and closed.status is Status.RETRACTED
    [event] = await list_events(session, event_type=OperatorEventType.REVIEW_RESOLVED)  # type: ignore[arg-type]
    assert event.payload is not None and event.payload["promoted_particle_ids"] == []
    [record_id] = event.payload["held_behind_record_ids"]
    record = await get_particle(session, record_id)  # type: ignore[arg-type]
    assert record is not None and record.status is Status.INCONSISTENCY
    assert conflict_pair_ids(record) == (pc.id, pb.id)


@pytest.mark.asyncio
async def test_prefer_b_mints_the_held_claim_when_nothing_else_pairs_it(
    db_session: object,
) -> None:
    """Control for the test above: with no claim near B, PREFER_B mints it."""
    from particles.operations.review import resolve
    from particles.store.particle_store import get_active_particles

    session = db_session
    pa = _make_active("The widget ships in blue.")
    pb = _make_quarantined("The widget ships only in red.")
    inc = _make_inconsistency(pa.id, pb.id)
    await insert_particle(session, pa, _APART)  # type: ignore[arg-type]
    await insert_particle(session, pb, _NEAR_B)  # type: ignore[arg-type]
    await insert_particle(session, inc)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]

    await resolve(session, inc.id, ResolutionAction.PREFER_B, "reviewer-1")  # type: ignore[arg-type]

    active = await get_active_particles(session)  # type: ignore[arg-type]
    assert [p.supersedes for p in active if p.content == pb.content] == [pb.id]


# --------------------------------------------------------------------------- #
# The probe asked before the lock (probe_promotions): a ruling returns a held
# claim past a near claim it does not contradict.
# --------------------------------------------------------------------------- #


async def _probe_and_resolve(
    session: object, record_id: str, action: ResolutionAction, answer: bool | None
) -> tuple[dict[str, object], object]:
    """Run ``probe_promotions`` with the probe answering ``answer``, then ``resolve``."""
    from unittest.mock import AsyncMock, patch

    from particles.operations.review import probe_promotions, resolve

    probe = AsyncMock(return_value=answer)
    with patch("particles.ingest.pipeline._has_contradiction_signal", probe):
        probed = await probe_promotions(session, record_id, action)  # type: ignore[arg-type]
    await resolve(session, record_id, action, "reviewer-1", probed=probed)  # type: ignore[arg-type]
    return dict(probed), probe


async def _review_payload(session: object) -> dict[str, object]:
    from particles.store.event_store import OperatorEventType, list_events

    [event] = await list_events(session, event_type=OperatorEventType.REVIEW_RESOLVED)  # type: ignore[arg-type]
    assert event.payload is not None
    return event.payload


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [ResolutionAction.PREFER_B, ResolutionAction.BOTH_VALID])
async def test_a_ruling_mints_the_held_claim_when_the_probe_clears_its_nearest_claim(
    db_session: object, action: ResolutionAction
) -> None:
    """The probe's NO on the claim the search chose lets the ruling mint the held
    claim ACTIVE, instead of holding it behind a claim it does not contradict."""
    from particles.store.particle_store import get_active_particles

    session = db_session
    _pa, pb, pc, inc = await _held_with_a_claim_committed_meanwhile(session)

    probed, probe = await _probe_and_resolve(session, inc.id, action, False)

    assert list(probed) == [pb.id]
    probe.assert_awaited_once_with(pb.content, pc.content)  # type: ignore[attr-defined]
    active = await get_active_particles(session)  # type: ignore[arg-type]
    [minted] = [p for p in active if p.content == pb.content]
    assert minted.supersedes == pb.id
    if action is ResolutionAction.BOTH_VALID:
        assert minted.uncertainty_nature is UncertaintyNature.ALEATORY
    payload = await _review_payload(session)
    assert payload["promoted_particle_ids"] == [minted.id]
    assert payload["held_behind_record_ids"] == []
    [asked] = payload["neighbour_probes"]  # type: ignore[misc]
    assert asked["held"] == pb.id and asked["id"] == pc.id
    assert asked["contradicts"] is False and asked["decided_by"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [True, None], ids=["contradicts", "incomplete"])
async def test_a_ruling_still_holds_the_claim_on_a_yes_or_an_incomplete_probe(
    db_session: object, answer: bool | None
) -> None:
    """A YES, or a probe that gave no answer, holds the claim behind the claim
    the search chose, as without the probe (fail closed)."""
    from particles.core.conflict_review import conflict_pair_ids

    session = db_session
    _pa, pb, pc, inc = await _held_with_a_claim_committed_meanwhile(session)

    await _probe_and_resolve(session, inc.id, ResolutionAction.PREFER_B, answer)

    still = await get_particle(session, pb.id)  # type: ignore[arg-type]
    assert still is not None and still.status_reason is StatusReason.CONFLICT_PENDING
    payload = await _review_payload(session)
    assert payload["promoted_particle_ids"] == []
    [record_id] = payload["held_behind_record_ids"]  # type: ignore[misc]
    record = await get_particle(session, record_id)  # type: ignore[arg-type]
    assert record is not None and conflict_pair_ids(record) == (pc.id, pb.id)


@pytest.mark.asyncio
async def test_a_claim_committed_after_the_probe_still_holds_the_ruling(
    db_session: object,
) -> None:
    """The probe cleared C; a claim D nearer B committed after it was asked is a
    claim no check paired with B, so B is held behind D."""
    from unittest.mock import AsyncMock, patch

    from particles.core.conflict_review import conflict_pair_ids
    from particles.operations.review import probe_promotions, resolve

    session = db_session
    _pa, pb, _pc, inc = await _held_with_a_claim_committed_meanwhile(session)
    with patch(
        "particles.ingest.pipeline._has_contradiction_signal", AsyncMock(return_value=False)
    ):
        probed = await probe_promotions(session, inc.id, ResolutionAction.PREFER_B)  # type: ignore[arg-type]
    pd = _make_active("The widget ships only in yellow.")
    await insert_particle(session, pd, _NEAR_B)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]

    await resolve(session, inc.id, ResolutionAction.PREFER_B, "reviewer-1", probed=probed)  # type: ignore[arg-type]

    still = await get_particle(session, pb.id)  # type: ignore[arg-type]
    assert still is not None and still.status_reason is StatusReason.CONFLICT_PENDING
    [record_id] = (await _review_payload(session))["held_behind_record_ids"]  # type: ignore[misc]
    record = await get_particle(session, record_id)  # type: ignore[arg-type]
    assert record is not None and conflict_pair_ids(record) == (pd.id, pb.id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action", [ResolutionAction.PREFER_A, ResolutionAction.DISCARD, ResolutionAction.DEFER]
)
async def test_probe_promotions_asks_nothing_for_a_ruling_that_mints_nothing(
    db_session: object, action: ResolutionAction
) -> None:
    from unittest.mock import AsyncMock, patch

    from particles.operations.review import probe_promotions

    _pa, _pb, _pc, inc = await _held_with_a_claim_committed_meanwhile(db_session)
    probe = AsyncMock(return_value=False)
    with patch("particles.ingest.pipeline._has_contradiction_signal", probe):
        assert await probe_promotions(db_session, inc.id, action) == {}  # type: ignore[arg-type]
    probe.assert_not_awaited()


@pytest.mark.asyncio
async def test_probe_promotions_returns_nothing_for_a_missing_or_refused_record(
    db_session: object,
) -> None:
    from particles.operations.review import probe_promotions

    assert await probe_promotions(db_session, "no-such-record", ResolutionAction.PREFER_B) == {}  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_probe_promotions_asks_nothing_for_a_refused_action(db_session: object) -> None:
    """PREFER_A on a record whose claim A has left ACTIVE is refused:
    nothing is asked, and resolve reports the refusal."""
    from unittest.mock import AsyncMock, patch

    from particles.operations.review import probe_promotions

    pa, _pb, _pc, inc = await _held_with_a_claim_committed_meanwhile(db_session)
    await update_particle_status(
        db_session,  # type: ignore[arg-type]
        pa.id,
        Status.PROVENANCE_STALE,
        StatusReason.SUPERSEDED_BY_UPDATE,
    )
    await db_session.commit()  # type: ignore[attr-defined]
    probe = AsyncMock(return_value=False)
    with patch("particles.ingest.pipeline._has_contradiction_signal", probe):
        assert await probe_promotions(db_session, inc.id, ResolutionAction.PREFER_A) == {}  # type: ignore[arg-type]
    probe.assert_not_awaited()
