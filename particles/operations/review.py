# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""§9.6 Review operation (Extension B: cascade enabled).

Presents INCONSISTENCY particles for human review; supports five resolution actions:
  PREFER_A  → loser (B) demoted — a quarantined B flips its reason to
              CONFLICT_RESOLVED in place; write SourceTrustStatement + REVIEW
              particle; wrapper RETRACTED (CONFLICT_RESOLVED); trigger trust
              cascade if policy gate passes. Refused when A is not ACTIVE: it
              would keep neither claim
  PREFER_B  → loser (A) → PROVENANCE_STALE; a quarantined B is promoted to a new
              ACTIVE particle (Reindex pattern — fresh id, supersedes); trust
              statement + REVIEW particle; wrapper RETRACTED; cascade as above
  BOTH_VALID → both claims get uncertainty_nature=ALEATORY (a quarantined B is
              promoted with ALEATORY); INCONSISTENCY particle retracted
  DEFER      → no status change; add reviewer note; re-queue — the only action
              that leaves the wrapper open
  DISCARD    → neither claim is kept: every ACTIVE or PROVENANCE_STALE side
              (a quarantined B included) → RETRACTED / CONFLICT_RESOLVED, a
              pairing outside the hold set; no trust statement, no
              cascade; wrapper RETRACTED

Every non-DEFER resolution terminates its wrapper, so resolved conflicts leave
the ``list_inconsistencies`` queue (review P4-3). Cascade runs in the same
transaction as the PREFER action, after the wrapper is closed.

Pre-ADR-0117 wrappers may carry a dangling B ref (the candidate was never
persisted); they still resolve — B's demotion/promotion is skipped and the
wrapper's 120-char excerpt remains the only record of claim B.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.conflict_review import (
    CLOSED_RECORD,
    FurtherMembers,
    ResolutionPlan,
    TrustJudgment,
    conflict_pair_ids,
    decide_resolution,
    further_member_ids,
    is_retired_value,
    refusal_reason,
)
from particles.core.contradiction_disclosure import census_replaces
from particles.core.schema import (
    SCHEMA_VERSION,
    Confidence,
    Particle,
    ParticleType,
    PolicyProvenance,
    ResolutionAction,
    ReviewParticle,
    SchemaVersionMismatchError,
    SourceRef,
    SourceRefType,
    SourceTrustStatement,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.observability import traced
from particles.operations._quarantine import (
    HeldSearch,
    apply_demotion,
    gather_held_search,
    probe_held_search,
    promote_unless_contradicted,
)
from particles.operations.cascade import run_trust_cascade
from particles.store.event_store import EventRefKind, OperatorEventType, list_events, record_event
from particles.store.particle_store import (
    get_inconsistency_particles,
    get_particle,
    get_particles_by_ids,
    insert_particle,
    update_particle_status,
    update_uncertainty_nature,
)
from particles.store.trust_store import insert_trust_statement

log = logging.getLogger(__name__)


class ResolutionRefused(ValueError):
    """The action cannot do what it says on this record.

    Raised before anything is written. ``PREFER_A`` on a record whose claim A
    has left ACTIVE would demote B and keep nothing, since a conflict verdict
    never restores a claim retired for a reason of its own.
    """


async def list_inconsistencies(session: AsyncSession) -> list[Particle]:
    """Return all INCONSISTENCY particles pending review."""
    return await get_inconsistency_particles(session)


@dataclass(frozen=True)
class PriorReview:
    """A review recorded against a census record that a later one replaced."""

    record_id: str
    action: str
    note: str | None
    reviewed_at: datetime


async def prior_reviews(session: AsyncSession, inconsistency: Particle) -> list[PriorReview]:
    """Every review recorded against the records this one replaced, oldest first.

    A census record is closed and replaced when its group changes, and the
    replacement's id is new. ``conflict:replaces`` names the predecessor; this
    follows that chain so review can show a DEFER note (or any other) left on
    an earlier record. Empty for a record that replaced nothing.
    """
    out: list[PriorReview] = []
    seen: set[str] = set()
    current = census_replaces(inconsistency)
    while current is not None and current not in seen:
        seen.add(current)
        events = await list_events(
            session,
            ref_kind=EventRefKind.PARTICLE,
            ref_id=current,
            event_type=OperatorEventType.REVIEW_RESOLVED,
            limit=100,
        )
        # The ref filter already names the record; a REVIEW_RESOLVED event
        # refs its record and that record's claims, never another record.
        out.extend(
            PriorReview(
                record_id=current,
                action=str((event.payload or {}).get("action", "")),
                note=event.reason,
                reviewed_at=event.occurred_at,
            )
            for event in events
        )
        previous = await get_particle(session, current)
        current = census_replaces(previous) if previous is not None else None
    return sorted(out, key=lambda r: r.reviewed_at)


@dataclass(frozen=True)
class _Gathered:
    """What a resolution read before it decides: the record, its claims, the plan."""

    a_id: str | None
    b_id: str | None
    b: Particle | None
    extra_a_ids: list[str]
    extra_b_ids: list[str]
    plan: ResolutionPlan
    members: list[str]
    """The record and every claim it names: never reconciled against here."""


async def _gather(
    session: AsyncSession, inconsistency_particle_id: str, action: ResolutionAction
) -> _Gathered:
    """Read the record and its claims and decide the plan; writes nothing.

    Raises:
        ValueError: The record is missing or not open.
        ResolutionRefused: The action cannot do what it says on this record.
    """
    inc = await get_particle(session, inconsistency_particle_id)
    if inc is None:
        raise ValueError(f"Particle {inconsistency_particle_id} not found")
    if inc.status != Status.INCONSISTENCY:
        raise ValueError(
            f"Particle {inconsistency_particle_id} has status {inc.status!r};"
            " expected INCONSISTENCY"
        )

    # The two claims the wrapper names. The first PARTICLE provenance ref is A
    # and the second is B; either may dangle on a pre-ADR-0117 wrapper.
    particle_a_id, particle_b_id = conflict_pair_ids(inc)
    particle_a = await get_particle(session, particle_a_id) if particle_a_id else None
    particle_b = await get_particle(session, particle_b_id) if particle_b_id else None
    # A census record may name more claims than A and B, by side;
    # the resolution then applies to every member of a side.
    extra_a_ids, extra_b_ids = further_member_ids(inc)
    further: FurtherMembers | None = None
    if extra_a_ids or extra_b_ids:
        loaded = await get_particles_by_ids(session, extra_a_ids + extra_b_ids)
        further = FurtherMembers(
            a=tuple(loaded[pid] for pid in extra_a_ids if pid in loaded),
            b=tuple(loaded[pid] for pid in extra_b_ids if pid in loaded),
        )

    refusal = refusal_reason(action, particle_a, particle_b, retired_value=is_retired_value(inc))
    if refusal is not None:
        others = [other.value for other in ResolutionAction if other is not action]
        raise ResolutionRefused(
            f"{action.value} is refused on {inconsistency_particle_id}: {refusal}. "
            f"Use {', '.join(others[:-1])} or {others[-1]}."
        )

    # Decide (D2): every write the resolution makes is chosen here, store-free.
    plan = decide_resolution(action, inc, particle_a, particle_b, further)
    members = [
        inconsistency_particle_id,
        *(pid for pid in (particle_a_id, particle_b_id) if pid),
        *extra_a_ids,
        *extra_b_ids,
    ]
    return _Gathered(
        particle_a_id, particle_b_id, particle_b, extra_a_ids, extra_b_ids, plan, members
    )


def _to_promote(plan: ResolutionPlan) -> list[Particle]:
    """The held claims ``plan`` would mint ACTIVE, in the order it mints them."""
    out = [plan.promote] if plan.promote is not None else []
    return out + [mark.particle for mark in plan.aleatory if mark.mint]


async def probe_promotions(
    session: AsyncSession, inconsistency_particle_id: str, action: ResolutionAction
) -> dict[str, HeldSearch]:
    """Before the writer lock, ask the probe about each claim a resolution would mint.

    ``PREFER_B`` and ``BOTH_VALID`` return a held claim to the store only past
    the claim §6.6 chooses nearest it, and the search alone does not say the
    two disagree. This reads what :func:`resolve` will decide, gathers the
    held search for every claim it would mint (with the record's members left
    out, as ``resolve`` leaves them out) and asks the contradiction probe
    about the claim each search chose (``_quarantine.probe_held_search``).
    Pass the result to :func:`resolve` as ``probed``: a ``NO`` on the claim
    the search under the lock finds lets the held claim return, and anything
    else holds it, as before.

    Writes nothing. Calls the model, so the caller runs it before it takes the
    writer lock (``tests/test_writer_lock_guard.py``), and the read transaction
    ends before the first call. Every other action, a record that
    is not open, a refused action and a store :func:`resolve` refuses for its
    schema give an empty result and ask nothing; :func:`resolve` reports those.

    Returns:
        The probed search for each claim to be minted, by its id.
    """
    from particles.operations.version_guard import assert_store_schema_current

    try:
        await assert_store_schema_current(session)
        gathered = await _gather(session, inconsistency_particle_id, action)
    except (ValueError, SchemaVersionMismatchError):
        return {}
    searches = [
        (claim, await gather_held_search(session, claim, exclude=gathered.members))
        for claim in _to_promote(gathered.plan)
    ]
    await session.commit()
    return {claim.id: await probe_held_search(claim, search) for claim, search in searches}


@traced("review")
async def resolve(
    session: AsyncSession,
    inconsistency_particle_id: str,
    action: ResolutionAction,
    reviewer_id: str,
    domain: str = "general",
    note: str | None = None,
    actor: str = "review",
    probed: Mapping[str, HeldSearch] | None = None,
) -> ReviewParticle:
    """Apply a resolution action to an INCONSISTENCY particle.

    Returns the REVIEW particle written as an audit record.
    The demotion-only rule is enforced: PREFER resolutions set the lower-trust
    particle to PROVENANCE_STALE rather than silently suppressing it.

    ``probed`` is :func:`probe_promotions`' result, read before the caller
    took the writer lock; without it a held claim the resolution would mint is
    held again behind any claim the search under the lock finds.
    """
    # refuse to resolve in a store with mismatched-schema
    # particles. The resolution writes new ACTIVE / PROVENANCE_STALE rows
    # whose interpretation depends on the surrounding store being current.
    from particles.operations.version_guard import assert_store_schema_current

    await assert_store_schema_current(session)

    gathered = await _gather(session, inconsistency_particle_id, action)
    plan, members = gathered.plan, gathered.members
    particle_a_id, particle_b_id = gathered.a_id, gathered.b_id
    extra_a_ids, extra_b_ids = gathered.extra_a_ids, gathered.extra_b_ids
    probed = probed or {}

    # Apply, in the order the plan documents.
    if plan.demote is not None:
        loser, demotion = plan.demote
        await apply_demotion(session, loser.id, demotion)
    for loser, demotion in plan.also_demote:
        await apply_demotion(session, loser.id, demotion)
    promoted_ids: list[str] = []
    # A claim the resolution would promote is held again behind a new record
    # when §6.6 now pairs it with a claim committed while it was held
    # (security review 2026-10-31-3, AF1).
    held_behind_ids: list[str] = []
    # The probe answers asked before the lock, on the record of the ruling that
    # used them.
    neighbour_probes: list[dict[str, object]] = [
        {
            "held": claim.id,
            "id": search.nearest.id,
            "contradicts": search.probe,
            "decided_by": search.decided_by,
        }
        for claim in _to_promote(plan)
        if (search := probed.get(claim.id)) is not None
        and search.asked
        and search.nearest is not None
    ]
    minted: Particle | None = None
    if plan.promote is not None:
        minted, held_behind = await promote_unless_contradicted(
            session, plan.promote, exclude=members, search=probed.get(plan.promote.id)
        )
        if minted is not None:
            promoted_ids.append(minted.id)
        if held_behind is not None:
            held_behind_ids.append(held_behind.id)
    elif action == ResolutionAction.PREFER_B and particle_b_id and gathered.b is None:
        log.warning(
            "PREFER_B: particle %s not in DB (pre-ADR-0117 wrapper); claim B is"
            " unrecoverable beyond the wrapper excerpt",
            particle_b_id,
        )
    for mark in plan.aleatory:
        if mark.mint:
            aleatory, held_behind = await promote_unless_contradicted(
                session,
                mark.particle,
                exclude=members,
                uncertainty_nature=UncertaintyNature.ALEATORY,
                search=probed.get(mark.particle.id),
            )
            if aleatory is not None:
                promoted_ids.append(aleatory.id)
            if held_behind is not None:
                held_behind_ids.append(held_behind.id)
        else:
            await update_uncertainty_nature(session, mark.particle.id, UncertaintyNature.ALEATORY)

    retracted_ids: list[str] = []
    for retirement in plan.retire:
        rid = retirement.particle.id
        await update_particle_status(session, rid, Status.RETRACTED, StatusReason.CONFLICT_RESOLVED)
        retracted_ids.append(rid)
        # A quarantined loser was never believed, so nothing was retracted
        # from belief; the REVIEW_RESOLVED event below still refs it.
        if retirement.was_believed:
            await record_event(
                session,
                actor=actor,
                event_type=OperatorEventType.PARTICLE_RETRACTED,
                reason=note,
                refs=[(EventRefKind.PARTICLE, rid)],
                payload={"via": "review", "inconsistency_particle_id": inconsistency_particle_id},
            )

    trust_stmt: SourceTrustStatement | None = None
    if plan.trust is not None:
        # A promoted claim is preferred as the minted ACTIVE particle.
        preferred_id = minted.id if minted is not None else plan.trust.preferred_id
        trust_stmt = await _write_trust_statement(
            session, domain, plan.trust, preferred_id, reviewer_id
        )
    trust_statement_id = trust_stmt.statement_id if trust_stmt is not None else None

    cascade_count = 0
    if plan.close_wrapper:
        # Close the wrapper BEFORE the cascade runs: the cascade
        # scans open INCONSISTENCY particles in the domain, and must not
        # re-process — possibly contradicting — the resolution just made.
        await update_particle_status(session, inconsistency_particle_id, *CLOSED_RECORD)
        if trust_stmt is not None:
            cascade_count = await run_trust_cascade(session, trust_stmt)
    else:
        # DEFER: no status change; re-set same status (allowed by transition
        # table). The only action that leaves the wrapper open.
        await update_particle_status(session, inconsistency_particle_id, Status.INCONSISTENCY)
        log.info("Review deferred for INCONSISTENCY particle %s", inconsistency_particle_id)

    # Write REVIEW particle as audit record
    review = ReviewParticle(
        inconsistency_particle_id=inconsistency_particle_id,
        resolution=action,
        reviewer_id=reviewer_id,
        reviewed_at=datetime.now(UTC),
        trust_statement_id=trust_statement_id,
        note=note,
    )
    await _persist_review_particle(session, review)

    refs: list[tuple[EventRefKind, str]] = [(EventRefKind.PARTICLE, inconsistency_particle_id)]
    for ref_pid in (
        particle_a_id,
        particle_b_id,
        *extra_a_ids,
        *extra_b_ids,
        *promoted_ids,
        *held_behind_ids,
    ):
        if ref_pid:
            refs.append((EventRefKind.PARTICLE, ref_pid))
    if trust_statement_id:
        refs.append((EventRefKind.TRUST_STATEMENT, trust_statement_id))
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.REVIEW_RESOLVED,
        reason=note,
        refs=refs,
        payload={
            "action": action.value,
            "reviewer_id": reviewer_id,
            "cascade_resolved": cascade_count,
            "trust_statement_id": trust_statement_id,
            "promoted_particle_ids": promoted_ids,
            "held_behind_record_ids": held_behind_ids,
            "retracted_particle_ids": retracted_ids,
            **({"neighbour_probes": neighbour_probes} if neighbour_probes else {}),
        },
    )
    await session.commit()

    log.info(
        "Review %s: action=%s for INCONSISTENCY %s (cascade resolved %d)",
        review.review_id,
        action.value,
        inconsistency_particle_id,
        cascade_count,
    )
    return review


async def _write_trust_statement(
    session: AsyncSession,
    domain: str,
    trust: TrustJudgment,
    preferred_id: str,
    reviewer_id: str,
) -> SourceTrustStatement:
    """Write the SourceTrustStatement encoding a PREFER judgment.

    The statement is keyed on ``trust.source_entry_id``, the corpus entry of
    the preferred claim's SOURCE provenance, which
    :func:`particles.core.conflict_review.trust_statement_source` chose.
    When the plan carries no judgment nothing is written: a review
    without a statement is still a complete resolution, it simply drives no
    cascade.
    """
    stmt = SourceTrustStatement(
        domain=domain,
        source_ref=SourceRef(
            type=SourceRefType.CORPUS_ENTRY,
            value=trust.source_entry_id,
        ),
        trust_rank=get_config().trust.reviewer_trust_rank,  # reviewer-derived preference
        policy_provenance=PolicyProvenance.REVIEWER_DERIVED,
        asserted_by=reviewer_id,
        basis=(
            f"source of particle {preferred_id} preferred over particle "
            f"{trust.demoted_id or 'unknown'} in conflict resolution"
        ),
    )
    await insert_trust_statement(session, stmt)
    return stmt


async def _persist_review_particle(session: AsyncSession, review: ReviewParticle) -> None:
    """Store the REVIEW particle as a Particle record for audit trail."""
    content = (
        f"REVIEW: {review.resolution.value} on INCONSISTENCY {review.inconsistency_particle_id}. "
        f"Reviewer: {review.reviewer_id}." + (f" Note: {review.note}" if review.note else "")
    )
    particle = Particle(
        id=review.review_id,
        content=content,
        particle_type=ParticleType.REVIEW,
        confidence=Confidence(value=1.0, calibration_source=CalibrationSource.HUMAN_REVIEW),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[],
        asserted_by=review.reviewer_id,
        asserted_at=review.reviewed_at,
        status=Status.ACTIVE,
        schema_version=SCHEMA_VERSION,
    )
    from particles.core.status import validate_transition

    validate_transition(None, Status.ACTIVE)
    await insert_particle(session, particle)
