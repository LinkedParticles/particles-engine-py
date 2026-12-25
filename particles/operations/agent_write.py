# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Agent belief-write orchestration.

The §6.6-reconciling write verbs an MCP agent (or any HTTP client) drives —
``assert_belief`` (the flagship), ``supersede_belief``, ``retract_belief``, and
the standalone cheap ``deposit_conversation_text``. This module is the **single
convergence point** for them: the local MCP write tools reach it
through ``LocalBackend``; the remote engine reaches it through the belief-write
HTTP endpoints. Before this orchestration lived inside
``particles/mcp/tools/write.py`` and was reachable only locally; lifting it here
is what makes belief-writes remoteable, closing circular deferral.

Each function:

* constructs the ``Particle`` **server-side** (§4a) — the caller never supplies a
  trust-, status-, or identity-bearing field. ``extractor_ref`` is omitted,
  ``calibration_source`` is forced ``AGENT_ASSERTED`` (the honest label for an
  uncalibrated agent self-report), ``confidence.value`` is clamped to
  ``mcp.write.max_asserted_confidence``, ``asserted_by`` is the server-bound
  ``mcp.write.asserter_identity``, and ``status`` is owned by the verb;
* reconciles through the §6.6 ladder in the store's resolved mode (``multi`` /
  consensus for a write store) and **fail-closed** (b/§6) so
  a confirmed (or unverifiable) contradiction is quarantined + surfaced as an
  INCONSISTENCY, never an auto-supersede;
* records the audit event;
* returns an :class:`AgentWriteResult` carrying the §6.6 verdict — a conflict is
  a first-class result, not an error.

The functions take an open session and **do not** open it or gate the store.
By default they do not commit either, and the caller owns the transaction
boundary. ``assert_belief`` and ``supersede_belief`` also take
``commit_under_lock``, which ``LocalBackend`` and the engine routes set: the
subject lookups, the embedding and the §6.6 model probes then run first, and
only the writes run, and commit, inside the store's writer lock
(D2). The **store write-enablement gate is a surface concern** —
``mcp.write.enabled_stores`` is checked by the MCP tool's ``_resolve_store``
locally and by the engine endpoint server-side.
``store`` is threaded through only for the per-store §6.6 mode lookup.

Mutating another principal's beliefs (supersede, retract, tag, untag, link,
unlink) is own-beliefs-only unless ``mcp.write.allow_cross_asserter``;
operator-asserted (``HUMAN_REVIEW``) particles are never agent-mutable. On a
project-bound surface the target must also be in view for that project.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from particles.config import get_config
from particles.core.granularity import granularity_violation
from particles.core.observer_scope import (
    PROJECT_TAG_PREFIX,
    REFERENCE_MARKER,
    UNATTRIBUTED_MARKER,
    BeliefScope,
    describe_scope,
    names_a_project,
    project_keys,
    project_tag,
    same_scope,
    visible,
)
from particles.core.open_enum import decode_known, is_unrecognised
from particles.core.provisional import ResolutionKind, resolution_args
from particles.core.record_id import is_record_id_name
from particles.core.schema import (
    Confidence,
    Particle,
    ParticleRelation,
    ParticleType,
    PolicyProvenance,
    ProvenanceRef,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    SourceRef,
    SourceRefType,
    SourceTrustStatement,
    SourceType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.corpus.deposit import deposit_text as _deposit_text_seam
from particles.corpus.deposit_role import agent_deposit
from particles.corpus.harvest_marks import reserved_marks, reserved_marks_refusal
from particles.db import write_transaction
from particles.extraction.registry import infer_domain
from particles.store.event_store import EventRefKind, OperatorEventType, record_event
from particles.store.observer_scope_join import lens_may_engage, load_scopes, own_attribution
from particles.store.observer_scope_store import ScopeTarget, add_widening
from particles.store.particle_store import get_particle
from particles.store.relation_store import create_relation, delete_relation, get_relation
from particles.store.taxonomy_store import add_particle_tags, remove_particle_tags

if TYPE_CHECKING:
    from particles.ingest.pipeline import ReconcileGather
    from particles.ingest.subject_resolver import SubjectPrefetch


def _agent_owns_calibration(source: CalibrationSource, asserted_by: str) -> bool:
    """Whether a belief ``asserted_by`` the caller, calibrated ``source``, is the caller's own.

    An agent's own belief is what it asserted, or, for the memory-server
    façade, what it migrated in. The agent path mutates nothing else
    unless ``mcp.write.allow_cross_asserter``.

    ``IMPORTED`` counts only for the façade's identity. Every
    other ``IMPORTED`` belief was written under a store writer's label (the
    interchange import's, or the extraction pipeline's for a migration), so an
    agent key minted under that label owned all of them (security review
    2026-10-27-1, G30, G39).
    """
    if source == CalibrationSource.IMPORTED:
        return asserted_by == get_config().mcp.memory_compat.asserter_identity
    return source == CalibrationSource.AGENT_ASSERTED


class AgentWriteResult(BaseModel):
    """The §6.6 verdict of a belief write: a first-class result, not an error.

    ``asserted_particle_id`` is the id the belief is stored under: the
    constructed candidate's, or the existing claim's when the write restated
    one and stored no new belief. It is never the INCONSISTENCY
    meta-particle's id; on a conflict that belief is the quarantined
    ``CONFLICT_PENDING`` particle and ``inconsistency_id`` names the separate
    INCONSISTENCY record. It is ``None``
    only on a lower-trust drop (unreachable on a consensus write store).
    """

    asserted_particle_id: str | None
    verdict: str
    # the agent's own earlier belief this assertion replaced, on a
    # ``SUPERSEDED_PRIOR`` verdict; ``None`` on every other verdict.
    superseded_particle_id: str | None = None
    status: str | None = None
    inconsistency_id: str | None = None
    # on an operator supersede over a rescoped store, the observer
    # scope the successor took from its predecessor ("project -a", "global",
    # "unattributed", each possibly "widened to every project"); ``None`` on
    # every other write.
    successor_scope: str | None = None
    # on an assign-subject, the operator event it recorded and the
    # Subject it linked, so a client can offer Undo and Change subject on what it
    # just assigned; ``None`` on every other write.
    event_id: str | None = None
    subject_id: str | None = None


def _clamp_confidence(value: float) -> float:
    ceiling = get_config().mcp.write.max_asserted_confidence
    return max(0.0, min(value, ceiling))


async def _seed_author_trust(session: Any, identity: str) -> None:
    """Idempotently seed the AUTHOR-scoped trust statement for an asserter (§6/§6a).

    Seeded under the same domain ``infer_domain`` resolves for a CONVERSATION
    excerpt, so the §6.4 AUTHOR tier actually binds at query/conflict time. Never
    overwrites an existing statement — an operator demotion via the ``trust`` CLI
    must win (demotion-only).
    """
    from particles.store.trust_store import get_trust_rank, insert_trust_statement

    domain = infer_domain(SourceType.CONVERSATION)
    if domain is None:
        return  # no trust domain configured; the seed would be unreachable anyway
    existing = await get_trust_rank(session, domain, SourceRefType.AUTHOR.value, identity)
    if existing is not None:
        return
    await insert_trust_statement(
        session,
        SourceTrustStatement(
            domain=domain,
            source_ref=SourceRef(type=SourceRefType.AUTHOR, value=identity),
            trust_rank=get_config().mcp.write.agent_trust_rank,
            policy_provenance=PolicyProvenance.OPERATOR_DIRECT,
            asserted_by="mcp.write.agent_trust_rank",
        ),
    )


async def _resolve_provenance(
    session: Any,
    identity: str,
    *,
    source_excerpt: str | None,
    corpus_entry_id: str | None,
    project_key: str | None = None,
    excerpt_tags: list[str] | None = None,
    operator: bool = False,
) -> tuple[str, str]:
    """Return (corpus_entry_id, snapshot_id) for the assertion's SOURCE ref (§3).

    Deposits ``source_excerpt`` as a CONVERSATION entry attributed to ``identity``
    (the deposit-excerpt pattern). If an existing ``corpus_entry_id`` is given
    instead, reuses its latest snapshot. An assertion with neither is rejected —
    an unprovenanced belief is the failure mode this design exists to end (§4).

    An agent's SOURCE is always its own deposit (security review 2026-10-24,
    N4 and N29). Trust and attribution are read from the provenance entry, so
    a belief citing an operator's entry would rank at the operator's trust,
    not the seeded agent rank, and read as the operator's document. On the
    agent path a ``corpus_entry_id`` another principal deposited is refused,
    and the excerpt deposit matches only the agent's own entries. The operator
    path (``operator=True``) may cite any entry.

    ``excerpt_tags`` replaces the agent's scope tags for an operator supersede,
    whose successor carries its predecessor's attribution.
    """
    if source_excerpt is not None:
        # An agent's excerpt entry is an agent's deposit.
        with nullcontext() if operator else agent_deposit():
            return await _deposit_text_seam(
                session,
                source_excerpt,
                deposited_by=identity,
                source_type=SourceType.CONVERSATION,
                tags=excerpt_tags if excerpt_tags is not None else _scope_tags(None, project_key),
                author_id=identity,
                own_entries_only=not operator,
            )
    if corpus_entry_id is not None:
        entry = await _cited_entry(
            session, identity, corpus_entry_id, project_key=project_key, operator=operator
        )
        return corpus_entry_id, entry.snapshots[-1].snapshot_id
    raise ValueError(_NO_PROVENANCE)


_NO_PROVENANCE = (
    "An assertion requires provenance: pass `source_excerpt` (deposited as the "
    "belief's source) or an existing `corpus_entry_id`."
)


async def _check_provenance(
    session: Any,
    identity: str,
    *,
    source_excerpt: str | None,
    corpus_entry_id: str | None,
    project_key: str | None,
    operator: bool,
) -> None:
    """:func:`_resolve_provenance`'s refusals, read-only, before a write's gather.

    A refused source is refused before the write asks any authority or model
    (security review 2026-10-30-2, AC1). The apply resolves the provenance
    again under the store's writer lock, which repeats these checks.
    """
    if source_excerpt is not None:
        return
    if corpus_entry_id is None:
        raise ValueError(_NO_PROVENANCE)
    await _cited_entry(
        session, identity, corpus_entry_id, project_key=project_key, operator=operator
    )


async def _cited_entry(
    session: Any, identity: str, corpus_entry_id: str, *, project_key: str | None, operator: bool
) -> Any:
    """The corpus entry an assertion cites, or ``ValueError`` when it may not cite it."""
    from particles.corpus.store import get_entry

    entry = await get_entry(session, corpus_entry_id)
    if entry is None or not entry.snapshots:
        raise ValueError(f"corpus_entry_id {corpus_entry_id!r} not found or has no snapshot.")
    if project_key is not None and project_key not in project_keys(entry.tags):
        # A belief's observer scope is read from its source. Letting a
        # project-bound agent name any entry would let it choose that scope —
        # a global entry would put its belief in front of every project.
        # It may cite its own project's sources; for anything
        # else it supplies the excerpt, which is deposited under its key.
        raise ValueError(
            f"corpus_entry_id {corpus_entry_id!r} is not a source of project "
            f"{project_key!r}; pass `source_excerpt` instead."
        )
    if not operator and not _is_own_agent_deposit(entry, identity, project_key):
        raise ValueError(
            f"corpus_entry_id {corpus_entry_id!r} was not deposited by {identity!r}; "
            "an agent may cite only its own deposits. Pass `source_excerpt` instead."
        )
    return entry


def _is_own_agent_deposit(entry: Any, identity: str, project_key: str | None) -> bool:
    """Whether ``entry`` reads exactly as a deposit the agent path itself writes.

    ``deposited_by`` alone is not enough (security review 2026-10-24-2, P29):
    an HTTP depositor names it, and the source type and author with it, while
    trust and attribution are read from the source type, the snapshot's author
    and the URI. So the entry must also carry what the agent path stamps on
    every deposit: a CONVERSATION source, the identity as the latest snapshot's
    author, and the agent's scope marking (an unbound agent's material is
    ``scope:unattributed``, never global). A belief citing such an entry ranks
    and reads exactly as one citing the agent's own excerpt.
    """
    if entry.deposited_by != identity or entry.source_type != SourceType.CONVERSATION:
        return False
    if entry.snapshots[-1].author_id != identity:
        return False
    return project_key is not None or UNATTRIBUTED_MARKER in entry.tags


def _scope_tags(tags: list[str] | None, project_key: str | None) -> list[str]:
    """Entry tags with the server-owned project key.

    The key is never the caller's to name: any ``project:`` tag it supplied is
    dropped, and the bound server's own key is added. An agent write with no
    binding is marked ``scope:unattributed`` instead, so agent
    material is never global by omission. The marker is the server's too.
    """
    kept = [
        tag
        for tag in tags or []
        if not tag.startswith(PROJECT_TAG_PREFIX) and tag != UNATTRIBUTED_MARKER
    ]
    kept.append(project_tag(project_key) if project_key else UNATTRIBUTED_MARKER)
    return kept


def check_belief_body(
    *,
    content: str,
    subject_names: list[str],
    uncertainty_nature: str,
    granularity: tuple[int, int] | None = None,
) -> UncertaintyNature:
    """The refusals a belief write makes on its body alone, before any store read.

    The surfaces call it before their session opens, so a refused body never
    takes the store's writer lock (security review 2026-10-30-2, AC7); the
    write verbs call it again first. Refuses an unknown ``uncertainty_nature``,
    a claim the granularity gate rejects, and more subject names than
    ``mcp.write.max_subject_names``, which bounds the lookups one write makes.
    Raises ``ValueError``; returns the parsed nature.
    """
    try:
        nature = UncertaintyNature(uncertainty_nature)
    except ValueError as exc:
        allowed = ", ".join(n.value for n in UncertaintyNature)
        raise ValueError(
            f"Unknown uncertainty_nature {uncertainty_nature!r}. Allowed: {allowed}."
        ) from exc

    # Claim-granularity soft-gate (§3.3): reject a compound/multi-claim
    # assertion before any DB work. Deterministic size proxy, interim;
    # the COMPOUND_ASSERTION lint reads the same knobs so the two cannot drift.
    write_cfg = get_config().mcp.write
    max_chars, max_sentences = granularity or (
        write_cfg.max_assertion_chars,
        write_cfg.max_assertion_sentences,
    )
    granularity_reason = granularity_violation(
        content,
        max_chars=max_chars,
        max_sentences=max_sentences,
    )
    if granularity_reason is not None:
        raise ValueError(
            f"Assertion rejected by the claim-granularity gate: {granularity_reason}. "
            "Split it into separate particle_assert calls (interim soft-gate; "
            "a compatibility interim)."
        )
    limit = write_cfg.max_subject_names
    if limit and len(subject_names) > limit:
        raise ValueError(
            f"Assertion names {len(subject_names)} subjects; one belief may name at most "
            f"{limit} (mcp.write.max_subject_names). Split it into separate claims."
        )
    return nature


def check_operator_supersede(*, reason: str | None, confidence: float) -> str:
    """The operator supersede's body-only refusals; returns the stripped reason.

    An operator supersede requires a non-empty reason, and its confidence is
    range-checked here because the agent ceiling does not apply.
    Called before the store's writer lock (security review 2026-10-30-2, AC7).
    """
    stripped = reason.strip() if reason else ""
    if not stripped:
        raise ValueError("An operator supersede requires a non-empty reason.")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}.")
    return stripped


@asynccontextmanager
async def _apply_phase(session: Any, store: str, commit_under_lock: bool) -> AsyncIterator[None]:
    """The block a belief write's writes run in.

    With ``commit_under_lock`` the writes commit inside the store's writer
    lock, which the gather's subject lookups, embedding and model
    probes never held (security review 2026-10-30-2, AC1, AC3). Without it the
    caller owns the transaction, as before.
    """
    if not commit_under_lock:
        yield
        return
    async with write_transaction(session, store):
        yield


@dataclass(frozen=True)
class _BeliefGather:
    """What a belief write learns before its writes: no store write, no lock."""

    draft: Particle
    """The belief as the apply will write it, less its provenance and the
    subjects resolution mints."""
    subjects: SubjectPrefetch | None
    reconcile: ReconcileGather


async def _gather_belief(
    session: Any,
    identity: str,
    *,
    content: str,
    nature: UncertaintyNature,
    names: list[str],
    subject_ids: list[str] | None,
    confidence_value: float,
    tags: list[str] | None,
    supersedes: str | None,
    source_excerpt: str | None,
    corpus_entry_id: str | None,
    project_key: str | None = None,
    carry_over: Particle | None = None,
    operator: bool = False,
) -> _BeliefGather:
    """Ask the live subject authorities, embed, and run the §6.6 probes (D2).

    Everything here that leaves the process (a subject lookup, the embedding,
    the ladder's contradiction and update probes) runs before the store's
    writer lock. ``supersedes`` is left out of the conflict search: the apply
    retires it before the successor is written. A source the write may not
    cite is refused first, so a refused write asks nothing.
    """
    from particles.ingest.pipeline import gather_reconcile
    from particles.ingest.subject_resolver import prefetch_subjects

    if carry_over is None:
        await _check_provenance(
            session,
            identity,
            source_excerpt=source_excerpt,
            corpus_entry_id=corpus_entry_id,
            project_key=project_key,
            operator=operator,
        )

    subjects = None
    known = list(subject_ids or [])
    if names:
        subjects = await prefetch_subjects(
            session,
            list(names),
            particle_content=content,
            source_type=SourceType.CONVERSATION,
            **resolution_args(identity, operator=operator),
        )
        known = list(dict.fromkeys([*known, *subjects.known_ids]))

    if carry_over is not None:
        confidence = carry_over.confidence
        extractor_ref = carry_over.extractor_ref
        # the production history travels with the attribution —
        # it is the same claim, produced once, by whatever produced it.
        provider_model = carry_over.extraction_provider_model
        asserted_by = carry_over.asserted_by
    else:
        if operator:
            # Range-checked by check_operator_supersede before any write.
            confidence = Confidence(
                value=confidence_value, calibration_source=CalibrationSource.HUMAN_REVIEW
            )
        else:
            confidence = Confidence(
                value=_clamp_confidence(confidence_value),
                calibration_source=CalibrationSource.AGENT_ASSERTED,
            )
        extractor_ref = None  # omitted (§4) — this is a direct assertion.
        # Likewise omitted: no model produced this claim, the
        # agent asserted it; ``calibration_source=AGENT_ASSERTED`` says so.
        provider_model = None
        asserted_by = identity

    draft = Particle(
        content=content,
        confidence=confidence,
        uncertainty_nature=nature,
        provenance=[],
        asserted_by=asserted_by,
        status=Status.ACTIVE,
        subject_ids=known,
        tags=list(tags) if tags else None,
        supersedes=supersedes,
        extractor_ref=extractor_ref,
        extraction_provider_model=provider_model,
    )
    reconcile = await gather_reconcile(
        session,
        draft,
        exclude_ids=frozenset({supersedes}) if supersedes else frozenset(),
        may_record_on=_may_record_on(session, identity, operator=operator, project_key=project_key),
    )
    return _BeliefGather(draft=draft, subjects=subjects, reconcile=reconcile)


async def _apply_belief(
    session: Any,
    store: str,
    identity: str,
    gathered: _BeliefGather,
    *,
    names: list[str],
    subject_ids: list[str] | None,
    source_excerpt: str | None,
    corpus_entry_id: str | None,
    carry_over: Particle | None = None,
    project_key: str | None = None,
    operator: bool = False,
    excerpt_tags: list[str] | None = None,
    carry_retraction: bool = True,
) -> tuple[str, Particle | None]:
    """Server-side particle construction + §6.6 consensus/fail-closed insert (§4a/§6b).

    The writes of a belief write, on what :func:`_gather_belief` found: they
    call no model and no live authority, so they may run under the store's
    writer lock.

    Returns ``(candidate_id, reconcile_result)``. ``candidate_id`` is the
    constructed particle's own id, persisted when the claim is stored: ACTIVE,
    or quarantined as the loser of a conflict. The reconcile result is the same
    particle (ACTIVE), the INCONSISTENCY particle (conflict, a *different* id),
    the existing claim a restatement landed on (the candidate was then never
    stored), or ``None`` (dropped). A caller names the belief through
    :func:`_stored_belief_id`, never by either id alone.

    Provenance carry-over: when ``carry_over`` is a predecessor
    particle, the successor copies its **full** ``confidence`` record (value +
    calibration_source / calibration_method / calibration_ref), its
    ``extractor_ref``, and its SOURCE provenance verbatim — it is the *same
    extracted claim* with a corrected linkage, not a re-statement, so the
    operator must not reset the calibrated confidence or re-attribute the
    extractor's claim to themselves. The deposit / ``corpus_entry_id``
    provenance args are then ignored. ``subject_ids``, when given, are linked
    directly (already-resolved Subject ids), ahead of any resolved ``names``.

    ``operator=True`` builds the operator's belief: ``identity`` is
    then the operator principal, the confidence is the operator's value
    labelled ``HUMAN_REVIEW`` (range-checked, never clamped by the agent
    ceiling), and no AUTHOR trust is seeded, since the operator is the baseline
    agent content is demoted against.
    """
    from particles.ingest.pipeline import apply_reconcile
    from particles.ingest.subject_resolver import resolve_subjects

    ids = list(subject_ids) if subject_ids is not None else None
    if names:
        named = await resolve_subjects(
            session,
            list(names),
            identity,
            particle_content=gathered.draft.content,
            source_type=SourceType.CONVERSATION,
            answers=gathered.subjects.answers if gathered.subjects is not None else None,
            **resolution_args(identity, operator=operator),
        )
        ids = named if ids is None else list(dict.fromkeys([*ids, *named]))

    if carry_over is not None:
        # Linkage-correction successor: keep the predecessor's
        # source provenance. No new deposit — the claim's origin is unchanged.
        provenance = list(carry_over.provenance)
    else:
        entry_id, snapshot_id = await _resolve_provenance(
            session,
            identity,
            source_excerpt=source_excerpt,
            corpus_entry_id=corpus_entry_id,
            project_key=project_key,
            excerpt_tags=excerpt_tags,
            operator=operator,
        )
        provenance = [
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE,
                corpus_entry_id=entry_id,
                snapshot_id=snapshot_id,
            )
        ]

    particle = gathered.draft.model_copy(
        update={"provenance": provenance, "subject_ids": ids or []}
    )
    if not operator:
        await _seed_author_trust(session, identity)
    single = get_config().reconciliation_mode_for(store) == "single"
    result = await apply_reconcile(
        session,
        particle,
        gathered.reconcile,
        single_trust_order=single,
        fail_closed=True,
        carry_retraction=carry_retraction,
        may_record_on=_may_record_on(session, identity, operator=operator, project_key=project_key),
    )
    return particle.id, result


def _stored_belief_id(candidate_id: str, returned: Particle | None) -> str | None:
    """The id the write's belief is stored under, or ``None`` when nothing was.

    The candidate's own id when it was stored (ACTIVE, or held behind the
    returned INCONSISTENCY record), else the id of the existing claim the
    restatement landed on. Events and replies name this id, so neither names a
    belief the store does not hold (security review 2026-12-23-1, RD1).
    """
    if returned is None:
        return None
    return candidate_id if returned.status is Status.INCONSISTENCY else returned.id


def _map_result(
    candidate_id: str, returned: Particle | None, *, report_supersession: bool = False
) -> AgentWriteResult:
    """Map a reconcile result to the §6.6 verdict — a conflict is first-class.

    ``asserted_particle_id`` is the belief's stored id (:func:`_stored_belief_id`),
    never the INCONSISTENCY meta-particle's id; on a conflict that belief is the
    quarantined ``CONFLICT_PENDING`` particle and ``inconsistency_id`` names the
    separate INCONSISTENCY record.

    ``report_supersession`` is set by the *assert* path alone:
    there, a ``supersedes`` edge on the result means the engine revised this
    agent's own earlier belief, which the caller never asked for and must be
    told about. On the explicit ``supersede`` verbs that edge is the caller's
    own instruction, so the verdict stays ``ASSERTED``.
    """
    if returned is None:
        # Lower-trust drop — unreachable on a consensus write store (rung 2 is
        # suppressed); the candidate was not persisted, so no belief id to return.
        return AgentWriteResult(asserted_particle_id=None, verdict="DROPPED_LOWER_TRUST")
    if returned.status == Status.INCONSISTENCY:
        return AgentWriteResult(
            asserted_particle_id=candidate_id,  # the quarantined belief (CONFLICT_PENDING)
            verdict="INCONSISTENCY_RAISED",
            status=StatusReason.CONFLICT_PENDING.value,
            inconsistency_id=returned.id,
        )
    if (
        returned.status is Status.PROVENANCE_STALE
        and returned.status_reason is StatusReason.CONFLICT_PENDING
    ):
        # the assertion re-stated a claim already held for review, so
        # no second hold was minted. The observation is recorded on the open
        # hold when the writer may change it (RD1).
        return AgentWriteResult(
            asserted_particle_id=returned.id,
            verdict="HELD_FOR_REVIEW",
            status=StatusReason.CONFLICT_PENDING.value,
        )
    if returned.status is Status.RETRACTED and returned.id != candidate_id:
        # the assertion restated word for word a claim an operator
        # retracted, in a scope the retraction covers. Nothing was minted, and
        # the retracted claim's id is returned; it records the source when the
        # writer may change it (RD1).
        return AgentWriteResult(
            asserted_particle_id=returned.id,
            verdict="RETRACTION_CARRIED",
            status=returned.status.value,
        )
    if (
        report_supersession
        and returned.id == candidate_id
        and returned.status is Status.ACTIVE
        and returned.supersedes
    ):
        # the assertion revised this agent's own earlier belief.
        # A distinct verdict, because a silent overwrite of a belief the agent
        # itself asserted is exactly the kind of change §6 says must be visible.
        return AgentWriteResult(
            asserted_particle_id=candidate_id,
            verdict="SUPERSEDED_PRIOR",
            status=returned.status.value,
            superseded_particle_id=returned.supersedes,
        )
    return AgentWriteResult(
        # The candidate, or the writer's own ACTIVE belief it restated.
        asserted_particle_id=returned.id,
        verdict="ASSERTED",
        status=returned.status.value,
    )


def _ownership_refusal(target: Particle, identity: str, *, operator: bool) -> str | None:
    """Why ``identity`` may not change ``target``, or ``None`` when it may."""
    # A calibration this SDK does not know is protected like an operator's:
    # only an operator may revise the claim.
    if target.confidence.calibration_source == CalibrationSource.HUMAN_REVIEW or is_unrecognised(
        target.confidence.calibration_source
    ):
        # an operator may revise an operator claim; agents may not,
        # and a non-claim record (a REVIEW annotation) stays Review's.
        if not operator:
            return (
                f"Particle {target.id!r} is operator-asserted (HUMAN_REVIEW) and is not "
                "agent-mutable — revising it is Review's job."
            )
        if target.particle_type is not ParticleType.CLAIM:
            return (
                f"Particle {target.id!r} is a {target.particle_type.value} record "
                "(HUMAN_REVIEW); only claims are operator-mutable — revising it is "
                "Review's job "
                "."
            )
    if not operator and not get_config().mcp.write.allow_cross_asserter:
        if target.asserted_by != identity:
            return (
                f"Particle {target.id!r} was asserted by {target.asserted_by!r}, not "
                f"{identity!r}; cross-asserter mutation requires "
                "mcp.write.allow_cross_asserter=true."
            )
        if not _agent_owns_calibration(target.confidence.calibration_source, target.asserted_by):
            # An agent's own beliefs are agent-asserted (or a façade's migrated
            # records). A matching name alone never reaches a belief the
            # extraction pipeline or a maintenance pass made, so an agent whose
            # principal equals a writer's label owns nothing that writer made
            # (security review 2026-10-26-1, W5).
            return (
                f"Particle {target.id!r} is "
                f"{target.confidence.calibration_source.value}, not an agent's own "
                "assertion; changing it is an operator's act."
            )
    return None


async def _scope_refusal(
    session: Any, target: Particle, *, operator: bool, project_key: str | None
) -> str | None:
    """Why a project-bound agent may not change ``target``, or ``None`` when it may."""
    if operator or project_key is None or not await lens_may_engage(session):
        return None
    scope = (await load_scopes(session, [target]))[target.id]
    if visible(scope, project_key):
        return None
    return (
        f"Particle {target.id!r} ({describe_scope(scope)}) is not in view for "
        f"project {project_key!r}, the project this server is bound to, and an "
        "agent bound to a project changes only beliefs in view for it. A server "
        "bound to the belief's project, or an operator from the CLI, can make the "
        "change."
    )


def _may_record_on(
    session: Any, identity: str, *, operator: bool, project_key: str | None
) -> Callable[[Particle], Awaitable[bool]]:
    """Whether a write that restates an existing claim may add its source to it.

    A provenance ref changes the claim it lands on: its observer scope, and
    whether its own source still attests it. The restatement therefore passes
    the checks every other agent mutation passes (:func:`_load_mutable_target`),
    less the ACTIVE one, since a restatement also lands on held and retracted
    claims (security review 2026-12-23-1, RD1).
    """

    async def allowed(target: Particle) -> bool:
        if _ownership_refusal(target, identity, operator=operator) is not None:
            return False
        refusal = await _scope_refusal(session, target, operator=operator, project_key=project_key)
        return refusal is None

    return allowed


async def _load_mutable_target(
    session: Any,
    particle_id: str,
    identity: str,
    *,
    operator: bool = False,
    project_key: str | None = None,
) -> Particle:
    """Fetch a particle and enforce the §6 mutation guards (ownership + HUMAN_REVIEW).

    ``project_key`` is the binding of a project-bound agent surface. With it,
    and once the store is rescoped, a target that is not in view for that
    project is refused: every project's server shares one asserter identity, so
    ownership alone would let a server bound to one project retract or revise
    a belief only another project sees. Scope is a relevance default, not
    access control; this is a guard on the bound agent surface,
    the write-side counterpart of ``link_particles``' refusal.
    The operator path, and an unbound server, are not affected.

    The default (agent) path is own-beliefs-only: a target asserted by another
    principal is rejected unless ``mcp.write.allow_cross_asserter``. The
    ``operator`` path skips the ownership check, so an operator may
    supersede / retract an *extracted* belief (asserted by the extractor, not
    the agent) — the case that fills a curation queue. Since it may
    also mutate a HUMAN_REVIEW *claim* (the operator's own earlier correction);
    a HUMAN_REVIEW non-claim record is still refused, and the ACTIVE-status
    check still applies. The operator path is reached only behind the
    ``mcp.write.enabled_stores`` + bearer gate (the surface concern), never the
    dev-key loopback skip.
    """
    from particles.store.particle_store import get_particle

    target = await get_particle(session, particle_id)
    if target is None:
        raise ValueError(f"Particle {particle_id!r} not found.")
    refusal = _ownership_refusal(target, identity, operator=operator)
    if refusal is not None:
        raise ValueError(refusal)
    if target.status != Status.ACTIVE:
        raise ValueError(f"Particle {particle_id!r} is {target.status.value}, not ACTIVE.")
    refusal = await _scope_refusal(session, target, operator=operator, project_key=project_key)
    if refusal is not None:
        raise ValueError(refusal)
    return target


async def assert_belief(
    session: Any,
    *,
    store: str,
    content: str,
    subject_names: list[str],
    confidence: float,
    source_excerpt: str | None = None,
    corpus_entry_id: str | None = None,
    uncertainty_nature: str = "EPISTEMIC",
    tags: list[str] | None = None,
    identity: str | None = None,
    subject_ids: list[str] | None = None,
    granularity: tuple[int, int] | None = None,
    project_key: str | None = None,
    commit_under_lock: bool = False,
) -> AgentWriteResult:
    """Assert one belief through the §6.6 ladder (the flagship).

    Deposits ``source_excerpt`` as the belief's provenance and asserts one
    particle. Trust-/status-/identity-bearing fields are constructed server-side
    (§4a). A confirmed contradiction surfaces as an INCONSISTENCY (consensus
    mode) rather than replacing the existing belief. Does not commit — the caller
    owns the transaction.

    Args:
        identity: Overrides the server-bound asserting principal. Still
            server-side — a *surface* selects it, never a client call. The
            façade passes its own principal so façade-origin claims
            stay separately attributable from the native surface's.
        subject_ids: Pre-resolved Subject ids, used instead of resolving
            ``subject_names`` through the authority ladder. The façade
            resolves bare-locally because a live authority can rewrite a
            canonical name and break its exact round-trip contract.
        granularity: ``(max_chars, max_sentences)`` overriding the
            ``mcp.write`` claim-granularity soft-gate, for a surface whose
            external contract sets its own limits.
        commit_under_lock: Commit the belief's writes inside the store's
            writer lock, which this call then takes for the writes alone: the
            subject lookups, the embedding and the ladder's model probes run
            before it (security review 2026-10-30-2, AC1, AC3). The
            engine routes and the local backend set it. Without it the caller
            owns the transaction.
    """
    nature = check_belief_body(
        content=content,
        subject_names=subject_names,
        uncertainty_nature=uncertainty_nature,
        granularity=granularity,
    )
    identity = identity or get_config().mcp.write.asserter_identity
    # Pre-resolved ids are linked as given and the names are not resolved
    # (the façade); otherwise the names are.
    names = list(subject_names) if subject_ids is None else []
    gathered = await _gather_belief(
        session,
        identity,
        content=content,
        nature=nature,
        names=names,
        subject_ids=subject_ids,
        confidence_value=confidence,
        tags=tags,
        supersedes=None,
        source_excerpt=source_excerpt,
        corpus_entry_id=corpus_entry_id,
        project_key=project_key,
    )
    async with _apply_phase(session, store, commit_under_lock):
        candidate_id, result = await _apply_belief(
            session,
            store,
            identity,
            gathered,
            names=names,
            subject_ids=subject_ids,
            source_excerpt=source_excerpt,
            corpus_entry_id=corpus_entry_id,
            project_key=project_key,
        )
        stored_id = _stored_belief_id(candidate_id, result)
        await record_event(
            session,
            actor=identity,
            event_type=OperatorEventType.PARTICLE_ASSERTED,
            refs=[(EventRefKind.PARTICLE, stored_id)] if stored_id is not None else [],
            payload={"store": store, "subjects": list(subject_names)},
        )
    return _map_result(candidate_id, result, report_supersession=True)


async def supersede_belief(
    session: Any,
    *,
    store: str,
    supersedes_id: str,
    content: str,
    subject_names: list[str],
    confidence: float,
    source_excerpt: str | None = None,
    corpus_entry_id: str | None = None,
    uncertainty_nature: str = "EPISTEMIC",
    tags: list[str] | None = None,
    operator: bool = False,
    actor: str | None = None,
    reason: str | None = None,
    project_key: str | None = None,
    subject_ids: list[str] | None = None,
    card_key: str | None = None,
    identity: str | None = None,
    commit_under_lock: bool = False,
) -> AgentWriteResult:
    """Revise a belief: retire the predecessor to SUPERSEDED, then assert a successor.

    The prior particle transitions ACTIVE → SUPERSEDED with reason
    ``EXPLICIT_SUPERSESSION`` first (so the successor does not spuriously conflict
    with the claim it replaces), then the successor is asserted with
    ``supersedes`` set. By default own-beliefs-only; operator (HUMAN_REVIEW)
    particles are never agent-mutable (§6).

    ``operator=True`` takes the operator-scoped path: it may supersede
    a belief the agent does **not** own (incl. an extracted belief) and records
    the event under ``actor`` instead of the agent identity. The successor is the
    operator's: asserted by ``curation.operator_identity``, labelled
    ``HUMAN_REVIEW`` with the operator's unclamped confidence, its excerpt
    authored by the operator. Each surface keeps its own gate. Does not commit —
    the caller owns the transaction.

    ``reason`` is the free-text *why* of the revision, recorded on the
    ``PARTICLE_SUPERSEDED`` audit event exactly as ``retract_belief`` records
    its reason: a supersession is a judgment, and the more common of
    the two operator corrections, so it is the one the event log must be able
    to explain. **Required, non-empty, on the operator path**; optional on the
    agent path, where a required reason would only suppress agent
    self-corrections. Raises ``ValueError`` on an empty operator reason.

    ``subject_ids`` links already-resolved Subject ids directly (
    the curation supersede inherits the predecessor's subjects by id rather than
    re-resolving their names). Any ``subject_names`` are resolved and appended.

    ``commit_under_lock`` is :func:`assert_belief`'s: the guards are read and
    the successor's lookups and probes run before the store's writer lock, and
    the guards are read again under it before the predecessor is retired.
    """
    from particles.store.particle_store import update_particle_status

    if operator:
        reason = check_operator_supersede(reason=reason, confidence=confidence)
    else:
        reason = reason.strip() if reason else None
    nature = check_belief_body(
        content=content, subject_names=subject_names, uncertainty_nature=uncertainty_nature
    )
    identity = identity or get_config().mcp.write.asserter_identity
    event_actor = actor or identity
    predecessor = await _load_mutable_target(
        session, supersedes_id, identity, operator=operator, project_key=project_key
    )
    # decision 3: an operator replaces a claim, it does not move it,
    # so the successor keeps the predecessor's own attribution. Read before the
    # predecessor is retired.
    successor = await _successor_attribution(session, predecessor) if operator else None
    # the successor's principal. The agent identity above still keys
    # the ownership check on the agent path.
    author = get_config().curation.operator_identity if operator else identity
    gathered = await _gather_belief(
        session,
        author,
        content=content,
        nature=nature,
        names=list(subject_names),
        subject_ids=subject_ids,
        confidence_value=confidence,
        tags=tags,
        supersedes=supersedes_id,
        source_excerpt=source_excerpt,
        corpus_entry_id=corpus_entry_id,
        project_key=project_key,
        operator=operator,
    )
    async with _apply_phase(session, store, commit_under_lock):
        if commit_under_lock:
            # The guards again, under the lock: another writer may have retired
            # or changed the predecessor since they were read.
            await _load_mutable_target(
                session, supersedes_id, identity, operator=operator, project_key=project_key
            )
        # Retire the prior belief first so the successor reconciles against the
        # rest of the store, not against the claim it is replacing.
        await update_particle_status(
            session, supersedes_id, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )
        candidate_id, result = await _apply_belief(
            session,
            store,
            author,
            gathered,
            names=list(subject_names),
            subject_ids=subject_ids,
            source_excerpt=source_excerpt,
            corpus_entry_id=corpus_entry_id,
            project_key=project_key,
            operator=operator,
            excerpt_tags=successor.tags if successor is not None else None,
            # The predecessor is already retired: a successor that restates a
            # retracted claim is held for review, not carried, so the
            # revision leaves a belief behind.
            carry_retraction=False,
        )
        # A widening carries over only to a successor whose excerpt took the
        # predecessor's attribution and that landed ACTIVE (decision 3).
        # A cited entry decides its own scope, and a successor held for review has
        # not replaced anything yet: neither gets reach as a side effect.
        carried = False
        if successor is not None and successor.widen and source_excerpt is not None:
            landed = await get_particle(session, candidate_id)
            carried = landed is not None and landed.status is Status.ACTIVE
        if carried:
            await add_widening(session, ScopeTarget.PARTICLE, candidate_id, created_by=event_actor)
            await record_event(
                session,
                actor=event_actor,
                event_type=OperatorEventType.OBSERVER_SCOPE_WIDENED,
                refs=[(EventRefKind.PARTICLE, candidate_id)],
                payload={"carried_from": supersedes_id},
            )
        stored_id = _stored_belief_id(candidate_id, result)
        await record_event(
            session,
            actor=event_actor,
            event_type=OperatorEventType.PARTICLE_SUPERSEDED,
            reason=reason,
            refs=[
                (EventRefKind.PARTICLE, supersedes_id),
                *([(EventRefKind.PARTICLE, stored_id)] if stored_id is not None else []),
            ],
            payload={
                "store": store,
                "supersedes": supersedes_id,
                "operator": operator,
                # The curation card this supersession resolves, when it came from
                # a `curate` gesture, so the precision report can
                # attribute it after the card leaves the retained collections.
                **({"card_key": card_key} if card_key else {}),
            },
        )
        mapped = _map_result(candidate_id, result)
        if successor is not None and await lens_may_engage(session):
            mapped.successor_scope = successor.describe(
                excerpt=source_excerpt is not None, carried=carried
            )
    return mapped


@dataclass(frozen=True)
class _SuccessorAttribution:
    """What an operator supersede's successor inherits (decision 3)."""

    own: BeliefScope
    widen: bool

    @property
    def tags(self) -> list[str]:
        """The excerpt's tags: the predecessor's own keys, else the marker, else none.

        A predecessor that is reference gives its successor the
        reference marker, so a supersede never moves a document's claim into
        every project's digest. One excerpt entry cannot be both reference
        and keyed (a key outranks the marker and would narrow the claim on
        every question surface), so a reference predecessor's own keys are
        not carried; ``particles memory widen`` admits the successor.
        """
        if self.own.reference:
            return [REFERENCE_MARKER]
        if self.own.is_global:
            return []
        if self.own.keys:
            return [project_tag(key) for key in sorted(self.own.keys)]
        return [UNATTRIBUTED_MARKER]

    def describe(self, *, excerpt: bool, carried: bool) -> str:
        if not excerpt:
            # The operator named the successor's source; its scope is that entry's.
            own = "the cited entry's"
        elif self.own.reference:
            own = "reference (marked scope:reference)"
        elif self.own.is_global:
            own = "global"
        elif self.own.keys:
            own = "project " + ", ".join(sorted(self.own.keys))
        else:
            own = (
                "unattributed (marked scope:unattributed; "
                "`particles memory rescope --assign ENTRY KEY` attributes it)"
            )
        if carried:
            return f"{own}, widened to every project"
        if not self.widen:
            return own
        why = "the cited entry decides its scope" if not excerpt else "it is held for review"
        return (
            f"{own}; the predecessor's widening was not carried over ({why}), "
            "and `particles memory widen` grants it"
        )


async def _successor_attribution(session: Any, predecessor: Particle) -> _SuccessorAttribution:
    own, widened = await own_attribution(session, predecessor)
    # A widening is carried unless the successor is global by its own sources;
    # a reference successor still needs it to reach the digests.
    standing_everywhere = own.is_global and not own.reference
    return _SuccessorAttribution(own=own, widen=widened and not standing_everywhere)


async def assign_subject_belief(
    session: Any,
    *,
    store: str,
    particle_id: str,
    subject_id: str | None = None,
    subject_name: str | None = None,
    actor: str | None = None,
    commit_under_lock: bool = False,
) -> AgentWriteResult:
    """Attach a subject to an orphan belief in place (amended).

    The subject link is an annotation, changed in place, so the
    belief keeps its id, its calibrated confidence, its provenance, its utility
    evidence and its observer scope. Before this superseded the orphan
    with a same-content successor, which reset utility (up to a 20× demotion)
    and lost observer scope. The operator's act is
    the recorded ``SUBJECTS_RELINKED`` event.

    The subject is resolved from an explicit ``subject_id`` (linked directly) or
    a ``subject_name`` run through the standard resolver, so
    identity stays canonical (no ad-hoc duplicate Subjects). Operator-scoped:
    the orphan is extracted, so the own-beliefs-only agent path cannot touch it.
    A belief that already has a subject is refused: changing one is
    :func:`particles.operations.subject_change.change_subject`.

    A name's live authority lookups run first, before any write; the resolver
    replays their answers. ``commit_under_lock`` is :func:`assert_belief`'s:
    the writes commit inside ``store``'s writer lock, which the lookups never
    hold, and the guards are read again under it (security review
    2026-10-31-1). Without it the caller owns the transaction.
    """
    from particles.ingest.subject_resolver import (
        RecordIdSubjectError,
        prefetch_subjects,
        resolve_subject,
    )
    from particles.operations.subject_relink import relink_subjects

    if (subject_id is None) == (subject_name is None):
        raise ValueError("Provide exactly one of subject_id or subject_name.")

    identity = get_config().mcp.write.asserter_identity
    event_actor = actor or identity
    target = await _load_assign_target(session, particle_id, identity)

    name: str | None = None
    answers = None
    if subject_id is not None:
        from particles.store.subject_store import get_subject

        if await get_subject(session, subject_id) is None:
            raise ValueError(f"Subject {subject_id!r} not found.")
    else:
        assert subject_name is not None
        if not subject_name.strip():
            raise ValueError("subject_name must be non-empty.")
        name = subject_name.strip()
        if is_record_id_name(name):
            # Refused before the writer lock; ``resolve_subject`` refuses it too.
            raise RecordIdSubjectError(name)
        answers = (
            await prefetch_subjects(
                session, [name], particle_content=target.content, kind=ResolutionKind.OPERATOR
            )
        ).answers

    async with _apply_phase(session, store, commit_under_lock):
        if commit_under_lock:
            # The guards again, under the lock: another writer may have
            # retired the belief or linked it since they were read.
            target = await _load_assign_target(session, particle_id, identity)
        if name is None:
            assert subject_id is not None
            linked = subject_id
            names: list[str] = []
        else:
            subject = await resolve_subject(
                session,
                name,
                asserted_by=event_actor,
                particle_content=target.content,
                answers=answers,
                kind=ResolutionKind.OPERATOR,
            )
            linked = subject.id
            names = [name]
        relinked = await relink_subjects(
            session, particle_id, [linked], actor=event_actor, names=names
        )
    return AgentWriteResult(
        asserted_particle_id=particle_id,
        verdict="SUBJECT_ASSIGNED",
        status=Status.ACTIVE.value,
        event_id=relinked.event_id,
        subject_id=linked,
    )


async def _load_assign_target(session: Any, particle_id: str, identity: str) -> Particle:
    """The orphan an assign-subject attaches to, or ``ValueError`` (the guards)."""
    target = await _load_mutable_target(session, particle_id, identity, operator=True)
    if target.subject_ids:
        raise ValueError(
            f"Particle {particle_id!r} already has a subject; assign-subject attaches a "
            "subject to a belief that has none."
        )
    return target


async def retract_belief(
    session: Any,
    *,
    store: str,
    particle_id: str,
    reason: str,
    operator: bool = False,
    actor: str | None = None,
    identity: str | None = None,
    project_key: str | None = None,
) -> None:
    """Retract a belief: ACTIVE → RETRACTED with reason ``EXPLICIT_RETRACTION``.

    By default own-beliefs-only; operator (HUMAN_REVIEW) particles are never
    agent-mutable (§6). ``operator=True`` retracts a belief the agent
    does **not** own (incl. an extracted belief) and records the event under
    ``actor``; the HUMAN_REVIEW and ACTIVE guards still apply, and the surface
    keeps the ``mcp.write.enabled_stores`` + bearer gate. The free-text ``reason``
    is recorded on the audit event. Does not commit — the caller owns the
    transaction. Raises ``ValueError`` on an empty reason or a guard violation.

    Args:
        identity: Overrides the server-bound principal used for the
            own-beliefs-only ownership check, so a surface that asserts under
            its own principal (the façade) can retract what it wrote.
        project_key: The binding of a project-bound agent surface; a target
            not in view for it is refused (see ``_load_mutable_target``).
    """
    from particles.store.particle_store import update_particle_status

    if not reason.strip():
        raise ValueError("particle_retract requires a non-empty reason.")
    identity = identity or get_config().mcp.write.asserter_identity
    event_actor = actor or identity
    await _load_mutable_target(
        session, particle_id, identity, operator=operator, project_key=project_key
    )
    await update_particle_status(
        session, particle_id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
    )
    await record_event(
        session,
        actor=event_actor,
        event_type=OperatorEventType.PARTICLE_RETRACTED,
        reason=reason,
        refs=[(EventRefKind.PARTICLE, particle_id)],
        payload={"store": store, "operator": operator},
    )


async def deposit_conversation_text(
    session: Any,
    *,
    text: str,
    tags: list[str] | None = None,
    identity: str | None = None,
    project_key: str | None = None,
) -> tuple[str, str]:
    """Deposit conversational material as a CONVERSATION corpus entry.

    The standalone cheap deposit (zero extraction) for material worth archiving
    that does not yet warrant a belief. Attributed to the server-bound asserter
    identity (both ``deposited_by`` and ``author_id``). Returns
    ``(corpus_entry_id, snapshot_id)``; does not commit — the caller owns the
    transaction.

    Args:
        identity: Overrides the server-bound principal stamped as
            ``deposited_by`` / ``author_id``, so a surface asserting under its
            own principal (the façade) attributes its deposits to it.

    Raises:
        ValueError: ``tags`` names a tag only the owner's harvesters write
            (``particles.corpus.harvest_marks``; security review 2026-10-24-2,
            P5), or the identity is a harvester's depositor id.
    """
    identity = identity or get_config().mcp.write.asserter_identity
    refusal = reserved_marks_refusal(reserved_marks(tags, identity))
    if refusal is not None:
        raise ValueError(refusal[0].upper() + refusal[1:])
    with agent_deposit():  # an agent principal's deposit
        return await _deposit_text_seam(
            session,
            text,
            deposited_by=identity,
            source_type=SourceType.CONVERSATION,
            tags=_scope_tags(tags, project_key),
            author_id=identity,
            own_entries_only=True,
        )


async def require_project_binding(session: Any, project_key: str | None) -> None:
    """Refuse a remote agent write that names no project on a rescoped store.

    The engine holds no project binding of its own: the agent HTTP routes take
    ``project_key`` from the request, sent by the project-bound MCP server that
    launched the agent. Every project guard runs only when a key is present, so
    a caller that left the field out skipped all of them (security review
    2026-10-24-2, P27). Once the store is rescoped, scope is live, and an agent
    route requires a key. Before that, no guard engages, and an omitted key
    changes nothing. In-process MCP servers call the operations directly and
    are unaffected: an unbound local server is unbound by its operator's launch.
    An empty or whitespace-only key names no project and is refused like an
    omitted one (security review 2026-10-25-1, Q54), and so is one of only
    invisible characters (security review 2026-10-26-1, E9).
    """
    if not names_a_project(project_key) and await lens_may_engage(session):
        raise ValueError(
            "This store is rescoped, so an agent write over HTTP must name the project "
            "it writes as (`project_key`). Launch the MCP server with "
            "`--project-observer cwd`, or make the change as an operator from the CLI "
            "."
        )


async def link_particles(
    session: Any,
    particle_a: str,
    particle_b: str,
    *,
    relation_type: str,
    confidence: float,
    project_key: str | None = None,
) -> ParticleRelation:
    """Write the operator's typed relation, refusing a project-bound link that changes a scope.

    The operator's ``links add`` (``MANUAL_CLI``). An MCP agent links through
    :func:`link_beliefs`, which adds the §6 guards and credits the agent.
    ``project_key`` is honoured for a client that still sends it on this route.

    A ``CO_EVIDENTIAL`` edge unions the two beliefs' groups in the observer-scope
    join, so a link between beliefs whose scopes differ moves each
    into the other's view: another project's belief into this one, this
    project's into another, or this project's into every project when the
    partner is global. Widening is the operator's act, so with
    ``project_key`` set (the binding of a project-bound surface) such a link is
    refused and left to ``particles links add``. Before the store is rescoped
    no lens engages and the link is written as before. Does not commit.
    """
    rtype = decode_known(RelationType, relation_type)
    if project_key is not None and rtype is RelationType.CO_EVIDENTIAL:
        a = await get_particle(session, particle_a)
        b = await get_particle(session, particle_b)
        if a is not None and b is not None:
            await _refuse_scope_change(session, a, b, project_key)
    return await create_relation(
        session, particle_a, particle_b, rtype, RelationCreatedBy.MANUAL_CLI, confidence=confidence
    )


async def _refuse_scope_change(session: Any, a: Particle, b: Particle, project_key: str) -> None:
    """Refuse a bound agent's ``CO_EVIDENTIAL`` link between differently-scoped beliefs."""
    if a.id == b.id or not await lens_may_engage(session):
        return
    scopes = await load_scopes(session, [a, b])
    if not same_scope(scopes[a.id], scopes[b.id]):
        raise ValueError(
            f"Refusing to link {a.id} ({describe_scope(scopes[a.id])}) with "
            f"{b.id} ({describe_scope(scopes[b.id])}): a CO_EVIDENTIAL link "
            "between beliefs with different observer scopes would change which "
            f"projects see them, and an agent bound to project {project_key!r} "
            "may not change a belief's scope. An operator can link them with "
            "`particles links add`."
        )


def _agent_relation_type(relation_type: str) -> RelationType:
    """Parse a relation kind an agent may write; only CO_EVIDENTIAL today."""
    try:
        rtype = decode_known(RelationType, relation_type)
    except ValueError as exc:
        raise ValueError(f"Unknown relation_type {relation_type!r}.") from exc
    if rtype is not RelationType.CO_EVIDENTIAL:
        raise ValueError(f"Only CO_EVIDENTIAL relations are agent-writable; got {relation_type!r}.")
    return rtype


async def link_beliefs(
    session: Any,
    particle_a: str,
    particle_b: str,
    *,
    relation_type: str = RelationType.CO_EVIDENTIAL.value,
    confidence: float = 1.0,
    project_key: str | None = None,
    identity: str | None = None,
) -> ParticleRelation:
    """An agent's link between two beliefs (MCP ``link_add``).

    A ``CO_EVIDENTIAL`` edge pools the pair in the top-k collapse and unions
    their observer scopes, so it changes how both beliefs rank and who sees
    them. Each endpoint therefore passes the §6 guards a supersede or retract
    target does (own-beliefs-only unless ``mcp.write.allow_cross_asserter``,
    never ``HUMAN_REVIEW``, ACTIVE, in view for ``project_key``), and a bound
    agent may not link beliefs whose scopes differ. The edge is recorded as
    ``AGENT_ASSERTED`` and its event credits the asserter identity. Does not
    commit.
    """
    rtype = _agent_relation_type(relation_type)
    identity = identity or get_config().mcp.write.asserter_identity
    if particle_a == particle_b:
        raise ValueError("Cannot create a relation between a particle and itself")
    a = await _load_mutable_target(session, particle_a, identity, project_key=project_key)
    b = await _load_mutable_target(session, particle_b, identity, project_key=project_key)
    if project_key is not None:
        await _refuse_scope_change(session, a, b, project_key)
    return await create_relation(
        session,
        a.id,
        b.id,
        rtype,
        RelationCreatedBy.AGENT_ASSERTED,
        confidence=confidence,
        actor=identity,
    )


async def unlink_beliefs(
    session: Any,
    particle_a: str,
    particle_b: str,
    *,
    relation_type: str = RelationType.CO_EVIDENTIAL.value,
    project_key: str | None = None,
    identity: str | None = None,
) -> bool:
    """An agent's withdrawal of a link (MCP ``link_remove``). Returns whether one was removed.

    Both endpoints pass the guards :func:`link_beliefs` applies, and the agent
    may withdraw only a link an agent wrote (``AGENT_ASSERTED``): an operator's
    link, a judged one, or an extractor's stays unless
    ``mcp.write.allow_cross_asserter``. The event credits the asserter
    identity. Does not commit.
    """
    rtype = _agent_relation_type(relation_type)
    identity = identity or get_config().mcp.write.asserter_identity
    for pid in dict.fromkeys((particle_a, particle_b)):
        await _load_mutable_target(session, pid, identity, project_key=project_key)
    existing = await get_relation(session, particle_a, particle_b, rtype)
    if existing is None:
        return False
    if (
        existing.created_by is not RelationCreatedBy.AGENT_ASSERTED
        and not get_config().mcp.write.allow_cross_asserter
    ):
        raise ValueError(
            f"The {rtype.value} link between {particle_a!r} and {particle_b!r} was "
            f"written by {existing.created_by.value}, not by an agent; withdrawing it "
            "requires mcp.write.allow_cross_asserter=true, or an operator's "
            "`particles links remove`."
        )
    return await delete_relation(session, particle_a, particle_b, rtype, actor=identity)


async def tag_belief(
    session: Any,
    *,
    particle_id: str,
    tags: list[str],
    project_key: str | None = None,
    identity: str | None = None,
) -> list[str]:
    """An agent's tag (MCP ``particle_tag``): the §6 guards, then the event under its identity.

    Tags select beliefs in tag-filtered reads, so tagging is a change to the
    belief and takes the guards a retract does. Returns the tags added. Does
    not commit.
    """
    identity = identity or get_config().mcp.write.asserter_identity
    await _load_mutable_target(session, particle_id, identity, project_key=project_key)
    return await add_particle_tags(session, particle_id, tags, actor=identity)


async def untag_belief(
    session: Any,
    *,
    particle_id: str,
    tags: list[str],
    project_key: str | None = None,
    identity: str | None = None,
) -> list[str]:
    """An agent's untag (MCP ``particle_untag``); guarded as :func:`tag_belief` is.

    Returns the tags removed. Does not commit.
    """
    identity = identity or get_config().mcp.write.asserter_identity
    await _load_mutable_target(session, particle_id, identity, project_key=project_key)
    return await remove_particle_tags(session, particle_id, tags, actor=identity)
