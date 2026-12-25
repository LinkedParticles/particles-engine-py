# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""§9.2 Extract operation and §6.6 conflict resolution ladder.

Extract derives particles from a corpus snapshot. It is asynchronous and re-runnable.

Conflict resolution ladder (normative, applied in order):
  1. ALEATORY check — if either conflicting particle has ALEATORY uncertainty, the
     trust check is skipped; the same-lineage update rung reads only the newer
     claim, so a settled report retires an earlier aleatory plan
  2. Source trust check; auto-resolves when |score_A - score_B| >= threshold
  3. Default → persist the losing candidate quarantined (PROVENANCE_STALE /
     CONFLICT_PENDING) and create an INCONSISTENCY particle
     referencing both persisted rows; queue for Review

The pure decision logic and INCONSISTENCY-particle constructor live in
:mod:`particles.core.conflict_resolution`; this module owns the DB-touching
half (trust-rank lookups, embedding probe, LLM contradiction-signal call,
status writes).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Any, Literal

import numpy as np
from opentelemetry import metrics, trace
from sqlalchemy.ext.asyncio import AsyncSession

import particles.store.taxonomy_store  # noqa: F401  # register taxonomy sink
import particles.store.wikidata_cache  # noqa: F401  # register wikidata label cache
from particles import db
from particles.config import get_config
from particles.core.conflict_resolution import (
    ConflictVerdict,
    RungInputs,
    SlotVerdict,
    UpdateOrderSource,
    decide_ladder,
    effective_single_trust_order,
    forces_inconsistent,
    needs_rung_inputs,
    update_order_source,
)
from particles.core.duplicate_key import normalize_content
from particles.core.generics import is_generic_claim
from particles.core.ladders import UpdatePair, update_ladder
from particles.core.observer_scope import (
    BeliefScope,
    PairPrecondition,
    retraction_carries,
    same_scope,
)
from particles.core.probe_verdict import prompt_hash
from particles.core.provenance import reobservation_ref
from particles.core.provisional import ResolutionArgs, ResolutionKind, resolution_args
from particles.core.rung_ladder import Availability, Ladder, RungStamp, UpdateVerdict
from particles.core.schema import (
    AssertionModality,
    Confidence,
    CorpusEntry,
    ExtractionStatus,
    ExtractorCalibration,
    ExtractorRef,
    Mutability,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    Snapshot,
    WarcRecordType,
    is_truth_apt,
)
from particles.core.stance import (
    STANCE_HOLDER_KEY,
    STANCE_MAGNITUDE_KEY,
    holder_from_properties,
    stance_holder,
)
from particles.core.status import Status, StatusReason, validate_transition
from particles.core.told import TOLD_RULE_KEY, is_told, told_properties
from particles.corpus.deposit import load_blob
from particles.corpus.deposit_role import agent_depositor
from particles.corpus.refusals import RefusalKey, clear_refusals, record_refusals
from particles.corpus.store import (
    claim_snapshot_for_extraction,
    get_entry,
    get_extraction_component_records,
    get_partial_read_state,
    get_snapshot_superseded_by,
    list_extraction_bases,
    release_extraction_claim,
    update_extraction_status,
)
from particles.db import store_of
from particles.egress import EgressRefused, current_policy
from particles.embeddings import cosine_similarity, get_embedding_model
from particles.extraction.append_delta import raw_offset_for
from particles.extraction.calibration import (
    TRANSFORM_ISOTONIC,
    describe_calibration,
    scaler_for_record,
    version_mismatch_reason,
)
from particles.extraction.components import ComponentRecord, ComponentTally, tally_components
from particles.extraction.convert import off_loop
from particles.extraction.day_marks import reduce_marks
from particles.extraction.general import (
    CandidateParticle,
    ExtractionResult,
    PageStat,
    ReplyTally,
    candidate_to_particle,
    general_component_table,
    source_text_flags,
    tally_replies,
)
from particles.extraction.registry import ExtractorPlugin, infer_domain, select_extractor
from particles.extraction.scope import (
    apply_source_exemption,
    is_scope_exempt_source,
)
from particles.extraction.subject_gate import (
    GATE_COMPONENT,
    gate_candidate_subjects,
    gate_digest,
    strip_record_id_subjects,
)
from particles.ingest.absence import memory_absence_holder, process_absence
from particles.ingest.append_base import (
    AUTO_BASE,
    earlier_all_complete,
    in_scope,
    plan_append,
    reduces_marks,
    waiting_on,
)
from particles.ingest.artifact_namespace import (
    artifact_namespace_for,
    qualified_contexts,
    work_repository_for,
)
from particles.ingest.authorities.registry import RecognizeContext
from particles.ingest.candidate_dedup import dedupe_exact_candidates
from particles.ingest.conflict_plan import (
    ConflictWritePlan,
    PlannedEvent,
    plan_conflict_writes,
    plan_retired_hold,
    plan_update_event,
    source_entry_id,
)
from particles.ingest.duplicate_suppression import (
    DuplicateIndex,
    RetractionIndex,
    build_duplicate_index,
    build_retired_value_index,
    build_retraction_index,
    is_pending_hold,
    retired_value_note,
    retraction_carried_note,
    suppression_note,
)
from particles.ingest.generation import cascade_superseded_generation, late_generation_note
from particles.ingest.ladder_shell import drive
from particles.ingest.narrative_merge import (
    _merge_label,
    collapse_narratives,
    narrative_labels,
)
from particles.ingest.observer_gate import DivergenceTally, ObserverGate, divergence_note
from particles.ingest.pair_selection import (
    CandidatePairs,
    PairReading,
    PairRole,
    PairSelection,
    ReadingTally,
    admits_update_first,
    apply_readings,
    plan_probes,
    plan_readings,
    plan_update_extras,
    plan_update_first,
    plan_update_probes,
    select_pairs,
    source_ref_entry_ids,
    write_order,
)
from particles.ingest.partial_read import (
    PartialKeep,
    chunking_change_note,
    decide_partial_keep,
    own_chunk_claims,
)
from particles.ingest.refusal_hold import current_refusal_pairings
from particles.ingest.restatement import (
    RESTATED_AS_KEY,
    RestatementCandidate,
    RestatementOutcome,
    UpdateGuard,
    match_restatements,
    restated_annotation,
    restatement_notes,
)
from particles.ingest.retirement_cap import admits_retirement, restored_to_hold
from particles.ingest.revision_pair import (
    generation_order,
    load_generation_claims,
    revision_from,
    revision_settled_note,
    settle_by_generation,
)
from particles.ingest.routing import Route, route_particle
from particles.ingest.routing import skips_conflict_resolution as _skips_conflict_resolution
from particles.ingest.second_reading import (
    ClaimContext,
    claim_context,
    in_flight_context,
    read_pair,
    reading_for,
    second_reading_prompt_hash,
    snapshot_claim_context,
    snapshot_text,
    source_line,
    source_name,
)
from particles.ingest.still_stated import (
    StillStatedOutcome,
    keep_still_stated,
    still_stated_notes,
)
from particles.ingest.structure_edges import plan_structure_edges
from particles.ingest.subject_resolver import (
    LiveAnswers,
    _persona_canonical,
    find_existing_qualified,
    find_existing_subject,
    load_speaker_key,
    prefetch_subjects,
    resolve_subjects,
)
from particles.ingest.told import (
    ToldContext,
    ToldReading,
    gather_told,
    read_candidate,
    record_readings,
    told_notes,
)
from particles.ingest.update_supersession import (
    SPEAKER_COMPONENT,
    SPEAKER_EXCLUDED_SOURCE_TYPES,
    SpeakerKey,
    SubjectIndex,
    attach_speaker,
    candidate_speaker_name,
    candidate_subject_names,
    is_extractor_asserted,
    latest_source_interval,
    own_assertion_order,
    particle_subject_ids,
    persona_names,
    speaker_forms,
    speaker_openers_digest,
    update_order,
)
from particles.llm import CompletionPool, LLMPurpose
from particles.llm.breaker import (
    PROBE_MAX_TOKENS,
    _llm_call,
    llm_circuit_open,
    record_unusable_reply,
)
from particles.llm.fencing import data_fence_instruction, fence, make_nonce
from particles.llm.registry import PurposeRefused, purpose_allowed, purpose_endpoint
from particles.store.candidate_cache import load_active_candidates
from particles.store.change_journal import (
    JOURNAL_RETENTION,
    changed_since,
    journal_installed,
    read_head,
    token_at,
)
from particles.store.event_store import record_event
from particles.store.extractor_store import get_calibration
from particles.store.observer_scope_join import lens_may_engage, load_scopes
from particles.store.particle_store import (
    append_provenance_ref,
    compute_context_fingerprint,
    get_active_particles_for_entry,
    get_active_particles_with_embeddings_by_ids,
    get_particles_by_ids,
    insert_particle,
    set_particle_property,
    set_supersedes_if_unset,
    update_particle_status,
)
from particles.store.relation_store import create_relation
from particles.store.subject_store import is_persona_source
from particles.store.trust_store import get_layered_trust_rank, resolve_trust_score
from particles.store.url_mention_store import build_deposited_url_map, record_url_mentions
from particles.url_canonical import harvest_urls

log = logging.getLogger(__name__)

# Hand-rolled telemetry (Phase 2). These use the OTel **API** directly
# (no-op until setup_observability installs a provider), so the Engine pipeline
# stays decoupled from the SDK. The spans localize where an extract's time goes —
# the embedding offload (the event-loop concern) gets its own child span.
_tracer = trace.get_tracer("particles.ingest")
_meter = metrics.get_meter("particles.ingest")
_embed_duration = _meter.create_histogram(
    "particles.embed.duration", unit="s", description="Embedding batch wall time"
)
_extracted_counter = _meter.create_counter(
    "particles.extracted", unit="1", description="Particles written by an extract pass"
)


# A particle paired with its embedding vector — the unit of the §6.6
# conflict-candidate set.
EmbeddingPair = tuple[Particle, "np.ndarray[Any, np.dtype[np.float32]]"]

# Default agent ID used when no asserted_by is provided
_DEFAULT_AGENT = "general-extractor"


@dataclass
class SnapshotOutcome:
    """How one snapshot's extraction went, for a caller that must disclose it.

    ``extract_snapshot`` returns the particles it wrote, and an empty list
    reads the same whether the source held no claims or the model never
    answered. The first-run audit tells those apart per file,
    so it passes one of these and reads it back.
    """

    failed_calls: int = 0
    """LLM calls that produced nothing usable; the snapshot was left PENDING.
    Nothing was written unless ``kept_calls`` says otherwise. Re-running the
    extraction retries it."""
    kept_calls: int = 0
    """…of the calls that did answer, those whose claims were written anyway:
    an APPEND_ONLY read keeps its leading run and the later chunks its retry
    will skip. The snapshot stays PENDING and its retry reads only
    the rest."""
    rebilled_calls: int = 0
    """…and the answered calls whose results were discarded, which the retry
    sends again and which are billed twice."""
    truncated_replies: int = 0
    """Replies cut at the output budget. Their leading claims were kept, and the
    claims after the cut were lost."""
    retried_replies: int = 0
    """Replies re-issued once at ``extraction.retry_max_tokens``."""
    refused_calls: int = 0
    """…of the failed calls, those the model declined."""
    refusal_category: str | None = None
    """The provider's category for the first declined call, when it reports one."""
    refusal_recorded: bool = False
    """Every call of the pass was refused, so the refusal was recorded and the
    bulk paths hold the snapshot until the model, the content or the retry
    window changes."""
    conflicts_read: int = 0
    """Probe-confirmed contradictions read a second time before the write loop."""
    conflicts_cleared: int = 0
    """…of those, the pairs the reading did not confirm: no record, retirement
    or edge was written on them."""
    conflict_unread: int = 0
    """…of those, the pairs whose reading failed. A pair from the snapshot's own
    entry kept the probe's signal; a cross-entry one lost it."""
    revision_settled: int = 0
    """Confirmed contradictions between this snapshot and an earlier generation
    of its own MUTABLE entry, settled by the generation rather than quarantined:
    the new claim was written ACTIVE and the cascade retired the
    old one, with no INCONSISTENCY record."""
    restated: int = 0
    """Candidates that restated an earlier generation's claim of their own
    MUTABLE entry and were folded into it rather than minted."""
    restatement_lineage: int = 0
    """Earlier claims a reworded candidate retired by update, with the new
    claim's ``supersedes`` naming them."""
    restatement_shadow: int = 0
    """Judged restatements that would have carried had the judge been admitted."""
    restatement_unasked: int = 0
    """Restatement pairs over ``generation.restatement.max_judged``, not asked."""
    still_stated_asked: int = 0
    """Earlier claims the cascade would retire that were looked for in the new
    text."""
    still_stated_reasked: int = 0
    """…of those, claims an earlier generation was already kept for."""
    still_stated_shadow: int = 0
    """Claims the new text still states that would have been kept, the rung in shadow."""
    still_stated_kept: int = 0
    """Claims kept because the new text still states them."""
    still_stated_no_anchor: int = 0
    """Asked claims naming nothing literal enough to look for."""
    still_stated_not_found: int = 0
    """Asked claims whose anchors or words the new text does not hold together."""
    still_stated_not_asked: int = 0
    """Claims not asked: a candidate was near, a reading spoke against them,
    or they have no embedding."""
    append_fallback: int = 0
    """1 when an APPEND_ONLY snapshot the delta read covers was read whole
    instead; ``append_fallback_reason`` says why."""
    append_fallback_reason: str | None = None
    """Why the delta was not used, as the quality note names it."""
    append_marks_reduced: int = 0
    """1 when the delta's base was found only by comparing day-mark-reduced text:
    the first marked snapshot of a transcript extracted unmarked."""
    skipped: Literal["superseded", "no archive", "waiting"] | None = None
    """Why the snapshot was never claimed, when it was not: a newer generation
    superseded it (nothing is owed), it has no stored blob (it
    stays PENDING), or an earlier snapshot of its entry holds a partial whole
    read (``waiting_on`` names it; it stays PENDING). ``None``
    when extraction ran."""
    waiting_on: str | None = None
    """The earlier snapshot holding the whole-read marker, when ``skipped`` is
    ``waiting``."""
    waiting_on_failed: bool = False
    """…and that snapshot is FAILED (its blob is missing): only restoring the
    blob or `particles reindex <entry>` releases the wait."""
    waiting_on_memory_file: bool = False
    """The snapshot is a memory-file ``ABSENT`` record waiting on ``waiting_on``,
    an unextracted memory file of its project, rather than on a partial whole
    read."""
    absence_retired: list[str] | None = None
    """Set when the snapshot was an ``ABSENT`` record: the ids
    its processing retired, with no model call. ``None`` for every other
    record."""

    @property
    def extracted(self) -> Literal["full", "partial", "none"]:
        """``none`` when nothing was written, ``partial`` when part of the read was.

        Part of the read is a reply cut short, or a partly failed read that
        kept what it answered.
        """
        if self.failed_calls:
            return "partial" if self.kept_calls else "none"
        return "partial" if self.truncated_replies else "full"


def _current_extraction_provider_model() -> str:
    """``"<provider>:<model>"`` the extraction purpose resolves to right now."""
    sel = get_config().llm.for_purpose("extraction")
    return f"{sel.provider}:{sel.model}"


def refusal_only(reply_tally: ReplyTally, failed_calls: int) -> bool:
    """Every call of the pass was refused: no call answered, none failed otherwise (§3)."""
    return failed_calls > 0 and reply_tally.refused == failed_calls and reply_tally.answered == 0


async def extract_snapshot(
    session: AsyncSession,
    entry_id: str,
    snapshot_id: str,
    extractor: ExtractorPlugin | None = None,
    agent_id: str = _DEFAULT_AGENT,
    page_stats_out: list[PageStat] | None = None,
    supersede_ids: frozenset[str] = frozenset(),
    carry_forward_ids_out: list[str] | None = None,
    suppressed_ids_out: list[str] | None = None,
    completion_pool: CompletionPool | None = None,
    skip_if_superseded: bool = False,
    divergences_out: DivergenceTally | None = None,
    outcome_out: SnapshotOutcome | None = None,
    append_base: str | None = AUTO_BASE,
    ignore_partial: bool = False,
    provider_model: str | None = None,
    fail_closed_probes: bool = False,
    before_apply: Callable[[], Awaitable[None]] | None = None,
    content_override: bytes | None = None,
) -> list[Particle]:
    """Run extraction for a single corpus snapshot.

    Returns the list of Particle objects written to the store (ACTIVE or INCONSISTENCY).
    Extractor is selected from the plugin registry by source_type.
    If page_stats_out is provided, page-level stats from PDF extraction are appended to it.
    If carry_forward_ids_out is provided, it is extended with the IDs of
    existing ACTIVE particles that the extractor's chunk-hash carry-forward
    matched; reindex callers should exclude these from supersession.
    If suppressed_ids_out is provided, it is extended with the ID of the
    existing ACTIVE particle each suppressed duplicate candidate was folded into,
    one entry per suppressed candidate, so ``len()`` is the suppression count.
    Like carry-forward, these particles must be excluded from supersession.
    If divergences_out is provided, it is incremented by the pairs
    the observer precondition declined and by how many of them this pass joined
    with a ``CONTRADICTS`` relation — the count the quality note carries.
    If outcome_out is provided, it is filled with how the pass went: LLM calls
    that failed (the snapshot is left PENDING and nothing is written) and
    replies cut at the output budget (some claims were lost).
    ``completion_pool`` is the latency-tolerance assertion, threaded
    as a parameter and never sniffed: only the consolidation extract pass
    passes one, and pool-aware extractors then merge their LLM requests into
    the pooled half-price batch. Interactive callers leave it ``None`` and get
    today's sequential calls unchanged.
    ``skip_if_superseded`` is passed ``True`` by the bulk paths: a
    snapshot collapsed since the caller listed its work — by this process or
    another — is skipped with no claim and no LLM call. The default ``False``
    is the explicit ``extract <entry> --snapshot-id`` contract: naming a
    generation extracts it, and the claim un-collapses it.
    ``append_base`` decides what an APPEND_ONLY snapshot read by the
    general extractor is read as a delta from: ``"auto"`` (the default) finds
    the latest earlier COMPLETE snapshot, a snapshot id names it, and ``None``
    reads the snapshot whole with no base. Only the reindex replay passes
    anything but the default.
    A partly failed APPEND_ONLY read keeps what it answered and leaves the
    snapshot PENDING only under the default ``append_base``.
    ``ignore_partial`` is a reindex's: it plans as if the snapshot held no
    partial read of its own, skips the whole-read wait, and keeps nothing
    from a failed read, since the reindex is about to retire those claims.
    ``provider_model`` names the pairing that produced the candidates when it
    is not the configured ``extraction`` purpose's, which selects the
    calibration. ``fail_closed_probes`` makes an unverifiable
    contradiction probe on a candidate's primary pair quarantine instead of
    read as no contradiction, the rule, for a caller that cannot
    serve the ``semantic_lint`` purpose. No caller passes either today: both
    were added for agent-side extraction (deprecated) and are kept
    as generic pipeline options.
    ``before_apply`` is awaited once the extractor's read has
    returned, before the pass reads the store again or writes anything, and
    before an ABSENT record is processed. A caller running several snapshots'
    reads at once passes it to wait for its turn at the store, so each
    reconcile-and-write pass runs alone and sees the writes of the passes
    before it. The turn is the caller's to release, after its own commit. The
    first-run audit is the one caller; ``None`` changes nothing.
    ``content_override`` is the text a re-read reads in place of
    the stored blob: the newest marked rendering of the same transcript, cut
    where this snapshot ends. Its day-mark-reduced text must equal the stored
    blob's, and every offset written to the snapshot is converted back to the
    blob's own bytes, so a later ordinary read finds it where it expects.
    Only ``memory redate --reread`` passes it.

    Span-wrapped: the work runs under an ``extract.snapshot`` span so a
    request's time localizes across the embed / LLM / DB child spans, and the
    written-particle count feeds the ``particles.extracted`` throughput metric.
    """
    # The exception's type alone, never its message (security review
    # 2026-10-26-1, R7).
    with _tracer.start_as_current_span(
        "extract.snapshot", record_exception=False, set_status_on_exception=False
    ) as span:
        span.set_attribute("particles.entry_id", entry_id)
        span.set_attribute("particles.snapshot_id", snapshot_id)
        try:
            written = await _extract_snapshot_impl(
                session,
                entry_id,
                snapshot_id,
                extractor=extractor,
                agent_id=agent_id,
                page_stats_out=page_stats_out,
                supersede_ids=supersede_ids,
                carry_forward_ids_out=carry_forward_ids_out,
                suppressed_ids_out=suppressed_ids_out,
                completion_pool=completion_pool,
                skip_if_superseded=skip_if_superseded,
                divergences_out=divergences_out,
                outcome_out=outcome_out,
                append_base=append_base,
                ignore_partial=ignore_partial,
                provider_model=provider_model,
                fail_closed_probes=fail_closed_probes,
                before_apply=before_apply,
                content_override=content_override,
            )
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(trace.Status(trace.StatusCode.ERROR))
            raise
        span.set_attribute("particles.extracted_count", len(written))
        _extracted_counter.add(len(written))
        await _link_restated(session, written)
        return written


async def _link_restated(session: AsyncSession, written: Sequence[Particle]) -> None:
    """Link this snapshot's new claims to what other sources state.

    Runs after the snapshot's writes are committed and the writer lock is
    free: the judge is asked outside the lock and the links are written in a
    transaction of their own. A failure here costs a link, never the claims:
    it is logged and the extraction returns as it would have.
    """
    if get_config().links_suggest.cross_source.admitted == "none":
        return
    ids = frozenset(p.id for p in written if p.status is Status.ACTIVE)
    if not ids:
        return
    # Deferred import: the ingest↔operations cycle-break seam, as
    # ``version_guard`` above (AGENTS.md § Deferred imports, case 1).
    from particles.operations.restated_links import link_restated_claims

    try:
        report = await link_restated_claims(session, scope_ids=ids, actor="extract")
    except Exception as exc:
        await session.rollback()
        log.warning("Restated links skipped for this snapshot: %s", type(exc).__name__)
        return
    if report.linked:
        log.info("Linked %d new claim(s) to what other sources state", len(report.linked))


async def _extract_snapshot_impl(
    session: AsyncSession,
    entry_id: str,
    snapshot_id: str,
    extractor: ExtractorPlugin | None = None,
    agent_id: str = _DEFAULT_AGENT,
    page_stats_out: list[PageStat] | None = None,
    supersede_ids: frozenset[str] = frozenset(),
    carry_forward_ids_out: list[str] | None = None,
    suppressed_ids_out: list[str] | None = None,
    completion_pool: CompletionPool | None = None,
    skip_if_superseded: bool = False,
    divergences_out: DivergenceTally | None = None,
    outcome_out: SnapshotOutcome | None = None,
    append_base: str | None = AUTO_BASE,
    ignore_partial: bool = False,
    provider_model: str | None = None,
    fail_closed_probes: bool = False,
    before_apply: Callable[[], Awaitable[None]] | None = None,
    content_override: bytes | None = None,
) -> list[Particle]:
    """Body of :func:`extract_snapshot` (span-wrapped by the public function)."""
    # refuse to extract into a store with mismatched-schema
    # particles. The §6.6 conflict resolver would otherwise compare new
    # ACTIVE particles against legacy particles and emit nonsense.
    from particles.operations.version_guard import assert_store_schema_current

    await assert_store_schema_current(session)

    entry = await get_entry(session, entry_id)
    if entry is None:
        raise ValueError(f"Corpus entry {entry_id} not found")

    # an ABSENT record is never read as content. It is
    # dispatched to absence processing before the extractor is chosen, since
    # it makes no extraction call and so is not gated by the egress posture.
    absent = next(
        (
            s
            for s in entry.snapshots
            if s.snapshot_id == snapshot_id and s.warc_record_type is WarcRecordType.ABSENT
        ),
        None,
    )
    if absent is not None:
        if skip_if_superseded and await get_snapshot_superseded_by(session, snapshot_id):
            if outcome_out is not None:
                outcome_out.skipped = "superseded"
            return []
        if absent.extraction_status is ExtractionStatus.COMPLETE:
            if outcome_out is not None:
                outcome_out.absence_retired = []
            return []
        sibling = await memory_absence_holder(session, entry, absent.captured_at)
        if sibling is not None:
            log.info(
                "Absence %s: waiting on %s, an unextracted memory file of the same project "
                "(%s), which may restate what the deleted file said",
                snapshot_id[:8],
                sibling.snapshot_id[:8],
                "FAILED" if sibling.failed else "pending",
            )
            if outcome_out is not None:
                outcome_out.skipped = "waiting"
                outcome_out.waiting_on = sibling.snapshot_id
                outcome_out.waiting_on_failed = sibling.failed
                outcome_out.waiting_on_memory_file = True
            return []
        if before_apply is not None:
            await before_apply()
        retired = await process_absence(session, entry_id=entry_id, snapshot_id=snapshot_id)
        if outcome_out is not None:
            outcome_out.absence_retired = retired
        return []

    # Select extractor by registry priority — the routing every
    # other consumer reads back through select_extractor.
    if extractor is None:
        # a routed extraction under a posture that refuses the
        # extraction endpoint claims nothing, so the snapshot stays PENDING with
        # its attempt count unchanged. A caller-supplied extractor (an agent's
        # submitted candidates) makes no extraction call and is not gated.
        if not purpose_allowed("extraction"):
            host, port, _ = purpose_endpoint("extraction")
            raise PurposeRefused("extraction", host, port, current_policy().posture)
        extractor = select_extractor(entry.source_type)

    snapshot = next((s for s in entry.snapshots if s.snapshot_id == snapshot_id), None)
    if snapshot is None:
        raise ValueError(f"Snapshot {snapshot_id} not found in entry {entry_id}")

    if snapshot.archive_path is None:
        log.warning("Snapshot %s has no archive_path; skipping extraction", snapshot_id)
        if outcome_out is not None:
            outcome_out.skipped = "no archive"
        return []

    # a bulk caller's work list can predate a collapse (another
    # runner, or this one's own pass). Checked before the claim, because the
    # claim un-collapses — which is right for an operator naming a generation
    # and wrong for a loop that merely had it on a stale list.
    if skip_if_superseded:
        superseded_by = await get_snapshot_superseded_by(session, snapshot_id)
        if superseded_by is not None:
            log.info(
                "Snapshot %s: superseded by %s; skipping extraction",
                snapshot_id[:8],
                superseded_by[:8],
            )
            if outcome_out is not None:
                outcome_out.skipped = "superseded"
            return []

    # whether a partly failed read of this snapshot may keep what it
    # answered, and the whole-read wait. Both are read before the claim: the
    # claim counts an attempt, and a waiting snapshot is not tried at all.
    partial_policy: _PartialPolicy | None = None
    if (
        append_base == AUTO_BASE
        and not ignore_partial
        and in_scope(entry, extractor)
        and get_config().extraction.append_only_delta
    ):
        rows = await list_extraction_bases(session, entry_id)
        holder = waiting_on(rows, snapshot_id)
        if holder is not None:
            log.info(
                "Snapshot %s: waiting on %s, an earlier snapshot of the entry holding a "
                "partial whole read (%s, %d attempt(s)); `particles reindex %s` releases it",
                snapshot_id[:8],
                holder.snapshot_id[:8],
                holder.extraction_status.value,
                holder.extraction_attempts,
                entry_id[:8],
            )
            if outcome_out is not None:
                outcome_out.skipped = "waiting"
                outcome_out.waiting_on = holder.snapshot_id
                outcome_out.waiting_on_failed = holder.extraction_status is ExtractionStatus.FAILED
            return []
        state = await get_partial_read_state(session, snapshot_id)
        partial_policy = _PartialPolicy(
            holds_partial=state is not None and state.holds_partial,
            marker=state is not None and state.resume_whole,
            earlier_complete=earlier_all_complete(rows, snapshot_id),
        )

    # Claim the snapshot by committing IN_PROGRESS BEFORE the long LLM
    # call below. Without this commit, the SQLite WAL-WRITE lock is held
    # for the entire extraction (minutes), and a parallel ``particles
    # deposit`` (or any other writer) hits its busy_timeout and fails
    # with ``database is locked``. Committing here also makes the
    # IN_PROGRESS state visible to other ``--all-pending`` runners so
    # they skip this snapshot (the filter at the top of the CLI query is
    # ``extraction_status == PENDING``).
    #
    # The claim helper stamps ``extraction_started_at`` (0.42.2) so the
    # stale-IN_PROGRESS reset in ``extract --all-pending`` can detect
    # rows stranded by a SIGKILL whose try/except cleanup didn't run.
    from datetime import UTC, datetime

    # Snapshot the context fingerprint once before extraction begins.
    # Every candidate produced in this run shares this fingerprint — they were
    # all asserted "in the same context". Carry-forward particles keep their
    # original fingerprint (handled below by leaving theirs in place). Read
    # before the claim so the claim's commit ends this read too: the session
    # enters the extractor holding no connection, which is what lets a pooled
    # extraction wait on its batch without pinning one.
    run_fingerprint = await compute_context_fingerprint(session)

    # Under the writer lock, like every other write here: a caller
    # running several snapshots at once claims while another's write pass
    # holds the store, and the lock queues the claim instead of leaving it to
    # race ``busy_timeout``.
    async with db.write_lock(store_of(session)):
        await claim_snapshot_for_extraction(session, snapshot_id, started_at=datetime.now(UTC))
        await session.commit()

    # On Ctrl+C, programming error, a DB error, or any other failure after the
    # claim, release it so the next run picks the snapshot up. Without this, a
    # failure leaves the snapshot stranded IN_PROGRESS, invisible to every
    # PENDING-filtered scan until the stale-claim reset reclaims it. Covering
    # only the LLM call was not enough: a failure in the §6.6 precompute or the
    # write phase stranded it too (the 2026-09-27 pool timeouts did exactly
    # that to six snapshots).
    try:
        return await _extract_claimed(
            session,
            entry,
            snapshot,
            extractor,
            run_fingerprint=run_fingerprint,
            agent_id=agent_id,
            page_stats_out=page_stats_out,
            supersede_ids=supersede_ids,
            carry_forward_ids_out=carry_forward_ids_out,
            suppressed_ids_out=suppressed_ids_out,
            completion_pool=completion_pool,
            divergences_out=divergences_out,
            outcome_out=outcome_out,
            append_base=append_base,
            ignore_partial=ignore_partial,
            partial_policy=partial_policy,
            provider_model=provider_model,
            fail_closed_probes=fail_closed_probes,
            before_apply=before_apply,
            content_override=content_override,
        )
    except BaseException:
        await _release_claim(session, snapshot_id)
        raise


@dataclass(frozen=True)
class _PartialPolicy:
    """What the pipeline knew about a partial read before claiming the snapshot.

    Present only when a partly failed read may keep what it answered: an
    APPEND_ONLY entry read by the general extractor, the default base, no
    reindex. ``holds_partial`` says the snapshot already holds an earlier
    attempt's claims (an offset not yet COMPLETE, or the marker), which turns
    on the own-claim carry-forward (§9) and the component-record merge (§10).
    """

    holds_partial: bool
    marker: bool
    earlier_complete: bool


async def _release_claim(session: AsyncSession, snapshot_id: str) -> None:
    """Hand a failed extraction's IN_PROGRESS claim back as PENDING, best effort.

    ``session`` is rolled back first, as every caller does next anyway: a
    half-written transaction would otherwise hold SQLite's write lock against
    the reset below. The reset runs on a fresh session because ``session`` may
    be unusable after a cancelled await or a connection error, and it is
    conditional (``release_extraction_claim``), so a snapshot that already
    reached PENDING, COMPLETE or FAILED is left as it is. BaseException
    callers cover both KeyboardInterrupt and asyncio's CancelledError. The
    fresh session is bound to ``session``'s engine, so the claim is released
    in the store it was taken in, never the default store (security review
    2026-10-25-2, R12).
    """
    try:
        await session.rollback()
    except Exception as exc:  # noqa: BLE001 — best effort; the reset below is what matters
        log.debug("Snapshot %s: rollback before releasing the claim failed: %s", snapshot_id, exc)
    try:
        async with AsyncSession(session.bind, expire_on_commit=False) as cleanup_session:
            released = await release_extraction_claim(cleanup_session, snapshot_id)
            await cleanup_session.commit()
        if released:
            log.warning(
                "Snapshot %s: extraction interrupted; reset IN_PROGRESS → PENDING",
                snapshot_id,
            )
    except Exception as cleanup_exc:
        # Best-effort. If the cleanup itself fails (DB gone, disk full), the
        # stale-IN_PROGRESS reset at the next bulk run is the safety net.
        log.warning(
            "Snapshot %s: cleanup after interrupted extraction failed: %s",
            snapshot_id,
            cleanup_exc,
        )


@dataclass(frozen=True)
class _Reading:
    """What the read phase hands the rest of the pass.

    ``result`` is the extractor's result with this pass's quality notes on it
    and, for a partial APPEND_ONLY read, only the candidates it keeps.
    ``stored_offset`` maps an offset in ``content`` back to the stored blob's
    bytes. ``keep`` is set when a partial read is kept and the
    snapshot stays PENDING. ``component_tally`` carries on
    recording the components the rest of the pass exercises.
    """

    result: ExtractionResult
    content: bytes
    stored_offset: Callable[[int], int]
    keep: PartialKeep | None
    component_tally: ComponentTally


async def _read_snapshot(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot: Snapshot,
    extractor: ExtractorPlugin,
    *,
    run_fingerprint: str,
    page_stats_out: list[PageStat] | None,
    supersede_ids: frozenset[str],
    carry_forward_ids_out: list[str] | None,
    completion_pool: CompletionPool | None,
    outcome_out: SnapshotOutcome | None,
    append_base: str | None,
    ignore_partial: bool,
    partial_policy: _PartialPolicy | None,
    before_apply: Callable[[], Awaitable[None]] | None,
    content_override: bytes | None,
) -> _Reading | None:
    """Load the snapshot, run the extractor, and settle a failed pass.

    The first stage of :func:`_extract_claimed`. ``None`` means the pass had a
    transient failure and kept nothing: the snapshot is back to PENDING,
    committed, and nothing is written.
    """
    entry_id = entry.entry_id
    snapshot_id = snapshot.snapshot_id
    try:
        content = load_blob(snapshot.content_hash)
    except FileNotFoundError:
        await update_extraction_status(session, snapshot_id, ExtractionStatus.FAILED)
        await session.commit()
        raise
    # a re-read reads the newest marked rendering in place of an
    # unmarked blob; offsets go back to the blob's own bytes when written.
    stored_offset: Callable[[int], int] = int
    if content_override is not None:
        rendering = reduce_marks(content_override)
        if rendering.text != reduce_marks(content).text:
            raise ValueError(
                f"snapshot {snapshot_id[:8]}…: the rendering read in its place is not the "
                "same text with day marks"
            )
        content = content_override
        stored_offset = rendering.to_reduced

    # an APPEND_ONLY snapshot is read as a delta from the last
    # snapshot the store extracted. The base, its raw offset and the raw-byte
    # check are decided here, before the extractor runs; the extractor gets the
    # raw prefix and checks it again after decoding. The read transaction ends
    # before the extractor call, as the claim's commit ended the one before it.
    append_plan = await plan_append(
        session,
        entry,
        snapshot,
        extractor,
        content,
        append_base=append_base,
        ignore_own_partial=ignore_partial,
    )
    delta_kwargs: dict[str, Any] = {}
    if append_plan is not None and append_plan.prefix is not None:
        delta_kwargs["append_prefix"] = append_plan.prefix
    # never silent, as a fallback is not.
    if append_plan is not None and append_plan.marks_reduced and outcome_out is not None:
        outcome_out.append_marks_reduced += 1
    # the retry of a snapshot holding a partial read skips the
    # chunks its own claims carry, whatever extractor version wrote them, and
    # says so when a chunking knob changed since, which no match can absorb.
    chunking_note: str | None = None
    if partial_policy is not None and partial_policy.holds_partial:
        own = own_chunk_claims(
            await get_active_particles_for_entry(session, entry_id),
            entry_id=entry_id,
            snapshot_id=snapshot_id,
            exclude_ids=supersede_ids,
        )
        if own:
            delta_kwargs["resume_carried"] = own
        stored_own = (await get_extraction_component_records(session, [snapshot_id])).get(
            snapshot_id
        )
        chunking_note = chunking_change_note(
            stored_own, general_component_table().digests, marker=partial_policy.marker
        )
    await session.commit()

    # the components the extraction exercises are recorded on this
    # tally, and stored with the COMPLETE status below.
    with tally_replies() as reply_tally, tally_components() as component_tally:
        result = await extractor.extract(
            snapshot,
            content,
            session=session,
            corpus_entry_id=entry_id,
            source_type=entry.source_type,
            # pass the entry URL so the GitHub repo
            # extractor resolves owner/repo/path without reading the store.
            entry_uri_r=entry.uri_r,
            # the entry's depositor is the actor a migration
            # extractor attributes each imported record to (the ``importer``
            # ContributorRef). Every other extractor ignores the kwarg.
            deposited_by=entry.deposited_by,
            # pool-aware extractors merge their LLM requests into
            # the caller's pooled batch; everyone else ignores the kwarg.
            completion_pool=completion_pool,
            # Reindex marks these particles for replacement; the chunk-hash
            # carry-forward must not count them as cache hits, or
            # a same-version scope like ``reindex --provider-model`` (ADR
            # 0229) never reaches the LLM it exists to re-run.
            supersede_ids=supersede_ids,
            **delta_kwargs,
        )

    # the read is done, and everything below reads the store again or
    # writes it. A caller reading several snapshots at once waits here for its
    # turn. The commit ends any read transaction the extractor opened (the
    # carry-forward lookup) before the passes ahead of this one wrote, so the
    # reads below see their writes; it has nothing to write.
    if before_apply is not None:
        await before_apply()
        await session.commit()

    # a delta that could not be used is never silent. The reason
    # is the pipeline's (no base, the raw prefix, another extractor, the knob)
    # or the extractor's (the decoded prefix, a binary source).
    fallback = (append_plan.fallback if append_plan is not None else None) or (
        result.append_fallback
    )
    if fallback is not None:
        note = f"append-only delta not used, the snapshot was read whole: {fallback}"
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
        if outcome_out is not None:
            outcome_out.append_fallback += 1
            outcome_out.append_fallback_reason = fallback

    if append_plan is not None and append_plan.marks_reduced:
        result.quality_notes.append(
            "append-only delta: the base was found by comparing the texts "
            "with their day marks reduced; only the new turns were read"
        )
    if chunking_note is not None:
        result.quality_notes.append(chunking_note)
        log.warning("Snapshot %s: %s", snapshot_id, chunking_note)

    # Stamp the run fingerprint on every newly-emitted candidate. Carry-forward
    # candidates are short-circuited by the extractor in this same call,
    # so any candidate the extractor returns here is a fresh
    # extraction belonging to this run.
    for candidate in result.candidates:
        candidate.context_fingerprint = run_fingerprint

    if page_stats_out is not None:
        page_stats_out.extend(result.page_stats)
    if carry_forward_ids_out is not None:
        carry_forward_ids_out.extend(result.carry_forward_ids)

    # API errors are transient (rate limit, billing, server 5xx, network) —
    # the snapshot's *content* is fine, so keep it PENDING so the next
    # `extract --all-pending` retries once the API issue is resolved. Marking
    # FAILED here would hide the snapshot from --all-pending and require the
    # user to know about `reindex`.
    #
    # Detection is structural (``transient_error_count``), never a string-match
    # on the notes: the chunked/PDF paths prefix the "API error: …" note with
    # chunk/page labels, which silently defeated the old ``startswith`` check
    # and stamped fully-failed multi-call extractions COMPLETE with zero
    # particles (F4.1). Any transient failure — even a partial one where some
    # chunks succeeded — resets the whole snapshot: the partial candidates are
    # discarded here (before the insert loop), so no claim is silently lost.
    # That has a price. Carry-forward skips a chunk only when an
    # ACTIVE particle carries its hash, and nothing from this pass is written,
    # so the retry sends every answered call again and pays for it twice. The
    # count is reported (``rebilled_calls``) rather than hidden.
    #
    # narrows that for an APPEND_ONLY read: it keeps its leading run,
    # and the later chunks its retry is shown to skip, and stays PENDING with
    # the place its next read starts (an exact offset, or the whole-read
    # marker). ``decide_partial_keep`` says what, or ``None`` for the reset.
    keep: PartialKeep | None = None
    if result.transient_error_count and partial_policy is not None:
        is_markdown, mark_tools = source_text_flags(entry.source_type)
        extraction_cfg = get_config().extraction
        # Off the loop: it converts the document again to place the stop point.
        keep = await off_loop(
            partial(
                decide_partial_keep,
                result.chunk_outcomes,
                delta=result.append_delta,
                content=content,
                is_markdown=is_markdown,
                mark_tools=mark_tools,
                earlier_all_complete=partial_policy.earlier_complete,
                chunk_chars=extraction_cfg.append_chunk_chars,
                context_chars=extraction_cfg.append_context_chars,
                dated=reduces_marks(entry),
            )
        )
    if outcome_out is not None:
        outcome_out.failed_calls = result.transient_error_count
        outcome_out.rebilled_calls = result.answered_calls if result.transient_error_count else 0
        if keep is not None:
            outcome_out.kept_calls = keep.kept_calls
            outcome_out.rebilled_calls = keep.resent_calls
        outcome_out.truncated_replies = reply_tally.truncated
        outcome_out.retried_replies = reply_tally.retried
        outcome_out.refused_calls = reply_tally.refused
        if reply_tally.refusals:
            outcome_out.refusal_category = reply_tally.refusals[0].category
    if keep is not None:
        discarded = sum(1 for c in result.candidates if c.chunk_hash not in keep.kept_hashes)
        result.candidates = [c for c in result.candidates if c.chunk_hash in keep.kept_hashes]
        resume = (
            "its retry reads it whole again and the entry's later snapshots wait"
            if keep.marker
            else f"its retry resumes at byte {keep.offset}"
        )
        log.warning(
            "Snapshot %s: %d extraction call(s) produced nothing usable; keeping %d answered "
            "call(s) (%d after the first failure) and leaving the snapshot PENDING: %s. "
            "%d candidate(s) from %d other answered call(s) are discarded, and the retry "
            "sends those calls again",
            snapshot_id,
            result.transient_error_count,
            keep.kept_calls,
            keep.later_calls,
            resume,
            discarded,
            keep.resent_calls,
        )
    elif result.transient_error_count:
        await update_extraction_status(session, snapshot_id, ExtractionStatus.PENDING)
        # a pass whose every call was refused is recorded, so the
        # bulk paths stop re-sending it. Never for an APPEND_ONLY entry, whose
        # snapshots are read oldest first as deltas.
        if (
            refusal_only(reply_tally, result.transient_error_count)
            and entry.mutability is not Mutability.APPEND_ONLY
        ):
            await record_refusals(
                session,
                content_hash=snapshot.content_hash,
                snapshot_id=snapshot_id,
                entry_id=entry_id,
                keys=[
                    RefusalKey(r.purpose, r.provider_model, r.category)
                    for r in reply_tally.refusals
                ],
            )
            if outcome_out is not None:
                outcome_out.refusal_recorded = True
        # Commit the PENDING reset eagerly so concurrent writers see the
        # released-back state. Same rationale as the IN_PROGRESS commit
        # above — paired writes that must be visible without holding the
        # WAL-WRITE lock through the rest of the function.
        await session.commit()
        # One statement of what happened to the whole pass. A reply cut at the
        # budget logged the claims it kept; those are among the discarded ones
        # here, so say so rather than leave "kept" standing beside "discarded".
        kept_from_cut = (
            f", including those kept from {reply_tally.truncated} reply(ies) cut at the "
            "output budget"
            if reply_tally.truncated
            else ""
        )
        log.warning(
            "Snapshot %s: %d extraction call(s) produced nothing usable; resetting to "
            "PENDING for retry. Nothing from this pass is written: %d candidate(s) from "
            "its other replies are discarded%s, and the retry sends its %d answered "
            "call(s) again",
            snapshot_id,
            result.transient_error_count,
            len(result.candidates),
            kept_from_cut,
            result.answered_calls,
        )
        return None

    return _Reading(
        result=result,
        content=content,
        stored_offset=stored_offset,
        keep=keep,
        component_tally=component_tally,
    )


async def _prepare_candidates(
    result: ExtractionResult, *, entry_id: str, snapshot_id: str
) -> list[Any]:
    """Settle the candidate list and embed it.

    The second stage of :func:`_extract_claimed`: collapse
    narrative fragments, fold exact duplicates, then embed what is left, in
    that order, so that §6.6 and the write phase see one candidate per claim.
    ``result.candidates`` is replaced in place; the return value is one
    embedding per candidate, ``None`` where no encoder ran.
    """
    # collapse per-chunk NARRATIVE fragments (from chunked multi-pass
    # journal extraction) into one whole-entry NARRATIVE with a global
    # SEQUENCE_IN order, before embedding / §6.6 / the write loop see the
    # candidate list. No-op for ≤1 NARRATIVE candidate (single-pass journal,
    # every other extractor), so behaviour is unchanged outside the multi-chunk
    # journal path. The label is the one model call, made here only when a merge
    # is needed; the collapse itself is pure (D2).
    merge_notes: list[str] = []
    fragment_labels = narrative_labels(result.candidates)
    if len(fragment_labels) > 1:
        merge_label = await _merge_label(fragment_labels, merge_notes)
        result.candidates, collapse_notes = collapse_narratives(result.candidates, merge_label)
        merge_notes.extend(collapse_notes)
    if merge_notes:
        log.info("Narrative-merge notes for %s: %s", snapshot_id, merge_notes)

    # fold away intra-pass exact-content duplicate candidates before
    # embedding / §6.6 / the write loop see them. Repetitive multi-section
    # sources (Wikipedia timeline/response sections) restate a sentence verbatim
    # across chunks, and the chunked path mints one candidate per
    # occurrence — so two NEW candidates with identical content would otherwise
    # become two ACTIVE particles in one pass. No-op when nothing duplicates;
    # intra-pass and exact-content only, so carry-forward and cross-source
    # co-evidence (both cross-pass) are untouched.
    result.candidates, dedup_notes = dedupe_exact_candidates(result.candidates)
    if dedup_notes:
        log.info("Intra-pass dedup notes for %s: %s", snapshot_id, dedup_notes)

    # Embed candidates for conflict detection (off the event loop)
    embeddings = await _embed_batch_async([c.content for c in result.candidates])
    # an encoder-free pass is not a slightly-worse pass. Two things
    # break at once, and neither was visible before: §6.6 conflict resolution
    # cannot run (``_find_conflict`` short-circuits on a null candidate vector,
    # so every candidate reads as non-conflicting), and the particles are
    # written with ``embedding_json = NULL``, which
    # ``get_active_particles_with_embeddings`` filters out — so they stay
    # invisible to every later semantic query, dedup and lint until something
    # re-extracts them. That second half outlives the outage, which is why this
    # names the remedy rather than only the symptom.
    if result.candidates and all(e is None for e in embeddings):
        result.quality_notes.append(
            f"No embedding model: §6.6 conflict resolution was skipped for this pass, and "
            f"{len(result.candidates)} particle(s) were stored without embeddings — they "
            f"will not appear in semantic query, dedup or lint results until re-extracted "
            f"(`particles reindex --entry-ids {entry_id}`) with the model available."
        )
        log.warning(
            "Extraction ran without an embedding model for snapshot %s: conflict "
            "resolution skipped and %d particle(s) stored unsearchable.",
            snapshot_id,
            len(result.candidates),
        )

    # Emitted here rather than before the embed step: the note above is a
    # quality note like any other, and logging the list earlier would have
    # silently dropped it.
    if result.quality_notes:
        log.info("Extraction quality notes for %s: %s", snapshot_id, result.quality_notes)
    return embeddings


def _stamp_candidates(
    result: ExtractionResult,
    entry: CorpusEntry,
    snapshot: Snapshot,
    component_tally: ComponentTally,
) -> list[tuple[int, int, RelationType]]:
    """Stamp and gate each candidate before §6.6 sees it.

    The third stage of :func:`_extract_claimed`, in this order:
    the rule-source exemption, the stance holder, the subject gate, then the
    speaker. All four run before the §6.6 precompute, so the pair search and
    the write phase see the same scope labels, stance properties and
    subjects. Candidates are changed in place; the return value holds
    ``(stance_index, target_index, kind)`` per stance, for the edges the
    write phase creates.
    """
    snapshot_id = snapshot.snapshot_id
    # a rule-source entry exempts its claims from the
    # DOCUMENT_META exclusion. Stamped here — before the §6.6 precompute
    # consults _skips_conflict_resolution — because this is the first point at
    # which the entry's tags (Engine) and the candidate's scope label (Client)
    # are both in hand. The extractor keeps classifying scope in ignorance of
    # the source's genre; the Engine decides what the classification *does*.
    # Under ``mode: suppress`` a DOCUMENT_META candidate is dropped
    # inside the extractor and never reaches here — documented, not overlooked.
    if is_scope_exempt_source(entry.tags):
        exempted = 0
        for candidate in result.candidates:
            stamped = apply_source_exemption(candidate.properties)
            if stamped is not candidate.properties:
                candidate.properties = stamped
                exempted += 1
        if exempted:
            # No silent behaviour change (the disclosure rule).
            result.quality_notes.append(
                f"scope: {exempted} DOCUMENT_META candidate(s) exempted — this source is "
                f"tagged as a rule source"
            )
            log.info(
                "Snapshot %s: %d DOCUMENT_META candidate(s) exempted by source tag",
                snapshot_id,
                exempted,
            )

    # stamp stance:holder (the source author) onto stance
    # candidates BEFORE the §6.6 precompute, so they are treated stance-aware (a
    # stance only conflicts with a same-holder stance). A stance with no
    # derivable holder degrades to a plain claim — aggregation groups by holder,
    # so an unattributable stance has nothing to aggregate. ``stance_specs``
    # records (stance_index, target_index, kind) for post-write edge creation.
    stance_specs: list[tuple[int, int, RelationType]] = []
    if get_config().extraction_stance.enabled and snapshot.author_id:
        for i, candidate in enumerate(result.candidates):
            if candidate.stance_kind is None or candidate.stance_target_index is None:
                continue
            props = dict(candidate.properties or {})
            props[STANCE_HOLDER_KEY] = snapshot.author_id
            if candidate.stance_magnitude is not None:
                props[STANCE_MAGNITUDE_KEY] = candidate.stance_magnitude
            candidate.properties = props
            stance_specs.append((i, candidate.stance_target_index, candidate.stance_kind))

    # non-entity subject gate. Drop doc-ID / enum / filename / CLI /
    # snake_case tokens from each candidate's subjects (and the parallel
    # subject_classes / external_refs maps) before resolution, so they are never
    # promoted to Subjects. Lexical + general (covers every extractor at this one
    # choke point); the MCP deliberate-assertion path is intentionally not gated.
    # binding constraint: a code-domain extractor legitimately mints
    # snake_case / dotted code-symbol subjects (e.g. the docstring extractor's
    # ``particles.core.scoring.confidence.effective_confidence``); keying the exemption on
    # the source type keeps the blanket lexical gate from stripping them.
    # a class configured to qualify keeps its names, scoped by the
    # entry's project, when the Surface's namespace hook can name one; without
    # a key the gate suppresses as it always did. The gate runs before
    # the §6.6 precompute below so the subject-keyed search and the write loop
    # see the same subjects.
    gate_cfg = get_config().subject_gate
    if gate_cfg.enabled:
        component_tally.declare([GATE_COMPONENT])
    if gate_cfg.enabled and entry.source_type not in gate_cfg.exempt_source_types:
        component_tally.add(
            GATE_COMPONENT,
            gate_digest(
                cli_binaries=gate_cfg.cli_binaries,
                allowlist=gate_cfg.allowlist,
                dispositions=gate_cfg.dispositions,
                branch_prefixes=gate_cfg.work_ids.branch_prefixes,
            ),
        )
        namespace_key = artifact_namespace_for(entry.tags, entry.uri_r)
        # the repository a bare pull-request or release name of
        # this namespace belongs to, when the operator or a Surface names one.
        work_repository = work_repository_for(namespace_key)
        for candidate in result.candidates:
            suppressed = gate_candidate_subjects(
                candidate,
                cli_binaries=gate_cfg.cli_binaries,
                allowlist=gate_cfg.allowlist,
                dispositions=gate_cfg.dispositions,
                namespace_key=namespace_key,
                work_repository=work_repository,
                related_repositories=gate_cfg.work_ids.related_repositories,
                branch_prefixes=gate_cfg.work_ids.branch_prefixes,
            )
            if suppressed:
                log.info(
                    "Subject gate suppressed %d non-entity name(s): %s",
                    len(suppressed),
                    ", ".join(f"{name!r} [{cls}]" for name, cls in suppressed),
                )

    # A particle or corpus-entry id is never a Subject, on any source: this
    # backstop runs whatever the gate's configuration (disabled, or the source
    # type exempt), so a belief that mentions another by id keeps its claim and
    # loses only the fake subject. Where the gate ran it already suppressed and
    # recorded these names; this pass then finds none.
    for candidate in result.candidates:
        dropped = strip_record_id_subjects(candidate)
        if dropped:
            log.debug("Dropped %d record-id subject name(s): %s", len(dropped), dropped)

    # a first-person claim from a persona source carries the
    # speaker. The extractor often leaves the speaker out of "subjects" for a
    # claim like "The user is not going back to Delhi", and the persona fold
    # can only fold a name it is given. Runs after the gate and
    # before the §6.6 precompute and resolution, so both see the same name.
    _attach_speaker_subjects(result, entry, component_tally)
    return stance_specs


@dataclass(frozen=True)
class _ConflictPlan:
    """What conflict planning hands the write phase.

    Every field is decided before the writer lock is taken, so no network
    round-trip runs under it (F4.3). ``entries`` is the corpus-entry cache the
    lineage read filled, which the write phase's rung 2.5 apply reads.
    """

    gate: ObserverGate
    candidate_scope: BeliefScope | None
    entries: dict[str, CorpusEntry | None]
    candidate_pairs: list[CandidatePairs]
    restatement: RestatementOutcome
    revision: frozenset[str]
    selections: list[PairSelection]
    unverified: list[set[str]]
    divergent: list[list[Particle]]


async def _plan_conflicts(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot: Snapshot,
    content: bytes,
    result: ExtractionResult,
    embeddings: list[Any],
    existing: list[Particle],
    existing_embs: list[np.ndarray[Any, np.dtype[np.float32]]],
    *,
    subject_index: SubjectIndex | None,
    speaker: SpeakerKey | None,
    updates_only: bool,
    fail_closed_probes: bool,
    outcome_out: SnapshotOutcome | None,
) -> _ConflictPlan:
    """Decide, per candidate, which existing claims it acts on.

    The fourth stage of :func:`_extract_claimed`: gather each
    candidate's pairs, read the generation and the restatements, probe the
    pairs, read the confirmed ones a second time, and read the entries the
    rung 2.5 extras need. All of it runs before the write phase takes the
    writer lock. The session is committed between reads so no pooled
    connection is held across a model call.
    """
    entry_id = entry.entry_id
    snapshot_id = snapshot.snapshot_id
    # F4.3: run the §6.6 contradiction-signal (LLM) checks up front — before the
    # write loop below opens its transaction — so the SQLite WAL write lock is
    # never held across these network round-trips. Commit first to flush any
    # extractor-side writes (subject/label caches) and release the lock. The
    # candidate set is the pre-loop ``existing`` snapshot, which is exactly what
    # the write loop uses (the loop does not reconcile a candidate against its
    # same-run siblings), so precomputing here is behaviour-preserving.
    # ``selections[i]`` is the pair selection for ``result.candidates[i]``;
    # DOCUMENT_META / non-asserted candidates skip §6.6 and pair with nothing
    # (mirrors the write-loop guard below).
    await session.commit()
    # the observer precondition, one gate for every route that can
    # pair a candidate with an existing claim. Open (and free) until the store
    # has been rescoped; every candidate of this pass shares the entry's scope.
    gate = await ObserverGate.open(session)
    candidate_scope = await gate.entry_scope(session, entry_id) if gate.engaged else None
    # The §6.6 pair selection, in ``ingest.pair_selection`` (D2).
    # Gather what every candidate could pair with: the same-entry nearest
    # claim, the subject pool, one batched observer-scope read, and
    # the lineage facts in a ``multi`` store. Then decide which
    # pairs to probe, probe exactly those, and decide the primary pair, the
    # rung 2.5 extras and the declined pairs. ``entries`` caches the corpus
    # entries the lineage read and the extras' apply share.
    entries: dict[str, CorpusEntry | None] = {}
    candidate_pairs = await _gather_candidate_pairs(
        session,
        result.candidates,
        embeddings,
        existing,
        existing_embs,
        subject_index=subject_index,
        speaker=speaker,
        gate=gate,
        candidate_scope=candidate_scope,
        entry=entry,
        snapshot_id=snapshot_id,
        updates_only=updates_only,
        entries=entries,
    )
    # the existing claims stated only by an earlier generation of
    # this MUTABLE entry, and not restated by this one. A pair with such a
    # claim is settled by the generation, not quarantined. Every fact it rests
    # on is known here, so it is decided once, before any probe or write: one
    # batched currency read on every store, the capture order from the loaded
    # entry, and the restated set from the extraction result.
    pool: dict[str, Particle] = {p.id: p for p in existing}
    for pairs in candidate_pairs:
        for other in pairs.pairable():
            pool.setdefault(other.id, other)
    generation = await load_generation_claims(
        session,
        list(pool.values()),
        entry=entry,
        snapshot=snapshot,
        carry_forward_ids=result.carry_forward_ids,
    )
    # before the cascade may retire an earlier claim this pass
    # restates in other words, ask whether the two are one claim. A carried
    # candidate is folded into its earlier claim in the write loop and takes
    # no part in the probes below; the carried claims join the restated set
    # (§3), so they form no revision pair.
    # every update reading of this pass sees the passages.
    passages = _CandidateSource(
        entry,
        snapshot_text(content, entry.source_type),
        snapshot.content_published_at or snapshot.captured_at,
    )
    stated = {p.content: p for p in existing if p.id in generation}
    chunk_of = {c.content: c.chunk_hash for c in result.candidates}

    async def read_restatement_slot(earlier: str, later: str) -> UpdateGuard:
        stored, contexts = stated.get(earlier), None
        if stored is not None and later in chunk_of:
            contexts = await passages.pair(
                session, later, chunk_of[later], stored, candidate_later=True
            )
            await session.commit()
        return await _restatement_slot(earlier, later, contexts=contexts)

    await session.commit()
    restatement = await match_restatements(
        session,
        [
            RestatementCandidate(
                content=c.content,
                holder=holder_from_properties(c.properties),
                embedding=embeddings[i] if i < len(embeddings) else None,
                skip=_skips_conflict_resolution(c.properties),
            )
            for i, c in enumerate(result.candidates)
        ],
        [(p, emb) for p, emb in zip(existing, existing_embs, strict=False) if p.id in generation],
        judge_call=_restatement_judge_call,
        read_slot=read_restatement_slot,
        probe_contradiction=_has_contradiction_signal,
    )
    for i in restatement.carried:
        candidate_pairs[i] = CandidatePairs()
    revision = revision_from(
        generation,
        pool.values(),
        candidate_contents=[c.content for c in result.candidates],
        carried=restatement.carried_ids,
    )
    # The probes below are LLM round-trips. End the gather's read transaction
    # first so no pooled connection is held across them (a pooled
    # run resumes many of these tasks at once).
    await session.commit()
    selections: list[PairSelection] = []
    # the pairs whose probe could not complete, per candidate, so
    # a fail-closed pass can quarantine its primary pair rather than read it
    # as no contradiction. Empty unless ``fail_closed_probes``.
    unverified: list[set[str]] = []
    same_slot_admits = get_config().reconciliation.update_supersession.same_slot_admits
    for candidate, pairs in zip(result.candidates, candidate_pairs, strict=True):
        unprobed: set[str] = set()
        # a pair rung 2.5 could act on is asked the update question
        # first. Its settled answer decides rung 2.5; the contradiction probe
        # then runs only where its answer can still change the outcome.
        admitted: set[str] = set()
        slots = (
            await _probe_update_slots(
                session,
                entry,
                snapshot_id,
                candidate,
                plan_update_first(pairs),
                entries,
                require_attribution=updates_only,
                admitted_out=admitted,
                revision=revision,
                known=restatement.slot_verdicts,
                source=passages,
            )
            if same_slot_admits
            else {}
        )
        probes = await _probe_pairs(
            candidate.content,
            plan_probes(pairs, slots, admitted),
            unverified_out=unprobed if fail_closed_probes else None,
        )
        unverified.append(unprobed)
        # a confirmed contradiction rung 2.5 could settle, not asked
        # first, is asked the update question before it may retire anything.
        slots.update(
            await _probe_update_slots(
                session,
                entry,
                snapshot_id,
                candidate,
                plan_update_probes(pairs, probes, asked=admitted),
                entries,
                require_attribution=updates_only,
                revision=revision,
                known=restatement.slot_verdicts,
                source=passages,
            )
        )
        selections.append(select_pairs(pairs, probes, slots, admitted))
    # the second reading, the fourth gather step. Every
    # probe-confirmed pair the pass would act on is read again with each
    # claim's source kind, name, time and passage; its verdict replaces the
    # probe's. Like the probes, it runs before the write lock (F4.3).
    if get_config().extraction.verify_conflicts:
        selections = await _read_confirmed_pairs(
            session, entry, snapshot, content, result, selections, outcome_out
        )
    # Per candidate: existing claims the precondition declined and the probe
    # confirmed, recorded as CONTRADICTS once the candidate has an id.
    divergent = [list(selection.declined) for selection in selections]
    # The rung 2.5 extras' entries, read here rather than inside the write lock.
    # In a ``multi`` store the lineage gather has already read every one.
    for pairs, selection in zip(candidate_pairs, selections, strict=True):
        for other in selection.extras:
            if pairs.precondition_of(other) is not PairPrecondition.RECONCILE:
                continue
            # Every SOURCE ref, not only the first: an extra is dated by its
            # latest observation.
            for key in source_ref_entry_ids(other):
                if key not in entries:
                    entries[key] = await get_entry(session, key)
    return _ConflictPlan(
        gate=gate,
        candidate_scope=candidate_scope,
        entries=entries,
        candidate_pairs=candidate_pairs,
        restatement=restatement,
        revision=revision,
        selections=selections,
        unverified=unverified,
        divergent=divergent,
    )


@dataclass(frozen=True)
class _WriteGather:
    """What the write phase reads before it takes the writer lock.

    ``duplicates`` grows in place under the lock: a candidate written as a
    plain insert or a resolution joins it, so a later sibling suppresses
    against it.
    """

    duplicates: DuplicateIndex
    retired_values: DuplicateIndex
    retractions: RetractionIndex
    order: list[int]
    qualified_by_index: dict[int, dict[str, RecognizeContext]]
    live_answers: LiveAnswers
    # what this session was told, when the entry is a transcript.
    told: ToldContext | None = None


@dataclass
class _WriteTally:
    """What the write loop did, filled in place under the writer lock."""

    written: list[Particle] = field(default_factory=list)
    # candidate index → the stored particle id that represents it.
    index_to_id: dict[int, str] = field(default_factory=dict)
    suppressed_into: list[str] = field(default_factory=list)
    # the earlier claims this pass folded a restatement into.
    restated_into: list[str] = field(default_factory=list)
    retired_held: list[str] = field(default_factory=list)
    retired_absorbed: list[str] = field(default_factory=list)
    # the explicitly retracted claims this pass recorded a
    # verbatim restatement's source on, one per candidate.
    retraction_carried: list[str] = field(default_factory=list)
    # the existing claims of the revision pairs this pass settled
    # by the generation, one per pair, disclosed in the quality notes.
    revision_settled: list[str] = field(default_factory=list)
    # every candidate a told rung read as told, the ones an admitted
    # rung marked, and how many of those were linked to a verbatim twin.
    told_readings: list[ToldReading] = field(default_factory=list)
    told_marked: list[ToldReading] = field(default_factory=list)
    told_linked: int = 0
    told_counts: dict[str, int] = field(default_factory=dict)


async def _gather_writes(
    session: AsyncSession,
    entry: CorpusEntry,
    result: ExtractionResult,
    selections: list[PairSelection],
    supersede_ids: frozenset[str],
    *,
    snapshot: Snapshot | None = None,
    content: bytes | str | None = None,
) -> _WriteGather:
    """Read what the write loop consults, before the writer lock.

    The first part of the write phase of :func:`_extract_claimed`:
    the exact-duplicate and retired-value indexes, the write
    order, and the live subject authorities' answers. Each is one batched
    read or a set of network calls, so none of it runs under the lock.
    """
    # load the exact-duplicate suppression index for this pass — one
    # indexed probe over ACTIVE particles whose normalized-content hash matches
    # some candidate. Built BEFORE the write loop (so it is a single query, not
    # one per candidate) and maintained in place inside it. ``supersede_ids`` is
    # excluded for a correctness reason, not a performance one: a reindex is
    # about to retire those particles, and suppressing a fresh candidate into
    # one of them would leave the claim with no ACTIVE copy at all.
    dup_index = (
        await build_duplicate_index(
            session,
            [c.content for c in result.candidates],
            exclude_ids=supersede_ids,
        )
        if get_config().extraction.duplicate_suppression.enabled
        else DuplicateIndex()
    )
    # the retired-value index for this pass — judgment-retired twins
    # and open holds of some candidate, one probe, consulted after the ACTIVE
    # index above. ``supersede_ids`` are ACTIVE and so never in it; passed for
    # symmetry with the exact-duplicate index.
    retired_index = (
        await build_retired_value_index(
            session,
            [c.content for c in result.candidates],
            exclude_ids=supersede_ids,
        )
        if get_config().extraction.retired_value_quarantine.enabled
        else DuplicateIndex()
    )
    # the explicit retractions some candidate restates word for
    # word, under text and holder, with each one's ever-scope. Part of the
    # retired-value rung, so the same switch turns it off.
    retractions = (
        await build_retraction_index(session, [c.content for c in result.candidates])
        if get_config().extraction.retired_value_quarantine.enabled
        else RetractionIndex()
    )
    # A candidate that may retire a claim by update is written before its
    # siblings, so a sibling that only contradicts that claim meets it
    # retired whichever order the extractor emitted them in.
    order = write_order(selections)
    # The live subject authorities (a network lookup and, for Wikidata, the
    # judge's model call) are asked here, before the writer lock, in write
    # order and once per name; the write loop replays their answers (
    # D2; security review 2026-10-31-1, AD2).
    qualified_by_index = {
        i: qualified_contexts(result.candidates[i], entry.tags, entry.uri_r, entry.source_type)
        for i in order
    }
    live_answers = LiveAnswers()
    resolution = await _entry_resolution(session, entry)
    for i in order:
        candidate = result.candidates[i]
        qualified = qualified_by_index[i]
        await prefetch_subjects(
            session,
            [name for name in candidate.subjects if name not in qualified],
            particle_content=candidate.content,
            source_type=entry.source_type,
            source_tags=entry.tags,
            answers=live_answers,
            **resolution,
        )
    # what the session was told, read before the lock. Best-effort:
    # a failure costs this pass's told reading, never the extraction.
    told: ToldContext | None = None
    if snapshot is not None:
        try:
            told = await gather_told(session, entry, snapshot, content)
        except Exception:  # noqa: BLE001 - see above
            log.warning("told gather failed for %s", entry.entry_id, exc_info=True)
    return _WriteGather(
        duplicates=dup_index,
        retired_values=retired_index,
        retractions=retractions,
        order=order,
        qualified_by_index=qualified_by_index,
        live_answers=live_answers,
        told=told,
    )


async def _write_candidates(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot_id: str,
    result: ExtractionResult,
    embeddings: list[Any],
    plan: _ConflictPlan,
    gathered: _WriteGather,
    *,
    watermark: ConflictWatermark,
    loaded_ids: set[str],
    subject_index: SubjectIndex | None,
    supersede_ids: frozenset[str],
    ext_agent: str,
    ext_ref: ExtractorRef,
    calibration: ExtractorCalibration | None,
    fail_closed_probes: bool,
) -> _WriteTally:
    """Write each candidate by its route, under the writer lock.

    The second part of the write phase of :func:`_extract_claimed`:
    search the store again for what changed since the gather
    (AE2), then resolve each candidate's subjects and write it as an insert,
    a suppression, a held retired twin, a folded restatement or a §6.6
    resolution, in write order. The caller holds the lock.
    """
    entry_id = entry.entry_id
    gate = plan.gate
    candidate_scope = plan.candidate_scope
    entries = plan.entries
    candidate_pairs = plan.candidate_pairs
    restatement = plan.restatement
    revision = plan.revision
    selections = plan.selections
    unverified = plan.unverified
    dup_index = gathered.duplicates
    retired_index = gathered.retired_values
    retractions = gathered.retractions
    order = gathered.order
    qualified_by_index = gathered.qualified_by_index
    live_answers = gathered.live_answers
    tally = _WriteTally()
    written = tally.written
    suppressed_into = tally.suppressed_into
    restated_into = tally.restated_into
    retired_held = tally.retired_held
    retired_absorbed = tally.retired_absorbed
    revision_settled = tally.revision_settled
    # Search the store again under the lock (security review 2026-10-31-2,
    # AE2): re-read the claims this pass would act on, and every claim
    # committed since its candidates were loaded. A claim retired meanwhile
    # is no partner; a claim that became ACTIVE meanwhile, which the pass
    # never probed, is put to the ladder with no probe and held for review.
    acted_on = {
        other.id
        for selection in selections
        for other in ([selection.primary] if selection.primary else []) + list(selection.extras)
    }
    found = await search_store_under_lock(session, watermark, acted_on)
    seen_ids = loaded_ids
    if found is None:
        # The journal cannot say what changed: read the whole set, and take
        # as new every claim the gather did not hold (none, when it held
        # none: the pass loaded no candidate set).
        under_lock = await load_active_conflict_candidates(session)
        new_ids = frozenset(p.id for p, _ in under_lock if p.id not in seen_ids)
    else:
        under_lock, new_ids = found[0], found[1] - seen_ids
    live_ids = {p.id for p, _ in under_lock}
    lapsed_ids = acted_on - live_ids
    fresh_pairs = [(p, e) for p, e in under_lock if p.id in new_ids and p.id not in supersede_ids]
    # candidate index → the stored particle id that represents it,
    # so post-write edge creation can bind a stance to its (co-extracted) target.
    index_to_id = tally.index_to_id
    resolution = await _entry_resolution(session, entry)
    for i in order:
        candidate = result.candidates[i]
        # Resolve subject names/QIDs to Subject UUIDs, on the answers above
        subject_ids = await resolve_subjects(
            session,
            candidate.subjects,
            ext_agent,
            particle_content=candidate.content,
            source_type=entry.source_type,
            source_tags=entry.tags,
            qualified=qualified_by_index[i],
            answers=live_answers,
            **resolution,
        )

        # Apply subject classification for structured extractors
        if candidate.subject_classes:
            from particles.store.subject_store import set_subject_class

            for name, subject_id in zip(candidate.subjects, subject_ids, strict=False):
                cls = candidate.subject_classes.get(name)
                if cls:
                    await set_subject_class(session, subject_id, cls)

        # Attach external refs for LOD extractors. Not for an entry an
        # agent principal deposited: the agent chose the text, so a ref read
        # from it is no independent reading, and a later resolution reaching
        # that ref would accept the agent's Subject.
        if candidate.external_refs and resolution["kind"] is not ResolutionKind.MINTING:
            from particles.store.subject_store import add_external_ref

            for name, subject_id in zip(candidate.subjects, subject_ids, strict=False):
                ref = candidate.external_refs.get(name)
                if ref:
                    await add_external_ref(session, subject_id, ref)

        particle = candidate_to_particle(
            candidate,
            entry_id,
            snapshot_id,
            ext_agent,
            subject_ids=subject_ids,
            extractor_ref=ext_ref,
            calibration=calibration,
        )
        # does this candidate add nothing to what the session was
        # told? An admitted rung's TOLD marks it and keys it by its teller.
        told_reading = (
            read_candidate(gathered.told, candidate.content) if gathered.told is not None else None
        )
        if told_reading is not None:
            tally.told_readings.append(told_reading)
            if told_reading.admitted:
                particle = particle.model_copy(
                    update={
                        "properties": {
                            **(particle.properties or {}),
                            **told_properties(told_reading.sentence, told_reading.rule),
                        }
                    }
                )
                tally.told_marked.append(told_reading)
        emb = embeddings[i] if i < len(embeddings) else None
        if emb is None:
            emb_list = None
        elif hasattr(emb, "tolist"):
            emb_list = emb.tolist()
        else:
            emb_list = list(emb)

        # The rungs above §6.6 (D2): one pure router shared with
        # ``reconcile_and_insert``, so "duplicate" means one thing on both
        # write paths. The §6.6 conflict candidate and its
        # contradiction signal were precomputed before the write loop
        # (F4.3), keeping the LLM call out of the write transaction. A
        # candidate earlier in this pass may already have demoted that
        # conflict (many claims about one subject per session);
        # it is then no longer ACTIVE and routes to a plain insert.
        selection = selections[i]
        retired = subject_index.retired if subject_index is not None else set()
        retraction, covers = await _retraction_for(session, particle, retractions)
        route, target = route_particle(
            particle,
            duplicates=dup_index,
            retired_values=retired_index,
            conflict=selection.primary,
            retired_ids=retired | lapsed_ids,
            retraction=retraction,
            retraction_covers=covers,
            retraction_hold=retractions.open_hold(particle),
        )
        # a told claim skips the fold. It is written in
        # its own right and linked to its verbatim twin, so the echo is not
        # recorded as a second source of the twin.
        told_twin: Particle | None = None
        if route is Route.SUPPRESS and is_told(particle.properties):
            told_twin, route, target = target, Route.INSERT, None
        # A claim committed since the gather, found only under the lock.
        found_late: Particle | None = None
        if (
            route in (Route.INSERT, Route.LADDER)
            and fresh_pairs
            and emb is not None
            and holder_from_properties(candidate.properties) is None
        ):
            found_late, _ = await _nearest_conflict(
                session,
                particle,
                np.asarray(emb, dtype=np.float32),
                fresh_pairs,
                frozenset(retired),
            )
            if found_late is not None:
                route, target = Route.LADDER, found_late

        earlier = restatement.carried.get(i)
        if earlier is not None and route is not Route.SUPPRESS:
            # this candidate restates an earlier generation's
            # claim that suppression does not reach (another
            # wording, or other subjects). Record this snapshot on that
            # claim as a suppression would, and keep the newer wording
            # beside it; the attestation check then keeps it out of the
            # cascade. An exact twin is left to the suppression below.
            await _fold_restatement(session, particle, earlier, snapshot_id)
            index_to_id[i] = earlier.id
            restated_into.append(earlier.id)
            continue

        if route is Route.UNCHECKED:
            # DOCUMENT_META and non-asserted candidates
            # skip §6.6 entirely — they would only manufacture spurious
            # INCONSISTENCY. Write straight to the candidate's status, ACTIVE
            # for every current caller (stored, label-not-delete); the
            # transition is checked against the status written (D3).
            validate_transition(None, particle.status)
            await insert_particle(session, particle, emb_list)
            written.append(particle)
            index_to_id[i] = particle.id
        elif route is Route.SUPPRESS:
            # this claim is already held verbatim by an ACTIVE
            # particle with the same subjects and stance holder, so don't
            # mint a second one — record this source on the existing
            # particle and move on. Deterministic (content identity, not
            # similarity), so nothing distinguishable leaves the ACTIVE
            # surface. The stance/narrative edge-writers below bind through
            # ``index_to_id``, which maps this candidate's position onto the
            # surviving particle, so an edge whose endpoint was suppressed
            # still lands correctly.
            assert target is not None
            for prov_ref in particle.provenance:
                await append_provenance_ref(session, target.id, prov_ref)
            suppressed_into.append(target.id)
            index_to_id[i] = target.id
            log.info(
                "Duplicate suppressed: candidate %d already ACTIVE as %s",
                i,
                target.id[:8],
            )
        elif route is Route.RETIRED_TWIN:
            # this exact claim was retired by an operator's or
            # reviewer's judgment, so it does not walk back onto the ACTIVE
            # surface because a source still says it: the candidate is
            # stored quarantined behind an INCONSISTENCY record for review,
            # or — when a hold for this claim is already open — recorded on
            # that hold.
            assert target is not None
            held = await _hold_retired_reassertion(
                session,
                particle,
                emb_list,
                target,
                corpus_entry_id=entry_id,
                snapshot_id=snapshot_id,
                domain=infer_domain(entry.source_type),
            )
            if held.status is Status.INCONSISTENCY:
                written.append(held)
                retired_held.append(held.id)
            else:
                retired_absorbed.append(held.id)
            index_to_id[i] = held.id
        elif route is Route.CARRY:
            # the operator retracted this exact text, in a scope
            # that covers this source. Mint nothing; record the source on the
            # retracted claim, as on an ACTIVE twin. Its status,
            # retirement stamp and confidence are untouched.
            assert target is not None
            await _carry_retraction(session, particle, target)
            tally.retraction_carried.append(target.id)
            index_to_id[i] = target.id
        elif route is Route.INSERT:
            # No conflict: write the candidate's status (ACTIVE from the
            # extractor), checked against the transition table (D3).
            validate_transition(None, particle.status)
            await insert_particle(session, particle, emb_list)
            written.append(particle)
            index_to_id[i] = particle.id
            # Same-pass siblings suppress against it (first writer wins); a
            # told claim is never a suppression target.
            dup_index.add(particle)
            if (
                told_twin is not None
                and told_reading is not None
                and await _link_told_twin(session, particle, told_twin, told_reading.rule)
            ):
                tally.told_linked += 1
            elif (told_only := dup_index.find_told(particle)) is not None:
                # an observed claim whose only verbatim twin is a
                # told copy is not folded into it; the two are linked.
                rule = str((told_only.properties or {}).get(TOLD_RULE_KEY) or "")
                if await _link_told_twin(session, particle, told_only, rule):
                    tally.told_linked += 1
        else:
            # Conflict found — apply resolution ladder
            # Returns None when trust resolution kept existing particle (new is dropped)
            assert target is not None
            # a fail-closed pass hands the ladder the tri-state
            # for a primary pair whose probe never ran, so it quarantines.
            # So does a claim found only under the lock (AE2).
            fail_closed_pair = found_late is not None or (
                fail_closed_probes and target.id in unverified[i]
            )
            resolved = await _resolve_conflict(
                session,
                particle,
                target,
                entry_id,
                snapshot_id,
                probe=None if fail_closed_pair else selection.signal,
                fail_closed=fail_closed_pair,
                new_embedding=emb,
                allow_update_supersession=True,
                slot=None if found_late is not None else selection.slot_of(target.id),
                same_slot_update=(found_late is None and selection.same_slot_update(target.id)),
                retired_out=retired,
                observer=gate,
                candidate_scope=candidate_scope,
                reading=None if found_late is not None else selection.reading,
                revision_pair=found_late is None and target.id in revision,
                settled_out=revision_settled,
            )
            if resolved is not None:
                written.append(resolved)
                index_to_id[i] = resolved.id
                dup_index.add(resolved)
                if (
                    found_late is None
                    and resolved.id == particle.id
                    and resolved.status == Status.ACTIVE
                ):
                    await _apply_update_extras(
                        session,
                        resolved,
                        entry,
                        snapshot_id,
                        [
                            p
                            for p in selection.extras
                            if p.id not in retired and p.id not in lapsed_ids
                        ],
                        retired,
                        entries=entries,
                        precondition=candidate_pairs[i].precondition,
                        updatable=selection.updatable,
                        revision=revision,
                    )
    # every told reading is recorded and counted, shadow or not.
    if tally.told_readings:
        await record_readings(session, snapshot_id, tally.told_readings)
    if gathered.told is not None:
        tally.told_counts = dict(gathered.told.counts)
    return tally


async def _link_told_twin(
    session: AsyncSession, particle: Particle, twin: Particle, rule: str
) -> bool:
    """Join a told claim to its verbatim twin, unless that would widen a scope.

    One ``CO_EVIDENTIAL`` relation, stamped with the deciding rung, so a query
    collapses the pair and the merge keys the told side by its teller. Written
    only when the two beliefs are in view for the same readers or the store
    was never rescoped: a relay must not widen what another project can read.
    """
    if await lens_may_engage(session):
        scopes = await load_scopes(session, [particle, twin])
        mine, theirs = scopes.get(particle.id), scopes.get(twin.id)
        if mine is None or theirs is None or not same_scope(mine, theirs):
            return False
    await create_relation(
        session,
        twin.id,
        particle.id,
        RelationType.CO_EVIDENTIAL,
        RelationCreatedBy.EXTRACTOR_DIRECT,
        actor="extraction",
        decided_by=rule or None,
    )
    return True


async def _finish_snapshot(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot: Snapshot,
    extractor: ExtractorPlugin,
    reading: _Reading,
    plan: _ConflictPlan,
    tally: _WriteTally,
    *,
    embeddings: list[Any],
    stance_specs: list[tuple[int, int, RelationType]],
    supersede_ids: frozenset[str],
    partial_policy: _PartialPolicy | None,
    outcome_out: SnapshotOutcome | None,
    suppressed_ids_out: list[str] | None,
    divergences_out: DivergenceTally | None,
) -> None:
    """Write what follows the candidates, then the snapshot's status.

    The last part of the write phase of :func:`_extract_claimed`:
    the declined-pair records, the stance and narrative edges,
    the URL mentions, the carry-forward refs, the restatement lineage and
    the generation cascade, the quality notes, and the COMPLETE or PENDING
    status, committed together. The caller holds the writer lock.
    """
    entry_id = entry.entry_id
    snapshot_id = snapshot.snapshot_id
    result = reading.result
    content = reading.content
    keep = reading.keep
    stored_offset = reading.stored_offset
    component_tally = reading.component_tally
    gate = plan.gate
    divergent = plan.divergent
    restatement = plan.restatement
    written = tally.written
    index_to_id = tally.index_to_id
    suppressed_into = tally.suppressed_into
    restated_into = tally.restated_into
    retired_held = tally.retired_held
    retired_absorbed = tally.retired_absorbed
    retraction_carried = tally.retraction_carried
    revision_settled = tally.revision_settled
    divergences = 0
    # record every declined, probe-confirmed pair once the claim
    # its candidate landed as is known — minted, suppressed into a twin, or
    # resolved — and only while both ends are still ACTIVE.
    declined_total = sum(len(others) for others in divergent)
    divergences += await _record_divergences(session, gate, divergent, index_to_id)

    # now that every candidate's stored id is known,
    # write the stance edges and the entry-level NARRATIVE graph. The plan is
    # a pure function of the candidates and ``index_to_id``
    # (``ingest.structure_edges``); this is its apply step.
    for a_id, b_id, kind in plan_structure_edges(result.candidates, index_to_id, stance_specs):
        await create_relation(session, a_id, b_id, kind, RelationCreatedBy.EXTRACTOR_DIRECT)

    # capture every URL mentioned in this snapshot as a citation
    # signal (best-effort; never fails extraction). Runs once extraction has
    # succeeded, in the same transaction as the COMPLETE status below.
    await _capture_url_mentions(session, entry_id, content)

    # A carried-forward particle is a claim this snapshot states, so its
    # re-observation is recorded exactly as a suppressed-into one's is: one
    # appended ref naming this snapshot, nothing re-pointed.
    # That is what lets "a source currently states a claim" be read off the
    # claim's own provenance.
    # except after a delta read. The earlier text of an
    # APPEND_ONLY entry was not shown again, and every snapshot of such an
    # entry states what it stated, so the ref would add
    # nothing; a claim restated in the new text still gains one, from the
    # fold above.
    if not result.append_delta:
        await _record_carry_forward(session, result.carry_forward_ids, entry_id, snapshot_id)

    # a MUTABLE source's new snapshot retires the generation it
    # replaced. Runs HERE — after extraction, in the same transaction as the
    # COMPLETE status below — and not at deposit time, so
    # carry-forward has already kept the particles whose chunks are
    # unchanged. Those are excluded explicitly: a carried-forward particle's
    # provenance edge still names the snapshot it was first extracted from
    # (the edge is never re-pointed), which would otherwise read as a stale
    # generation. A no-op for every non-MUTABLE entry, and zero LLM calls.
    # particles are excluded for the same reason as carry-forward:
    # a suppressed-into particle is still current (this snapshot re-observed
    # its claim), but its provenance edge still names the snapshot it was
    # first extracted from, so the cascade would otherwise read it as a
    # stale generation and demote the very particle the suppression kept.
    # The cascade also leaves alone anything another entry's current
    # snapshot still attests; these exclusions are the belt.
    # An older snapshot extracted late is measured against the newer
    # generation, so it retires only its own output.
    retired_late: list[str] = []
    # a reworded candidate whose two update readings said its
    # earlier claim's value changed retires that claim by update, with the
    # new claim naming it, before the cascade would retire it unnamed.
    lineage_written = 0
    for i, earlier in restatement.lineage.items():
        new_id = index_to_id.get(i)
        if new_id is not None and await _apply_restatement_lineage(session, earlier.id, new_id):
            lineage_written += 1
    kept_current = (
        frozenset(result.carry_forward_ids)
        | supersede_ids
        | frozenset(suppressed_into)
        | restatement.carried_ids
    )
    # a reading can leave out a fact the document still states.
    # Each claim the cascade is about to retire, with no candidate of this
    # pass near it, is looked for in the new text. The rung is pure, so this
    # costs no model call; in shadow it records and retires as before.
    # The text is built only for an entry the question can apply to: this
    # runs under the writer lock.
    still_stated = StillStatedOutcome()
    if entry.mutability == Mutability.MUTABLE and get_config().generation.still_stated.enabled:
        still_stated = await keep_still_stated(
            session,
            entry=entry,
            snapshot=snapshot,
            text=snapshot_text(content, entry.source_type),
            exclude_ids=kept_current,
            candidate_embeddings=embeddings,
            spoken_against=_spoken_against(plan.selections),
        )
    await cascade_superseded_generation(
        session,
        entry_id=entry_id,
        current_snapshot_id=snapshot_id,
        exclude_ids=kept_current | still_stated.carried_ids,
        late_out=retired_late,
    )
    for note in still_stated_notes(still_stated):
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    if outcome_out is not None:
        outcome_out.still_stated_asked += still_stated.asked
        outcome_out.still_stated_reasked += still_stated.reasked
        outcome_out.still_stated_shadow += still_stated.shadow
        outcome_out.still_stated_kept += len(still_stated.carried)
        outcome_out.still_stated_no_anchor += still_stated.no_anchor
        outcome_out.still_stated_not_found += still_stated.not_found
        outcome_out.still_stated_not_asked += still_stated.not_asked
    # carries, lineage, would-be carries and unasked pairs are
    # disclosed as a suppression is.
    for note in restatement_notes(
        restatement, carried=len(restated_into), lineage_written=lineage_written
    ):
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    if outcome_out is not None:
        outcome_out.restated += len(restated_into)
        outcome_out.restatement_lineage += lineage_written
        outcome_out.restatement_shadow += restatement.shadow
        outcome_out.restatement_unasked += restatement.unasked

    # a late pass is never silent either.
    if retired_late:
        note = late_generation_note(len(retired_late))
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    # suppression is never silent. The count reaches the
    # operator through the extraction quality notes and, via
    # ``suppressed_ids_out``, the `particles extract` summary line.
    if suppressed_into:
        note = suppression_note(len(suppressed_into))
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    # a hold is never silent either.
    if retired_held or retired_absorbed:
        note = retired_value_note(len(retired_held), len(retired_absorbed))
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    # a told claim is never marked silently, and the shadow
    # readings are counted so the operator sees the rungs are running.
    shadow_only = sum(1 for r in tally.told_readings if not r.admitted)
    for note in told_notes(tally.told_marked, tally.told_linked, shadow_only, tally.told_counts):
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    # neither is a carried retraction.
    if retraction_carried:
        note = retraction_carried_note(len(retraction_carried))
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    if suppressed_ids_out is not None:
        suppressed_ids_out.extend(suppressed_into)
    # a revision pair settled by the generation leaves no
    # record, so it is counted, as a suppression is.
    if revision_settled:
        note = revision_settled_note(len(revision_settled))
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    if outcome_out is not None:
        outcome_out.revision_settled += len(revision_settled)
    # a left-standing divergence is never silent either.
    if divergences:
        note = divergence_note(divergences)
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot_id, note)
    if divergences_out is not None:
        divergences_out.declined += declined_total
        divergences_out.recorded += divergences

    # How far this read went, in raw bytes, written with the COMPLETE
    # status it belongs to, and what it exercised, likewise.
    # A partial read writes the same two with PENDING, the
    # offset its retry resumes at or the whole-read marker in place of the
    # offset (§8, §10), in this same transaction as its claims.
    components = await _component_record(
        session,
        component_tally,
        extractor_id=getattr(extractor, "EXTRACTOR_ID", None),
        entry_id=entry_id,
        snapshot_id=snapshot_id,
        carry_forward_ids=result.carry_forward_ids,
        own_partial=partial_policy is not None and partial_policy.holds_partial,
    )
    if keep is not None:
        await update_extraction_status(
            session,
            snapshot_id,
            ExtractionStatus.PENDING,
            extracted_through=stored_offset(keep.offset) if keep.offset is not None else None,
            components=components,
            resume_whole=keep.marker,
        )
    else:
        await update_extraction_status(
            session,
            snapshot_id,
            ExtractionStatus.COMPLETE,
            extracted_through=stored_offset(_extracted_through(content, result, entry.source_type)),
            components=components,
        )
        # the current model answered this content.
        await clear_refusals(session, snapshot.content_hash, current_refusal_pairings())
    log.info(
        "Extracted %d particles from snapshot %s (entry %s; %d duplicate(s) suppressed)",
        len(written),
        snapshot_id,
        entry_id,
        len(suppressed_into),
    )
    await session.commit()


@dataclass(frozen=True)
class _ExistingClaims:
    """The ACTIVE claims a pass may pair its candidates with."""

    watermark: ConflictWatermark
    existing: list[Particle]
    existing_embs: list[np.ndarray[Any, np.dtype[np.float32]]]
    all_with_embs: list[tuple[Particle, Any]]
    speaker: SpeakerKey | None
    subject_index: SubjectIndex | None
    updates_only: bool


async def _load_existing_claims(
    session: AsyncSession, entry_id: str, supersede_ids: frozenset[str]
) -> _ExistingClaims:
    """Load the claims conflict planning searches, after the store's watermark.

    Part of the gather of :func:`_extract_claimed`: the entry's
    own reconcilable claims and their embeddings, the store-wide candidate
    set and the subject index built from it, the speaker key, and whether
    the store's trust regime admits only update pairs across entries.
    """
    # Load existing ACTIVE particles for this entry (for conflict detection).
    # Exclude particles that are about to be superseded by this reindex pass so
    # that within-entry re-extraction conflicts are not incorrectly flagged.
    # The store's change marker, read before any candidate is loaded: the write
    # phase re-reads what changed after it, under the lock (security review
    # 2026-10-31-2, AE2).
    watermark = await read_conflict_watermark(session)
    all_existing: list[Particle] = await get_active_particles_for_entry(session, entry_id)
    # DOCUMENT_META and non-asserted particles never
    # participate in §6.6 conflict resolution — see _skips_conflict_resolution.
    existing: list[Particle] = [
        p
        for p in all_existing
        if p.id not in supersede_ids and not _skips_conflict_resolution(p.properties)
    ]
    existing_embs: list[np.ndarray[Any, np.dtype[np.float32]]] = []
    update_cfg = get_config().reconciliation.update_supersession
    all_with_embs: list[tuple[Particle, Any]] = []
    if existing or update_cfg.enabled:
        # Read through the per-process candidate cache: a long-lived process
        # (the MCP server, a reindex or consolidation run) otherwise decodes
        # every ACTIVE row once per snapshot. Its particles are shared: this
        # pass only reads them, and none leaves it (a conflict's result is the
        # new claim or its record, never the existing one; ``conflict_plan``).
        all_with_embs = await load_active_candidates(session, min_confidence=0.0)
    if existing:
        existing_emb_map = {p.id: emb for p, emb in all_with_embs}
        existing_embs = [existing_emb_map.get(p.id) for p in existing]  # type: ignore[misc]
    # the subject-keyed, cross-entry §6.6 candidate pool — every
    # ACTIVE reconcilable particle grouped by the entity it is about. Built from
    # the same load the same-entry search above already paid for.
    # the persona key every reader of the about-subject key shares.
    speaker = await load_speaker_key(session) if update_cfg.enabled else None
    subject_index: SubjectIndex | None = (
        SubjectIndex.build(all_with_embs, speaker=speaker, exclude_ids=supersede_ids)
        if update_cfg.enabled
        else None
    )
    # with no global trust order (a ``multi`` store) rung 2 is off,
    # so a cross-entry pair the update rung cannot act on has exactly one
    # possible outcome — an INCONSISTENCY, and a quarantined *newer* claim.
    # That is worse than the behaviour it was meant to preserve
    # (the pair was never found at all, and both claims stayed ACTIVE), so the
    # subject-scoped search declines such a pair rather than manufacturing a
    # review item. The same-entry 0.80 search is untouched.
    # The trust regime is the target store's own, never the process-global
    # mode (security review 2026-10-26-1, P30).
    updates_only = get_config().reconciliation_mode_for(store_of(session)) != "single"
    return _ExistingClaims(
        watermark=watermark,
        existing=existing,
        existing_embs=existing_embs,
        all_with_embs=all_with_embs,
        speaker=speaker,
        subject_index=subject_index,
        updates_only=updates_only,
    )


async def _select_calibration(
    session: AsyncSession,
    extractor: ExtractorPlugin,
    result: ExtractionResult,
    provider_model: str | None,
) -> ExtractorCalibration | None:
    """The calibration record this pass applies, or ``None`` for none.

    Part of the gather of :func:`_extract_claimed`. A stored
    record is dropped, with one warning per pass, when this SDK cannot apply
    it or when it was fitted under another extractor version; the version
    mismatch is also added to ``result.quality_notes``.
    """
    ext_agent = extractor.EXTRACTOR_ID
    # select the calibration fitted under the model now producing these
    # confidences, keyed by provider_model. Calibration is provider-sensitive,
    # so a record exists for this pairing only if it was benchmarked
    # under it; when present, candidate_to_particle scales raw confidences via
    # TemperatureScaler and stamps CALIBRATED_BENCHMARK. None ⇒ this pairing is
    # uncalibrated (no record, or a swap to an un-benchmarked model), so particles
    # carry calibration_source=EXTRACTOR_DIRECT — the unchanged fallback. Storing
    # per pairing means a swap back to a previously-calibrated model restores its
    # calibration without re-benchmarking.
    current_model = provider_model or _current_extraction_provider_model()
    calibration = await get_calibration(session, ext_agent, current_model)
    # a record this SDK will not apply is dropped here rather than
    # inside candidate_to_particle, so the operator gets one warning per run
    # instead of one per particle, and everything downstream sees the single
    # uncalibrated state. Every pre-0238 fit is such a record — its temperature
    # both parameterises the retired linear form and was fitted against
    # all-False labels.
    if calibration is not None and scaler_for_record(calibration) is None:
        # an isotonic record without breakpoints is malformed, not
        # an old fit, and its temperature is an unused 1.0, so it is named as
        # what it is.
        if calibration.transform == TRANSFORM_ISOTONIC:
            why = "it is an isotonic record with no breakpoints"
        else:
            why = (
                f"it was fitted before a format change (transform={calibration.transform!r}, "
                f"T={calibration.temperature:.4f})"
            )
        log.warning(
            "Ignoring the stored calibration for %s under %s: %s and cannot be applied. "
            "Particles carry EXTRACTOR_DIRECT until you re-fit with `particles extractor "
            "calibrate %s --regenerate`.",
            ext_agent,
            current_model,
            why,
            ext_agent,
        )
        calibration = None
    # a record applies only to the extractor version it was fitted
    # under, because a prompt change can reverse what the temperature does.
    # Dropped here for the same reason as above: one warning and one quality
    # note per run, never one per claim. The record stays stored and listed.
    if calibration is not None and (
        mismatch := version_mismatch_reason(calibration, extractor.EXTRACTOR_VERSION)
    ):
        note = calibration_not_applied_note(mismatch)
        log.warning(
            "Ignoring the stored calibration for %s under %s: %s. Particles carry "
            "EXTRACTOR_DIRECT until you re-fit with `particles extractor calibrate "
            "%s --regenerate`.",
            ext_agent,
            current_model,
            note,
            ext_agent,
        )
        result.quality_notes.append(note)
        calibration = None
    if calibration is None:
        log.debug(
            "No calibration for %s under %s; particles carry EXTRACTOR_DIRECT "
            "(run `particles extractor calibrate` to fit this pairing).",
            ext_agent,
            current_model,
        )
    else:
        # name the suite set the applied record was fitted over.
        # Whether that set is *stale* cannot be decided here — the predicate
        # needs the benchmark suites, and `tests/` ships in neither the wheel
        # nor the sdist, so a deployment has nothing to compare against
        # (`extractor calibrations` is where the check runs). What this line
        # buys is that a record fitted against a suite set the extractor no
        # longer has is at least *visible* in the extract log at the moment it
        # is applied, instead of silently scaling every confidence.
        log.info(
            "Applying calibration for %s %s under %s: %s, fitted over %s "
            "(`particles extractor calibrations %s` reports suite-set staleness).",
            ext_agent,
            calibration.extractor_version,
            current_model,
            describe_calibration(calibration),
            calibration.benchmark_suite_id,
            ext_agent,
        )
    return calibration


async def _extract_claimed(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot: Snapshot,
    extractor: ExtractorPlugin,
    *,
    run_fingerprint: str,
    agent_id: str,
    page_stats_out: list[PageStat] | None,
    supersede_ids: frozenset[str],
    carry_forward_ids_out: list[str] | None,
    suppressed_ids_out: list[str] | None,
    completion_pool: CompletionPool | None,
    divergences_out: DivergenceTally | None,
    outcome_out: SnapshotOutcome | None,
    append_base: str | None = AUTO_BASE,
    ignore_partial: bool = False,
    partial_policy: _PartialPolicy | None = None,
    provider_model: str | None = None,
    fail_closed_probes: bool = False,
    before_apply: Callable[[], Awaitable[None]] | None = None,
    content_override: bytes | None = None,
) -> list[Particle]:
    """Everything :func:`_extract_snapshot_impl` does once it holds the claim."""
    reading = await _read_snapshot(
        session,
        entry,
        snapshot,
        extractor,
        run_fingerprint=run_fingerprint,
        page_stats_out=page_stats_out,
        supersede_ids=supersede_ids,
        carry_forward_ids_out=carry_forward_ids_out,
        completion_pool=completion_pool,
        outcome_out=outcome_out,
        append_base=append_base,
        ignore_partial=ignore_partial,
        partial_policy=partial_policy,
        before_apply=before_apply,
        content_override=content_override,
    )
    if reading is None:
        return []
    entry_id = entry.entry_id
    snapshot_id = snapshot.snapshot_id
    result = reading.result
    content = reading.content
    component_tally = reading.component_tally

    embeddings = await _prepare_candidates(result, entry_id=entry_id, snapshot_id=snapshot_id)

    existing_claims = await _load_existing_claims(session, entry_id, supersede_ids)
    watermark = existing_claims.watermark
    existing = existing_claims.existing
    existing_embs = existing_claims.existing_embs
    all_with_embs = existing_claims.all_with_embs
    speaker = existing_claims.speaker
    subject_index = existing_claims.subject_index
    updates_only = existing_claims.updates_only

    # Determine extractor identity for provenance (use class-level attrs)
    ext_ref = ExtractorRef(name=extractor.EXTRACTOR_ID, version=extractor.EXTRACTOR_VERSION)
    ext_agent = extractor.EXTRACTOR_ID

    calibration = await _select_calibration(session, extractor, result, provider_model)

    stance_specs = _stamp_candidates(result, entry, snapshot, component_tally)

    plan = await _plan_conflicts(
        session,
        entry,
        snapshot,
        content,
        result,
        embeddings,
        existing,
        existing_embs,
        subject_index=subject_index,
        speaker=speaker,
        updates_only=updates_only,
        fail_closed_probes=fail_closed_probes,
        outcome_out=outcome_out,
    )

    gathered = await _gather_writes(
        session, entry, result, plan.selections, supersede_ids, snapshot=snapshot, content=content
    )

    # hold the cross-process writer lock around the write phase
    # only. The LLM extraction and the §6.6 contradiction probes above ran
    # OUTSIDE it (the IN_PROGRESS-claim commit and the line-420 precheck
    # commit both released the SQLite write lock), so the lock is never held
    # across a network round-trip. We commit the particle writes here, under
    # the lock — releasing SQLite's write lock before the advisory lock — so
    # the caller's later commit is a no-op.
    # Waiting on the write lock can take as long as every other writer's write
    # phase, so end the reads above before it: a task queued on the lock must
    # not pin a pooled connection while it queues.
    await session.commit()
    async with db.write_lock(store_of(session)):
        tally = await _write_candidates(
            session,
            entry,
            snapshot_id,
            result,
            embeddings,
            plan,
            gathered,
            watermark=watermark,
            loaded_ids={p.id for p, _ in all_with_embs} | {p.id for p in existing},
            subject_index=subject_index,
            supersede_ids=supersede_ids,
            ext_agent=ext_agent,
            ext_ref=ext_ref,
            calibration=calibration,
            fail_closed_probes=fail_closed_probes,
        )
        await _finish_snapshot(
            session,
            entry,
            snapshot,
            extractor,
            reading,
            plan,
            tally,
            embeddings=embeddings,
            stance_specs=stance_specs,
            supersede_ids=supersede_ids,
            partial_policy=partial_policy,
            outcome_out=outcome_out,
            suppressed_ids_out=suppressed_ids_out,
            divergences_out=divergences_out,
        )
    return tally.written


async def _component_record(
    session: AsyncSession,
    tally: ComponentTally,
    *,
    extractor_id: str | None,
    entry_id: str,
    snapshot_id: str,
    carry_forward_ids: Sequence[str],
    own_partial: bool = False,
) -> ComponentRecord:
    """The component record this extraction stores on its snapshot.

    What the tally saw, plus the records of the snapshots any carried-forward
    claim was first extracted from. A carried claim now cites this
    snapshot too, but it was made under that earlier extraction's
    components, so a record of this pass alone would claim this snapshot never
    exercised them. A carried claim whose earlier snapshot has no record makes
    the result incomplete, which the selection rule treats as no record.

    ``own_partial`` says the snapshot already holds an earlier attempt's
    claims. Those are carried claims citing this snapshot
    itself, which the fold below skips, so the snapshot's own stored record is
    merged in instead. With no stored record the merge makes the result
    incomplete, the selection rule's conservative direction.
    """
    record = tally.record(extractor_id)
    if own_partial:
        stored_own = await get_extraction_component_records(session, [snapshot_id])
        record = record.merged(stored_own.get(snapshot_id))
    if not carry_forward_ids:
        return record
    carried = await get_particles_by_ids(session, list(dict.fromkeys(carry_forward_ids)))
    sources = {
        ref.snapshot_id
        for particle in carried.values()
        for ref in particle.provenance
        if ref.type is ProvenanceRefType.SOURCE
        and ref.corpus_entry_id == entry_id
        and ref.snapshot_id
        and ref.snapshot_id != snapshot_id
    }
    stored = await get_extraction_component_records(session, sources)
    for source in sorted(sources):
        record = record.merged(stored.get(source))
    return record


def _extracted_through(content: bytes, result: ExtractionResult, source_type: str) -> int:
    """The raw byte offset a read stopped at.

    The content's length, unless the call cap cut the read short.
    """
    if result.read_through is None:
        return len(content)
    is_markdown, mark_tools = source_text_flags(source_type)
    return raw_offset_for(
        content, result.read_through, is_markdown=is_markdown, mark_tools=mark_tools
    )


def _attach_speaker_subjects(
    result: ExtractionResult, entry: CorpusEntry, component_tally: ComponentTally
) -> int:
    """Give each first-person candidate of a persona source the speaker.

    A candidate from a persona source (``is_persona_source``; never a JOURNAL
    entry) whose content opens on a speaker reference and lists no name that
    folds onto the persona gains that reference as a subject. Recorded as the
    ``attach.speaker`` component, and the count is a quality note. Returns the
    number of candidates that gained the speaker.
    """
    cfg = get_config().subjects
    forms = speaker_forms(cfg)
    if not forms:
        return 0
    component_tally.declare([SPEAKER_COMPONENT])
    if entry.source_type in SPEAKER_EXCLUDED_SOURCE_TYPES or not is_persona_source(
        entry.source_type, entry.tags
    ):
        return 0
    component_tally.add(SPEAKER_COMPONENT, speaker_openers_digest(forms))
    names = persona_names(cfg)
    attached = sum(attach_speaker(c, forms, names) is not None for c in result.candidates)
    if attached:
        result.quality_notes.append(f"speaker subject attached to {attached} first-person claim(s)")
    return attached


async def _record_divergences(
    session: AsyncSession,
    gate: ObserverGate,
    divergent: Sequence[Sequence[Particle]],
    index_to_id: dict[int, str],
) -> int:
    """Write the ``CONTRADICTS`` edges for this pass's declined pairs."""
    pairs = [
        (index_to_id[i], others)
        for i, others in enumerate(divergent)
        if others and i in index_to_id
    ]
    if not pairs:
        return 0
    ids = {landed for landed, _ in pairs} | {o.id for _, others in pairs for o in others}
    status = {pid: p.status for pid, p in (await get_particles_by_ids(session, list(ids))).items()}
    written = 0
    for landed, others in pairs:
        if status.get(landed) is not Status.ACTIVE:
            continue
        standing = [o for o in others if o.id != landed and status.get(o.id) is Status.ACTIVE]
        written += await gate.record(session, landed, standing)
    return written


async def _read_confirmed_pairs(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot: Snapshot,
    content: bytes,
    result: ExtractionResult,
    selections: list[PairSelection],
    outcome_out: SnapshotOutcome | None,
) -> list[PairSelection]:
    """Gather 4 of the §6.6 pair selection: read each confirmed pair a second time.

    Gather, then read, then decide:

      - **Gather** (store and blob reads): each pair :func:`plan_readings`
        names. The existing claim's context is built as the census builds it
        (:func:`~particles.ingest.second_reading.claim_context`). The
        candidate is not stored yet, so its context comes from what extraction
        holds: the entry's name and source kind, the chunk the candidate was
        read from (windowed around both claims' words), and the snapshot's
        content date, else its capture time
        (:func:`~particles.ingest.second_reading.in_flight_context`).
      - **Read** (``llm.verification``), after the read transaction ends, so
        no pooled connection is held across the round trip.
      - **Decide** (pure): :func:`apply_readings`.

    A reading that fails keeps the signal of a pair whose existing claim came
    from this entry and drops a cross-entry pair's; both are
    counted in ``outcome_out.conflict_unread`` and disclosed in a quality note.
    """
    plans = [plan_readings(selection) for selection in selections]
    if not any(plans):
        return selections
    text = snapshot_text(content, entry.source_type)
    when = snapshot.content_published_at or snapshot.captured_at
    contexts = []
    for candidate, others in zip(result.candidates, plans, strict=True):
        pair_contexts = []
        for other in others:
            existing_ctx = await claim_context(session, other, candidate.content)
            candidate_ctx = in_flight_context(
                candidate.content,
                text=text,
                chunk_hash=candidate.chunk_hash,
                partner=other.content,
                source=source_name(entry.uri_r),
                source_type=entry.source_type,
                mutability=entry.mutability,
                when=when,
            )
            pair_contexts.append((other, existing_ctx, candidate_ctx))
        contexts.append(pair_contexts)
    # The readings are LLM round trips: end the gather's read transaction first.
    await session.commit()

    tallies: list[ReadingTally] = []
    out: list[PairSelection] = []
    for selection, pair_contexts in zip(selections, contexts, strict=True):
        readings: dict[str, PairReading] = {}
        same_entry: set[str] = set()
        for other, existing_ctx, candidate_ctx in pair_contexts:
            # The existing claim is A and the newcomer B, as the record names them.
            verdict = await read_pair(existing_ctx, candidate_ctx)
            readings[other.id] = PairReading(
                confirmed=None if verdict is None else verdict.contradicts,
                reading=reading_for(existing_ctx, candidate_ctx),
            )
            if entry.entry_id in _source_entry_ids(other):
                same_entry.add(other.id)
        decided, tally = apply_readings(selection, readings, same_entry)
        out.append(decided)
        tallies.append(tally)

    read = sum(t.read for t in tallies)
    cleared = sum(t.cleared for t in tallies)
    unread = sum(t.unread for t in tallies)
    if cleared or unread:
        note = second_reading_note(read, cleared, unread)
        result.quality_notes.append(note)
        log.info("Snapshot %s: %s", snapshot.snapshot_id, note)
    if outcome_out is not None:
        outcome_out.conflicts_read += read
        outcome_out.conflicts_cleared += cleared
        outcome_out.conflict_unread += unread
    return out


def _source_entry_ids(particle: Particle) -> set[str]:
    """The corpus entries a particle's SOURCE refs name."""
    return {
        r.corpus_entry_id
        for r in particle.provenance
        if r.type is ProvenanceRefType.SOURCE and r.corpus_entry_id
    }


def calibration_not_applied_note(reason: str) -> str:
    """The quality note for a run whose stored calibration was refused."""
    return f"calibration NOT APPLIED ({reason}); particles carry EXTRACTOR_DIRECT"


def second_reading_note(read: int, cleared: int, unread: int) -> str:
    """The quality note for a pass whose second readings changed or missed a verdict."""
    parts = [
        f"{cleared} of {read} probe-confirmed contradiction(s) not confirmed by a second reading"
    ]
    if unread:
        parts.append(
            f"{unread} unread (the reading failed; a same-entry pair kept the probe's signal)"
        )
    return "conflict reading: " + "; ".join(parts)


def _spoken_against(selections: Sequence[PairSelection]) -> frozenset[str]:
    """The earlier claims a reading of this pass spoke against.

    The existing side of every pair whose contradiction the probe confirmed
    (the primary pair, the extras and the declined pairs) or whose update
    reading answered ``CHANGES``. No verdict is reused as an answer to another
    question: a claim named here is only not asked whether the text still
    states it.
    """
    spoken: set[str] = set()
    for selection in selections:
        if selection.signal and selection.primary is not None:
            spoken.add(selection.primary.id)
        spoken.update(p.id for p in selection.extras)
        spoken.update(p.id for p in selection.declined)
        spoken.update(pid for pid, slot in selection.slots.items() if slot is SlotVerdict.CHANGES)
        spoken.update(selection.same_slot)
    return frozenset(spoken)


async def _record_carry_forward(
    session: AsyncSession, particle_ids: Sequence[str], entry_id: str, snapshot_id: str
) -> int:
    """Append a ref naming ``snapshot_id`` to each carried-forward particle.

    The appended ref copies the particle's latest ref to ``entry_id`` — its
    location and chunk hash are the chunk's, which is why it was carried — and
    names the re-observing snapshot. ``append_provenance_ref`` keeps it
    additive and idempotent: the earliest ref stays the decay anchor, the edge
    index gains no row, and ``confidence.value`` / ``asserted_at`` are untouched.
    Returns how many refs were added.
    """
    ids = list(dict.fromkeys(particle_ids))
    particles_by_id = await get_particles_by_ids(session, ids)
    added = 0
    for particle_id in ids:
        particle = particles_by_id.get(particle_id)
        if particle is None:
            continue
        ref = reobservation_ref(particle, entry_id, snapshot_id)
        if await append_provenance_ref(session, particle_id, ref):
            added += 1
    return added


async def _capture_url_mentions(session: AsyncSession, entry_id: str, content: bytes) -> None:
    """Harvest + persist every URL mentioned in a snapshot's content.

    The citation-signal capture path: all URLs mentioned anywhere in the source
    — comments and prose included, not just a post's primary link —
    are canonicalized and recorded against this source entry, idempotently. URLs
    already deposited are born bound to their entry, so only undeposited ones
    surface as suggestions. Gated by ``citation_signal.capture_enabled``.

    Best-effort and isolated: any failure (decode, parse, store) is logged and
    swallowed so a citation-signal hiccup never fails extraction itself.
    """
    if not get_config().citation_signal.capture_enabled:
        return
    try:
        urls = harvest_urls(content.decode("utf-8", errors="ignore"))
        if not urls:
            return
        deposited_map = await build_deposited_url_map(session)
        await record_url_mentions(
            session,
            source_entry_id=entry_id,
            canonical_urls=urls,
            deposited_map=deposited_map,
        )
    except Exception as exc:
        log.warning("URL-mention capture failed for entry %s: %s", entry_id, exc)


async def load_active_conflict_candidates(session: AsyncSession) -> list[EmbeddingPair]:
    """Load the §6.6 conflict-candidate set once for a batch of reconcile calls.

    The candidate set is every ACTIVE particle with an embedding, minus the
    DOCUMENT_META particles §6.6 ignores — exactly what
    :func:`reconcile_and_insert` would load per call. Pass the returned list as
    that function's ``candidate_cache`` for a batch written on one session
    with no commit between its items: the function maintains it in place as
    particles are written, so a batch of N runs **one** full-store scan
    instead of N (F4.3). A caller that commits between items (an interchange
    import) passes none, since other writers commit between them too; each
    gather then reads the process-wide candidate cache, which catches up from
    the change journal.

    The list is the caller's, but its particles are the candidate cache's
    (:mod:`particles.store.candidate_cache`), shared with every other reader
    in the process. The ladder only reads them and never returns one: a
    conflict's result is the new claim or its record (``conflict_plan``).
    """
    return [
        pair
        for pair in await load_active_candidates(session, min_confidence=0.0)
        if not _skips_conflict_resolution(pair[0].properties)
    ]


async def reconcile_and_insert(
    session: AsyncSession,
    particle: Particle,
    embedding: list[float] | None = None,
    *,
    candidate_cache: list[EmbeddingPair] | None = None,
    single_trust_order: bool | None = None,
    fail_closed: bool = False,
    append_provenance: bool = True,
) -> Particle | None:
    """Insert one particle into the current store, running the §6.6 ladder.

    Public seam for **non-snapshot** inserts — the interchange importer
    uses it so an imported claim reconciles against the target store
    exactly as a freshly extracted one would (import is a
    single-store write that runs §6.6). Re-embeds when no embedding is supplied
    (the embedding is derived, never carried in interchange). The INCONSISTENCY
    particle, when the ladder falls through, takes its provenance from the
    incoming particle's first ref.

    This is the **cross-entry write-time reconciliation** path (§1/§4):
    unlike :func:`extract_snapshot`, which scopes to the same corpus entry, the
    candidate set here is every ACTIVE particle in the store (similarity-gated
    in :func:`_find_conflict`), so contributions / imports reconcile against
    claims from *other* sources. Subject-scoped candidate retrieval for scale is
    deferred. The consensus-safe trust regime is resolved per store by
    the caller and passed as ``single_trust_order``;
    ``None`` falls back to the regime of the store ``session`` writes
    (``reconciliation_mode_for``; security review 2026-10-26-1, P30).
    ``fail_closed`` makes an unverifiable high-similarity pair
    quarantine instead of corroborate — the assertion pathway passes ``True``.

    ``candidate_cache`` lets a batch caller on one uncommitted session avoid
    the per-call full-store embedding scan that is O(N²) over a batch (F4.3):
    pass the list returned by :func:`load_active_conflict_candidates` and the
    gather searches it, and it is *maintained in place* (newly written ACTIVE
    particles are appended and trust-superseded ones removed), so later items
    in the same batch still reconcile against earlier ones. The apply never
    searches it: it re-reads the store (:func:`apply_reconcile`). When ``None``
    (the default, single-call path) the candidate set is loaded fresh.

    Returns the inserted / winning particle, or ``None`` when trust resolution
    kept the existing particle and dropped this one. When suppression
    fires — this exact claim is already ACTIVE with the same subjects and stance
    holder — the **existing** particle is returned with this call's provenance
    ref appended to it, which is what makes a repeated assertion idempotent
    rather than a second copy. ``append_provenance=False`` returns the existing
    particle unchanged instead: the interchange importer passes it, because a
    bundle's refs are origin metadata, and appending them would let a bundle
    choose which sources attest a belief this store already holds (security
    review 2026-10-25-2, R23).

    It runs :func:`gather_reconcile` and then :func:`apply_reconcile` on one
    session. A caller that holds the store's writer lock for the write runs
    them apart: the gather (the embedding and the ladder's model probes)
    before the lock, the apply under it.
    """
    gathered = await gather_reconcile(session, particle, embedding, candidate_cache=candidate_cache)
    return await apply_reconcile(
        session,
        particle,
        gathered,
        candidate_cache=candidate_cache,
        single_trust_order=single_trust_order,
        fail_closed=fail_closed,
        append_provenance=append_provenance,
    )


#: Whether a write may append its sources to an existing claim it restates.
#: An agent's write passes the check its other mutations pass; ``None`` is the
#: engine's own write, which records on any twin.
MayRecordOn = Callable[[Particle], Awaitable[bool]]


@dataclass(frozen=True)
class ReconcileGather:
    """What :func:`reconcile_and_insert` embeds, reads and asks before it writes.

    The gather of its gather / decide / apply (D2): the embedding, the
    §6.6 conflict candidate, and the probes' answers on it, none of which needs
    the store's writer lock. :func:`apply_reconcile` runs the conflict search
    again under the lock and acts on these answers only when it finds the same
    ACTIVE claim.
    """

    embedding: np.ndarray[Any, np.dtype[np.float32]] | None
    searched: bool
    """Whether the conflict search ran. A cheap rung (an exact duplicate, a
    retired twin, an unchecked claim) settled the particle without it."""
    conflict: Particle | None = None
    """The pair the ladder runs on, as the gather read it. On this path it is
    always the nearest claim the search found, or ``None`` when it found none."""
    probe: bool | None = False
    """The contradiction probe's answer on ``conflict``; ``None`` when it could
    not complete. A pair the update answer settled was not probed."""
    slot: SlotVerdict | None = None
    same_slot_update: bool = False
    exclude_ids: frozenset[str] = frozenset()
    """The ids the search left out (an explicit supersede's predecessor), left
    out again when the apply searches under the lock."""
    watermark: ConflictWatermark = None
    """The store's change marker, read before the search loaded its candidates."""
    neighbourhood: frozenset[str] = frozenset()
    """Every claim the search could have chosen: those at or above the lowest
    similarity floor it applies. The apply re-reads these and the claims
    changed since ``watermark``, never the whole store (AE5)."""


#: The store's change-journal marker a gather searched at (``read_head``), or
#: ``None`` where the store keeps no journal.
ConflictWatermark = tuple[int, bytes] | None


async def read_conflict_watermark(session: AsyncSession) -> ConflictWatermark:
    """The marker a conflict search records before it loads its candidates.

    Read before the candidates, so every claim committed after the load is
    named in the journal after the marker. ``None`` where the store keeps no
    change journal (not SQLite, or an unmigrated store).
    """
    if not await journal_installed(session):
        return None
    return await read_head(session)


async def search_store_under_lock(
    session: AsyncSession, watermark: ConflictWatermark, ids: Collection[str]
) -> tuple[list[EmbeddingPair], frozenset[str]] | None:
    """The §6.6 candidates a belief write searches again under the writer lock.

    Reads the store as it stands, bounded by what a gather already searched:
    the claims named in ``ids`` (the gather's neighbourhood and the pairs it
    acts on) and every claim the change journal names after ``watermark``,
    each kept only if it is ACTIVE now and takes part in §6.6. Returns those
    candidates and the ids changed since ``watermark``, or ``None`` when the
    journal cannot say what changed (no journal, or the marker is gone), and
    the caller must read the whole candidate set instead.

    Every belief writer's apply calls it with the writer lock held; the guard
    (``tests/test_writer_lock_guard.py``) checks that each one does (security
    review 2026-10-31-2, AE1, AE2, AE5, AE15).
    """
    if watermark is None:
        return None
    if await token_at(session, watermark[0]) != watermark[1]:
        return None
    changed = await changed_since(session, watermark[0], limit=JOURNAL_RETENTION)
    if changed is None:
        return None
    pairs = await get_active_particles_with_embeddings_by_ids(session, changed | set(ids))
    return (
        [pair for pair in pairs if not _skips_conflict_resolution(pair[0].properties)],
        frozenset(changed),
    )


async def _reconcile_embedding(
    particle: Particle, embedding: list[float] | None
) -> np.ndarray[Any, np.dtype[np.float32]] | None:
    if embedding is not None:
        return np.asarray(embedding, dtype=np.float32)
    batch = await _embed_batch_async([particle.content])
    emb = batch[0] if batch else None
    if emb is None:
        # same two failures as the extract path, on the write-time
        # reconciliation route (agent asserts, interchange import). There is
        # no ExtractResult to hang a quality note on here, so the log line is
        # the whole disclosure — make it name both halves.
        log.warning(
            "Reconciling %r without an embedding model: §6.6 conflict resolution "
            "skipped and the particle stored without an embedding, so it will not "
            "appear in semantic query, dedup or lint until re-extracted.",
            particle.content[:80],
        )
    return emb


async def _route_cheap_rungs(
    session: AsyncSession,
    particle: Particle,
    exclude_ids: frozenset[str] = frozenset(),
    *,
    carry_retraction: bool = True,
    may_record_on: MayRecordOn | None = None,
) -> tuple[Route, Particle | None, frozenset[str]]:
    """Route ``particle`` on the rungs above §6.6, before any conflict search.

    The one pure router the extract loop uses (D2), so "duplicate"
    means one thing on both write paths. The conflict search is the
    expensive gather, so it runs only when these rungs route to ``INSERT``.

    The third value is the ACTIVE exact twins ``may_record_on`` refuses. They
    are no suppression target, so the writer gets a belief of its own, and the
    caller leaves them out of the conflict search: a claim does not conflict
    with its own text.
    """
    duplicates, refused = DuplicateIndex(), frozenset[str]()
    if get_config().extraction.duplicate_suppression.enabled:
        duplicates = await build_duplicate_index(
            session, [particle.content], exclude_ids=exclude_ids
        )
        # One twin at a time, in the index's own order, until one may be
        # recorded on or none is left.
        while may_record_on is not None and (twin := duplicates.find(particle)) is not None:
            if await may_record_on(twin):
                break
            refused |= {twin.id}
            duplicates = await build_duplicate_index(
                session, [particle.content], exclude_ids=exclude_ids | refused
            )
    quarantine = get_config().extraction.retired_value_quarantine.enabled
    retired_values = (
        await build_retired_value_index(session, [particle.content])
        if quarantine
        else DuplicateIndex()
    )
    retractions = (
        await build_retraction_index(session, [particle.content])
        if quarantine
        else RetractionIndex()
    )
    retraction, covers = await _retraction_for(session, particle, retractions)
    route, target = route_particle(
        particle,
        duplicates=duplicates,
        retired_values=retired_values,
        conflict=None,
        retired_ids=frozenset(),
        retraction=retraction,
        # A caller that may not carry (a supersede, an import) holds a covered
        # copy for review instead.
        retraction_covers=covers and carry_retraction,
        retraction_hold=retractions.open_hold(particle),
    )
    return route, target, refused


async def _retraction_for(
    session: AsyncSession, particle: Particle, retractions: RetractionIndex
) -> tuple[Particle | None, bool]:
    """The explicit retraction ``particle`` restates, and whether its scope covers it.

    The match is on text and holder (§3); the copy's scope is
    read over every source it names, since its own snapshot is being written
    and is not an extracted generation yet (the reading the observer gate
    uses for a candidate). Read only on a match, which is rare.
    """
    retraction = retractions.find(particle)
    if retraction is None:
        return None, False
    copy = (await load_scopes(session, [particle], current_only=False))[particle.id]
    infixes = get_config().observer_scope.worktree_infixes
    return retraction.particle, retraction_carries(retraction.scope, copy, worktree_infixes=infixes)


async def _carry_retraction(session: AsyncSession, particle: Particle, retracted: Particle) -> None:
    """Record ``particle``'s sources on the explicitly retracted claim.

    One provenance ref per source, as on an ACTIVE twin, so a
    source adds one only when a new generation of it is extracted.
    """
    for ref in particle.provenance:
        await append_provenance_ref(session, retracted.id, ref)
    log.info(
        "Retraction carried: candidate restates retracted claim %s",
        retracted.id[:8],
    )


def _conflict_floor() -> float:
    """The lowest similarity at which :func:`_nearest_conflict` can choose a claim."""
    threshold = get_config().extraction.similarity_threshold
    update_cfg = get_config().reconciliation.update_supersession
    return min(threshold, update_cfg.subject_floor) if update_cfg.enabled else threshold


async def _nearest_conflict(
    session: AsyncSession,
    particle: Particle,
    emb: np.ndarray[Any, np.dtype[np.float32]] | None,
    pairs: Sequence[EmbeddingPair],
    exclude_ids: frozenset[str],
) -> tuple[Particle | None, frozenset[str]]:
    """The store-wide nearest claim, else the subject-keyed one: the §6.6 conflict search.

    Returns the claim, and the neighbourhood the search chose it from: every
    candidate at or above :func:`_conflict_floor`. Both searches choose only
    within it, so searching the neighbourhood alone finds the same claim.
    """
    if emb is None:
        return None, frozenset()
    floor = _conflict_floor()
    near = [
        (p, e)
        for p, e in pairs
        if p.id not in exclude_ids and e is not None and cosine_similarity(emb, e) >= floor
    ]
    existing = [p for p, _ in near]
    existing_embs = [e for _, e in near]

    generic = is_generic_claim(particle.content)
    conflict = _find_conflict(emb, existing, existing_embs, candidate_generic=generic)
    if conflict is None:
        # the subject-keyed search reaches this path too — an
        # agent's "the user lives in Denver" scores ~0.70 against its own
        # earlier "…Boston" and never cleared the 0.80 gate either.
        update_cfg = get_config().reconciliation.update_supersession
        speaker = await load_speaker_key(session) if update_cfg.enabled else None
        if update_cfg.enabled and particle_subject_ids(particle, speaker=speaker):
            index = SubjectIndex.build(near, speaker=speaker)
            nearest = index.candidates(
                particle_subject_ids(particle, speaker=speaker),
                emb,
                floor=update_cfg.subject_floor,
                limit=1,
                generic=generic,
            )
            conflict = nearest[0] if nearest else None
    return conflict, frozenset(p.id for p in existing)


async def gather_reconcile(
    session: AsyncSession,
    particle: Particle,
    embedding: list[float] | None = None,
    *,
    candidate_cache: list[EmbeddingPair] | None = None,
    exclude_ids: frozenset[str] = frozenset(),
    may_record_on: MayRecordOn | None = None,
) -> ReconcileGather:
    """Embed ``particle``, find its §6.6 conflict, and run the probes on it; write nothing.

    The half of :func:`reconcile_and_insert` that calls the embedding model
    and the ladder's contradiction and update probes, so it runs before the
    store's writer lock. ``exclude_ids`` are left out of the duplicate index
    and the conflict search: an explicit supersede passes the belief it is
    about to retire, which the apply retires before it writes.
    ``may_record_on`` is :func:`apply_reconcile`'s.
    """
    emb = await _reconcile_embedding(particle, embedding)
    route, _, refused = await _route_cheap_rungs(
        session, particle, exclude_ids, may_record_on=may_record_on
    )
    exclude_ids |= refused
    if route is not Route.INSERT:
        return ReconcileGather(embedding=emb, searched=False, exclude_ids=exclude_ids)

    watermark = await read_conflict_watermark(session)
    pairs = (
        candidate_cache
        if candidate_cache is not None
        else await load_active_conflict_candidates(session)
    )
    conflict, neighbourhood = await _nearest_conflict(session, particle, emb, pairs, exclude_ids)
    # This path's candidacy policy, stated as arguments (``ingest.pair_selection``):
    # one pair, always primary. No subject pool, no precondition pre-screen (the
    # ladder applies it) and no lineage filter. The probe keeps its tri-state for
    # the ladder, where ``fail_closed`` reads an incomplete probe as a signal.
    candidacy = CandidatePairs(nearest=conflict)
    # an agent's own earlier claim is asked the update question first,
    # as on every rung 2.5 route, unless that claim records a past value.
    slots: dict[str, SlotVerdict] = {}
    admitted: set[str] = set()
    if get_config().reconciliation.update_supersession.same_slot_admits:
        for other in plan_update_first(candidacy):
            if own_assertion_order(particle, other) is not None and admits_update_first(
                other.content
            ):
                admitted.add(other.id)
                verdict = await _has_update_signal(other.content, particle.content)
                if verdict is not None:
                    slots[other.id] = verdict
    probe_results: dict[str, bool | None] = {}
    for other, _role in plan_probes(candidacy, slots, admitted):
        probe_results[other.id] = await _has_contradiction_signal(particle.content, other.content)
    # an agent revising its own belief goes through rung 2.5 too, so
    # the pair is asked the update question when the carve-out could order it.
    confirmed = {pid: bool(p) for pid, p in probe_results.items()}
    for other in plan_update_probes(candidacy, confirmed, asked=admitted):
        if own_assertion_order(particle, other) is not None:
            verdict = await _has_update_signal(other.content, particle.content)
            if verdict is not None:
                slots[other.id] = verdict
    selection = select_pairs(candidacy, confirmed, slots, admitted)
    primary = selection.primary
    if primary is None:
        return ReconcileGather(
            embedding=emb,
            searched=True,
            exclude_ids=exclude_ids,
            watermark=watermark,
            neighbourhood=neighbourhood,
        )
    return ReconcileGather(
        embedding=emb,
        searched=True,
        conflict=primary,
        probe=probe_results.get(primary.id, False),
        slot=selection.slot_of(primary.id),
        same_slot_update=selection.same_slot_update(primary.id),
        exclude_ids=exclude_ids,
        watermark=watermark,
        neighbourhood=neighbourhood,
    )


async def apply_reconcile(
    session: AsyncSession,
    particle: Particle,
    gathered: ReconcileGather,
    *,
    candidate_cache: list[EmbeddingPair] | None = None,
    single_trust_order: bool | None = None,
    fail_closed: bool = False,
    append_provenance: bool = True,
    carry_retraction: bool = True,
    may_record_on: MayRecordOn | None = None,
) -> Particle | None:
    """Write ``particle`` on what :func:`gather_reconcile` found; calls no model.

    ``carry_retraction=False`` holds a copy of an explicitly retracted claim
    for review even where the retraction covers it, for a write
    whose particle must exist afterwards: an explicit supersede, whose
    predecessor is already retired, and an import, which appends no
    provenance. ``append_provenance=False`` implies it.

    ``may_record_on`` decides, for a writer with limited rights (an agent),
    whether this write may add its sources to an existing claim it restates.
    An ACTIVE twin it refuses is left as it is and the particle is stored
    beside it; a retracted or held twin it refuses is still returned, with
    nothing recorded on it (security review 2026-12-23-1, RD1).

    The half of :func:`reconcile_and_insert` that runs under the store's writer
    lock. It reads the cheap rungs again and runs the conflict search again (a
    store read, no model call), against the store as it stands and the
    particle's subjects as the caller resolved them under the lock, so a
    change another writer made since the gather is acted on. The search reads
    only the gather's neighbourhood and the claims changed since its watermark
    (:func:`search_store_under_lock`), each re-read for its current status, so
    the lock is never held across a store-wide load (security review
    2026-10-31-2, AE5); only a store whose change journal cannot say what
    changed is read whole. ``candidate_cache`` is maintained, never searched.
    The gathered probe answers are kept only when the search finds the same
    ACTIVE claim. When it finds another claim (one committed since the gather,
    or one the gathered conflict's retirement left nearest), the pair goes to
    the ladder with no probe and is quarantined, whether or not the caller is
    ``fail_closed`` (security review 2026-10-31-1, AD1, AD4;
    2026-10-31-2, AE1). When it finds none, the particle is inserted.
    """
    emb = gathered.embedding
    emb_list = emb.tolist() if emb is not None else None
    route, target, refused = await _route_cheap_rungs(
        session,
        particle,
        carry_retraction=carry_retraction and append_provenance,
        may_record_on=may_record_on,
    )
    if route is Route.UNCHECKED:
        # DOCUMENT_META and non-asserted never participate
        # in §6.6 (mirrors extract_snapshot). They are also excluded from the
        # conflict-candidate set, so neither is ever appended to ``candidate_cache``.
        validate_transition(None, particle.status)
        await insert_particle(session, particle, emb_list)
        return particle

    if route is Route.SUPPRESS:
        # without this rung an exact duplicate reaches the ladder,
        # finds no contradiction signal, returns CORROBORATES, and is written as
        # a second ACTIVE particle — which is why ``particle_assert`` was not
        # idempotent before this ADR.
        assert target is not None
        if append_provenance:
            for ref in particle.provenance:
                await append_provenance_ref(session, target.id, ref)
        log.info(
            "Duplicate suppressed: assertion already ACTIVE as %s",
            target.id[:8],
        )
        return target

    if route is Route.CARRY:
        # the operator retracted this exact text in a scope that
        # covers it. Mint nothing; the retracted claim takes the source.
        assert target is not None
        if may_record_on is None or await may_record_on(target):
            await _carry_retraction(session, particle, target)
        return target

    if route is Route.RETIRED_TWIN:
        # a re-asserted retired claim is held on both write paths.
        assert target is not None
        corpus_entry_id, snapshot_id, trigger_ref_type = _trigger_ref_for(particle)
        entry = (
            await get_entry(session, corpus_entry_id)
            if trigger_ref_type is ProvenanceRefType.SOURCE
            else None
        )
        return await _hold_retired_reassertion(
            session,
            particle,
            emb_list,
            target,
            corpus_entry_id=corpus_entry_id,
            snapshot_id=snapshot_id,
            trigger_ref_type=trigger_ref_type,
            domain=infer_domain(entry.source_type) if entry else None,
            record=may_record_on is None or await may_record_on(target),
        )

    # Search again under the lock: the store, and the subjects resolved under
    # it, may differ from what the gather read. The search reads the store as
    # it stands, never a list loaded before an earlier commit, and only the
    # gathered neighbourhood and what changed since (AE1, AE5): a claim retired
    # meanwhile is no longer ACTIVE there and is no partner (L10).
    gathered_ids = set(gathered.neighbourhood)
    if gathered.conflict is not None:
        gathered_ids.add(gathered.conflict.id)
    found = await search_store_under_lock(session, gathered.watermark, gathered_ids)
    pairs = found[0] if found is not None else await load_active_conflict_candidates(session)
    conflict, _ = await _nearest_conflict(
        session, particle, emb, pairs, gathered.exclude_ids | refused
    )
    probe, slot, same_slot_update = None, None, False
    probed = (
        gathered.searched
        and conflict is not None
        and gathered.conflict is not None
        and conflict.id == gathered.conflict.id
    )
    if probed:
        # The same ACTIVE claim the gather probed: its answers stand.
        probe, slot = gathered.probe, gathered.slot
        same_slot_update = gathered.same_slot_update
    route = Route.INSERT if conflict is None else Route.LADDER
    target = conflict
    if route is Route.INSERT:
        validate_transition(None, particle.status)
        await insert_particle(session, particle, emb_list)
        if candidate_cache is not None and emb is not None and particle.status == Status.ACTIVE:
            candidate_cache.append((particle, emb))
        return particle

    assert route is Route.LADDER and target is not None
    corpus_entry_id, snapshot_id, trigger_ref_type = _trigger_ref_for(particle)
    return await _resolve_conflict(
        session,
        particle,
        target,
        corpus_entry_id,
        snapshot_id,
        # A pair the update answer settled was not probed: no
        # contradiction signal, and rung 2.5 acts on the answer.
        probe=probe,
        candidate_cache=candidate_cache,
        new_embedding=emb,
        single_trust_order=single_trust_order,
        # A claim the gather never probed is held for review whatever the
        # caller's regime: it is never corroborated unprobed (AE1, AE4).
        fail_closed=fail_closed or not probed,
        trigger_ref_type=trigger_ref_type,
        allow_own_assertion_supersession=True,
        slot=slot,
        same_slot_update=same_slot_update,
        observer=await ObserverGate.open(session),
    )


def _find_conflict(
    candidate_emb: np.ndarray[Any, np.dtype[np.float32]] | None,
    existing: Sequence[Particle],
    existing_embs: Sequence[np.ndarray[Any, np.dtype[np.float32]] | None],
    candidate_stance_holder: str | None = None,
    candidate_generic: bool | None = None,
) -> Particle | None:
    """Return the most similar existing ACTIVE particle if similarity > threshold, else None.

    Pure / in-memory: takes the candidate's embedding (not the candidate
    particle) so it can be called during the pre-write precompute phase in
    :func:`extract_snapshot` before a particle object exists.

    ``candidate_stance_holder`` is the candidate's ``stance:holder`` (None when
    the candidate is not a stance). Stance §6.6 semantics: a stance
    never contradicts its target, and opposing stances by *different* holders
    never contradict — so a stance pairs for contradiction **only** with another
    stance of the *same* holder (the same-holder reversal, the one case §6.6
    catches when both are co-located in this entry). Different-holder and
    stance-vs-claim pairs are skipped before the signal probe.

    ``candidate_generic`` is whether the candidate's text is a generic claim
    (:func:`~particles.core.generics.is_generic_claim`), or ``None`` to skip
    the check. A generic and an instance claim are not an adjudicable pair,
    so an existing claim of the other kind is passed over and the
    next most similar claim is considered instead. The check runs only on a
    claim that would otherwise become the best match, so it costs a few regex
    passes per candidate, not one per stored claim.
    """
    if candidate_emb is None or not existing:
        return None

    best_sim = 0.0
    best_particle: Particle | None = None
    candidate_is_stance = candidate_stance_holder is not None

    for p, emb in zip(existing, existing_embs, strict=False):
        if emb is None:
            continue
        # non-truth-apt existing particles (opinions / feelings /
        # constitutive rules) are never §6.6 comparison pairs — there is no
        # shared truth to contradict, so don't even pay the LLM signal probe.
        if not is_truth_apt(p):
            continue
        # stance-aware candidacy. A stance only conflicts with a
        # same-holder stance; a stance never contradicts its target, and
        # different-holder stances never contradict each other.
        p_holder = stance_holder(p)
        p_is_stance = p_holder is not None
        if candidate_is_stance != p_is_stance:
            continue
        if candidate_is_stance and candidate_stance_holder != p_holder:
            continue
        # normalized cosine clamped to [0, 1] — the threshold below
        # (extraction.similarity_threshold) lives on this scale.
        sim = cosine_similarity(candidate_emb, emb)
        if sim > best_sim:
            # a generic never pairs with an instance claim.
            if candidate_generic is not None and is_generic_claim(p.content) != candidate_generic:
                continue
            best_sim = sim
            best_particle = p

    if best_sim >= get_config().extraction.similarity_threshold:
        return best_particle
    return None


# Attribution / quoting surface patterns. A claim that introduces another
# claim ("X quotes the claim that …", "according to X, …", "X says that …")
# sits one level above the underlying claim semantically but embeds near it
# textually — high cosine similarity with no actual disagreement. These
# patterns are checked case-insensitively against both sides of the pair.
_ATTRIBUTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(quotes?|cites?|references?|repeats?|paraphrases?)\b.*\bclaim\b", re.IGNORECASE),
    re.compile(r"\baccording to\b", re.IGNORECASE),
    re.compile(
        r"\b(says|argues|claims|states|writes|notes|observes|asserts|reports)\s+that\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bas (noted|stated|written|argued|observed) by\b", re.IGNORECASE),
)


def _is_attribution_paraphrase(content_a: str, content_b: str) -> bool:
    """Return True if either side reads as an attribution wrapping a quoted claim.

    Catches the canonical false-positive: "@X quotes the claim that …",
    "according to X, …", "X says that …". Such sentences embed the original
    claim near-verbatim, so cosine similarity is high, but they corroborate
    rather than contradict.
    """
    return any(pat.search(content_a) or pat.search(content_b) for pat in _ATTRIBUTION_PATTERNS)


#: The §6.6 probe's output budget. The reply is a one-sentence reason and a
#: verdict line (~60 tokens), but a thinking model spends its thinking from the
#: same budget: at 250, claude-haiku-5-5 returned no text at all on 2026-10-11
#: (see :data:`particles.llm.breaker.PROBE_MAX_TOKENS`). The verdict comes last,
#: so a reply cut at this budget has none and reads as a probe that did not
#: complete.
_CONTRADICTION_PROBE_MAX_TOKENS = PROBE_MAX_TOKENS

_VERDICT_LINE_RE = re.compile(r"^\W*VERDICT\W*:\W*(YES|NO)\W*$", re.IGNORECASE)
#: The update probe's request for a slot line. A scripted probe
#: (the rot and observer oracles) recognises the update prompt by it.
UPDATE_SLOT_REQUEST = "SLOT: CHANGES or SLOT: FIXED"
_SLOT_LINE_RE = re.compile(r"^\W*SLOT\W*:\W*(CHANGES|FIXED|NONE)\W*$", re.IGNORECASE)


#: The two claims a pair probe compares, each behind its own nonce fence. The
#: census probe and the second reading use the same labels and layout, so a
#: scripted provider reads every pair probe with one parser.
CLAIM_A_LABEL = "claim_a"
CLAIM_B_LABEL = "claim_b"


def _claim_pair_turn(content_a: str, content_b: str, nonce: str) -> str:
    """The user turn of a pair probe: both claims, fenced (security F3)."""
    return (
        f"Claim A:\n{fence(content_a, nonce, label=CLAIM_A_LABEL)}\n\n"
        f"Claim B:\n{fence(content_b, nonce, label=CLAIM_B_LABEL)}"
    )


def _fenced_system(instructions: str, nonce: str) -> str:
    return f"{instructions.rstrip()}\n\n{data_fence_instruction(nonce)}"


_CONTRADICTION_INSTRUCTIONS = (
    "Do the two claims in the user message contradict each other, so that both "
    "cannot be true at once? Claims that agree, are about different things, are "
    "paraphrases, or where one merely attributes, quotes, or restates the other do "
    "not contradict.\n\n"
    "Reply with exactly two lines and nothing else:\n"
    "REASON: <one sentence of at most 25 words naming the conflicting detail, "
    "or why there is none>\n"
    "VERDICT: YES or VERDICT: NO"
)


def _contradiction_prompt(
    content_a: str, content_b: str, *, nonce: str | None = None
) -> tuple[str, str]:
    """``(system, user)`` for the L-SEM-01-style contradiction probe (one source of truth).

    Shared with the reconcile sweep
    (:mod:`particles.operations.reconcile`), whose breaker-routed probe uses
    the same request through the ``operations._llm`` seam. The reply is a
    reason line then a final verdict line, the shape the lint probe uses, so
    :func:`_contradiction_verdict` never reads a verdict into a cut reply.

    Both claims are stored or deposited text, so the instructions stay in the
    system turn and each claim is fenced (security F3; an injected
    ``VERDICT: NO`` would otherwise suppress the INCONSISTENCY record).
    ``nonce`` is fixed only by :func:`contradiction_prompt_hash`; a real probe
    mints its own.
    """
    nonce = nonce or make_nonce()
    return (
        _fenced_system(_CONTRADICTION_INSTRUCTIONS, nonce),
        _claim_pair_turn(content_a, content_b, nonce),
    )


def contradiction_prompt_hash() -> str:
    """The §6.6 contradiction probe's prompt version.

    Rendered by :func:`_contradiction_prompt` itself over placeholder claims
    and nonce, so the key a remembered verdict is filed under cannot drift
    from the text.
    """
    return prompt_hash(*_contradiction_prompt("{claim_a}", "{claim_b}", nonce="{nonce}"))


#: The write path's contradiction probe as a rung of the contradiction ladder:
#: a different prompt from the census probe, so a different rung.
RECONCILE_PROBE_RUNG = "reconcile_probe"
#: The second reading, shared by extraction and the census.
SECOND_READING_RUNG = "second_reading"


def reconcile_probe_stamp() -> RungStamp:
    """The §6.6 contradiction probe's stamp, at its current prompt version."""
    return RungStamp(RECONCILE_PROBE_RUNG, contradiction_prompt_hash())


def second_reading_stamp() -> RungStamp:
    """The second reading's stamp, at its current prompt version."""
    return RungStamp(SECOND_READING_RUNG, second_reading_prompt_hash())


def update_decided_by(*, sourced: bool = True) -> str:
    """The rung a rung 2.5 retirement rests on: the update ladder's confirmation rung.

    ``sourced`` names which: the passage reading for every source-backed route,
    the claim-text reading for the assertion door.

    The ladder returns ``CHANGES`` only from its second reading, since a first
    ``CHANGES`` is always replaced by the confirmation rung's verdict
    (:func:`read_update_slot`), and every rung 2.5 door on every route
    (extraction, the assertion door, the extra pairs, the sweep, the
    paraphrase route) is gated on that ``CHANGES``
    (:func:`~particles.core.conflict_resolution.update_order_source`,
    :func:`~particles.ingest.pair_selection.select_pairs`), so every retirement
    rests on that rung. That holds for a pair settled on the update answer
    alone: ``same_slot_update`` is the ladder's own ``CHANGES`` on
    a pair asked the update question first, not a deterministic key, and what
    such a pair skipped is the contradiction probe. The dating and the ALEATORY
    condition rung 2.5 then applies are its conditions, not a rung of the
    update ladder, and are not named.
    """
    rung = UPDATE_PASSAGE_RUNG if sourced else UPDATE_SECOND_RUNG
    return str(RungStamp(rung, update_prompt_hash()))


def _outcome_decided_by(
    verdict: ConflictVerdict | None,
    *,
    probe: bool | None,
    reading: str | None,
    sourced: bool = True,
) -> str | None:
    """The rung a §6.6 outcome rests on, ``name@version``.

    A rung 2.5 retirement rests on the update ladder's confirmation rung,
    whether the pair came through the contradiction probe or was settled on
    the update answer alone (:func:`update_decided_by`); a rung-3 record on
    the second reading when one confirmed the pair, else on the probe's
    ``YES``. A forced record whose probe did not complete rests on no rung.
    """
    if verdict in (
        ConflictVerdict.UPDATE_SUPERSEDES,
        ConflictVerdict.UPDATE_SUPERSEDED_BY_EXISTING,
    ):
        return update_decided_by(sourced=sourced)
    if verdict is not ConflictVerdict.INCONSISTENT:
        return None
    if reading is not None:
        return str(second_reading_stamp())
    if probe is True:
        return str(reconcile_probe_stamp())
    return None


def _contradiction_verdict(reply: str) -> bool | None:
    """The verdict on the reply's final line, or ``None`` when it has no clear one.

    A reply cut at its budget has no verdict line, and a reply naming both
    verdicts or none is off protocol. Either is ``None``: the probe did not
    complete, and each caller applies its own fail-open or fail-closed rule.
    """
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
    verdicts = {m.group(1).upper() for line in lines if (m := _VERDICT_LINE_RE.match(line))}
    if len(verdicts) != 1 or not _VERDICT_LINE_RE.match(lines[-1]):
        return None
    return verdicts.pop() == "YES"


async def _llm_confirms_contradiction(content_a: str, content_b: str) -> bool | None:
    """Return True/False from the LLM, or None when the probe cannot complete.

    Mirrors the L-SEM-01 prompt in :mod:`particles.operations.lint`. A bool is a
    positive / negative judgement; ``None`` means the probe could not run (no
    client, API error, unparseable response). Callers choose how to treat
    ``None``: extraction maps it to "no contradiction" (fail-open, unchanged);
    the assertion pathway fails closed (quarantine + INCONSISTENCY).
    """
    system, prompt = _contradiction_prompt(content_a, content_b)
    try:
        from particles.llm import complete

        # The reconcile-ladder contradiction check is part of the semantic-lint
        # purpose: it mirrors the L-SEM-01 lint prompt.
        response = await complete(
            "semantic_lint", prompt, max_tokens=_CONTRADICTION_PROBE_MAX_TOKENS, system=system
        )
    except EgressRefused as exc:
        # A standing policy, not a failure: the caller's
        # fail-open / fail-closed rule applies as for any unverifiable pair, and
        # the posture report already says contradiction detection is off.
        log.debug("Contradiction probe not run: %s", exc)
        return None
    except Exception as exc:
        log.warning(
            "Contradiction confirmation LLM probe could not complete; "
            "caller decides fail-open vs fail-closed: %s",
            exc,
        )
        return None
    verdict = _contradiction_verdict(response)
    if verdict is None:
        log.warning(
            "Contradiction confirmation probe reply carried no usable verdict; "
            "caller decides fail-open vs fail-closed: %r",
            response[:200],
        )
    return verdict


async def _has_contradiction_signal(content_a: str, content_b: str) -> bool | None:
    """Return True/False, or None when the LLM probe cannot complete.

    High embedding similarity is *not* a contradiction signal on its own —
    paraphrases and attribution/quoting wrappers also embed near each other.
    The §6.6 ladder must not fire without positive confirmation.

    Order of checks (cheapest first):
      1. Attribution / quoting surface patterns → no contradiction (``False``).
      2. LLM contradiction check (L-SEM-01-style prompt) → ``True`` only on YES,
         ``False`` on NO, ``None`` if the probe could not run.
    """
    if _is_attribution_paraphrase(content_a, content_b):
        return False
    return await _llm_confirms_contradiction(content_a, content_b)


def _update_instructions(
    *,
    reported_change: bool = True,
    configuration: bool = False,
    bounded_lasting: bool = True,
) -> str:
    """The rung 2.5 update probe's trusted instructions (one source of truth).

    The contradiction probe asks whether two claims can both be true. Rung 2.5
    needs a narrower answer before it retires anything on a date: whether the
    later claim gives a new value for the **same slot** as the earlier one. The
    2026-09-27 Delhi scenario is the case the two questions part on: "the user
    has not yet found a regular place to eat" contradicts "Sandeep's Curry House
    is the user's favourite place to eat" on a literal reading, but it is not a
    new value for the favourite. Shared with the backlog sweep. The
    labels and the final verdict line are the contradiction probe's, so the rot
    oracle (``benchmark.rot.oracle``) answers both from one parser.

    A same-slot verdict also names the slot's kind. Only a slot that
    holds one value at a time and changes over time is updated by a later
    value. A fixed fact stated twice with different values (the Kawai ES110 at
    "$699 to $799" and then "$299"; "The Poison Tree" by Erin Kelly and then by
    Barbara Hambly, re-measurement) is a contradiction the later
    date does not settle. A claim that only records a past value gives the slot
    no new current value.

    Two clarifications ride on keywords, so the acceptance replay can
    measure each alone: ``reported_change`` says a claim
    reporting a change from one value to another gives the slot the new value
    whatever its tense, and ``configuration`` names a project's or system's
    current configuration as a slot that changes, keeping a product's stated
    price or specification fixed. Production calls take the defaults: the
    reported-change rule and the bounded-stay clarification on and the
    configuration family off, since the
    acceptance replays measured it lowering real updates and pulling claims
    that relied on an old setting into its slot.

    ``bounded_lasting`` says a claim limited to a period is replaced
    by a later claim reporting that the same place or arrangement has become
    lasting, once the change has happened, and that a decision or plan is not
    the change. On ``claude-sonnet-5-5`` a completed move read as no new value
    for the week-long trip it ended (0 of 12), because the
    lasting-against-period rule above separated the two. Shipped on by default
    after its acceptance replay (1.185.0).
    """
    past_value = (
        "- either claim only records a past value and no current one (was "
        "previously, used to, formerly): a statement about the past gives the "
        "slot no new value;\n"
        "- Claim A describes something that relied on the earlier value rather "
        "than stating the value itself (a setup step, a requirement, a limitation "
        "or a consequence of it): a change of the value is not a new value for "
        "it, even when Claim A names the earlier value.\n\n"
        "A claim that reports a change from one value to another (moved from A "
        "to B, switched from A to B, migrated to B, replaced A with B) gives the "
        "slot the new value B, whatever its tense: 'The user's manager was "
        "previously Tomasz' gives no new value, and 'The project was moved from "
        "MySQL to SQLite' gives the new value SQLite. It fills only the slot that "
        "states the value: 'The project was moved from Heroku to Fly.io' fills "
        "'The project is hosted on Heroku', and not 'Deploy the project with git "
        "push heroku main' or 'The project's logs are in the Heroku dashboard', "
        "which relied on the old host.\n\n"
        if reported_change
        else "- either claim only records a past value (was previously, used to, "
        "formerly): a statement about the past gives the slot no new value.\n\n"
    )
    configuration_changes = (
        " The current configuration of a project, service or system, as its own "
        "people choose and change it, is this kind too: which database, host, "
        "provider, CI system, framework or language version it uses, where it is "
        "deployed, which tools its team works with."
        if configuration
        else ""
    )
    stated_fixed = (
        " A product's price or specification as a vendor or reviewer states it is "
        "this kind even though the vendor can change it: a later statement of it "
        "is a second report, not a new choice."
        if configuration
        else ""
    )
    bounded_stay = (
        "A claim limited to a period (a trip, a visit, a contract, an interim role) "
        "says where someone is, or on what terms, for that period. When Claim A is "
        "limited to a period and Claim B reports that the same place or arrangement "
        "has become lasting, and the move or change has already happened, Claim B "
        "gives Claim A's slot a new value even though the place or party is the "
        "same. Living at the place of a stay replaces the stay: 'staying at a "
        "friend's flat in Lisbon for the summer' and then 'now rents their own flat "
        "in Lisbon'; 'covering the night shift this week' and then 'was moved to the "
        "night shift permanently'. A decision, acceptance or plan is not the change, "
        "since the stay may still be under way: 'has decided to settle in Lisbon' "
        "gives no new value. The reverse is not an update: a Claim B limited to a "
        "period never gives a new value for a lasting Claim A ('lives in Porto' and "
        "then 'is in Lisbon for a month').\n\n"
        if bounded_lasting
        else ""
    )
    return (
        "Claim A was stated first and Claim B later, by the same source. Do the "
        "two claims fill the same slot, meaning the same attribute of the same "
        "subject, with Claim B giving a different value for it?\n\n"
        "They do not when:\n"
        "- the claims are about different attributes, even of the same subject;\n"
        "- one states a lasting preference, evaluation or trait (a favourite, "
        "the best, what someone prefers or likes) and the other is limited to a "
        "period, place or situation (not yet, in a new city, this week, at the "
        "moment);\n"
        "- Claim B adds detail to Claim A, or narrows it, without giving a "
        "different value;\n"
        + past_value
        + "A change of home, job, diet, favourite or any other value is a different "
        "value for the same slot when Claim B states the new value. Words such as "
        "'now' or 'these days' that mark the change do not limit Claim B to a "
        "situation.\n\n"
        + bounded_stay
        + "When they do fill the same slot, also say what kind of slot it is:\n"
        "- CHANGES: the slot holds one value at a time and the value changes over "
        "time, so the later value replaces the earlier one. Facts about a "
        "person's own life are usually this kind: where they live or work, their "
        "manager, diet, favourite, what they own, use, read or are working on, "
        "what they pay for their own rent or subscription, a count or total of "
        "their own that grows." + configuration_changes + "\n"
        "- FIXED: once true, the value stays true, so two different values cannot "
        "both be right and the later statement is not more likely to be the right "
        "one. Facts about the world are usually this kind: who wrote, directed or "
        "narrated a work, when something was born, founded or released, what "
        "something is made of, a product's price, specification, playtime or "
        "capacity as stated, a rule or requirement as stated, whether something "
        "exists." + stated_fixed + "\n"
        "If you cannot tell which kind it is, answer FIXED.\n\n"
        "Reply with exactly three lines and nothing else:\n"
        "REASON: <one sentence of at most 25 words naming the slot, or why the "
        "claims fill different slots>\n"
        f"{UPDATE_SLOT_REQUEST}, or SLOT: NONE when they fill different slots\n"
        "VERDICT: YES or VERDICT: NO"
    )


def _update_prompt(
    earlier: str,
    later: str,
    *,
    nonce: str | None = None,
    reported_change: bool = True,
    configuration: bool = False,
    bounded_lasting: bool = True,
) -> tuple[str, str]:
    """``(system, user)`` for one reading of the update probe.

    The instructions (:func:`_update_instructions`, with the same switches) go
    in the system turn and both claims are fenced in the user turn (security
    F3): a verdict here can retire a claim, so a claim must not be able to
    answer for the model. Both readings build their own request, each with its
    own nonce. ``nonce`` is fixed only by :func:`update_prompt_hash`.
    """
    nonce = nonce or make_nonce()
    instructions = _update_instructions(
        reported_change=reported_change,
        configuration=configuration,
        bounded_lasting=bounded_lasting,
    )
    return _fenced_system(instructions, nonce), _claim_pair_turn(earlier, later, nonce)


#: The rule the source passage lets the confirmation reading apply (
#: §2), placed after the update instructions' opening paragraph. The wording
#: is the one the 2026-11-01 replay measured; a change to it is a new
#: measurement, not an edit.
_UPDATE_PASSAGE_RULE = (
    "Each claim comes with its source (a session transcript, or a note kept current), the "
    "source's date, and the passage the claim was extracted from. Read each claim in the light "
    "of its passage. Claim B gives the slot a new value only when its passage states that value "
    "as the current state of the slot in the source's own voice: the person speaking, or the "
    "assistant confirming what the person said. A value the passage shows only as something "
    "read or fetched (a file, a web page, a tool's output), quoted or pasted from another "
    "document, reported of someone else, or supposed (if, would, could) gives the slot no new "
    "value: answer as though Claim B said nothing about the slot."
)


def _update_passage_instructions() -> str:
    """The update instructions with the passage rule after their opening paragraph."""
    head, _, rest = _update_instructions().partition("\n\n")
    return f"{head}\n\n{_UPDATE_PASSAGE_RULE}\n\n{rest}"


def _passage_block(c: ClaimContext) -> str:
    return f"claim: {c.content}\n{source_line(c)}\npassage: {c.passage or '(not found)'}"


def _update_passage_prompt(
    earlier: ClaimContext, later: ClaimContext, *, nonce: str | None = None
) -> tuple[str, str]:
    """``(system, user)`` for the passage confirmation reading.

    The update question with each claim's source name, kind, date and the
    passage it was extracted from. The instruction rides the system turn;
    every claim, source line and passage is fenced behind the per-call nonce,
    as in the second reading of a contradiction. ``nonce`` is
    fixed only by :func:`update_prompt_hash`.
    """
    nonce = nonce or make_nonce()
    user = (
        f"Claim A:\n{fence(_passage_block(earlier), nonce, label=CLAIM_A_LABEL)}\n\n"
        f"Claim B:\n{fence(_passage_block(later), nonce, label=CLAIM_B_LABEL)}"
    )
    return _fenced_system(_update_passage_instructions(), nonce), user


#: Folded into the update-slot prompt hash: a verdict settled by two readings
#: is never confused with one cached under a single reading, and
#: a verdict confirmed on the passages never with one confirmed on the claim
#: texts alone.
UPDATE_SLOT_PROTOCOL = "second-reading:verification:passages"


def update_prompt_hash() -> str:
    """The update-slot probe's version: its prompts and its reading protocol."""
    template = ClaimContext(
        content="{claim}", source="{source}", date="{date}", passage="{passage}"
    )
    return prompt_hash(
        *_update_prompt("{earlier}", "{later}", nonce="{nonce}"),
        *_update_passage_prompt(template, template, nonce="{nonce}"),
        UPDATE_SLOT_PROTOCOL,
    )


def _slot_verdict(reply: str) -> SlotVerdict | None:
    """The update probe's three-way verdict, or ``None`` when the reply has no clear one.

    The final line is the verdict, read by :func:`_contradiction_verdict`. A
    ``NO`` is :attr:`~SlotVerdict.DIFFERENT` whatever the slot line says. A
    ``YES`` needs exactly one ``SLOT: CHANGES`` or ``SLOT: FIXED`` line: a
    same-slot verdict whose kind is missing, ``NONE`` or contradictory is
    off protocol, and reads as a probe that did not complete.
    """
    verdict = _contradiction_verdict(reply)
    if verdict is None:
        return None
    if not verdict:
        return SlotVerdict.DIFFERENT
    kinds = {
        m.group(1).upper()
        for line in reply.splitlines()
        if (m := _SLOT_LINE_RE.match(line.strip()))
    }
    if kinds == {"CHANGES"}:
        return SlotVerdict.CHANGES
    if kinds == {"FIXED"}:
        return SlotVerdict.FIXED
    return None


@dataclass(frozen=True)
class SlotReading:
    """The update probe's settled verdict, and the reading that decided it."""

    verdict: SlotVerdict | None
    """``None`` when the deciding reading could not complete: no update."""
    purpose: LLMPurpose
    """``semantic_lint`` when the first reading decided, ``verification`` when
    the second did. The update-slot ledger records the deciding model."""
    decided_by: RungStamp | None = None
    """The update ladder's rung that decided; ``None`` when every
    rung abstained."""


#: The update ladder's rungs (:func:`particles.core.ladders.update_ladder`): the
#: first reading, and the confirmation that reads the passages or, at the
#: assertion door, the claim texts.
UPDATE_FIRST_RUNG = "update_slot"
UPDATE_PASSAGE_RUNG = "update_slot_passage"
UPDATE_SECOND_RUNG = "update_slot_second"
UPDATE_CONFIRMING_RUNGS = frozenset({UPDATE_PASSAGE_RUNG, UPDATE_SECOND_RUNG})


def update_slot_ladder() -> Ladder[UpdatePair, UpdateVerdict]:
    """The update ladder at the update probe's current prompt version."""
    return update_ladder(update_prompt_hash())


def _as_update_verdict(verdict: SlotVerdict | None) -> UpdateVerdict:
    return UpdateVerdict.ABSTAIN if verdict is None else UpdateVerdict(verdict.value)


def _as_slot_verdict(verdict: UpdateVerdict) -> SlotVerdict | None:
    return None if verdict is UpdateVerdict.ABSTAIN else SlotVerdict(verdict.value)


async def _slot_call(
    request: tuple[str, str], purpose: LLMPurpose, budgets: list[int]
) -> SlotVerdict | None:
    """One reading of the slot question through the breaker seam.

    A reply with no usable verdict (cut at the budget, empty because a thinking
    model spent it all, or off protocol) is re-issued at the next budget, if
    any. A failed call (breaker open, network, refusal) is not retried.
    """
    system, prompt = request
    response = ""
    for attempt, max_tokens in enumerate(budgets):
        if attempt:
            if llm_circuit_open():
                break
            log.warning(
                "Update probe (%s) at max_tokens=%d carried no usable verdict; "
                "retrying once at %d (audit.verify_retry_max_tokens)",
                purpose,
                budgets[0],
                max_tokens,
            )
        reply = await _llm_call(
            prompt,
            max_tokens=max_tokens,
            system=system,
            purpose=purpose,
            empty_reply_as_text=len(budgets) > 1,
        )
        if reply is None:
            return None
        response = reply
        verdict = _slot_verdict(response)
        if verdict is not None:
            return verdict
    record_unusable_reply(f"update probe ({purpose})", response)
    return None


async def _llm_slot_verdict(earlier: str, later: str) -> SlotVerdict | None:
    """The update probe's first reading, on ``semantic_lint``.

    A reply cut off at the probe budget is asked once more at
    ``audit.verify_retry_max_tokens`` when that is the larger budget, as the
    second reading is: a model that writes a reason before its verdict
    (claude-haiku-5-5 did, on 2026-10-10, at 250 tokens) otherwise returns no
    verdict at all, which every route reads as no update. At the default
    budgets the probe's own (``PROBE_MAX_TOKENS``) already gives that room, and
    no retry is made.
    """
    budgets = [_CONTRADICTION_PROBE_MAX_TOKENS]
    retry = get_config().audit.verify_retry_max_tokens
    if retry > _CONTRADICTION_PROBE_MAX_TOKENS:
        budgets.append(retry)
    return await _slot_call(_update_prompt(earlier, later), "semantic_lint", budgets)


async def _first_slot_reading(pair: UpdatePair) -> UpdateVerdict:
    """The update ladder's first rung: one reading on ``semantic_lint``."""
    return _as_update_verdict(await _llm_slot_verdict(pair.earlier, pair.later))


def _verify_budgets() -> list[int]:
    # At ``audit.verify_max_tokens``, with one retry at
    # ``audit.verify_retry_max_tokens`` when that is larger (an
    # adaptive-thinking model spends its thinking from that budget).
    cfg = get_config().audit
    budgets = [cfg.verify_max_tokens]
    if cfg.verify_retry_max_tokens > cfg.verify_max_tokens:
        budgets.append(cfg.verify_retry_max_tokens)
    return budgets


def _log_unconfirmed(second: SlotVerdict | None, reading: str) -> None:
    if second is not SlotVerdict.CHANGES:
        log.info(
            "Update probe: the %s answered %s where the first said CHANGES; "
            "rung 2.5 does not retire",
            reading,
            "no verdict" if second is None else second.value,
        )


async def _second_slot_reading(pair: UpdatePair) -> UpdateVerdict:
    """The claim-text confirmation rung, on ``verification``: the assertion door's.

    An asserted claim has no source passage; its lineage is the asserter
    identity, so it is confirmed on the two claim texts.
    """
    second = await _slot_call(
        _update_prompt(pair.earlier, pair.later), "verification", _verify_budgets()
    )
    _log_unconfirmed(second, "second reading")
    return _as_update_verdict(second)


async def _passage_slot_reading(earlier: ClaimContext, later: ClaimContext) -> UpdateVerdict:
    """The passage confirmation rung, on ``verification``.

    The same question as the first reading, with each claim's source and the
    passage it was extracted from, so a value the newer passage shows only as
    tool output, a quotation or someone else's report gives the slot no new
    value. A newer claim whose passage cannot be read abstains, and the claim
    is kept: an abstaining confirmation is a failed second reading.
    A missing older passage reads ``(not found)``.
    """
    if not later.passage:
        log.info("Update probe: the newer claim's passage is unreadable; rung 2.5 keeps both")
        return UpdateVerdict.ABSTAIN
    second = await _slot_call(
        _update_passage_prompt(earlier, later), "verification", _verify_budgets()
    )
    _log_unconfirmed(second, "passage reading")
    return _as_update_verdict(second)


def _slot_availability() -> Availability:
    """The breaker as this module sees it, read before each rung."""
    return Availability(breaker_open=llm_circuit_open())


async def read_update_slot(
    earlier: str,
    later: str,
    *,
    contexts: tuple[ClaimContext, ClaimContext] | None = None,
) -> SlotReading:
    """The one update probe every rung 2.5 route asks.

    A ladder (:func:`update_slot_ladder`): the first reading on
    ``semantic_lint``, and a confirmation rung on ``verification`` that runs
    only on a first ``CHANGES`` and whose verdict replaces it, as the second
    reading of a contradiction replaces the probe's. Rung 2.5 therefore retires
    only on two ``CHANGES``. A first ``FIXED``, ``DIFFERENT`` or failed reading
    stands, with no second call. While the breaker is open a reading is not
    asked and abstains, which every caller reads as keep. Extraction, the
    assertion door, the nightly sweep, the paraphrase route and the backlog
    sweep all come here, so the port is asserted at this function.

    ``contexts`` is ``(earlier, later)`` with each claim's source and passage
    (:func:`~particles.ingest.second_reading.in_flight_context` for a
    candidate, :func:`~particles.ingest.second_reading.snapshot_claim_context`
    for a stored claim). Every source-backed route passes them, and the
    confirmation then reads the passages. The assertion door has
    no source passage and passes none: its confirmation reads the claim texts.
    """

    async def passage_reading(_pair: UpdatePair) -> UpdateVerdict:
        assert contexts is not None  # the rung applies only to a sourced pair
        return await _passage_slot_reading(*contexts)

    settled = await drive(
        update_slot_ladder(),
        UpdatePair(earlier, later, sourced=contexts is not None),
        {
            UPDATE_FIRST_RUNG: _first_slot_reading,
            UPDATE_PASSAGE_RUNG: passage_reading,
            UPDATE_SECOND_RUNG: _second_slot_reading,
        },
        availability=_slot_availability,
    )
    decided = settled.decided_by
    purpose: LLMPurpose = (
        "verification"
        if decided is not None and decided.name in UPDATE_CONFIRMING_RUNGS
        else "semantic_lint"
    )
    return SlotReading(_as_slot_verdict(settled.verdict), purpose, decided)


async def _has_update_signal(
    earlier: str,
    later: str,
    *,
    contexts: tuple[ClaimContext, ClaimContext] | None = None,
) -> SlotVerdict | None:
    """The update probe's settled verdict on whether ``later`` updates ``earlier``.

    Asked only of a pair the contradiction probe confirmed and rung 2.5 could
    otherwise act on. ``None`` means the deciding reading did not complete,
    which every caller reads as no update: the rung retires a claim, and the
    safe direction is to keep it. See :func:`read_update_slot`.
    """
    return (await read_update_slot(earlier, later, contexts=contexts)).verdict


def _trigger_ref_for(particle: Particle) -> tuple[str, str, ProvenanceRefType]:
    """``(corpus_entry_id, snapshot_id, trigger_ref_type)`` for a wrapper's trigger ref.

    The INCONSISTENCY wrapper's trigger ref points at the corpus entry that
    produced the conflicting candidate — the first SOURCE-typed ref. A derived
    particle has only PARTICLE-typed premise refs; its trigger is
    the particle itself, and the wrapper's trigger ref stays PARTICLE-typed so
    a particle id is never mislabelled as a corpus entry.
    """
    prov = next((r for r in particle.provenance if r.type is ProvenanceRefType.SOURCE), None)
    if prov is not None:
        return prov.corpus_entry_id, prov.snapshot_id or "", ProvenanceRefType.SOURCE
    return particle.id, "", ProvenanceRefType.PARTICLE


async def _hold_retired_reassertion(
    session: AsyncSession,
    particle: Particle,
    emb_list: list[float] | None,
    twin: Particle,
    *,
    corpus_entry_id: str,
    snapshot_id: str,
    domain: str | None,
    trigger_ref_type: ProvenanceRefType = ProvenanceRefType.SOURCE,
    record: bool = True,
) -> Particle:
    """Hold a candidate that re-asserts a judgment-retired claim.

    Two cases, by what ``twin`` is:

    * an **open hold** (``PROVENANCE_STALE`` / ``CONFLICT_PENDING`` — an
      ordinary §6.6 loser, or an earlier hold under this rung): the new observation is
      recorded on it (a provenance append, as for a suppression) and the hold is
      returned. No second record — a repeated reindex of an unchanged source is
      idempotent, and one review lifts every observation at once. With
      ``record=False`` (a writer that may not change the hold) it is returned
      as it is.
    * a **judgment-retired twin**: the candidate is stored in full, born
      quarantined, and an INCONSISTENCY record pairing the retired
      twin (A) with the held candidate (B) is written for Review, with the
      retired-value marker so PREFER_A reads as "the retirement stands" and
      PREFER_B as "lift it". The wrapper is returned.

    Nothing here touches the twin's status, its ``retired_at``, or the stored
    ``confidence.value`` of anything.
    """
    if is_pending_hold(twin):
        if not record:
            return twin
        for ref in particle.provenance:
            await append_provenance_ref(session, twin.id, ref)
        log.info(
            "Retired-value hold: candidate %r already held for review as %s; observation recorded",
            particle.content[:60],
            twin.id[:8],
        )
        return twin

    plan = plan_retired_hold(
        twin,
        particle,
        corpus_entry_id=corpus_entry_id,
        snapshot_id=snapshot_id,
        trigger_ref_type=trigger_ref_type,
        domain=domain,
    )
    held = await _apply_conflict_plan(session, plan, existing=twin, embedding=emb_list)
    assert held is not None
    return held


async def _restatement_judge_call(prompt: str, *, max_tokens: int, system: str) -> str | None:
    """The duplicate judge's model call for the restatement match.

    Deferred import: a test seam. Tests patch ``particles.llm.breaker._llm_call``,
    and a module-top binding would freeze the reference (tests/AGENTS.md
    § Mocking strategy).
    """
    from particles.llm.breaker import _llm_call

    return await _llm_call(prompt, max_tokens=max_tokens, system=system)


async def _restatement_slot(
    earlier: str,
    later: str,
    *,
    contexts: tuple[ClaimContext, ClaimContext] | None = None,
) -> UpdateGuard:
    """The update ladder's readings of a restatement pair (§2).

    ``any_changes`` is whether the first reading said ``CHANGES``: the second
    reading runs only then, so a settled verdict from the second rung means
    the first said it.
    """
    reading = await read_update_slot(earlier, later, contexts=contexts)
    first_changed = (
        reading.decided_by is not None and reading.decided_by.name in UPDATE_CONFIRMING_RUNGS
    )
    return UpdateGuard(
        verdict=reading.verdict,
        any_changes=first_changed or reading.verdict is SlotVerdict.CHANGES,
    )


async def _fold_restatement(
    session: AsyncSession, particle: Particle, earlier: Particle, snapshot_id: str
) -> None:
    """Fold a carried candidate into the earlier claim it restates.

    The candidate's provenance refs are appended to the earlier claim, as an
    exact-duplicate suppression appends them, and a reworded restatement leaves its
    wording as the ``restated_as`` annotation. ``content`` is never rewritten.
    """
    for prov_ref in particle.provenance:
        await append_provenance_ref(session, earlier.id, prov_ref)
    if normalize_content(particle.content) != normalize_content(earlier.content):
        await set_particle_property(
            session,
            earlier.id,
            RESTATED_AS_KEY,
            dict(restated_annotation(snapshot_id, particle.content)),
        )
    log.info(
        "Restatement carried: candidate folded into %s",
        earlier.id[:8],
    )


async def _apply_restatement_lineage(session: AsyncSession, earlier_id: str, new_id: str) -> bool:
    """Retire ``earlier_id`` by update in favour of ``new_id``.

    Only when both are still ``ACTIVE`` and the new claim names no
    predecessor yet: a pair rung 2.5 already settled in the write loop, a
    candidate folded or suppressed into another claim, or a quarantined
    candidate leaves nothing to do. Returns whether the retirement was written.
    """
    if new_id == earlier_id:
        return False
    found = await get_particles_by_ids(session, [earlier_id, new_id])
    earlier, new = found.get(earlier_id), found.get(new_id)
    if earlier is None or new is None:
        return False
    if earlier.status is not Status.ACTIVE or new.status is not Status.ACTIVE:
        return False
    if new.supersedes is not None:
        return False
    if not (is_extractor_asserted(earlier) and is_extractor_asserted(new)):
        # As in ``update_order``: a claim the operator or an agent asserted is
        # never replaced by a reading of its source (security review RC15). The
        # generation cascade still retires it, as a claim whose source moved on.
        return False
    if not await admits_retirement(
        session, source_entry_id(new), pair=(earlier_id, new_id), retired_id=earlier_id
    ):
        return False
    await update_particle_status(
        session, earlier_id, Status.PROVENANCE_STALE, StatusReason.SUPERSEDED_BY_UPDATE
    )
    await set_supersedes_if_unset(session, new_id, earlier_id)
    await _record_planned(
        session,
        plan_update_event(
            earlier_id,
            new_id,
            route=RESTATEMENT_ROUTE,
            decided_by=update_decided_by(),
            winner_entry_id=source_entry_id(new),
        ),
    )
    log.info(
        "Restatement lineage: %s superseded by %s",
        earlier_id[:8],
        new_id[:8],
    )
    return True


#: The ``route`` of an ``UPDATE_SUPERSESSION`` event the restatement lineage writes.
RESTATEMENT_ROUTE = "generation"


async def _record_planned(session: AsyncSession, event: PlannedEvent) -> None:
    """Record one :class:`~particles.ingest.conflict_plan.PlannedEvent`."""
    await record_event(
        session,
        actor=event.actor,
        event_type=event.event_type,
        reason=event.reason,
        refs=list(event.refs),
        payload=dict(event.payload),
    )


async def _apply_conflict_plan(
    session: AsyncSession,
    plan: ConflictWritePlan,
    *,
    existing: Particle,
    embedding: Any,
    candidate_cache: list[EmbeddingPair] | None = None,
    retired_out: set[str] | None = None,
    observer: ObserverGate | None = None,
) -> Particle | None:
    """Perform a :class:`~particles.ingest.conflict_plan.ConflictWritePlan`, in its order.

    Insert (a loser the ladder decided is born demoted), then demote
    the held row a winner retires, then the INCONSISTENCY record, the
    retirement and dropped-candidate events and the observer divergence.
    ``embedding`` is stored with the inserted row, and joins a batch caller's
    ``candidate_cache`` beside it (F4.3), so a later item in the batch
    reconciles against this verdict.
    """
    if plan.insert is not None:
        validate_transition(None, plan.insert.status)
        await insert_particle(
            session,
            plan.insert,
            _storable(embedding),
            born_demoted_by=plan.born_demoted_by,
        )
    if plan.demote is not None:
        demote_id, reason = plan.demote
        await update_particle_status(session, demote_id, Status.PROVENANCE_STALE, reason)
    if plan.wrapper is not None:
        validate_transition(None, Status.INCONSISTENCY)
        await insert_particle(session, plan.wrapper, domain_hint=plan.wrapper_domain_hint)
    for event in (plan.update_event, plan.retirement_event, plan.dropped_event):
        if event is not None:
            await _record_planned(session, event)
    if plan.record_divergence and observer is not None and plan.insert is not None:
        await observer.record(session, plan.insert.id, [existing])
    if plan.cache_drop_existing:
        if candidate_cache is not None:
            candidate_cache[:] = [pair for pair in candidate_cache if pair[0].id != existing.id]
        if retired_out is not None:
            retired_out.add(existing.id)
    if (
        plan.cache_add_new
        and plan.insert is not None
        and candidate_cache is not None
        and embedding is not None
    ):
        candidate_cache.append((plan.insert, embedding))
    if plan.log_message is not None:
        log.info(plan.log_message, *plan.log_args)
    return plan.result


async def _resolve_conflict(
    session: AsyncSession,
    new_particle: Particle,
    existing: Particle,
    corpus_entry_id: str,
    snapshot_id: str,
    *,
    probe: bool | None,
    candidate_cache: list[EmbeddingPair] | None = None,
    new_embedding: np.ndarray[Any, np.dtype[np.float32]] | None = None,
    single_trust_order: bool | None = None,
    fail_closed: bool = False,
    trigger_ref_type: ProvenanceRefType = ProvenanceRefType.SOURCE,
    allow_update_supersession: bool = False,
    allow_own_assertion_supersession: bool = False,
    slot: SlotVerdict | None = None,
    same_slot_update: bool = False,
    retired_out: set[str] | None = None,
    observer: ObserverGate | None = None,
    candidate_scope: BeliefScope | None = None,
    reading: str | None = None,
    revision_pair: bool = False,
    settled_out: list[str] | None = None,
) -> Particle | None:
    """Apply the §6.6 conflict-resolution ladder for one (existing, new) pair.

    Gather, decide, apply (D2):

      - **Gather** (here): the observer precondition, and, when
        :func:`~particles.core.conflict_resolution.needs_rung_inputs`, the
        rung inputs (the supersession prior, the Extension B trust scores with
        the URL baseline, the rung 2.5 order).
      - **Decide** (pure):
        :func:`~particles.core.conflict_resolution.decide_ladder` applies the
        overrides and the §6.4 verdict, and
        :func:`~particles.ingest.conflict_plan.plan_conflict_writes` maps the
        outcome to writes.
      - **Apply**: :func:`_apply_conflict_plan` performs them in plan order.

    ``probe`` is the contradiction probe (attribution pattern and LLM gate)
    the caller ran when it selected the pair (``ingest.pair_selection``),
    outside the write transaction (F4.3). It is tri-state: ``None`` means the
    probe could not complete, which only the ``fail_closed`` assertion pathway
    distinguishes from ``False``; extraction passes a bool.

    ``new_embedding`` is the candidate's embedding —
    stored alongside whichever row this verdict persists, and used with
    ``candidate_cache`` (when given) to mirror the write in place: the new
    particle is appended when it lands ACTIVE and a trust-superseded existing
    one removed, so a batch caller's later items reconcile against this
    verdict.

    ``allow_update_supersession`` lets rung 2.5 fire; only the
    extraction path passes it (never the assertion pathway), and it
    is further gated on ``reconciliation.update_supersession.enabled``.
    ``allow_own_assertion_supersession`` is the assertion pathway's own,
    narrower door: an agent's newer assertion supersedes its own
    earlier one, and nothing else.
    ``slot`` is the update probe's verdict on the pair. Neither
    door opens unless it is :attr:`~SlotVerdict.CHANGES`: a confirmed
    contradiction whose claims fill different slots is not an update, and one
    that gives a fixed slot two values is a contradiction no date settles.
    Both fall through to rung 3.
    ``same_slot_update`` says the pair was asked the update question first and
    it settled ``CHANGES``: rung 2.5 may then act with no
    contradiction signal, since its evidence is the same-slot check.
    ``retired_out`` (when given) collects the id of an existing particle this
    verdict demoted, so a caller reconciling several claims in one pass never
    offers — or demotes — it twice.

    ``observer`` is the precondition, checked here before any rung,
    so it covers every route that reaches the ladder.
    A pair another project observes is **declined**: the candidate is written
    ``ACTIVE`` beside the existing claim, and a confirmed contradiction is
    recorded as ``CONTRADICTS``. A global existing claim contested by a
    project's candidate skips rung 2.5 and falls through to ``INCONSISTENT``.
    ``candidate_scope`` is the candidate's scope when the caller already has it
    (extraction: the entry's); otherwise it is read from the candidate's refs.
    ``reading`` is the instruction a second reading confirmed ``probe`` under
    (extraction only); a rung-3 record carries it as
    ``conflict:reading``.
    ``revision_pair`` says ``existing`` is stated only by an earlier
    generation of the candidate's own MUTABLE entry, which the candidate's
    generation does not restate (extraction only). Rung 3 then
    does not apply: an ``INCONSISTENT`` verdict is written as ``CORROBORATES``,
    the candidate ``ACTIVE``, and the cascade retires ``existing``; rung 2.5
    takes the candidate as the newer claim. ``settled_out`` (when given)
    collects ``existing``'s id for each pair settled that way.

    Returns:
      - The winning Particle (inserted as ACTIVE) if trust resolution prefers
        the new candidate.
      - ``None`` if trust resolution prefers the existing particle (the
        new candidate is dropped without insertion).
      - The new candidate Particle (inserted as ACTIVE) if the
        contradiction-signal gate exonerated the pair.
      - The INCONSISTENCY particle (inserted) if the conflict fell through
        to rung 3. The losing candidate is additionally persisted as a real
        particle born quarantined — ``PROVENANCE_STALE`` with
        ``status_reason = CONFLICT_PENDING`` — so Review can
        recover it and the wrapper's B ref resolves.
    """
    # the observer precondition, a property of the pair (it does
    # not depend on the probe), checked once here before any rung.
    precondition = PairPrecondition.RECONCILE
    if observer is not None and observer.engaged:
        scope = (
            candidate_scope
            if candidate_scope is not None
            else await observer.candidate_scope(session, new_particle)
        )
        precondition = await observer.verdict(session, scope, existing)

    # The effective trust regime, resolved before
    # the rung inputs: the attribution requirement keys on it —
    # in a ``multi`` store an anonymous lineage is not one principal.
    effective_single = effective_single_trust_order(
        single_trust_order, get_config().reconciliation_mode_for(store_of(session))
    )

    # Gather the rung inputs only when the ladder can consult them. The domain
    # read here is also the INCONSISTENCY record's ``domain_hint`` (the
    # Extension B cascade).
    domain: str | None = None
    rung_inputs: RungInputs | None = None
    # an update answer acts alone only on a pair the precondition
    # reconciles; a declined or contested pair is decided as before.
    same_slot_update = same_slot_update and precondition is PairPrecondition.RECONCILE
    if needs_rung_inputs(
        probe,
        fail_closed=fail_closed,
        precondition=precondition,
        same_slot_update=same_slot_update,
    ):
        rung_inputs, domain = await _gather_rung_inputs(
            session,
            new_particle,
            existing,
            corpus_entry_id,
            snapshot_id,
            order_source=update_order_source(
                allow_update=allow_update_supersession
                and get_config().reconciliation.update_supersession.enabled,
                allow_own_assertion=allow_own_assertion_supersession,
                forced=forces_inconsistent(
                    probe, fail_closed=fail_closed, precondition=precondition
                ),
                slot=slot,
            ),
            effective_single=effective_single,
            revision_pair=revision_pair,
        )

    outcome = decide_ladder(
        existing,
        new_particle,
        probe=probe,
        fail_closed=fail_closed,
        precondition=precondition,
        rung_inputs=rung_inputs,
        single_trust_order=effective_single,
        trust_differential_threshold=get_config().trust.differential_threshold,
        same_slot_update=same_slot_update,
    )
    if revision_pair and (settled := settle_by_generation(outcome)) is not None:
        # the generation, not the ladder, says which version is
        # operative (techspec §7.4). No record, quarantine or dropped event.
        outcome = settled
        if settled_out is not None:
            settled_out.append(existing.id)
        log.info(
            "Revision pair: %s is stated only by an earlier generation of this "
            "entry; the new claim is written ACTIVE and the cascade retires it",
            existing.id[:8],
        )
    plan = plan_conflict_writes(
        outcome,
        new_particle,
        existing,
        corpus_entry_id=corpus_entry_id,
        snapshot_id=snapshot_id,
        trigger_ref_type=trigger_ref_type,
        scores=(
            (rung_inputs.trust_score_new, rung_inputs.trust_score_existing)
            if rung_inputs is not None
            else (None, None)
        ),
        domain=domain,
        reading=reading,
        decided_by=_outcome_decided_by(
            outcome.verdict,
            probe=probe,
            reading=reading,
            sourced=not allow_own_assertion_supersession,
        ),
    )
    return await _apply_conflict_plan(
        session,
        plan,
        existing=existing,
        embedding=new_embedding,
        candidate_cache=candidate_cache,
        retired_out=retired_out,
        observer=observer,
    )


async def _gather_rung_inputs(
    session: AsyncSession,
    new_particle: Particle,
    existing: Particle,
    corpus_entry_id: str,
    snapshot_id: str,
    *,
    order_source: UpdateOrderSource | None,
    effective_single: bool,
    revision_pair: bool = False,
) -> tuple[RungInputs, str | None]:
    """Read the §6.4 rung inputs for a signalled pair, and the candidate's domain.

    A staged gather: the supersession prior only when enabled, the trust
    scores from the Extension B layered lookup (the URL baseline as
    fallback), and the rung 2.5 order from whichever source applies. On a
    revision pair the order's direction is the generation's.
    """
    existing_source_ref = next(
        (ref for ref in existing.provenance if ref.type == ProvenanceRefType.SOURCE),
        None,
    )
    existing_entry_id = existing_source_ref.corpus_entry_id if existing_source_ref else None
    existing_snapshot_id = existing_source_ref.snapshot_id if existing_source_ref else None

    # cap. 2: document-supersession prior. Resolve whether either
    # side's provenance corpus entry (transitively) supersedes the other's,
    # so rung 1.5 can prefer the superseding document's claim. Gated by
    # config; needs the existing particle's source entry to compare against.
    new_supersedes_existing = False
    existing_supersedes_new = False
    if get_config().document_supersession.enabled and existing_entry_id:
        from particles.corpus.supersession import entry_supersedes

        new_supersedes_existing = await entry_supersedes(
            session,
            superseding_entry_id=corpus_entry_id,
            superseded_entry_id=existing_entry_id,
        )
        existing_supersedes_new = await entry_supersedes(
            session,
            superseding_entry_id=existing_entry_id,
            superseded_entry_id=corpus_entry_id,
        )
        if new_supersedes_existing and await restored_to_hold(session, existing.id):
            # A claim the operator restored ruling both hold is not retired by
            # a replacement on any route, a superseding document's included;
            # the pair continues down the ladder.
            new_supersedes_existing = False
    new_entry = await get_entry(session, corpus_entry_id)
    existing_entry = await get_entry(session, existing_entry_id) if existing_entry_id else None
    domain = infer_domain(new_entry.source_type) if new_entry else None

    # §6.4 AUTHOR tier inputs — each side's author_id from its SOURCE
    # snapshot, read off the entries already fetched above.
    new_author_id = _snapshot_author_id(new_entry, snapshot_id)
    existing_author_id = _snapshot_author_id(existing_entry, existing_snapshot_id)

    # Trust scores are only consulted if neither particle is ALEATORY,
    # but resolving them unconditionally keeps the call shape simple and
    # the result is just dropped on the ALEATORY path inside
    # resolve_conflict(). The update order below is gathered either way:
    # rung 2.5 reads the newer side only.
    score_new, score_existing = await _resolve_trust_scores(
        session,
        domain,
        new_entry_id=corpus_entry_id,
        new_source_type=new_entry.source_type if new_entry else "",
        new_uri=new_entry.uri_r if new_entry else None,
        new_author_id=new_author_id,
        existing_entry_id=existing_entry_id,
        existing_source_type=existing_entry.source_type if existing_entry else "",
        existing_uri=existing_entry.uri_r if existing_entry else None,
        existing_author_id=existing_author_id,
    )

    # rung 2.5 input; ``None`` unless the pair qualifies (see
    # :func:`particles.ingest.update_supersession.update_order`).
    order: int | None = None
    if order_source is UpdateOrderSource.UPDATE:
        # A claim re-observed since its first extraction carries the date
        # of that latest observation (folds the
        # repeat into this same particle, in a later entry).
        existing_latest = await latest_source_interval(session, existing)
        order = update_order(
            new_particle,
            new_entry,
            snapshot_id,
            existing,
            existing_entry,
            existing_snapshot_id,
            require_attribution=not effective_single,
            existing_interval=existing_latest,
        )
        if revision_pair:
            order = generation_order(order)
        if order is not None and not await admits_retirement(
            session,
            corpus_entry_id if order > 0 else existing_entry_id,
            pair=(new_particle.content, existing.id),
            retired_id=existing.id if order > 0 else None,
        ):
            # past the winning entry's bound, the pair is rung 3's.
            order = None
    elif order_source is UpdateOrderSource.OWN_ASSERTION:
        # the assertion pathway's one carve-out — an agent
        # revising its own earlier assertion.
        order = own_assertion_order(new_particle, existing)

    return (
        RungInputs(
            new_supersedes_existing=new_supersedes_existing,
            existing_supersedes_new=existing_supersedes_new,
            trust_score_new=score_new,
            trust_score_existing=score_existing,
            update_order=order,
        ),
        domain,
    )


def _storable(embedding: Any) -> list[float] | None:
    """An embedding in storable form; a mocked model may yield plain lists."""
    if embedding is None:
        return None
    if hasattr(embedding, "tolist"):
        return list(embedding.tolist())
    return list(embedding)


async def _gather_candidate_pairs(
    session: AsyncSession,
    candidates: Sequence[CandidateParticle],
    embeddings: Sequence[Any],
    existing: Sequence[Particle],
    existing_embs: Sequence[np.ndarray[Any, np.dtype[np.float32]] | None],
    *,
    subject_index: SubjectIndex | None,
    speaker: SpeakerKey | None,
    gate: ObserverGate,
    candidate_scope: BeliefScope | None,
    entry: CorpusEntry,
    snapshot_id: str,
    updates_only: bool,
    entries: dict[str, CorpusEntry | None],
) -> list[CandidatePairs]:
    """Gather 1 of the §6.6 pair selection: every existing claim each candidate could pair with.

    Three stages, each a batch over the whole pass:

      1. per candidate, the same-entry nearest claim (pure over the loaded
         embeddings) and, when the candidate is eligible for the
         subject-keyed search, its read-only subject ids and the pool (the
         nearest claim excluded);
      2. one ``gate.prime`` over every pairable claim, then the
         precondition of each (a no-op until the store is rescoped);
      3. in a ``multi`` store only, whether rung 2.5 could act on each pool
         member the precondition does not decline.

    ``entries`` collects the corpus entries stage 3 reads.
    """
    update_cfg = get_config().reconciliation.update_supersession
    about_ids: dict[str, str | None] = {}
    found: list[tuple[Particle | None, list[Particle]]] = []
    resolution = await _entry_resolution(session, entry)
    for i, candidate in enumerate(candidates):
        if _skips_conflict_resolution(candidate.properties):
            found.append((None, []))
            continue
        cand_emb = embeddings[i] if i < len(embeddings) else None
        holder = holder_from_properties(candidate.properties)
        generic = is_generic_claim(candidate.content)
        nearest = _find_conflict(
            cand_emb,
            existing,
            existing_embs,
            candidate_stance_holder=holder,
            candidate_generic=generic,
        )
        pool: list[Particle] = []
        if (
            subject_index is not None
            and cand_emb is not None
            and holder is None
            and candidate.assertion_modality == AssertionModality.FALSIFIABLE
        ):
            subject_ids = await _candidate_subject_ids_readonly(
                session,
                candidate,
                about_ids,
                source_type=entry.source_type,
                source_tags=entry.tags,
                qualified=qualified_contexts(candidate, entry.tags, entry.uri_r, entry.source_type),
                speaker=speaker,
                resolution=resolution,
            )
            if subject_ids:
                pool = subject_index.candidates(
                    subject_ids,
                    cand_emb,
                    floor=update_cfg.subject_floor,
                    limit=update_cfg.max_candidates,
                    skip_ids=() if nearest is None else (nearest.id,),
                    generic=generic,
                )
        found.append((nearest, pool))

    precondition: dict[str, PairPrecondition] = {}
    if candidate_scope is not None:
        pairable = [p for nearest, pool in found for p in ([nearest] if nearest else []) + pool]
        await gate.prime(session, pairable)
        for other in pairable:
            precondition[other.id] = await gate.verdict(session, candidate_scope, other)

    out: list[CandidatePairs] = []
    for candidate, (nearest, pool) in zip(candidates, found, strict=True):
        can_update: dict[str, bool] | None = None
        if updates_only:
            can_update = {
                other.id: await _pair_can_update(
                    session, entry, snapshot_id, candidate, other, entries
                )
                for other in pool
                if precondition.get(other.id) is not PairPrecondition.DECLINE
            }
        out.append(
            CandidatePairs(
                nearest=nearest,
                subject_pool=tuple(pool),
                precondition=precondition,
                can_update=can_update,
            )
        )
    return out


async def _probe_pairs(
    content: str,
    planned: Sequence[tuple[Particle, PairRole]],
    *,
    unverified_out: set[str] | None = None,
) -> dict[str, bool]:
    """Gather 2 of the §6.6 pair selection: exactly the probes ``plan_probes`` named.

    Extraction is fail-open: a probe that could not complete (``None``) reads
    as no contradiction. The assertion pathway fails closed instead,
    and keeps the tri-state (``reconcile_and_insert``). ``unverified_out``
    collects the ids whose probe could not complete, for a fail-closed
    extraction; the returned map is unchanged either way.
    """
    results: dict[str, bool] = {}
    for other, _role in planned:
        verdict = await _has_contradiction_signal(content, other.content)
        if verdict is None and unverified_out is not None:
            unverified_out.add(other.id)
        results[other.id] = bool(verdict)
    return results


async def _pair_can_update(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot_id: str,
    candidate: CandidateParticle,
    other: Particle,
    entries: dict[str, CorpusEntry | None],
) -> bool:
    """Whether rung 2.5 could act on this cross-entry pair.

    Asked only where the trust rung is off (a ``multi`` store), so a pair the
    update rung cannot settle has no outcome but a review item.
    """
    order = await _pair_update_order(
        session, entry, snapshot_id, candidate, other, entries, require_attribution=True
    )
    return order is not None


@dataclass(frozen=True)
class _CandidateSource:
    """What extraction holds to build a candidate's passage context.

    The same view the second reading of a contradiction takes
    (:func:`_read_confirmed_pairs`): the snapshot's extractor-view text, and
    its content date, else its capture time.
    """

    entry: CorpusEntry
    text: str
    when: datetime | None

    def context(self, content: str, chunk_hash: str | None, partner: str) -> ClaimContext:
        """The candidate's context, windowed around its words and its partner's."""
        return in_flight_context(
            content,
            text=self.text,
            chunk_hash=chunk_hash,
            partner=partner,
            source=source_name(self.entry.uri_r),
            source_type=self.entry.source_type,
            mutability=self.entry.mutability,
            when=self.when,
        )

    async def pair(
        self,
        session: AsyncSession,
        content: str,
        chunk_hash: str | None,
        stored: Particle,
        *,
        candidate_later: bool,
    ) -> tuple[ClaimContext, ClaimContext]:
        """``(earlier, later)`` contexts of the candidate and a stored claim (reads the store)."""
        held = await snapshot_claim_context(session, stored, content)
        fresh = self.context(content, chunk_hash, stored.content)
        return (held, fresh) if candidate_later else (fresh, held)


async def _probe_update_slots(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot_id: str,
    candidate: CandidateParticle,
    confirmed: Sequence[Particle],
    entries: dict[str, CorpusEntry | None],
    *,
    require_attribution: bool,
    admitted_out: set[str] | None = None,
    revision: Collection[str] = frozenset(),
    known: Mapping[tuple[str, str], SlotVerdict | None] | None = None,
    source: _CandidateSource | None = None,
) -> dict[str, SlotVerdict]:
    """Gather 3 of the §6.6 pair selection: the update probe on each datable pair.

    ``confirmed`` is :func:`~particles.ingest.pair_selection.plan_update_probes`'
    list, or, with ``admitted_out``, :func:`~particles.ingest.pair_selection.plan_update_first`'s:
    then a pair whose earlier claim records a past value is not
    asked (:func:`~particles.ingest.pair_selection.admits_update_first`), and
    the id of every pair asked goes into ``admitted_out``.

    Each pair is dated first, as rung 2.5 would date it; a pair it cannot
    order gets no verdict (rung 2.5 cannot fire on it anyway, so the question
    would be pure spend). The rest are asked with the earlier claim first, so
    the probe reads the direction the rung would retire in. Runs outside the
    write lock, like the contradiction probe (F4.3). A pair whose probe did not
    complete gets no verdict, which keeps rung 2.5 off it. A pair whose
    existing claim is in ``revision`` is asked with the candidate as the later
    claim, the direction rung 2.5 will take on it. ``known``
    holds the readings the restatement match already took, by ``(earlier,
    later)`` text, so a pair it asked is not asked again.
    ``source`` gives the confirmation each claim's passage.
    """
    slots: dict[str, SlotVerdict] = {}
    for other in confirmed:
        order = await _pair_update_order(
            session,
            entry,
            snapshot_id,
            candidate,
            other,
            entries,
            require_attribution=require_attribution,
        )
        # The dating read opened a transaction; end it before any LLM
        # round-trip (this one, or the next candidate's probes) so the
        # connection goes back to the pool.
        if order is not None and other.id not in revision:
            # a pair past the winning entry's bound is not asked
            # the update question, so the contradiction probe and rung 3 take it.
            winner_entry_id = entry.entry_id if order > 0 else source_entry_id(other)
            if not await admits_retirement(
                session,
                winner_entry_id,
                pair=(candidate.content, other.id),
                retired_id=other.id if order > 0 else None,
            ):
                order = None
        await session.commit()
        if order is None:
            continue
        if other.id in revision:
            order = 1
        earlier, later = (
            (other.content, candidate.content) if order > 0 else (candidate.content, other.content)
        )
        if admitted_out is not None:
            if not admits_update_first(earlier):
                continue
            admitted_out.add(other.id)
        if known is not None and (earlier, later) in known:
            verdict = known[(earlier, later)]
        else:
            contexts = None
            if source is not None:
                contexts = await source.pair(
                    session,
                    candidate.content,
                    candidate.chunk_hash,
                    other,
                    candidate_later=order > 0,
                )
                # The passage read opened a transaction; end it before the call.
                await session.commit()
            verdict = await _has_update_signal(earlier, later, contexts=contexts)
        if verdict is None:
            continue
        slots[other.id] = verdict
        if verdict is SlotVerdict.DIFFERENT:
            log.info(
                "Update probe: %s and the candidate fill different slots; "
                "rung 2.5 will not retire either",
                other.id[:8],
            )
        elif verdict is SlotVerdict.FIXED:
            log.info(
                "Update probe: %s and the candidate give a fixed slot two "
                "values; the pair goes to review, not to rung 2.5",
                other.id[:8],
            )
    return slots


async def _pair_update_order(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot_id: str,
    candidate: CandidateParticle,
    other: Particle,
    entries: dict[str, CorpusEntry | None],
    *,
    require_attribution: bool,
) -> int | None:
    """The rung 2.5 order of a candidate against a stored claim, before the write loop.

    The candidate is not a ``Particle`` yet, and only lineage and dates matter
    here, so the check runs against a stand-in carrying the candidate's
    provenance. ``entries`` caches the other side's entry, which the rung 2.5
    extras reuse.
    """
    stand_in = Particle(
        content=candidate.content,
        confidence=Confidence(value=candidate.confidence_value),
        uncertainty_nature=candidate.uncertainty_nature,
        asserted_by="extract-pipeline",
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE,
                corpus_entry_id=entry.entry_id,
                snapshot_id=snapshot_id,
            )
        ],
    )
    other_ref = next((r for r in other.provenance if r.type is ProvenanceRefType.SOURCE), None)
    other_entry = None
    if other_ref is not None:
        key = other_ref.corpus_entry_id
        if key not in entries:
            entries[key] = await get_entry(session, key)
        other_entry = entries[key]
    return update_order(
        stand_in,
        entry,
        snapshot_id,
        other,
        other_entry,
        other_ref.snapshot_id if other_ref is not None else None,
        require_attribution=require_attribution,
        existing_interval=await latest_source_interval(session, other, entries),
    )


async def _entry_resolution(session: AsyncSession, entry: CorpusEntry) -> ResolutionArgs:
    """Whose resolution an entry's subject names get.

    An entry an agent principal's route deposited (stamped at deposit,
    ``particles.corpus.deposit_role``) is extracted as that principal's minting
    resolution, so a Subject it mints is provisional to the depositor. Every
    other entry is non-minting.
    """
    return resolution_args(await agent_depositor(session, entry.entry_id))


async def _candidate_subject_ids_readonly(
    session: AsyncSession,
    candidate: CandidateParticle,
    memo: dict[str, str | None],
    *,
    source_type: str | None = None,
    source_tags: Collection[str] = (),
    qualified: Mapping[str, RecognizeContext] | None = None,
    speaker: SpeakerKey | None = None,
    resolution: ResolutionArgs | None = None,
) -> list[str]:
    """Resolve a candidate's subject names to *existing* Subject ids, read-only.

    The §6.6 precompute runs before the write loop resolves (and may mint)
    subjects, so it cannot use that resolution. It does not need to: a subject
    not yet in the store has no stored claims about it to pair with. A local
    name/alias lookup (no live authority, no write) answers exactly the
    question the subject-keyed search asks, memoised
    per pass.

    ``source_type`` and ``source_tags`` apply the same persona fold the write
    path applies. Without it the two disagreed about the *name*, and the
    disagreement silently disabled the whole rung: the write path stores a
    conversational persona under one canonical Subject ("the user"), while this
    lookup asked for the extractor's raw surface form ("user", the commonest
    one), found nothing, and returned no key — so every claim about the speaker
    skipped the subject-keyed search. Measured on three fixed live extraction
    samples: 1 / 3 / 0 update supersessions with folding on, 13 / 10 / 13 with
    it off. The memo is keyed by the *folded* name for the same reason.

    The lookup itself is :func:`find_existing_subject` — the resolver's own
    read-only half — so the persona-alias scope cannot drift from
    the write path either: a web page naming "I" finds no key here, exactly as
    the write loop will mint a Subject for it rather than bind it to the
    persona.

    ``speaker`` adds the persona Subject for a speaker-anchored candidate,
    only when the candidate's speaker name resolves to it, so a
    candidate is keyed on the persona exactly when the stored claim it becomes
    would be.

    ``resolution`` is the write's: the name answers here exactly
    as the write loop will resolve it for the entry's depositor.
    """
    args: ResolutionArgs = resolution or resolution_args(None)
    out: list[str] = []
    for raw in candidate_subject_names(candidate):
        context = (qualified or {}).get(raw)
        if context is not None:
            # a qualified name is found by its scoped ref, never
            # by the bare name, exactly as the write loop resolves it.
            qkey = f"artifact:{context.namespace_key}:{raw.casefold()}"
            if qkey not in memo:
                found = await find_existing_qualified(session, raw, context)
                memo[qkey] = found.id if found is not None else None
            if (resolved_q := memo[qkey]) is not None and resolved_q not in out:
                out.append(resolved_q)
            continue
        name = _persona_canonical(raw, source_type, source_tags)
        key = name.casefold()
        if key not in memo:
            subject = await find_existing_subject(
                session, raw, source_type=source_type, source_tags=source_tags, **args
            )
            memo[key] = subject.id if subject is not None else None
        resolved = memo[key]
        if resolved is not None and resolved not in out:
            out.append(resolved)
    spoken = candidate_speaker_name(candidate, speaker)
    if spoken is not None and speaker is not None and speaker.subject_id not in out:
        # Keyed only as the persona: "the user" outside a persona source
        # resolves elsewhere (persona_alias_guard) and is no speaker key.
        found = await find_existing_subject(
            session, spoken, source_type=source_type, source_tags=source_tags, **args
        )
        if found is not None and found.id == speaker.subject_id:
            out.append(speaker.subject_id)
    return out


async def _apply_update_extras(
    session: AsyncSession,
    winner: Particle,
    winner_entry: CorpusEntry,
    winner_snapshot_id: str,
    others: list[Particle],
    retired: set[str],
    *,
    entries: Mapping[str, CorpusEntry | None],
    precondition: Mapping[str, PairPrecondition],
    updatable: frozenset[str],
    revision: Collection[str] = frozenset(),
) -> None:
    """Resolve further confirmed same-subject pairs by rung 2.5 alone.

    The second apply after the ladder: the demotions are planned by the pure
    :func:`~particles.ingest.pair_selection.plan_update_extras` over the
    entries and preconditions read before the write lock. A slot that already
    carries several stale values (every store written before)
    converges here; a pair that does not qualify is left as it was.
    """
    for loser_id, by_id in plan_update_extras(
        winner,
        winner_entry,
        winner_snapshot_id,
        others,
        entries,
        precondition,
        updatable,
        revision=revision,
    ):
        winner_entry_id = (
            winner_entry.entry_id
            if by_id == winner.id
            else next((source_entry_id(o) for o in others if o.id == by_id), None)
        )
        if not await admits_retirement(
            session, winner_entry_id, pair=(loser_id, by_id), retired_id=loser_id
        ):
            # an extra past the bound is left as it was.
            continue
        await update_particle_status(
            session, loser_id, Status.PROVENANCE_STALE, StatusReason.SUPERSEDED_BY_UPDATE
        )
        await _record_planned(
            session,
            plan_update_event(
                loser_id,
                by_id,
                route="extra",
                decided_by=update_decided_by(),
                winner_entry_id=winner_entry_id,
            ),
        )
        retired.add(loser_id)
        if loser_id == winner.id:
            log.info(
                "Update supersession (rung 2.5, extra pair): %s superseded by a newer extra pair",
                loser_id[:8],
            )
        else:
            log.info(
                "Update supersession (rung 2.5, extra pair): %s superseded by %s",
                loser_id[:8],
                winner.id[:8],
            )


def _snapshot_author_id(entry: CorpusEntry | None, snapshot_id: str | None) -> str | None:
    """Return the ``author_id`` of one snapshot on an already-loaded entry."""
    if entry is None or not snapshot_id:
        return None
    snap = next((s for s in entry.snapshots if s.snapshot_id == snapshot_id), None)
    return snap.author_id if snap else None


async def _resolve_trust_scores(
    session: AsyncSession,
    domain: str | None,
    new_entry_id: str,
    new_source_type: str,
    new_uri: str | None,
    new_author_id: str | None,
    existing_entry_id: str | None,
    existing_source_type: str,
    existing_uri: str | None,
    existing_author_id: str | None,
) -> tuple[float, float]:
    """Return (score_new, score_existing) using the Extension B layered lookup.

    If domain is known, walks the §6.4 cascade — CORPUS_ENTRY → AUTHOR →
    SOURCE_TYPE SourceTrustStatements — then falls back
    resolve_trust_score().
    """
    if domain:
        score_new = await get_layered_trust_rank(
            session, domain, new_entry_id, new_source_type, new_uri, new_author_id
        )
        score_existing = await get_layered_trust_rank(
            session,
            domain,
            existing_entry_id or "",
            existing_source_type,
            existing_uri,
            existing_author_id,
        )
        return score_new, score_existing

    # No domain inferred — fall through to the URL baseline only
    score_new = await resolve_trust_score(session, new_uri)
    score_existing = await resolve_trust_score(session, existing_uri)
    return score_new, score_existing


def _embed_batch(texts: list[str]) -> list[Any]:
    """Compute embeddings using sentence-transformers. Lazy-loaded singleton."""
    if not texts:
        return []
    model = get_embedding_model()
    if model is None:
        return [None] * len(texts)
    return list(model.encode(texts, convert_to_numpy=True, normalize_embeddings=True))


async def _embed_batch_async(texts: list[str]) -> list[Any]:
    """Offload :func:`_embed_batch` to a worker thread.

    ``sentence-transformers`` ``model.encode`` is a synchronous, CPU-bound call.
    Run on the event loop directly it freezes every other coroutine for the
    duration — which on the client-server path means a routed write
    or extract starves the engine's loop, the exact event-loop-starvation half
    (the LLM call already offloads via ``asyncio.to_thread`` in the
    Anthropic adapter; the embedding did not). Delegating to a thread keeps the
    loop responsive. ``_embed_batch`` is resolved from the module global at call
    time, so the ``set_embedding_model`` / patch test seams still reach it.

    Span-wrapped: the span wraps the ``await`` call site (not the
    worker body), so the active OTel context parents it for free across the
    ``asyncio.to_thread`` boundary (which copies the context).
    """
    with _tracer.start_as_current_span(
        "embed.batch", record_exception=False, set_status_on_exception=False
    ) as span:
        span.set_attribute("particles.embed_count", len(texts))
        start = time.perf_counter()
        try:
            return await asyncio.to_thread(_embed_batch, texts)
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(trace.Status(trace.StatusCode.ERROR))
            raise
        finally:
            _embed_duration.record(time.perf_counter() - start)
