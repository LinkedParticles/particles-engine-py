# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""SQLAlchemy ORM models and repository for the particle store (§8).

Embeddings are stored as JSON text (``embedding_json``, a list of floats) and
decoded into ``float32`` arrays for cosine similarity search, which reads every
ACTIVE candidate. Semantic query reads them through
:mod:`particles.store.candidate_cache`, which keeps the decoded candidates of a
store in memory between queries; the measured cost at each store size is in
``docs/benchmarks/query-latency.md``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import numpy as np
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Select,
    String,
    Text,
    and_,
    delete,
    false,
    func,
    literal_column,
    or_,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, aliased, mapped_column
from sqlalchemy.sql.elements import ColumnClause

from particles.core.conflict_resolution import MIRROR_LOSER_REASONS, ConflictVerdict
from particles.core.conflict_review import CASCADE_ACTOR, cascade_reviewed_record_id
from particles.core.contradiction_disclosure import ORIGIN_KEY, is_census_record
from particles.core.duplicate_key import content_hash
from particles.core.fingerprint import context_fingerprint
from particles.core.modality import OPERATOR_CLASSIFIER
from particles.core.open_enum import decode_closed, known_values
from particles.core.schema import (
    AssertionModality,
    CanonicalForm,
    ClaimTerm,
    Confidence,
    ContributorRef,
    ExtractorRef,
    Particle,
    ParticleType,
    ProvenanceRef,
    ProvenanceRefType,
    StructuredClaim,
    UncertaintyNature,
    ValidKind,
    readable_structured_claim,
)
from particles.core.schema_version import major_prefix_range
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason, validate_born_demoted
from particles.db import Base
from particles.embeddings import get_embedding_model_id
from particles.extraction.incremental import register_carry_forward_lookup
from particles.store.event_store import (
    EventRefKind,
    OperatorEventRefRow,
    OperatorEventRow,
    OperatorEventType,
)

log = logging.getLogger(__name__)

# the model a NULL ``embedding_model_id`` is grandfathered to —
# all-MiniLM-L6-v2 was the only embedding model in use before the marker
# existed, so legacy vectors are treated as having come from it. Distinct from
# the *current* id (``embeddings.get_embedding_model_id()``) so that a future
# swap away from this default correctly flags every legacy vector as stale.
LEGACY_EMBEDDING_MODEL_ID = "all-MiniLM-L6-v2"


def structured_claim_payload(claim: StructuredClaim) -> str:
    """Serialise the *triple half* of an annotation.

    The generator stamp is deliberately excluded — it lives in its own columns
    so the backfill's scope query and the coverage report stay SQL. Storing it
    twice would let the two copies drift.
    """
    payload: dict[str, Any] = {
        "subject": claim.subject.model_dump(mode="json", exclude_none=True),
        "predicate": claim.predicate.model_dump(mode="json", exclude_none=True),
        "object": claim.object.model_dump(mode="json", exclude_none=True),
    }
    if claim.subject_id is not None:
        payload["subject_id"] = claim.subject_id
    return json.dumps(payload)


class ParticleRow(Base):
    __tablename__ = "particles"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    confidence_value: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    confidence_variance: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_calibration_source: Mapped[str] = mapped_column(String, nullable=False)
    confidence_calibration_method: Mapped[str | None] = mapped_column(String, nullable=True)
    confidence_calibration_ref: Mapped[str | None] = mapped_column(String, nullable=True)
    uncertainty_nature: Mapped[str] = mapped_column(String, nullable=False)
    asserted_by: Mapped[str] = mapped_column(String, nullable=False)
    asserted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, index=True)
    status_reason: Mapped[str | None] = mapped_column(String, nullable=True)
    schema_version: Mapped[str] = mapped_column(String, nullable=False)
    particle_type: Mapped[str] = mapped_column(String, nullable=False, default="CLAIM")
    # truth-aptness axis. Defaults to FALSIFIABLE so pre-0124 rows
    # (no column) and existing inserts are unchanged.
    assertion_modality: Mapped[str] = mapped_column(
        String, nullable=False, default="FALSIFIABLE", server_default="FALSIFIABLE"
    )
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # the world-time start of the claim and whether it is a moment
    # (EVENT) or a span (STATE). Core fields, carried on the model; the crumbs
    # that say how they were set ride in ``properties_json``. Migration 051.
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    valid_kind: Mapped[str | None] = mapped_column(String, nullable=True)
    supersedes: Mapped[str | None] = mapped_column(String, nullable=True)
    # transaction-time end of the belief — the instant the
    # particle FIRST left ACTIVE. Write-once: stamped by update_particle_status
    # and never overwritten on later hops (ACTIVE → PROVENANCE_STALE →
    # SUPERSEDED keeps the departure-from-ACTIVE instant). NULL while ACTIVE,
    # on born-retired rows (never believed), and on pre-migration history.
    # Storage metadata beside the embedding, NOT a core Particle field — it is
    # never serialized to the schema artifacts or interchange.
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # True for a row born retired: an INCONSISTENCY record, or the losing
    # candidate of a §6.6 INCONSISTENT verdict inserted PROVENANCE_STALE /
    # CONFLICT_PENDING. Neither was ever believed, and no transition
    # can make one believed (neither birth status has an edge to ACTIVE, and
    # every exit from them is terminal), so the flag is a permanent fact about
    # the row. It exists because the status and reason do not last: PREFER_A
    # and the trust cascade flip a loser to CONFLICT_RESOLVED, promotion
    # supersedes it, DISCARD retracts it, and resolving an INCONSISTENCY record
    # retracts or demotes the record itself. The row then looks like a retired
    # belief to the as-of lens. Stamped once by ``insert_particle``;
    # storage metadata like ``retired_at``, never a core Particle field.
    # Migration 042 backfills it.
    born_retired: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    # SHA-256 of the normalized ``content`` (
    # particles.core.duplicate_key.content_hash). The index key for extract-time
    # exact-duplicate suppression: without it the rung would scan every ACTIVE
    # particle per pass. Derived, never authoritative — ``content`` remains the
    # source of truth and the hash is recomputed on every write in
    # ``from_model``, so it cannot drift. Nullable only for rows written before
    # migration 031's backfill; the suppression lookup simply misses those.
    content_norm_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Serialised JSON fields
    provenance_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    extractor_ref_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # the ``"<provider>:<model>"`` pairing that produced this
    # particle. Its OWN column, not a key inside ``extractor_ref_json``, for
    # the reason the ADR §2.1 gives: the ref names the code, this names the
    # runtime substrate, and the JSON column is selected by SQL substring —
    # pairings nest (``openai:gpt-5.6`` ⊂ ``openai:gpt-5.6-luna``), so a
    # nested scope would over-select the sibling model it exists to separate.
    # Indexed below because the reason this exists is a scope query.
    #
    # Unlike ``embedding_model_id`` there is NO legacy tier and no sentinel:
    # NULL means UNRECORDED (deterministic extractor, direct assertion, or
    # pre-0229 row) and is never coalesced to a default pairing — the
    # pre-stamp population is already model-mixed, so any default would be
    # wrong for roughly half of it. Never backfilled.
    extraction_provider_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Embedding stored as JSON-encoded float list (384-dim all-MiniLM-L6-v2)
    embedding_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Id of the embedding model that produced ``embedding_json``.
    # NULL on legacy rows / rows with no embedding; the cosine query path treats
    # NULL as the historical default and skips any vector whose id != current.
    embedding_model_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Subject UUIDs this particle is a statement about
    subject_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    # Structured ontology properties, e.g. {"nmo:hasWeight": 0.75}
    properties_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Domain hint for efficient cascade queries (Extension B); set on INCONSISTENCY rows
    domain_hint: Mapped[str | None] = mapped_column(Text, nullable=True)
    # SHA-256 fingerprint of the ACTIVE-particle baseline at extraction time
    # (Extension C). NULL for pre-0058 particles; stamped by
    # extract_snapshot() going forward.
    context_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Operator-curated tag paths (Extension C.2). NULL when the
    # particle has never been tagged; an empty list serialises as "[]".
    # The denormalised companion is ``particle_tag_edges`` in taxonomy_store.
    tags_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Extension D/E contributor attribution. NULL ≡ no attribution
    # recorded; serialised as a JSON list of {id, role, at} objects.
    contributors_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    # the derived S-P-O annotation, split on the embedding pattern —
    # payload in JSON, generator stamp in its own columns so the backfill's
    # scope query and the coverage report are SQL rather than a JSON scan. The
    # stamp is never duplicated inside the payload: one storage location per
    # fact, so the two cannot drift.
    #
    # Unlike ``embedding_model_id`` there is NO legacy tier and no
    # ``LEGACY_STRUCTURIZER_ID`` sentinel: a structured claim is *born*
    # stamped (``from_model`` writes payload and stamp together or writes
    # neither), so a payload with a NULL stamp is unreachable. Rows written
    # before migration 033 are simply un-annotated, which is a legal permanent
    # state.
    structured_claim_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    structurizer_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    structurizer_version: Mapped[str | None] = mapped_column(Text, nullable=True)
    structured_claim_generated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Which of the prose/structured pair is the assertion.
    # Defaults to PROSE so pre-0218 rows (no column) and every particle this
    # SDK produces today are unchanged.
    canonical_form: Mapped[str] = mapped_column(
        String, nullable=False, default="PROSE", server_default="PROSE"
    )
    # the stamp of the ``assertion_modality`` record. Set only by the
    # two writers after insert, the regeneration pass and the operator verdict
    # (``set_modality_record``); NULL on every extracted row, whose stamp is
    # read through the minting snapshot's component record instead
    # of being duplicated here (``core.modality.resolve_stamp``). Storage
    # metadata beside the value, on the embedding precedent: never a Particle
    # field, never serialized. A copy minted from another row carries the
    # stamp with the value (``copy_modality_stamp``).
    modality_classifier: Mapped[str | None] = mapped_column(Text, nullable=True)
    modality_classifier_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    modality_classified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        Index("ix_particles_status_confidence", "status", "confidence_value"),
        # Created by migration 007 for Extension B cascade queries
        # (find_open_inconsistencies_for_domain); declared here so
        # autogenerate and create_all agree with migration-built DBs.
        Index("ix_particles_status_domain_hint", "status", "domain_hint"),
        # suppression lookup: "is this exact claim already ACTIVE?".
        # Status leads because the rung only ever asks about ACTIVE particles.
        Index("ix_particles_status_content_hash", "status", "content_norm_hash"),
        # reindex --provider-model scope: "which ACTIVE particles did
        # this pairing produce?". Status leads, mirroring the indexes above.
        Index("ix_particles_status_provider_model", "status", "extraction_provider_model"),
        # the regeneration scope and the census read the stamp.
        Index("ix_particles_status_modality_classifier", "status", "modality_classifier"),
        # the window route selects dated claims across statuses,
        # and the backfill's scope is "ACTIVE and undated".
        Index("ix_particles_status_valid_from", "status", "valid_from"),
        # the schema-version guard asks "is any ACTIVE row on another
        # version?" before every query; two range seeks on this answer it
        # without reading the table (has_active_schema_mismatch).
        Index("ix_particles_status_schema_version", "status", "schema_version"),
    )

    def to_model(self) -> Particle:
        form = decode_closed(CanonicalForm, self.canonical_form, "canonical_form")
        provenance = [
            ProvenanceRef(
                type=decode_closed(ProvenanceRefType, p["type"], "provenance.type"),
                corpus_entry_id=p["corpus_entry_id"],
                snapshot_id=p.get("snapshot_id"),
                location=p.get("location"),
                chunk_hash=p.get("chunk_hash"),
            )
            for p in json.loads(self.provenance_json)
        ]
        return Particle(
            id=self.id,
            content=self.content,
            confidence=Confidence(
                value=self.confidence_value,
                variance=self.confidence_variance,
                calibration_source=CalibrationSource(self.confidence_calibration_source),
                calibration_method=self.confidence_calibration_method,
                calibration_ref=self.confidence_calibration_ref,
            ),
            uncertainty_nature=decode_closed(
                UncertaintyNature, self.uncertainty_nature, "uncertainty_nature"
            ),
            provenance=provenance,
            asserted_by=self.asserted_by,
            asserted_at=self.asserted_at,
            status=decode_closed(Status, self.status, "status"),
            status_reason=StatusReason(self.status_reason) if self.status_reason else None,
            schema_version=self.schema_version,
            particle_type=ParticleType(self.particle_type),
            assertion_modality=AssertionModality(self.assertion_modality),
            valid_until=self.valid_until,
            valid_from=self.valid_from,
            valid_kind=(
                decode_closed(ValidKind, self.valid_kind, "valid_kind") if self.valid_kind else None
            ),
            supersedes=self.supersedes,
            extractor_ref=self._extractor_ref_to_model(),
            extraction_provider_model=self.extraction_provider_model,
            subject_ids=json.loads(self.subject_ids_json),
            properties=json.loads(self.properties_json) if self.properties_json else None,
            context_fingerprint=self.context_fingerprint,
            tags=json.loads(self.tags_json) if self.tags_json else None,
            contributors=(
                [ContributorRef(**c) for c in json.loads(self.contributors_json)]
                if self.contributors_json
                else None
            ),
            structured_claim=readable_structured_claim(self._structured_claim_to_model(), form),
            canonical_form=form,
        )

    def _extractor_ref_to_model(self) -> ExtractorRef | None:
        """Parse the stored ``extractor_ref`` payload into the model.

        **Coerces rather than raises** (owner decision at sign-off):
        a stored payload that is not a well-formed ``{name, version}`` reads as
        ``None`` with a warning, never an exception. The field was an untyped
        dict through 1.109.x, so this is the one place where a row written
        before the type existed meets a validator — and a read path that could
        wedge on one malformed legacy row would take out query, export and
        lint alike for a field whose absence every consumer already handles
        (``extractor_ref is None`` is the normal operator-assertion state,
        §9.1a).

        The cost is stated plainly: a coerced row loses its trust attribution
        and falls back to ``general-extractor`` weighting like any unstamped
        particle. The warning is the operator's signal to re-extract it; it
        names the particle so the row is findable.
        """
        if not self.extractor_ref_json:
            return None
        try:
            return ExtractorRef(**json.loads(self.extractor_ref_json))
        except (ValueError, TypeError) as exc:
            log.warning(
                "particle %s: malformed extractor_ref %r — reading as None; "
                "re-extract to restore extractor attribution: %s",
                self.id,
                self.extractor_ref_json,
                exc,
            )
            return None

    def _structured_claim_to_model(self) -> StructuredClaim | None:
        """Reassemble the annotation from its payload + stamp columns.

        Returns ``None`` when the row is un-annotated — the legal permanent
        state for most rows. A payload with a NULL stamp is unreachable
        (``from_model`` writes both or neither, and there is no legacy tier),
        so this reads the stamp rather than grandfathering a default; a row in
        that state is corrupt and says so.

        Raises:
            ValueError: If the payload is present but the stamp is not.
        """
        if self.structured_claim_json is None:
            return None
        if (
            self.structurizer_id is None
            or self.structurizer_version is None
            or self.structured_claim_generated_at is None
        ):
            raise ValueError(
                f"particle {self.id}: structured_claim payload without a complete "
                "structurizer stamp — the row was not written by from_model()"
            )
        payload = json.loads(self.structured_claim_json)
        return StructuredClaim(
            subject=ClaimTerm(**payload["subject"]),
            predicate=ClaimTerm(**payload["predicate"]),
            object=ClaimTerm(**payload["object"]),
            subject_id=payload.get("subject_id"),
            structurizer_id=self.structurizer_id,
            structurizer_version=self.structurizer_version,
            generated_at=self.structured_claim_generated_at,
        )

    @classmethod
    def from_model(cls, p: Particle, embedding: list[float] | None = None) -> ParticleRow:
        prov_list: list[dict[str, Any]] = [
            {
                "type": ref.type.value,
                "corpus_entry_id": ref.corpus_entry_id,
                "snapshot_id": ref.snapshot_id,
                "location": ref.location,
                "chunk_hash": ref.chunk_hash,
            }
            for ref in p.provenance
        ]
        return cls(
            id=p.id,
            content=p.content,
            # Recomputed on every write, so the derived hash can never drift
            # from the content it indexes.
            content_norm_hash=content_hash(p.content),
            confidence_value=p.confidence.value,
            confidence_variance=p.confidence.variance,
            confidence_calibration_source=p.confidence.calibration_source.value,
            confidence_calibration_method=p.confidence.calibration_method,
            confidence_calibration_ref=p.confidence.calibration_ref,
            uncertainty_nature=p.uncertainty_nature.value,
            asserted_by=p.asserted_by,
            asserted_at=p.asserted_at,
            status=p.status.value,
            status_reason=p.status_reason.value if p.status_reason else None,
            schema_version=p.schema_version,
            particle_type=p.particle_type.value,
            assertion_modality=p.assertion_modality.value,
            valid_until=p.valid_until,
            valid_from=p.valid_from,
            valid_kind=p.valid_kind.value if p.valid_kind else None,
            supersedes=p.supersedes,
            # Row creation: a sanctioned provenance_json write (D1).
            provenance_json=json.dumps(prov_list),
            extractor_ref_json=(
                json.dumps(p.extractor_ref.model_dump(mode="json")) if p.extractor_ref else None
            ),
            extraction_provider_model=p.extraction_provider_model,
            embedding_json=json.dumps(embedding) if embedding else None,
            embedding_model_id=get_embedding_model_id() if embedding else None,
            subject_ids_json=json.dumps(p.subject_ids),
            properties_json=json.dumps(p.properties) if p.properties is not None else None,
            context_fingerprint=p.context_fingerprint,
            tags_json=json.dumps(p.tags) if p.tags is not None else None,
            contributors_json=(
                json.dumps([c.model_dump(mode="json") for c in p.contributors])
                if p.contributors is not None
                else None
            ),
            # payload and stamp are written together or not at all.
            structured_claim_json=(
                structured_claim_payload(p.structured_claim)
                if p.structured_claim is not None
                else None
            ),
            structurizer_id=(
                p.structured_claim.structurizer_id if p.structured_claim is not None else None
            ),
            structurizer_version=(
                p.structured_claim.structurizer_version if p.structured_claim is not None else None
            ),
            structured_claim_generated_at=(
                p.structured_claim.generated_at if p.structured_claim is not None else None
            ),
            canonical_form=p.canonical_form.value,
        )


class ProvenanceEdgeRow(Base):
    """Denormalised provenance index: one row per (particle, corpus_entry) pair.

    Enables O(k) corpus-entry → particle lookup without JSON parsing.
    """

    __tablename__ = "particle_provenance_edges"

    particle_id: Mapped[str] = mapped_column(String, primary_key=True)
    corpus_entry_id: Mapped[str] = mapped_column(String, primary_key=True)
    snapshot_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # SHA-256 of the LLM-prompt text that produced this particle.
    # Indexed jointly with corpus_entry_id so chunk-hash carry-forward lookup
    # is a single index probe rather than a JSON scan.
    chunk_hash: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (
        Index("ix_prov_edges_entry", "corpus_entry_id"),
        Index("ix_prov_edges_chunk", "corpus_entry_id", "chunk_hash"),
    )


# ---------------------------------------------------------------------------
# Repository helpers
# ---------------------------------------------------------------------------


async def insert_particle(
    session: AsyncSession,
    particle: Particle,
    embedding: list[float] | None = None,
    domain_hint: str | None = None,
    *,
    born_demoted_by: ConflictVerdict | None = None,
) -> None:
    """Persist a particle and its provenance, subject, and tag edges. Flushes but does not commit.

    Args:
        session: Active async SQLAlchemy session.
        particle: The particle to insert.
        embedding: Optional pre-computed embedding vector for cosine search.
        domain_hint: Domain label for INCONSISTENCY particles (Extension B).
        born_demoted_by: The mirror verdict that decided a born-demoted
            loser, which admits the supersession reason it writes.

    Raises:
        ValueError: If the particle is born ``PROVENANCE_STALE`` with a reason
            the §6.6 birth row does not admit for this caller
            (:func:`~particles.core.status.validate_born_demoted`). The table
            is keyed on status alone, so the reason condition is enforced here.
    """
    if particle.status is Status.PROVENANCE_STALE:
        validate_born_demoted(
            particle.status_reason,
            mirror_reason=(
                MIRROR_LOSER_REASONS.get(born_demoted_by) if born_demoted_by is not None else None
            ),
        )
    row = ParticleRow.from_model(particle, embedding)
    # The never-believed marker the as-of lens reads once the status or reason
    # has moved on: the non-ACTIVE births in the §6.6 table, an
    # INCONSISTENCY record and a born-demoted loser (the gate above).
    row.born_retired = particle.status in (Status.INCONSISTENCY, Status.PROVENANCE_STALE)
    if domain_hint is not None:
        row.domain_hint = domain_hint
    session.add(row)
    # One edge per (particle, corpus entry), the table's key: the INCONSISTENCY
    # record of a candidate with no SOURCE ref names that candidate twice, as
    # particle B and as its trigger, and the record keeps both refs.
    edged: set[str] = set()
    for pref in particle.provenance:
        if pref.corpus_entry_id in edged:
            continue
        edged.add(pref.corpus_entry_id)
        edge = ProvenanceEdgeRow(
            particle_id=particle.id,
            corpus_entry_id=pref.corpus_entry_id,
            snapshot_id=pref.snapshot_id,
            chunk_hash=pref.chunk_hash,
        )
        session.add(edge)
    if particle.subject_ids:
        # defer: cycle — particle_store and subject_store import each other's
        # ORM Row classes. See root AGENTS.md § Code conventions → Deferred
        # imports for the convention.
        from particles.store.subject_store import link_particle_to_subjects

        await link_particle_to_subjects(session, particle.id, particle.subject_ids)
    if particle.tags:
        # defer: cycle — taxonomy_store imports ParticleRow from this module.
        from particles.store.taxonomy_store import link_particle_to_tags

        await link_particle_to_tags(session, particle.id, particle.tags)
    await session.flush()


async def get_particle(session: AsyncSession, particle_id: str) -> Particle | None:
    """Fetch a particle by UUID. Returns None if not found."""
    row = await session.get(ParticleRow, particle_id)
    return row.to_model() if row else None


async def resolve_particle_id(session: AsyncSession, raw: str) -> str:
    """Resolve a full id, an unambiguous id prefix, or the display form to a full id.

    Strips a leading ``p-`` / ``p:`` display prefix (the form the digest and
    MEMORY.md print). A string of 8 to 35 characters that prefixes exactly one
    particle id, of any status, resolves to that id. Anything else is returned
    unchanged, so a caller's exact lookup reports it missing: a prefix that
    matches no id or several, or one shorter than 8 characters.
    """
    for display in ("p-", "p:"):
        if raw.startswith(display):
            raw = raw[len(display) :]
            break
    if not 8 <= len(raw) < 36:
        return raw
    result = await session.execute(
        select(ParticleRow.id).where(ParticleRow.id.startswith(raw, autoescape=True)).limit(2)
    )
    ids = result.scalars().all()
    return ids[0] if len(ids) == 1 else raw


async def get_particle_status(session: AsyncSession, particle_id: str) -> Status | None:
    """The particle's status as the store holds it now, or ``None`` when there is no such row.

    A column read, so it is not answered from the session's identity map: a
    writer that read a particle before a model call re-checks it here, inside
    its write transaction, before it acts on what it read.
    """
    result = await session.execute(select(ParticleRow.status).where(ParticleRow.id == particle_id))
    value = result.scalar_one_or_none()
    return Status(value) if value is not None else None


async def get_active_particle_by_id_or_prefix(
    session: AsyncSession, particle_id: str
) -> Particle | None:
    """Load a single ACTIVE particle by full id or short-id prefix.

    The projection ``select.allow`` pin is written in either the full store id
    or the ``p-<shortid>`` display form (the 8-char prefix the sources trailer /
    ``particle_show`` use). The caller strips the ``p-`` display prefix before
    calling; this resolves the remaining string against **ACTIVE** rows as an
    exact id or, failing that, a unique id prefix.

    Returns the matching ``Particle`` or ``None`` when no ACTIVE row matches —
    which is exactly the stale-pin signal the selector turns into a hard error
    (``allow``) or warning (``deny``). A prefix that matches more than one
    ACTIVE id is ambiguous and resolves to ``None`` (treated as unresolved); a
    full id never collides.
    """
    exact = await session.get(ParticleRow, particle_id)
    if exact is not None and Status(exact.status) is Status.ACTIVE:
        return exact.to_model()
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.id.startswith(particle_id, autoescape=True),
        )
    )
    rows = result.scalars().all()
    if len(rows) == 1:
        return rows[0].to_model()
    return None


async def update_particle_status(
    session: AsyncSession,
    particle_id: str,
    new_status: Status,
    reason: StatusReason | None = None,
    uncertainty_nature: UncertaintyNature | None = None,
) -> None:
    """Transition a particle's status, enforcing the normative transition table.

    Args:
        particle_id: UUID of the particle to update.
        new_status: Target status. Invalid transitions raise ValueError.
        reason: Optional StatusReason recorded alongside the transition.
        uncertainty_nature: If provided, also updates uncertainty_nature
            (used by Review to mark BOTH_VALID resolutions as ALEATORY).

    Raises:
        ValueError: If the transition is not permitted or particle not found.
    """
    from particles.core.status import REVERSIBLE_SUPERSESSION_REASON, validate_transition

    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"Particle {particle_id} not found")
    from_status = Status(row.status)
    validate_transition(from_status, new_status)
    # the §6.6 table is keyed on status alone, so the reason
    # condition on SUPERSEDED → ACTIVE is enforced here — the same split
    # uses for the CONFLICT_PENDING birth gate. Only an
    # auto-merge supersession is reversible; every judgment-bearing reason
    # (EXPLICIT_SUPERSESSION, SUPERSEDED_BY_REINDEX, LOWER_TRUST_SOURCE,
    # DOCUMENT_SUPERSEDED, CONFLICT_RESOLVED) keeps SUPERSEDED terminal.
    if from_status is Status.SUPERSEDED and new_status is Status.ACTIVE:
        current = StatusReason(row.status_reason) if row.status_reason else None
        if current is not REVERSIBLE_SUPERSESSION_REASON:
            raise ValueError(
                f"Invalid status transition: {from_status!r} → {new_status!r} requires "
                f"status_reason {REVERSIBLE_SUPERSESSION_REASON.value}, "
                f"found {current.value if current else 'none'}. See §6.6 normative table."
            )
    # write-once retirement stamp. Set at the moment a particle
    # first leaves ACTIVE — this choke point is the single path every status
    # write routes through — and never overwritten on later hops (a multi-hop
    # chain must keep the departure-from-ACTIVE instant). Born-retired rows
    # (quarantine losers, INCONSISTENCY records) never pass through an
    # ACTIVE→X transition, so they are never stamped — no special case.
    if from_status is Status.ACTIVE and new_status is not Status.ACTIVE and row.retired_at is None:
        row.retired_at = datetime.now(UTC)
    # write-once is *per retirement*, not per row. A return to
    # ACTIVE withdraws the retirement, so the stamp must go with it — left in
    # place it would survive as an ACTIVE row's retirement instant and, worse,
    # the guard above would preserve the *withdrawn* instant when the row is
    # later genuinely retired, silently misdating the as-of lens.
    if new_status is Status.ACTIVE:
        row.retired_at = None
    row.status = new_status.value
    row.status_reason = reason.value if reason else None
    if uncertainty_nature is not None:
        row.uncertainty_nature = uncertainty_nature.value
    await session.flush()

    # §"Effects on Core operations": when a member of a co-evidential
    # group is RETRACTED, the group survives but the retracted particle leaves.
    # A singleton group dissolves naturally (a particle with no relations is
    # the BFS result for an unlinked particle). Local import to avoid a
    # circular dependency between particle_store and relation_store.
    if new_status == Status.RETRACTED:
        from particles.store.relation_store import remove_particle_from_relations

        await remove_particle_from_relations(session, particle_id)


async def update_status_reason(
    session: AsyncSession,
    particle_id: str,
    reason: StatusReason,
) -> None:
    """Reason-only update — no status transition.

    Narrow seam for resolving a quarantined conflict loser in place: when a
    conflict resolves *against* the quarantined candidate, its reason flips
    ``CONFLICT_PENDING → CONFLICT_RESOLVED`` while the status stays
    ``PROVENANCE_STALE``. The §6.6 table has no same-status re-set edge for
    PROVENANCE_STALE, and widening the table for a reason flip would loosen
    the status machine — hence this helper, restricted to PROVENANCE_STALE
    rows.

    Raises:
        ValueError: If the particle is missing or not PROVENANCE_STALE.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"Particle {particle_id} not found")
    if Status(row.status) is not Status.PROVENANCE_STALE:
        raise ValueError(
            "Reason-only update is permitted only on PROVENANCE_STALE rows;"
            f" particle {particle_id} has status {row.status!r}"
        )
    row.status_reason = reason.value
    await session.flush()


async def copy_particle_embedding(
    session: AsyncSession,
    source_id: str,
    target_id: str,
) -> None:
    """Copy ``embedding_json`` and ``embedding_model_id`` between rows.

    Used by quarantine promotion: the minted particle carries the
    quarantined row's vector verbatim, so the model marker must travel with
    it — re-stamping with the *current* model id would corrupt cosine search
    after an embedding-model swap. No-op when the source row
    has no embedding.

    Raises:
        ValueError: If either particle is missing.
    """
    source = await session.get(ParticleRow, source_id)
    target = await session.get(ParticleRow, target_id)
    if source is None or target is None:
        raise ValueError(f"copy_particle_embedding: particle not found ({source_id} → {target_id})")
    if source.embedding_json is None:
        return
    target.embedding_json = source.embedding_json
    target.embedding_model_id = source.embedding_model_id
    await session.flush()


async def get_snapshot_ids_with_particles(session: AsyncSession) -> set[str]:
    """Return the set of snapshot_ids that produced at least one particle.

    Read from the provenance edge table (``ProvenanceEdgeRow.snapshot_id``).
    Used by the ``EMPTY_COMPLETE_SNAPSHOT`` lint check to find COMPLETE
    snapshots whose extraction yielded zero particles — the signature of the
    F4.1 silent-loss bug (a fully-failed chunked/PDF extraction stamped
    COMPLETE). NULL snapshot_ids are ignored.
    """
    result = await session.execute(
        select(ProvenanceEdgeRow.snapshot_id)
        .where(ProvenanceEdgeRow.snapshot_id.is_not(None))
        .distinct()
    )
    return {str(s) for s in result.scalars() if s is not None}


async def get_active_particles_for_entry(
    session: AsyncSession, corpus_entry_id: str
) -> list[Particle]:
    result = await session.execute(
        select(ParticleRow)
        .join(
            ProvenanceEdgeRow,
            ProvenanceEdgeRow.particle_id == ParticleRow.id,
        )
        .where(
            ProvenanceEdgeRow.corpus_entry_id == corpus_entry_id,
            ParticleRow.status == Status.ACTIVE.value,
        )
    )
    return [r.to_model() for r in result.scalars()]


async def get_active_particle_ids_from_other_snapshots(
    session: AsyncSession,
    corpus_entry_id: str,
    current_snapshot_id: str,
    *,
    include_unsnapshotted: bool = False,
) -> list[str]:
    """ACTIVE particle ids anchored to a *superseded* snapshot of one entry.

    The generation cascade's candidate set: particles whose provenance edge
    names this corpus entry but a snapshot other than ``current_snapshot_id``.
    Reads the denormalised edge index, so it is one indexed probe rather than a
    JSON scan.

    Edges with a NULL ``snapshot_id`` are excluded — snapshot-less provenance
    carries no generation, so there is nothing to supersede it — unless
    ``include_unsnapshotted``: an ``ABSENT`` current generation states nothing,
    so absence processing takes those edges too.
    """
    edge_filter = (
        or_(
            ProvenanceEdgeRow.snapshot_id.is_(None),
            ProvenanceEdgeRow.snapshot_id != current_snapshot_id,
        )
        if include_unsnapshotted
        else and_(
            ProvenanceEdgeRow.snapshot_id.is_not(None),
            ProvenanceEdgeRow.snapshot_id != current_snapshot_id,
        )
    )
    result = await session.execute(
        select(ParticleRow.id)
        .join(ProvenanceEdgeRow, ProvenanceEdgeRow.particle_id == ParticleRow.id)
        .where(
            ProvenanceEdgeRow.corpus_entry_id == corpus_entry_id,
            edge_filter,
            ParticleRow.status == Status.ACTIVE.value,
        )
        .distinct()
    )
    return [str(pid) for pid in result.scalars()]


async def get_active_particle_ids_for_snapshot(
    session: AsyncSession, corpus_entry_id: str, snapshot_id: str
) -> list[str]:
    """ACTIVE particle ids whose provenance edge to one entry names ``snapshot_id``.

    The beliefs a ``MUTABLE`` entry currently states when ``snapshot_id`` is
    its latest extracted snapshot. The fold test reads it to ask
    whether the region shows any of them.
    """
    result = await session.execute(
        select(ParticleRow.id)
        .join(ProvenanceEdgeRow, ProvenanceEdgeRow.particle_id == ParticleRow.id)
        .where(
            ProvenanceEdgeRow.corpus_entry_id == corpus_entry_id,
            ProvenanceEdgeRow.snapshot_id == snapshot_id,
            ParticleRow.status == Status.ACTIVE.value,
        )
        .distinct()
    )
    return [str(pid) for pid in result.scalars()]


async def get_active_particles_by_content_hashes(
    session: AsyncSession, content_hashes: Sequence[str]
) -> list[Particle]:
    """ACTIVE particles whose normalized-content hash is in ``content_hashes``.

    The suppression lookup. One indexed probe per extraction pass
    (chunked to stay under SQLite's bound-parameter limit) rather than a scan
    over every ACTIVE particle — the rung sits on the write path, so an O(N)
    read here would be paid by every extraction.

    Returns *candidates*, not matches: the hash settles content identity only.
    The caller still has to compare the subject-id set and ``stance:holder``
    (:func:`particles.core.duplicate_key.duplicate_key`) and apply the
    truth-apt / asserted gates before treating a row as the same claim.

    Rows written before migration 031's backfill have a NULL hash and are
    simply not returned.
    """
    keys = [h for h in dict.fromkeys(content_hashes) if h]
    if not keys:
        return []
    out: list[Particle] = []
    for start in range(0, len(keys), 500):
        result = await session.execute(
            select(ParticleRow).where(
                ParticleRow.status == Status.ACTIVE.value,
                ParticleRow.content_norm_hash.in_(keys[start : start + 500]),
            )
        )
        out.extend(row.to_model() for row in result.scalars())
    return out


async def get_contents_by_content_hashes(
    session: AsyncSession, content_hashes: Sequence[str]
) -> dict[str, str]:
    """One stored claim text per normalized-content hash, any status.

    A labelling sheet reads it to show the claim a ledger row is keyed on: a
    retired claim is still the claim the row was recorded for. Rows sharing a
    hash share their text up to normalisation; the oldest is returned.
    """
    keys = [h for h in dict.fromkeys(content_hashes) if h]
    rowid: ColumnClause[Any] = literal_column("particles.rowid")
    out: dict[str, str] = {}
    for start in range(0, len(keys), 500):
        result = await session.execute(
            select(ParticleRow.content_norm_hash, ParticleRow.content)
            .where(ParticleRow.content_norm_hash.in_(keys[start : start + 500]))
            .order_by(rowid)
        )
        for norm_hash, content in result:
            if norm_hash is not None:
                out.setdefault(norm_hash, content)
    return out


async def get_particles_by_content_hashes_and_state(
    session: AsyncSession,
    content_hashes: Sequence[str],
    states: Sequence[tuple[Status, StatusReason]],
    *,
    unrecognised_reason_statuses: Sequence[Status] = (),
) -> list[Particle]:
    """Particles in any of ``states`` whose normalized-content hash is in ``content_hashes``.

    ``unrecognised_reason_statuses`` also selects rows in those statuses whose
    reason is no member this SDK knows: a newer SDK's reason, which a caller
    that guards a judgment reads as inside its set.

    The retired-value lookup — the same indexed probe as
    :func:`get_active_particles_by_content_hashes`, keyed on the
    ``(status, content_norm_hash)`` index, but over the *retired* rows that
    carry a judgment about the value (``states`` is the caller's list of
    ``(Status, StatusReason)`` pairs; see
    :data:`particles.ingest.duplicate_suppression.JUDGMENT_RETIREMENTS`).

    Returns *candidates*, not matches, exactly as its ACTIVE sibling does: the
    caller still applies the full identity key and the eligibility
    gates. Rows with a NULL hash (pre-migration-031) are not returned.
    """
    keys = [h for h in dict.fromkeys(content_hashes) if h]
    if not keys or not (states or unrecognised_reason_statuses):
        return []
    out: list[Particle] = []
    for status, reason in states:
        for start in range(0, len(keys), 500):
            result = await session.execute(
                select(ParticleRow).where(
                    ParticleRow.status == status.value,
                    ParticleRow.status_reason == reason.value,
                    ParticleRow.content_norm_hash.in_(keys[start : start + 500]),
                )
            )
            out.extend(row.to_model() for row in result.scalars())
    if unrecognised_reason_statuses:
        known = known_values(StatusReason)
        for start in range(0, len(keys), 500):
            result = await session.execute(
                select(ParticleRow).where(
                    ParticleRow.status.in_([s.value for s in unrecognised_reason_statuses]),
                    ParticleRow.status_reason.is_not(None),
                    ParticleRow.status_reason.not_in(known),
                    ParticleRow.content_norm_hash.in_(keys[start : start + 500]),
                )
            )
            out.extend(row.to_model() for row in result.scalars())
    return out


async def append_provenance_ref(
    session: AsyncSession, particle_id: str, ref: ProvenanceRef
) -> bool:
    """Record an additional source observation on an existing particle.

    When extraction suppresses a candidate as an exact duplicate, the new
    source's evidence has to land somewhere — a suppression that dropped it
    would be a source-faithfulness regression (techspec §6.10). It lands here,
    on the ACTIVE read surface, rather than behind a graph walk.

    **Append-only and idempotent.** The ref is appended to the end of the list,
    so ``provenance[0]`` — the decay anchor — stays the *earliest*
    observation: re-reading a claim must not silently refresh its age. An
    identical ref already present is a no-op, which is what makes re-harvesting
    an unchanged snapshot safe (runs a level-triggered catch-up sweep,
    so the same snapshot is re-offered routinely). The one sanctioned removal
    is :func:`strip_entry_provenance_refs`, for an operator hard-delete.

    Nothing else about the particle is touched — in particular
    ``confidence.value`` stays immutable and ``asserted_at`` /
    ``asserted_by`` keep recording who first minted the claim.

    The denormalised ``particle_provenance_edges`` index is keyed
    ``(particle_id, corpus_entry_id)``, so it already carries one row per entry:
    a second *snapshot* of an entry the particle is already linked to needs no
    new edge, and the existing edge is deliberately **not** re-pointed at the
    newer snapshot (see ``cascade_superseded_generation``'s ``exclude_ids``,
    which is how the generation cascade is told to leave a
    still-current particle alone — the same treatment carry-forward
    gets).

    Returns:
        ``True`` if the ref was added, ``False`` if it was already present.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        return False
    refs: list[dict[str, Any]] = json.loads(row.provenance_json)
    incoming = {
        "type": ref.type.value,
        "corpus_entry_id": ref.corpus_entry_id,
        "snapshot_id": ref.snapshot_id,
        "location": ref.location,
        "chunk_hash": ref.chunk_hash,
    }
    if any(existing == incoming for existing in refs):
        return False
    refs.append(incoming)
    # Append-only: a sanctioned provenance_json write (D1).
    row.provenance_json = json.dumps(refs)
    existing_edge = await session.get(ProvenanceEdgeRow, (particle_id, ref.corpus_entry_id))
    if existing_edge is None:
        session.add(
            ProvenanceEdgeRow(
                particle_id=particle_id,
                corpus_entry_id=ref.corpus_entry_id,
                snapshot_id=ref.snapshot_id,
                chunk_hash=ref.chunk_hash,
            )
        )
    await session.flush()
    return True


async def strip_entry_provenance_refs(
    session: AsyncSession, particle_id: str, corpus_entry_id: str
) -> int:
    """Remove a deleted corpus entry's ``SOURCE`` refs from a surviving particle.

    **The one sanctioned exception to append-only provenance** (D1).
    :func:`append_provenance_ref` is otherwise the only writer of an existing
    particle's source refs, and it never removes, rewrites or reorders one.
    This function exists only for the operator hard-delete
    (``particles corpus delete``): a ref's location and chunk hash describe
    exactly the content the operator asked to remove, so leaving it in place
    would keep a pointer to deleted content. Nothing else calls it.

    The remaining refs keep their original order. When a removed ref was
    ``provenance[0]``, the next-earliest ref becomes the first element and so
    the decay anchor, which can change the claim's age; that is the
    accepted cost of the delete. ``PARTICLE``-type refs (a derived claim's
    premises) are never removed here. ``confidence.value``, ``asserted_at`` and
    ``asserted_by`` are untouched.

    The particle's row for the entry in ``particle_provenance_edges`` is
    deleted with the refs.

    Raises:
        ValueError: If the particle does not exist, or if removing the refs
            would leave it with no ``SOURCE`` ref. A particle the entry solely
            supports is deleted with the entry, never stripped.

    Returns:
        The number of refs removed (``0`` when the particle cited the entry
        only through its edge row).
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"Particle not found: {particle_id}")
    refs: list[dict[str, Any]] = json.loads(row.provenance_json)
    source = ProvenanceRefType.SOURCE.value
    kept = [
        ref
        for ref in refs
        if not (ref.get("type") == source and ref.get("corpus_entry_id") == corpus_entry_id)
    ]
    if not any(ref.get("type") == source for ref in kept):
        raise ValueError(
            f"Particle {particle_id} has no SOURCE ref beyond entry {corpus_entry_id};"
            " a solely supported particle is deleted, not stripped"
        )
    removed = len(refs) - len(kept)
    if removed:
        # Hard-delete exception: a sanctioned provenance_json write (D1).
        row.provenance_json = json.dumps(kept)
    await session.execute(
        delete(ProvenanceEdgeRow).where(
            ProvenanceEdgeRow.particle_id == particle_id,
            ProvenanceEdgeRow.corpus_entry_id == corpus_entry_id,
        )
    )
    await session.flush()
    return removed


async def get_particle_ids_for_entries(
    session: AsyncSession, corpus_entry_ids: Sequence[str]
) -> set[str]:
    """Particle ids with a provenance edge to any of the given corpus entries.

    Reads the denormalised provenance-edge index in one shot (chunked to stay
    under SQLite's bound-parameter limit). Used by the audit's harvested-scope
    contradiction probe to bound candidate pairs to the
    beliefs this harvest produced or touched.
    """
    ids = list(dict.fromkeys(corpus_entry_ids))
    out: set[str] = set()
    for start in range(0, len(ids), 500):
        result = await session.execute(
            select(ProvenanceEdgeRow.particle_id)
            .where(ProvenanceEdgeRow.corpus_entry_id.in_(ids[start : start + 500]))
            .distinct()
        )
        out.update(str(pid) for pid in result.scalars())
    return out


async def get_particle_ids_changed_since(session: AsyncSession, since: datetime) -> set[str]:
    """Particle ids created or modified at/after ``since`` (delta scope).

    "Created" = ``asserted_at``; "modified" = ``retired_at`` (the write-once
    departure-from-ACTIVE stamp, since content is immutable and
    edits are supersessions, which mint a new ``asserted_at``). A rewritten
    adjudicability default joins the scope through its event instead, in the
    consolidation pass's composition, so a restamp that changed nothing does
    not. Feeds ``scope_particle_ids`` on the seams
    so a scheduled census probes only what moved since the previous run's
    watermark.
    """
    result = await session.execute(
        select(ParticleRow.id).where(
            or_(ParticleRow.asserted_at >= since, ParticleRow.retired_at >= since)
        )
    )
    return {str(pid) for pid in result.scalars()}


async def list_retirements_in_range(
    session: AsyncSession, *, since: datetime | None, until: datetime
) -> list[tuple[str, str | None]]:
    """``(id, status_reason)`` for every belief that left ACTIVE in ``[since, until)``.

    Keyed on the write-once ``retired_at`` stamp, so a belief that
    hopped ACTIVE → PROVENANCE_STALE → SUPERSEDED retires once, at its first
    hop, with its current reason. ``since=None`` opens the window at the start
    of the store. Born-retired rows carry no stamp and never appear. The closure
    measure's retirement feed (``operations.closure_measure``).
    """
    stmt = select(ParticleRow.id, ParticleRow.status_reason).where(
        ParticleRow.retired_at.is_not(None), ParticleRow.retired_at < until
    )
    if since is not None:
        stmt = stmt.where(ParticleRow.retired_at >= since)
    result = await session.execute(stmt)
    return [(str(pid), reason) for pid, reason in result.all()]


async def list_ids_asserted_by_in_range(
    session: AsyncSession, asserted_by: str, *, since: datetime | None, until: datetime
) -> list[str]:
    """Ids of particles ``asserted_by`` one identity with ``asserted_at`` in ``[since, until)``."""
    stmt = select(ParticleRow.id).where(
        ParticleRow.asserted_by == asserted_by, ParticleRow.asserted_at < until
    )
    if since is not None:
        stmt = stmt.where(ParticleRow.asserted_at >= since)
    result = await session.execute(stmt)
    return [str(pid) for pid in result.scalars()]


async def get_particles_for_entry(session: AsyncSession, corpus_entry_id: str) -> list[Particle]:
    """Return every particle (any status) whose provenance traces to the entry.

    Keyed on ``corpus_entry_id`` via the provenance edge, so particles
    re-extracted from later snapshots of the same entry are included. Used by
    the ``corpus retract`` operation to partition by status.
    """
    result = await session.execute(
        select(ParticleRow)
        .join(ProvenanceEdgeRow, ProvenanceEdgeRow.particle_id == ParticleRow.id)
        .where(ProvenanceEdgeRow.corpus_entry_id == corpus_entry_id)
        .distinct()
    )
    return [r.to_model() for r in result.scalars()]


async def stamp_scope_exemption_for_entry(session: AsyncSession, corpus_entry_id: str) -> int:
    """Stamp the scope exemption on one entry's stored particles.

    Returns the number of rows changed. The stamp is a deterministic function
    of the entry's tags — no LLM, no re-classification — so applying it to
    particles an earlier run already wrote is a *restamp*, not a reindex; that
    is why rule-sourcing departs from "reindex is the relabelling
    path" (which is right for a classification, wrong for a policy over stored
    labels).

    Idempotent: only rows the exemption actually changes are written, so a
    second pass reports 0. Never touches ``confidence`` — scope governs
    visibility only (§Decision 3).

    Whether the entry *is* exempt is the caller's decision (see
    ``particles.extraction.scope.is_scope_exempt_source``); this accessor only
    performs the write.
    """
    from particles.extraction.scope import apply_source_exemption

    result = await session.execute(
        select(ParticleRow)
        .join(ProvenanceEdgeRow, ProvenanceEdgeRow.particle_id == ParticleRow.id)
        .where(ProvenanceEdgeRow.corpus_entry_id == corpus_entry_id)
        .distinct()
    )
    changed = 0
    for row in result.scalars():
        properties = json.loads(row.properties_json) if row.properties_json else None
        stamped = apply_source_exemption(properties)
        if stamped is not properties:
            row.properties_json = json.dumps(stamped)
            changed += 1
    return changed


async def set_particle_property(
    session: AsyncSession, particle_id: str, key: str, value: Any
) -> bool:
    """Set one ``properties`` key on a stored particle; ``False`` if there is no such particle.

    An annotation curated in place: nothing else about the row is
    touched. Used to stamp an INCONSISTENCY record with the second reading
    that confirmed it (``conflict:reading``).
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        return False
    properties = json.loads(row.properties_json) if row.properties_json else {}
    properties[key] = value
    row.properties_json = json.dumps(properties)
    return True


async def set_supersedes_if_unset(
    session: AsyncSession, particle_id: str, predecessor_id: str
) -> bool:
    """Name ``predecessor_id`` as the claim ``particle_id`` replaced, unless one is named.

    The lineage pointer of a claim written before its predecessor's
    retirement was decided, as the reconcile sweep sets it.
    Returns whether the pointer was written. Flushes nothing; the caller commits.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None or row.supersedes is not None:
        return False
    row.supersedes = predecessor_id
    return True


async def get_particles_by_status(session: AsyncSession, status: Status) -> list[Particle]:
    result = await session.execute(select(ParticleRow).where(ParticleRow.status == status.value))
    return [r.to_model() for r in result.scalars()]


async def get_active_narratives(session: AsyncSession) -> list[Particle]:
    """Return every ACTIVE NARRATIVE particle.

    The per-narrative note loops in the prose exporters need only the NARRATIVE
    set. The Obsidian and Logseq exporters filter it out of the full ACTIVE list
    they already hold; the wiki exporter has no such list, so it asks for the
    narratives directly rather than paying a second full-store load.
    """
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.particle_type == ParticleType.NARRATIVE.value,
        )
    )
    return [r.to_model() for r in result.scalars()]


async def list_particles_filtered(
    session: AsyncSession,
    *,
    status: Status | None = None,
    subject_id: str | None = None,
    limit: int | None = 50,
    offset: int = 0,
) -> list[Particle]:
    """Paginated, status/subject-filtered particle listing — no embeddings.

    Read-only accessor used by the MCP ``particles_list`` tool (and any
    other caller that needs lightweight particle summaries without the
    embedding blob). Particles are ordered by ``asserted_at`` descending
    so the most recently extracted items appear first; ties are broken by
    ``id`` for a stable page boundary across calls.

    Args:
        session: Active async SQLAlchemy session.
        status: Optional ``Status`` filter (e.g. ``Status.INCONSISTENCY``).
        subject_id: Optional subject filter via the ``particle_subjects``
            join table.
        limit: Maximum particles to return (default 50). Must be > 0; ``None`` is
            no limit, for a caller that filters the listing before paging it.
        offset: Number of particles to skip before returning results
            (default 0). Combine with ``limit`` to page through the full set.

    Returns:
        List of ``Particle`` models. The embedding column is never read,
        keeping responses small for MCP-client consumption.
    """
    from particles.store.subject_store import ParticleSubjectRow

    stmt = select(ParticleRow)
    if status is not None:
        stmt = stmt.where(ParticleRow.status == status.value)
    if subject_id is not None:
        stmt = stmt.join(
            ParticleSubjectRow,
            ParticleSubjectRow.particle_id == ParticleRow.id,
        ).where(ParticleSubjectRow.subject_id == subject_id)
    stmt = stmt.order_by(ParticleRow.asserted_at.desc(), ParticleRow.id).offset(offset).limit(limit)
    result = await session.execute(stmt)
    return [row.to_model() for row in result.scalars()]


async def compute_context_fingerprint(session: AsyncSession) -> str:
    """Compute the SHA-256 fingerprint of the current ACTIVE-particle baseline.

    Per spec §16.1, the algorithm is:
      1. Identify all ACTIVE particles in the store.
      2. Sort their UUIDs lexicographically.
      3. SHA-256 of the concatenated sorted UUIDs (no delimiter).

    Step 1 is the query below; steps 2–3 are
    :func:`particles.core.fingerprint.context_fingerprint`, shared with the
    conformance runner so the procedure exists once.

    Returns a 64-character hex digest. An empty store returns the SHA-256
    of the empty string, which is the canonical baseline for a fresh store.
    """
    result = await session.execute(
        select(ParticleRow.id).where(ParticleRow.status == Status.ACTIVE.value)
    )
    return context_fingerprint(row[0] for row in result.all())


async def get_inconsistency_particles(session: AsyncSession) -> list[Particle]:
    return await get_particles_by_status(session, Status.INCONSISTENCY)


async def get_census_records(session: AsyncSession) -> list[Particle]:
    """Every census INCONSISTENCY record the nightly disclosure opened, open or closed.

    A record keeps its ``conflict:origin`` marker for life, so the closed ones
    (``RETRACTED`` by every close path) are found the same way as the open
    ones. ``PROVENANCE_STALE`` stays in the status filter for a record the
    trust cascade closed before 1.192.15 and that came back through a restore
    of an older bundle, which migration 053 never saw. The ``LIKE`` is a cheap
    pre-filter over those statuses; the marker is confirmed on the parsed
    properties.
    """
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status.in_(
                [
                    Status.INCONSISTENCY.value,
                    Status.RETRACTED.value,
                    Status.PROVENANCE_STALE.value,
                ]
            ),
            ParticleRow.properties_json.like(f'%"{ORIGIN_KEY}"%'),
        )
    )
    return [p for p in (row.to_model() for row in result.scalars().all()) if is_census_record(p)]


async def get_cascade_closed_record_ids(session: AsyncSession) -> set[str]:
    """The INCONSISTENCY records the trust cascade closed, read off its REVIEW particles.

    The cascade writes no operator event, so the REVIEW particle it writes per
    record (``asserted_by`` :data:`~particles.core.conflict_review.CASCADE_ACTOR`)
    is what tells a cascade close from a review.
    """
    result = await session.execute(
        select(ParticleRow.content).where(
            ParticleRow.particle_type == ParticleType.REVIEW.value,
            ParticleRow.asserted_by == CASCADE_ACTOR,
        )
    )
    return {rid for (content,) in result.all() if (rid := cascade_reviewed_record_id(content))}


async def get_inconsistency_backrefs(session: AsyncSession) -> dict[str, str]:
    """Map each particle id referenced by an open INCONSISTENCY -> that INCONSISTENCY id.

    The §6.6 INCONSISTENCY particle records its conflicting pair as PARTICLE-type
    provenance refs whose ``corpus_entry_id`` carries the referenced particle
    UUID (the field name is legacy; see ``build_inconsistency_particle``). This
    backref lets a read surface mark a returned ACTIVE belief as *contested*:
    the surviving (ACTIVE) side of a conflict is referenced here;
    the quarantined loser is PROVENANCE_STALE and never reaches a query result.
    Cost is one INCONSISTENCY-status scan — acceptable at memory-store scale
    (is the general scaling lever).
    """
    return inconsistency_backrefs(await get_inconsistency_particles(session))


def inconsistency_backrefs(records: Sequence[Particle]) -> dict[str, str]:
    """The :func:`get_inconsistency_backrefs` map, built from records already loaded.

    A caller that has run the INCONSISTENCY status scan for another reason
    (the lint pass that also reports each open record) builds
    the map from that scan instead of running it twice. A belief named by
    several records maps to the first; the badge needs only one.
    """
    backrefs: dict[str, str] = {}
    for inc in records:
        for ref in inc.provenance:
            if ref.type == ProvenanceRefType.PARTICLE:
                backrefs.setdefault(ref.corpus_entry_id, inc.id)
    return backrefs


async def count_active_dependents(session: AsyncSession, particle_ids: set[str]) -> dict[str, int]:
    """Count ACTIVE particles depending on each id through the provenance DAG.

    A particle *depends on* another when its ``provenance`` carries a
    ``PARTICLE``-type ref whose ``corpus_entry_id`` is the other's UUID (the
    field name is legacy; see ``build_inconsistency_particle``). This is the
    reverse of the edge ``_check_retraction_propagation`` walks forward — pure
    aggregation of the existing DAG, no new detection logic. Used as the
    dependency-count leverage signal: a wrong belief many ACTIVE particles rest
    on outranks an isolated one.

    Returns a count for every id in ``particle_ids`` (0 when nothing depends on
    it). A particle is not counted as its own dependent.
    """
    counts: dict[str, int] = {pid: 0 for pid in particle_ids}
    if not particle_ids:
        return counts
    # Two columns, and only the rows whose provenance names a particle at all:
    # building every ACTIVE claim as a model to read its refs held 1.5 GB on a
    # 113,000-claim store. The LIKE is a prefilter; the type is checked below.
    marker = json.dumps(ProvenanceRefType.PARTICLE.value)
    result = await session.execute(
        select(ParticleRow.id, ParticleRow.provenance_json).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.provenance_json.contains(marker, autoescape=True),
        )
    )
    for pid, provenance_json in result.all():
        seen: set[str] = set()
        for ref in json.loads(provenance_json):
            if ref["type"] != ProvenanceRefType.PARTICLE.value:
                continue
            target = ref["corpus_entry_id"]
            if target in particle_ids and target != pid and target not in seen:
                seen.add(target)
                counts[target] += 1
    return counts


async def get_active_particles_with_embeddings(
    session: AsyncSession,
    min_confidence: float = 0.0,
    subject_id: str | None = None,
) -> list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]]]]:
    """Return all ACTIVE particles that have embeddings, for cosine similarity search.

    Rows come back in ``(confidence_value, rowid)`` order: the order SQLite's
    scan of ``ix_particles_status_confidence`` has always produced, made
    explicit so the subject-filtered plan below and the candidate cache
    (:mod:`particles.store.candidate_cache`) return the same order. The order
    matters downstream only for ties, which a stable sort keeps in it.
    """
    from particles.store.subject_store import ParticleSubjectRow

    if subject_id is None:
        q = select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.confidence_value >= min_confidence,
            ParticleRow.embedding_json.isnot(None),
        )
    else:
        # Start from the subject's links, not from every ACTIVE row. With no
        # table statistics SQLite prefers ix_particles_status_confidence for
        # the status and confidence terms and probes the join once per ACTIVE
        # row; ``|| ''`` and ``+ 0`` leave the comparisons unchanged and make
        # those two terms unindexable (SQLite's documented way to disqualify
        # an index), so the plan walks ix_particle_subjects_subject_id and
        # looks each linked particle up by id.
        q = (
            select(ParticleRow)
            .join(ParticleSubjectRow, ParticleSubjectRow.particle_id == ParticleRow.id)
            .where(
                ParticleSubjectRow.subject_id == subject_id,
                ParticleRow.status.concat("") == Status.ACTIVE.value,
                (ParticleRow.confidence_value + 0) >= min_confidence,
                ParticleRow.embedding_json.isnot(None),
            )
        )
    q = q.order_by(ParticleRow.confidence_value, literal_column("particles.rowid"))
    result = await session.execute(q)
    rows = result.scalars().all()
    current_id = get_embedding_model_id()
    out: list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]]]] = []
    skipped = 0
    for row in rows:
        # a vector embedded under a different model lives in a
        # different space; comparing it to the current query embedding is
        # meaningless. Skip it loudly rather than corrupt the ranking. NULL is a
        # legacy row, grandfathered as the historical default model.
        stored_id = row.embedding_model_id or LEGACY_EMBEDDING_MODEL_ID
        if stored_id != current_id:
            skipped += 1
            continue
        emb = decode_embedding(row.embedding_json)  # type: ignore[arg-type]
        out.append((row.to_model(), emb))
    if skipped:
        log_skipped_embedding_models(skipped, current_id)
    return out


async def get_active_particles_with_embeddings_by_ids(
    session: AsyncSession, particle_ids: Collection[str]
) -> list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]]]]:
    """:func:`get_active_particles_with_embeddings`, restricted to ``particle_ids``.

    The same filters (ACTIVE, an embedding, the current embedding model) and
    the same ``(confidence_value, rowid)`` order, so a search over the result
    breaks ties as a search over the whole set would. It reads only the named
    rows: the bounded re-read a belief write runs under the writer lock
    (security review 2026-10-31-2, AE5).
    """
    ids = sorted(set(particle_ids))
    if not ids:
        return []
    rowid: ColumnClause[Any] = literal_column("particles.rowid")
    found: list[tuple[ParticleRow, int]] = []
    for i in range(0, len(ids), 500):
        result = await session.execute(
            select(ParticleRow, rowid).where(
                ParticleRow.id.in_(ids[i : i + 500]),
                ParticleRow.status == Status.ACTIVE.value,
                ParticleRow.embedding_json.isnot(None),
            )
        )
        found.extend((row, rid) for row, rid in result)
    found.sort(key=lambda hit: (hit[0].confidence_value, hit[1]))
    current_id = get_embedding_model_id()
    out: list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]]]] = []
    skipped = 0
    for row, _rid in found:
        if (row.embedding_model_id or LEGACY_EMBEDDING_MODEL_ID) != current_id:
            skipped += 1
            continue
        out.append((row.to_model(), decode_embedding(row.embedding_json)))  # type: ignore[arg-type]
    if skipped:
        log_skipped_embedding_models(skipped, current_id)
    return out


@dataclass(frozen=True, slots=True)
class RetractionAnchors:
    """The explicitly retracted beliefs the restatement finder compares against.

    ``anchors`` holds ``(particle, vector, retired_at)`` for the current embedding model,
    the most recently retracted first, at most the cap. The counts say what
    could not be compared: a vector under another model, no vector, or past
    the cap.
    """

    anchors: list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]], datetime | None]]
    other_model: int = 0
    without_vector: int = 0
    left_out: int = 0


async def get_retraction_anchors(session: AsyncSession, limit: int) -> RetractionAnchors:
    """Every belief retracted with ``EXPLICIT_RETRACTION``, most recently retracted first.

    The order is ``retired_at`` descending (a row with none last), then
    ``asserted_at`` descending. Only the first ``limit`` current-model vectors
    are decoded.
    """
    rows = (
        (
            await session.execute(
                select(ParticleRow)
                .where(
                    ParticleRow.status == Status.RETRACTED.value,
                    ParticleRow.status_reason == StatusReason.EXPLICIT_RETRACTION.value,
                )
                .order_by(
                    ParticleRow.retired_at.desc().nulls_last(),
                    ParticleRow.asserted_at.desc(),
                    ParticleRow.id,
                )
            )
        )
        .scalars()
        .all()
    )
    current_id = get_embedding_model_id()
    anchors: list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]], datetime | None]] = []
    other_model = without_vector = left_out = 0
    for row in rows:
        if row.embedding_json is None:
            without_vector += 1
        elif (row.embedding_model_id or LEGACY_EMBEDDING_MODEL_ID) != current_id:
            other_model += 1
        elif len(anchors) >= limit:
            left_out += 1
        else:
            anchors.append((row.to_model(), decode_embedding(row.embedding_json), row.retired_at))
    return RetractionAnchors(
        anchors=anchors, other_model=other_model, without_vector=without_vector, left_out=left_out
    )


async def count_active_other_model(session: AsyncSession) -> int:
    """ACTIVE beliefs with a vector under an embedding model other than the current one."""
    stored = func.coalesce(ParticleRow.embedding_model_id, LEGACY_EMBEDDING_MODEL_ID)
    result = await session.execute(
        select(func.count(ParticleRow.id)).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.embedding_json.isnot(None),
            stored != get_embedding_model_id(),
        )
    )
    return int(result.scalar_one())


def decode_embedding(embedding_json: str) -> np.ndarray[Any, np.dtype[np.float32]]:
    """The stored JSON embedding as the ``float32`` vector every loader returns."""
    return np.array(json.loads(embedding_json), dtype=np.float32)


def log_skipped_embedding_models(skipped: int, current_id: str) -> None:
    """Warn that ``skipped`` ACTIVE rows were left out of a cosine search."""
    log.warning(
        "Skipped %d ACTIVE particle(s) whose embedding model id != %r during "
        "cosine search — their vectors live in a different embedding space. "
        "Re-extract / re-embed them to make them searchable again.",
        skipped,
        current_id,
    )


async def get_active_particles_with_claims(
    session: AsyncSession,
    min_confidence: float = 0.0,
    subject_id: str | None = None,
) -> list[Particle]:
    """All ACTIVE particles carrying an annotated structured claim.

    The structural-scan loader: unlike the cosine loaders it does
    **not** require an embedding — a structural filter selects claims by their
    form, and an un-embedded particle's claim is as filterable as any other.
    ``min_confidence`` is the same raw-value SQL superset prefilter the
    semantic path uses (every effective-confidence factor is ≤ 1.0, so
    effective ≤ raw and the prefilter can never drop a row the read-time
    effective check would keep).
    """
    from particles.store.subject_store import ParticleSubjectRow

    q = select(ParticleRow).where(
        ParticleRow.status == Status.ACTIVE.value,
        ParticleRow.confidence_value >= min_confidence,
        ParticleRow.structured_claim_json.isnot(None),
    )
    if subject_id is not None:
        q = q.join(
            ParticleSubjectRow,
            ParticleSubjectRow.particle_id == ParticleRow.id,
        ).where(ParticleSubjectRow.subject_id == subject_id)
    result = await session.execute(q)
    return [row.to_model() for row in result.scalars().all()]


async def get_particles_with_claims_as_of(
    session: AsyncSession,
    as_of: datetime,
    min_confidence: float = 0.0,
    subject_id: str | None = None,
) -> list[tuple[Particle, datetime | None]]:
    """All-statuses claim-carrying loader for the as-of lens.

    The structural sibling of :func:`get_particles_with_embeddings_as_of`
    (modes compose with ``--as-of`` unchanged): every particle
    carrying a structured claim whose ``asserted_at <= as_of``, with the §2a
    ``retired_at`` storage column threaded alongside for the ``AsOfView``
    ladder. No embedding is required — the structural modes never embed.
    """
    from particles.store.subject_store import ParticleSubjectRow

    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=UTC)
    q = select(ParticleRow).where(
        ParticleRow.confidence_value >= min_confidence,
        ParticleRow.structured_claim_json.isnot(None),
    )
    if subject_id is not None:
        q = q.join(
            ParticleSubjectRow,
            ParticleSubjectRow.particle_id == ParticleRow.id,
        ).where(ParticleSubjectRow.subject_id == subject_id)
    result = await session.execute(q)
    out: list[tuple[Particle, datetime | None]] = []
    for row in result.scalars().all():
        asserted = row.asserted_at
        if asserted.tzinfo is None:
            asserted = asserted.replace(tzinfo=UTC)
        if asserted > as_of:
            continue
        out.append((row.to_model(), row.retired_at))
    return out


async def get_particles_with_embeddings_as_of(
    session: AsyncSession,
    as_of: datetime,
    min_confidence: float = 0.0,
    subject_id: str | None = None,
) -> list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]], datetime | None]]:
    """All-statuses candidate loader for the as-of read lens.

    Sibling of :func:`get_active_particles_with_embeddings` (which remains the
    ``as_of=None`` fast path, so the default query plan is untouched): loads
    every particle **across statuses** with an embedding present whose
    ``asserted_at <= as_of`` — the "it had been asserted" half of the
    visibility predicate. A timezone-naive stored ``asserted_at`` is
    assumed UTC, matching the query path's existing comparison. The
    "not yet retired" half (the §2 reconstruction ladder) is the
    ``AsOfView``'s job in ``operations/query/as_of.py`` — this loader is
    deliberately mechanical.

    Returns ``(particle, embedding, retired_at)`` triples; ``retired_at`` is
    the §2a storage column (rung 0 of the ladder), threaded alongside because
    it is storage metadata, not a ``Particle`` field. Vectors embedded under a
    different model are skipped, exactly as the ACTIVE-only loader does.
    """
    from particles.store.subject_store import ParticleSubjectRow

    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=UTC)
    q = select(ParticleRow).where(
        ParticleRow.confidence_value >= min_confidence,
        ParticleRow.embedding_json.isnot(None),
    )
    if subject_id is not None:
        q = q.join(
            ParticleSubjectRow,
            ParticleSubjectRow.particle_id == ParticleRow.id,
        ).where(ParticleSubjectRow.subject_id == subject_id)
    result = await session.execute(q)
    rows = result.scalars().all()
    current_id = get_embedding_model_id()
    out: list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]], datetime | None]] = []
    skipped = 0
    for row in rows:
        asserted = row.asserted_at
        if asserted.tzinfo is None:
            asserted = asserted.replace(tzinfo=UTC)
        if asserted > as_of:
            continue
        stored_id = row.embedding_model_id or LEGACY_EMBEDDING_MODEL_ID
        if stored_id != current_id:
            skipped += 1
            continue
        emb = np.array(json.loads(row.embedding_json), dtype=np.float32)  # type: ignore[arg-type]
        out.append((row.to_model(), emb, row.retired_at))
    if skipped:
        log.warning(
            "Skipped %d particle(s) whose embedding model id != %r during as-of "
            "cosine search — their vectors live in a different embedding space "
            ".",
            skipped,
            current_id,
        )
    return out


async def get_retired_at(session: AsyncSession, particle_id: str) -> datetime | None:
    """Read one particle's ``retired_at`` storage column.

    Storage metadata is not carried on the ``Particle`` model, so callers that
    need the stamp (the as-of ladder's rung 0, tests, diagnostics) read it
    through this narrow accessor. Returns ``None`` for an ACTIVE / born-retired
    / pre-migration row — and raises for a missing particle.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"Particle {particle_id} not found")
    return row.retired_at


async def is_born_retired(session: AsyncSession, particle_id: str) -> bool:
    """Read one particle's ``born_retired`` storage column.

    True for an INCONSISTENCY record or a quarantined conflict loser,
    neither of which was ever believed, whatever its status and
    reason read today. Raises for a missing
    particle, as :func:`get_retired_at` does.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"Particle {particle_id} not found")
    return row.born_retired


async def load_born_retired_ids(session: AsyncSession) -> frozenset[str]:
    """Every id stored with ``born_retired`` set.

    The as-of lens loads this once per query beside its rung 1 and 2 maps. The
    set holds only INCONSISTENCY records and quarantine losers, a small share
    of any store.
    """
    result = await session.execute(select(ParticleRow.id).where(ParticleRow.born_retired.is_(True)))
    return frozenset(result.scalars().all())


async def update_uncertainty_nature(
    session: AsyncSession,
    particle_id: str,
    uncertainty_nature: UncertaintyNature,
) -> None:
    """Update only the uncertainty_nature of a particle — no status transition required."""
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"Particle {particle_id} not found")
    row.uncertainty_nature = uncertainty_nature.value
    await session.flush()


async def get_inconsistency_particles_by_domain(
    session: AsyncSession, domain: str, limit: int = 500
) -> list[Particle]:
    """Return open INCONSISTENCY particles whose domain_hint matches domain (Extension B)."""
    result = await session.execute(
        select(ParticleRow)
        .where(
            ParticleRow.status == Status.INCONSISTENCY.value,
            ParticleRow.domain_hint == domain,
        )
        .limit(limit)
    )
    return [row.to_model() for row in result.scalars().all()]


async def count_particles_by_status(session: AsyncSession) -> dict[str, int]:
    from sqlalchemy import func

    result = await session.execute(
        select(ParticleRow.status, func.count(ParticleRow.id)).group_by(ParticleRow.status)
    )
    return {row[0]: row[1] for row in result}


async def count_active_particles_by_calibration_source(
    session: AsyncSession,
) -> dict[str, int]:
    """Distribution of calibration_source across ACTIVE particles."""
    from sqlalchemy import func

    result = await session.execute(
        select(
            ParticleRow.confidence_calibration_source,
            func.count(ParticleRow.id),
        )
        .where(ParticleRow.status == Status.ACTIVE.value)
        .group_by(ParticleRow.confidence_calibration_source)
    )
    return {row[0]: row[1] for row in result}


async def get_active_particles_with_extractor_version(
    session: AsyncSession, extractor_version: str
) -> list[Particle]:
    """Return ACTIVE particles whose ``extractor_ref.version`` equals this value.

    The SQL ``contains`` clause is a superset prefilter only; the parsed
    ``extractor_ref`` ``version`` key is then exact-matched in Python — the
    same pattern (and for the same reason) as
    :func:`get_active_particles_for_chunk_hash`. Substring matching alone has
    no key discrimination, so a version string false-hits on an extractor
    *name* that happens to contain it, and ``1.0`` false-hits ``1.0.0``.
    Over-selection is not benign here: this helper backs
    ``reindex --extractor-version``, and reindex supersedes what it
    re-extracts.
    """
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.extractor_ref_json.contains(extractor_version, autoescape=True),
        )
    )
    particles: list[Particle] = []
    for row in result.scalars():
        p = row.to_model()
        if p.extractor_ref is not None and p.extractor_ref.version == extractor_version:
            particles.append(p)
    return particles


async def get_active_particles_with_extractor_id(
    session: AsyncSession, extractor_id: str
) -> list[Particle]:
    """Return ACTIVE particles whose ``extractor_ref.name`` equals this value.

    Use this when a shared upstream (e.g. a prompt change in general.py) affects
    multiple extractors that delegate to it and you want to re-extract every
    particle produced by a specific extractor regardless of recorded version.

    As with :func:`get_active_particles_with_extractor_version`, the SQL
    ``contains`` clause is a prefilter and the parsed ``name`` key is
    exact-matched in Python: ids nest as substrings (``gist`` inside
    ``github-gist-extractor``), and a bare ``contains`` would also hit a
    *version* that spelled the id.
    """
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.extractor_ref_json.contains(extractor_id, autoescape=True),
        )
    )
    particles: list[Particle] = []
    for row in result.scalars():
        p = row.to_model()
        if p.extractor_ref is not None and p.extractor_ref.name == extractor_id:
            particles.append(p)
    return particles


async def get_active_particles_with_provider_model(
    session: AsyncSession, provider_model: str
) -> list[Particle]:
    """Return ACTIVE particles stamped with this ``"<provider>:<model>"`` pairing.

    The reindex scope. **Exact equality on a dedicated column** — no
    substring prefilter over ``extractor_ref_json`` and no Python-side
    re-check, as the two helpers above need. Pairings nest as substrings
    (``openai:gpt-5.6`` is a prefix of ``openai:gpt-5.6-luna``), so a
    substring scope would silently sweep in the sibling model this exists to
    separate. Rows with a NULL stamp never match:
    unrecorded is not a pairing, and re-extracting them is the operator's
    remedy, not something a model-scoped query may guess at.
    """
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.extraction_provider_model == provider_model,
        )
    )
    return [row.to_model() for row in result.scalars()]


async def latest_extraction_provider_model(session: AsyncSession, extractor_id: str) -> str | None:
    """The pairing that minted this store's most recent claim from ``extractor_id``.

    Reads the newest stamped particles first and exact-matches the parsed
    extractor name in Python, for the substring reason the helpers above give.
    ``None`` when the extractor has minted no stamped claim here. Any status:
    the question is which model the store extracts with, not which claims
    survive.
    """
    stmt = (
        select(ParticleRow.extractor_ref_json, ParticleRow.extraction_provider_model)
        .where(
            ParticleRow.extraction_provider_model.is_not(None),
            ParticleRow.extractor_ref_json.contains(extractor_id, autoescape=True),
        )
        .order_by(ParticleRow.asserted_at.desc())
        .limit(200)
    )
    for ref_json, provider_model in (await session.execute(stmt)).all():
        if _extractor_name(ref_json) == extractor_id:
            return str(provider_model)
    return None


async def get_active_particles_for_chunk_hash(
    session: AsyncSession,
    corpus_entry_id: str,
    chunk_hash: str,
    extractor_id: str,
    extractor_version: str,
) -> list[Particle]:
    """Return ACTIVE particles eligible for chunk-hash carry-forward.

    A particle matches when **any** of its provenance refs names
    ``(corpus_entry_id, chunk_hash)`` — read from the refs themselves, not from
    the edge index, whose one row per (particle, entry) keeps the *first*
    chunk hash and is never re-pointed. A claim folded in from another source,
    or re-observed after its line moved into a different chunk,
    carries the chunk it is in now only on its refs; an edge-keyed lookup
    missed it, so it was neither carried nor re-emitted and the generation
    cascade retired a line the file still stated. The edge join
    narrows to the entry, and the SQL ``contains`` clauses are a superset
    prefilter; both the ref and the ``extractor_ref`` name/version are matched
    exactly in Python (substring matching alone would false-hit on ids that
    contain other ids, e.g. ``gist`` inside ``github-gist-extractor``). A name
    or version mismatch is a cache miss so that EXTRACTOR_VERSION bumps still
    force re-extraction.

    **A chunk whose claims are not all still ACTIVE is a miss.** When a
    particle this chunk stated was retired because its source moved on — the
    generation cascade, or a same-lineage update (``RETRACTED_DEPENDENCY`` /
    ``SUPERSEDED_BY_UPDATE``) — and the chunk's text is back, carrying the
    survivors forward would leave the restated claim retired for as long as
    the chunk stays unchanged. Re-extracting costs one call and lets the
    survivors fold by duplicate suppression and the restated claim mint again.
    Once an ACTIVE particle of the chunk holds the same content,
    the retired one no longer forces a miss, so the cost is paid once.
    """
    result = await session.execute(
        select(ParticleRow)
        .join(
            ProvenanceEdgeRow,
            ProvenanceEdgeRow.particle_id == ParticleRow.id,
        )
        .where(
            ProvenanceEdgeRow.corpus_entry_id == corpus_entry_id,
            ParticleRow.provenance_json.contains(chunk_hash, autoescape=True),
            ParticleRow.extractor_ref_json.contains(extractor_id, autoescape=True),
            ParticleRow.extractor_ref_json.contains(extractor_version, autoescape=True),
        )
    )
    particles: list[Particle] = []
    moved_on: set[str] = set()
    for row in result.scalars():
        p = row.to_model()
        ref = p.extractor_ref
        if ref is None or ref.name != extractor_id or ref.version != extractor_version:
            continue
        if not any(
            r.corpus_entry_id == corpus_entry_id and r.chunk_hash == chunk_hash
            for r in p.provenance
        ):
            continue
        if p.status is Status.ACTIVE:
            particles.append(p)
        elif p.status_reason in _SOURCE_MOVED_ON:
            moved_on.add(p.content)
    # A retired claim an ACTIVE particle of this chunk already restates (the
    # re-extraction that followed the last miss) no longer forces one.
    if moved_on - {p.content for p in particles}:
        return []
    return particles


#: Retirements that say "the source stopped stating this", which a restatement
#: of the same chunk reverses (see :func:`get_active_particles_for_chunk_hash`).
_SOURCE_MOVED_ON = frozenset({StatusReason.RETRACTED_DEPENDENCY, StatusReason.SUPERSEDED_BY_UPDATE})


# Inverted carry-forward coupling: the Engine registers this
# store lookup with the Client-layer ``incremental`` module at import time, so
# chunked extraction (``extract_with_carry_forward``) consults the store
# without ``incremental`` importing any Engine module. Registering from the
# store side keeps it robust: any store access imports this module, so the hook
# is set before carry-forward ever runs. Engine→Client import is allowed.
register_carry_forward_lookup(get_active_particles_for_chunk_hash)


async def get_active_particles_at_schema_versions(
    session: AsyncSession, schema_versions: Sequence[str]
) -> list[Particle]:
    """Return ACTIVE particles stamped with any of ``schema_versions``.

    The caller names the stamps (D5: the older minors of the SDK's
    major, read from :func:`count_active_particles_by_schema_version`), so the
    selection is an ``IN`` over the indexed column rather than a ``!=`` that
    would also sweep in newer and incompatible stamps.
    """
    if not schema_versions:
        return []
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.schema_version.in_(list(schema_versions)),
        )
    )
    return [row.to_model() for row in result.scalars()]


#: The particle types expected to carry an embedding: every known type but the
#: ``REVIEW`` audit record, which is written without one by design.
_EMBEDDABLE_TYPES: list[str] = [t.value for t in ParticleType if t is not ParticleType.REVIEW]


def _carries_unrecognised_member() -> Any:
    """SQL: a row holding a member of an open enum this SDK does not know.

    Covers the open columns a housekeeping replacement would lose. A structured
    claim's term kinds live in JSON and are left out: the annotation is derived
    and regenerates on any re-mint.
    """
    return or_(
        ParticleRow.particle_type.not_in(known_values(ParticleType)),
        ParticleRow.assertion_modality.not_in(known_values(AssertionModality)),
        ParticleRow.confidence_calibration_source.not_in(known_values(CalibrationSource)),
        and_(
            ParticleRow.status_reason.is_not(None),
            ParticleRow.status_reason.not_in(known_values(StatusReason)),
        ),
    )


async def get_active_particles_with_unrecognised_members(session: AsyncSession) -> list[Particle]:
    """ACTIVE particles holding a member of an open enum this SDK does not know.

    A housekeeping replacement treats each as written by a newer SDK, whatever
    its stamp, because a newer SDK may write a newer member into an older row
    by a column update.
    """
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value, _carries_unrecognised_member()
        )
    )
    return [row.to_model() for row in result.scalars()]


async def count_unrecognised_members(session: AsyncSession) -> dict[tuple[str, str], int]:
    """``{(field, value): count}`` over every row holding an unknown open-enum member.

    The census behind lint's ``UNRECOGNISED_ENUM_MEMBER`` finding.
    Each open column is grouped on its own, over every status.
    """
    columns: list[tuple[str, Any, type[StrEnum]]] = [
        ("particle_type", ParticleRow.particle_type, ParticleType),
        ("assertion_modality", ParticleRow.assertion_modality, AssertionModality),
        ("calibration_source", ParticleRow.confidence_calibration_source, CalibrationSource),
        ("status_reason", ParticleRow.status_reason, StatusReason),
    ]
    out: dict[tuple[str, str], int] = {}
    for name, column, enum in columns:
        result = await session.execute(
            select(column, func.count())
            .where(column.is_not(None), column.not_in(known_values(enum)))
            .group_by(column)
        )
        for value, count in result.all():
            out[(name, str(value))] = int(count)
    return out


async def get_active_particles(session: AsyncSession) -> list[Particle]:
    """Return all ACTIVE particles as models. Loads all rows into memory."""
    result = await session.execute(
        select(ParticleRow).where(ParticleRow.status == Status.ACTIVE.value)
    )
    return [row.to_model() for row in result.scalars()]


async def get_active_derived_particles(session: AsyncSession) -> list[Particle]:
    """Return ACTIVE particles with ``calibration_source == DERIVED``.

    The derived population is expected to stay small (bounded by the per-cycle
    promotion cap), so consumers — the revalidation ladder, the read-time
    stale-support discount, the projection premise suppression — load it whole.
    """
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.confidence_calibration_source == CalibrationSource.DERIVED.value,
        )
    )
    return [row.to_model() for row in result.scalars()]


def _stamped_update_retirements(
    after: tuple[datetime, str] | None,
) -> Select[ParticleRow, datetime | None]:
    """Update retirements a transition stamped, keyed ``(retired_at, id)``."""
    instant = ParticleRow.retired_at.label("instant")
    query = select(ParticleRow, instant).where(
        ParticleRow.status_reason == StatusReason.SUPERSEDED_BY_UPDATE.value,
        ParticleRow.retired_at.is_not(None),
    )
    if after is not None:
        at, pid = after
        query = query.where(
            or_(
                ParticleRow.retired_at > at,
                and_(ParticleRow.retired_at == at, ParticleRow.id > pid),
            )
        )
    return query


def _born_demoted_update_retirements(
    after: tuple[datetime, str] | None,
) -> Select[ParticleRow, datetime]:
    """Rung 2.5 mirror losers, born demoted, keyed by their event.

    A born-demoted loser never left ACTIVE, so it carries no ``retired_at``;
    its instant is the ``occurred_at`` of the ``UPDATE_SUPERSESSION`` event
    that names it, joined through the indexed refs. The winner the same event
    names is ACTIVE, so only the loser matches.
    """
    instant = func.min(OperatorEventRow.occurred_at).label("instant")
    query = (
        select(ParticleRow, instant)
        .join(
            OperatorEventRefRow,
            and_(
                OperatorEventRefRow.ref_kind == EventRefKind.PARTICLE.value,
                OperatorEventRefRow.ref_id == ParticleRow.id,
            ),
        )
        .join(OperatorEventRow, OperatorEventRow.event_id == OperatorEventRefRow.event_id)
        .where(
            OperatorEventRow.event_type == OperatorEventType.UPDATE_SUPERSESSION.value,
            ParticleRow.status_reason == StatusReason.SUPERSEDED_BY_UPDATE.value,
            ParticleRow.born_retired.is_(True),
            ParticleRow.retired_at.is_(None),
        )
        .group_by(ParticleRow.id)
    )
    if after is not None:
        at, pid = after
        query = query.having(or_(instant > at, and_(instant == at, ParticleRow.id > pid)))
    return query


def _as_utc(at: datetime) -> datetime:
    return at if at.tzinfo is not None else at.replace(tzinfo=UTC)


async def get_update_retirements_after(
    session: AsyncSession,
    after: tuple[datetime, str] | None,
    *,
    limit: int | None = None,
) -> list[tuple[Particle, datetime]]:
    """Claims retired as ``SUPERSEDED_BY_UPDATE``, oldest retirement first.

    ``after`` is the ``(instant, id)`` cursor of the last one a previous run
    examined; ``None`` starts from the first. A row a transition retired is
    keyed on its ``retired_at``; a rung 2.5 mirror loser, born demoted with no
    ``retired_at``, on the ``occurred_at`` of the ``UPDATE_SUPERSESSION``
    event naming it. Both instants are read under the writer
    lock, so they are one clock. The two streams are read in key order and
    merged; ties are broken by id, so the cursor is strict.
    """
    out: list[tuple[datetime, str, ParticleRow, datetime]] = []
    for build in (_stamped_update_retirements, _born_demoted_update_retirements):
        query = build(after).order_by("instant", ParticleRow.id)
        if limit is not None:
            query = query.limit(limit)
        for row, instant in (await session.execute(query)).all():
            assert instant is not None  # both streams filter or key on a set instant
            out.append((_as_utc(instant), row.id, row, instant))
    out.sort(key=lambda item: (item[0], item[1]))
    if limit is not None:
        out = out[:limit]
    return [(row.to_model(), instant) for _, _, row, instant in out]


async def count_update_retirements_after(
    session: AsyncSession, after: tuple[datetime, str] | None
) -> int:
    """How many update retirements lie past ``after`` (the pass's waiting count).

    Counts both streams :func:`get_update_retirements_after` walks, keyed the
    same way.
    """
    total = 0
    for build in (_stamped_update_retirements, _born_demoted_update_retirements):
        query = select(func.count()).select_from(build(after).subquery())
        total += int((await session.execute(query)).scalar_one())
    return total


#: The demotions that name a replacing claim: a later claim retired this one as
#: its replacement. ``RETRACTED_DEPENDENCY`` and the merge / review
#: reasons are not replacements, and ``SUPERSEDED_BY_REINDEX`` is the same
#: source read again, so neither is a pair an operator can rule on.
REPLACEMENT_DEMOTIONS: frozenset[StatusReason] = frozenset(
    {
        StatusReason.SUPERSEDED_BY_UPDATE,
        StatusReason.DOCUMENT_SUPERSEDED,
        StatusReason.SUPERSEDED_BY_REANCHOR,
    }
)


async def get_recorded_demotions(session: AsyncSession) -> list[tuple[Particle, Particle]]:
    """Each retired claim whose replacing claim is on record, newest retirement first.

    Returns ``(retired, replacement)`` pairs: ``retired`` carries one of
    :data:`REPLACEMENT_DEMOTIONS` and is no longer ACTIVE, and ``replacement``
    is the ACTIVE claim whose ``supersedes`` names it, or, when none does, the
    winner an ``UPDATE_SUPERSESSION`` event records (a second claim one winner
    retired by update, whose ``supersedes`` already named another). A demotion
    that left neither (a document sweep demotion, an update retirement written
    before the event existed) has no pair to show and is not returned.
    """
    replacement = aliased(ParticleRow)
    query = (
        select(ParticleRow, replacement)
        .join(replacement, replacement.supersedes == ParticleRow.id)
        .where(
            ParticleRow.status_reason.in_([r.value for r in REPLACEMENT_DEMOTIONS]),
            ParticleRow.status != Status.ACTIVE.value,
            replacement.status == Status.ACTIVE.value,
        )
        .order_by(ParticleRow.retired_at.desc(), ParticleRow.id)
    )
    seen: set[str] = set()
    found: list[tuple[ParticleRow, ParticleRow]] = []
    for retired_row, replacement_row in (await session.execute(query)).all():
        if retired_row.id in seen:
            continue
        seen.add(retired_row.id)
        found.append((retired_row, replacement_row))
    found.extend(await _event_recorded_demotions(session, seen))
    instants = await _update_supersession_instants(
        session,
        [row.id for row, _ in found if row.retired_at is None and row.born_retired],
    )
    found.sort(key=lambda pair: (_retired_sort_key(pair[0], instants), pair[0].id))
    return [(retired.to_model(), replacement.to_model()) for retired, replacement in found]


def _retired_sort_key(row: ParticleRow, instants: Mapping[str, datetime]) -> float:
    # Newest retirement first; an undated one last. A born-demoted loser is
    # dated by the event that retired it.
    at = row.retired_at if row.retired_at is not None else instants.get(row.id)
    if at is None:
        return float("inf")
    return -_as_utc(at).timestamp()


async def _update_supersession_instants(
    session: AsyncSession, particle_ids: Sequence[str]
) -> dict[str, datetime]:
    """The earliest ``UPDATE_SUPERSESSION`` event naming each id, through the indexed refs."""
    out: dict[str, datetime] = {}
    ids = list(dict.fromkeys(particle_ids))
    for i in range(0, len(ids), 500):
        query = (
            select(OperatorEventRefRow.ref_id, func.min(OperatorEventRow.occurred_at))
            .join(OperatorEventRow, OperatorEventRow.event_id == OperatorEventRefRow.event_id)
            .where(
                OperatorEventRow.event_type == OperatorEventType.UPDATE_SUPERSESSION.value,
                OperatorEventRefRow.ref_kind == EventRefKind.PARTICLE.value,
                OperatorEventRefRow.ref_id.in_(ids[i : i + 500]),
            )
            .group_by(OperatorEventRefRow.ref_id)
        )
        out.update({pid: at for pid, at in (await session.execute(query)).all()})
    return out


async def _event_recorded_demotions(
    session: AsyncSession, seen: set[str]
) -> list[tuple[ParticleRow, ParticleRow]]:
    """Update retirements whose winner only an ``UPDATE_SUPERSESSION`` event names."""
    payloads = (
        await session.execute(
            select(OperatorEventRow.payload).where(
                OperatorEventRow.event_type == OperatorEventType.UPDATE_SUPERSESSION.value
            )
        )
    ).scalars()
    winners: dict[str, str] = {}
    for payload in payloads:
        retired_id = str((payload or {}).get("retired_id") or "")
        winner_id = str((payload or {}).get("winner_id") or "")
        if retired_id and winner_id and retired_id not in seen:
            winners.setdefault(retired_id, winner_id)
    if not winners:
        return []
    rows: dict[str, ParticleRow] = {}
    ids = list({*winners, *winners.values()})
    for i in range(0, len(ids), 500):
        result = await session.execute(
            select(ParticleRow).where(ParticleRow.id.in_(ids[i : i + 500]))
        )
        rows.update({row.id: row for row in result.scalars()})
    out: list[tuple[ParticleRow, ParticleRow]] = []
    for retired_id, winner_id in winners.items():
        retired, winner = rows.get(retired_id), rows.get(winner_id)
        if (
            retired is not None
            and winner is not None
            and retired.status != Status.ACTIVE.value
            and retired.status_reason in {r.value for r in REPLACEMENT_DEMOTIONS}
            and winner.status == Status.ACTIVE.value
        ):
            seen.add(retired_id)
            out.append((retired, winner))
    return out


async def get_particles_by_ids(
    session: AsyncSession, particle_ids: Sequence[str]
) -> dict[str, Particle]:
    """Bulk-fetch particles by id (any status). Missing ids are absent from the map."""
    if not particle_ids:
        return {}
    out: dict[str, Particle] = {}
    ids = list(dict.fromkeys(particle_ids))
    for i in range(0, len(ids), 500):
        result = await session.execute(
            select(ParticleRow).where(ParticleRow.id.in_(ids[i : i + 500]))
        )
        for row in result.scalars():
            out[row.id] = row.to_model()
    return out


async def get_asserted_at(
    session: AsyncSession, particle_ids: Collection[str], *, active_only: bool = False
) -> dict[str, datetime]:
    """``asserted_at`` for each of ``particle_ids`` the store holds.

    Reads the two columns only, never the row: a caller that wants ages for
    the claims on a set of cards must not build every ACTIVE claim to get them
    (113,000 claims held 1.5 GB). ``active_only`` leaves out a claim that is
    not ACTIVE. Missing ids are absent from the map.
    """
    out: dict[str, datetime] = {}
    ids = sorted(set(particle_ids))
    for i in range(0, len(ids), 500):
        stmt = select(ParticleRow.id, ParticleRow.asserted_at).where(
            ParticleRow.id.in_(ids[i : i + 500])
        )
        if active_only:
            stmt = stmt.where(ParticleRow.status == Status.ACTIVE.value)
        for pid, at in (await session.execute(stmt)).all():
            out[pid] = at
    return out


async def get_active_particles_by_ids(
    session: AsyncSession, particle_ids: Collection[str]
) -> list[Particle]:
    """The ACTIVE particles among ``particle_ids``, in rowid order.

    Rowid order is the order :func:`get_particles_by_status` returns the ACTIVE
    set in on SQLite (its plan walks ``ix_particles_status``), so a reader that
    needs only some of that set reads the same sequence without loading the
    rest. Missing and retired ids are left out.
    """
    ids = sorted(set(particle_ids))
    if not ids:
        return []
    rowid: ColumnClause[Any] = literal_column("particles.rowid")
    found: list[tuple[int, Particle]] = []
    for i in range(0, len(ids), 500):
        result = await session.execute(
            select(ParticleRow, rowid).where(
                ParticleRow.id.in_(ids[i : i + 500]),
                ParticleRow.status == Status.ACTIVE.value,
            )
        )
        found.extend((rid, row.to_model()) for row, rid in result)
    found.sort(key=lambda hit: hit[0])
    return [p for _, p in found]


async def get_embeddings_by_ids(
    session: AsyncSession, particle_ids: Sequence[str]
) -> dict[str, np.ndarray[Any, np.dtype[np.float32]]]:
    """Stored embeddings by particle id, any status.

    A retired claim keeps the vector it was stored with, so a pass that
    compares a retired claim with ACTIVE ones reads it here rather than
    re-encoding it. A vector from another embedding model is left out, as in
    :func:`get_active_particles_with_embeddings`, and so is a
    row with none; missing ids are absent from the map.
    """
    if not particle_ids:
        return {}
    current_id = get_embedding_model_id()
    out: dict[str, np.ndarray[Any, np.dtype[np.float32]]] = {}
    ids = list(dict.fromkeys(particle_ids))
    for i in range(0, len(ids), 500):
        result = await session.execute(
            select(ParticleRow.id, ParticleRow.embedding_json, ParticleRow.embedding_model_id)
            .where(ParticleRow.id.in_(ids[i : i + 500]))
            .where(ParticleRow.embedding_json.isnot(None))
        )
        for row in result.all():
            if row[1] is None or (row[2] or LEGACY_EMBEDDING_MODEL_ID) != current_id:
                continue
            out[row[0]] = decode_embedding(row[1])
    return out


async def get_superseding_particle(session: AsyncSession, superseded_id: str) -> Particle | None:
    """Return the particle whose ``supersedes`` points at ``superseded_id``.

    Follows one hop of the revision chain (a SUPERSEDED premise is
    replaced by its successor in the updated premise set). When several rows
    claim the same predecessor (re-extraction races), the most recently
    asserted one wins.
    """
    result = await session.execute(
        select(ParticleRow)
        .where(ParticleRow.supersedes == superseded_id)
        .order_by(ParticleRow.asserted_at.desc())
    )
    row = result.scalars().first()
    return row.to_model() if row else None


async def get_particles_in_window_scope(
    session: AsyncSession,
    min_confidence: float = 0.0,
    subject_id: str | None = None,
    *,
    require_embedding: bool = False,
    require_claim: bool = False,
) -> list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]] | None, datetime | None]]:
    """The candidate loader for the window route (§4).

    Every **dated** particle (``valid_from`` set) **across statuses**: a
    window read admits a retired claim for the period it held, and the
    predicate in :mod:`particles.core.validity` decides membership. The
    born-retired exclusion and the close rule are the Engine's job in
    ``operations/query/window.py``; this loader is deliberately mechanical,
    the shape of :func:`get_particles_with_embeddings_as_of`.

    ``require_embedding`` is the semantic path (vectors embedded under another
    model are skipped, as every cosine loader does); ``require_claim`` the
    structural path; neither is the listing. Returns ``(particle, embedding or
    None, retired_at)`` triples, ``retired_at`` being the storage column the
    close rule reads.
    """
    from particles.store.subject_store import ParticleSubjectRow

    q = select(ParticleRow).where(
        ParticleRow.confidence_value >= min_confidence,
        ParticleRow.valid_from.isnot(None),
    )
    if require_embedding:
        q = q.where(ParticleRow.embedding_json.isnot(None))
    if require_claim:
        q = q.where(ParticleRow.structured_claim_json.isnot(None))
    if subject_id is not None:
        q = q.join(
            ParticleSubjectRow,
            ParticleSubjectRow.particle_id == ParticleRow.id,
        ).where(ParticleSubjectRow.subject_id == subject_id)
    result = await session.execute(q)
    current_id = get_embedding_model_id()
    out: list[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]] | None, datetime | None]] = []
    skipped = 0
    for row in result.scalars().all():
        emb: np.ndarray[Any, np.dtype[np.float32]] | None = None
        if require_embedding:
            stored_id = row.embedding_model_id or LEGACY_EMBEDDING_MODEL_ID
            if stored_id != current_id:
                skipped += 1
                continue
            emb = np.array(json.loads(row.embedding_json), dtype=np.float32)  # type: ignore[arg-type]
        out.append((row.to_model(), emb, row.retired_at))
    if skipped:
        log.warning(
            "Skipped %d dated particle(s) whose embedding model id != %r during a "
            "window search — their vectors live in a different embedding space "
            ".",
            skipped,
            current_id,
        )
    return out


async def count_active_undated(session: AsyncSession) -> int:
    """How many ACTIVE particles carry no ``valid_from`` (disclosure)."""
    result = await session.execute(
        select(func.count())
        .select_from(ParticleRow)
        .where(ParticleRow.status == Status.ACTIVE.value, ParticleRow.valid_from.is_(None))
    )
    return int(result.scalar_one())


async def load_valid_from_by_ids(
    session: AsyncSession, particle_ids: Collection[str]
) -> dict[str, tuple[datetime | None, str | None]]:
    """``{id: (valid_from, valid_from_basis)}`` for the ids given.

    The close rule reads a successor's start under every basis but ``coarse``;
    the basis rides in ``properties_json``, so both come back together.
    """
    from particles.core.validity import VALID_FROM_BASIS_KEY

    ids = list(particle_ids)
    out: dict[str, tuple[datetime | None, str | None]] = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        result = await session.execute(
            select(ParticleRow.id, ParticleRow.valid_from, ParticleRow.properties_json).where(
                ParticleRow.id.in_(chunk)
            )
        )
        for pid, valid_from, props_json in result.all():
            basis: str | None = None
            if props_json:
                try:
                    raw = json.loads(props_json).get(VALID_FROM_BASIS_KEY)
                    basis = str(raw) if raw is not None else None
                except ValueError:
                    basis = None
            if valid_from is not None and valid_from.tzinfo is None:
                valid_from = valid_from.replace(tzinfo=UTC)
            out[pid] = (valid_from, basis)
    return out


@dataclass(frozen=True)
class ValidityRecordRow:
    """One particle's validity record as stored."""

    particle_id: str
    status: str
    content: str
    valid_from: datetime | None
    valid_kind: str | None
    valid_until: datetime | None
    basis: str | None
    rule: str | None


async def get_validity_records(
    session: AsyncSession, *, statuses: Sequence[Status] = (Status.ACTIVE,)
) -> list[ValidityRecordRow]:
    """Column-only read of every particle's validity record, for the backfill's scope."""
    from particles.core.validity import VALID_FROM_BASIS_KEY, VALID_FROM_RULE_KEY

    result = await session.execute(
        select(
            ParticleRow.id,
            ParticleRow.status,
            ParticleRow.content,
            ParticleRow.valid_from,
            ParticleRow.valid_kind,
            ParticleRow.valid_until,
            ParticleRow.properties_json,
        ).where(ParticleRow.status.in_([s.value for s in statuses]))
    )
    rows: list[ValidityRecordRow] = []
    for pid, status, content, valid_from, valid_kind, valid_until, props_json in result.all():
        basis = rule = None
        if props_json:
            try:
                props = json.loads(props_json)
                basis = props.get(VALID_FROM_BASIS_KEY)
                rule = props.get(VALID_FROM_RULE_KEY)
            except ValueError:
                pass
        rows.append(
            ValidityRecordRow(
                particle_id=pid,
                status=status,
                content=content,
                valid_from=valid_from,
                valid_kind=valid_kind,
                valid_until=valid_until,
                basis=str(basis) if basis is not None else None,
                rule=str(rule) if rule is not None else None,
            )
        )
    return rows


async def set_validity_record(
    session: AsyncSession,
    particle_id: str,
    *,
    valid_from: datetime | None,
    valid_kind: ValidKind | None,
    basis: str,
    cue: str | None = None,
    confidence: float | None = None,
    granularity: str | None = None,
    rule: str | None = None,
    preserve: Collection[str] = (),
) -> bool:
    """Write a particle's world-time record and its crumbs. Flushes.

    The one writer the backfill and the operator verb share.
    Touches ``valid_from``, ``valid_kind`` and the ``extraction:valid_from_*``
    properties and nothing else: never ``content``, ``confidence``,
    provenance, ``status`` or ``valid_until``. ``preserve`` names
    the bases that must not be overwritten (the backfill passes ``stated`` and
    ``operator``); the row is re-read here, at write time, so a verdict
    recorded after a run computed its scope is never overwritten. Returns
    whether anything was written.

    Raises:
        ValueError: If the particle is missing, or an EVENT is given while the
            row carries a ``valid_until`` (a moment has one end).
    """
    from particles.core.validity import (
        VALID_FROM_BASIS_KEY,
        VALID_FROM_CONFIDENCE_KEY,
        VALID_FROM_CUE_KEY,
        VALID_FROM_GRANULARITY_KEY,
        VALID_FROM_PROPERTY_KEYS,
        VALID_FROM_RULE_KEY,
    )

    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"set_validity_record: particle {particle_id} not found")
    await session.refresh(row, ["properties_json", "valid_until"])
    properties = json.loads(row.properties_json) if row.properties_json else {}
    if preserve and properties.get(VALID_FROM_BASIS_KEY) in set(preserve):
        return False
    if valid_kind is ValidKind.EVENT and row.valid_until is not None:
        raise ValueError(
            f"set_validity_record: particle {particle_id} carries a valid_until; "
            "an EVENT is a moment and has one end"
        )
    for key in VALID_FROM_PROPERTY_KEYS:
        properties.pop(key, None)
    row.valid_from = valid_from
    row.valid_kind = valid_kind.value if valid_kind else None
    if valid_from is not None:
        properties[VALID_FROM_BASIS_KEY] = basis
        if cue:
            properties[VALID_FROM_CUE_KEY] = cue
        if confidence is not None:
            properties[VALID_FROM_CONFIDENCE_KEY] = confidence
        if granularity:
            properties[VALID_FROM_GRANULARITY_KEY] = granularity
        if rule:
            properties[VALID_FROM_RULE_KEY] = rule
    row.properties_json = json.dumps(properties) if properties else None
    await session.flush()
    return True


async def get_active_particles_with_valid_until(session: AsyncSession) -> list[Particle]:
    """Return ACTIVE particles that have a non-null valid_until (for staleness checks)."""
    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.valid_until.isnot(None),
        )
    )
    return [row.to_model() for row in result.scalars()]


async def get_active_epistemic_particles_with_variance(
    session: AsyncSession,
) -> list[Particle]:
    """Return ACTIVE EPISTEMIC particles with a non-null confidence variance."""
    from particles.core.schema import UncertaintyNature

    result = await session.execute(
        select(ParticleRow).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.uncertainty_nature == UncertaintyNature.EPISTEMIC.value,
            ParticleRow.confidence_variance.isnot(None),
        )
    )
    return [row.to_model() for row in result.scalars()]


async def predicate_census(session: AsyncSession) -> list[tuple[str | None, str]]:
    """``(about-subject id, predicate)`` for every ACTIVE particle's structured claim.

    The census the vocabulary proposal step reads:
    one row per claim, the subject being the resolved Subject the triple is
    about (``None`` when it resolved to none). Reads only the payload column,
    never a whole row, so a store of tens of thousands of claims is one cheap
    scan. Observer-blind, like every maintenance pass.
    """
    result = await session.execute(
        select(ParticleRow.structured_claim_json).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.structured_claim_json.isnot(None),
        )
    )
    out: list[tuple[str | None, str]] = []
    for (payload_json,) in result.all():
        if payload_json is None:
            continue
        payload = json.loads(payload_json)
        predicate = payload.get("predicate", {}).get("value")
        if predicate:
            out.append((payload.get("subject_id"), predicate))
    return out


async def get_particles_needing_structured_claim(
    session: AsyncSession,
    *,
    structurizer_version: str | None = None,
    limit: int | None = None,
) -> list[Particle]:
    """The backfill scope, in one indexed scan.

    Default: ACTIVE particles carrying no structured claim. With
    ``structurizer_version``, ACTIVE particles whose *annotation* was produced
    by a different version — the regeneration scope, mirroring
    ``reindex --extractor-version``.

    Args:
        session: Active async SQLAlchemy session.
        structurizer_version: when given, select annotated particles stamped
            with a version other than this one instead of unannotated ones.
        limit: cap the number of rows returned.
    """
    stmt = select(ParticleRow).where(
        ParticleRow.status == Status.ACTIVE.value,
        *_needs_structured_claim(structurizer_version),
    )
    if limit is not None:
        stmt = stmt.limit(limit)
    result = await session.execute(stmt)
    return [row.to_model() for row in result.scalars()]


def _needs_structured_claim(structurizer_version: str | None) -> tuple[Any, ...]:
    """The backfill scope predicate, shared by the count and the fetch.

    Default (no ``structurizer_version``): particles this structurizer has not
    *attempted* — no stored triple **and** no recorded decline. Excluding
    recorded declines is what makes the pass terminable: a particle whose prose
    has no honest triple would otherwise be re-selected and re-paid on every
    future run, crowding fresh work out of each batch until progress stopped
    (observed: a 500-particle run declined 207, and those 207 led the next
    run's scan).

    With a ``structurizer_version``: everything a *different* version touched —
    both its triples and its declines. A better structurizer deserves another
    look at the prose an older one gave up on, which is the whole point of
    stamping the attempt.

    **Structure-canonical particles are out of scope in both branches.** For a
    ``STRUCTURED`` particle the triple is the *assertion* a parser read from the
    source, not a derived annotation over prose, so the
    content-structurizer regenerating it would overwrite an assertion with an
    LLM's guess at it — precisely what the spec forbids ("backfill writes
    only derived storage"). The right way to redo one is the extractor path:
    bump ``EXTRACTOR_VERSION`` and ``reindex --extractor-version <old>``, which
    mints new particles through the §6.6 ladder. Without the filter, a routine
    ``structure --structurizer-version <v>`` would sweep up every RDF- and
    Wikidata-derived triple, since none of them carries the standalone
    structurizer's version.
    """
    prose_canonical = ParticleRow.canonical_form != CanonicalForm.STRUCTURED.value
    attempted_by_current = ParticleRow.structurizer_version.is_(None)
    if structurizer_version is None:
        # Un-attempted: no payload and no stamp. (A payload without a stamp is
        # unreachable; a stamp without a payload is a recorded decline.)
        return (
            prose_canonical,
            ParticleRow.structured_claim_json.is_(None),
            attempted_by_current,
        )
    return (
        prose_canonical,
        ParticleRow.structurizer_version.isnot(None),
        ParticleRow.structurizer_version != structurizer_version,
    )


async def record_structured_claim_declined(
    session: AsyncSession,
    particle_id: str,
    *,
    structurizer_id: str,
    structurizer_version: str,
) -> None:
    """Record that a structurizer looked at this claim and found no honest triple.

    Writes the stamp with **no payload** — the mirror of a stored annotation.
    The three column states are therefore:

    ===========================  ==================  ============================
    ``structured_claim_json``    ``structurizer_*``  Meaning
    ===========================  ==================  ============================
    NULL                         NULL                never attempted
    NULL                         set                 attempted; declined (§2.9)
    set                          set                 annotated
    set                          NULL                unreachable (corrupt)
    ===========================  ==================  ============================

    This does not make absence illegal — the annotation is still absent, and
    nothing lints for it. It records *that we asked*, so the
    question is not re-paid for on every future run. A later structurizer
    version re-asks by construction (see :func:`_needs_structured_claim`).

    Touches only the stamp columns: never ``content``, ``confidence``, or
    provenance.

    Raises:
        ValueError: If the particle is missing.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"record_structured_claim_declined: particle {particle_id} not found")
    row.structured_claim_json = None
    row.structurizer_id = structurizer_id
    row.structurizer_version = structurizer_version
    row.structured_claim_generated_at = datetime.now(UTC)
    await session.flush()


async def count_particles_needing_structured_claim(
    session: AsyncSession, *, structurizer_version: str | None = None
) -> int:
    """How many ACTIVE particles the backfill still has to do.

    The **uncapped** backlog, deliberately separate from
    :func:`get_particles_needing_structured_claim`, whose ``limit`` is the
    per-run batch cap. Reporting the capped list length as "the scope" would
    tell an operator with a 21 k backlog that 200 particles need annotating —
    a silent truncation, and the number they would size the job from.

    A ``COUNT(*)``, so the dry-run probe does not load rows it will not use.
    """
    from sqlalchemy import func

    stmt = select(func.count(ParticleRow.id)).where(
        ParticleRow.status == Status.ACTIVE.value,
        *_needs_structured_claim(structurizer_version),
    )
    return await session.scalar(stmt) or 0


async def set_structured_claim(
    session: AsyncSession, particle_id: str, claim: StructuredClaim
) -> None:
    """Write (or replace) a particle's annotation. Flushes.

    Touches the payload column and the three stamp columns and **nothing
    else** — never ``content``, ``confidence``, provenance, or ``status``.
    ``canonical_form`` is not written here either: which form
    is the assertion is decided at creation, not by annotating.

    Raises:
        ValueError: If the particle is missing.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"set_structured_claim: particle {particle_id} not found")
    row.structured_claim_json = structured_claim_payload(claim)
    row.structurizer_id = claim.structurizer_id
    row.structurizer_version = claim.structurizer_version
    row.structured_claim_generated_at = claim.generated_at
    await session.flush()


async def count_structured_claim_coverage(session: AsyncSession) -> dict[str, Any]:
    """coverage: how many ACTIVE particles carry an annotation.

    Returns ``{"active": n, "annotated": n, "by_structurizer": {"id@version": n}}``.
    Absence is a legal permanent state, so this is a *count*, never a finding.
    """
    from sqlalchemy import func

    active = await session.scalar(
        select(func.count(ParticleRow.id)).where(ParticleRow.status == Status.ACTIVE.value)
    )
    result = await session.execute(
        select(
            ParticleRow.structurizer_id,
            ParticleRow.structurizer_version,
            func.count(ParticleRow.id),
        )
        .where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.structured_claim_json.isnot(None),
        )
        .group_by(ParticleRow.structurizer_id, ParticleRow.structurizer_version)
    )
    by_structurizer = {f"{sid}@{ver}": count for sid, ver, count in result}
    return {
        "active": active or 0,
        "annotated": sum(by_structurizer.values()),
        "by_structurizer": by_structurizer,
    }


async def count_active_particles_without_embedding(session: AsyncSession) -> int:
    """How many ACTIVE beliefs carry no embedding, so semantic query never retrieves them.

    The query loader (:func:`get_active_particles_with_embeddings`) scores only
    rows with a stored vector, so a belief written while the encoder could not
    load is invisible to every question whatever its text says.
    REVIEW particles are left out: they are audit records of a resolution,
    written without an embedding by design and never meant to answer a query.
    A vector from another embedding model is skipped by the loader too, but it
    is a different gap with a different remedy (the re-embed),
    and this count leaves it out. A count for the quality report, never a
    finding.
    """
    from sqlalchemy import func

    count = await session.scalar(
        select(func.count(ParticleRow.id)).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.embedding_json.is_(None),
            # Named positively, so a type this SDK does not know is left out.
            ParticleRow.particle_type.in_(_EMBEDDABLE_TYPES),
        )
    )
    return int(count or 0)


async def list_active_particles_without_embedding(
    session: AsyncSession, *, limit: int
) -> list[tuple[str, str]]:
    """The ``(id, content)`` of ACTIVE beliefs stored without a vector, oldest first.

    The selection of the consolidation embed pass: the rows
    :func:`count_active_particles_without_embedding` counts, REVIEW records
    left out, ordered by ``asserted_at`` so a backlog larger than ``limit``
    drains oldest first over several runs.
    """
    if limit <= 0:
        return []
    result = await session.execute(
        select(ParticleRow.id, ParticleRow.content)
        .where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.embedding_json.is_(None),
            # Named positively, so a type this SDK does not know is left out.
            ParticleRow.particle_type.in_(_EMBEDDABLE_TYPES),
        )
        .order_by(ParticleRow.asserted_at, ParticleRow.id)
        .limit(limit)
    )
    return [(row.id, row.content) for row in result]


async def fill_particle_embedding(
    session: AsyncSession, particle_id: str, embedding: list[float]
) -> bool:
    """Store a vector on a row that has none, stamped with the current model id.

    The one write of the consolidation embed pass. A single
    conditional ``UPDATE``: it sets ``embedding_json`` and
    ``embedding_model_id`` only where ``embedding_json`` is still NULL and the
    row is still ACTIVE, so a row that has a vector is refused (``False``) and
    never overwritten, and a belief retired since it was selected is left as
    it is.
    Recomputing a vector after a model change is the re-embed,
    not this. No other column is touched, so no status transition is made.

    Returns:
        ``True`` when the row was filled, ``False`` when it was refused (it
        already had a vector, is no longer ACTIVE, or no such row exists).
    """
    from sqlalchemy import update

    result = await session.execute(
        update(ParticleRow)
        .where(
            ParticleRow.id == particle_id,
            ParticleRow.embedding_json.is_(None),
            ParticleRow.status == Status.ACTIVE.value,
        )
        .values(
            embedding_json=json.dumps(embedding),
            embedding_model_id=get_embedding_model_id(),
        )
        .execution_options(synchronize_session="fetch")
    )
    return bool(getattr(result, "rowcount", 0))


async def count_active_particles_with_other_embedding_model(
    session: AsyncSession, current_embedding_model_id: str
) -> int:
    """How many ACTIVE rows carry a vector from a model other than the current one.

    A NULL ``embedding_model_id`` is a legacy row, grandfathered as
    :data:`LEGACY_EMBEDDING_MODEL_ID`, so it counts only when the current model
    differs from that historical default; rows without a vector are not
    counted. The embed pass
    reports it, so a fill on a store whose older vectors every
    loader skips is not reported as a healthy one.
    """
    count = await session.scalar(
        select(func.count(ParticleRow.id)).where(
            ParticleRow.status == Status.ACTIVE.value,
            ParticleRow.embedding_json.isnot(None),
            func.coalesce(ParticleRow.embedding_model_id, LEGACY_EMBEDDING_MODEL_ID)
            != current_embedding_model_id,
        )
    )
    return int(count or 0)


async def has_active_schema_mismatch(session: AsyncSession, schema_version: str) -> bool:
    """True when any ACTIVE particle is stamped outside ``schema_version``'s major.

    The probe behind the compatibility guard (D3). It asks whether any
    ACTIVE row lies outside the half-open range ``["1.", "1/")`` that holds
    exactly the stamps beginning with the major, as two range seeks on
    ``ix_particles_status_schema_version``, so the cost does not grow with the
    store and no full version is ever ordered as text (``"1.10.0"`` sorts
    before ``"1.9.0"`` lexicographically). A stamp of the right major that does
    not parse (``"1.x"``) passes this probe; the guard catches it when it
    counts. ``!=`` would scan every ACTIVE index entry, which is why the
    comparison is split.
    """
    lower, upper = major_prefix_range(schema_version)
    active = ParticleRow.status == Status.ACTIVE.value
    # Selecting the indexed column keeps both lookups on the index alone.
    version = ParticleRow.schema_version
    below = select(version).where(active, version < lower)
    above = select(version).where(active, version >= upper)
    result = await session.execute(select(or_(below.exists(), above.exists())))
    return bool(result.scalar_one())


async def count_active_particles_by_schema_version(session: AsyncSession) -> dict[str, int]:
    """ACTIVE particle counts grouped by schema_version."""
    from sqlalchemy import func

    result = await session.execute(
        select(ParticleRow.schema_version, func.count(ParticleRow.id))
        .where(ParticleRow.status == Status.ACTIVE.value)
        .group_by(ParticleRow.schema_version)
    )
    return {row[0]: row[1] for row in result}


# ---------------------------------------------------------------------------
# the assertion_modality record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModalityRecordRow:
    """One particle's modality record as stored, plus what resolving its stamp needs."""

    particle_id: str
    status: str
    assertion_modality: AssertionModality
    classifier: str | None
    classifier_model: str | None
    classified_at: datetime | None
    extractor_name: str | None
    provider_model: str | None
    minting_snapshot_id: str | None


def _minting_snapshot_id(provenance_json: str) -> str | None:
    """The snapshot of a particle's first SOURCE ref: the extraction that minted it."""
    try:
        refs = json.loads(provenance_json)
    except ValueError:
        return None
    for ref in refs if isinstance(refs, list) else []:
        if ref.get("type") == ProvenanceRefType.SOURCE.value and ref.get("snapshot_id"):
            return str(ref["snapshot_id"])
    return None


def _extractor_name(extractor_ref_json: str | None) -> str | None:
    if not extractor_ref_json:
        return None
    try:
        name = json.loads(extractor_ref_json).get("name")
    except (ValueError, AttributeError):
        return None
    return str(name) if name else None


async def get_modality_records(
    session: AsyncSession,
    *,
    particle_ids: Collection[str] | None = None,
    statuses: Collection[Status] | None = (Status.ACTIVE,),
) -> list[ModalityRecordRow]:
    """Load the modality record of the selected particles.

    ``particle_ids=None`` selects every particle in ``statuses``;
    ``statuses=None`` selects every status. Reads columns only, never the
    embedding, so a store-wide census stays a light scan.
    """
    stmt = select(
        ParticleRow.id,
        ParticleRow.status,
        ParticleRow.assertion_modality,
        ParticleRow.modality_classifier,
        ParticleRow.modality_classifier_model,
        ParticleRow.modality_classified_at,
        ParticleRow.extractor_ref_json,
        ParticleRow.extraction_provider_model,
        ParticleRow.provenance_json,
    ).order_by(ParticleRow.asserted_at, ParticleRow.id)
    if statuses is not None:
        stmt = stmt.where(ParticleRow.status.in_([s.value for s in statuses]))
    if particle_ids is None:
        rows = list((await session.execute(stmt)).all())
    else:
        ids = list(dict.fromkeys(particle_ids))
        rows = []
        for i in range(0, len(ids), 500):
            chunk = stmt.where(ParticleRow.id.in_(ids[i : i + 500]))
            rows.extend((await session.execute(chunk)).all())
    return [
        ModalityRecordRow(
            particle_id=str(r.id),
            status=str(r.status),
            assertion_modality=AssertionModality(r.assertion_modality),
            classifier=r.modality_classifier,
            classifier_model=r.modality_classifier_model,
            classified_at=r.modality_classified_at,
            extractor_name=_extractor_name(r.extractor_ref_json),
            provider_model=r.extraction_provider_model,
            minting_snapshot_id=_minting_snapshot_id(r.provenance_json),
        )
        for r in rows
    ]


async def set_modality_record(
    session: AsyncSession,
    particle_id: str,
    *,
    modality: AssertionModality,
    classifier: str,
    classifier_model: str | None,
    classified_at: datetime,
    preserve_operator: bool = False,
) -> AssertionModality | None:
    """Write a particle's modality record and return the value it replaced. Flushes.

    The one writer the regeneration pass and the operator verdict share.
    Touches the value and its three stamp columns and nothing
    else: never ``content``, ``confidence``, provenance, or ``status``.
    The value is derived from ``content``, so it may be rewritten.

    ``preserve_operator`` is the regeneration pass's guard: the row is re-read
    here, at write time, and an operator verdict on it is left untouched and
    ``None`` returned. A verdict recorded after a run computed its scope is
    therefore never overwritten.

    Raises:
        ValueError: If the particle is missing.
    """
    row = await session.get(ParticleRow, particle_id)
    if row is None:
        raise ValueError(f"set_modality_record: particle {particle_id} not found")
    await session.refresh(row, ["modality_classifier"])
    if preserve_operator and row.modality_classifier == OPERATOR_CLASSIFIER:
        return None
    prior = AssertionModality(row.assertion_modality)
    row.assertion_modality = modality.value
    row.modality_classifier = classifier
    row.modality_classifier_model = classifier_model
    row.modality_classified_at = classified_at
    await session.flush()
    return prior


async def copy_modality_stamp(session: AsyncSession, source_id: str, target_id: str) -> None:
    """Copy the modality stamp between rows. Flushes.

    For a particle minted from another that carries the source's
    ``assertion_modality`` verbatim (quarantine promotion; a
    re-anchor restatement). The value travels on the model; the stamp
    is storage metadata and would otherwise be lost, so an operator verdict
    would silently become a regenerable default on the copy. A NULL source
    stamp leaves the target NULL, which resolves through the same provenance.

    Raises:
        ValueError: If either particle is missing.
    """
    source = await session.get(ParticleRow, source_id)
    target = await session.get(ParticleRow, target_id)
    if source is None or target is None:
        raise ValueError(f"copy_modality_stamp: particle not found ({source_id} → {target_id})")
    target.modality_classifier = source.modality_classifier
    target.modality_classifier_model = source.modality_classifier_model
    target.modality_classified_at = source.modality_classified_at
    await session.flush()
