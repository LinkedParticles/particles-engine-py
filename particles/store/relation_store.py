# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""SQLAlchemy ORM and helpers for typed particle relations (§6.10).

The relation table is the storage primitive for co-evidential links: typed
edges between two particles indicating that they assert the same underlying
claim. The transitive closure (the *group* of mutually co-evidential
particles) is computed at query time, not persisted, so a group of N
particles stores O(N²) edges in the worst case but real groups are small
(typically 2–5).

Symmetry is per-kind. ``_SYMMETRIC_KINDS`` enumerates the
kinds whose ``(particle_a, particle_b)`` endpoint order is invariant
("A ↔ B" = "B ↔ A"); writers canonicalise to ``(min, max)`` for those
so duplicate logical edges collide at the unique constraint regardless
of insertion order. Asymmetric kinds (``PART_OF`` / ``SEQUENCE_IN``
ACTIVE; ``BOOSTS`` / ``QUOTES`` / ``REPLIES_TO`` /
``MENTIONS`` reserved per registry) preserve the supplied
direction verbatim — for them "A is part of B" is a different fact than
"B is part of A" and the endpoint order carries that information.

The store deliberately does not enforce that referenced particles exist
(no FK). Real workflows insert a particle and a relation in the same
transaction; an FK would force ordering for no operational benefit, and
relations to deleted particles are surfaced as a lint finding rather than
prevented at insert time.
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import DateTime, Float, Index, String, UniqueConstraint, delete, func, or_, select
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.core.open_enum import is_unrecognised, known_values
from particles.core.schema import ParticleRelation, RelationCreatedBy, RelationType
from particles.core.stance import STANCE_KINDS
from particles.db import Base
from particles.store.event_store import EventRefKind, OperatorEventType, record_event

log = logging.getLogger(__name__)


def _canonical_pair(a: str, b: str) -> tuple[str, str]:
    """Return (a, b) sorted lexicographically so the unique constraint catches duplicates."""
    return (a, b) if a <= b else (b, a)


# Kinds whose ``(particle_a, particle_b)`` pair is order-invariant —
# "A ↔ B" represents the same fact as "B ↔ A". The store canonicalises
# the endpoint order for these kinds on every write so duplicate
# insertions of the same logical edge collide at the unique constraint.
# Asymmetric kinds (e.g. ``BOOSTS`` — "A boosts B" ≠ "B boosts A")
# preserve the operator-supplied direction verbatim.
_SYMMETRIC_KINDS: frozenset[RelationType] = frozenset(
    {RelationType.CO_EVIDENTIAL, RelationType.CONTRADICTS}
)


def _endpoints_for_write(a: str, b: str, kind: RelationType) -> tuple[str, str]:
    """Return the ``(particle_a, particle_b)`` pair the row should store.

    Canonicalises for symmetric kinds; preserves the supplied order for
    asymmetric kinds. The single seam every writer + deleter routes
    through so the kind-awareness rule is enforced in one place.
    """
    if kind in _SYMMETRIC_KINDS:
        return _canonical_pair(a, b)
    return (a, b)


class ParticleRelationRow(Base):
    __tablename__ = "particle_relations"

    # Composite primary key plus a unique constraint over the typed pair.
    # The pair is always stored canonicalised, so (a, b) collisions are
    # detected regardless of insertion order.
    particle_a: Mapped[str] = mapped_column(String, primary_key=True)
    particle_b: Mapped[str] = mapped_column(String, primary_key=True)
    relation_type: Mapped[str] = mapped_column(String, primary_key=True)
    created_by: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)

    __table_args__ = (
        UniqueConstraint(
            "particle_a", "particle_b", "relation_type", name="uq_particle_relations_pair_type"
        ),
        # Both endpoints indexed for O(1) neighbour lookup during BFS.
        Index("ix_particle_relations_a", "particle_a", "relation_type"),
        Index("ix_particle_relations_b", "particle_b", "relation_type"),
    )

    def to_model(self) -> ParticleRelation:
        return ParticleRelation(
            particle_a=self.particle_a,
            particle_b=self.particle_b,
            relation_type=RelationType(self.relation_type),
            created_by=RelationCreatedBy(self.created_by),
            created_at=self.created_at,
            confidence=self.confidence,
        )


class RelationEventSite(StrEnum):
    """Where the event recording a relation's creation is written (RA3).

    Every :class:`RelationCreatedBy` maps to one site in
    :data:`RELATION_EVENT_SITE`, so a new kind of writer has to say where its
    disclosure lives before it can write an edge.
    """

    #: :func:`create_relation` writes a ``RELATION_ADDED`` event per edge.
    CREATE_RELATION = "create_relation"
    #: A model verdict wrote the edge: :func:`create_relation` writes the
    #: ``RELATION_ADDED`` event and refuses the edge unless the caller names
    #: the verdict's rung (``decided_by``) and its run (``run_id``).
    #: The event is a disclosure, not an operator's ruling on a card.
    CREATE_RELATION_VERDICT = "create_relation_verdict"
    #: The caller writes one ``DUPLICATES_MERGED`` event per merged group,
    #: naming every member, in the same transaction.
    CALLER_MERGE_EVENT = "caller_merge_event"
    #: Written on the extraction path, which keeps no operator events; the
    #: edge's snapshot and the claims it joins are its record.
    EXTRACTION_UNLOGGED = "extraction_unlogged"


#: Where each kind of relation's creation is disclosed. Total over
#: :class:`RelationCreatedBy`; ``tests/test_relation_event_chokepoint.py``
#: checks it and every ``create_relation`` call site against it.
RELATION_EVENT_SITE: dict[RelationCreatedBy, RelationEventSite] = {
    RelationCreatedBy.MANUAL_CLI: RelationEventSite.CREATE_RELATION,
    RelationCreatedBy.AGENT_ASSERTED: RelationEventSite.CREATE_RELATION,
    RelationCreatedBy.HUMAN_REVIEW: RelationEventSite.CREATE_RELATION,
    RelationCreatedBy.LLM_JUDGE: RelationEventSite.CREATE_RELATION_VERDICT,
    RelationCreatedBy.AUTO_CLUSTER_V1: RelationEventSite.CREATE_RELATION_VERDICT,
    RelationCreatedBy.EXACT_DUPLICATE: RelationEventSite.CALLER_MERGE_EVENT,
    RelationCreatedBy.REREAD_DUPLICATE: RelationEventSite.CALLER_MERGE_EVENT,
    RelationCreatedBy.EXTRACTOR_DIRECT: RelationEventSite.EXTRACTION_UNLOGGED,
    RelationCreatedBy.OBSERVER_DIVERGENCE: RelationEventSite.EXTRACTION_UNLOGGED,
}

_LOGGED_HERE: frozenset[RelationEventSite] = frozenset(
    {RelationEventSite.CREATE_RELATION, RelationEventSite.CREATE_RELATION_VERDICT}
)


def is_verdict_link(created_by: str | None) -> bool:
    """Whether a ``RELATION_ADDED`` event's ``created_by`` names a model verdict.

    Readers that count operator gestures (curation precision) skip such an
    event: the operator ran the pass, but no one ruled on the pair.
    """
    if created_by is None:
        return False
    try:
        kind = RelationCreatedBy(created_by)
    except ValueError:
        return False
    if is_unrecognised(kind):
        # The least-credited creator: an edge this SDK cannot attribute adds no
        # corroboration and counts as no one's gesture.
        return True
    return RELATION_EVENT_SITE[kind] is RelationEventSite.CREATE_RELATION_VERDICT


async def create_relation(
    session: AsyncSession,
    particle_a: str,
    particle_b: str,
    relation_type: RelationType,
    created_by: RelationCreatedBy,
    confidence: float = 1.0,
    *,
    actor: str = "links-add",
    decided_by: str | None = None,
    run_id: str | None = None,
) -> ParticleRelation:
    """Create a relation between two particles.

    The pair is canonicalised so insertion order does not matter. A relation
    between a particle and itself is rejected — a particle does not
    corroborate itself.

    The edge's creation is disclosed where :data:`RELATION_EVENT_SITE` says.
    For a kind this function logs, it writes a ``RELATION_ADDED`` event in the
    caller's transaction naming both particles, credited to ``actor`` (so an
    MCP agent's link is credited to its asserter identity rather than to the
    operator's `links add`). A kind a model verdict writes (``LLM_JUDGE``)
    must name the verdict's rung in ``decided_by`` and the run that applied it
    in ``run_id``; both ride the event's payload (RA3).

    Returns the persisted ``ParticleRelation``. Raises ``ValueError`` for
    self-relations, and for a verdict-written kind missing ``decided_by`` or
    ``run_id``.
    """
    if particle_a == particle_b:
        raise ValueError("Cannot create a relation between a particle and itself")
    site = RELATION_EVENT_SITE[created_by]
    if site is RelationEventSite.CREATE_RELATION_VERDICT and not (decided_by and run_id):
        raise ValueError(
            f"A {created_by.value} relation records the verdict that made it: "
            "pass decided_by and run_id."
        )

    a, b = _endpoints_for_write(particle_a, particle_b, relation_type)
    relation = ParticleRelation(
        particle_a=a,
        particle_b=b,
        relation_type=relation_type,
        created_by=created_by,
        confidence=confidence,
    )
    session.add(
        ParticleRelationRow(
            particle_a=a,
            particle_b=b,
            relation_type=relation_type.value,
            created_by=created_by.value,
            created_at=relation.created_at,
            confidence=confidence,
        )
    )
    await session.flush()
    # a deliberate link (the operator's `links add`, an agent's
    # `link_add`) is logged, and so is a link a model verdict made (RA3): a
    # CO_EVIDENTIAL edge pools the pair at query time, so a verdict that writes
    # one changes what a query returns and has to be disclosed.
    if site in _LOGGED_HERE:
        payload: dict[str, object] = {
            "relation_type": relation_type.value,
            "confidence": confidence,
            "created_by": created_by.value,
        }
        if decided_by is not None:
            payload["decided_by"] = decided_by
        if run_id is not None:
            payload["run_id"] = run_id
        await record_event(
            session,
            actor=actor,
            event_type=OperatorEventType.RELATION_ADDED,
            refs=[(EventRefKind.PARTICLE, a), (EventRefKind.PARTICLE, b)],
            payload=payload,
        )
    return relation


async def record_observer_divergence(
    session: AsyncSession, particle_a: str, particle_b: str
) -> bool:
    """Record a declined, probe-confirmed pair as ``CONTRADICTS``.

    Idempotent: a pair already joined by a ``CONTRADICTS`` edge (by any writer)
    is left alone, so a sweep that meets the same divergence twice writes once.
    Returns ``True`` when an edge was written.
    """
    if particle_a == particle_b:
        return False
    a, b = _endpoints_for_write(particle_a, particle_b, RelationType.CONTRADICTS)
    if await session.get(ParticleRelationRow, (a, b, RelationType.CONTRADICTS.value)) is not None:
        return False
    await create_relation(
        session, a, b, RelationType.CONTRADICTS, RelationCreatedBy.OBSERVER_DIVERGENCE
    )
    return True


async def get_relation(
    session: AsyncSession, particle_a: str, particle_b: str, relation_type: RelationType
) -> ParticleRelation | None:
    """The one stored relation of ``relation_type`` between the pair, or ``None``."""
    a, b = _endpoints_for_write(particle_a, particle_b, relation_type)
    row = await session.get(ParticleRelationRow, (a, b, relation_type.value))
    return row.to_model() if row is not None else None


async def get_relations_for_particle(
    session: AsyncSession,
    particle_id: str,
    relation_type: RelationType | None = None,
) -> list[ParticleRelation]:
    """Return all relations incident to ``particle_id``, optionally typed."""
    stmt = select(ParticleRelationRow).where(
        or_(
            ParticleRelationRow.particle_a == particle_id,
            ParticleRelationRow.particle_b == particle_id,
        )
    )
    if relation_type is not None:
        stmt = stmt.where(ParticleRelationRow.relation_type == relation_type.value)
    result = await session.execute(stmt)
    return [row.to_model() for row in result.scalars()]


async def get_all_relations(
    session: AsyncSession, relation_type: RelationType
) -> list[ParticleRelation]:
    """Return every edge of one kind in the store, in insertion order.

    The store-wide read aggregation behind the contested finder: a
    hygiene surface asks "what in this store is disputed / co-evidential?",
    which is a question about the *edges*, not about a candidate list. Asking
    once and grouping in memory is what lets that finder evaluate every ACTIVE
    belief without the per-particle ``get_incoming`` /
    ``get_co_evidential_group`` walk the read path pays on a bounded top-k.
    """
    result = await session.execute(
        select(ParticleRelationRow)
        .where(ParticleRelationRow.relation_type == relation_type.value)
        .order_by(ParticleRelationRow.created_at)
    )
    return [row.to_model() for row in result.scalars()]


async def get_incoming(
    session: AsyncSession,
    particle_id: str,
    relation_type: RelationType,
) -> list[str]:
    """Return the ``particle_a`` ids of edges pointing *to* ``particle_id``.

    For an asymmetric kind the endpoint order is stored verbatim, so this is
    the directed "who points at me" query: every row whose ``particle_b`` is
    ``particle_id``. Used for narrative constituents — the PART_OF children of
    a NARRATIVE. Ids are returned sorted for deterministic output.
    """
    result = await session.execute(
        select(ParticleRelationRow.particle_a).where(
            ParticleRelationRow.particle_b == particle_id,
            ParticleRelationRow.relation_type == relation_type.value,
        )
    )
    return sorted(result.scalars())


async def get_outgoing(
    session: AsyncSession,
    particle_id: str,
    relation_type: RelationType,
) -> list[str]:
    """Return the ``particle_b`` ids of edges pointing *from* ``particle_id``.

    The directed "what do I point at" query for an asymmetric kind: every row
    whose ``particle_a`` is ``particle_id``. Used for the narratives a particle
    belongs to (its PART_OF parents) and for SEQUENCE_IN successors.
    Ids are returned sorted for deterministic output.
    """
    result = await session.execute(
        select(ParticleRelationRow.particle_b).where(
            ParticleRelationRow.particle_a == particle_id,
            ParticleRelationRow.relation_type == relation_type.value,
        )
    )
    return sorted(result.scalars())


async def get_co_evidential_group(
    session: AsyncSession, particle_id: str, min_confidence: float = 0.0
) -> set[str]:
    """Return the transitive closure of CO_EVIDENTIAL links from ``particle_id``.

    The result always includes ``particle_id`` itself. A particle with no
    CO_EVIDENTIAL links returns ``{particle_id}`` — a singleton group.

    Only edges whose ``effective_equivalence`` is ``>= min_confidence``
    are traversed — graded, threshold-gated collapse over the edge's link
    confidence. The default ``0.0`` reproduces the pre-0106 behaviour of
    collapsing on *any* CO_EVIDENTIAL link (identity lens; the per-observer term
    is reserved).

    Computed via BFS over ``particle_relations``. Real groups are small
    (typically 2–5 members) so the per-query overhead is bounded.
    """
    from particles.core.equivalence import effective_equivalence

    visited: set[str] = {particle_id}
    queue: deque[str] = deque([particle_id])
    while queue:
        current = queue.popleft()
        result = await session.execute(
            select(ParticleRelationRow).where(
                or_(
                    ParticleRelationRow.particle_a == current,
                    ParticleRelationRow.particle_b == current,
                ),
                ParticleRelationRow.relation_type == RelationType.CO_EVIDENTIAL.value,
            )
        )
        for row in result.scalars():
            if effective_equivalence(row.confidence) < min_confidence:
                continue
            neighbour = row.particle_b if row.particle_a == current else row.particle_a
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(neighbour)
    return visited


async def get_co_evidential_parts(
    session: AsyncSession, particle_id: str, min_confidence: float = 0.0
) -> list[frozenset[str]]:
    """``particle_id``'s CO_EVIDENTIAL group, split where only a verdict link joins it.

    The group is :func:`get_co_evidential_group`'s, under the same
    ``min_confidence`` gate. It is cut into the parts that links an operator
    or an extractor made (any ``created_by`` that is not a model verdict,
    :func:`is_verdict_link`) hold together; a member joined to the rest only
    by a verdict link is a part of its own. A group with no verdict link is
    one part. A query merges confidence within each part and never across a
    verdict link, until decides how a judge-made link may count as
    corroboration.
    """
    from particles.core.equivalence import effective_equivalence

    visited: set[str] = {particle_id}
    queue: deque[str] = deque([particle_id])
    held: list[tuple[str, str]] = []
    while queue:
        current = queue.popleft()
        result = await session.execute(
            select(ParticleRelationRow).where(
                or_(
                    ParticleRelationRow.particle_a == current,
                    ParticleRelationRow.particle_b == current,
                ),
                ParticleRelationRow.relation_type == RelationType.CO_EVIDENTIAL.value,
            )
        )
        for row in result.scalars():
            if effective_equivalence(row.confidence) < min_confidence:
                continue
            neighbour = row.particle_b if row.particle_a == current else row.particle_a
            if not is_verdict_link(row.created_by):
                held.append((row.particle_a, row.particle_b))
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(neighbour)
    return split_parts(visited, held)


def split_parts(members: set[str], held: list[tuple[str, str]]) -> list[frozenset[str]]:
    """The connected parts of ``members`` under the ``held`` edges, in id order."""
    parent = {m: m for m in members}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in held:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    parts: dict[str, set[str]] = {}
    for m in members:
        parts.setdefault(find(m), set()).add(m)
    return sorted((frozenset(p) for p in parts.values()), key=min)


async def count_unrecognised_relation_members(session: AsyncSession) -> dict[tuple[str, str], int]:
    """``{(field, value): count}`` for relation kinds and creators this SDK does not know.

    The relation half of lint's ``UNRECOGNISED_ENUM_MEMBER`` census.
    """
    out: dict[tuple[str, str], int] = {}
    columns: list[tuple[str, Any, type[StrEnum]]] = [
        ("relation_type", ParticleRelationRow.relation_type, RelationType),
        ("created_by", ParticleRelationRow.created_by, RelationCreatedBy),
    ]
    for name, column, enum in columns:
        result = await session.execute(
            select(column, func.count()).where(column.not_in(known_values(enum))).group_by(column)
        )
        for value, count in result.all():
            out[(name, str(value))] = int(count)
    return out


async def remove_particle_from_relations(session: AsyncSession, particle_id: str) -> int:
    """Delete every relation of a known *non-stance* kind incident to ``particle_id``.

    An edge of a kind this SDK does not know is kept, like a stance edge.

    Returns the deletion count.

    Called when a particle's status transitions to RETRACTED. Co-evidential
    and narrative edges are deleted: the group survives, but the retracted
    particle leaves it. If a co-evidential group falls to a single member as a
    result, it is dissolved by virtue of having no relations left.

    **Kind-aware exception:** ``ENDORSES`` / ``DISPUTES`` stance
    edges are *preserved* as *dangling* edges rather than hard-deleted. The
    edge is a stance particle's role marker; blindly deleting it
    when a target is retracted would orphan the surviving stance — stripping
    its role marker so it silently drops out of the §4 agreement distribution
    with no lint signal. The dangling edge is excluded from the distribution
    (an endpoint is no longer ACTIVE) but remains inspectable for stance-lint.
    """
    # Named positively: an edge of a kind this SDK does not know may be a role
    # marker like a stance's, so it is kept rather than deleted.
    deletable = [k.value for k in RelationType if k not in STANCE_KINDS]
    result: CursorResult[None] = await session.execute(  # type: ignore[assignment]
        delete(ParticleRelationRow).where(
            or_(
                ParticleRelationRow.particle_a == particle_id,
                ParticleRelationRow.particle_b == particle_id,
            ),
            ParticleRelationRow.relation_type.in_(deletable),
        )
    )
    await session.flush()
    return result.rowcount or 0


async def delete_relation(
    session: AsyncSession,
    particle_a: str,
    particle_b: str,
    relation_type: RelationType,
    *,
    created_by: RelationCreatedBy | None = None,
    actor: str = "links-remove",
) -> bool:
    """Delete a specific typed relation between two particles.

    Args:
        created_by: When given, delete only if the stored edge carries this
            provenance; an unmerge needs it: it withdraws the merge's
            own ``EXACT_DUPLICATE`` edges and must never touch a co-evidential
            link a human or the judge created for the same pair.
        actor: Recorded on the ``RELATION_REMOVED`` event, so a deletion made
            by a revert attributes to the revert rather than to `links remove`.

    Returns True if a row was deleted, False if no matching relation existed.
    """
    a, b = _endpoints_for_write(particle_a, particle_b, relation_type)
    conditions = [
        ParticleRelationRow.particle_a == a,
        ParticleRelationRow.particle_b == b,
        ParticleRelationRow.relation_type == relation_type.value,
    ]
    if created_by is not None:
        conditions.append(ParticleRelationRow.created_by == created_by.value)
    result: CursorResult[None] = await session.execute(  # type: ignore[assignment]
        delete(ParticleRelationRow).where(*conditions)
    )
    await session.flush()
    removed = (result.rowcount or 0) > 0
    if removed:
        payload: dict[str, str] = {"relation_type": relation_type.value}
        if created_by is not None:
            payload["created_by"] = created_by.value
        await record_event(
            session,
            actor=actor,
            event_type=OperatorEventType.RELATION_REMOVED,
            refs=[(EventRefKind.PARTICLE, a), (EventRefKind.PARTICLE, b)],
            payload=payload,
        )
    return removed
