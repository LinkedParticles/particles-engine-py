# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""What a demotion card says about the retirement it asks about.

A demotion card shows a retired claim and the claim that replaced it. Judging
whether the replacement was right needs the retirement's own record: which
event retired the claim, which rung decided it, the source dates the rung
compared, and whether the claim was ever active. This module reads that record
for one pair; it decides nothing and writes nothing.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.schema import Particle, ProvenanceRefType
from particles.core.status import StatusReason
from particles.ingest.update_supersession import latest_source_date
from particles.store.event_store import (
    EventRefKind,
    OperatorEvent,
    OperatorEventType,
    list_events,
)
from particles.store.particle_store import get_retired_at, is_born_retired

from .cards import DemotionBrief

#: The events that name the claim a replacement demotion was retired by.
RETIREMENT_EVENTS = (
    OperatorEventType.UPDATE_SUPERSESSION,
    OperatorEventType.DOCUMENT_SUPERSESSION,
)


async def retirement_event(session: AsyncSession, retired_id: str) -> OperatorEvent | None:
    """The event that retired ``retired_id`` as replaced, when one names its winner.

    An update or a document supersession records the retired claim and its
    winner. A retirement written before those events existed, and a re-anchor
    restatement, have none.
    """
    for event_type in RETIREMENT_EVENTS:
        for event in await list_events(
            session,
            ref_kind=EventRefKind.PARTICLE,
            ref_id=retired_id,
            event_type=event_type,
            limit=20,
        ):
            payload = event.payload or {}
            winner = payload.get("winner_id")
            if payload.get("retired_id") == retired_id and isinstance(winner, str) and winner:
                return event
    return None


async def restored_as(session: AsyncSession, retired_id: str) -> str | None:
    """The successor ``retired_id`` was restored as, or ``None``."""
    for event in await list_events(
        session,
        ref_kind=EventRefKind.PARTICLE,
        ref_id=retired_id,
        event_type=OperatorEventType.RETIREMENT_RESTORED,
        limit=20,
    ):
        payload = event.payload or {}
        if payload.get("retired_id") == retired_id:
            return str(payload.get("successor_id") or "")
    return None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _source_entries(particle: Particle) -> frozenset[str]:
    """Every corpus entry ``particle`` cites as a source; a restated claim cites several."""
    return frozenset(
        ref.corpus_entry_id for ref in particle.provenance if ref.type is ProvenanceRefType.SOURCE
    )


async def build_demotion_brief(
    session: AsyncSession, retired: Particle, replacement: Particle
) -> DemotionBrief:
    """The retirement record of one ``(retired, replacement)`` pair, for its card.

    The source dates are read as rung 2.5 reads them (the latest dated source
    of each claim), as they stand now, and are filled only for an update
    retirement, the demotion a date usually decides.
    """
    event = await retirement_event(session, retired.id)
    payload = (event.payload or {}) if event is not None else {}
    retired_at: datetime | None = event.occurred_at if event is not None else None
    if retired_at is None:
        retired_at = await get_retired_at(session, retired.id)
    if retired_at is not None and retired_at.tzinfo is None:
        # The store writes naive UTC; the card says so, as its source dates do.
        retired_at = retired_at.replace(tzinfo=UTC)

    retired_date = replacement_date = None
    if retired.status_reason is StatusReason.SUPERSEDED_BY_UPDATE:
        retired_date = await latest_source_date(session, retired)
        replacement_date = await latest_source_date(session, replacement)

    retired_entries, replacement_entries = _source_entries(retired), _source_entries(replacement)
    same_source = (
        bool(retired_entries & replacement_entries)
        if retired_entries and replacement_entries
        else None
    )
    return DemotionBrief(
        retired_id=retired.id,
        replacement_id=replacement.id,
        event_id=event.event_id if event is not None else None,
        retired_at=retired_at,
        route=_text(payload.get("route")),
        decided_by=_text(payload.get("decided_by")),
        born_retired=await is_born_retired(session, retired.id),
        retired_source_date=retired_date,
        replacement_source_date=replacement_date,
        same_source=same_source,
    )
