# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The one read-time lookup for what replaced a retired claim.

Gather / decide / apply (D2): this module reads, for the asked claims,
their status and reason, the rows whose ``supersedes`` names them and the
events of the lineage table that reference them, and hands each claim's
values to the pure :func:`particles.core.lineage.decide_successors`. Nothing is
stored. Every reader that asks what replaced a claim calls
:func:`successors_of` (or :func:`successor_particles`, or for a whole-store
lens :func:`load_lineage_index`), so they all give one answer.

A read by id is addressing, so the lookup applies no observer scope:
it returns ids, and each reader shows a successor as it shows any
claim it names.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.lineage import (
    LINEAGE_EVENT_TYPES,
    Lineage,
    LineageEvent,
    decide_successors,
)
from particles.core.schema import Particle
from particles.core.status import Status, StatusReason
from particles.store.event_store import EventRefKind, OperatorEventRefRow, OperatorEventRow
from particles.store.particle_store import ParticleRow, get_particles_by_ids

_CHUNK = 500


def _chunks(ids: Sequence[str]) -> Iterable[Sequence[str]]:
    for i in range(0, len(ids), _CHUNK):
        yield ids[i : i + _CHUNK]


async def _states(session: AsyncSession, ids: Sequence[str]) -> dict[str, tuple[Status, Any]]:
    """Each asked claim's status and reason, as stored."""
    out: dict[str, tuple[Status, Any]] = {}
    for chunk in _chunks(ids):
        result = await session.execute(
            select(ParticleRow.id, ParticleRow.status, ParticleRow.status_reason).where(
                ParticleRow.id.in_(chunk)
            )
        )
        for pid, status, reason in result.all():
            out[pid] = (Status(status), StatusReason(reason) if reason else None)
    return out


async def _pointers(session: AsyncSession, ids: Sequence[str] | None) -> dict[str, list[str]]:
    """The rows whose ``supersedes`` names each claim, newest first."""
    out: dict[str, list[str]] = defaultdict(list)
    stmt = select(ParticleRow.supersedes, ParticleRow.id).order_by(
        ParticleRow.asserted_at.desc(), ParticleRow.id
    )
    if ids is None:
        result = await session.execute(stmt.where(ParticleRow.supersedes.isnot(None)))
        rows = list(result.all())
    else:
        rows = []
        for chunk in _chunks(ids):
            result = await session.execute(stmt.where(ParticleRow.supersedes.in_(chunk)))
            rows.extend(result.all())
    for predecessor, successor in rows:
        if predecessor is not None:
            out[predecessor].append(successor)
    return out


async def _events(
    session: AsyncSession, ids: Sequence[str] | None
) -> dict[str, list[LineageEvent]]:
    """The lineage-table events referencing each claim, newest first."""
    out: dict[str, list[LineageEvent]] = defaultdict(list)
    stmt = (
        select(OperatorEventRefRow.ref_id, OperatorEventRow.event_type, OperatorEventRow.payload)
        .join(OperatorEventRow, OperatorEventRow.event_id == OperatorEventRefRow.event_id)
        .where(
            OperatorEventRefRow.ref_kind == EventRefKind.PARTICLE.value,
            OperatorEventRow.event_type.in_(LINEAGE_EVENT_TYPES),
        )
        .order_by(OperatorEventRow.occurred_at.desc(), OperatorEventRow.event_id)
    )
    if ids is None:
        rows = list((await session.execute(stmt)).all())
    else:
        rows = []
        for chunk in _chunks(ids):
            rows.extend(
                (await session.execute(stmt.where(OperatorEventRefRow.ref_id.in_(chunk)))).all()
            )
    for ref_id, event_type, payload in rows:
        out[ref_id].append(LineageEvent(event_type=event_type, payload=payload or {}))
    return out


def _decide(
    states: Mapping[str, tuple[Status, Any]],
    pointers: Mapping[str, list[str]],
    events: Mapping[str, list[LineageEvent]],
) -> dict[str, Lineage]:
    """Run the pure decision over each retired claim the gather found."""
    out: dict[str, Lineage] = {}
    for pid, (status, reason) in states.items():
        if status is Status.ACTIVE:
            continue
        out[pid] = decide_successors(
            pid,
            status=status,
            reason=reason,
            pointer_ids=pointers.get(pid, ()),
            events=events.get(pid, ()),
        )
    return out


async def successors_of(session: AsyncSession, ids: Iterable[str]) -> dict[str, Lineage]:
    """What replaced each asked claim, keyed by id.

    An ACTIVE claim, and an id the store does not hold, are left out. Two
    indexed queries per 500 ids, on ``particles.supersedes`` and
    ``operator_event_refs (ref_kind, ref_id)``, plus the status read.
    """
    asked = list(dict.fromkeys(ids))
    if not asked:
        return {}
    states = await _states(session, asked)
    retired = [pid for pid, (status, _) in states.items() if status is not Status.ACTIVE]
    if not retired:
        return {}
    return _decide(
        {pid: states[pid] for pid in retired},
        await _pointers(session, retired),
        await _events(session, retired),
    )


async def successor_of(session: AsyncSession, particle_id: str) -> Lineage | None:
    """:func:`successors_of` for one claim; ``None`` when it is ACTIVE or absent."""
    return (await successors_of(session, [particle_id])).get(particle_id)


async def successor_particles(session: AsyncSession, ids: Iterable[str]) -> dict[str, Particle]:
    """The first successor of each asked claim, loaded; claims with none are left out."""
    lineage = await successors_of(session, ids)
    firsts = {pid: lin.first for pid, lin in lineage.items() if lin.first is not None}
    loaded = await get_particles_by_ids(session, sorted({s for s in firsts.values() if s}))
    return {pid: loaded[sid] for pid, sid in firsts.items() if sid and sid in loaded}


async def successor_particle(session: AsyncSession, particle_id: str) -> Particle | None:
    """The first successor of one claim, loaded, or ``None``."""
    return (await successor_particles(session, [particle_id])).get(particle_id)


async def load_lineage_index(session: AsyncSession, *, pointers: bool = True) -> dict[str, Lineage]:
    """The lineage of every retired claim a pointer or a lineage event names.

    ``pointers=False`` reads the events alone, for a caller that already holds
    every pointer (the as-of index).

    For a whole-store reader (the as-of lens, the gap finding). A retired
    claim nothing names is absent here; :func:`decide_successors` would say
    of it only that its route has no record, which the gap finding computes
    from the claim's own row.
    """
    by_pointer = await _pointers(session, None) if pointers else {}
    events = await _events(session, None)
    named = sorted(set(by_pointer) | set(events))
    states = await _states(session, named)
    return _decide(states, by_pointer, events)
