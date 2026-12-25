# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Lineage-gap detector.

One aggregate, read-only structural finding: how many retired claims sit on a
route that promises a recorded successor (an update, a merge, an explicit
supersede, a re-anchor, a held claim's return, a document sweep) and yet no
pointer and no retiring event names one. A reindex has no per-claim
successor by design and is never counted, nor is a retirement that replaces
nothing (a retraction, a lint demotion), nor a reason this SDK does not know.

Expected only for history written before a route's event existed. Growth
means a writer retired a claim as replaced and recorded no successor.
Read-only: a lost successor cannot be
inferred, so there is no ``--fix``.
"""

from __future__ import annotations

from collections import Counter

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.lineage import LineageBasis, promises_successor, route_for
from particles.core.schema import LintFinding
from particles.core.status import Status, StatusReason
from particles.operations.lineage import successors_of
from particles.store.particle_store import ParticleRow


async def _check_lineage_gaps(session: AsyncSession) -> list[LintFinding]:
    """Aggregate count of retirements whose promised successor no record names."""
    result = await session.execute(
        select(
            ParticleRow.id, ParticleRow.status, ParticleRow.status_reason, ParticleRow.retired_at
        )
        .where(ParticleRow.status != Status.ACTIVE.value)
        .where(ParticleRow.status_reason.isnot(None))
    )
    promised: dict[str, tuple[str, str]] = {}
    for pid, status_value, reason_value, retired_at in result.all():
        if reason_value is None:  # excluded by the WHERE; narrows the type
            continue
        status = Status(status_value)
        reason = StatusReason(reason_value)
        if not promises_successor(status, reason):
            continue
        route = route_for(status, reason)
        assert route is not None  # promises_successor implies a route
        month = retired_at.strftime("%Y-%m") if retired_at is not None else "undated"
        promised[pid] = (route.name, month)
    if not promised:
        return []
    lineage = await successors_of(session, list(promised))
    gaps = Counter(
        promised[pid]
        for pid in promised
        if (found := lineage.get(pid)) is not None and found.basis is LineageBasis.NONE
    )
    if not gaps:
        return []
    total = sum(gaps.values())
    breakdown = ", ".join(f"{route} {month}: {n}" for (route, month), n in sorted(gaps.items()))
    return [
        LintFinding(
            finding_type="LINEAGE_GAP",
            severity="INFO",
            detail=(
                f"{total} retired claim(s) were retired as replaced, but no pointer and "
                f"no retiring event names what replaced them ({breakdown})."
            ),
            recommended_action=(
                "Expected only for history written before a route recorded its "
                "successor. Growth means a writer is retiring claims as replaced "
                "without naming the replacement; find that writer."
            ),
        )
    ]
