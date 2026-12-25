# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""The shell around the update-starvation rule.

The decision is ``particles.core.update_starvation``. This module reads the run
records it decides over, for the run being recorded (:func:`streak_for_run`)
and for the curation card (:func:`latest_streak`), and words the warning the
nightly log and the report print (:func:`render_starved_line`).
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.update_starvation import (
    PAYLOAD_KEY,
    RunReading,
    StarvedStreak,
    decide_streak,
    reading_of,
)
from particles.store.event_store import OperatorEvent, OperatorEventType, list_events

#: How many earlier run records a run reads. A streak longer than this keeps
#: its start through the block the earlier runs carried.
HISTORY_LIMIT = 200


def _completed_at(event: OperatorEvent) -> datetime:
    raw = (event.payload or {}).get("completed_at")
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            parsed = datetime.fromisoformat(raw)
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    moment = event.occurred_at
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


async def prior_readings(session: AsyncSession) -> list[RunReading]:
    """The store's run records, newest first, as the streak rule reads them."""
    events = await list_events(
        session, event_type=OperatorEventType.CONSOLIDATION_RUN, limit=HISTORY_LIMIT
    )
    return [reading_of(event.payload or {}, _completed_at(event)) for event in events]


async def streak_for_run(
    session: AsyncSession, payload: Mapping[str, Any], completed_at: datetime
) -> StarvedStreak | None:
    """The ``update_starved`` block the run being recorded writes, or ``None``.

    ``payload`` is the run's own record before it is written, so the run is
    classified from the same counts and pass statuses a later run will read.
    """
    window = get_config().consolidation.update_starved_days
    return decide_streak(
        reading_of(payload, completed_at), await prior_readings(session), window_days=window
    )


async def latest_streak(session: AsyncSession) -> StarvedStreak | None:
    """The newest run record's ``update_starved`` block, or ``None``.

    Every run record carries the block while the streak stands, neutral runs
    included, so the newest record alone decides whether the card shows.
    """
    events = await list_events(session, event_type=OperatorEventType.CONSOLIDATION_RUN, limit=1)
    if not events:
        return None
    return StarvedStreak.from_payload((events[0].payload or {}).get(PAYLOAD_KEY))


def render_starved_line(streak: StarvedStreak, counts: Mapping[str, Any] | None = None) -> str:
    """The warning the nightly log and the report print.

    ``counts`` is the latest run's census block; its gather counts are named
    when it carries them (a neutral run that carried the streak forward has
    none worth naming).
    """
    since = streak.since.astimezone(UTC).strftime("%Y-%m-%d")
    days = f"{streak.days} day" + ("" if streak.days == 1 else "s")
    line = (
        f"update starved   attribution refused every pair the update sweep gathered, "
        f"{days} running since {since}"
    )
    gathered = (counts or {}).get("update_gathered_pairs")
    refused = (counts or {}).get("update_attribution_declined")
    if isinstance(gathered, int) and isinstance(refused, int) and gathered:
        line += f" (last run: {refused} of {gathered} refused by attribution)"
    return (
        line + ". The store reconciles in the multi regime and the gathered pairs name no "
        "common author, contributor set or owner harvest."
    )
