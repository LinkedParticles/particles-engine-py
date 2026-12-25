# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Store for per-belief utility evidence — the usefulness lens.

The *utility evidence* half of two-quantity split: per-belief,
store-local — not a policy, not portable (the portable *judgment* half is the
lens ``utility_rules`` layer). A **utility event** records that a belief earned
its place, and reaches this table through one of two channels:

- ``source = "mined"`` (§1/§3) — the agent demonstrably *acted* on the
  belief in a harvested session. Credit action, not attention.
- ``source = "explicit"`` — an operator said so, with
  ``particles memory useful <id>``. This channel exists because action mining is
  structurally blind to prohibitive and stance guidelines: compliance with
  "never do X" is the *absence* of a tool call, and a miner reading the actions
  that happened cannot observe the action that didn't.

**This table is a derived index, not the system of record for the explicit
channel.** Every explicit row is reconstructible from its ``BELIEF_MARKED_USEFUL``
operator event, which is append-only and authoritative. That is what
lets :func:`clear_utility_events` stay a blunt reset: ``rebuild-utility``
re-derives *both* channels — mined rows from the harvested transcripts, explicit
rows from the event log — rather than special-casing preservation.

Events are keyed on ``(particle_id, session_id)`` so re-mining a session is
idempotent (the corpus is the harvest state; no side-car
high-water mark to drift). The explicit channel reuses that same natural key by
synthesising :func:`explicit_credit_key` — ``explicit:<actor>:<date>`` — which
is what bounds it to **one credit per belief per principal per day**.
:func:`get_reinforcement_scores` reads the event ages and channels and
returns the weighted reinforcement count (``core.scoring.utility``) the
query-time :class:`~particles.operations.query.utility_policy.UtilityPolicy`
turns into an additive rank-lift.
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, date, datetime
from typing import cast

from sqlalchemy import CursorResult, DateTime, String, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.config import get_config
from particles.core.scoring.utility import (
    PressWeight,
    explicit_press_weight,
    reinforcement_score,
)
from particles.db import Base, _open_sqlite_transaction

_IN_CHUNK = 10_000
"""Ids per ``IN (...)`` query, well under SQLite's 32766-variable ceiling.

A digest scores every ACTIVE belief at once, which on a large store exceeds
the limit in one statement (``too many SQL variables``)."""

SOURCE_MINED = "mined"
"""Channel for events produced by the transcript action-miner."""

SOURCE_EXPLICIT = "explicit"
"""Channel for events produced by the explicit operator gesture."""


def explicit_credit_key(actor: str, when: datetime | date | None = None) -> str:
    """The synthetic ``session_id`` for an explicit gesture: ``explicit:<actor>:<date>``.

    The rate bound, expressed as a natural key rather than as a
    counter. Because the table is already unique on ``(particle_id,
    session_id)``, folding the principal and the UTC date into that key makes a
    second press on the same belief by the same principal on the same day a
    no-op *by construction* — there is no window to reset and no counter to
    drift. Pressing on N distinct days still accrues N credits, which is the
    genuine signal (repeated endorsement over time), and decay is what keeps it
    honest.

    Args:
        actor: The pressing principal (e.g. ``cli:memory-useful``).
        when: The moment of the gesture; defaults to now. A datetime is reduced
            to its UTC calendar date.
    """
    if when is None:
        stamp = datetime.now(UTC).date()
    elif isinstance(when, datetime):
        stamp = (
            (when if when.tzinfo is not None else when.replace(tzinfo=UTC)).astimezone(UTC).date()
        )
    else:
        stamp = when
    return f"{SOURCE_EXPLICIT}:{actor}:{stamp.isoformat()}"


class UtilityEventRow(Base):
    """One utility event: ``particle_id`` earned credit in ``session_id``.

    ``source`` (:data:`SOURCE_MINED` | :data:`SOURCE_EXPLICIT`) is the channel
    discriminator — it decides the event's weight at read time and scopes the
    miner's re-mine delete so a re-mine can never destroy an operator's gesture.
    ``match_basis`` (``"literal"`` | ``"behavioural"``) records how
    the *miner* matched and is ``NULL`` for explicit rows: it names a miner tier
    and has no meaning off the miner, so it is not overloaded with a third value.

    The ``(particle_id, session_id)`` uniqueness is enforced both at write time
    (idempotent re-mine; the daily credit key) and by a DB
    constraint, so a belief credited in N distinct sessions accrues N events
    while a repeat within one session — or one operator-day — is a no-op.
    """

    __tablename__ = "utility_events"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    particle_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    match_basis: Mapped[str | None] = mapped_column(String, nullable=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default=SOURCE_MINED)


def configured_explicit_weight() -> float:
    """The weight one explicit press carries under this store's config.

    A pinned ``utility.explicit_weight`` is used as set. Otherwise
    the weight is derived from ``utility.explicit_target_lift`` and the store's
    default ``λ``, so a press buys the target lift whatever ``λ`` is.
    """
    utility = get_config().utility
    if utility.explicit_weight is not None:
        return utility.explicit_weight
    return explicit_press_weight(utility.explicit_target_lift, utility.default.rank_lift)


def explicit_weight_warnings() -> list[str]:
    """What ``config validate`` says about a pinned press weight."""
    utility = get_config().utility
    weight = utility.explicit_weight
    if weight is None:
        return []
    lam = utility.default.rank_lift
    lift = lam * math.log1p(weight)
    return [
        f"utility.explicit_weight is pinned at {weight:g}, so a useful press buys "
        f"{lift:.3f} of rank-lift at utility.default.rank_lift {lam:g} and moves whenever "
        "that value is re-tuned. Set utility.explicit_target_lift instead, the lift one "
        "press should buy, and remove explicit_weight."
    ]


def configured_press_weight() -> PressWeight | None:
    """The press weight at a candidate ``λ``, for a sweep; ``None`` when pinned."""
    utility = get_config().utility
    if utility.explicit_weight is not None:
        return None
    target = utility.explicit_target_lift
    return lambda lam: explicit_press_weight(target, lam)


async def record_utility_events(
    session: AsyncSession,
    session_id: str,
    events: dict[str, str],
    observed_at: datetime | None = None,
) -> int:
    """Record *mined* utility events for one harvested session, idempotently.

    ``events`` maps ``particle_id → match_basis``. Every existing **mined** event
    for ``session_id`` is cleared first, so re-mining the same session replaces
    its contribution rather than duplicating it (idempotence).
    Returns the number of events written.

    The delete is scoped to :data:`SOURCE_MINED`: an unscoped
    delete-then-insert would silently destroy an explicit operator credit that
    happened to share a ``session_id``, which is the single most damaging way a
    second event producer could have been bolted onto this table.

    Args:
        session: Active store session.
        session_id: The harvested session the actions came from.
        events: ``{particle_id: "literal" | "behavioural"}`` for each belief the
            agent demonstrably acted on in that session.
        observed_at: Event timestamp (the session's time); defaults to now.
    """
    await session.execute(
        delete(UtilityEventRow).where(
            UtilityEventRow.session_id == session_id,
            UtilityEventRow.source == SOURCE_MINED,
        )
    )
    ts = observed_at or datetime.now(UTC)
    rows = [
        UtilityEventRow(
            particle_id=pid,
            session_id=session_id,
            observed_at=ts,
            match_basis=basis,
            source=SOURCE_MINED,
        )
        for pid, basis in events.items()
    ]
    session.add_all(rows)
    await session.flush()
    return len(rows)


async def record_explicit_utility_event(
    session: AsyncSession,
    particle_id: str,
    credit_key: str,
    observed_at: datetime | None = None,
) -> bool:
    """Credit one belief from the explicit operator channel, idempotently.

    Returns ``True`` when a new credit was written and ``False`` when this
    ``(particle_id, credit_key)`` was already credited — the daily
    bound. The caller records the operator event either way: the log is the
    audit trail of what the operator *did*, this table is what it was *worth*.

    Deliberately not routed through :func:`record_utility_events`: that path
    deletes every row for the session key before inserting, which for a
    per-operator-day key would wipe the day's earlier credits on other beliefs.

    The check-then-insert is backed by the ``(particle_id, session_id)`` unique
    index, so two concurrent presses race to the same outcome rather than
    double-crediting: the loser's ``IntegrityError`` is the same "already
    credited today" answer the check would have given, and is reported as such.

    Args:
        session: Active store session.
        particle_id: The belief being credited.
        credit_key: The synthetic session key from :func:`explicit_credit_key`.
        observed_at: Event timestamp; defaults to now.
    """
    existing = (
        await session.execute(
            select(UtilityEventRow.id).where(
                UtilityEventRow.particle_id == particle_id,
                UtilityEventRow.session_id == credit_key,
            )
        )
    ).first()
    if existing is not None:
        return False
    # The savepoint nests in a real transaction, so its release commits nothing
    # and the caller's rollback undoes the credit with its event (security
    # review 2026-10-28-2, AA5/AA56).
    await _open_sqlite_transaction(session)
    savepoint = await session.begin_nested()
    session.add(
        UtilityEventRow(
            particle_id=particle_id,
            session_id=credit_key,
            observed_at=observed_at or datetime.now(UTC),
            match_basis=None,
            source=SOURCE_EXPLICIT,
        )
    )
    try:
        await session.flush()
    except IntegrityError:
        # Lost the race. Roll back only this insert — the caller's operator
        # event still belongs in the transaction, since the gesture happened.
        await savepoint.rollback()
        return False
    await savepoint.commit()
    return True


async def get_reinforcement_parts(
    session: AsyncSession,
    particle_ids: list[str],
    half_life_uses_days: float,
    now: datetime | None = None,
) -> dict[str, tuple[float, float]]:
    """Return ``{particle_id: (mined, explicit)}``, each a decayed, unweighted count.

    The two channels kept apart: ``mined`` is
    ``Σ 0.5^(age/half_life)`` over mined events, ``explicit`` the same over
    explicit presses. :func:`get_reinforcement_scores` weights and adds them; a
    sweep that holds a press's lift re-weights ``explicit`` at each candidate
    ``λ``. A belief with no events is absent.
    """
    if not particle_ids:
        return {}
    by_particle: dict[str, tuple[list[tuple[datetime, float]], list[tuple[datetime, float]]]] = {}
    for start in range(0, len(particle_ids), _IN_CHUNK):
        rows = (
            await session.execute(
                select(
                    UtilityEventRow.particle_id,
                    UtilityEventRow.observed_at,
                    UtilityEventRow.source,
                ).where(UtilityEventRow.particle_id.in_(particle_ids[start : start + _IN_CHUNK]))
            )
        ).all()
        for pid, observed, source in rows:
            mined, explicit = by_particle.setdefault(pid, ([], []))
            (explicit if source == SOURCE_EXPLICIT else mined).append((observed, 1.0))
    return {
        pid: (
            reinforcement_score(mined, half_life_uses_days, now),
            reinforcement_score(explicit, half_life_uses_days, now),
        )
        for pid, (mined, explicit) in by_particle.items()
    }


async def get_reinforcement_scores(
    session: AsyncSession,
    particle_ids: list[str],
    half_life_uses_days: float,
    now: datetime | None = None,
    explicit_weight: float | None = None,
) -> dict[str, float]:
    """Return ``{particle_id: reinforcement_score}`` for the given beliefs.

    The recency- and channel-weighted event count
    (``core.scoring.utility.reinforcement_score``) under the resolved
    reinforcement half-life. A belief with no utility events is absent from the
    result (the caller treats absence as ``0.0`` → ``+0`` bonus, the cold-start
    posture). One query per :data:`_IN_CHUNK` ids, so projection
    / digest scoring stays free of per-particle round trips and a whole-store id
    set stays under SQLite's bound-variable limit.

    Args:
        session: Active store session.
        particle_ids: The beliefs to score.
        half_life_uses_days: Reinforcement half-life (a lens judgment).
        now: Override for current time (used in tests).
        explicit_weight: What one explicit gesture is worth relative to
            one mined event; defaults to :func:`configured_explicit_weight`.
    """
    weight = explicit_weight if explicit_weight is not None else configured_explicit_weight()
    parts = await get_reinforcement_parts(session, particle_ids, half_life_uses_days, now)
    return {pid: mined + weight * explicit for pid, (mined, explicit) in parts.items()}


async def used_particle_ids_since(session: AsyncSession, cutoff: datetime) -> set[str]:
    """The beliefs that carry a utility event, mined or explicit, at or after ``cutoff``.

    A yes or no per belief: the curation queue's reach read. It
    reads no weight and no session.
    """
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=UTC)
    rows = await session.execute(
        select(UtilityEventRow.particle_id)
        .where(UtilityEventRow.observed_at >= cutoff.astimezone(UTC))
        .distinct()
    )
    return {particle_id for (particle_id,) in rows}


async def clear_utility_events(session: AsyncSession, source: str | None = None) -> int:
    """Delete utility events (the ``rebuild-utility`` backfill's reset step).

    With ``source`` omitted this clears **every** channel, which is safe
    precisely because both are re-derivable: mined rows from the harvested
    transcripts, explicit rows from the append-only ``BELIEF_MARKED_USEFUL``
    operator event log. Pass a channel to scope the reset.
    """
    stmt = delete(UtilityEventRow)
    if source is not None:
        stmt = stmt.where(UtilityEventRow.source == source)
    result = cast("CursorResult[object]", await session.execute(stmt))
    await session.flush()
    return result.rowcount or 0
