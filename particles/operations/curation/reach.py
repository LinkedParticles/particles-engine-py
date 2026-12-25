# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Reach: which open cards the queue offers.

A card is **awake** when a session has reached one of the beliefs its leverage
reads, and **dormant** otherwise. A belief is reached when, inside
``curation.reach.window_days``, a session start named it, a query or MCP read
served it, or it carries a utility event; or when an ACTIVE belief is derived
from it, which has no window and is read at the build (``CurationCard.built_on``).
Two groups are awake whatever their beliefs: a card whose leverage reads no
belief, since it reports on the store, and a ``retracted_restatement`` card,
since the operator's own retraction raised it.

Dormancy is a derived view, computed when the queue is read and stored nowhere:
a dormant card stays in the collection, is counted beside the awake ones,
opens by key, and is offered again on the first request after a session reaches
it. The decision is a pure function over plain values (:func:`decide_reach`);
the three reads around it are :func:`gather_reach`.

The reads answer yes or no per belief. No session id, project or shown list
reaches a caller.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.operations.utility_exposure import exposure_recorders
from particles.store.particle_store import count_active_dependents
from particles.store.session_exposure_store import (
    served_belief_ids_since,
    shown_belief_ids_since,
)
from particles.store.utility_store import used_particle_ids_since

from .cards import CardKind, CurationCard
from .leverage import _scored_ids

__all__ = [
    "QueueReach",
    "ReachEvidence",
    "apply_reach",
    "census_reached_ids",
    "decide_reach",
    "fill_built_on",
    "gather_reach",
    "is_awake",
]

#: Why the rule was not applied to a queue. ``disabled`` is the setting;
#: ``no_evidence`` is a store whose window holds no exposure row and no utility
#: event; ``collection_predates_reach`` is a stored collection
#: scored before cards recorded whether a belief is built on, which the next
#: build replaces.
NotApplied = Literal["disabled", "no_evidence", "collection_predates_reach"]


class QueueReach(BaseModel):
    """How the reach rule divided the open cards of one queue read.

    ``awake`` plus ``dormant`` is the queue's ``open_count``. When ``applied``
    is false every open card is offered, so ``awake`` is the open count and
    ``dormant`` is zero, and ``reason`` says why the rule did not run.
    """

    applied: bool = False
    awake: int = 0
    dormant: int = 0
    window_days: int = 90
    reason: NotApplied | None = None
    awake_by_kind: dict[str, int] = Field(default_factory=dict)
    dormant_by_kind: dict[str, int] = Field(default_factory=dict)


@dataclass(frozen=True)
class ReachEvidence:
    """What the window holds: the beliefs reached, and whether anything was recorded."""

    #: Beliefs a session start named, a read served, or a utility event credits.
    reached: frozenset[str] = frozenset()
    #: Whether the window holds any exposure row or utility event at all.
    recorded: bool = False


def is_awake(card: CurationCard, reached: Collection[str]) -> bool | None:
    """Whether ``card`` is awake, or ``None`` when its stored reading cannot say.

    ``None`` is a card that no session reached and whose ``built_on`` was never
    recorded: it was scored before the reading existed.
    """
    ids = _scored_ids(card)
    if not ids or card.kind is CardKind.RETRACTED_RESTATEMENT:
        return True
    if any(pid in reached for pid in ids):
        return True
    return card.built_on


def _by_kind(cards: Sequence[CurationCard]) -> dict[str, int]:
    return dict(sorted(Counter(c.kind.value for c in cards).items()))


def _everything(
    cards: Sequence[CurationCard], window_days: int, reason: NotApplied
) -> tuple[QueueReach, list[CurationCard], list[CurationCard]]:
    reach = QueueReach(
        applied=False,
        awake=len(cards),
        dormant=0,
        window_days=window_days,
        reason=reason,
        awake_by_kind=_by_kind(cards),
    )
    return reach, list(cards), []


def decide_reach(
    cards: Sequence[CurationCard],
    evidence: ReachEvidence | None,
    *,
    enabled: bool,
    window_days: int,
) -> tuple[QueueReach, list[CurationCard], list[CurationCard]]:
    """Divide ``cards`` into awake and dormant, each in the order given (pure).

    ``evidence`` is ``None`` when the rule is off and nothing was read. The
    rule is not applied, and every card is returned awake, when it is off, when
    the window recorded nothing, or when a card's stored reading cannot say
    whether it is built on.
    """
    if not enabled or evidence is None:
        return _everything(cards, window_days, "disabled")
    if not evidence.recorded:
        return _everything(cards, window_days, "no_evidence")
    awake: list[CurationCard] = []
    dormant: list[CurationCard] = []
    for card in cards:
        verdict = is_awake(card, evidence.reached)
        if verdict is None:
            return _everything(cards, window_days, "collection_predates_reach")
        (awake if verdict else dormant).append(card)
    reach = QueueReach(
        applied=True,
        awake=len(awake),
        dormant=len(dormant),
        window_days=window_days,
        awake_by_kind=_by_kind(awake),
        dormant_by_kind=_by_kind(dormant),
    )
    return reach, awake, dormant


async def gather_reach(
    session: AsyncSession, *, window_days: int, now: datetime | None = None
) -> ReachEvidence:
    """Read which beliefs a session reached inside the window.

    Three reads, none of which grows with the collection: the session-start
    rows a trusted writer recorded, the served-belief index, and
    the distinct beliefs with a utility event.
    """
    cutoff = (now or datetime.now(UTC)) - timedelta(days=window_days)
    shown, rows = await shown_belief_ids_since(session, cutoff, recorders=exposure_recorders())
    served = await served_belief_ids_since(session, cutoff)
    used = await used_particle_ids_since(session, cutoff)
    return ReachEvidence(
        reached=frozenset(shown | served | used),
        recorded=bool(rows or served or used),
    )


async def census_reached_ids(
    session: AsyncSession, *, now: datetime | None = None
) -> frozenset[str] | None:
    """The claims the contradiction census reads as reached.

    The same reads as :func:`gather_reach`, inside ``curation.reach.window_days``,
    whether or not ``curation.reach.enabled`` is on: that switch decides what
    the queue offers, and this set which claims the census checks first
    (owner call 2). ``None``, with nothing read, when
    ``audit.reached_probe_share`` is 0.
    """
    cfg = get_config()
    if cfg.audit.reached_probe_share <= 0:
        return None
    evidence = await gather_reach(session, window_days=cfg.curation.reach.window_days, now=now)
    return evidence.reached


async def apply_reach(
    session: AsyncSession, cards: Sequence[CurationCard], *, now: datetime | None = None
) -> tuple[QueueReach, list[CurationCard], list[CurationCard]]:
    """Gather the window's evidence when the rule is on, then decide.

    With ``curation.reach.enabled`` false nothing is read.
    """
    cfg = get_config().curation.reach
    evidence = (
        await gather_reach(session, window_days=cfg.window_days, now=now) if cfg.enabled else None
    )
    return decide_reach(cards, evidence, enabled=cfg.enabled, window_days=cfg.window_days)


async def fill_built_on(
    session: AsyncSession,
    cards: Sequence[CurationCard],
    *,
    scored: Sequence[CurationCard] = (),
) -> None:
    """Read ``built_on`` for the cards this build did not score, in place.

    Scoring sets it on every card it scores, and ``scored`` names those. A
    card carried forward from an earlier collection keeps that collection's
    reading, or has none when it predates the reading, so a build reads the
    carried ones again with one more dependents count. A claim derived since,
    or one since retired, then shows at this build like any other.
    """
    fresh = {id(c) for c in scored}
    stale = [c for c in cards if c.built_on is None or id(c) not in fresh]
    if not stale:
        return
    ids = {pid for c in stale for pid in _scored_ids(c)}
    dependents = await count_active_dependents(session, ids)
    for card in stale:
        card.built_on = any(dependents.get(pid, 0) > 0 for pid in _scored_ids(card))
