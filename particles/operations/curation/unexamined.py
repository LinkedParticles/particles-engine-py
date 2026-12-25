# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The ``unexamined_reliance`` card: beliefs sessions keep being shown.

A belief is a member when it is ACTIVE, at least ``curation.unexamined.raise_at``
distinct sessions were shown or served it inside the reach window (counted as
the curation stakes count them), no session was credited with using it, nobody has
examined it (no ``BELIEF_AFFIRMED`` names it and no operator asserted it), and
no other card of the same build names it. Members are grouped by their first
``SOURCE`` corpus entry, one card per source.

The finder runs last (§1): it reads the beliefs every other finder placed and
never takes a belief off another card. It writes nothing.

The gestures live here too (§3): ``affirm`` and ``retire`` act on the members a
request names, which must be current members of the card the queue serves, and
``retire`` is paged at ``curation.unexamined.retire_page``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import Particle, ProvenanceRefType
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.corpus.store import get_entry_uri_map
from particles.operations.utility_exposure import exposure_recorders
from particles.store.event_store import EventRefKind, OperatorEventType, record_event
from particles.store.particle_store import get_particles_by_ids, update_particle_status
from particles.store.session_exposure_store import BeliefExposure, exposure_counts_since
from particles.store.utility_store import used_particle_ids_since

from .cards import (
    UNEXAMINED_PARTICLE_TOKEN,
    CardKind,
    CurationCard,
    MemberExposure,
    gestures_for,
    unexamined_grounds,
)
from .suppression import affirmed_particles, dismissed_card_keys

#: Who asserts a belief an operator has examined by asserting it (§1). An
#: operator's own assertion is also marked by its ``HUMAN_REVIEW`` calibration.
_EXAMINING_ACTORS = frozenset({"curate", "operator"})


def _utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def examined(p: Particle) -> bool:
    """Whether an operator asserted ``p``, and so has examined it."""
    return (
        p.confidence.calibration_source is CalibrationSource.HUMAN_REVIEW
        or p.asserted_by in _EXAMINING_ACTORS
        or p.asserted_by == get_config().curation.operator_identity
    )


def source_token(p: Particle) -> str:
    """The card a member joins: its first ``SOURCE`` entry, else its own id (§2)."""
    ref = next((r for r in p.provenance if r.type == ProvenanceRefType.SOURCE), None)
    if ref is not None and ref.corpus_entry_id:
        return ref.corpus_entry_id
    return f"{UNEXAMINED_PARTICLE_TOKEN}{p.id}"


def placed_elsewhere(cards: Sequence[CurationCard], dismissed_keys: set[str]) -> set[str]:
    """The beliefs another card of the build names (§1, pure).

    A card whose key a snooze hides still counts; one whose key a permanent
    dismissal hides does not, because that ruled the other card's question and
    not whether the belief is right.
    """
    placed: set[str] = set()
    for card in cards:
        if card.kind is CardKind.UNEXAMINED_RELIANCE or card.key in dismissed_keys:
            continue
        placed.update(card.particle_ids)
        if card.inconsistency_id:
            placed.add(card.inconsistency_id)
    return placed


@dataclass(frozen=True)
class Candidate:
    """What the member rule reads about one belief, gathered by the shell."""

    particle: Particle
    exposure: BeliefExposure


def group_unexamined(
    candidates: Sequence[Candidate],
    *,
    raise_at: int,
    used: set[str],
    affirmed: set[str],
    placed: set[str],
    uris: Mapping[str, str],
    window_days: int,
) -> list[CurationCard]:
    """The member rule and the grouping, over gathered values (§2, pure)."""
    groups: dict[str, list[Candidate]] = {}
    for cand in candidates:
        p = cand.particle
        if (
            p.status is not Status.ACTIVE
            or cand.exposure.sessions < raise_at
            or p.id in used
            or p.id in affirmed
            or p.id in placed
            or examined(p)
        ):
            continue
        groups.setdefault(source_token(p), []).append(cand)

    cards: list[CurationCard] = []
    for token, members in sorted(groups.items()):
        members.sort(
            key=lambda c: (-c.exposure.sessions, _utc(c.particle.asserted_at), c.particle.id)
        )
        top = members[0].exposure.sessions
        where = (
            uris.get(token, token)
            if not token.startswith(UNEXAMINED_PARTICLE_TOKEN)
            else "no recorded source"
        )
        cards.append(
            CurationCard(
                kind=CardKind.UNEXAMINED_RELIANCE,
                particle_ids=[c.particle.id for c in members],
                corpus_entry_id=token,
                diagnostic=(
                    f"{len(members)} belief(s) from {where}, shown to up to {top} sessions "
                    f"in {window_days} days, never used"
                ),
                suggested_gestures=gestures_for(CardKind.UNEXAMINED_RELIANCE),
                exposures={
                    c.particle.id: MemberExposure(
                        sessions=c.exposure.sessions, last_at=_utc(c.exposure.last_at)
                    )
                    for c in members
                },
            )
        )
    return cards


async def unexamined_cards(
    session: AsyncSession, others: Sequence[CurationCard]
) -> list[CurationCard]:
    """Gather and run the finder after every other finder.

    ``others`` is every other card the build collected. Returns no card when
    the kind is off or the store holds no exposure at or above ``raise_at``.
    """
    cfg = get_config().curation
    if not cfg.unexamined.enabled:
        return []
    cutoff = datetime.now(UTC) - timedelta(days=cfg.reach.window_days)
    exposure = await exposure_counts_since(session, cutoff, recorders=exposure_recorders())
    raise_at = cfg.unexamined.raise_at
    seen = {pid: e for pid, e in exposure.items() if e.sessions >= raise_at}
    if not seen:
        return []
    particles = await get_particles_by_ids(session, sorted(seen))
    candidates = [Candidate(p, seen[pid]) for pid, p in particles.items()]
    entries = {
        tok
        for c in candidates
        if not (tok := source_token(c.particle)).startswith(UNEXAMINED_PARTICLE_TOKEN)
    }
    uris = {e: u for e, u in (await get_entry_uri_map(session, entries)).items() if u}
    return group_unexamined(
        candidates,
        raise_at=raise_at,
        used=await used_particle_ids_since(session, cutoff),
        affirmed=await affirmed_particles(session),
        placed=placed_elsewhere(others, await dismissed_card_keys(session)),
        uris=uris,
        window_days=cfg.reach.window_days,
    )


_COUNT = re.compile(r"^[\d,]+ belief\(s\)")
_TOP = re.compile(r"shown to up to [\d,]+ sessions")


def recount_diagnostic(card: CurationCard) -> str:
    """The card's diagnostic, its member count and top exposure read again (pure).

    A member that leaves the card (ruled on, or placed on a carried card)
    leaves the build's wording behind; the card says what it now holds.
    """
    text = _COUNT.sub(f"{len(card.particle_ids)} belief(s)", card.diagnostic, count=1)
    if card.exposures:
        top = max(e.sessions for e in card.exposures.values())
        text = _TOP.sub(f"shown to up to {top} sessions", text, count=1)
    return text


def prune_placed(
    cards: list[CurationCard], dismissed_keys: set[str]
) -> tuple[list[CurationCard], list[CurationCard]]:
    """Drop members another card of the merged collection names (§1, pure).

    The finder saw the cards this build found; a card carried forward from an
    earlier build (a contradiction a delta build did not re-probe) is placed
    after it. Returns the collection, and the cards it changed so the caller
    can score them again. A card left with no member leaves the collection.
    """
    placed = placed_elsewhere(cards, dismissed_keys)
    out: list[CurationCard] = []
    changed: list[CurationCard] = []
    for card in cards:
        if card.kind is not CardKind.UNEXAMINED_RELIANCE or not placed.intersection(
            card.particle_ids
        ):
            out.append(card)
            continue
        kept = [pid for pid in card.particle_ids if pid not in placed]
        if not kept:
            continue
        pruned = card.model_copy(
            update={
                "particle_ids": kept,
                "exposures": {pid: e for pid, e in card.exposures.items() if pid in kept},
            }
        )
        pruned.diagnostic = recount_diagnostic(pruned)
        out.append(pruned)
        changed.append(pruned)
    return out, changed


# --- the gestures (§3) -------------------------------------------------------


def named_members(served: CurationCard, members: Sequence[str] | None) -> list[str]:
    """The current members a request names, by id or unique prefix (§3).

    There is no whole-card default: a request that names no member, or a belief
    that is not a current member of the served card, is refused.
    """
    wanted = [m.strip() for m in (members or []) if m.strip()]
    if not wanted:
        raise ValueError(
            f"Name the members this applies to with --members (the card's beliefs: "
            f"{', '.join(pid[:8] for pid in served.particle_ids)}). There is no "
            "whole-card default: an affirmation or retirement covers only beliefs you read."
        )
    out: list[str] = []
    for value in wanted:
        hits = [pid for pid in served.particle_ids if pid.startswith(value)]
        if len(hits) != 1:
            why = "matches no current member" if not hits else "matches more than one member"
            raise ValueError(f"{value!r} {why} of {served.key}.")
        if hits[0] not in out:
            out.append(hits[0])
    return out


@dataclass(frozen=True)
class RetireLine:
    """One member a retire would retract, with what the gesture rests on (§3)."""

    particle_id: str
    content: str
    sessions: int
    grounds: str


async def retire_preview(
    session: AsyncSession, served: CurationCard, members: Sequence[str] | None
) -> list[RetireLine]:
    """What ``retire`` would retract for ``members``, writing nothing."""
    named = named_members(served, members)
    page = get_config().curation.unexamined.retire_page
    if len(named) > page:
        raise ValueError(
            f"retire acts on at most {page} members a press "
            f"(curation.unexamined.retire_page); {len(named)} were named."
        )
    window = get_config().curation.reach.window_days
    found = await get_particles_by_ids(session, named)
    out: list[RetireLine] = []
    for pid in named:
        p = found.get(pid)
        if p is None or p.status is not Status.ACTIVE:
            raise ValueError(f"{pid[:8]} is no longer ACTIVE.")
        exp = served.exposures.get(pid)
        sessions = exp.sessions if exp is not None else 0
        grounds = (
            unexamined_grounds(exp, window_days=window)
            if exp is not None
            else "No exposure recorded at the build."
        )
        out.append(RetireLine(pid, p.content, sessions, grounds))
    return out


async def affirm_members(
    session: AsyncSession, served: CurationCard, members: Sequence[str] | None, *, actor: str
) -> str:
    """Record that the owner read ``members`` and they are right (§3). Does not commit."""
    named = named_members(served, members)
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.BELIEF_AFFIRMED,
        refs=[(EventRefKind.PARTICLE, pid) for pid in named],
        payload={"card_key": served.key, "kind": served.kind.value},
    )
    left = len(served.particle_ids) - len(named)
    tail = f" {left} other member(s) stay on the card." if left else ""
    return f"Affirmed {len(named)} belief(s) on {served.key}.{tail}"


async def retire_members(
    session: AsyncSession,
    served: CurationCard,
    members: Sequence[str] | None,
    *,
    reason: str | None,
    actor: str,
) -> str:
    """Retract ``members`` under the owner's reason, one page at a time (§3).

    Each member goes through the operator status path with
    ``EXPLICIT_RETRACTION``; one ``UNEXAMINED_BELIEFS_RETIRED`` event names them
    all, with the card key, the reason and each member's ``n(p)``. Does not commit.
    """
    reason = (reason or "").strip()
    if not reason:
        raise ValueError("retire requires your reason via --reason.")
    lines = await retire_preview(session, served, members)
    for line in lines:
        await update_particle_status(
            session, line.particle_id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.UNEXAMINED_BELIEFS_RETIRED,
        reason=reason,
        refs=[(EventRefKind.PARTICLE, line.particle_id) for line in lines],
        payload={
            "card_key": served.key,
            "kind": served.kind.value,
            "reason": reason,
            "exposure_sessions": {line.particle_id: line.sessions for line in lines},
        },
    )
    left = len(served.particle_ids) - len(lines)
    tail = f" {left} other member(s) stay on the card." if left else ""
    return f"Retracted {len(lines)} belief(s) on {served.key}.{tail}"


def single_member_card(served: CurationCard, members: Sequence[str] | None) -> CurationCard:
    """The served card narrowed to the one member a supersede or retract names (§3)."""
    named = named_members(served, members)
    if len(named) != 1:
        raise ValueError("supersede and retract rule on one member; name exactly one.")
    return served.model_copy(update={"particle_ids": named})
