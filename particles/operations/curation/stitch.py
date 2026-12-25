# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The stitch card: a stranded region and the links an admitted rung found.

The ``stitch`` pass writes the regions it chose into tonight's graph snapshot;
:func:`stranded_region_cards` builds one ``STRANDED_REGION`` card per region,
leaving out a region whose subjects were all ruled ``separate``. A region with
no admitted candidate never reaches the snapshot's list, so it gets no card.

Three gestures, each recorded with the card's key and the action under
``stitch_card`` / ``stitch_action`` (the run record counts them; §9):

- ``merge-subjects`` merges one stranded subject into one main-body subject
  (one ``SUBJECTS_MERGED`` event, with the source as it was), which
  :func:`undo_stitch` reverses through the store's 1→1 reversal
  (``SUBJECTS_SPLIT``). It never goes through the N→1 ``subjects merge`` verb,
  which deletes its sources and cannot be undone.
- ``link-subject`` adds the main-body subject to the belief that names it
  (link change, as an addition), which :func:`undo_stitch` reverses.
- ``separate`` records, per subject, that the region is about something the
  main body does not hold. A region whose subjects were all so ruled is not
  offered again; a new subject brings the card back, showing the ruling.

The owner's action is also a label for the rung that found the candidate: an
undone merge or link is a wrong verdict.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.status import Status
from particles.core.stitch import stake_line
from particles.operations.stitch import STITCH_ACTION_KEY, STITCH_CARD_KEY, STITCH_PAYLOAD_KEY
from particles.operations.subject_change import add_subject_link, undo_subject_change
from particles.store.event_store import (
    EventRefKind,
    OperatorEventType,
    get_event,
    list_events,
    record_event,
)
from particles.store.particle_store import get_particles_by_ids
from particles.store.subject_graph_store import StoredSnapshot, latest_snapshots
from particles.store.subject_store import (
    get_subject,
    get_subject_names,
    merge_subjects_many,
    subject_record,
)

from .cards import (
    RETIRES_OR_MERGES,
    CardKind,
    CurationCard,
    RegionSubject,
    StitchCandidate,
    StrandedRegionBrief,
    gestures_for,
)
from .suppression import SEPARATE_RULING, separate_subjects

__all__ = [
    "STITCH_RULE",
    "apply_stitch_gesture",
    "attach_stake_notes",
    "stitch_card_live",
    "stranded_region_cards",
    "undo_stitch",
]

#: The ``rule`` a stitch merge's event carries, beside the folds' rules.
STITCH_RULE = "stitch"


async def _latest(session: AsyncSession) -> StoredSnapshot | None:
    snapshots = await latest_snapshots(session, limit=1)
    return snapshots[0] if snapshots else None


def _carded(snapshot: StoredSnapshot | None) -> list[dict[str, Any]]:
    if snapshot is None:
        return []
    block = snapshot.payload.get(STITCH_PAYLOAD_KEY)
    if not isinstance(block, dict):
        return []
    return [c for c in block.get("carded") or [] if isinstance(c, dict)]


def _diagnostic(brief: StrandedRegionBrief) -> str:
    where = (
        "an island, joined to the main body by nothing"
        if brief.island
        else f"held on to the main body by {len(brief.held_by)} belief(s) alone"
    )
    lines = [
        f"{len(brief.subjects)} subject(s) and {brief.beliefs} belief(s), {where} "
        f"(graph of {brief.snapshot})."
    ]
    for c in brief.candidates:
        if c.kind == "identity":
            lines.append(f"Merge {c.source_name!r} into {c.target_name!r} ({c.rung}).")
        else:
            lines.append(
                f"Link belief {c.belief} to {c.target_name!r}, which it names as "
                f"{c.matched!r} ({c.rung})."
            )
    if brief.separate:
        lines.append(f"{len(brief.separate)} of its subjects were ruled separate before.")
    return " ".join(lines)


async def stranded_region_cards(session: AsyncSession) -> list[CurationCard]:
    """One card per region the latest snapshot carded, less the regions ruled separate."""
    snapshot = await _latest(session)
    entries = _carded(snapshot)
    if not entries:
        return []
    assert snapshot is not None
    separate = await separate_subjects(session)
    names = await get_subject_names(
        session, {str(s) for e in entries for s in e.get("subjects") or []}
    )
    cards: list[CurationCard] = []
    for entry in entries:
        card = _card(entry, snapshot, separate, names)
        if card is not None:
            cards.append(card)
    return cards


def _card(
    entry: dict[str, Any],
    snapshot: StoredSnapshot,
    separate: set[str],
    names: dict[str, str],
) -> CurationCard | None:
    subjects = [str(s) for s in entry.get("subjects") or []]
    key = entry.get("key")
    if not subjects or not isinstance(key, str):
        return None
    ruled = [s for s in subjects if s in separate]
    if len(ruled) == len(subjects):
        return None
    candidates = []
    for raw in entry.get("candidates") or []:
        try:
            candidates.append(StitchCandidate.model_validate(raw))
        except ValueError:
            continue
    if not candidates:
        return None
    brief = StrandedRegionBrief(
        subjects=[RegionSubject(subject_id=s, name=names.get(s, s)) for s in subjects],
        beliefs=int(entry.get("beliefs", 0)),
        held_by=[str(b) for b in entry.get("held_by") or []],
        candidates=candidates,
        separate=ruled,
        snapshot=snapshot.taken_at.date().isoformat(),
    )
    return CurationCard(
        kind=CardKind.STRANDED_REGION,
        region_key=key,
        region=brief,
        particle_ids=[str(p) for p in entry.get("belief_ids") or []],
        subject_ids=subjects,
        diagnostic=_diagnostic(brief),
        suggested_gestures=gestures_for(CardKind.STRANDED_REGION),
    )


async def _served(session: AsyncSession, card: CurationCard) -> CurationCard:
    """The card as tonight's snapshot holds it, for a card rebuilt from its key."""
    if card.region is not None:
        return card
    for built in await stranded_region_cards(session):
        if built.region_key == card.region_key:
            return built
    raise ValueError(f"No stitch card {card.key} in the latest graph snapshot.")


async def stitch_card_live(session: AsyncSession, card: CurationCard) -> CurationCard | None:
    """The card with only the candidates still open, or ``None`` when none is.

    An identity candidate is open while both subjects exist; a mention
    candidate while its belief is ACTIVE and not yet linked to the target. A
    region whose subjects were all ruled ``separate`` since is closed.
    """
    if card.region is None:
        return card
    separate = await separate_subjects(session)
    if all(s.subject_id in separate for s in card.region.subjects):
        return None
    beliefs = await get_particles_by_ids(
        session, [c.belief for c in card.region.candidates if c.belief]
    )
    open_: list[StitchCandidate] = []
    for c in card.region.candidates:
        if c.kind == "identity":
            if (
                c.source
                and await get_subject(session, c.source) is not None
                and await get_subject(session, c.target) is not None
            ):
                open_.append(c)
            continue
        belief = beliefs.get(c.belief or "")
        if (
            belief is not None
            and belief.status is Status.ACTIVE
            and c.target not in belief.subject_ids
        ):
            open_.append(c)
    if not open_:
        return None
    if len(open_) == len(card.region.candidates):
        return card
    region = card.region.model_copy(update={"candidates": open_})
    return card.model_copy(update={"region": region, "diagnostic": _diagnostic(region)})


def _pick(card: CurationCard, candidate: str | None, kind: str) -> StitchCandidate:
    assert card.region is not None
    if not candidate:
        offered = ", ".join(c.id for c in card.region.candidates if c.kind == kind)
        raise ValueError(f"Name the candidate with --members (offered: {offered or 'none'}).")
    for c in card.region.candidates:
        if c.id == candidate:
            if c.kind != kind:
                raise ValueError(f"Candidate {candidate} is a {c.kind} candidate.")
            return c
    raise ValueError(f"No candidate {candidate!r} on {card.key}.")


async def apply_stitch_gesture(
    session: AsyncSession,
    card: CurationCard,
    gesture: str,
    *,
    candidate: str | None,
    actor: str,
    store: str,
) -> str:
    """Apply ``merge-subjects``, ``link-subject`` or ``separate``. Does not commit."""
    served = await _served(session, card)
    assert served.region is not None
    marks = {STITCH_CARD_KEY: served.key}
    match gesture:
        case "merge-subjects":
            c = _pick(served, candidate, "identity")
            assert c.source is not None
            source = await get_subject(session, c.source)
            if source is None or await get_subject(session, c.target) is None:
                raise ValueError("One of the two subjects is gone; nothing merged.")
            await merge_subjects_many(
                session,
                [c.source],
                c.target,
                actor=actor,
                extra_payload={
                    "rule": STITCH_RULE,
                    "source_record": subject_record(source),
                    "candidate": c.id,
                    "rung": c.rung,
                    STITCH_ACTION_KEY: "merge",
                    **marks,
                },
            )
            merged = await list_events(
                session,
                ref_kind=EventRefKind.SUBJECT,
                ref_id=c.source,
                event_type=OperatorEventType.SUBJECTS_MERGED,
                limit=1,
            )
            event = merged[0].event_id if merged else "?"
            return (
                f"Merged {c.source_name!r} into {c.target_name!r} (event {event}). "
                f"Undo with `particles curate stitch-undo {event}`."
            )
        case "link-subject":
            c = _pick(served, candidate, "mention")
            assert c.belief is not None
            result = await add_subject_link(
                session,
                store=store,
                particle_id=c.belief,
                to_subject_id=c.target,
                actor=actor,
                extra_payload={
                    "candidate": c.id,
                    "rung": c.rung,
                    STITCH_ACTION_KEY: "link",
                    **marks,
                },
            )
            return (
                f"Linked belief {c.belief} to {c.target_name!r} (event {result.event_id}). "
                f"Undo with `particles curate stitch-undo {result.event_id}`."
            )
        case "separate":
            if candidate:
                raise ValueError("separate rules on the whole region; name no candidate.")
            subjects = [s.subject_id for s in served.region.subjects]
            await record_event(
                session,
                actor=actor,
                event_type=OperatorEventType.CURATION_CARD_SNOOZED,
                refs=[(EventRefKind.SUBJECT, sid) for sid in subjects],
                payload={
                    "card_key": served.key,
                    "snoozed_until": None,
                    "snooze_days": None,
                    "ruling": SEPARATE_RULING,
                    "subjects": subjects,
                    STITCH_ACTION_KEY: "separate",
                    **marks,
                },
            )
            return (
                f"Ruled the {len(subjects)} subject(s) of {served.key} separate. The card "
                "returns only when a new subject joins them."
            )
    raise ValueError(f"Gesture {gesture!r} is not a stitch gesture.")


async def undo_stitch(session: AsyncSession, event_id: str, *, store: str, actor: str) -> str:
    """Reverse one stitch merge or link from its event. Does not commit.

    Raises:
        ValueError: the event is not a stitch merge or link, was already
            undone, or the store moved since (the link changed, a subject is
            gone).
    """
    from particles.operations.artifact_fold import undo_fold

    event = await get_event(session, event_id)
    payload = (event.payload or {}) if event is not None else {}
    action = payload.get(STITCH_ACTION_KEY)
    if event is None or action not in ("merge", "link"):
        raise ValueError(f"Event {event_id} is not a stitch card's merge or link.")
    if action == "merge":
        source = payload.get("source_record") or {}
        splits = await list_events(
            session,
            ref_kind=EventRefKind.SUBJECT,
            ref_id=str(source.get("id", "")),
            event_type=OperatorEventType.SUBJECTS_SPLIT,
            limit=1_000,
        )
        if any((e.payload or {}).get("reverses") == event_id for e in splits):
            raise ValueError(f"Event {event_id} has already been undone.")
        moved = await undo_fold(session, event_id, actor=actor)
        return f"Undid stitch merge {event_id}: {len(moved)} belief link(s) moved back."
    beliefs = [r.ref_id for r in event.refs if r.ref_kind is EventRefKind.PARTICLE]
    if not beliefs:
        raise ValueError(f"Event {event_id} names no belief.")
    result = await undo_subject_change(
        session, store=store, particle_id=beliefs[0], event_id=event_id, actor=actor
    )
    return f"Undid stitch link {event_id} (event {result.event_id})."


async def attach_stake_notes(session: AsyncSession, cards: list[CurationCard]) -> None:
    """Fill ``stake_note`` on retire and merge cards whose belief alone holds on a carded region.

    The line reads the latest snapshot (§7): shown only for a belief that was
    load-bearing in it and holds on a region that has an open stitch card, and
    never for a belief newer than the snapshot. It changes no key, rank or gate.
    """
    targets = [c for c in cards if RETIRES_OR_MERGES.get(c.kind, False)]
    if not targets:
        return
    snapshot = await _latest(session)
    entries = _carded(snapshot)
    if snapshot is None or not entries:
        return
    stakes = snapshot.payload.get("stakes") or {}
    open_keys = {
        live.region_key
        for c in await stranded_region_cards(session)
        if (live := await stitch_card_live(session, c)) is not None
    }
    holders = {
        str(b): f"{CardKind.STRANDED_REGION.value}:{e['key']}"
        for e in entries
        if e.get("key") in open_keys
        for b in e.get("held_by") or []
    }
    wanted = sorted({pid for c in targets for pid in c.particle_ids if pid in holders})
    if not wanted:
        return
    taken = snapshot.taken_at
    believed = await get_particles_by_ids(session, wanted)
    date = taken.date().isoformat()
    for card in targets:
        for pid in card.particle_ids:
            belief = believed.get(pid)
            stake = stakes.get(pid)
            if belief is None or not isinstance(stake, list) or len(stake) != 2:
                continue
            if _after(belief.asserted_at, taken):
                continue
            subjects, beliefs = int(stake[0]), int(stake[1])
            card.stake_note = stake_line(subjects, beliefs, date)
            card.stake_card = holders[pid]
            break


def _after(created: datetime | None, taken: datetime) -> bool:
    if created is None:
        return False
    a = created if created.tzinfo is not None else created.replace(tzinfo=taken.tzinfo)
    return a > taken
