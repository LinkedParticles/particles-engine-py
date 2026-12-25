# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A belief sessions keep being shown and nobody has examined gets a card.

Every test seeds its own exposure rows, served results, utility events and
operator events, and runs the finder or a gesture over them.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.duplicate_key import content_hash
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.operations.curation import CardKind, CurationCard
from particles.operations.curation.cards import MemberExposure, gestures_for
from particles.operations.curation.leverage import score_cards
from particles.operations.curation.reach import decide_reach, gather_reach
from particles.operations.curation.session import apply_gesture, queue_order
from particles.operations.curation.unexamined import (
    examined,
    prune_placed,
    retire_preview,
    unexamined_cards,
)
from particles.operations.retirement_restore import restore_retirement
from particles.operations.utility_exposure import load_explicit_retractions
from particles.store.event_store import (
    EventRefKind,
    OperatorEventType,
    latest_retractions,
    list_events,
    record_event,
)
from particles.store.particle_store import get_particle, insert_particle, update_particle_status
from particles.store.session_exposure_store import (
    SessionExposure,
    ShownBelief,
    record_session_exposure,
)
from particles.store.utility_store import record_utility_events

RAISE_AT = 10


def _particle(
    content: str,
    *,
    entry: str | None = "e1",
    calibration: CalibrationSource = CalibrationSource.EXTRACTOR_DIRECT,
    asserted_by: str = "general-extractor:test",
) -> Particle:
    provenance = (
        [ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry, snapshot_id=None)]
        if entry is not None
        else [ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id="premise-id")]
    )
    return Particle(
        content=content,
        confidence=Confidence(value=0.9, calibration_source=calibration),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=provenance,
        asserted_by=asserted_by,
        asserted_at=datetime.now(UTC) - timedelta(days=30),
        status=Status.ACTIVE,
    )


async def _belief(
    session: AsyncSession, content: str, *, shown: int = RAISE_AT, **kw: object
) -> Particle:
    belief = _particle(content, **kw)  # type: ignore[arg-type]
    await insert_particle(session, belief)
    for _ in range(shown):
        await _show(session, belief.id)
    await session.flush()
    return belief


async def _show(
    session: AsyncSession,
    *ids: str,
    at: datetime | None = None,
    recorded_by: str | None = None,
) -> None:
    await record_session_exposure(
        session,
        SessionExposure(
            session_id=f"s-{uuid.uuid4().hex[:8]}",
            recorded_at=at or datetime.now(UTC),
            source="startup",
            action="full",
            project_key="",
            observer_scope_applied=False,
            beliefs=[ShownBelief(particle_id=pid, shown_as="digest") for pid in ids],
        ),
        recorded_by=recorded_by,
    )


def _card(kind: CardKind, *particle_ids: str) -> CurationCard:
    return CurationCard(
        kind=kind,
        particle_ids=list(particle_ids),
        diagnostic="test",
        suggested_gestures=gestures_for(kind),
    )


async def _member_ids(session: AsyncSession, others: list[CurationCard] | None = None) -> set[str]:
    cards = await unexamined_cards(session, others or [])
    return {pid for c in cards for pid in c.particle_ids}


async def _served(session: AsyncSession, monkeypatch: pytest.MonkeyPatch) -> CurationCard:
    """Serve the finder's single card as the live card, without the other finders."""
    cards = await unexamined_cards(session, [])
    assert len(cards) == 1
    card = cards[0]

    async def live(_s: AsyncSession, key: str) -> CurationCard | None:
        found = await unexamined_cards(_s, [])
        return next((c for c in found if c.key == key), None)

    monkeypatch.setattr("particles.operations.curation.session._live_card", live)
    return card


class TestMemberRule:
    @pytest.mark.asyncio
    async def test_at_raise_at_is_a_member(self, db_session: AsyncSession) -> None:
        """Acceptance 1: n = raise_at, no use, no affirmation, no other card."""
        b = await _belief(db_session, "shown ten times")
        assert await _member_ids(db_session) == {b.id}

    @pytest.mark.asyncio
    async def test_below_raise_at_is_not(self, db_session: AsyncSession) -> None:
        await _belief(db_session, "shown nine times", shown=RAISE_AT - 1)
        assert await _member_ids(db_session) == set()

    @pytest.mark.asyncio
    async def test_a_use_event_excludes(self, db_session: AsyncSession) -> None:
        b = await _belief(db_session, "used once")
        await record_utility_events(db_session, "u1", {b.id: "literal"}, datetime.now(UTC))
        await db_session.flush()
        assert await _member_ids(db_session) == set()

    @pytest.mark.asyncio
    async def test_an_affirmation_excludes(self, db_session: AsyncSession) -> None:
        b = await _belief(db_session, "affirmed on another card")
        await record_event(
            db_session,
            actor="curate",
            event_type=OperatorEventType.BELIEF_AFFIRMED,
            refs=[(EventRefKind.PARTICLE, b.id)],
            payload={"card_key": f"stale:{b.id}"},
        )
        await db_session.flush()
        assert await _member_ids(db_session) == set()

    @pytest.mark.asyncio
    async def test_operator_asserted_excludes(self, db_session: AsyncSession) -> None:
        await _belief(db_session, "operator wrote it", calibration=CalibrationSource.HUMAN_REVIEW)
        await _belief(db_session, "curation wrote it", asserted_by="curate")
        assert await _member_ids(db_session) == set()

    @pytest.mark.asyncio
    async def test_not_active_excludes(self, db_session: AsyncSession) -> None:
        b = await _belief(db_session, "retracted already")
        await update_particle_status(
            db_session, b.id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        assert await _member_ids(db_session) == set()

    @pytest.mark.asyncio
    async def test_untrusted_rows_raise_nothing(self, db_session: AsyncSession) -> None:
        """Acceptance 11: rows from a writer outside exposure_recorders() count for nothing."""
        b = await _belief(db_session, "an untrusted writer showed it", shown=0)
        for _ in range(RAISE_AT):
            await _show(db_session, b.id, recorded_by="someone-else")
        await db_session.flush()
        assert await _member_ids(db_session) == set()

    @pytest.mark.asyncio
    async def test_the_window_slides(self, db_session: AsyncSession) -> None:
        """Acceptance 12: showings outside window_days leave the belief below raise_at."""
        b = await _belief(db_session, "shown long ago", shown=RAISE_AT - 1)
        old = datetime.now(UTC) - timedelta(days=get_config().curation.reach.window_days + 1)
        await _show(db_session, b.id, at=old)
        await db_session.flush()
        assert await _member_ids(db_session) == set()


class TestGrouping:
    @pytest.mark.asyncio
    async def test_one_card_per_source(self, db_session: AsyncSession) -> None:
        """Acceptance 2: three from one entry, one from another, one with no SOURCE."""
        a = [await _belief(db_session, f"from e1 #{i}", shown=RAISE_AT + i) for i in range(3)]
        await _belief(db_session, "from e2", entry="e2")
        lone = await _belief(db_session, "no source", entry=None)
        cards = {c.key: c for c in await unexamined_cards(db_session, [])}
        assert set(cards) == {
            "unexamined_reliance:e1",
            "unexamined_reliance:e2",
            f"unexamined_reliance:particle:{lone.id}",
        }
        # Listed in descending exposure, each with its count.
        assert cards["unexamined_reliance:e1"].particle_ids == [a[2].id, a[1].id, a[0].id]
        assert cards["unexamined_reliance:e1"].exposures[a[2].id].sessions == RAISE_AT + 2
        assert "shown to up to 12 sessions" in cards["unexamined_reliance:e1"].diagnostic

    def test_key_round_trips(self) -> None:
        card = CurationCard.from_key("unexamined_reliance:particle:abc")
        assert card.kind is CardKind.UNEXAMINED_RELIANCE
        assert card.key == "unexamined_reliance:particle:abc"
        assert "dismiss" not in card.suggested_gestures


class TestOtherCardsWin:
    @pytest.mark.asyncio
    async def test_snoozed_counts_dismissed_does_not(self, db_session: AsyncSession) -> None:
        """Acceptance 14: on a duplicate card, snoozed or not; free once it is dismissed."""
        b = await _belief(db_session, "on a duplicate card")
        other = await _belief(db_session, "its pair", shown=0)
        dup = _card(CardKind.DUPLICATE_PAIR, b.id, other.id)
        assert await _member_ids(db_session, [dup]) == set()

        await apply_gesture(db_session, dup, "snooze", days=30)
        await db_session.flush()
        assert await _member_ids(db_session, [dup]) == set()

        await apply_gesture(db_session, dup, "dismiss")
        await db_session.flush()
        assert await _member_ids(db_session, [dup]) == {b.id}

    @pytest.mark.asyncio
    async def test_order_does_not_matter(self, db_session: AsyncSession) -> None:
        b = await _belief(db_session, "on a stale card")
        c = await _belief(db_session, "on no card")
        others = [_card(CardKind.STALE, b.id), _card(CardKind.NO_SUBJECT, "x")]
        one = await unexamined_cards(db_session, others)
        two = await unexamined_cards(db_session, list(reversed(others)))
        assert [x.particle_ids for x in one] == [x.particle_ids for x in two] == [[c.id]]

    def test_a_carried_card_prunes_the_member(self) -> None:
        exp = MemberExposure(sessions=RAISE_AT, last_at=datetime.now(UTC))
        card = _card(CardKind.UNEXAMINED_RELIANCE, "a", "b")
        card.corpus_entry_id = "e1"
        card.exposures = {"a": exp, "b": exp}
        carried = _card(CardKind.CONTRADICTION, "a", "z")
        kept, changed = prune_placed([carried, card], set())
        assert [c.particle_ids for c in changed] == [["b"]]
        assert kept[1].exposures.keys() == {"b"}
        kept, _ = prune_placed([carried, card], {carried.key})
        assert kept[1] is card


class TestAffirm:
    @pytest.mark.asyncio
    async def test_member_scoped_and_explicit(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Acceptance 3."""
        ids = [(await _belief(db_session, f"m{i}", shown=RAISE_AT + i)).id for i in range(3)]
        card = await _served(db_session, monkeypatch)
        line = await apply_gesture(db_session, card, "affirm", members=[ids[2], ids[1][:8]])
        await db_session.flush()
        assert "Affirmed 2" in line
        (event,) = await list_events(db_session, event_type=OperatorEventType.BELIEF_AFFIRMED)
        assert {r.ref_id for r in event.refs} == {ids[1], ids[2]}

        # The key is not suppressed: the third stays, and a newcomer joins it.
        new = await _belief(db_session, "later from the same source")
        cards = await unexamined_cards(db_session, [])
        assert [set(c.particle_ids) for c in cards] == [{ids[0], new.id}]

        # The CLI and the routes rebuild the card from its key: members are
        # checked against the card the queue serves now.
        by_key = CurationCard.from_key(card.key)
        with pytest.raises(ValueError, match="no whole-card default"):
            await apply_gesture(db_session, by_key, "affirm")
        with pytest.raises(ValueError, match="matches no current member"):
            await apply_gesture(db_session, by_key, "affirm", members=[ids[2]])


def test_the_configured_operator_identity_has_examined() -> None:
    """An assertion under ``curation.operator_identity`` counts as examined (§1)."""
    identity = get_config().curation.operator_identity
    assert examined(_particle("x", asserted_by=identity))
    assert not examined(_particle("x"))


class TestRetire:
    @pytest.mark.asyncio
    async def test_pages_previews_and_restores(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Acceptance 4."""
        for i in range(30):
            await _belief(db_session, f"narration {i}")
        card = await _served(db_session, monkeypatch)
        page = card.particle_ids[:25]

        preview = await retire_preview(db_session, card, page)
        assert len(preview) == 25
        assert preview[0].grounds.startswith(f"Shown to {RAISE_AT} sessions in ")
        with pytest.raises(ValueError, match="at most 25"):
            await retire_preview(db_session, card, card.particle_ids)
        with pytest.raises(ValueError, match="reason"):
            await apply_gesture(db_session, card, "retire", members=page)

        await apply_gesture(db_session, card, "retire", members=page, reason="one session's talk")
        await db_session.flush()
        rest = (await unexamined_cards(db_session, []))[0].particle_ids
        assert len(rest) == 5
        await apply_gesture(db_session, card, "retire", members=rest, reason="the rest too")
        await db_session.flush()
        assert await unexamined_cards(db_session, []) == []

        events = await list_events(
            db_session, event_type=OperatorEventType.UNEXAMINED_BELIEFS_RETIRED
        )
        assert sorted(len(e.refs) for e in events) == [5, 25]
        first = next(e for e in events if len(e.refs) == 25)
        assert first.payload["card_key"] == card.key
        assert first.payload["reason"] == "one session's talk"
        assert set(first.payload["exposure_sessions"]) == set(page)
        retired = await get_particle(db_session, page[0])
        assert retired is not None
        assert retired.status is Status.RETRACTED
        assert retired.status_reason is StatusReason.EXPLICIT_RETRACTION
        # The retirement is an explicit retraction to every reader keyed on one.
        retractions = await latest_retractions(db_session, [page[0]])
        assert retractions[page[0]][1] == "one session's talk"
        assert content_hash(retired.content) in await load_explicit_retractions(db_session)

        outcome = await restore_retirement(
            db_session, page[0], "holds", actor="test", store="default"
        )
        assert outcome.successor.status is Status.ACTIVE
        assert outcome.successor.content == retired.content


class TestPerBelief:
    @pytest.mark.asyncio
    async def test_retract_one_member_and_the_live_half_prunes(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Acceptances 5 and 6 (retract stands in for supersede: both name one member)."""
        a = await _belief(db_session, "first", shown=RAISE_AT + 1)
        b = await _belief(db_session, "second")
        card = await _served(db_session, monkeypatch)
        with pytest.raises(ValueError, match="exactly one"):
            await apply_gesture(db_session, card, "retract", members=[a.id, b.id])
        await apply_gesture(db_session, card, "retract", members=[a.id], reason="wrong")
        await db_session.flush()

        # The served (pre-retract) card loses the member live, then the card.
        from particles.operations.curation.session import _take_live_cards

        (live,) = await _take_live_cards(db_session, [card], 10)
        assert live.particle_ids == [b.id]
        assert live.exposures.keys() == {b.id}
        # The pruned card's wording counts what it still holds.
        assert card.diagnostic.startswith("2 belief(s)")
        assert live.diagnostic.startswith("1 belief(s)")
        assert f"shown to up to {RAISE_AT} sessions" in live.diagnostic
        await update_particle_status(
            db_session, b.id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        assert await _take_live_cards(db_session, [card], 10) == []


class TestQueueCounts:
    @pytest.mark.asyncio
    async def test_a_card_ruled_on_since_the_build_is_not_counted_open(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stored card whose members were all ruled on counts neither open nor awake.

        The counts are taken before the slice walk, so the pruning must come
        first: the web UI once read "Top 0 of 42 awake cards" off a
        collection whose every member had been affirmed or retired.
        """
        from particles.operations.curation.session import build_curation_queue

        a = await _belief(db_session, "first", shown=RAISE_AT + 1)
        b = await _belief(db_session, "second")
        card = await _served(db_session, monkeypatch)
        await apply_gesture(db_session, card, "affirm", members=[a.id])
        await db_session.flush()

        half = await build_curation_queue(
            db_session, cards=[card], kind=CardKind.UNEXAMINED_RELIANCE
        )
        assert half.open_count == 1
        assert half.reach.awake == 1
        (served,) = half.cards
        assert served.particle_ids == [b.id]

        await update_particle_status(
            db_session, b.id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        await db_session.flush()
        done = await build_curation_queue(
            db_session, cards=[card], kind=CardKind.UNEXAMINED_RELIANCE
        )
        assert done.cards == []
        assert done.open_count == 0
        assert done.reach.awake == 0


class TestOrderAndSwitches:
    @pytest.mark.asyncio
    async def test_scored_by_exposure_stakes(self, db_session: AsyncSession) -> None:
        """Acceptance 7: n = 20 with no use is stakes 1; the floor with exposure off."""
        await _belief(db_session, "shown to twenty", shown=20)
        (card,) = await unexamined_cards(db_session, [])
        cfg = get_config().curation
        await score_cards(db_session, [card])
        on = card.leverage
        cfg.stakes.exposure.enabled = False
        await score_cards(db_session, [card])
        assert on / card.leverage == pytest.approx(1 / cfg.stakes.floor, rel=1e-3)

    def test_ties_break_by_exposure(self) -> None:
        """Acceptance 8."""
        now = datetime.now(UTC)
        low = _card(CardKind.UNEXAMINED_RELIANCE, "a")
        low.corpus_entry_id = "a-entry"
        low.exposures = {"a": MemberExposure(sessions=12, last_at=now)}
        high = _card(CardKind.UNEXAMINED_RELIANCE, "b")
        high.corpus_entry_id = "b-entry"
        high.exposures = {"b": MemberExposure(sessions=40, last_at=now)}
        low.leverage = high.leverage = 0.4
        assert sorted([low, high], key=queue_order) == [high, low]

    @pytest.mark.asyncio
    async def test_off_switch(self, db_session: AsyncSession) -> None:
        """Acceptance 9."""
        await _belief(db_session, "would be a member")
        get_config().curation.unexamined.enabled = False
        assert await unexamined_cards(db_session, []) == []

    @pytest.mark.asyncio
    async def test_awake_by_reach(self, db_session: AsyncSession) -> None:
        """Acceptance 13: every card of the kind is awake under rule."""
        await _belief(db_session, "one")
        await _belief(db_session, "two", entry="e2")
        cards = await unexamined_cards(db_session, [])
        evidence = await gather_reach(db_session, window_days=90)
        _, awake, dormant = decide_reach(cards, evidence, enabled=True, window_days=90)
        assert len(awake) == 2
        assert dormant == []
