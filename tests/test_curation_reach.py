# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The curation queue offers only cards a session has reached.

The record's acceptance list, in order:

1. off, the queue and its counts are what they were, with ``reach.applied`` false;
2. on, no dormant card is in the slice and awake plus dormant is ``open_count``;
3. a use or a showing recorded after the build wakes a card with no rebuild;
4. a store with no exposure row and no utility event in the window offers
   every card, and says the rule was not applied;
5. a gesture on a dormant card addressed by key works as on an awake one;
6. the precision report counts dormant cards in a column of their own.

The pure decision is tested on plain cards; the reads and the queue on a
seeded store.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    Subject,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.operations.curation import (
    CardKind,
    CurationCard,
    apply_gesture,
    build_curation_queue,
    curation_precision,
    get_curation_card,
    rebuild_curation_snapshot,
    render_precision_lines,
    summarise_precision,
)
from particles.operations.curation.cards import gestures_for
from particles.operations.curation.reach import (
    ReachEvidence,
    apply_reach,
    decide_reach,
    fill_built_on,
    gather_reach,
    is_awake,
)
from particles.operations.curation.snapshot import _dump, read_prior
from particles.store.curation_snapshot_store import (
    CollectionScope,
    latest_snapshot,
    write_snapshot,
)
from particles.store.event_store import OperatorEventType, list_events
from particles.store.particle_store import insert_particle
from particles.store.session_exposure_store import (
    ServedBelief,
    ServedResult,
    SessionExposure,
    ShownBelief,
    record_served_result,
    record_session_exposure,
    shown_belief_ids_since,
)
from particles.store.subject_store import insert_subject
from particles.store.utility_store import record_utility_events, used_particle_ids_since

_PAST = datetime(2020, 1, 1, tzinfo=UTC)
NOW = datetime.now(UTC)


# ---------------------------------------------------------------------------
# Plain cards
# ---------------------------------------------------------------------------


def _card(
    kind: CardKind = CardKind.STALE,
    ids: list[str] | None = None,
    *,
    built_on: bool | None = False,
    leverage: float = 0.5,
) -> CurationCard:
    return CurationCard(
        kind=kind,
        particle_ids=["p1"] if ids is None else ids,
        corpus_url="https://example.com/a" if kind is CardKind.UNCITED_URL else None,
        diagnostic="A card.",
        suggested_gestures=gestures_for(kind),
        leverage=leverage,
        built_on=built_on,
    )


SEEN = ReachEvidence(reached=frozenset({"p1"}), recorded=True)
NOTHING_REACHED = ReachEvidence(reached=frozenset({"elsewhere"}), recorded=True)


class TestDecision:
    def test_off_every_card_is_offered_and_nothing_is_read(self) -> None:
        cards = [_card(ids=["a"]), _card(ids=["b"])]
        reach, awake, dormant = decide_reach(cards, None, enabled=False, window_days=90)
        assert (reach.applied, reach.reason) == (False, "disabled")
        assert (reach.awake, reach.dormant) == (2, 0)
        assert awake == cards and dormant == []

    def test_a_reached_belief_wakes_its_card_and_the_rest_sleep_in_order(self) -> None:
        cards = [_card(ids=["x"]), _card(ids=["p1", "y"]), _card(ids=["z"])]
        reach, awake, dormant = decide_reach(cards, SEEN, enabled=True, window_days=30)
        assert reach.applied and reach.reason is None and reach.window_days == 30
        assert [c.particle_ids for c in awake] == [["p1", "y"]]
        assert [c.particle_ids for c in dormant] == [["x"], ["z"]]
        assert reach.awake + reach.dormant == len(cards)
        assert reach.awake_by_kind == {"stale": 1}
        assert reach.dormant_by_kind == {"stale": 2}

    def test_a_built_on_belief_is_awake_with_no_reader(self) -> None:
        assert is_awake(_card(ids=["x"], built_on=True), frozenset()) is True
        assert is_awake(_card(ids=["x"], built_on=False), frozenset()) is False

    def test_a_card_that_reads_no_belief_is_always_awake(self) -> None:
        url = _card(CardKind.UNCITED_URL, ids=[])
        failed = _card(CardKind.FAILED_SNAPSHOTS, ids=[], built_on=None)
        _, awake, dormant = decide_reach(
            [url, failed], NOTHING_REACHED, enabled=True, window_days=90
        )
        assert awake == [url, failed] and dormant == []

    def test_a_retracted_restatement_is_always_awake(self) -> None:
        card = _card(CardKind.RETRACTED_RESTATEMENT, ids=["copy", "retracted"])
        reach, awake, _ = decide_reach([card], NOTHING_REACHED, enabled=True, window_days=90)
        assert reach.applied and awake == [card]

    def test_no_evidence_in_the_window_offers_everything(self) -> None:
        cards = [_card(ids=["x"]), _card(ids=["y"])]
        reach, awake, dormant = decide_reach(cards, ReachEvidence(), enabled=True, window_days=90)
        assert (reach.applied, reach.reason) == (False, "no_evidence")
        assert awake == cards and dormant == []
        assert reach.awake == 2

    def test_a_card_scored_before_built_on_existed_stops_the_rule(self) -> None:
        cards = [_card(ids=["x"]), _card(ids=["y"], built_on=None)]
        reach, awake, _ = decide_reach(cards, NOTHING_REACHED, enabled=True, window_days=90)
        assert (reach.applied, reach.reason) == (False, "collection_predates_reach")
        assert awake == cards

    def test_a_reached_card_needs_no_built_on_reading(self) -> None:
        cards = [_card(ids=["p1"], built_on=None), _card(ids=["y"])]
        reach, awake, dormant = decide_reach(cards, SEEN, enabled=True, window_days=90)
        assert reach.applied
        assert (len(awake), len(dormant)) == (1, 1)


# ---------------------------------------------------------------------------
# A seeded store
# ---------------------------------------------------------------------------


async def _seed(session: AsyncSession, content: str, *, derived_from: str | None = None) -> str:
    """An expired belief with a subject: exactly one ``stale`` card."""
    subject = Subject(canonical_name=f"Subject {uuid.uuid4().hex[:8]}", asserted_by="test")
    await insert_subject(session, subject)
    subject_id = subject.id
    provenance = [ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e1")]
    if derived_from is not None:
        provenance.append(
            ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=derived_from)
        )
    particle = Particle(
        subject_ids=[subject_id],
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=provenance,
        asserted_by="test",
        valid_until=_PAST,
    )
    await insert_particle(session, particle)
    await session.flush()
    return particle.id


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
    await session.flush()


async def _serve(session: AsyncSession, pid: str, *, at: datetime | None = None) -> None:
    await record_served_result(
        session,
        ServedResult(
            surface="mcp:query",
            beliefs=[ServedBelief(particle_id=pid, shown_as="listed", rank=0)],
            retrieved=1,
        ),
        served_at=at or datetime.now(UTC),
    )
    await session.flush()


def _on(window_days: int = 90) -> None:
    cfg = get_config().curation.reach
    cfg.enabled = True
    cfg.window_days = window_days


def _stale(result_cards: list[CurationCard]) -> list[str]:
    return [c.particle_ids[0] for c in result_cards if c.kind is CardKind.STALE]


class TestReads:
    @pytest.mark.asyncio
    async def test_shown_reads_trusted_rows_inside_the_window_only(
        self, db_session: AsyncSession
    ) -> None:
        cutoff = datetime.now(UTC) - timedelta(days=30)
        await _show(db_session, "recent")
        await _show(db_session, "old", at=cutoff - timedelta(days=1))
        await _show(db_session, "operator", recorded_by="operator:local")
        await _show(db_session, "agent", recorded_by="agent:somebody")
        await _show(db_session)  # a session that was shown nothing still counts as a row

        shown, rows = await shown_belief_ids_since(db_session, cutoff, recorders={"operator:local"})
        assert shown == {"recent", "operator"}
        assert rows == 3

    @pytest.mark.asyncio
    async def test_used_reads_events_inside_the_window_only(self, db_session: AsyncSession) -> None:
        now = datetime.now(UTC)
        await record_utility_events(db_session, "s-new", {"new": "literal"}, observed_at=now)
        await record_utility_events(
            db_session, "s-old", {"old": "literal"}, observed_at=now - timedelta(days=40)
        )
        await db_session.flush()
        assert await used_particle_ids_since(db_session, now - timedelta(days=30)) == {"new"}

    @pytest.mark.asyncio
    async def test_a_served_result_counts_as_reached(self, db_session: AsyncSession) -> None:
        await _serve(db_session, "served")
        evidence = await gather_reach(db_session, window_days=90)
        assert evidence.recorded and evidence.reached == {"served"}

    @pytest.mark.asyncio
    async def test_an_empty_window_records_nothing(self, db_session: AsyncSession) -> None:
        await _show(db_session, "old", at=datetime.now(UTC) - timedelta(days=200))
        evidence = await gather_reach(db_session, window_days=90)
        assert evidence == ReachEvidence()


class TestQueue:
    @pytest.mark.asyncio
    async def test_off_the_queue_is_unchanged_and_says_not_applied(
        self, db_session: AsyncSession
    ) -> None:
        """Acceptance 1."""
        ids = {await _seed(db_session, f"belief {i}") for i in range(3)}
        await _show(db_session, next(iter(ids)))

        result = await build_curation_queue(db_session)
        assert set(_stale(result.cards)) == ids
        assert result.open_count == 3
        assert (result.reach.applied, result.reach.reason) == (False, "disabled")
        assert (result.reach.awake, result.reach.dormant) == (3, 0)
        # No card is dormant without the rule, so the dormant listing is empty.
        assert (await build_curation_queue(db_session, dormant=True)).cards == []

    @pytest.mark.asyncio
    async def test_on_only_awake_cards_are_offered_and_the_counts_add_up(
        self, db_session: AsyncSession
    ) -> None:
        """Acceptance 2."""
        _on()
        shown = await _seed(db_session, "shown belief")
        others = {await _seed(db_session, f"unmet belief {i}") for i in range(3)}
        await _show(db_session, shown)

        result = await build_curation_queue(db_session)
        assert _stale(result.cards) == [shown]
        assert result.reach.applied
        assert (result.reach.awake, result.reach.dormant) == (1, 3)
        assert result.reach.awake + result.reach.dormant == result.open_count == 4
        assert result.reach.dormant_by_kind == {"stale": 3}

        asleep = await build_curation_queue(db_session, dormant=True)
        assert set(_stale(asleep.cards)) == others
        assert asleep.open_count == 4
        assert asleep.reach == result.reach
        leverages = [c.leverage for c in asleep.cards]
        assert leverages == sorted(leverages, reverse=True)

    @pytest.mark.asyncio
    async def test_the_slice_is_cut_from_the_awake_cards(self, db_session: AsyncSession) -> None:
        _on()
        for i in range(4):
            await _seed(db_session, f"unmet belief {i}")
        met = [await _seed(db_session, f"met belief {i}") for i in range(2)]
        await _show(db_session, *met)

        result = await build_curation_queue(db_session, limit=5)
        assert set(_stale(result.cards)) == set(met)
        assert result.count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("how", ["used", "shown", "served"])
    async def test_reach_recorded_after_the_build_wakes_a_card_with_no_rebuild(
        self, db_session: AsyncSession, how: str
    ) -> None:
        """Acceptance 3."""
        _on()
        anchor = await _seed(db_session, "already met")
        late = await _seed(db_session, "met after the build")
        await _show(db_session, anchor)
        await db_session.commit()
        built = await rebuild_curation_snapshot(db_session, semantic=False)

        before = await build_curation_queue(db_session)
        assert _stale(before.cards) == [anchor]
        assert before.source == "snapshot" and before.snapshot_id == built.snapshot_id

        if how == "used":
            await record_utility_events(db_session, "s-late", {late: "literal"})
        elif how == "shown":
            await _show(db_session, late)
        else:
            await _serve(db_session, late)
        await db_session.flush()

        after = await build_curation_queue(db_session)
        assert set(_stale(after.cards)) == {anchor, late}
        assert after.snapshot_id == built.snapshot_id
        assert (after.reach.awake, after.reach.dormant) == (2, 0)

    @pytest.mark.asyncio
    async def test_a_store_with_no_reach_evidence_offers_everything(
        self, db_session: AsyncSession
    ) -> None:
        """Acceptance 4."""
        _on()
        ids = {await _seed(db_session, f"belief {i}") for i in range(3)}
        # Evidence older than the window is no evidence.
        await _show(db_session, next(iter(ids)), at=datetime.now(UTC) - timedelta(days=200))

        result = await build_curation_queue(db_session)
        assert set(_stale(result.cards)) == ids
        assert (result.reach.applied, result.reach.reason) == (False, "no_evidence")
        assert (result.reach.awake, result.reach.dormant) == (3, 0)

    @pytest.mark.asyncio
    async def test_evidence_that_leaves_the_window_puts_a_card_back_to_sleep(
        self, db_session: AsyncSession
    ) -> None:
        _on(window_days=30)
        recent = await _seed(db_session, "met last week")
        faded = await _seed(db_session, "met two months ago")
        await _show(db_session, recent, at=datetime.now(UTC) - timedelta(days=7))
        await _show(db_session, faded, at=datetime.now(UTC) - timedelta(days=60))

        result = await build_curation_queue(db_session)
        assert _stale(result.cards) == [recent]
        assert result.reach.window_days == 30

    @pytest.mark.asyncio
    async def test_a_belief_another_active_belief_is_derived_from_is_awake(
        self, db_session: AsyncSession
    ) -> None:
        _on()
        base = await _seed(db_session, "a claim something rests on")
        await _seed(db_session, "a claim nothing rests on")
        anchor = await _seed(db_session, "derived from the first", derived_from=base)
        other = await _seed(db_session, "met by a session")
        await _show(db_session, other)

        result = await build_curation_queue(db_session)
        assert set(_stale(result.cards)) == {base, other}
        asleep = await build_curation_queue(db_session, dormant=True)
        assert anchor in _stale(asleep.cards)

    @pytest.mark.asyncio
    async def test_a_gesture_on_a_dormant_card_by_key_works_as_on_an_awake_one(
        self, db_session: AsyncSession
    ) -> None:
        """Acceptance 5."""
        _on()
        awake_id = await _seed(db_session, "met")
        dormant_id = await _seed(db_session, "unmet")
        await _show(db_session, awake_id)
        await db_session.commit()
        await rebuild_curation_snapshot(db_session, semantic=False)
        assert _stale((await build_curation_queue(db_session)).cards) == [awake_id]

        replies = {}
        for pid in (awake_id, dormant_id):
            card = await get_curation_card(db_session, f"stale:{pid}")
            assert card is not None, "a request by key is addressing and is never filtered"
            replies[pid] = await apply_gesture(db_session, card, "affirm")
        await db_session.flush()

        events = await list_events(db_session, event_type=OperatorEventType.BELIEF_AFFIRMED)
        keys = {(e.payload or {}).get("card_key") for e in events}
        assert keys == {f"stale:{awake_id}", f"stale:{dormant_id}"}
        assert replies[awake_id].replace(awake_id, "") == replies[dormant_id].replace(
            dormant_id, ""
        )
        # Both are suppressed now, awake or not.
        again = await build_curation_queue(db_session)
        assert again.cards == [] and again.open_count == 0


class TestBuildRecord:
    @pytest.mark.asyncio
    async def test_a_build_stamps_built_on_and_records_the_counts_per_kind(
        self, db_session: AsyncSession
    ) -> None:
        _on()
        met = await _seed(db_session, "met")
        await _seed(db_session, "unmet")
        await _show(db_session, met)
        await db_session.commit()
        await rebuild_curation_snapshot(db_session, semantic=False)

        row = await latest_snapshot(db_session)
        assert row is not None
        prior = read_prior(row)
        assert all(c.built_on is False for c in prior.cards)
        assert prior.reach is not None
        assert prior.reach["applied"] is True
        assert prior.reach["awake_by_kind"] == {"stale": 1}
        assert prior.reach["dormant_by_kind"] == {"stale": 1}

    @pytest.mark.asyncio
    async def test_a_collection_scored_before_the_reading_is_served_whole(
        self, db_session: AsyncSession
    ) -> None:
        _on()
        met = await _seed(db_session, "met")
        unmet = await _seed(db_session, "unmet")
        await _show(db_session, met)
        old = [
            CurationCard(
                kind=CardKind.STALE,
                particle_ids=[pid],
                diagnostic="expired",
                suggested_gestures=gestures_for(CardKind.STALE),
                leverage=0.4,
            )
            for pid in (met, unmet)
        ]
        assert json.loads(_dump(old, {}, {}))["cards"][0]["built_on"] is None
        await write_snapshot(
            db_session,
            cards_json=_dump(old, {}, {}),
            card_count=2,
            scope=CollectionScope.STORE,
            per_kind_scope={},
            semantic=False,
            semantic_degraded=False,
            built_at=datetime.now(UTC),
            retain=7,
        )
        await db_session.commit()

        result = await build_curation_queue(db_session)
        assert set(_stale(result.cards)) == {met, unmet}
        assert (result.reach.applied, result.reach.reason) == (
            False,
            "collection_predates_reach",
        )

        # The next build fills the reading on the cards it carries and scores.
        await rebuild_curation_snapshot(db_session, semantic=False)
        rebuilt = await build_curation_queue(db_session)
        assert rebuilt.reach.applied and _stale(rebuilt.cards) == [met]

    @pytest.mark.asyncio
    async def test_fill_built_on_reads_dependents_for_the_cards_the_build_did_not_score(
        self, db_session: AsyncSession
    ) -> None:
        base = await _seed(db_session, "rested on")
        await _seed(db_session, "derived", derived_from=base)
        lone = await _seed(db_session, "alone")
        scored = _card(ids=[lone], built_on=True)  # this build's own reading: left as it is
        cards = [
            _card(ids=[base], built_on=None),  # predates the reading
            _card(ids=[lone], built_on=None),
            _card(ids=[lone], built_on=True),  # carried: its dependent has since gone
            _card(ids=[base], built_on=False),  # carried: a claim was derived since
            scored,
        ]
        await fill_built_on(db_session, cards, scored=[scored])
        assert [c.built_on for c in cards] == [True, False, False, True, True]

    @pytest.mark.asyncio
    async def test_apply_reach_reads_nothing_when_off(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _boom(*_a: object, **_k: object) -> ReachEvidence:
            raise AssertionError("the rule is off: nothing is read")

        monkeypatch.setattr("particles.operations.curation.reach.gather_reach", _boom)
        reach, awake, _ = await apply_reach(db_session, [_card()])
        assert not reach.applied and len(awake) == 1


# ---------------------------------------------------------------------------
# The precision report (acceptance 6)
# ---------------------------------------------------------------------------

SINCE = NOW - timedelta(days=30)


class TestPrecision:
    def test_dormant_cards_have_their_own_column_and_are_never_dismissed_or_expired(self) -> None:
        open_cards = [_card(ids=[f"p{i}"]) for i in range(5)]
        dormant = {c.key for c in open_cards[2:]}
        report = summarise_precision(
            [],
            since=SINCE,
            until=NOW,
            open_cards=open_cards,
            dormant_keys=dormant,
            reach_applied=True,
        )
        (row,) = report.kinds
        assert (row.open, row.dormant, row.dismissed, row.expired) == (2, 3, 0, 0)
        assert row.offered == 5
        assert (report.open, report.dormant, report.offered) == (2, 3, 5)
        assert report.precision is None

        lines = render_precision_lines(report)
        header = next(line for line in lines if line.lstrip().startswith("kind"))
        assert header.split() == [
            "kind",
            "offered",
            "acted",
            "dismissed",
            "snoozed",
            "open",
            "dormant",
            "expired",
            "precision",
        ]
        assert any("3 dormant untouched" in line for line in lines)
        assert any("never counted as dismissed or expired" in line for line in lines)

    def test_without_the_rule_the_report_reads_as_before(self) -> None:
        report = summarise_precision(
            [], since=SINCE, until=NOW, open_cards=[_card(ids=["p1"]), _card(ids=["p2"])]
        )
        assert (report.open, report.dormant, report.reach_applied) == (2, 0, False)
        text = "\n".join(render_precision_lines(report))
        assert "dormant" not in text
        assert "2 cards offered" in text

    @pytest.mark.asyncio
    async def test_the_report_reads_the_rule_from_the_store(self, db_session: AsyncSession) -> None:
        _on()
        met = await _seed(db_session, "met")
        for i in range(2):
            await _seed(db_session, f"unmet {i}")
        await _show(db_session, met)
        await db_session.commit()
        await rebuild_curation_snapshot(db_session, semantic=False)

        report = await curation_precision(db_session)
        assert report is not None and report.reach_applied
        assert (report.open, report.dormant, report.expired, report.dismissed) == (1, 2, 0, 0)

        get_config().curation.reach.enabled = False
        off = await curation_precision(db_session)
        assert off is not None and not off.reach_applied
        assert (off.open, off.dormant) == (3, 0)
