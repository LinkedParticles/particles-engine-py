# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""The warning when attribution starves the update sweep."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from particles.config import get_config
from particles.core.update_starvation import (
    PAYLOAD_KEY,
    RunReading,
    RunState,
    StarvedStreak,
    classify_run,
    decide_streak,
)
from particles.operations.curation.cards import CardKind, CurationCard, gestures_for
from particles.operations.curation.collect import update_starved_card
from particles.operations.update_starvation import (
    latest_streak,
    render_starved_line,
    streak_for_run,
)
from particles.store.event_store import OperatorEventType, record_event

DAY1 = datetime(2026, 10, 27, 10, 30, tzinfo=UTC)


def _payload(
    *,
    ran: bool = True,
    gathered: int | None = 200,
    declined: int | None = 200,
    attribution: int | None = 200,
    carried: StarvedStreak | None = None,
) -> dict[str, Any]:
    census: dict[str, Any] = {}
    if gathered is not None:
        census["update_gathered_pairs"] = gathered
    if declined is not None:
        census["update_order_declined"] = declined
    if attribution is not None:
        census["update_attribution_declined"] = attribution
    payload: dict[str, Any] = {
        "passes": [
            {"name": "reconcile", "status": "ran"},
            {"name": "reconcile_updates", "status": "ran" if ran else "skipped(off)"},
        ],
        "census": census,
    }
    if carried is not None:
        payload[PAYLOAD_KEY] = carried.payload()
    return payload


def _reading(at: datetime, state: RunState, carried: StarvedStreak | None = None) -> RunReading:
    return RunReading(completed_at=at, state=state, carried=carried)


class TestClassifyRun:
    def test_every_gathered_pair_refused_by_attribution_is_starved(self) -> None:
        assert classify_run(_payload()) is RunState.STARVED

    def test_one_qualifying_pair_is_fed(self) -> None:
        assert classify_run(_payload(declined=199)) is RunState.FED

    def test_a_skipped_pass_is_neutral(self) -> None:
        assert classify_run(_payload(ran=False)) is RunState.NEUTRAL

    def test_a_record_with_no_update_pass_is_neutral(self) -> None:
        """An interactive audit's record never runs the pass."""
        assert classify_run({"passes": [{"name": "census", "status": "ran"}]}) is RunState.NEUTRAL

    def test_a_gather_that_reached_no_pair_is_neutral(self) -> None:
        assert classify_run(_payload(gathered=0, declined=0, attribution=0)) is RunState.NEUTRAL

    def test_refusals_for_another_reason_are_neutral(self) -> None:
        assert classify_run(_payload(attribution=0)) is RunState.NEUTRAL

    def test_a_record_before_the_counts_is_unknown(self) -> None:
        assert (
            classify_run(_payload(gathered=None, declined=None, attribution=None))
            is RunState.UNKNOWN
        )


class TestDecideStreak:
    def test_three_starved_days_warn(self) -> None:
        prior = [
            _reading(DAY1 + timedelta(days=1), RunState.STARVED),
            _reading(DAY1, RunState.STARVED),
            _reading(DAY1 - timedelta(days=1), RunState.FED),
        ]
        streak = decide_streak(
            _reading(DAY1 + timedelta(days=2), RunState.STARVED), prior, window_days=3
        )
        assert streak == StarvedStreak(days=3, since=DAY1)

    def test_two_starved_days_do_not(self) -> None:
        prior = [_reading(DAY1, RunState.STARVED), _reading(DAY1 - timedelta(days=1), RunState.FED)]
        current = _reading(DAY1 + timedelta(days=1), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) is None

    def test_runs_on_one_day_count_once(self) -> None:
        """Hand runs on one afternoon cannot fill the window."""
        prior = [_reading(DAY1 + timedelta(hours=h), RunState.STARVED) for h in (3, 2, 1)]
        current = _reading(DAY1 + timedelta(hours=4), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) is None

    def test_a_fed_run_ends_the_streak(self) -> None:
        prior = [
            _reading(DAY1 + timedelta(days=2), RunState.STARVED),
            _reading(DAY1 + timedelta(days=1), RunState.FED),
            _reading(DAY1, RunState.STARVED),
        ]
        current = _reading(DAY1 + timedelta(days=3), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) is None

    def test_a_day_a_fed_run_broke_is_not_counted(self) -> None:
        """A starved run later on the day a fed run closed is not a starved day."""
        prior = [
            _reading(DAY1 + timedelta(days=1), RunState.STARVED),
            _reading(DAY1 + timedelta(hours=1), RunState.STARVED),
            _reading(DAY1, RunState.FED),
        ]
        current = _reading(DAY1 + timedelta(days=2), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) is None
        assert decide_streak(current, prior, window_days=2) == StarvedStreak(
            days=2, since=DAY1 + timedelta(hours=1)
        )

    def test_neutral_runs_neither_extend_nor_end_it(self) -> None:
        prior = [
            _reading(DAY1 + timedelta(days=3), RunState.NEUTRAL),
            _reading(DAY1 + timedelta(days=2), RunState.STARVED),
            _reading(DAY1 + timedelta(days=1), RunState.NEUTRAL),
            _reading(DAY1, RunState.STARVED),
        ]
        current = _reading(DAY1 + timedelta(days=4), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) == StarvedStreak(days=3, since=DAY1)

    def test_a_record_before_the_counts_ends_it(self) -> None:
        prior = [
            _reading(DAY1 + timedelta(days=1), RunState.STARVED),
            _reading(DAY1, RunState.UNKNOWN),
            _reading(DAY1 - timedelta(days=1), RunState.STARVED),
        ]
        current = _reading(DAY1 + timedelta(days=2), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) is None

    def test_a_neutral_run_carries_the_block_forward(self) -> None:
        block = StarvedStreak(days=4, since=DAY1)
        prior = [_reading(DAY1 + timedelta(days=3), RunState.STARVED, carried=block)]
        current = _reading(DAY1 + timedelta(days=4), RunState.NEUTRAL)
        assert decide_streak(current, prior, window_days=3) == block

    def test_a_neutral_run_with_no_streak_carries_nothing(self) -> None:
        current = _reading(DAY1, RunState.NEUTRAL)
        assert decide_streak(current, [_reading(DAY1, RunState.FED)], window_days=3) is None
        assert decide_streak(current, [], window_days=3) is None

    def test_since_stays_fixed_and_days_grow(self) -> None:
        """The card key is the streak's start, so a snooze holds for the streak."""
        block = StarvedStreak(days=7, since=DAY1)
        prior = [
            _reading(DAY1 + timedelta(days=7), RunState.NEUTRAL, carried=block),
            _reading(DAY1 + timedelta(days=6), RunState.STARVED, carried=block),
        ]
        current = _reading(DAY1 + timedelta(days=8), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) == StarvedStreak(days=8, since=DAY1)

    def test_a_second_run_on_the_carrier_day_adds_no_day(self) -> None:
        block = StarvedStreak(days=3, since=DAY1)
        prior = [_reading(DAY1 + timedelta(days=2), RunState.STARVED, carried=block)]
        current = _reading(DAY1 + timedelta(days=2, hours=1), RunState.STARVED)
        assert decide_streak(current, prior, window_days=3) == block

    def test_a_window_raised_past_the_streak_stops_the_warning(self) -> None:
        block = StarvedStreak(days=3, since=DAY1)
        prior = [_reading(DAY1 + timedelta(days=2), RunState.STARVED, carried=block)]
        current = _reading(DAY1 + timedelta(days=3), RunState.STARVED)
        assert decide_streak(current, prior, window_days=5) is None
        assert decide_streak(current, prior, window_days=4) == StarvedStreak(days=4, since=DAY1)

    def test_a_fed_run_or_unknown_never_carries(self) -> None:
        block = StarvedStreak(days=3, since=DAY1)
        prior = [_reading(DAY1 + timedelta(days=2), RunState.STARVED, carried=block)]
        for state in (RunState.FED, RunState.UNKNOWN):
            current = _reading(DAY1 + timedelta(days=3), state)
            assert decide_streak(current, prior, window_days=3) is None

    def test_a_window_of_one_warns_on_the_first_starved_day(self) -> None:
        assert decide_streak(_reading(DAY1, RunState.STARVED), [], window_days=1) == StarvedStreak(
            days=1, since=DAY1
        )


class TestStarvedStreakPayload:
    def test_round_trip(self) -> None:
        block = StarvedStreak(days=5, since=DAY1)
        assert StarvedStreak.from_payload(block.payload()) == block

    @pytest.mark.parametrize(
        "raw",
        [None, "x", {}, {"days": 0, "since": "2026-10-27"}, {"days": True, "since": "x"}],
    )
    def test_a_malformed_block_reads_as_none(self, raw: object) -> None:
        assert StarvedStreak.from_payload(raw) is None


async def _record(session: Any, payload: dict[str, Any], at: datetime) -> None:
    await record_event(
        session,
        actor="memory-consolidate",
        event_type=OperatorEventType.CONSOLIDATION_RUN,
        payload={**payload, "completed_at": at.isoformat()},
    )


@pytest.mark.asyncio
async def test_a_run_reads_its_own_record_and_the_runs_before_it(db_session: Any) -> None:
    await _record(db_session, _payload(declined=10), DAY1 - timedelta(days=1))
    await _record(db_session, _payload(), DAY1)
    await _record(db_session, _payload(), DAY1 + timedelta(days=1))
    streak = await streak_for_run(db_session, _payload(), DAY1 + timedelta(days=2))
    assert streak == StarvedStreak(days=3, since=DAY1)


@pytest.mark.asyncio
async def test_the_window_comes_from_config(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Not reset_config(): it would drop the fixture's session (tests/AGENTS.md).
    monkeypatch.setattr(get_config().consolidation, "update_starved_days", 2)
    await _record(db_session, _payload(), DAY1)
    streak = await streak_for_run(db_session, _payload(), DAY1 + timedelta(days=1))
    assert streak == StarvedStreak(days=2, since=DAY1)


@pytest.mark.asyncio
async def test_the_card_stands_while_the_newest_record_carries_the_block(
    db_session: Any,
) -> None:
    assert await update_starved_card(db_session) is None
    block = StarvedStreak(days=3, since=DAY1)
    await _record(db_session, _payload(carried=block), DAY1 + timedelta(days=2))
    assert await latest_streak(db_session) == block

    card = await update_starved_card(db_session)

    assert card is not None and card.kind is CardKind.UPDATE_STARVED
    assert card.key == f"update_starved:{DAY1.isoformat()}"
    assert card.suggested_gestures == ["snooze"] == gestures_for(CardKind.UPDATE_STARVED)
    assert "3 days running since 2026-10-27" in card.diagnostic
    assert "--deposited-by" in card.diagnostic
    # the regime setting is not offered on the card.
    assert "store_mode" not in card.diagnostic and "single" not in card.question
    again = CurationCard.from_key(card.key)
    assert again.kind is CardKind.UPDATE_STARVED and again.key == card.key

    # A fed run's record carries no block, so the card goes.
    await _record(db_session, _payload(declined=1), DAY1 + timedelta(days=3))
    assert await update_starved_card(db_session) is None


def test_a_card_key_with_no_streak_start_is_refused() -> None:
    with pytest.raises(ValueError):
        CurationCard.from_key("update_starved:")


def test_the_warning_names_the_streak_and_the_counts() -> None:
    line = render_starved_line(
        StarvedStreak(days=3, since=DAY1),
        {"update_gathered_pairs": 200, "update_attribution_declined": 200},
    )
    assert "3 days running since 2026-10-27" in line
    assert "200 of 200 refused by attribution" in line
    assert "multi regime" in line
    assert "since 2026-10-27" in render_starved_line(StarvedStreak(days=1, since=DAY1), None)
