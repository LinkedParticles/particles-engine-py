# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The consolidation cycle's pure cadence decisions.

Plain values in, a decision out: no store, no clock, no config (D2).
The orchestrator's use of them is pinned in ``test_consolidation.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from hypothesis import given
from hypothesis import strategies as st

from particles.core.consolidation_cadence import (
    CENSUS_DRIFT_TOLERANCE,
    SLOT_CLAIM_WINDOW,
    CensusDecision,
    decide_census,
    is_due,
    is_due_at_slot,
    last_slot,
    next_due_slot,
    next_slot,
    parse_run_at,
    schedule_warnings,
    seconds_until_tick,
    served_slot,
    slot_on,
)

NOW = datetime(2026, 10, 1, 3, 30, tzinfo=UTC)
WEEK = 168


class TestIsDue:
    def test_no_prior_run_is_due(self) -> None:
        assert is_due(None, NOW, 20)

    def test_younger_than_interval_is_not_due(self) -> None:
        assert not is_due(NOW - timedelta(hours=19), NOW, 20)

    def test_at_the_interval_is_due(self) -> None:
        assert is_due(NOW - timedelta(hours=20), NOW, 20)


class TestDecideCensus:
    def test_first_census_on_a_store_runs(self) -> None:
        decision = decide_census(enabled=True, interval_hours=WEEK, last_ran=None, now=NOW)
        assert decision.run
        assert decision.reason is None
        assert decision.last_ran is None and decision.next_due is None

    def test_inside_the_interval_skips_and_says_when(self) -> None:
        last = NOW - timedelta(days=1)
        decision = decide_census(enabled=True, interval_hours=WEEK, last_ran=last, now=NOW)
        assert not decision.run
        assert decision.last_ran == last
        assert decision.next_due == last + timedelta(hours=WEEK)
        assert decision.reason == (
            "census skipped: last ran 2026-09-30 03:30 UTC, next due 2026-10-07 03:30 UTC "
            "(consolidation.census.interval_hours = 168)"
        )

    def test_past_the_interval_runs(self) -> None:
        last = NOW - timedelta(days=8)
        decision = decide_census(enabled=True, interval_hours=WEEK, last_ran=last, now=NOW)
        assert decision.run
        assert decision.next_due == last + timedelta(hours=WEEK)
        assert decision.last_ran == last

    def test_a_scheduler_a_little_early_still_finds_it_due(self) -> None:
        # Last week's run started a few minutes later than this one: without
        # the tolerance the census would slip to the next night every week.
        last = NOW - timedelta(hours=WEEK) + timedelta(minutes=7)
        assert decide_census(enabled=True, interval_hours=WEEK, last_ran=last, now=NOW).run

    def test_more_than_the_tolerance_early_is_not_due(self) -> None:
        last = NOW - timedelta(hours=WEEK) + CENSUS_DRIFT_TOLERANCE + timedelta(minutes=1)
        assert not decide_census(enabled=True, interval_hours=WEEK, last_ran=last, now=NOW).run

    def test_zero_interval_runs_every_cycle(self) -> None:
        decision = decide_census(enabled=True, interval_hours=0, last_ran=NOW, now=NOW)
        assert decision.run

    def test_store_wide_request_overrides_the_interval(self) -> None:
        last = NOW - timedelta(hours=1)
        decision = decide_census(
            enabled=True, interval_hours=WEEK, last_ran=last, now=NOW, store_wide=True
        )
        assert decision.run

    def test_disabled_skips_even_a_store_wide_request(self) -> None:
        decision = decide_census(
            enabled=False, interval_hours=WEEK, last_ran=None, now=NOW, store_wide=True
        )
        assert not decision.run
        assert decision.reason == "consolidation.census.enabled is false"

    def test_disabled_still_discloses_when_it_last_ran(self) -> None:
        """The report reads ``last_ran`` off the decision even when the switch is off."""
        last = NOW - timedelta(days=2)
        decision = decide_census(enabled=False, interval_hours=WEEK, last_ran=last, now=NOW)
        assert decision == CensusDecision(
            run=False, reason="consolidation.census.enabled is false", last_ran=last
        )

    def test_due_exactly_at_the_tolerance_runs(self) -> None:
        """``now`` plus the tolerance landing on ``next_due`` is due: the bound is inclusive."""
        last = NOW - timedelta(hours=WEEK) + CENSUS_DRIFT_TOLERANCE
        decision = decide_census(enabled=True, interval_hours=WEEK, last_ran=last, now=NOW)
        assert decision.next_due == NOW + CENSUS_DRIFT_TOLERANCE
        assert decision.run


# ---------------------------------------------------------------------------
# the set time (slot) and its catch-up
# ---------------------------------------------------------------------------

PACIFIC = ZoneInfo("America/Los_Angeles")
RUN_AT = parse_run_at("03:30")


def _pt(day: int, hour: int, minute: int = 0, month: int = 11) -> datetime:
    """A 2026 Pacific wall time, as a UTC instant."""
    return datetime(2026, month, day, hour, minute, tzinfo=PACIFIC).astimezone(UTC)


class TestParseRunAt:
    def test_reads_hours_and_minutes(self) -> None:
        assert parse_run_at("03:30").hour == 3
        assert parse_run_at("23:59").minute == 59

    def test_rejects_malformed_times(self) -> None:
        for bad in ("3:30", "24:00", "03:60", "0330", " 03:30", "03:30:00"):
            try:
                parse_run_at(bad)
            except ValueError:
                continue
            raise AssertionError(f"{bad!r} was accepted")


class TestSlots:
    def test_utc_slot(self) -> None:
        now = datetime(2026, 11, 26, 17, 13, tzinfo=UTC)
        assert last_slot(now, RUN_AT, UTC) == datetime(2026, 11, 26, 3, 30, tzinfo=UTC)
        assert next_slot(now, RUN_AT, UTC) == datetime(2026, 11, 27, 3, 30, tzinfo=UTC)

    def test_slot_reads_the_zone_wall_clock(self) -> None:
        assert slot_on(datetime(2026, 11, 26).date(), RUN_AT, PACIFIC) == datetime(
            2026, 11, 26, 11, 30, tzinfo=UTC
        )

    def test_spring_forward_gap_runs_at_the_transition(self) -> None:
        # 2026-03-08: Pacific clocks jump from 02:00 PST to 03:00 PDT (10:00 UTC).
        slot = slot_on(datetime(2026, 3, 8).date(), parse_run_at("02:30"), PACIFIC)
        assert slot == datetime(2026, 3, 8, 10, 0, tzinfo=UTC)

    def test_fall_back_repeat_runs_at_the_first_occurrence(self) -> None:
        # 2026-11-01: 01:30 happens at 08:30 UTC (PDT) and again at 09:30 UTC (PST).
        slot = slot_on(datetime(2026, 11, 1).date(), parse_run_at("01:30"), PACIFIC)
        assert slot == datetime(2026, 11, 1, 8, 30, tzinfo=UTC)


class TestIsDueAtSlot:
    def test_no_prior_run_is_due(self) -> None:
        assert is_due_at_slot(None, _pt(26, 3, 30), RUN_AT, PACIFIC)

    def test_on_time(self) -> None:
        # Last night's run at 03:30; tonight's slot passes.
        assert not is_due_at_slot(_pt(25, 3, 30), _pt(26, 3, 29), RUN_AT, PACIFIC)
        assert is_due_at_slot(_pt(25, 3, 30), _pt(26, 3, 30), RUN_AT, PACIFIC)

    def test_slept_through_catches_up_and_returns_to_the_set_time(self) -> None:
        # The 26th's 03:30 was missed (last run the 25th); the laptop wakes at 08:15.
        assert is_due_at_slot(_pt(25, 3, 30), _pt(26, 8, 15), RUN_AT, PACIFIC)
        # After the 08:15 catch-up, the 27th's 03:30 runs again (19 h 15 m later).
        assert not is_due_at_slot(_pt(26, 8, 15), _pt(27, 3, 29), RUN_AT, PACIFIC)
        assert is_due_at_slot(_pt(26, 8, 15), _pt(27, 3, 30), RUN_AT, PACIFIC)

    def test_late_evening_catch_up_serves_the_coming_slot(self) -> None:
        # A catch-up at 21:29 is inside the next slot's window (15:30 to 03:30).
        assert not is_due_at_slot(_pt(25, 21, 29), _pt(26, 3, 30), RUN_AT, PACIFIC)
        assert is_due_at_slot(_pt(25, 21, 29), _pt(27, 3, 30), RUN_AT, PACIFIC)
        assert next_due_slot(_pt(25, 21, 29), RUN_AT, PACIFIC) == _pt(27, 3, 30)

    def test_several_missed_days_run_once(self) -> None:
        now = _pt(26, 9, 0)
        assert is_due_at_slot(_pt(20, 3, 30), now, RUN_AT, PACIFIC)
        assert not is_due_at_slot(now, now + timedelta(minutes=5), RUN_AT, PACIFIC)

    @given(
        offsets=st.lists(st.integers(min_value=1, max_value=36 * 60), min_size=1, max_size=40),
    )
    def test_two_scheduled_runs_start_more_than_the_window_apart(self, offsets: list[int]) -> None:
        # Ticks at arbitrary gaps (a minute to a day and a half, as sleep makes
        # them); each tick runs when due. Every pair of runs is > 12 h apart.
        now = _pt(1, 0, 0)
        last: datetime | None = None
        for minutes in offsets:
            now += timedelta(minutes=minutes)
            if is_due_at_slot(last, now, RUN_AT, PACIFIC):
                if last is not None:
                    assert now - last > SLOT_CLAIM_WINDOW
                    assert served_slot(now, RUN_AT, PACIFIC) != served_slot(last, RUN_AT, PACIFIC)
                last = now


class TestServedSlot:
    def test_late_run_serves_the_slot_it_follows(self) -> None:
        assert served_slot(_pt(26, 8, 15), RUN_AT, PACIFIC) == _pt(26, 3, 30)

    def test_run_within_the_window_serves_the_coming_slot(self) -> None:
        assert served_slot(_pt(25, 21, 29), RUN_AT, PACIFIC) == _pt(26, 3, 30)

    def test_tie_goes_to_the_later_slot(self) -> None:
        assert served_slot(_pt(25, 15, 30), RUN_AT, PACIFIC) == _pt(26, 3, 30)


class TestSecondsUntilTick:
    def test_cut_short_at_the_slot(self) -> None:
        now = _pt(26, 3, 10)
        assert seconds_until_tick(now, 3600.0, RUN_AT, PACIFIC) == 20 * 60 + 1

    def test_never_longer_than_the_tick(self) -> None:
        assert seconds_until_tick(_pt(26, 9, 0), 3600.0, RUN_AT, PACIFIC) == 3600.0


class TestCensusFromTheSlot:
    def test_late_census_keeps_its_weekday(self) -> None:
        # A census carried by an 08:15 catch-up; counted from its slot, the
        # census is due at the same set time a week later.
        slot = served_slot(_pt(19, 8, 15), RUN_AT, PACIFIC)
        decision = decide_census(
            enabled=True, interval_hours=WEEK, last_ran=slot, now=_pt(26, 3, 30)
        )
        assert decision.run
        from_start = decide_census(
            enabled=True, interval_hours=WEEK, last_ran=_pt(19, 8, 15), now=_pt(26, 3, 30)
        )
        assert not from_start.run


class TestScheduleWarnings:
    def test_silent_without_run_at(self) -> None:
        assert (
            schedule_warnings(run_at=None, min_interval_hours=8, default_min_interval_hours=20)
            == []
        )

    def test_silent_at_the_default_interval(self) -> None:
        assert (
            schedule_warnings(run_at="03:30", min_interval_hours=20, default_min_interval_hours=20)
            == []
        )

    def test_warns_that_the_interval_has_no_effect(self) -> None:
        (warning,) = schedule_warnings(
            run_at="03:30", min_interval_hours=8, default_min_interval_hours=20
        )
        assert "min_interval_hours (8) has no effect" in warning
