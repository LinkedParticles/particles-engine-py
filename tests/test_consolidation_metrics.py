# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The gauges a finished consolidation run reports."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, get_args

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.llm.usage import LLMUsage
from particles.operations.consolidation import (
    CONSOLIDATION_ACTOR,
    ConsolidationPass,
    ConsolidationReport,
)
from particles.operations.consolidation_metrics import (
    GAUGES,
    StoredRun,
    added_reading,
    record_run_metrics,
    run_readings,
    run_totals,
    stored_readings,
    sweep_readings,
)
from particles.operations.extract_budget import ExtractBudgetSummary, ExtractRound, StopReason
from particles.store.event_store import OperatorEventType, record_event


def _round() -> ExtractRound:
    return ExtractRound(
        klass="CONVERSATION",
        bounded=False,
        admitted=4,
        charged_usd=0.7,
        estimated_usd=0.8,
        worst_case_usd=4.1,
        spent_usd=0.65,
        wait_seconds=400.0,
    )


def _report(*, extract: str = "ran", budget: bool = True) -> ConsolidationReport:
    report = ConsolidationReport(
        completed_at=datetime(2026, 11, 17, 14, 39, tzinfo=UTC),
        llm_usage=LLMUsage(cost_usd=3.15),
        # A night that skipped extraction listed nothing.
        pending_total=609 if extract == "ran" else 0,
        pending_extracted=22,
        pending_remaining=587,
    )
    report.passes.append(ConsolidationPass(name="extract", status=extract))  # type: ignore[arg-type]
    if budget:
        report.extract_budget = ExtractBudgetSummary(
            budget_usd=4.0,
            limit_usd=4.0,
            spent_usd=2.81,
            rounds=[_round(), _round()],
            stopped_by="rounds",
        )
    return report


def _by_name(report: ConsolidationReport) -> dict[str, list[tuple[float, dict[str, str]]]]:
    out: dict[str, list[tuple[float, dict[str, str]]]] = {}
    for r in run_readings(report, "default"):
        out.setdefault(r.name, []).append((r.value, r.attributes))
    return out


def test_a_budgeted_run_reports_every_figure() -> None:
    got = _by_name(_report())
    assert got["particles.consolidation.backlog"] == [(587.0, {"store": "default"})]
    assert got["particles.consolidation.extracted"] == [(22.0, {"store": "default"})]
    assert got["particles.consolidation.run_cost"] == [(3.15, {"store": "default"})]
    assert got["particles.consolidation.extract_spent"] == [(2.81, {"store": "default"})]
    assert got["particles.consolidation.extract_budget"] == [(4.0, {"store": "default"})]
    assert got["particles.consolidation.extract_rounds"] == [(2.0, {"store": "default"})]
    stamp = datetime(2026, 11, 17, 14, 39, tzinfo=UTC).timestamp()
    assert got["particles.consolidation.completed_at"] == [(stamp, {"store": "default"})]
    assert set(got) <= set(GAUGES)


def test_a_run_with_a_set_time_reports_the_next_slot() -> None:
    # the dashboard's "next run" reads this gauge.
    report = _report()
    report.next_scheduled_slot = datetime(2026, 11, 18, 11, 30, tzinfo=UTC)
    got = _by_name(report)
    stamp = datetime(2026, 11, 18, 11, 30, tzinfo=UTC).timestamp()
    assert got["particles.consolidation.next_slot"] == [(stamp, {"store": "default"})]


def test_a_run_without_a_set_time_reports_no_next_slot() -> None:
    assert "particles.consolidation.next_slot" not in _by_name(_report())


def test_only_the_reason_that_stopped_the_run_reads_one() -> None:
    stops = _by_name(_report())["particles.consolidation.extract_stop"]
    assert {a["reason"] for _, a in stops} == set(get_args(StopReason))
    assert [a["reason"] for v, a in stops if v == 1.0] == ["rounds"]


def test_a_night_that_skipped_extraction_reports_no_backlog() -> None:
    # A false zero would read as a drained backlog on the dashboard.
    got = _by_name(_report(extract="skipped"))
    assert "particles.consolidation.backlog" not in got
    assert "particles.consolidation.extract_spent" not in got
    assert "particles.consolidation.run_cost" in got


def test_an_egress_refused_night_still_reports_its_backlog() -> None:
    report = _report(extract="skipped", budget=False)
    report.pending_total = 590
    report.pending_remaining = 590
    got = _by_name(report)
    assert got["particles.consolidation.backlog"] == [(590.0, {"store": "default"})]
    assert "particles.consolidation.extracted" not in got


def test_no_budget_reports_the_backlog_without_budget_figures() -> None:
    got = _by_name(_report(budget=False))
    assert got["particles.consolidation.backlog"] == [(587.0, {"store": "default"})]
    assert "particles.consolidation.extract_budget" not in got
    assert "particles.consolidation.extract_stop" not in got


class _Sink:
    def __init__(self) -> None:
        self.calls: list[tuple[float, dict[str, str] | None]] = []

    def set(self, amount: float, attributes: dict[str, str] | None = None) -> None:
        self.calls.append((amount, attributes))


def test_totals_sum_every_run_and_skip_what_is_missing() -> None:
    payloads: list[dict[str, Any]] = [
        {
            "llm_usage": {"cost_usd": 3.0},
            "extract_budget": {"spent_usd": 2.5},
            "census": {"pending_extracted": 20},
        },
        # An unpriced run, and one from before the extraction budget existed.
        {"llm_usage": {"cost_usd": None}, "census": {"pending_extracted": 14}},
        {"llm_usage": {"cost_usd": 1.25}},
    ]
    got = {r.name: r.value for r in run_totals(payloads, "default")}
    assert got == {
        "particles.consolidation.run_cost_to_date": 4.25,
        "particles.consolidation.extract_spent_to_date": 2.5,
        "particles.consolidation.extracted_to_date": 34.0,
    }


_RAN = [{"name": "extract", "status": "ran"}]
_SKIPPED = [{"name": "extract", "status": "skipped(extraction off)"}]
NOW = datetime(2026, 11, 17, 14, 39, tzinfo=UTC)


def _run(
    n: int,
    *,
    actor: str = CONSOLIDATION_ACTOR,
    backlog: int = 0,
    passes: list[dict[str, str]] = _RAN,
    days_ago: float = 1.0,
    cost: float = 1.0,
) -> StoredRun:
    return StoredRun(
        event_id=f"e{n}",
        actor=actor,
        occurred_at=NOW - timedelta(days=days_ago),
        payload={
            "passes": passes,
            "census": {"pending_backlog": backlog},
            "llm_usage": {"cost_usd": cost},
            "extract_budget": {"spent_usd": cost / 2},
        },
    )


def test_added_counts_arrivals_since_the_previous_listed_run() -> None:
    earlier = [
        _run(1, backlog=500, days_ago=2),
        # An audit, a night that skipped extraction: passed over.
        _run(2, actor="audit", backlog=0, days_ago=1.5),
        _run(3, backlog=0, passes=_SKIPPED, days_ago=1),
    ]
    got = added_reading(_report(), earlier, "default")
    assert got[0].name == "particles.consolidation.added"
    assert got[0].value == 109.0  # 609 listed now, 500 left then


def test_a_refused_night_counts_as_a_listing() -> None:
    earlier = [_run(1, backlog=400, days_ago=2), _run(2, backlog=450, passes=_SKIPPED)]
    assert added_reading(_report(), earlier, "default")[0].value == 159.0


def test_the_first_run_reports_no_arrivals() -> None:
    assert added_reading(_report(), [], "default") == []
    assert added_reading(_report(), [_run(1, actor="audit", backlog=9)], "default") == []
    assert added_reading(_report(extract="skipped"), [_run(1, backlog=9)], "default") == []


def test_stored_readings_window_the_spend_and_skip_this_run_for_arrivals() -> None:
    report = _report()
    report.event_id = "e3"
    runs = [
        _run(1, backlog=550, days_ago=40, cost=10.0),
        _run(2, backlog=580, days_ago=1, cost=2.0),
        _run(3, backlog=587, days_ago=0, cost=4.0),
    ]
    got = {r.name: r.value for r in stored_readings(report, runs, "default", NOW)}
    assert got["particles.consolidation.added"] == 29.0  # 609 - 580, not its own 587
    assert got["particles.consolidation.run_cost_to_date"] == 16.0
    assert got["particles.consolidation.run_cost_30d"] == 6.0
    assert got["particles.consolidation.extract_spent_30d"] == 3.0
    assert "particles.consolidation.extracted_30d" not in got


def test_without_its_own_record_a_run_reports_no_arrivals() -> None:
    names = {r.name for r in stored_readings(_report(), [_run(1, backlog=5)], "default", NOW)}
    assert "particles.consolidation.added" not in names
    assert "particles.consolidation.run_cost_30d" in names


async def _seed_run(session: AsyncSession, cost: float, spent: float, read: int) -> str:
    event = await record_event(
        session,
        actor=CONSOLIDATION_ACTOR,
        event_type=OperatorEventType.CONSOLIDATION_RUN,
        payload={
            "passes": _RAN,
            "llm_usage": {"cost_usd": cost},
            "extract_budget": {"spent_usd": spent},
            "census": {"pending_extracted": read, "pending_backlog": 600},
        },
    )
    return event.event_id


async def test_record_sets_each_gauge_with_totals_from_the_store(
    db_session: AsyncSession,
) -> None:
    await _seed_run(db_session, 3.0, 2.5, 20)
    report = _report()
    report.completed_at = datetime.now(UTC)
    report.event_id = await _seed_run(db_session, 2.0, 1.5, 10)
    sinks = {name: _Sink() for name in GAUGES}
    await record_run_metrics(db_session, report, "default", gauges=sinks)  # type: ignore[arg-type]
    assert sinks["particles.consolidation.backlog"].calls == [(587.0, {"store": "default"})]
    assert sinks["particles.consolidation.added"].calls == [(9.0, {"store": "default"})]
    assert sinks["particles.consolidation.run_cost_to_date"].calls == [(5.0, {"store": "default"})]
    assert sinks["particles.consolidation.run_cost_30d"].calls == [(5.0, {"store": "default"})]
    assert sinks["particles.consolidation.extracted_to_date"].calls == [
        (30.0, {"store": "default"})
    ]
    assert len(sinks["particles.consolidation.extract_stop"].calls) == len(get_args(StopReason))


async def test_a_metrics_fault_never_fails_the_run(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    # A missing gauge: logged, not raised.
    with caplog.at_level(logging.WARNING, logger="particles.operations.consolidation_metrics"):
        await record_run_metrics(db_session, _report(), "default", gauges={})
    assert "consolidation metrics were not recorded" in caplog.text


async def test_the_default_gauges_take_every_reading(db_session: AsyncSession) -> None:
    # The OTel API without an SDK: no-op gauges, but every name must exist.
    await record_run_metrics(db_session, _report(), "default")


def _night(
    update: tuple[int, int] | None = None, census: tuple[int, int, int] | None = None
) -> dict[str, Any]:
    """A stored run payload: the update sweep's (run, left) and the census's
    (candidates, run, cleared), each ``None`` when that pass did not run."""
    passes = []
    block: dict[str, Any] = {}
    if update is not None:
        passes.append({"name": "reconcile_updates", "status": "ran"})
        block |= {"update_probes_run": update[0], "update_not_reached": update[1]}
    if census is not None:
        passes.append({"name": "census", "status": "ran"})
        block |= {
            "contradiction_candidate_pairs": census[0],
            "contradiction_probes_run": census[1],
            "contradiction_previously_cleared": census[2],
        }
    else:
        passes.append({"name": "census", "status": "skipped(weekly)"})
        block["skipped"] = "weekly"
    return {"passes": passes, "census": block}


def _values(readings: list[Any], name: str) -> dict[str, float]:
    return {r.attributes["sweep"]: r.value for r in readings if r.name.endswith(name)}


def test_a_capped_update_sweep_counts_its_streak_across_nights() -> None:
    earlier = [_night(update=(40, 0)), _night(update=(100, 10)), _night(update=(100, 30))]
    out = sweep_readings(_night(update=(100, 5)), earlier, "default")
    assert _values(out, "probes_run") == {"update": 100}
    assert _values(out, "probes_left") == {"update": 5}
    assert _values(out, "capped_streak") == {"update": 3}


def test_a_night_the_sweep_skipped_neither_breaks_nor_extends_the_streak() -> None:
    earlier = [_night(update=(100, 10)), _night(), _night(update=(100, 30))]
    out = sweep_readings(_night(update=(100, 5)), earlier, "default")
    assert _values(out, "capped_streak") == {"update": 3}


def test_a_sweep_that_finished_reads_a_zero_streak() -> None:
    out = sweep_readings(_night(update=(5, 0)), [_night(update=(100, 9))], "default")
    assert _values(out, "capped_streak") == {"update": 0}


def test_the_census_is_read_only_on_its_own_nights_and_cleared_pairs_are_not_left() -> None:
    assert _values(sweep_readings(_night(), [], "default"), "probes_left") == {}
    out = sweep_readings(_night(census=(1000, 200, 300)), [], "default")
    assert _values(out, "probes_left") == {"census": 500}


def test_every_sweep_gauge_is_declared() -> None:
    for name in ("probes_run", "probes_left", "capped_streak"):
        assert f"particles.consolidation.{name}" in GAUGES


def test_the_reconcile_sweep_reads_candidates_beyond_its_probes() -> None:
    night = {
        "passes": [{"name": "reconcile", "status": "ran"}],
        "census": {"reconcile_candidate_pairs": 80, "reconcile_probes_run": 50},
    }
    out = sweep_readings(night, [], "default")
    assert _values(out, "probes_left") == {"reconcile": 30}
    assert _values(out, "capped_streak") == {"reconcile": 1}


def _stored(event_id: str, actor: str, day: int, payload: dict[str, Any]) -> StoredRun:
    return StoredRun(event_id, actor, datetime(2026, 12, day, 11, 30, tzinfo=UTC), payload)


def test_stored_readings_count_the_streak_over_this_actors_runs_in_time_order() -> None:
    report = ConsolidationReport(event_id="tonight", actor=CONSOLIDATION_ACTOR)
    runs = [
        _stored("tonight", CONSOLIDATION_ACTOR, 4, _night(update=(100, 7))),
        # An interactive audit that finished between capped nights is another
        # actor's run: it neither breaks nor extends the streak.
        _stored("audit", "audit", 3, _night(update=(5, 0))),
        _stored("d3", CONSOLIDATION_ACTOR, 3, _night(update=(100, 9))),
        _stored("d1", CONSOLIDATION_ACTOR, 1, _night(update=(40, 0))),
        _stored("d2", CONSOLIDATION_ACTOR, 2, _night(update=(100, 4))),
    ]
    out = stored_readings(report, runs, "default", datetime(2026, 12, 4, 12, tzinfo=UTC))
    assert _values(out, "capped_streak") == {"update": 3}
    assert _values(out, "probes_left") == {"update": 7}
