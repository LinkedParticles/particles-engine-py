# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Gauges a finished consolidation run reports to the metrics pipeline.

The run record (the ``CONSOLIDATION_RUN`` event) holds every figure, but an
operator watching a backlog drain over weeks reads a dashboard, not the event
log. At the end of each run the shell sets one gauge per figure here; the
OpenTelemetry SDK exports each gauge's last value until the next run sets it
again, so a panel shows the latest run and its history.

:func:`run_readings` and :func:`run_totals` are the pure half: the report and
the stored run records in, the readings out. :func:`record_run_metrics` gathers
the records and sets the gauges through the OTel API, which is a no-op until
``setup_observability`` installs a provider. Recording never fails the run: the
run record is already written, and a metrics fault is logged.

The ``*_to_date`` gauges are running totals over every stored run record, so a
panel can read "spent since a date" as the rise of a value that survives an
engine restart (a counter would restart from zero under a new instance label).
The ``*_30d`` gauges sum the runs that finished in the 30 days up to this one,
which a panel cannot derive from the running totals until it holds 30 days of
them. ``added`` is how many snapshots joined the backlog since the previous run
that listed it, read from that run's record.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol, get_args

from opentelemetry import metrics
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.validity import ensure_utc
from particles.operations.extract_budget import StopReason
from particles.store.event_store import OperatorEventType, list_events_in_range

if TYPE_CHECKING:
    from particles.operations.consolidation import ConsolidationReport

log = logging.getLogger(__name__)

#: Each gauge's name, unit and description. A braced unit is an annotation the
#: Prometheus translation drops, so the exported name is the gauge name with
#: dots as underscores (``particles_consolidation_backlog``); ``s`` adds the
#: ``_seconds`` suffix. The 0/1 stop gauge has no unit, since ``1`` on a gauge
#: would add ``_ratio``.
GAUGES: dict[str, tuple[str, str]] = {
    "particles.consolidation.completed_at": ("s", "Unix time the run finished"),
    "particles.consolidation.next_slot": (
        "s",
        "Unix time of the set time the next scheduled run is due at (consolidation.run_at)",
    ),
    "particles.consolidation.backlog": (
        "{snapshot}",
        "Pending snapshots left after the run's extraction pass",
    ),
    "particles.consolidation.extracted": ("{snapshot}", "Snapshots the run extracted"),
    "particles.consolidation.run_cost": ("{USD}", "List-price LLM cost of the whole run"),
    "particles.consolidation.extract_spent": (
        "{USD}",
        "List-price spend of the extraction pass under its budget",
    ),
    "particles.consolidation.extract_budget": ("{USD}", "The extraction pass's nightly budget"),
    "particles.consolidation.extract_rounds": ("{round}", "Extraction rounds the run ran"),
    "particles.consolidation.run_cost_to_date": (
        "{USD}",
        "List-price LLM cost summed over every stored run record, audits included",
    ),
    "particles.consolidation.extract_spent_to_date": (
        "{USD}",
        "Extraction-pass spend summed over every stored run record, audits included",
    ),
    "particles.consolidation.extracted_to_date": (
        "{snapshot}",
        "Snapshots extracted, summed over every stored run record, audits included",
    ),
    "particles.consolidation.added": (
        "{snapshot}",
        "Snapshots that joined the backlog since the previous run listed it, less any "
        "that left it unextracted (replaced by a later generation, failed, or held)",
    ),
    "particles.consolidation.run_cost_30d": (
        "{USD}",
        "List-price LLM cost of the stored runs that finished in the 30 days up to "
        "this run, audits included",
    ),
    "particles.consolidation.extract_spent_30d": (
        "{USD}",
        "Extraction-pass spend of the stored runs that finished in the 30 days up to "
        "this run, audits included",
    ),
    "particles.consolidation.extract_stop": (
        "",
        "1 for the reason the extraction pass stopped, 0 for every other reason",
    ),
    "particles.consolidation.probes_run": ("{probe}", "Probes a capped sweep ran this run"),
    "particles.consolidation.probes_left": (
        "{pair}",
        "Qualifying pairs a capped sweep left unprobed this run (its cap stopped it first)",
    ),
    "particles.consolidation.capped_streak": (
        "{run}",
        "Consecutive runs, this one included, in which the sweep left pairs unprobed; "
        "a run in which the sweep did not run neither breaks nor extends the streak",
    ),
    "particles.consolidation.island_subject_share": (
        "",
        "Share of the subject graph's subjects outside its main body",
    ),
    "particles.consolidation.new_subject_island_rate_30d": (
        "",
        "Share of the subjects first placed in the 30 days up to this run that were "
        "first placed on an island, deleted subjects counted back",
    ),
    "particles.consolidation.load_bearing_10plus": (
        "{belief}",
        "Beliefs whose removal strands a region of 10 or more beliefs from the main body",
    ),
    "particles.consolidation.regions_with_admitted_candidate": (
        "{region}",
        "Stranded regions an admitted stitch rung found a link for",
    ),
}

#: The capped sweeps whose run record says how much work their cap left
#: behind. ``update`` is the update sweep
#: (``consolidation.max_update_probes``), ``reconcile`` the contradiction sweep
#: over new claims (``consolidation.max_reconcile_probes``), ``census`` the
#: weekly contradiction census, which samples by design.
SWEEPS = ("update", "reconcile", "census")


@dataclass(frozen=True)
class Reading:
    """One gauge value with its attributes."""

    name: str
    value: float
    attributes: dict[str, str]


@dataclass(frozen=True)
class StoredRun:
    """One stored ``CONSOLIDATION_RUN`` record, as the readings need it."""

    event_id: str
    actor: str
    occurred_at: datetime
    payload: Mapping[str, Any]


#: The trailing window the ``*_30d`` gauges sum over.
WINDOW = timedelta(days=30)


class Gauge(Protocol):
    """The one call a gauge sink needs: the OTel gauge, or a test double."""

    def set(self, amount: float, attributes: dict[str, str] | None = None) -> None: ...


def run_readings(report: ConsolidationReport, store: str) -> list[Reading]:
    """The gauge values one finished run reports.

    The extraction figures are reported only when the extraction pass ran,
    so a night that skipped it (extraction off, a degraded provider) leaves
    the previous night's backlog on the graph instead of a false zero. The
    backlog alone is also reported when the pass listed snapshots it could not
    read (the egress policy refused the endpoint). The budget figures are
    reported only when a budget is set.
    """
    base = {"store": store}
    out: list[Reading] = []
    if report.completed_at is not None:
        out.append(
            Reading("particles.consolidation.completed_at", report.completed_at.timestamp(), base)
        )
    # written only when a set time is configured.
    if report.next_scheduled_slot is not None:
        out.append(
            Reading(
                "particles.consolidation.next_slot", report.next_scheduled_slot.timestamp(), base
            )
        )
    usage = report.llm_usage
    if usage is not None and usage.cost_usd is not None:
        out.append(Reading("particles.consolidation.run_cost", usage.cost_usd, base))
    # A night the egress policy refused still listed its backlog: report it.
    if _listed(report):
        out.append(
            Reading("particles.consolidation.backlog", float(report.pending_remaining), base)
        )
    out.extend(graph_readings(report, store))
    if not _extract_ran(report):
        return out
    out.append(Reading("particles.consolidation.extracted", float(report.pending_extracted), base))
    summary = report.extract_budget
    if summary is None:
        return out
    out.append(Reading("particles.consolidation.extract_spent", summary.spent_usd, base))
    out.append(Reading("particles.consolidation.extract_budget", summary.budget_usd, base))
    out.append(Reading("particles.consolidation.extract_rounds", float(len(summary.rounds)), base))
    # Every reason, so the one that stopped this run is the only 1: a gauge
    # keeps each attribute set's last value, and a reason set to 1 on an
    # earlier night would otherwise still read 1.
    for reason in get_args(StopReason):
        out.append(
            Reading(
                "particles.consolidation.extract_stop",
                1.0 if reason == summary.stopped_by else 0.0,
                {**base, "reason": reason},
            )
        )
    return out


def graph_readings(report: ConsolidationReport, store: str) -> list[Reading]:
    """The subject graph's gauges, from the run record's ``graph`` key.

    Nothing is reported for a run that wrote no snapshot, so a night the pass
    was off or failed leaves the previous night's values. The island rate is
    reported only once a subject has been first placed in the window.
    """
    graph = report.graph
    if graph is None:
        return []
    base = {"store": store}
    out = [
        Reading("particles.consolidation.island_subject_share", graph.island_subject_share, base),
        Reading(
            "particles.consolidation.load_bearing_10plus", float(graph.load_bearing_10plus), base
        ),
        Reading(
            "particles.consolidation.regions_with_admitted_candidate",
            float(graph.regions_with_admitted_candidate),
            base,
        ),
    ]
    if graph.new_subject_island_rate_30d is not None:
        out.append(
            Reading(
                "particles.consolidation.new_subject_island_rate_30d",
                graph.new_subject_island_rate_30d,
                base,
            )
        )
    return out


def _extract_ran(report: ConsolidationReport) -> bool:
    return any(p.name == "extract" and p.status == "ran" for p in report.passes)


def _listed(report: ConsolidationReport) -> bool:
    """Whether the run listed its backlog (extraction ran, or was refused)."""
    return _extract_ran(report) or report.pending_total > 0


def _listed_backlog(payload: Mapping[str, Any]) -> float | None:
    """The backlog a stored run left, or ``None`` when it listed none.

    Mirrors :func:`_listed` on the record: the extract pass ran, or the census
    still carries a backlog (a refused night). A run that skipped extraction
    records a backlog of zero it never measured.
    """
    census = payload.get("census")
    backlog = _number(census, "pending_backlog")
    passes = payload.get("passes")
    ran = isinstance(passes, list) and any(
        isinstance(p, Mapping) and p.get("name") == "extract" and p.get("status") == "ran"
        for p in passes
    )
    return backlog if ran or backlog > 0 else None


def added_reading(
    report: ConsolidationReport, earlier: Sequence[StoredRun], store: str
) -> list[Reading]:
    """Snapshots that joined the backlog since the previous run listed it.

    The previous run is the latest earlier record by the same actor that
    listed its backlog, so an interactive audit (its own actor) and a night
    that skipped extraction are passed over. This run's listing, less what that
    run left, is the net arrival: a snapshot that left the backlog without
    being extracted (a later generation replaced it, it failed for good, or a
    refusal hold set it aside) is subtracted, so a night can read below its
    true arrivals, or below zero. Nothing is reported for the first run, or
    when this run listed nothing.
    """
    if not _listed(report):
        return []
    for run in reversed(earlier):
        if run.actor != report.actor:
            continue
        previous = _listed_backlog(run.payload)
        if previous is None:
            continue
        added = float(report.pending_total) - previous
        return [Reading("particles.consolidation.added", added, {"store": store})]
    return []


def _number(block: object, key: str) -> float:
    if isinstance(block, Mapping):
        value = block.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    return 0.0


def _pass_ran(payload: Mapping[str, Any], name: str) -> bool:
    passes = payload.get("passes")
    return isinstance(passes, list) and any(
        isinstance(p, Mapping) and p.get("name") == name and p.get("status") == "ran"
        for p in passes
    )


def sweep_work(payload: Mapping[str, Any], sweep: str) -> tuple[float, float] | None:
    """A stored run's (probes run, pairs left unprobed) for one capped sweep.

    ``None`` when the sweep did not run that night: the update sweep rides the
    ``reconcile_updates`` pass, the reconcile sweep the ``reconcile`` pass, and
    the census runs weekly, so a night it skipped has no reading. Pairs a
    ledger verdict already cleared are not left behind.
    """
    census = payload.get("census")
    if not isinstance(census, Mapping):
        return None
    if sweep == "update":
        if not _pass_ran(payload, "reconcile_updates"):
            return None
        return _number(census, "update_probes_run"), _number(census, "update_not_reached")
    if sweep == "reconcile":
        if not _pass_ran(payload, "reconcile"):
            return None
        run = _number(census, "reconcile_probes_run")
        return run, max(0.0, _number(census, "reconcile_candidate_pairs") - run)
    if census.get("skipped") or not _pass_ran(payload, "census"):
        return None
    run = _number(census, "contradiction_probes_run")
    cleared = _number(census, "contradiction_previously_cleared")
    return run, max(0.0, _number(census, "contradiction_candidate_pairs") - run - cleared)


def sweep_readings(
    own: Mapping[str, Any], earlier: Sequence[Mapping[str, Any]], store: str
) -> list[Reading]:
    """Each capped sweep's work this run, and how many runs running it was capped.

    ``earlier`` is the same actor's earlier payloads, oldest first. The streak
    is the operator's alarm: a cap that stops a sweep one night is a budget
    working; a cap that stops it every night is a sweep that never finishes,
    which no single run record says.
    """
    out: list[Reading] = []
    for sweep in SWEEPS:
        work = sweep_work(own, sweep)
        if work is None:
            continue
        attrs = {"store": store, "sweep": sweep}
        run, left = work
        out.append(Reading("particles.consolidation.probes_run", run, attrs))
        out.append(Reading("particles.consolidation.probes_left", left, attrs))
        streak = 0
        if left > 0:
            streak = 1
            for payload in reversed(earlier):
                prior = sweep_work(payload, sweep)
                if prior is None:
                    continue
                if prior[1] <= 0:
                    break
                streak += 1
        out.append(Reading("particles.consolidation.capped_streak", float(streak), attrs))
    return out


def run_totals(
    payloads: Iterable[Mapping[str, Any]], store: str, *, window: bool = False
) -> list[Reading]:
    """Sums over stored ``CONSOLIDATION_RUN`` payloads.

    A missing block or an unpriced (null) figure adds nothing: the total is a
    lower bound when a run was unpriced, as the run record itself says.
    With ``window`` the payloads are the trailing window's, and the readings
    are the ``*_30d`` gauges, which carry no snapshot count; otherwise they are
    every stored run's, as the ``*_to_date`` gauges.
    """
    cost = spent = extracted = 0.0
    for payload in payloads:
        cost += _number(payload.get("llm_usage"), "cost_usd")
        spent += _number(payload.get("extract_budget"), "spent_usd")
        extracted += _number(payload.get("census"), "pending_extracted")
    base = {"store": store}
    if window:
        return [
            Reading("particles.consolidation.run_cost_30d", cost, base),
            Reading("particles.consolidation.extract_spent_30d", spent, base),
        ]
    return [
        Reading("particles.consolidation.run_cost_to_date", cost, base),
        Reading("particles.consolidation.extract_spent_to_date", spent, base),
        Reading("particles.consolidation.extracted_to_date", extracted, base),
    ]


def stored_readings(
    report: ConsolidationReport, runs: Sequence[StoredRun], store: str, now: datetime
) -> list[Reading]:
    """The readings drawn from the stored run records, this run's included."""
    earlier = [r for r in runs if r.event_id != report.event_id]
    if report.event_id is None or len(earlier) == len(runs):
        # This run's own record is not among them: no earlier run can be told
        # apart from it, so the arrival count is not reported.
        added: list[Reading] = []
    else:
        added = added_reading(report, earlier, store)
    since = now - WINDOW
    recent = (r.payload for r in runs if r.occurred_at >= since)
    own = next((r for r in runs if r.event_id == report.event_id), None)
    sweeps = (
        sweep_readings(
            own.payload,
            [
                r.payload
                for r in sorted(earlier, key=lambda r: r.occurred_at)
                if r.actor == report.actor and r.occurred_at <= own.occurred_at
            ],
            store,
        )
        if own is not None
        else []
    )
    return (
        added
        + run_totals((r.payload for r in runs), store)
        + run_totals(recent, store, window=True)
        + sweeps
    )


_gauges: dict[str, Gauge] = {}


def _default_gauges() -> dict[str, Gauge]:
    if not _gauges:
        meter = metrics.get_meter("particles.consolidation")
        for name, (unit, description) in GAUGES.items():
            _gauges[name] = meter.create_gauge(name, unit=unit, description=description)
    return _gauges


async def record_run_metrics(
    session: AsyncSession,
    report: ConsolidationReport,
    store: str,
    *,
    gauges: dict[str, Gauge] | None = None,
) -> None:
    """Set the run's gauges; log and carry on if anything goes wrong."""
    try:
        events = await list_events_in_range(session, event_type=OperatorEventType.CONSOLIDATION_RUN)
        runs = [
            StoredRun(e.event_id, e.actor, ensure_utc(e.occurred_at), e.payload)
            for e in events
            if e.payload is not None
        ]
        now = ensure_utc(report.completed_at) if report.completed_at else datetime.now(UTC)
        readings = run_readings(report, store) + stored_readings(report, runs, store, now)
        sink = gauges if gauges is not None else _default_gauges()
        for reading in readings:
            sink[reading.name].set(reading.value, reading.attributes)
    except Exception:  # noqa: BLE001 — telemetry never fails the run
        log.warning("consolidation metrics were not recorded", exc_info=True)
