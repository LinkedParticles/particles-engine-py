# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Gauges describing the store, reported to the metrics pipeline.

``particles quality`` prints the store's state once. An operator watching the
store over weeks reads a dashboard instead, so the engine's daemon reads the
same report on a schedule (``daemon.store_metrics_minutes``) and sets one gauge
per figure here. A panel and the command read one function,
:func:`~particles.operations.quality.get_quality_report`, so they cannot
disagree.

:func:`store_readings` is the pure half: the report in, the readings out.
:func:`record_store_metrics` gathers the report and sets the gauges through the
OTel API, which is a no-op until ``setup_observability`` installs a provider.
Recording never raises: a metrics fault is logged and the next tick tries again.

A labelled gauge keeps each label set's last value until it is set again, so
every gauge with a ``status`` or ``kind`` label is set for every known value,
zero included. Otherwise a status that empties, or a kind whose last card is
closed, would go on reading its old count. For the same reason a label set this
process reported before and a later read no longer carries (the curation
gauges, once the store keeps no collection) is set to zero (:func:`cleared`).
"""

from __future__ import annotations

import logging

from opentelemetry import metrics
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.schema import QualityReport
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.operations.consolidation_metrics import Gauge, Reading
from particles.operations.curation.cards import CardKind
from particles.operations.quality import get_quality_report

log = logging.getLogger(__name__)

#: Each gauge's name, unit and description. A braced unit is an annotation the
#: Prometheus translation drops, so the exported name is the gauge name with
#: dots as underscores (``particles_store_particles``); ``s`` adds ``_seconds``.
GAUGES: dict[str, tuple[str, str]] = {
    "particles.store.read_at": ("s", "Unix time the store figures were read"),
    "particles.store.particles": ("{particle}", "Particles by status"),
    "particles.store.active_by_calibration": (
        "{particle}",
        "ACTIVE particles by the source of their stored confidence",
    ),
    "particles.store.active_without_embedding": (
        "{particle}",
        "ACTIVE particles with no stored embedding, which semantic query cannot reach",
    ),
    "particles.store.structured_claims": (
        "{particle}",
        "ACTIVE particles carrying a structured-claim annotation",
    ),
    "particles.store.corpus_entries": ("{entry}", "Corpus entries"),
    "particles.store.snapshots": ("{snapshot}", "Corpus snapshots by extraction status"),
    "particles.store.snapshots_held_refused": (
        "{snapshot}",
        "Pending snapshots held because the extraction model refused them",
    ),
    "particles.store.subjects": ("{subject}", "Subjects"),
    "particles.store.subjects_without_particles": (
        "{subject}",
        "Subjects with no ACTIVE particle",
    ),
    "particles.store.llm_spend": (
        "{USD}",
        "List-price LLM cost summed over the store's recorded runs",
    ),
    "particles.curation.cards": (
        "{card}",
        "Open curation cards by kind and state: awake (offered), dormant (no session "
        "reached their beliefs) or on_request (listed only when the kind is asked for)",
    ),
    "particles.curation.collection_built_at": (
        "s",
        "Unix time the newest stored curation collection was built",
    ),
    "particles.curation.rulings": (
        "{card}",
        "Curation cards the operator ruled on in the precision window, by kind and "
        "outcome (acted or dismissed)",
    ),
}

#: The snapshot extraction states the report counts.
SNAPSHOT_STATES = ("PENDING", "IN_PROGRESS", "COMPLETE", "FAILED")

#: The card states of ``particles.curation.cards``.
CARD_STATES = ("awake", "dormant", "on_request")

#: The ruling outcomes of ``particles.curation.rulings``: the two that decide
#: a card, which are the terms of its precision, named as the precision
#: report's fields.
RULING_OUTCOMES = ("acted", "dismissed")


def _labelled(
    name: str, label: str, known: tuple[str, ...], counts: dict[str, int], base: dict[str, str]
) -> list[Reading]:
    """One reading per known value, zero when absent, plus any value not known."""
    values = list(known) + sorted(set(counts) - set(known))
    return [Reading(name, float(counts.get(v, 0)), {**base, label: v}) for v in values]


def store_readings(report: QualityReport, store: str) -> list[Reading]:
    """The gauge values one quality report gives (pure).

    The curation gauges are reported only when the report carries them: a
    store with no stored collection, or with nothing to measure precision
    over, leaves them unset rather than reporting zeros it never counted.
    """
    base = {"store": store}
    calibration = {b.source: b.count for b in report.calibration}
    snapshots = {
        "PENDING": report.snapshots_pending,
        "IN_PROGRESS": report.snapshots_in_progress,
        "COMPLETE": report.snapshots_complete,
        "FAILED": report.snapshots_failed,
    }
    statuses = report.particles_by_status or {
        Status.ACTIVE.value: report.active_particles,
        Status.INCONSISTENCY.value: report.inconsistency_particles,
    }
    out = [
        Reading("particles.store.read_at", report.generated_at.timestamp(), base),
        *_labelled(
            "particles.store.particles",
            "status",
            tuple(s.value for s in Status),
            statuses,
            base,
        ),
        *_labelled(
            "particles.store.active_by_calibration",
            "source",
            tuple(s.value for s in CalibrationSource),
            calibration,
            base,
        ),
        Reading(
            "particles.store.active_without_embedding",
            float(report.active_without_embedding),
            base,
        ),
        Reading("particles.store.structured_claims", float(report.structured_claims), base),
        Reading("particles.store.corpus_entries", float(report.total_entries), base),
        *_labelled("particles.store.snapshots", "status", SNAPSHOT_STATES, snapshots, base),
        Reading(
            "particles.store.snapshots_held_refused", float(report.snapshots_held_refused), base
        ),
        Reading("particles.store.subjects", float(report.total_subjects), base),
        Reading(
            "particles.store.subjects_without_particles",
            float(report.subjects_without_particles),
            base,
        ),
    ]
    if report.llm_spend is not None:
        out.append(Reading("particles.store.llm_spend", report.llm_spend.cost_usd, base))
    out += _queue_readings(report, base)
    out += _ruling_readings(report, base)
    return out


def _queue_readings(report: QualityReport, base: dict[str, str]) -> list[Reading]:
    queue = report.curation_queue
    if queue is None:
        return []
    kinds = tuple(k.value for k in CardKind)
    by_state = {"awake": queue.awake, "dormant": queue.dormant, "on_request": queue.on_request}
    out: list[Reading] = []
    if queue.built_at is not None:
        out.append(
            Reading("particles.curation.collection_built_at", queue.built_at.timestamp(), base)
        )
    for state in CARD_STATES:
        out += _labelled(
            "particles.curation.cards", "kind", kinds, by_state[state], {**base, "state": state}
        )
    return out


def _ruling_readings(report: QualityReport, base: dict[str, str]) -> list[Reading]:
    precision = report.curation_precision
    if precision is None:
        return []
    kinds = tuple(k.value for k in CardKind)
    out: list[Reading] = []
    for outcome in RULING_OUTCOMES:
        counts = {k.kind: int(getattr(k, outcome)) for k in precision.kinds}
        out += _labelled(
            "particles.curation.rulings", "kind", kinds, counts, {**base, "outcome": outcome}
        )
    return out


def cleared(previous: set[ReadingKey], readings: list[Reading]) -> list[Reading]:
    """Zero readings for each label set reported before and missing now (pure).

    A gauge keeps a label set's last value until it is set again, so a figure
    that stops being reported (the curation gauges, once the store keeps no
    collection) would otherwise read its old value for good.
    """
    now = {reading_key(r) for r in readings}
    return [Reading(name, 0.0, dict(attrs)) for name, attrs in sorted(previous - now)]


ReadingKey = tuple[str, tuple[tuple[str, str], ...]]


def reading_key(reading: Reading) -> ReadingKey:
    return reading.name, tuple(sorted(reading.attributes.items()))


#: Every label set this process has reported, so a later read can clear one.
_reported: set[ReadingKey] = set()

_gauges: dict[str, Gauge] = {}


def _default_gauges() -> dict[str, Gauge]:
    if not _gauges:
        meter = metrics.get_meter("particles.store")
        for name, (unit, description) in GAUGES.items():
            _gauges[name] = meter.create_gauge(name, unit=unit, description=description)
    return _gauges


async def record_store_metrics(
    session: AsyncSession, store: str, *, gauges: dict[str, Gauge] | None = None
) -> int:
    """Read the quality report and set the store's gauges; returns how many were set.

    Logs and returns 0 if anything goes wrong: a metrics fault never stops the
    daemon task, which tries again on its next tick.
    """
    try:
        report = await get_quality_report(session)
        readings = store_readings(report, store)
        sink = gauges if gauges is not None else _default_gauges()
        for reading in readings + cleared(_reported, readings):
            sink[reading.name].set(reading.value, reading.attributes)
        _reported.update(reading_key(r) for r in readings)
    except Exception:  # noqa: BLE001 — telemetry never fails the task
        log.warning("store metrics were not recorded", exc_info=True)
        return 0
    return len(readings)


__all__ = [
    "CARD_STATES",
    "GAUGES",
    "RULING_OUTCOMES",
    "SNAPSHOT_STATES",
    "cleared",
    "reading_key",
    "record_store_metrics",
    "store_readings",
]
