# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The gauges describing the store (particles/operations/store_metrics.py)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.schema import (
    CalibrationBucket,
    CurationPrecision,
    CurationPrecisionKind,
    CurationQueueCounts,
    QualityReport,
)
from particles.core.status import Status
from particles.operations.curation.cards import CardKind
from particles.operations.store_metrics import (
    CARD_STATES,
    GAUGES,
    RULING_OUTCOMES,
    cleared,
    reading_key,
    record_store_metrics,
    store_readings,
)

_AT = datetime(2026, 12, 8, 1, 8, tzinfo=UTC)


def _report(**kwargs: object) -> QualityReport:
    fields: dict[str, object] = {
        "generated_at": _AT,
        "active_particles": 100,
        "inconsistency_particles": 3,
        "particles_by_status": {"ACTIVE": 100, "INCONSISTENCY": 3, "PROVENANCE_STALE": 7},
        "calibration": [CalibrationBucket(source="EXTRACTOR_DIRECT", count=100, fraction=1.0)],
        "extractor_direct_fraction": 1.0,
        "total_entries": 4,
        "snapshots_pending": 2,
        "snapshots_in_progress": 0,
        "snapshots_complete": 9,
        "snapshots_failed": 1,
        "total_subjects": 12,
        "subjects_without_particles": 5,
    }
    fields.update(kwargs)
    return QualityReport(**fields)  # type: ignore[arg-type]


def _values(report: QualityReport) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    return {
        (r.name, tuple(sorted(r.attributes.items()))): r.value
        for r in store_readings(report, "default")
    }


def _get(
    values: dict[tuple[str, tuple[tuple[str, str], ...]], float], name: str, **labels: str
) -> float:
    return values[(name, tuple(sorted({"store": "default", **labels}.items())))]


def test_every_reading_names_a_declared_gauge() -> None:
    report = _report(
        curation_queue=CurationQueueCounts(built_at=_AT, awake={"inconsistency": 1}),
        curation_precision=CurationPrecision(since=_AT, until=_AT),
    )
    assert {r.name for r in store_readings(report, "default")} <= set(GAUGES)


def test_every_status_is_reported_and_an_empty_one_reads_zero() -> None:
    values = _values(_report())
    assert _get(values, "particles.store.particles", status="ACTIVE") == 100
    assert _get(values, "particles.store.particles", status="PROVENANCE_STALE") == 7
    # A status that empties must read 0, not keep the gauge's last value.
    for status in Status:
        assert (
            "particles.store.particles",
            (("status", status.value), ("store", "default")),
        ) in values
    assert _get(values, "particles.store.particles", status="RETRACTED") == 0


def test_a_status_the_sdk_does_not_know_is_still_reported() -> None:
    report = _report(particles_by_status={"ACTIVE": 1, "SOMETHING_NEW": 2})
    assert _get(_values(report), "particles.store.particles", status="SOMETHING_NEW") == 2


def test_snapshot_states_and_store_figures() -> None:
    values = _values(_report())
    assert _get(values, "particles.store.snapshots", status="PENDING") == 2
    assert _get(values, "particles.store.snapshots", status="IN_PROGRESS") == 0
    assert _get(values, "particles.store.snapshots", status="FAILED") == 1
    assert _get(values, "particles.store.subjects_without_particles") == 5
    assert _get(values, "particles.store.read_at") == _AT.timestamp()
    assert _get(values, "particles.store.active_by_calibration", source="HUMAN_REVIEW") == 0


def test_curation_gauges_are_unset_without_a_collection() -> None:
    names = {r.name for r in store_readings(_report(), "default")}
    assert not any(n.startswith("particles.curation.") for n in names)
    assert "particles.store.llm_spend" not in names


def test_cards_by_kind_and_state_zero_filled() -> None:
    queue = CurationQueueCounts(
        built_at=_AT,
        reach_applied=True,
        awake={"uncited_url": 20},
        dormant={"inconsistency": 2286},
        on_request={"demotion": 334},
    )
    values = _values(_report(curation_queue=queue))
    assert _get(values, "particles.curation.cards", kind="inconsistency", state="dormant") == 2286
    assert _get(values, "particles.curation.cards", kind="inconsistency", state="awake") == 0
    assert _get(values, "particles.curation.cards", kind="demotion", state="on_request") == 334
    assert _get(values, "particles.curation.collection_built_at") == _AT.timestamp()
    cards = [
        r
        for r in store_readings(_report(curation_queue=queue), "default")
        if r.name == "particles.curation.cards"
    ]
    assert len(cards) == len(CardKind) * len(CARD_STATES)


def test_rulings_by_kind_and_outcome() -> None:
    kind = CurationPrecisionKind(
        kind="inconsistency",
        offered=44,
        acted=36,
        dismissed=8,
        snoozed=0,
        open=0,
        expired=0,
        precision=36 / 44,
        acted_means="a real conflict",
        dismissed_means="not a conflict",
    )
    precision = CurationPrecision(since=_AT, until=_AT, kinds=[kind])
    values = _values(_report(curation_precision=precision))
    assert _get(values, "particles.curation.rulings", kind="inconsistency", outcome="acted") == 36
    assert (
        _get(values, "particles.curation.rulings", kind="inconsistency", outcome="dismissed") == 8
    )
    assert _get(values, "particles.curation.rulings", kind="demotion", outcome="acted") == 0
    assert set(RULING_OUTCOMES) == {"acted", "dismissed"}


def test_a_label_set_no_longer_reported_is_cleared() -> None:
    with_queue = store_readings(
        _report(curation_queue=CurationQueueCounts(dormant={"inconsistency": 2286})), "default"
    )
    without = store_readings(_report(), "default")
    zeros = cleared({reading_key(r) for r in with_queue}, without)
    assert zeros and all(r.value == 0.0 for r in zeros)
    assert {r.name for r in zeros} == {"particles.curation.cards"}
    # Nothing to clear when the same label sets are reported again.
    assert cleared({reading_key(r) for r in without}, without) == []


class _Sink:
    def __init__(self) -> None:
        self.calls: list[tuple[float, dict[str, str] | None]] = []

    def set(self, amount: float, attributes: dict[str, str] | None = None) -> None:
        self.calls.append((amount, attributes))


@pytest.mark.asyncio
async def test_record_sets_the_gauges_from_the_store(db_session: AsyncSession) -> None:
    sinks = {name: _Sink() for name in GAUGES}
    count = await record_store_metrics(db_session, "default", gauges=dict(sinks))
    assert count > 0
    active = [
        a for v, a in sinks["particles.store.particles"].calls if a and a["status"] == "ACTIVE"
    ]
    assert active == [{"store": "default", "status": "ACTIVE"}]


@pytest.mark.asyncio
async def test_record_logs_and_carries_on_when_it_fails(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    class _Broken:
        def set(self, amount: float, attributes: dict[str, str] | None = None) -> None:
            raise RuntimeError("exporter down")

    with caplog.at_level(logging.WARNING, logger="particles.operations.store_metrics"):
        count = await record_store_metrics(
            db_session, "default", gauges={name: _Broken() for name in GAUGES}
        )
    assert count == 0
    assert "store metrics were not recorded" in caplog.text
