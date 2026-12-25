# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Wikidata class cache, its fill and its readers.

Covers the cache store's round trip, the authority's ``wbgetentities`` reading
(missing and redirected items, a failed batch) against a mocked
``particles_client``, the fill's counts and cap, the coverage read, the
effective class handed to display readers, and the consolidation pass. The
pure reading is in ``tests/test_subject_class.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.schema import Confidence, ExternalRef, Particle, Subject, UncertaintyNature
from particles.core.scoring.confidence import CalibrationSource
from particles.core.subject_class import CacheState, ClassCacheEntry
from particles.ingest.authorities import wikidata
from particles.operations import subject_classes
from particles.operations.subject_classes import (
    class_coverage,
    class_display_names,
    effective_classes_by_id,
    fill_subject_classes,
    read_subject_classes,
    render_class_fill_line,
    with_effective_class,
)
from particles.render.markdown import build_subject_naming
from particles.store.particle_store import insert_particle
from particles.store.subject_store import insert_subject
from particles.store.wikidata_cache import get_labels, set_label
from particles.store.wikidata_class_cache import (
    get_class_entries,
    put_class_entry,
    touch_class_entry,
)
from tests._capped_http import set_capped_responses

NOW = datetime(2026, 12, 15, tzinfo=UTC)


def _subject(
    name: str, qid: str | None, confidence: float = 1.0, cls: str | None = None
) -> Subject:
    refs = [ExternalRef(namespace="wikidata", id=qid, confidence=confidence)] if qid else []
    return Subject(
        canonical_name=name,
        created_at=NOW,
        asserted_by="test",
        external_ids=refs,
        subject_class=cls,
    )


def _entry(
    qid: str, classes: tuple[str, ...] = ("Q5",), *, revision: int = 1, age: float = 1
) -> ClassCacheEntry:
    return ClassCacheEntry(
        qid=qid,
        classes=classes,
        revision_id=revision,
        state=CacheState.OK,
        fetched_at=datetime.now(UTC) - timedelta(days=age),
    )


def _claim(subject_id: str) -> Particle:
    return Particle(
        content="A claim about the subject.",
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test-agent",
        subject_ids=[subject_id],
    )


async def _add(session: AsyncSession, *subjects: Subject, claims: bool = True) -> None:
    for s in subjects:
        await insert_subject(session, s)
        if claims:
            await insert_particle(session, _claim(s.id))
    await session.commit()


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


async def test_cache_round_trip_and_touch(db_session: AsyncSession) -> None:
    await put_class_entry(db_session, _entry("Q42", ("Q5", "Q215627"), revision=9))
    await db_session.commit()
    got = await get_class_entries(db_session, ["Q42", "Q1"])
    assert set(got) == {"Q42"}
    assert got["Q42"].classes == ("Q5", "Q215627")
    assert got["Q42"].revision_id == 9
    later = datetime.now(UTC) + timedelta(days=3)
    await touch_class_entry(db_session, "Q42", later)
    await put_class_entry(db_session, _entry("Q42", ("Q515",), revision=10))
    await db_session.commit()
    assert (await get_class_entries(db_session))["Q42"].classes == ("Q515",)


# ---------------------------------------------------------------------------
# The authority's fetch
# ---------------------------------------------------------------------------


class _NoWaitLimiter:
    async def acquire(self) -> None:
        return None


def _response(payload: dict[str, Any]) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json = MagicMock(return_value=payload)
    resp.raise_for_status = MagicMock()
    return resp


def _client(*responses: MagicMock) -> AsyncMock:
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    set_capped_responses(client, side_effect=list(responses))
    return client


def _p31(*qids: str) -> dict[str, Any]:
    return {
        "P31": [
            {
                "mainsnak": {"snaktype": "value", "datavalue": {"value": {"id": q}}},
                "rank": "normal",
            }
            for q in qids
        ]
    }


async def test_fetch_reads_classes_missing_and_redirected_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wikidata, "_wikidata_limiter", _NoWaitLimiter)
    payload = {
        "entities": {
            "Q42": {"id": "Q42", "lastrevid": 77, "claims": _p31("Q5")},
            "Q404": {"id": "Q404", "missing": ""},
            "Q2": {
                "id": "Q2",
                "lastrevid": 5,
                "claims": _p31("Q515"),
                "redirects": {"from": "Q1", "to": "Q2"},
            },
        }
    }
    client = _client(_response(payload))
    with patch("particles.ingest.authorities.wikidata.particles_client", return_value=client):
        got = await wikidata.fetch_item_classes(["Q42", "Q404", "Q1"])
    assert got["Q42"].classes == ("Q5",)
    assert got["Q42"].revision_id == 77
    assert got["Q404"].state == CacheState.GONE
    assert got["Q1"].state == CacheState.GONE
    assert "Q2" not in got


async def test_fetch_failed_batch_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wikidata, "_wikidata_limiter", _NoWaitLimiter)
    failing = _response({})
    failing.raise_for_status = MagicMock(side_effect=RuntimeError("boom"))
    client = _client(failing)
    with patch("particles.ingest.authorities.wikidata.particles_client", return_value=client):
        assert await wikidata.fetch_item_classes(["Q42"]) == {}


async def test_labels_of_a_redirected_item_are_kept_under_the_asked_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wikidata, "_wikidata_limiter", _NoWaitLimiter)
    payload = {
        "entities": {
            "Q2": {
                "id": "Q2",
                "labels": {"en": {"value": "city"}},
                "redirects": {"from": "Q1", "to": "Q2"},
            }
        }
    }
    client = _client(_response(payload))
    with patch("particles.ingest.authorities.wikidata.particles_client", return_value=client):
        assert await wikidata.fetch_item_labels(["Q1"]) == {"Q1": "city"}


# ---------------------------------------------------------------------------
# The fill
# ---------------------------------------------------------------------------


class _FakeAuthority:
    def __init__(self, classes: dict[str, ClassCacheEntry], labels: dict[str, str]) -> None:
        self.classes = classes
        self.labels = labels
        self.asked_classes: list[str] = []
        self.asked_labels: list[str] = []

    async def fetch_item_classes(self, qids: Sequence[str]) -> dict[str, ClassCacheEntry]:
        self.asked_classes.extend(qids)
        return {q: self.classes[q] for q in qids if q in self.classes}

    async def fetch_item_labels(self, qids: Sequence[str]) -> dict[str, str]:
        self.asked_labels.extend(qids)
        return {q: self.labels[q] for q in qids if q in self.labels}


def _fake(monkeypatch: pytest.MonkeyPatch, fake: _FakeAuthority) -> None:
    monkeypatch.setattr(subject_classes.authority, "fetch_item_classes", fake.fetch_item_classes)
    monkeypatch.setattr(subject_classes.authority, "fetch_item_labels", fake.fetch_item_labels)


async def test_fill_fetches_missing_rows_then_labels(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _add(db_session, _subject("Douglas Adams", "Q42"), _subject("Low", "Q7", 0.1))
    fake = _FakeAuthority({"Q42": _entry("Q42")}, {"Q5": "human"})
    _fake(monkeypatch, fake)
    run = await fill_subject_classes(db_session)
    await db_session.commit()
    assert fake.asked_classes == ["Q42"]  # Q7's link is below the floor
    # The class item the fetch named is labelled in the same run.
    assert fake.asked_labels == ["Q5"]
    assert (run.fetched, run.labels_fetched, run.left) == (1, 1, 0)
    assert await get_labels(db_session, ["Q5"]) == {"Q5": "human"}
    run2 = await fill_subject_classes(db_session)
    assert "fetched 0" in render_class_fill_line(run2)


async def test_fill_counts_unchanged_changed_gone_and_failed(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    subjects = [_subject(f"S{i}", f"Q{i}") for i in (1, 2, 3, 4)]
    await _add(db_session, *subjects)
    for qid in ("Q1", "Q2", "Q3", "Q4"):
        await put_class_entry(db_session, _entry(qid, revision=1, age=200))
    await set_label(db_session, "Q5", "human")
    await db_session.commit()
    gone = ClassCacheEntry(qid="Q3", state=CacheState.GONE, fetched_at=datetime.now(UTC))
    fake = _FakeAuthority(
        {
            "Q1": _entry("Q1", revision=1, age=0),
            "Q2": _entry("Q2", ("Q515",), revision=2, age=0),
            "Q3": gone,
        },
        {},
    )
    _fake(monkeypatch, fake)
    run = await fill_subject_classes(db_session)
    await db_session.commit()
    assert (run.unchanged, run.changed, run.gone, run.failed) == (1, 1, 1, 1)
    cache = await get_class_entries(db_session)
    assert cache["Q2"].classes == ("Q515",)
    assert cache["Q3"].state == CacheState.GONE
    # The failed refetch keeps the old, expired row.
    assert cache["Q4"].classes == ("Q5",)


async def test_fill_cap_leaves_the_rest(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _add(db_session, *[_subject(f"S{i}", f"Q{i}") for i in range(1, 4)])
    fake = _FakeAuthority({f"Q{i}": _entry(f"Q{i}") for i in range(1, 4)}, {})
    _fake(monkeypatch, fake)
    run = await fill_subject_classes(db_session, cap=2)
    assert run.fetched == 2 and run.left == 1


# ---------------------------------------------------------------------------
# Readers and coverage
# ---------------------------------------------------------------------------


async def test_effective_class_for_display_readers(db_session: AsyncSession) -> None:
    linked = _subject("Douglas Adams", "Q42")
    stored = _subject("Coin", "Q41207", cls="nmo:Coin")
    await _add(db_session, linked, stored)
    await put_class_entry(db_session, _entry("Q42"))
    await put_class_entry(db_session, _entry("Q41207", ("Q11",)))
    await set_label(db_session, "Q5", "human")
    await db_session.commit()
    readings = await read_subject_classes(db_session, [linked, stored])
    assert readings[linked.id].effective == "wd:Q5"
    assert readings[stored.id].effective == "nmo:Coin"
    assert readings[stored.id].wikidata == "wd:Q11"
    shown = {
        s.id: s.subject_class for s in await with_effective_class(db_session, [linked, stored])
    }
    assert shown == {linked.id: "wd:Q5", stored.id: "nmo:Coin"}
    assert await effective_classes_by_id(db_session, [linked.id]) == {linked.id: "wd:Q5"}
    assert await class_display_names(db_session, ["wd:Q5", "nmo:Coin"]) == {
        "wd:Q5": "human (wd:Q5)",
        "nmo:Coin": "nmo:Coin",
    }


def test_a_wikidata_class_never_qualifies_a_display_name() -> None:
    a = _subject("Mercury", "Q308", cls="wd:Q634")
    b = _subject("Mercury", "Q925", cls="wd:Q11344")
    b = b.model_copy(update={"description": "chemical element"})
    naming = build_subject_naming([a, b])
    assert "Q11344" not in naming.display_name(b)


async def test_coverage_counts_reasons(db_session: AsyncSession) -> None:
    classed = _subject("A", "Q1")
    unfetched = _subject("B", "Q2")
    below = _subject("C", "Q3", 0.1)
    internal = _subject("D", "Q4")
    no_claims = _subject("E", "Q5")
    await _add(db_session, classed, unfetched, below, internal)
    await _add(db_session, no_claims, claims=False)
    await put_class_entry(db_session, _entry("Q1", age=120))
    await put_class_entry(db_session, _entry("Q4", ("Q4167410",)))
    await db_session.commit()
    coverage = await class_coverage(db_session)
    assert coverage.linked == 4
    assert coverage.effective_classed == 1
    assert coverage.wikidata_classed == 1
    assert coverage.internal == 1
    assert coverage.served_expired == 1
    assert coverage.unclassed_by_reason == {"below_floor": 1, "not_fetched": 1}
    assert coverage.by_class == {"wd:Q5": 1}


# ---------------------------------------------------------------------------
# The consolidation pass
# ---------------------------------------------------------------------------


async def test_consolidation_pass_records_the_fill_and_skips_on_refusal(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from particles.egress import EgressRefused
    from particles.operations import consolidation

    await _add(db_session, _subject("Douglas Adams", "Q42"))
    fake = _FakeAuthority({"Q42": _entry("Q42")}, {})
    _fake(monkeypatch, fake)
    report: Any = SimpleNamespace(subject_classes=None)
    assert await consolidation._pass_subject_classes(db_session, report) == 0
    assert report.subject_classes.fetched == 1
    assert report.subject_classes.payload()["fetched"] == 1

    async def refused(_qids: Sequence[str]) -> dict[str, ClassCacheEntry]:
        raise EgressRefused("www.wikidata.org", 443, "test", "none")

    monkeypatch.setattr(subject_classes.authority, "fetch_item_classes", refused)
    await put_class_entry(db_session, _entry("Q42", age=400))
    await db_session.commit()
    with pytest.raises(consolidation._EgressSkip):
        await consolidation._pass_subject_classes(db_session, report)
