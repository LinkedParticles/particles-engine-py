# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The held-claim probe and the decision under the lock (``operations/_quarantine.py``)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.operations._quarantine import HeldSearch, cleared_by_probe, probe_held_search

_T0 = datetime(2026, 11, 1, tzinfo=UTC)


def _claim(
    content: str,
    *,
    source: CalibrationSource,
    held: bool,
    at: datetime,
    by: str = "agent:claude-code",
) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.8, calibration_source=source),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by=by,
        asserted_at=at,
        status=Status.PROVENANCE_STALE if held else Status.ACTIVE,
        status_reason=StatusReason.CONFLICT_PENDING if held else None,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e", snapshot_id="s")
        ],
    )


def _search(nearest: Particle | None) -> HeldSearch:
    return HeldSearch(
        embedding=None,
        watermark=None,
        neighbourhood=frozenset({nearest.id} if nearest else ()),
        exclude=frozenset(),
        nearest=nearest,
    )


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Record every contradiction-probe call, answering NO."""
    from particles.ingest import pipeline

    seen: list[tuple[str, str]] = []

    async def signal(a: str, b: str) -> bool | None:
        seen.append((a, b))
        return False

    monkeypatch.setattr(pipeline, "_has_contradiction_signal", signal)
    return seen


@pytest.mark.asyncio
async def test_one_agents_own_later_claim_is_not_asked(asked: list[tuple[str, str]]) -> None:
    """The write path asks such a pair the update question first.

    A NO from the contradiction probe alone would return the held claim
    beside the value it replaces, so the pair is left unasked and held.
    """
    agent = CalibrationSource.AGENT_ASSERTED
    older = _claim("The user lives in Boston.", source=agent, held=False, at=_T0)
    newer = _claim("The user lives in Denver.", source=agent, held=True, at=_T0 + timedelta(days=3))

    out = await probe_held_search(newer, _search(older))

    assert asked == []
    assert (out.asked, out.probe, out.decided_by) == (False, None, None)
    assert not cleared_by_probe(older, out)


@pytest.mark.asyncio
async def test_an_extracted_pair_is_asked_and_a_no_clears_that_claim_only(
    asked: list[tuple[str, str]],
) -> None:
    from particles.ingest.pipeline import reconcile_probe_stamp

    extractor = CalibrationSource.EXTRACTOR_DIRECT
    near = _claim("The design note has been approved.", source=extractor, held=False, at=_T0)
    held = _claim("The design note covers the registry.", source=extractor, held=True, at=_T0)
    other = _claim("The design note is still a draft.", source=extractor, held=False, at=_T0)

    out = await probe_held_search(held, _search(near))

    assert asked == [(held.content, near.content)]
    assert (out.asked, out.probe, out.decided_by) == (True, False, str(reconcile_probe_stamp()))
    assert cleared_by_probe(near, out)
    assert not cleared_by_probe(other, out)
    assert not cleared_by_probe(None, out)


@pytest.mark.asyncio
async def test_no_claim_chosen_asks_nothing(asked: list[tuple[str, str]]) -> None:
    held = _claim("x", source=CalibrationSource.EXTRACTOR_DIRECT, held=True, at=_T0)
    gathered = _search(None)
    assert await probe_held_search(held, gathered) is gathered
    assert asked == []
