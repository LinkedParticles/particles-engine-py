# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The seam guard (``tests/_seam_guard.py``) and the fixture order it caught."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from tests._seam_guard import SeamGuard
from tests.test_update_supersession import bow  # noqa: F401 — a fixture


def test_a_replaced_function_is_named_and_put_back() -> None:
    from particles.ingest import pipeline

    real = pipeline._has_contradiction_signal
    guard = SeamGuard()
    guard.record()
    assert guard.restore_leaks() == []

    pipeline._has_contradiction_signal = AsyncMock()  # type: ignore[method-assign]
    try:
        assert guard.restore_leaks() == [
            "particles.ingest.pipeline._has_contradiction_signal (left as AsyncMock)"
        ]
        assert pipeline._has_contradiction_signal is real
        assert guard.restore_leaks() == []
    finally:
        pipeline._has_contradiction_signal = real  # type: ignore[method-assign]


def test_a_mock_present_when_recorded_is_not_the_baseline() -> None:
    """A module first seen with a seam already patched records nothing for it."""
    from particles.ingest import pipeline

    real = pipeline._has_contradiction_signal
    with patch.object(pipeline, "_has_contradiction_signal", AsyncMock()):
        guard = SeamGuard()
        guard.record()
    assert pipeline._has_contradiction_signal is real
    assert guard.restore_leaks() == []
    recorded = {(name, attr) for name, _, attr, _ in guard._slots}
    assert ("particles.ingest.pipeline", "_has_contradiction_signal") not in recorded
    assert ("particles.ingest.pipeline", "_has_update_signal") in recorded


def _mixed_undo_stacks(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The 2026-12 leak: a ``patch`` context around a yield, then ``monkeypatch``.

    ``monkeypatch`` exists before the fixture (an autouse fixture asked for it),
    so the fixture's ``patch`` exits first and ``monkeypatch`` then restores the
    mock it saw when the test patched over it.
    """
    from particles.ingest import pipeline

    def fixture() -> Generator[None, None, None]:
        with patch.object(pipeline, "_has_contradiction_signal", AsyncMock()):
            yield

    gen = fixture()
    next(gen)
    monkeypatch.setattr(pipeline, "_has_contradiction_signal", AsyncMock())
    next(gen, None)  # the fixture tears down first
    monkeypatch.undo()  # then monkeypatch, restoring the fixture's mock
    return pipeline._has_contradiction_signal


def test_mixed_undo_stacks_leak_and_the_guard_catches_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from particles.ingest import pipeline

    real = pipeline._has_contradiction_signal
    guard = SeamGuard()
    guard.record()
    try:
        assert _mixed_undo_stacks(monkeypatch) is not real
        assert guard.restore_leaks() == [
            "particles.ingest.pipeline._has_contradiction_signal (left as AsyncMock)"
        ]
    finally:
        pipeline._has_contradiction_signal = real  # type: ignore[method-assign]


@pytest.fixture
def real_probes() -> tuple[Any, Any]:
    """The probes as they stand before ``bow`` patches them."""
    from particles.ingest import pipeline

    return pipeline._has_contradiction_signal, pipeline._has_update_signal


def test_bow_shares_the_test_undo_stack(
    real_probes: tuple[Any, Any],
    bow: AsyncMock,  # noqa: F811 — the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``bow`` patches through ``monkeypatch``, so a test's own patch unwinds in order."""
    from particles.ingest import pipeline

    real_signal, real_update = real_probes
    assert pipeline._has_update_signal is bow
    monkeypatch.setattr(pipeline, "_has_contradiction_signal", AsyncMock())
    monkeypatch.undo()
    assert pipeline._has_contradiction_signal is real_signal
    assert pipeline._has_update_signal is real_update
