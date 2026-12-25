# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the utility-evidence store (idempotent per-session events)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from particles.config import UtilityConfig, reset_config
from particles.store.utility_store import (
    SOURCE_EXPLICIT,
    clear_utility_events,
    configured_explicit_weight,
    configured_press_weight,
    explicit_credit_key,
    explicit_weight_warnings,
    get_reinforcement_parts,
    get_reinforcement_scores,
    record_explicit_utility_event,
    record_utility_events,
)

_NOW = datetime(2026, 7, 1, tzinfo=UTC)


@pytest.mark.asyncio
async def test_record_and_score_single_session(db_session: object) -> None:
    await record_utility_events(
        db_session,  # type: ignore[arg-type]
        "sess-1",
        {"p-a": "literal", "p-b": "behavioural"},
        observed_at=_NOW,
    )
    scores = await get_reinforcement_scores(
        db_session,  # type: ignore[arg-type]
        ["p-a", "p-b", "p-c"],
        30.0,
        now=_NOW,
    )
    assert math.isclose(scores["p-a"], 1.0, abs_tol=1e-9)
    assert math.isclose(scores["p-b"], 1.0, abs_tol=1e-9)
    # A belief with no events is absent (caller treats as 0.0 → neutral).
    assert "p-c" not in scores


@pytest.mark.asyncio
async def test_re_mining_same_session_is_idempotent(db_session: object) -> None:
    await record_utility_events(db_session, "sess-1", {"p-a": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
    await record_utility_events(db_session, "sess-1", {"p-a": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
    scores = await get_reinforcement_scores(db_session, ["p-a"], 30.0, now=_NOW)  # type: ignore[arg-type]
    # Re-mining replaces, not duplicates: one event, reinforcement ~1.0.
    assert math.isclose(scores["p-a"], 1.0, abs_tol=1e-9)


@pytest.mark.asyncio
async def test_distinct_sessions_accumulate(db_session: object) -> None:
    await record_utility_events(db_session, "sess-1", {"p-a": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
    await record_utility_events(db_session, "sess-2", {"p-a": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
    scores = await get_reinforcement_scores(db_session, ["p-a"], 30.0, now=_NOW)  # type: ignore[arg-type]
    # Acted on in two distinct sessions → reinforcement ~2.0.
    assert math.isclose(scores["p-a"], 2.0, abs_tol=1e-9)


@pytest.mark.asyncio
async def test_recency_weighting(db_session: object) -> None:
    await record_utility_events(
        db_session,  # type: ignore[arg-type]
        "old",
        {"p-a": "literal"},
        observed_at=_NOW - timedelta(days=30),
    )
    scores = await get_reinforcement_scores(db_session, ["p-a"], 30.0, now=_NOW)  # type: ignore[arg-type]
    assert math.isclose(scores["p-a"], 0.5, abs_tol=1e-9)


@pytest.mark.asyncio
async def test_clear_removes_all(db_session: object) -> None:
    await record_utility_events(db_session, "sess-1", {"p-a": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
    removed = await clear_utility_events(db_session)  # type: ignore[arg-type]
    assert removed == 1
    scores = await get_reinforcement_scores(db_session, ["p-a"], 30.0, now=_NOW)  # type: ignore[arg-type]
    assert scores == {}


class TestExplicitChannel:
    """the second utility channel and its isolation from the miner."""

    @pytest.mark.asyncio
    async def test_explicit_credit_carries_its_channel_weight(self, db_session: object) -> None:
        await record_explicit_utility_event(db_session, "p-a", "explicit:op:2026-07-01", _NOW)  # type: ignore[arg-type]
        scores = await get_reinforcement_scores(
            db_session,  # type: ignore[arg-type]
            ["p-a"],
            30.0,
            now=_NOW,
            explicit_weight=25.0,
        )
        assert math.isclose(scores["p-a"], 25.0, abs_tol=1e-9)

    @pytest.mark.asyncio
    async def test_same_key_twice_is_one_credit(self, db_session: object) -> None:
        key = explicit_credit_key("cli:memory-useful", _NOW)
        assert await record_explicit_utility_event(db_session, "p-a", key, _NOW) is True  # type: ignore[arg-type]
        assert await record_explicit_utility_event(db_session, "p-a", key, _NOW) is False  # type: ignore[arg-type]
        scores = await get_reinforcement_scores(
            db_session,  # type: ignore[arg-type]
            ["p-a"],
            30.0,
            now=_NOW,
            explicit_weight=25.0,
        )
        assert math.isclose(scores["p-a"], 25.0, abs_tol=1e-9)

    @pytest.mark.asyncio
    async def test_distinct_days_accumulate(self, db_session: object) -> None:
        later = _NOW + timedelta(days=1)
        await record_explicit_utility_event(  # type: ignore[arg-type]
            db_session, "p-a", explicit_credit_key("op", _NOW), _NOW
        )
        await record_explicit_utility_event(  # type: ignore[arg-type]
            db_session, "p-a", explicit_credit_key("op", later), later
        )
        scores = await get_reinforcement_scores(
            db_session,  # type: ignore[arg-type]
            ["p-a"],
            30.0,
            now=later,
            explicit_weight=25.0,
        )
        # Two credits, the older decayed by one day — repeated endorsement over
        # time is genuine signal, which is what the daily key permits.
        assert scores["p-a"] > 25.0

    @pytest.mark.asyncio
    async def test_credit_key_is_per_principal(self, db_session: object) -> None:
        # Two interfaces are rate-limited independently.
        assert explicit_credit_key("cli:memory-useful", _NOW) != explicit_credit_key(
            "http:/memory/useful", _NOW
        )

    @pytest.mark.asyncio
    async def test_re_mining_cannot_destroy_an_explicit_credit(self, db_session: object) -> None:
        """The hazard scoped delete exists to prevent.

        The miner clears a session's rows before re-inserting. An unscoped delete
        would take an explicit credit filed under a colliding key with it.
        """
        collide = "sess-1"
        await record_explicit_utility_event(db_session, "p-a", collide, _NOW)  # type: ignore[arg-type]
        await record_utility_events(db_session, collide, {"p-b": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
        await record_utility_events(db_session, collide, {"p-b": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
        scores = await get_reinforcement_scores(
            db_session,  # type: ignore[arg-type]
            ["p-a"],
            30.0,
            now=_NOW,
            explicit_weight=25.0,
        )
        assert math.isclose(scores["p-a"], 25.0, abs_tol=1e-9)

    @pytest.mark.asyncio
    async def test_clear_can_scope_to_one_channel(self, db_session: object) -> None:
        await record_utility_events(db_session, "sess-1", {"p-a": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
        await record_explicit_utility_event(db_session, "p-a", "explicit:op:2026-07-01", _NOW)  # type: ignore[arg-type]
        assert await clear_utility_events(db_session, source=SOURCE_EXPLICIT) == 1  # type: ignore[arg-type]
        scores = await get_reinforcement_scores(db_session, ["p-a"], 30.0, now=_NOW)  # type: ignore[arg-type]
        assert math.isclose(scores["p-a"], 1.0, abs_tol=1e-9)


@pytest.mark.asyncio
async def test_scores_chunk_an_id_set_past_the_in_clause_limit(
    db_session: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More ids than one ``IN`` clause holds are scored across batches.

    A digest passes every ACTIVE belief id; past SQLite's bound-variable limit a
    single ``IN (...)`` fails with ``too many SQL variables``. The chunk size is
    lowered so the test spans several batches without inserting 33k rows.
    """
    from particles.store import utility_store

    monkeypatch.setattr(utility_store, "_IN_CHUNK", 2)
    await record_utility_events(
        db_session,  # type: ignore[arg-type]
        "sess-1",
        {"p-a": "literal", "p-c": "literal", "p-e": "literal"},
        observed_at=_NOW,
    )
    await record_utility_events(db_session, "sess-2", {"p-e": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
    scores = await get_reinforcement_scores(
        db_session,  # type: ignore[arg-type]
        ["p-a", "p-b", "p-c", "p-d", "p-e"],
        30.0,
        now=_NOW,
    )
    assert set(scores) == {"p-a", "p-c", "p-e"}
    assert math.isclose(scores["p-e"], 2.0, abs_tol=1e-9)


def _write_config(tmp_path: object, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    from pathlib import Path

    path = Path(str(tmp_path)) / "config.yaml"
    path.write_text(body)
    monkeypatch.setenv("PARTICLES_CONFIG", str(path))
    reset_config()


class TestPressAsTargetLift:
    """the press weight is derived from the target lift and the default λ."""

    def test_default_derives_from_the_target_and_lambda(self) -> None:
        assert math.isclose(configured_explicit_weight(), math.expm1(0.09 / 0.065))
        held = configured_press_weight()
        assert held is not None
        assert math.isclose(0.011 * math.log1p(held(0.011)), 0.09)

    def test_retuning_lambda_moves_the_weight_not_the_lift(
        self, tmp_path: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_config(tmp_path, monkeypatch, "utility:\n  default:\n    rank_lift: 0.02\n")
        assert math.isclose(0.02 * math.log1p(configured_explicit_weight()), 0.09)
        assert explicit_weight_warnings() == []

    def test_pinned_weight_is_used_as_set_and_warned(
        self, tmp_path: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_config(tmp_path, monkeypatch, "utility:\n  explicit_weight: 25\n")
        assert configured_explicit_weight() == 25.0
        assert configured_press_weight() is None
        [warning] = explicit_weight_warnings()
        assert "explicit_target_lift" in warning
        assert "0.212" in warning  # 0.065·ln 26 at the default λ

    def test_both_keys_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="not both"):
            UtilityConfig.model_validate({"explicit_weight": 25, "explicit_target_lift": 0.09})

    def test_either_key_alone_loads(self) -> None:
        assert UtilityConfig.model_validate({"explicit_weight": 25}).explicit_weight == 25
        assert UtilityConfig.model_validate({"explicit_target_lift": 0.1}).explicit_weight is None

    @pytest.mark.asyncio
    async def test_parts_keep_the_channels_apart(self, db_session: object) -> None:
        await record_utility_events(db_session, "sess-1", {"p-a": "literal"}, observed_at=_NOW)  # type: ignore[arg-type]
        await record_explicit_utility_event(db_session, "p-a", "explicit:op:2026-07-01", _NOW)  # type: ignore[arg-type]
        parts = await get_reinforcement_parts(db_session, ["p-a"], 30.0, now=_NOW)  # type: ignore[arg-type]
        assert parts == {"p-a": (pytest.approx(1.0), pytest.approx(1.0))}
        scores = await get_reinforcement_scores(db_session, ["p-a"], 30.0, now=_NOW)  # type: ignore[arg-type]
        assert math.isclose(scores["p-a"], 1.0 + configured_explicit_weight())

    @pytest.mark.asyncio
    async def test_a_press_can_be_counted_once(self, db_session: object) -> None:
        # The graph view's reading: each press is one use.
        await record_explicit_utility_event(db_session, "p-a", "explicit:op:2026-07-01", _NOW)  # type: ignore[arg-type]
        scores = await get_reinforcement_scores(
            db_session,  # type: ignore[arg-type]
            ["p-a"],
            30.0,
            now=_NOW,
            explicit_weight=1.0,
        )
        assert math.isclose(scores["p-a"], 1.0)
