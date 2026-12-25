# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Curation stakes count a belief sessions keep being shown.

Exposure, the distinct sessions whose start context named a belief or whose
query or MCP read was served it inside the reach window, joins use and
dependents as reliance. Every test seeds exposure rows and served results of
its own.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import (
    Confidence,
    JudgeVerdictKind,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.operations.curation import CardKind, CurationCard, DuplicateVerdict
from particles.operations.curation.cards import gestures_for
from particles.operations.curation.leverage import exposure_norm, score_cards, stakes_of
from particles.store.particle_store import get_particle, insert_particle
from particles.store.session_exposure_store import (
    REPLICATION_SURFACES,
    ServedBelief,
    ServedResult,
    SessionExposure,
    ShownBelief,
    exposure_counts_since,
    record_served_result,
    record_session_exposure,
)
from particles.store.utility_store import record_utility_events


def _active(content: str, *, status: Status = Status.ACTIVE) -> Particle:
    fields: dict[str, object] = {
        "content": content,
        "confidence": Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        "uncertainty_nature": UncertaintyNature.EPISTEMIC,
        "provenance": [
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e1", snapshot_id=None)
        ],
        "asserted_by": "general-extractor:test",
        "asserted_at": datetime.now(UTC) - timedelta(days=30),
        "status": status,
    }
    if status is not Status.ACTIVE:
        fields["status_reason"] = StatusReason.EXPLICIT_RETRACTION
    return Particle(**fields)  # type: ignore[arg-type]


async def _belief(session: AsyncSession, content: str, *, uses: int = 0) -> Particle:
    belief = _active(content)
    await insert_particle(session, belief)
    now = datetime.now(UTC)
    for i in range(uses):
        await record_utility_events(session, f"{belief.id}-u{i}", {belief.id: "literal"}, now)
    await session.flush()
    return belief


async def _show(
    session: AsyncSession,
    *ids: str,
    session_id: str | None = None,
    at: datetime | None = None,
    recorded_by: str | None = None,
) -> None:
    await record_session_exposure(
        session,
        SessionExposure(
            session_id=session_id or f"s-{uuid.uuid4().hex[:8]}",
            recorded_at=at or datetime.now(UTC),
            source="startup",
            action="full",
            project_key="",
            observer_scope_applied=False,
            beliefs=[ShownBelief(particle_id=pid, shown_as="digest") for pid in ids],
        ),
        recorded_by=recorded_by,
    )
    await session.flush()


async def _shown_to(session: AsyncSession, pid: str, sessions: int) -> None:
    for _i in range(sessions):
        await _show(session, pid)


async def _serve(
    session: AsyncSession,
    pid: str,
    *,
    session_id: str | None = None,
    at: datetime | None = None,
    surface: str = "mcp:query",
) -> None:
    await record_served_result(
        session,
        ServedResult(
            surface=surface,
            session_id=session_id,
            beliefs=[ServedBelief(particle_id=pid, shown_as="listed", rank=0)],
            retrieved=1,
        ),
        served_at=at or datetime.now(UTC),
    )
    await session.flush()


def _card(kind: CardKind, *particle_ids: str) -> CurationCard:
    return CurationCard(
        kind=kind,
        particle_ids=list(particle_ids),
        diagnostic="test",
        suggested_gestures=gestures_for(kind),
    )


async def _stakes_of_card(session: AsyncSession, card: CurationCard) -> float:
    """The card's stakes, recovered from its leverage (no urgency signal is seeded)."""
    await score_cards(session, [card])
    cfg = get_config().curation
    urgency = cfg.leverage_weights.staleness_age * min(1.0, 30 / cfg.staleness_norm_days)
    return round(card.leverage / (cfg.stakes.base + urgency), 4)


class TestExposureCount:
    @pytest.mark.asyncio
    async def test_sessions_not_rows_or_results(self, db_session: AsyncSession) -> None:
        """Acceptance 3: one session counts once, whatever showed or served the belief."""
        b = await _belief(db_session, "shown twice in one session")
        await _show(db_session, b.id, session_id="s-1")
        await _show(db_session, b.id, session_id="s-1")
        for _i in range(3):
            await _serve(db_session, b.id, session_id="s-1")
        await _serve(db_session, b.id, session_id="s-2")
        await _serve(db_session, b.id)  # no session: counts once on its own
        found = await exposure_counts_since(
            db_session, datetime.now(UTC) - timedelta(days=1), recorders=["claude-code-hook"]
        )
        assert found[b.id].sessions == 3

    @pytest.mark.asyncio
    async def test_a_history_read_is_not_exposure(self, db_session: AsyncSession) -> None:
        """a clone's pages add no exposure; a reader's serve still counts."""
        cloned = await _belief(db_session, "named only by a clone")
        both = await _belief(db_session, "named by a clone and a reader")
        for surface in sorted(REPLICATION_SURFACES):
            for _i in range(3):
                await _serve(db_session, cloned.id, surface=surface)
                await _serve(db_session, both.id, surface=surface)
        await _serve(db_session, both.id, session_id="s-1")
        found = await exposure_counts_since(
            db_session, datetime.now(UTC) - timedelta(days=1), recorders=["claude-code-hook"]
        )
        assert cloned.id not in found
        assert found[both.id].sessions == 1

    @pytest.mark.asyncio
    async def test_untrusted_rows_do_not_count(self, db_session: AsyncSession) -> None:
        """Acceptance 4: a row an unknown writer recorded adds nothing."""
        b = await _belief(db_session, "shown by a stranger")
        for _i in range(20):
            await _show(db_session, b.id, recorded_by="agent:somebody-else")
        card = _card(CardKind.DUPLICATE_GROUP, b.id)
        assert await _stakes_of_card(db_session, card) == get_config().curation.stakes.floor

    @pytest.mark.asyncio
    async def test_the_window_bounds_it(self, db_session: AsyncSession) -> None:
        """Acceptance 5: a showing older than the window adds nothing."""
        b = await _belief(db_session, "shown long ago")
        old = datetime.now(UTC) - timedelta(days=get_config().curation.reach.window_days + 1)
        for _i in range(20):
            await _show(db_session, b.id, at=old)
        card = _card(CardKind.DUPLICATE_GROUP, b.id)
        assert await _stakes_of_card(db_session, card) == get_config().curation.stakes.floor


class TestExposureStakes:
    @pytest.mark.asyncio
    async def test_exposure_is_reliance(self, db_session: AsyncSession) -> None:
        """Acceptance 1: 20 sessions shown weigh what 20 sessions of use do."""
        shown = await _belief(db_session, "shown to twenty sessions")
        used = await _belief(db_session, "used in twenty sessions", uses=20)
        await _shown_to(db_session, shown.id, 20)
        a = _card(CardKind.DUPLICATE_GROUP, shown.id)
        b = _card(CardKind.DUPLICATE_GROUP, used.id)
        await score_cards(db_session, [a, b])
        assert a.leverage == b.leverage
        assert await _stakes_of_card(db_session, _card(CardKind.DUPLICATE_GROUP, shown.id)) == 1.0

    @pytest.mark.asyncio
    async def test_below_the_threshold_nothing(self, db_session: AsyncSession) -> None:
        """Acceptance 2: one session short of min_exposures takes the floor."""
        b = await _belief(db_session, "shown twice")
        await _shown_to(db_session, b.id, get_config().curation.stakes.exposure.min_exposures - 1)
        card = _card(CardKind.DUPLICATE_GROUP, b.id)
        assert await _stakes_of_card(db_session, card) == get_config().curation.stakes.floor

    def test_the_curve(self) -> None:
        """§1: zero below the threshold, then the log curve, capped at 1."""
        cfg = get_config().curation
        assert exposure_norm(2, cfg) == 0.0
        assert 0.4 < exposure_norm(3, cfg) < 0.5
        assert exposure_norm(20, cfg) == 1.0
        assert exposure_norm(134, cfg) == 1.0

    @pytest.mark.asyncio
    async def test_max_over_beliefs_and_signals(self, db_session: AsyncSession) -> None:
        """Acceptance 6: one exposed and one used belief; the card takes the larger."""
        shown = await _belief(db_session, "shown to five sessions")
        used = await _belief(db_session, "used in twenty sessions", uses=20)
        await _shown_to(db_session, shown.id, 5)
        cfg = get_config().curation
        assert stakes_of([shown.id, used.id], {used.id: 20.0}, {}, cfg, {shown.id: 5}) == 1.0
        low = stakes_of([shown.id], {}, {}, cfg, {shown.id: 5})
        assert cfg.stakes.floor < low < 1.0

    @pytest.mark.asyncio
    async def test_off_switch_reproduces_adr_0284(self, db_session: AsyncSession) -> None:
        """Acceptance 7: with exposure off the scores are exactly."""
        shown = await _belief(db_session, "shown to thirty sessions")
        used = await _belief(db_session, "used twice", uses=2)
        await _shown_to(db_session, shown.id, 30)

        def cards() -> list[CurationCard]:
            return [
                _card(CardKind.DUPLICATE_GROUP, shown.id),
                _card(CardKind.STALE, used.id),
            ]

        on = cards()
        await score_cards(db_session, on)
        get_config().curation.stakes.exposure.enabled = False
        off = cards()
        await score_cards(db_session, off)
        assert on[0].leverage > off[0].leverage
        assert on[1].leverage == off[1].leverage
        floor_card = _card(CardKind.DUPLICATE_GROUP, shown.id)
        assert await _stakes_of_card(db_session, floor_card) == get_config().curation.stakes.floor

    @pytest.mark.asyncio
    async def test_no_read_path_moves(self, db_session: AsyncSession) -> None:
        """Acceptance 8: scoring stores nothing on the belief."""
        b = await _belief(db_session, "shown to thirty sessions")
        await _shown_to(db_session, b.id, 30)
        before = await get_particle(db_session, b.id)
        await score_cards(db_session, [_card(CardKind.DUPLICATE_GROUP, b.id)])
        after = await get_particle(db_session, b.id)
        assert before is not None and after is not None
        assert after.model_dump() == before.model_dump()

    @pytest.mark.asyncio
    async def test_card_with_no_exposed_belief_keeps_its_stakes(
        self, db_session: AsyncSession
    ) -> None:
        """Acceptance 9: an unexposed card scores the same with the setting on and off."""
        b = await _belief(db_session, "never shown", uses=3)
        on = _card(CardKind.STALE, b.id)
        await score_cards(db_session, [on])
        get_config().curation.stakes.exposure.enabled = False
        off = _card(CardKind.STALE, b.id)
        await score_cards(db_session, [off])
        assert on.leverage == off.leverage

    @pytest.mark.asyncio
    async def test_the_distinct_demotion_still_applies(self, db_session: AsyncSession) -> None:
        """Acceptance 10: a DISTINCT pair is demoted after its exposure stakes."""
        a = await _belief(db_session, "side a, shown")
        b = await _belief(db_session, "side b")
        await _shown_to(db_session, a.id, 20)
        plain = _card(CardKind.DUPLICATE_PAIR, a.id, b.id)
        judged = _card(CardKind.DUPLICATE_PAIR, a.id, b.id)
        judged.verdict = DuplicateVerdict(verdict=JudgeVerdictKind.DISTINCT)
        await score_cards(db_session, [plain, judged])
        demotion = get_config().curation.duplicate_distinct_demotion
        assert judged.leverage == pytest.approx(plain.leverage * demotion, abs=1e-6)

    @pytest.mark.asyncio
    async def test_demoted_conflict_members_keep_their_exposure(
        self, db_session: AsyncSession
    ) -> None:
        """Acceptance 11: a conflict card whose members left ACTIVE reads their exposure."""
        a = _active("demoted side a", status=Status.RETRACTED)
        b = _active("demoted side b", status=Status.RETRACTED)
        await insert_particle(db_session, a)
        await insert_particle(db_session, b)
        await db_session.flush()
        await _shown_to(db_session, a.id, 20)
        card = _card(CardKind.INCONSISTENCY, a.id, b.id)
        card.inconsistency_id = "rec-1"
        await score_cards(db_session, [card])
        get_config().curation.stakes.exposure.enabled = False
        off = _card(CardKind.INCONSISTENCY, a.id, b.id)
        off.inconsistency_id = "rec-1"
        await score_cards(db_session, [off])
        assert card.leverage > off.leverage
