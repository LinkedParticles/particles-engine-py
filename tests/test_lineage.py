# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The one lookup for what replaced a retired claim.

Four layers: the pure decision over plain values; the lineage table against
the enums and the event vocabulary it names; the store gather, fed by the
real writers so a renamed payload key fails here; and the ``LINEAGE_GAP``
lint finding.
"""

from __future__ import annotations

import ast
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from particles.core.lineage import (
    LINEAGE_EVENT_TYPES,
    LINEAGE_ROUTES,
    Lineage,
    LineageBasis,
    LineageEvent,
    decide_successors,
    promises_successor,
    route_for,
)
from particles.core.schema import Confidence, Particle, UncertaintyNature
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.store.event_store import EventRefKind, OperatorEventType, record_event
from particles.store.particle_store import insert_particle, update_particle_status
from tests.test_agent_write_operator import (  # noqa: F401 (stub_resolver is a fixture)
    _enable_writes,
    _insert_extracted,
    stub_resolver,
)

_SUPERSEDED = Status.SUPERSEDED
_STALE = Status.PROVENANCE_STALE


def _ev(event_type: str, **payload: Any) -> LineageEvent:
    return LineageEvent(event_type=event_type, payload=payload)


# ---------------------------------------------------------------------------
# The pure decision
# ---------------------------------------------------------------------------


class TestDecide:
    def test_the_pointer_answers_first(self) -> None:
        lin = decide_successors(
            "old",
            status=_STALE,
            reason=StatusReason.SUPERSEDED_BY_UPDATE,
            pointer_ids=["new"],
            events=[_ev("UPDATE_SUPERSESSION", retired_id="old", winner_id="new")],
        )
        assert lin == Lineage(successors=("new",), basis=LineageBasis.POINTER, route="update")

    def test_an_event_answers_when_no_pointer_does(self) -> None:
        lin = decide_successors(
            "old",
            status=_SUPERSEDED,
            reason=StatusReason.DUPLICATE_MERGED,
            pointer_ids=[],
            events=[_ev("DUPLICATES_MERGED", superseded=["a", "old"], survivor="keep")],
        )
        assert lin.successors == ("keep",)
        assert lin.basis is LineageBasis.EVENT
        assert lin.first == "keep"

    def test_a_disagreement_keeps_both(self) -> None:
        lin = decide_successors(
            "old",
            status=_STALE,
            reason=StatusReason.SUPERSEDED_BY_UPDATE,
            pointer_ids=["by-pointer"],
            events=[_ev("UPDATE_SUPERSESSION", retired_id="old", winner_id="by-event")],
        )
        assert lin.successors == ("by-pointer", "by-event")
        assert lin.first == "by-pointer"

    def test_reindex_has_none_by_design(self) -> None:
        lin = decide_successors(
            "old",
            status=_SUPERSEDED,
            reason=StatusReason.SUPERSEDED_BY_REINDEX,
            pointer_ids=[],
            events=[],
        )
        assert lin.basis is LineageBasis.NONE_BY_DESIGN
        assert lin.route == "reindex"
        assert not promises_successor(_SUPERSEDED, StatusReason.SUPERSEDED_BY_REINDEX)

    def test_a_promised_successor_with_no_record_is_none(self) -> None:
        lin = decide_successors(
            "old",
            status=_STALE,
            reason=StatusReason.SUPERSEDED_BY_UPDATE,
            pointer_ids=[],
            events=[],
        )
        assert lin == Lineage(successors=(), basis=LineageBasis.NONE, route="update")

    def test_an_event_of_another_route_is_ignored(self) -> None:
        # A claim retired by update is not answered by a merge event that names it.
        lin = decide_successors(
            "old",
            status=_STALE,
            reason=StatusReason.SUPERSEDED_BY_UPDATE,
            pointer_ids=[],
            events=[_ev("DUPLICATES_MERGED", superseded=["old"], survivor="keep")],
        )
        assert lin.basis is LineageBasis.NONE

    def test_an_event_naming_another_claim_is_ignored(self) -> None:
        lin = decide_successors(
            "old",
            status=_STALE,
            reason=StatusReason.SUPERSEDED_BY_UPDATE,
            pointer_ids=[],
            events=[_ev("UPDATE_SUPERSESSION", retired_id="other", winner_id="old")],
        )
        assert lin.basis is LineageBasis.NONE

    def test_reanchor_reads_only_outcomes_that_name_a_successor(self) -> None:
        kept = _ev(
            "DEPENDENT_CLAIM_EXAMINED", particle_id="old", other_id="x", outcome="unrestated"
        )
        named = _ev(
            "DEPENDENT_CLAIM_EXAMINED", particle_id="old", other_id="y", outcome="matched_existing"
        )
        lin = decide_successors(
            "old",
            status=_SUPERSEDED,
            reason=StatusReason.SUPERSEDED_BY_REANCHOR,
            pointer_ids=[],
            events=[kept, named],
        )
        assert lin.successors == ("y",)

    def test_a_held_claim_reads_successor_then_folded_into(self) -> None:
        lin = decide_successors(
            "old",
            status=_SUPERSEDED,
            reason=StatusReason.CONFLICT_RESOLVED,
            pointer_ids=[],
            events=[_ev("INCONSISTENCY_CLOSED", newcomer="old", folded_into="partner")],
        )
        assert lin.successors == ("partner",)

    def test_an_explicit_supersede_event_names_no_successor_in_its_payload(self) -> None:
        # Its successor is in the refs only; the pointer carries the route.
        lin = decide_successors(
            "old",
            status=_SUPERSEDED,
            reason=StatusReason.EXPLICIT_SUPERSESSION,
            pointer_ids=[],
            events=[_ev("PARTICLE_SUPERSEDED", supersedes="old")],
        )
        assert lin.basis is LineageBasis.NONE

    def test_a_retirement_that_replaces_nothing_has_no_route(self) -> None:
        assert route_for(Status.RETRACTED, StatusReason.SOURCE_RETRACTED) is None
        lin = decide_successors(
            "old",
            status=Status.RETRACTED,
            reason=StatusReason.SOURCE_RETRACTED,
            pointer_ids=[],
            events=[],
        )
        assert lin == Lineage(successors=(), basis=LineageBasis.NONE_BY_DESIGN)

    def test_an_unknown_reason_reads_the_pointer_only(self) -> None:
        unknown = StatusReason("SOMETHING_NEWER")
        assert route_for(_SUPERSEDED, unknown) is None
        assert not promises_successor(_SUPERSEDED, unknown)
        lin = decide_successors(
            "old",
            status=_SUPERSEDED,
            reason=unknown,
            pointer_ids=["new"],
            events=[_ev("UPDATE_SUPERSESSION", retired_id="old", winner_id="other")],
        )
        assert lin.successors == ("new",)

    def test_a_status_the_route_does_not_leave_names_no_route(self) -> None:
        assert route_for(Status.RETRACTED, StatusReason.SUPERSEDED_BY_UPDATE) is None


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def test_every_event_type_the_table_names_exists() -> None:
    known = {member.value for member in OperatorEventType}
    assert set(LINEAGE_EVENT_TYPES) <= known


def _reasons_written_with(statuses: set[str]) -> set[str]:
    """Every ``StatusReason.X`` a module under ``particles/`` passes beside one of
    ``statuses`` in one call (``update_particle_status`` and its kin)."""
    found: set[str] = set()
    root = Path(__file__).resolve().parent.parent / "particles"
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            names = {
                f"{a.value.id}.{a.attr}"
                for a in ast.walk(node)
                if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name)
            }
            if not names & {f"Status.{s}" for s in statuses}:
                continue
            found |= {n.split(".", 1)[1] for n in names if n.startswith("StatusReason.")}
    return found


#: Reasons written beside SUPERSEDED or PROVENANCE_STALE that replace nothing,
#: each with the reason it needs no lineage route.
_NOT_REPLACEMENTS = {
    "SOURCE_RETRACTED": "its source was retracted",
    "EXPLICIT_RETRACTION": "it was retracted",
    "CONFLICT_PENDING": "a claim held for review; its outcome is a later retirement",
    "CORPUS_ENTRY_MISSING": "its corpus entry is gone",
    "RETRACTED_DEPENDENCY": "a claim it rested on was retracted",
    "VALIDITY_EXPIRED": "its stated validity ran out",
}


def test_every_replacing_reason_a_writer_records_has_a_route() -> None:
    written = _reasons_written_with({"SUPERSEDED", "PROVENANCE_STALE"})
    routed = {reason.name for reason in LINEAGE_ROUTES}
    unrouted = written - routed - set(_NOT_REPLACEMENTS)
    assert not unrouted, (
        "A writer retires a claim under a reason the lineage table (core/lineage.py) "
        "does not know. Add its route, or list it in _NOT_REPLACEMENTS with why it "
        f"replaces nothing: {sorted(unrouted)}"
    )


# ---------------------------------------------------------------------------
# The gather, fed by the real writers
# ---------------------------------------------------------------------------


def _claim(content: str, *, supersedes: str | None = None) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        supersedes=supersedes,
    )


async def _insert(session: Any, content: str, **kwargs: Any) -> Particle:
    p = _claim(f"{content} {uuid.uuid4().hex[:6]}", **kwargs)
    await insert_particle(session, p, embedding=[1.0, 0.0, 0.0])
    return p


async def _record(session: Any, planned: Any) -> None:
    await record_event(
        session,
        actor=planned.actor,
        event_type=planned.event_type,
        reason=planned.reason,
        refs=list(planned.refs),
        payload=dict(planned.payload),
    )


class TestGather:
    @pytest.mark.asyncio
    async def test_an_update_retirement_is_named_by_its_event(self, db_session: Any) -> None:
        from particles.ingest.conflict_plan import plan_update_event
        from particles.operations.lineage import successors_of

        old, new = await _insert(db_session, "old"), await _insert(db_session, "new")
        await update_particle_status(db_session, old.id, _STALE, StatusReason.SUPERSEDED_BY_UPDATE)
        await _record(db_session, plan_update_event(old.id, new.id, route="ladder"))
        found = await successors_of(db_session, [old.id, new.id])
        assert new.id not in found  # ACTIVE claims are left out
        assert found[old.id] == Lineage(
            successors=(new.id,), basis=LineageBasis.EVENT, route="update"
        )

    @pytest.mark.asyncio
    async def test_a_document_sweep_is_named_by_its_event(self, db_session: Any) -> None:
        from particles.ingest.conflict_plan import plan_retirement_event
        from particles.operations.lineage import successor_of

        old, new = await _insert(db_session, "old"), await _insert(db_session, "new")
        await update_particle_status(db_session, old.id, _STALE, StatusReason.DOCUMENT_SUPERSEDED)
        await _record(
            db_session,
            plan_retirement_event(
                old.id, new.id, event_type=OperatorEventType.DOCUMENT_SUPERSESSION, route="sweep"
            ),
        )
        found = await successor_of(db_session, old.id)
        assert found is not None and found.successors == (new.id,)

    @pytest.mark.asyncio
    async def test_a_trust_rung_retirement_is_named_by_its_event(self, db_session: Any) -> None:
        from particles.ingest.conflict_plan import plan_retirement_event
        from particles.operations.lineage import successor_of

        old, new = await _insert(db_session, "old"), await _insert(db_session, "new")
        await update_particle_status(db_session, old.id, _STALE, StatusReason.LOWER_TRUST_SOURCE)
        await _record(
            db_session,
            plan_retirement_event(
                old.id, new.id, event_type=OperatorEventType.TRUST_SUPERSESSION, route="ladder"
            ),
        )
        found = await successor_of(db_session, old.id)
        assert found is not None and found.successors == (new.id,)
        assert found.route == "trust"

    @pytest.mark.asyncio
    async def test_a_merge_names_its_survivor(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config
        from particles.operations.lineage import successor_particles
        from particles.operations.links_suggest import auto_merge_exact_duplicates

        cfg = get_config().links_suggest.auto_merge
        monkeypatch.setattr(cfg, "enabled", True)
        text = "uv parses pyproject.toml during settings discovery."
        early = _claim(text).model_copy(update={"asserted_at": datetime(2026, 1, 1, tzinfo=UTC)})
        late = _claim(text).model_copy(update={"asserted_at": datetime(2026, 2, 1, tzinfo=UTC)})
        await insert_particle(db_session, early)
        await insert_particle(db_session, late)
        await db_session.commit()
        await auto_merge_exact_duplicates(db_session, dry_run=False)
        found = await successor_particles(db_session, [early.id, late.id])
        assert len(found) == 1
        ((retired, survivor),) = found.items()
        assert {retired, survivor.id} == {early.id, late.id}

    @pytest.mark.asyncio
    async def test_an_abstraction_retirement_is_named_by_its_event(self, db_session: Any) -> None:
        from particles.operations import abstraction as ab
        from particles.operations.lineage import successor_of

        old, new = await _insert(db_session, "derived"), await _insert(db_session, "refreshed")
        await update_particle_status(
            db_session, old.id, _SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )
        await ab._record_retirement(
            db_session,
            old,
            successor_id=new.id,
            status=_SUPERSEDED,
            rung=2,
            outcome="refreshed",
            decided_by="test@1",
        )
        found = await successor_of(db_session, old.id)
        assert found is not None and found.successors == (new.id,)
        assert found.basis is LineageBasis.EVENT

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("stub_resolver")
    async def test_an_explicit_supersede_is_named_by_its_pointer(self, db_session: Any) -> None:
        from particles.db import DEFAULT_STORE
        from particles.operations.agent_write import supersede_belief
        from particles.operations.lineage import successor_of

        _enable_writes()
        target = await _insert_extracted(db_session)
        result = await supersede_belief(
            db_session,
            store=DEFAULT_STORE,
            supersedes_id=target.id,
            content="A corrected claim.",
            subject_names=["X"],
            confidence=0.6,
            source_excerpt="the corrected statement",
            operator=True,
            reason="test",
        )
        found = await successor_of(db_session, target.id)
        assert found is not None
        assert found.successors == (result.asserted_particle_id,)
        assert found.basis is LineageBasis.POINTER

    @pytest.mark.asyncio
    async def test_the_whole_store_index_matches_the_per_id_lookup(self, db_session: Any) -> None:
        from particles.ingest.conflict_plan import plan_update_event
        from particles.operations.lineage import load_lineage_index, successors_of

        a, b = await _insert(db_session, "a"), await _insert(db_session, "b")
        c = await _insert(db_session, "c", supersedes=a.id)
        await update_particle_status(db_session, a.id, _STALE, StatusReason.SUPERSEDED_BY_UPDATE)
        await update_particle_status(db_session, b.id, _STALE, StatusReason.SUPERSEDED_BY_UPDATE)
        await _record(db_session, plan_update_event(b.id, c.id, route="sweep"))
        index = await load_lineage_index(db_session)
        assert index == await successors_of(db_session, [a.id, b.id])
        assert index[a.id].basis is LineageBasis.POINTER
        assert index[b.id].basis is LineageBasis.EVENT


# ---------------------------------------------------------------------------
# The gap finding
# ---------------------------------------------------------------------------


class TestGapFinding:
    @pytest.mark.asyncio
    async def test_a_promised_successor_with_no_record_is_counted(self, db_session: Any) -> None:
        from particles.operations.lint.lineage import _check_lineage_gaps

        lost = await _insert(db_session, "lost")
        reindexed = await _insert(db_session, "reindexed")
        retracted = await _insert(db_session, "retracted")
        await update_particle_status(db_session, lost.id, _STALE, StatusReason.SUPERSEDED_BY_UPDATE)
        await update_particle_status(
            db_session, reindexed.id, _SUPERSEDED, StatusReason.SUPERSEDED_BY_REINDEX
        )
        await update_particle_status(
            db_session, retracted.id, Status.RETRACTED, StatusReason.SOURCE_RETRACTED
        )
        findings = await _check_lineage_gaps(db_session)
        assert len(findings) == 1
        finding = findings[0]
        assert finding.finding_type == "LINEAGE_GAP"
        assert finding.severity == "INFO"
        assert finding.detail.startswith("1 retired claim(s)")
        assert "update " in finding.detail

    @pytest.mark.asyncio
    async def test_a_recorded_successor_is_not_a_gap(self, db_session: Any) -> None:
        from particles.ingest.conflict_plan import plan_update_event
        from particles.operations.lint.lineage import _check_lineage_gaps

        old, new = await _insert(db_session, "old"), await _insert(db_session, "new")
        await update_particle_status(db_session, old.id, _STALE, StatusReason.SUPERSEDED_BY_UPDATE)
        await _record(db_session, plan_update_event(old.id, new.id, route="ladder"))
        assert await _check_lineage_gaps(db_session) == []

    @pytest.mark.asyncio
    async def test_the_finding_rides_the_structural_lint(self, db_session: Any) -> None:
        from particles.operations.lint import run_lint

        lost = await _insert(db_session, "lost")
        await update_particle_status(db_session, lost.id, _STALE, StatusReason.SUPERSEDED_BY_UPDATE)
        report = await run_lint(db_session)
        assert "LINEAGE_GAP" in {f.finding_type for f in report.findings}


def test_the_event_ref_kind_the_gather_reads_is_the_stored_one() -> None:
    assert EventRefKind.PARTICLE.value == "particle"
