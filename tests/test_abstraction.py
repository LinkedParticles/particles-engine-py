# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the abstraction-promotion pass (particles/operations/abstraction.py).

Covers the pure helpers (components, depth, shared subjects, parsers, the
derived-particle constructor contract), the four new store query shapes, the
§5 revalidation ladder's write paths (retire / structural refresh / entailment
refresh / supersede / budget deferral), and propose-mode candidate events.
LLM judges are mocked at the module binding
(``particles.operations.abstraction._llm_call`` is imported at module top, so
patch the *caller's* binding per tests/AGENTS.md § Mocking strategy).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from particles.core.conflict_resolution import build_inconsistency_particle
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.operations import abstraction as ab
from particles.store.event_store import OperatorEventType, list_events
from particles.store.particle_store import (
    ParticleRow,
    get_active_derived_particles,
    get_particle,
    get_particles_by_ids,
    get_superseding_particle,
    insert_particle,
    update_particle_status,
)
from particles.store.taxonomy_store import get_particle_ids_for_tags
from tests.test_benchmark_rot import bow_encoder  # noqa: F401 — the stand-in encoder fixture

OLD = datetime(2026, 1, 1, tzinfo=UTC)


def _specific(content: str, *, value: float = 0.9, subjects: list[str] | None = None) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=value, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e1", snapshot_id="s1")
        ],
        asserted_by="general-extractor",
        asserted_at=OLD,
        subject_ids=subjects or ["subj-1"],
    )


def _derived(premises: list[Particle], content: str = "General claim.") -> Particle:
    return ab._build_derived_particle(claim=content, premises=premises, subject_ids=["subj-1"])


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestComponents:
    def test_transitive_grouping(self) -> None:
        comps = ab._components([("a", "b"), ("b", "c"), ("x", "y")])
        assert sorted(sorted(c) for c in comps) == [["a", "b", "c"], ["x", "y"]]

    def test_empty(self) -> None:
        assert ab._components([]) == []


class TestDerivedDepth:
    def test_non_derived_is_zero(self) -> None:
        p = _specific("s")
        assert ab._derived_depth(p, {}) == 0

    def test_first_level_is_one(self) -> None:
        premises = [_specific("a"), _specific("b"), _specific("c")]
        d = _derived(premises)
        assert ab._derived_depth(d, {d.id: d}) == 1

    def test_stacked_depth(self) -> None:
        premises = [_specific("a"), _specific("b"), _specific("c")]
        d1 = _derived(premises)
        d2 = _derived([d1, _specific("x"), _specific("y")], content="More general.")
        by_id = {d1.id: d1, d2.id: d2}
        assert ab._derived_depth(d2, by_id) == 2


class TestSharedSubjects:
    def test_intersection(self) -> None:
        a = _specific("a", subjects=["s1", "s2"])
        b = _specific("b", subjects=["s2", "s3"])
        assert ab._shared_subject_ids([a, b], "fallback") == ["s2"]

    def test_fallback_when_disjoint(self) -> None:
        a = _specific("a", subjects=["s1"])
        b = _specific("b", subjects=["s2"])
        assert ab._shared_subject_ids([a, b], "fallback") == ["fallback"]


class TestParseJsonObject:
    def test_plain(self) -> None:
        assert ab._parse_json_object('{"claim": "x"}') == {"claim": "x"}

    def test_fenced_with_prose(self) -> None:
        raw = 'Sure!\n```json\n{"claim": "x", "rationale": "y"}\n```'
        assert ab._parse_json_object(raw) == {"claim": "x", "rationale": "y"}

    def test_garbage_and_none(self) -> None:
        assert ab._parse_json_object("no json here") is None
        assert ab._parse_json_object(None) is None
        assert ab._parse_json_object("[1, 2]") is None

    def test_prose_preamble_with_a_brace(self) -> None:
        # A reason-first judge reply seen live: prose naming a set in braces,
        # then the object. The outermost-brace slice starts at the prose brace.
        raw = (
            "The claim ranges over the set {dana, kofi, mei}, all observed.\n\n"
            '{"reason": "scoped to {dana, kofi, mei}", "entailed": true}'
        )
        assert ab._parse_json_object(raw) == {
            "reason": "scoped to {dana, kofi, mei}",
            "entailed": True,
        }

    def test_unterminated_object_is_none(self) -> None:
        # A reason-first reply cut off by max_tokens carries no verdict.
        assert ab._parse_json_object('{"reason": "the general claim says') is None


class TestEntailmentJudge:
    def test_schema_orders_reason_before_verdict(self) -> None:
        # The verdict is decoded after the reasoning, never before it.
        assert list(ab._ENTAILMENT_SCHEMA["properties"]) == ["reason", "entailed"]
        assert ab._ENTAILMENT_SCHEMA["required"] == ["reason", "entailed"]

    @pytest.mark.asyncio
    async def test_prompt_and_budget_ask_reason_first(self) -> None:
        reply = json.dumps({"reason": "scoped to the observed set", "entailed": True})
        call = AsyncMock(return_value=reply)
        with patch.object(ab, "_llm_call", new=call):
            assert await ab._check_entailment("claim", ["premise"]) is True
        kwargs = call.await_args.kwargs
        assert kwargs["max_tokens"] == ab._ENTAILMENT_MAX_TOKENS
        assert kwargs["response_schema"] is ab._ENTAILMENT_SCHEMA
        system = kwargs["system"]
        assert system.index('"reason"') < system.index('"entailed"')

    @pytest.mark.asyncio
    async def test_truncated_reply_is_llm_failure(self) -> None:
        call = AsyncMock(return_value='{"reason": "Wait, the general claim')
        with patch.object(ab, "_llm_call", new=call):
            assert await ab._check_entailment("claim", ["premise"]) is None


class TestDerivedParticleContract:
    """the lineage + confidence contract of a minted particle."""

    def test_constructor_contract(self) -> None:
        premises = [
            _specific("a", value=0.9),
            _specific("b", value=0.6),
            _specific("c", value=0.8),
        ]
        d = _derived(premises)
        assert d.confidence.calibration_source is CalibrationSource.DERIVED
        assert d.confidence.value == 0.6  # min of premises
        assert d.asserted_by == ab.ABSTRACTION_ACTOR
        assert d.extractor_ref is None
        assert d.status is Status.ACTIVE
        # One PARTICLE ref per premise, particle id in corpus_entry_id.
        assert [r.type for r in d.provenance] == [ProvenanceRefType.PARTICLE] * 3
        assert ab.premise_ids_of(d) == [p.id for p in premises]
        assert d.contributors is not None
        assert d.contributors[0].role == "agent"
        assert ab.is_derived(d) and not ab.is_derived(premises[0])


class TestInconsistencyTriggerRefType:
    """The wrapper's trigger ref stays type-honest for derived candidates."""

    def test_default_source_typed(self) -> None:
        inc = build_inconsistency_particle(
            _specific("a"), _specific("b"), corpus_entry_id="e9", snapshot_id="s9"
        )
        assert inc.provenance[2].type is ProvenanceRefType.SOURCE

    def test_particle_typed_trigger(self) -> None:
        a, b = _specific("a"), _specific("b")
        inc = build_inconsistency_particle(
            a,
            b,
            corpus_entry_id=b.id,
            snapshot_id="",
            trigger_ref_type=ProvenanceRefType.PARTICLE,
        )
        assert inc.provenance[2].type is ProvenanceRefType.PARTICLE
        assert inc.provenance[2].corpus_entry_id == b.id
        assert inc.provenance[2].snapshot_id is None  # "" normalised to None


# ---------------------------------------------------------------------------
# Store helpers (new query shapes)
# ---------------------------------------------------------------------------


class TestStoreHelpers:
    @pytest.mark.asyncio
    async def test_get_active_derived_particles(self, db_session) -> None:
        premises = [_specific("a"), _specific("b"), _specific("c")]
        for p in premises:
            await insert_particle(db_session, p)
        d = _derived(premises)
        await insert_particle(db_session, d)
        derived = await get_active_derived_particles(db_session)
        assert [p.id for p in derived] == [d.id]
        # A retired derived particle drops out.
        await update_particle_status(
            db_session, d.id, Status.PROVENANCE_STALE, StatusReason.RETRACTED_DEPENDENCY
        )
        assert await get_active_derived_particles(db_session) == []

    @pytest.mark.asyncio
    async def test_get_particles_by_ids(self, db_session) -> None:
        a, b = _specific("a"), _specific("b")
        await insert_particle(db_session, a)
        await insert_particle(db_session, b)
        got = await get_particles_by_ids(db_session, [a.id, b.id, "missing", a.id])
        assert set(got) == {a.id, b.id}
        assert await get_particles_by_ids(db_session, []) == {}

    @pytest.mark.asyncio
    async def test_get_superseding_particle(self, db_session) -> None:
        old = _specific("old claim")
        await insert_particle(db_session, old)
        successor = _specific("new claim").model_copy(update={"supersedes": old.id})
        await insert_particle(db_session, successor)
        found = await get_superseding_particle(db_session, old.id)
        assert found is not None and found.id == successor.id
        assert await get_superseding_particle(db_session, "nope") is None


# ---------------------------------------------------------------------------
# Revalidation ladder (§5)
# ---------------------------------------------------------------------------


async def _seed_derived(db_session, n_premises: int = 3) -> tuple[Particle, list[Particle]]:
    premises = [_specific(f"specific claim {i}") for i in range(n_premises)]
    for p in premises:
        await insert_particle(db_session, p)
    d = _derived(premises)
    await insert_particle(db_session, d)
    return d, premises


def _enable(**overrides: object) -> None:
    """Turn the pass on in the live config singleton.

    The autouse fixture in conftest calls ``reset_config()`` before every
    test, so these mutations never leak (the test_confidence.py pattern —
    never call ``reset_config()`` mid-test; it disposes the DB engine
    registry and closes the in-memory database).
    """
    from particles.config import get_config

    cfg = get_config().consolidation.abstraction
    cfg.enabled = True
    for key, value in overrides.items():
        setattr(cfg, key, value)


async def _supersede_premise(db_session, old: Particle, content: str, **kw: object) -> Particle:
    """Supersede one premise with a revision carrying ``content``."""
    successor = _specific(content, **kw).model_copy(update={"supersedes": old.id})  # type: ignore[arg-type]
    await insert_particle(db_session, successor)
    await update_particle_status(
        db_session, old.id, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
    )
    return successor


async def _assert_refreshed(db_session, d: Particle, expected_premise_ids: list[str]) -> Particle:
    """§2: D is SUPERSEDED; an ACTIVE same-text D* names S′."""
    old_d = await get_particle(db_session, d.id)
    assert old_d is not None and old_d.status is Status.SUPERSEDED
    assert old_d.status_reason is StatusReason.EXPLICIT_SUPERSESSION
    assert ab.premise_ids_of(old_d) == ab.premise_ids_of(d)  # D never edited
    new_d = await get_superseding_particle(db_session, d.id)
    assert new_d is not None and new_d.status is Status.ACTIVE
    assert new_d.content == d.content
    assert new_d.supersedes == d.id
    assert ab.is_derived(new_d)
    assert new_d.asserted_by == ab.ABSTRACTION_ACTOR
    assert new_d.subject_ids == d.subject_ids
    assert sorted(ab.premise_ids_of(new_d)) == sorted(expected_premise_ids)
    return new_d


class TestRevalidationLadder:
    @pytest.mark.asyncio
    async def test_untouched_derived_not_checked(self, db_session) -> None:
        _enable()
        await _seed_derived(db_session)
        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.checked == 0

    @pytest.mark.asyncio
    async def test_rung4_retire_below_floor(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        # Retract two of three premises → |S′| = 1 < min_cluster_size (3).
        for p in premises[:2]:
            await update_particle_status(db_session, p.id, Status.RETRACTED)
        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.retired == 1
        assert report.llm_calls == 0  # no LLM on rung 4
        reloaded = await get_particle(db_session, d.id)
        assert reloaded is not None and reloaded.status is Status.PROVENANCE_STALE
        assert reloaded.status_reason is StatusReason.RETRACTED_DEPENDENCY

    @pytest.mark.asyncio
    async def test_rung1_structural_refresh(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        # Supersede one premise with a content-identical revision.
        old = premises[0]
        successor = await _supersede_premise(db_session, old, old.content)
        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.refreshed_structural == 1
        assert report.llm_calls == 0
        new_d = await _assert_refreshed(
            db_session, d, [successor.id, premises[1].id, premises[2].id]
        )
        assert old.id not in ab.premise_ids_of(new_d)

    @pytest.mark.asyncio
    async def test_rung2_entailment_refresh(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        old = premises[0]
        successor = await _supersede_premise(db_session, old, "reworded but compatible claim")
        entailed = json.dumps({"entailed": True, "reason": "still supported"})
        with patch.object(ab, "_llm_call", new=AsyncMock(return_value=entailed)):
            report = ab.AbstractionReport()
            await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.refreshed_entailed == 1
        await _assert_refreshed(db_session, d, [successor.id, premises[1].id, premises[2].id])
        (event,) = await _retirement_events(db_session, d.id)
        assert (event.payload["rung"], event.payload["outcome"]) == (2, "refreshed_entailed")
        assert event.payload["decided_by"] == f"entailment_judge@{ab.entailment_judge_version()}"

    @pytest.mark.asyncio
    async def test_rung3_paraphrase_refresh(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        successor = await _supersede_premise(db_session, premises[0], "a different specific")
        responses = iter(
            [
                json.dumps({"entailed": False, "reason": "unclear"}),
                json.dumps({"claim": "General claim, restated.", "rationale": "r"}),
                json.dumps({"verdict": "PARAPHRASE"}),
            ]
        )

        async def fake_llm(*args, **kwargs):
            return next(responses)

        with patch.object(ab, "_llm_call", new=fake_llm):
            report = ab.AbstractionReport()
            await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.refreshed_paraphrase == 1
        new_d = await _assert_refreshed(
            db_session, d, [successor.id, premises[1].id, premises[2].id]
        )
        assert new_d.content == "General claim."  # D's text, not the re-synthesis
        (event,) = await _retirement_events(db_session, d.id)
        assert (event.payload["rung"], event.payload["outcome"]) == (3, "refreshed_paraphrase")
        assert event.payload["successor_id"] == new_d.id

    @pytest.mark.asyncio
    async def test_refresh_recomputes_confidence_upward(self, db_session) -> None:
        """Dropping the weakest premise raises D*'s §4 value."""
        _enable(min_cluster_size=2)
        premises = [
            _specific("weak specific", value=0.4),
            _specific("strong specific 1", value=0.9),
            _specific("strong specific 2", value=0.8),
        ]
        for p in premises:
            await insert_particle(db_session, p)
        d = _derived(premises)
        await insert_particle(db_session, d)
        await update_particle_status(db_session, premises[0].id, Status.RETRACTED)
        entailed = json.dumps({"entailed": True})
        with patch.object(ab, "_llm_call", new=AsyncMock(return_value=entailed)):
            report = ab.AbstractionReport()
            await ab._revalidate(db_session, report, ab._Budget(5))
        new_d = await _assert_refreshed(db_session, d, [premises[1].id, premises[2].id])
        expected = ab.derive_abstraction_confidence([0.9, 0.8])
        assert new_d.confidence.value == pytest.approx(expected)
        assert new_d.confidence.value > d.confidence.value
        old_d = await get_particle(db_session, d.id)
        assert old_d is not None and old_d.confidence.value == d.confidence.value

    @pytest.mark.asyncio
    async def test_refresh_recomputes_confidence_downward(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        successor = await _supersede_premise(db_session, premises[0], "weaker revision", value=0.3)
        entailed = json.dumps({"entailed": True})
        with patch.object(ab, "_llm_call", new=AsyncMock(return_value=entailed)):
            await ab._revalidate(db_session, ab.AbstractionReport(), ab._Budget(5))
        new_d = await _assert_refreshed(
            db_session, d, [successor.id, premises[1].id, premises[2].id]
        )
        assert new_d.confidence.value == pytest.approx(
            ab.derive_abstraction_confidence([0.3, 0.9, 0.9])
        )
        assert new_d.confidence.value < d.confidence.value

    @pytest.mark.asyncio
    async def test_refresh_carries_tags_and_embedding(self, db_session) -> None:
        _enable()
        premises = [_specific(f"specific claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        d = _derived(premises).model_copy(update={"tags": ["topic/x", "keep"]})
        await insert_particle(db_session, d, embedding=[0.1, 0.2, 0.3])
        # Pin a non-current model marker: it must travel, never be re-stamped.
        row = await db_session.get(ParticleRow, d.id)
        assert row is not None
        row.embedding_model_id = "legacy-encoder"
        await db_session.flush()
        await _supersede_premise(db_session, premises[0], premises[0].content)

        await ab._revalidate(db_session, ab.AbstractionReport(), ab._Budget(5))

        new_d = await get_superseding_particle(db_session, d.id)
        assert new_d is not None and new_d.tags == ["topic/x", "keep"]
        assert new_d.id in await get_particle_ids_for_tags(db_session, {"topic/x"})
        new_row = await db_session.get(ParticleRow, new_d.id)
        assert new_row is not None
        assert json.loads(new_row.embedding_json or "null") == [0.1, 0.2, 0.3]
        assert new_row.embedding_model_id == "legacy-encoder"

    @pytest.mark.asyncio
    async def test_merged_premises_count_once(self, db_session) -> None:
        """Two premises superseded into one successor: S′ names it once."""
        _enable(min_cluster_size=2)
        d, premises = await _seed_derived(db_session)
        merged = _specific("merged specific").model_copy(update={"supersedes": premises[0].id})
        await insert_particle(db_session, merged)
        for p in premises[:2]:
            await update_particle_status(
                db_session, p.id, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
            )
        # premises[1]'s chain also resolves to ``merged``.
        with patch.object(
            ab,
            "successor_particles",
            new=AsyncMock(
                side_effect=lambda _s, ids: {
                    pid: merged for pid in ids if pid in {premises[0].id, premises[1].id}
                }
            ),
        ):
            entailed = json.dumps({"entailed": True})
            with patch.object(ab, "_llm_call", new=AsyncMock(return_value=entailed)):
                report = ab.AbstractionReport()
                await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.refreshed_entailed == 1
        await _assert_refreshed(db_session, d, [merged.id, premises[2].id])

    @pytest.mark.asyncio
    async def test_rung1_needs_no_llm_even_with_near_neighbour(self, db_session) -> None:
        """Rung 1 bypasses §6.6, so an LLM outage cannot touch it."""
        _enable()
        premises = [_specific(f"specific claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        d = _derived(premises)
        await insert_particle(db_session, d, embedding=[1.0, 0.0, 0.0])
        neighbour = _specific("General claim, nearly.")
        await insert_particle(db_session, neighbour, embedding=[1.0, 0.0, 0.0])
        await _supersede_premise(db_session, premises[0], premises[0].content)

        no_llm = AsyncMock(return_value=None)  # the LLM is unavailable
        no_reconcile = AsyncMock(side_effect=AssertionError("§6.6 must not run"))
        with (
            patch.object(ab, "_llm_call", new=no_llm),
            patch("particles.ingest.pipeline.reconcile_and_insert", new=no_reconcile),
        ):
            report = ab.AbstractionReport()
            await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.refreshed_structural == 1
        assert report.llm_calls == 0
        no_llm.assert_not_called()
        no_reconcile.assert_not_called()
        new_d = await get_superseding_particle(db_session, d.id)
        assert new_d is not None and new_d.status is Status.ACTIVE
        reloaded_neighbour = await get_particle(db_session, neighbour.id)
        assert reloaded_neighbour is not None and reloaded_neighbour.status is Status.ACTIVE

    @pytest.mark.asyncio
    async def test_dependent_refreshed_at_rung1(self, db_session) -> None:
        """A derived F citing D is flagged once D is superseded, and takes rung 1 (§5)."""
        _enable()
        d, premises = await _seed_derived(db_session)
        others = [_specific("other specific x"), _specific("other specific y")]
        for p in others:
            await insert_particle(db_session, p)
        f = _derived([d, *others], content="More general claim.")
        await insert_particle(db_session, f)
        await _supersede_premise(db_session, premises[0], premises[0].content)

        no_llm = AsyncMock(side_effect=AssertionError("no LLM on rung 1"))
        total = ab.AbstractionReport()
        with patch.object(ab, "_llm_call", new=no_llm):
            for _ in range(2):  # at most one level per cycle
                await ab._revalidate(db_session, total, ab._Budget(5))
        assert total.revalidation.refreshed_structural == 2
        assert total.llm_calls == 0
        d_star = await get_superseding_particle(db_session, d.id)
        assert d_star is not None
        await _assert_refreshed(db_session, f, [d_star.id, others[0].id, others[1].id])

    @pytest.mark.asyncio
    async def test_rung3_distinct_supersedes(self, db_session) -> None:
        _enable()
        premises = [_specific(f"specific claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        d = _derived(premises).model_copy(update={"tags": ["topic/x"]})
        await insert_particle(db_session, d)
        old = premises[0]
        successor = _specific("materially different claim").model_copy(
            update={"supersedes": old.id}
        )
        await insert_particle(db_session, successor)
        await update_particle_status(
            db_session, old.id, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )

        responses = iter(
            [
                json.dumps({"entailed": False, "reason": "no longer supported"}),
                json.dumps({"claim": "Updated general claim.", "rationale": "r"}),
                json.dumps({"verdict": "DISTINCT"}),
            ]
        )

        async def fake_llm(*args, **kwargs):
            return next(responses)

        # reconcile_and_insert re-embeds; make it a plain insert by mocking at
        # the ladder's deferred-import site is heavy — instead patch the
        # pipeline seam to a direct insert.
        async def fake_reconcile(session, particle, *args, **kwargs):
            await insert_particle(session, particle)
            return particle

        with (
            patch.object(ab, "_llm_call", new=fake_llm),
            patch("particles.ingest.pipeline.reconcile_and_insert", new=fake_reconcile),
        ):
            report = ab.AbstractionReport()
            await ab._revalidate(db_session, report, ab._Budget(5))

        assert report.revalidation.superseded == 1
        old_d = await get_particle(db_session, d.id)
        assert old_d is not None and old_d.status is Status.SUPERSEDED
        new_d = await get_superseding_particle(db_session, d.id)
        assert new_d is not None
        assert new_d.content == "Updated general claim."
        assert ab.is_derived(new_d)
        assert new_d.supersedes == d.id
        assert new_d.tags is None  # a different claim: no tag carry-over
        (event,) = await _retirement_events(db_session, d.id)
        assert (event.payload["rung"], event.payload["outcome"]) == (3, "superseded")
        assert event.payload["successor_id"] == new_d.id
        assert event.payload["decided_by"].startswith("paraphrase_judge@")

    @pytest.mark.asyncio
    async def test_budget_exhausted_defers(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        old = premises[0]
        successor = _specific("reworded claim").model_copy(update={"supersedes": old.id})
        await insert_particle(db_session, successor)
        await update_particle_status(
            db_session, old.id, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )
        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(0))
        assert report.revalidation.deferred == 1
        # Untouched: still ACTIVE with the old premise refs (discount applies
        # at read time until a later cycle revalidates).
        reloaded = await get_particle(db_session, d.id)
        assert reloaded is not None and reloaded.status is Status.ACTIVE
        assert old.id in ab.premise_ids_of(reloaded)

    @pytest.mark.asyncio
    async def test_llm_unavailable_defers(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        old = premises[0]
        successor = _specific("reworded claim").model_copy(update={"supersedes": old.id})
        await insert_particle(db_session, successor)
        await update_particle_status(
            db_session, old.id, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )
        with patch.object(ab, "_llm_call", new=AsyncMock(return_value=None)):
            report = ab.AbstractionReport()
            await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.deferred == 1


async def _open_inconsistency(db_session, d: Particle) -> tuple[Particle, Particle]:
    """Make D side A of an open INCONSISTENCY against an ACTIVE rival B."""
    rival = _specific("A rival general claim.")
    await insert_particle(db_session, rival)
    inc = build_inconsistency_particle(d, rival, corpus_entry_id="e9", snapshot_id="s9")
    await insert_particle(db_session, inc)
    return inc, rival


class TestReviewDeferral:
    """rungs 1–3 wait for the operator's ruling; rung 4 does not."""

    @pytest.mark.asyncio
    async def test_open_inconsistency_defers_refresh(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        await _open_inconsistency(db_session, d)
        await _supersede_premise(db_session, premises[0], premises[0].content)
        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.deferred_in_review == 1
        assert report.revalidation.deferred == 0
        assert report.revalidation.refreshed_structural == 0
        reloaded = await get_particle(db_session, d.id)
        assert reloaded is not None and reloaded.status is Status.ACTIVE
        assert await get_superseding_particle(db_session, d.id) is None

    @pytest.mark.asyncio
    async def test_open_inconsistency_defers_before_llm(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        await _open_inconsistency(db_session, d)
        await _supersede_premise(db_session, premises[0], "reworded claim")
        no_llm = AsyncMock(side_effect=AssertionError("deferral spends no budget"))
        budget = ab._Budget(1)
        with patch.object(ab, "_llm_call", new=no_llm):
            report = ab.AbstractionReport()
            await ab._revalidate(db_session, report, budget)
        assert report.revalidation.deferred_in_review == 1
        assert budget.take()  # the one unit is still there

    @pytest.mark.asyncio
    async def test_rung4_retires_under_review(self, db_session) -> None:
        _enable()
        d, premises = await _seed_derived(db_session)
        await _open_inconsistency(db_session, d)
        for p in premises[:2]:
            await update_particle_status(db_session, p.id, Status.RETRACTED)
        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.retired == 1
        assert report.revalidation.deferred_in_review == 0
        reloaded = await get_particle(db_session, d.id)
        assert reloaded is not None and reloaded.status is Status.PROVENANCE_STALE

    @pytest.mark.asyncio
    async def test_prefer_a_ruling_releases_refresh(self, db_session) -> None:
        from particles.core.schema import ResolutionAction
        from particles.operations.review import resolve

        _enable()
        d, premises = await _seed_derived(db_session)
        inc, rival = await _open_inconsistency(db_session, d)
        successor = await _supersede_premise(db_session, premises[0], premises[0].content)
        await ab._revalidate(db_session, ab.AbstractionReport(), ab._Budget(5))
        await resolve(db_session, inc.id, ResolutionAction.PREFER_A, "reviewer-1")

        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.deferred_in_review == 0
        assert report.revalidation.refreshed_structural == 1
        await _assert_refreshed(db_session, d, [successor.id, premises[1].id, premises[2].id])
        loser = await get_particle(db_session, rival.id)
        assert loser is not None and loser.status is Status.PROVENANCE_STALE

    @pytest.mark.asyncio
    async def test_prefer_b_ruling_leaves_d_demoted(self, db_session) -> None:
        from particles.core.schema import ResolutionAction
        from particles.operations.review import resolve

        _enable()
        d, premises = await _seed_derived(db_session)
        inc, _rival = await _open_inconsistency(db_session, d)
        await _supersede_premise(db_session, premises[0], premises[0].content)
        await ab._revalidate(db_session, ab.AbstractionReport(), ab._Budget(5))
        await resolve(db_session, inc.id, ResolutionAction.PREFER_B, "reviewer-1")

        report = ab.AbstractionReport()
        await ab._revalidate(db_session, report, ab._Budget(5))
        assert report.revalidation.checked == 0  # D is no longer ACTIVE derived
        reloaded = await get_particle(db_session, d.id)
        assert reloaded is not None and reloaded.status is Status.PROVENANCE_STALE
        assert await get_superseding_particle(db_session, d.id) is None


# ---------------------------------------------------------------------------
# Temporal-eligibility guard (§2 eligibility)
# ---------------------------------------------------------------------------


class TestIsTimeAnchored:
    """The content/valid_until detector behind ``exclude_time_anchored``."""

    def test_valid_until_bearer(self) -> None:
        p = _specific("a durable-looking claim").model_copy(
            update={"valid_until": datetime(2026, 12, 1, tzinfo=UTC)}
        )
        assert ab._is_time_anchored(p)

    @pytest.mark.parametrize(
        "content",
        [
            "The release shipped on 2026-07-18.",
            "The audit ran in July 2026.",
            "The sweep landed in December.",
            "Standup moved to Tuesday.",
            "The build broke at 14:30.",
            "Revenue rose in Q3.",
            "The migration completes tomorrow.",
            "The owner reviewed it yesterday.",
            "Cut the release next week.",
            "The key expired two days ago.",
            "As of the latest run, the gate holds.",
            "The extractor was upgraded on Jul 4.",
            "The freeze starts 12 Nov.",
        ],
    )
    def test_time_anchored_content(self, content: str) -> None:
        assert ab._is_time_anchored(_specific(content))

    @pytest.mark.parametrize(
        "content",
        [
            "Backgrounded commits fail at the GPG signing step.",
            "The operator prefers signed commits.",
            "This may fail when the key is missing.",
            "Version 1.77.4 fixed the interrupt handler.",
            "The pass is capped at 5 promotions per run.",
        ],
    )
    def test_durable_content_not_anchored(self, content: str) -> None:
        """No false positives on the durable claims the pass exists to gather.

        'may' as a modal verb and a bare version identifier are the two traps:
        both would neuter the pass if the detector fired on them.
        """
        assert not ab._is_time_anchored(_specific(content))


class _FakeSubject:
    def __init__(self, subject_id: str) -> None:
        self.id = subject_id


async def _clusters_over(members: list[Particle]) -> list[ab._Cluster]:
    """Run ``_find_clusters`` over a fixed member set with identical embeddings.

    The store reads are patched at the module binding (they are imported at
    the top of ``particles.operations.abstraction``, per tests/AGENTS.md
    § Mocking strategy), so eligibility is the only thing under test — every
    pair is maximally similar, so any 3 eligible members form one cluster.
    """
    import numpy as np

    emb = np.ones(4, dtype=np.float32)
    with (
        patch.object(ab, "get_inconsistency_backrefs", new=AsyncMock(return_value=set())),
        patch.object(ab, "get_active_derived_particles", new=AsyncMock(return_value=[])),
        patch.object(ab, "list_all_subjects", new=AsyncMock(return_value=[_FakeSubject("subj-1")])),
        patch.object(
            ab,
            "_candidates_by_subject",
            new=AsyncMock(return_value={"subj-1": [(p, emb) for p in members]}),
        ),
    ):
        return await ab._find_clusters(None, scope_ids=None)  # type: ignore[arg-type]


class TestTemporalEligibility:
    """time-anchored premises never reach a cluster."""

    @pytest.mark.asyncio
    async def test_durable_members_cluster(self) -> None:
        _enable()
        members = [_specific(f"the durable claim {i}") for i in range(3)]
        clusters = await _clusters_over(members)
        assert len(clusters) == 1
        assert clusters[0].member_ids == frozenset(p.id for p in members)

    @pytest.mark.asyncio
    async def test_valid_until_bearer_excluded(self) -> None:
        _enable()
        members = [_specific(f"the durable claim {i}") for i in range(3)]
        members[0] = members[0].model_copy(
            update={"valid_until": datetime(2026, 12, 1, tzinfo=UTC)}
        )
        # Two survivors is below min_cluster_size (3) → no cluster at all.
        assert await _clusters_over(members) == []

    @pytest.mark.asyncio
    async def test_date_mention_excluded(self) -> None:
        _enable()
        members = [_specific(f"the durable claim {i}") for i in range(3)]
        members[0] = _specific("the deploy ran on 2026-07-18")
        assert await _clusters_over(members) == []

    @pytest.mark.asyncio
    async def test_clusters_from_the_store(self, db_session, candidate_cache_mode: str) -> None:
        """The per-subject loads find the same cluster, through the candidate cache or not."""
        from particles.core.schema import Subject
        from particles.store.subject_store import insert_subject

        _enable()
        subject = Subject(canonical_name="The release process", asserted_by="test")
        other = Subject(canonical_name="Something else", asserted_by="test")
        await insert_subject(db_session, subject)
        await insert_subject(db_session, other)
        members = [_specific(f"the durable claim {i}", subjects=[subject.id]) for i in range(3)]
        for i, p in enumerate(members):
            await insert_particle(db_session, p, embedding=[1.0, 0.01 * i, 0.0])
        await insert_particle(
            db_session,
            _specific("an unrelated claim", subjects=[other.id]),
            embedding=[0.0, 0.0, 1.0],
        )
        await db_session.commit()

        clusters = await ab._find_clusters(db_session, scope_ids=None)
        assert [(c.subject_id, c.member_ids) for c in clusters] == [
            (subject.id, frozenset(p.id for p in members))
        ]

    @pytest.mark.asyncio
    async def test_groups_are_the_per_subject_loads(self, db_session) -> None:
        """Each subject's group is that subject's filtered load: same rows, same order."""
        from particles.core.schema import Subject
        from particles.store.particle_store import get_active_particles_with_embeddings
        from particles.store.subject_store import insert_subject

        a = Subject(canonical_name="Subject A", asserted_by="test")
        b = Subject(canonical_name="Subject B", asserted_by="test")
        await insert_subject(db_session, a)
        await insert_subject(db_session, b)
        links = [[a.id], [b.id], [a.id, b.id], [a.id], [], [b.id, a.id]]
        for i, subjects in enumerate(links):
            # Confidence ties (0.9 twice, 0.5 twice) are ordered by rowid.
            value = (0.9, 0.5, 0.7)[i % 3]
            await insert_particle(
                db_session,
                _specific(f"claim {i}", value=value, subjects=subjects or ["none"]),
                embedding=[1.0, float(i), 0.0],
            )
        await db_session.commit()

        groups = await ab._candidates_by_subject(db_session)
        for subject in (a, b):
            direct = await get_active_particles_with_embeddings(db_session, subject_id=subject.id)
            assert [p.id for p, _ in groups[subject.id]] == [p.id for p, _ in direct]

    @pytest.mark.asyncio
    async def test_knob_off_restores_old_behaviour(self) -> None:
        _enable(exclude_time_anchored=False)
        members = [_specific(f"the durable claim {i}") for i in range(3)]
        members[0] = members[0].model_copy(
            update={"valid_until": datetime(2026, 12, 1, tzinfo=UTC)}
        )
        members[1] = _specific("the deploy ran on 2026-07-18")
        clusters = await _clusters_over(members)
        assert len(clusters) == 1
        assert clusters[0].member_ids == frozenset(p.id for p in members)


# ---------------------------------------------------------------------------
# Promotion (§2 + §6 propose mode)
# ---------------------------------------------------------------------------


class TestPromotion:
    @pytest.mark.asyncio
    async def test_propose_mode_records_candidate_event(
        self,
        db_session,
        bow_encoder: None,  # noqa: F811
    ) -> None:
        # The duplicate gate only needs an encoder to be present (``_duplicate_of``
        # is stubbed); the stand-in spares loading the real model, about 5 s.
        _enable()
        premises = [
            _specific("specific a", value=0.9),
            _specific("specific b", value=0.7),
            _specific("specific c", value=0.8),
        ]
        for p in premises:
            await insert_particle(db_session, p)
        cluster = ab._Cluster("subj-1", premises)

        responses = iter(
            [
                json.dumps({"claim": "General claim.", "rationale": "because"}),
                json.dumps({"entailed": True, "reason": "ok"}),
            ]
        )

        async def fake_llm(*args, **kwargs):
            return next(responses)

        report = ab.AbstractionReport(mode="propose")
        with (
            patch.object(ab, "_llm_call", new=fake_llm),
            patch.object(ab, "_duplicate_of", new=AsyncMock(return_value=None)),
        ):
            await ab._promote_cluster(db_session, cluster, report)

        assert report.candidates_synthesized == 1
        assert len(report.proposed_event_ids) == 1
        events = await list_events(db_session, event_type=OperatorEventType.ABSTRACTION_CANDIDATE)
        assert len(events) == 1
        payload = events[0].payload
        assert payload is not None
        assert payload["claim"] == "General claim."
        assert payload["premise_ids"] == [p.id for p in premises]
        assert payload["confidence_value"] == 0.7  # min of premises
        # No particle asserted in propose mode.
        assert await get_active_derived_particles(db_session) == []

    @pytest.mark.asyncio
    async def test_entailment_gate_rejects(self, db_session) -> None:
        _enable()
        premises = [_specific("a"), _specific("b"), _specific("c")]
        cluster = ab._Cluster("subj-1", premises)
        responses = iter(
            [
                json.dumps({"claim": "Overreaching claim.", "rationale": "r"}),
                json.dumps({"entailed": False, "reason": "broader than evidence"}),
            ]
        )

        async def fake_llm(*args, **kwargs):
            return next(responses)

        report = ab.AbstractionReport(mode="propose")
        with patch.object(ab, "_llm_call", new=fake_llm):
            await ab._promote_cluster(db_session, cluster, report)
        assert report.rejected_entailment == 1
        assert report.proposed_event_ids == []

    @pytest.mark.asyncio
    async def test_duplicate_gate_unavailable_discards_and_warns(
        self, db_session, no_embedding_model: None
    ) -> None:
        """an unrunnable duplicate check is not a passed duplicate check.

        Without an encoder the gate's pre-filter cannot run and `_duplicate_of`
        returns None — which the caller would read as "not a duplicate" and
        promote a paraphrase of an existing ACTIVE belief, leaving
        `rejected_duplicate` at a healthy-looking 0. Discard instead, matching
        how the entailment judge already handles its own unavailability.
        """
        _enable()
        premises = [_specific("a"), _specific("b"), _specific("c")]
        cluster = ab._Cluster("subj-1", premises)
        responses = iter(
            [
                json.dumps({"claim": "General claim.", "rationale": "r"}),
                json.dumps({"entailed": True, "reason": "ok"}),
            ]
        )

        async def fake_llm(*args, **kwargs):
            return next(responses)

        report = ab.AbstractionReport(mode="propose")
        with patch.object(ab, "_llm_call", new=fake_llm):
            await ab._promote_cluster(db_session, cluster, report)

        assert any("duplicate check unavailable" in w for w in report.warnings), report.warnings
        # Discarded, not promoted — and not miscounted as a duplicate rejection,
        # which would misreport why nothing shipped.
        assert report.proposed_event_ids == []
        assert report.rejected_duplicate == 0
        assert await get_active_derived_particles(db_session) == []

    @pytest.mark.asyncio
    async def test_auto_mode_asserts_via_reconcile(
        self,
        db_session,
        bow_encoder: None,  # noqa: F811
    ) -> None:
        _enable(mode="auto")
        premises = [_specific("a"), _specific("b"), _specific("c")]
        for p in premises:
            await insert_particle(db_session, p)
        cluster = ab._Cluster("subj-1", premises)
        responses = iter(
            [
                json.dumps({"claim": "General claim.", "rationale": "r"}),
                json.dumps({"entailed": True, "reason": "ok"}),
            ]
        )

        async def fake_llm(*args, **kwargs):
            return next(responses)

        async def fake_reconcile(session, particle, *args, **kwargs):
            await insert_particle(session, particle)
            return particle

        report = ab.AbstractionReport(mode="auto")
        with (
            patch.object(ab, "_llm_call", new=fake_llm),
            patch.object(ab, "_duplicate_of", new=AsyncMock(return_value=None)),
            patch("particles.ingest.pipeline.reconcile_and_insert", new=fake_reconcile),
        ):
            await ab._promote_cluster(db_session, cluster, report)

        assert len(report.promoted_particle_ids) == 1
        derived = await get_active_derived_particles(db_session)
        assert len(derived) == 1
        assert derived[0].content == "General claim."
        assert ab.premise_ids_of(derived[0]) == [p.id for p in premises]

    @pytest.mark.asyncio
    async def test_run_pass_disabled_noop(self, db_session) -> None:
        # Default config: enabled=False (the autouse fixture reset config).
        report = await ab.run_abstraction_pass(db_session)
        assert report.enabled is False
        assert report.llm_calls == 0


# ---------------------------------------------------------------------------
# Read-time discount + projection suppression + lint branch (§5 / §10)
# ---------------------------------------------------------------------------


class TestStaleSupportDiscount:
    @pytest.mark.asyncio
    async def test_no_derived_no_queries(self, db_session) -> None:
        assert await ab.stale_support_discounts(db_session, [_specific("a")]) == {}

    @pytest.mark.asyncio
    async def test_discount_applies_when_premise_non_active(self, db_session) -> None:
        d, premises = await _seed_derived(db_session)
        await update_particle_status(db_session, premises[0].id, Status.RETRACTED)
        discounts = await ab.stale_support_discounts(db_session, [d, premises[1]])
        assert discounts == {d.id: 0.5}

    @pytest.mark.asyncio
    async def test_no_discount_when_all_premises_active(self, db_session) -> None:
        d, _premises = await _seed_derived(db_session)
        assert await ab.stale_support_discounts(db_session, [d]) == {}

    @pytest.mark.asyncio
    async def test_score_effective_confidence_applies_discount(self, db_session) -> None:
        from particles.operations.query.effective_confidence import (
            score_effective_confidence,
        )

        d, premises = await _seed_derived(db_session)
        baseline = await score_effective_confidence(db_session, [d])
        await update_particle_status(db_session, premises[0].id, Status.RETRACTED)
        discounted = await score_effective_confidence(db_session, [d])
        assert discounted[d.id] == pytest.approx(baseline[d.id] * 0.5)


class TestProjectionSuppression:
    @pytest.mark.asyncio
    async def test_premises_of_active_derived_suppressed(self, db_session) -> None:
        d, premises = await _seed_derived(db_session)
        suppressed = await ab.projection_suppressed_premise_ids(db_session)
        assert suppressed == frozenset(p.id for p in premises)

    @pytest.mark.asyncio
    async def test_retired_derived_releases_premises(self, db_session) -> None:
        d, _premises = await _seed_derived(db_session)
        await update_particle_status(
            db_session, d.id, Status.PROVENANCE_STALE, StatusReason.RETRACTED_DEPENDENCY
        )
        assert await ab.projection_suppressed_premise_ids(db_session) == frozenset()

    @pytest.mark.asyncio
    async def test_source_demotion_none_disables(self, db_session) -> None:
        from particles.config import get_config

        await _seed_derived(db_session)
        get_config().consolidation.abstraction.source_demotion = "none"
        assert await ab.projection_suppressed_premise_ids(db_session) == frozenset()


class TestLintDerivedBranch:
    @pytest.mark.asyncio
    async def test_derived_gets_revalidation_finding_no_fix(self, db_session) -> None:
        from particles.operations.lint.staleness import _check_retraction_propagation

        d, premises = await _seed_derived(db_session)
        await update_particle_status(db_session, premises[0].id, Status.RETRACTED)
        findings = await _check_retraction_propagation(db_session, fix=True)
        by_type = {f.finding_type for f in findings}
        assert "DERIVED_REVALIDATION" in by_type
        assert "RETRACTION_CASCADE" not in by_type
        # No fix applied: still ACTIVE (keep-ACTIVE-and-discount).
        reloaded = await get_particle(db_session, d.id)
        assert reloaded is not None and reloaded.status is Status.ACTIVE

    @pytest.mark.asyncio
    async def test_non_derived_keeps_cascade_fix(self, db_session) -> None:
        from particles.operations.lint.staleness import _check_retraction_propagation

        target = _specific("victim")
        await insert_particle(db_session, target)
        dependent = Particle(
            content="depends on target",
            confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            provenance=ab._premise_refs([target.id]),
            asserted_by="general-extractor",
            asserted_at=OLD,
        )
        await insert_particle(db_session, dependent)
        await update_particle_status(db_session, target.id, Status.RETRACTED)
        findings = await _check_retraction_propagation(db_session, fix=True)
        assert {f.finding_type for f in findings} == {"RETRACTION_CASCADE"}
        reloaded = await get_particle(db_session, dependent.id)
        assert reloaded is not None and reloaded.status is Status.PROVENANCE_STALE


# ---------------------------------------------------------------------------
# Propose-mode resolution: cards, accept / reject gestures (§6)
# ---------------------------------------------------------------------------


async def _seed_candidate_event(db_session, premises: list[Particle]) -> str:
    from particles.core.scoring.confidence import derive_abstraction_confidence
    from particles.store.event_store import EventRefKind, record_event

    event = await record_event(
        db_session,
        actor=ab.ABSTRACTION_ACTOR,
        event_type=OperatorEventType.ABSTRACTION_CANDIDATE,
        reason="because",
        refs=[(EventRefKind.PARTICLE, p.id) for p in premises],
        payload={
            "claim": "General claim.",
            "rationale": "because",
            "premise_ids": [p.id for p in premises],
            "subject_ids": ["subj-1"],
            "confidence_value": derive_abstraction_confidence(
                [p.confidence.value for p in premises]
            ),
        },
    )
    return event.event_id


class TestProposedAbstractionCard:
    def test_key_round_trip(self) -> None:
        from particles.operations.curation.cards import CardKind, CurationCard

        card = CurationCard(
            kind=CardKind.PROPOSED_ABSTRACTION,
            particle_ids=["a", "b", "c"],
            diagnostic="Proposed abstraction",
            suggested_gestures=["accept", "reject", "snooze"],
            candidate_event_id="ev-42",
        )
        assert card.key == "proposed_abstraction:ev-42"
        rebuilt = CurationCard.from_key(card.key)
        assert rebuilt.kind is CardKind.PROPOSED_ABSTRACTION
        assert rebuilt.candidate_event_id == "ev-42"
        assert "accept" in rebuilt.suggested_gestures

    @pytest.mark.asyncio
    async def test_collect_cards_surfaces_pending_candidate(self, db_session) -> None:
        from particles.operations.curation.cards import CardKind
        from particles.operations.curation.collect import collect_cards

        _d, premises = await _seed_derived(db_session)
        # A candidate over three fresh specifics (no derived particle exists
        # for them — use new premises so the card is genuinely pending).
        extra = [_specific(f"other {i}") for i in range(3)]
        for p in extra:
            await insert_particle(db_session, p)
        event_id = await _seed_candidate_event(db_session, extra)
        cards = await collect_cards(db_session, semantic=False)
        proposed = [c for c in cards if c.kind is CardKind.PROPOSED_ABSTRACTION]
        assert len(proposed) == 1
        assert proposed[0].candidate_event_id == event_id
        assert "General claim." in proposed[0].diagnostic
        assert proposed[0].particle_ids == [p.id for p in extra]


class TestAcceptRejectCandidate:
    @pytest.mark.asyncio
    async def test_accept_asserts_with_lineage(self, db_session) -> None:
        premises = [_specific(f"claim {i}", value=0.8 - i * 0.1) for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        event_id = await _seed_candidate_event(db_session, premises)

        async def fake_reconcile(session, particle, *args, **kwargs):
            await insert_particle(session, particle)
            return particle

        with (
            patch("particles.ingest.pipeline.gather_reconcile", new=AsyncMock()),
            patch("particles.ingest.pipeline.apply_reconcile", new=fake_reconcile),
        ):
            particle = await ab.accept_candidate(db_session, event_id, actor="curate")

        assert ab.is_derived(particle)
        assert particle.content == "General claim."
        assert ab.premise_ids_of(particle) == [p.id for p in premises]
        assert particle.confidence.value == pytest.approx(0.6)  # min of premises
        resolutions = await list_events(
            db_session, event_type=OperatorEventType.ABSTRACTION_RESOLVED
        )
        assert len(resolutions) == 1
        assert (resolutions[0].payload or {})["resolution"] == "accepted"
        # Resolved candidates stop being pending.
        assert await ab.pending_candidate_events(db_session) == []

    @pytest.mark.asyncio
    async def test_accept_stale_premises_raises(self, db_session) -> None:
        premises = [_specific(f"claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        event_id = await _seed_candidate_event(db_session, premises)
        await update_particle_status(db_session, premises[0].id, Status.RETRACTED)
        with pytest.raises(ab.CandidateStaleError):
            await ab.accept_candidate(db_session, event_id)

    @pytest.mark.asyncio
    async def test_reject_records_and_removes_from_pending(self, db_session) -> None:
        premises = [_specific(f"claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        event_id = await _seed_candidate_event(db_session, premises)
        await ab.reject_candidate(db_session, event_id, reason="too vague")
        resolutions = await list_events(
            db_session, event_type=OperatorEventType.ABSTRACTION_RESOLVED
        )
        assert (resolutions[0].payload or {})["resolution"] == "rejected"
        assert await ab.pending_candidate_events(db_session) == []
        # Double-resolution is refused.
        with pytest.raises(ValueError, match="already"):
            await ab.reject_candidate(db_session, event_id)

    @pytest.mark.asyncio
    async def test_apply_gesture_accept_dispatches(self, db_session) -> None:
        from particles.operations.curation.cards import CurationCard
        from particles.operations.curation.session import apply_gesture

        premises = [_specific(f"claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        event_id = await _seed_candidate_event(db_session, premises)
        card = CurationCard.from_key(f"proposed_abstraction:{event_id}")

        async def fake_reconcile(session, particle, *args, **kwargs):
            await insert_particle(session, particle)
            return particle

        with (
            patch("particles.ingest.pipeline.gather_reconcile", new=AsyncMock()),
            patch("particles.ingest.pipeline.apply_reconcile", new=fake_reconcile),
        ):
            result = await apply_gesture(db_session, card, "accept")
        assert result.startswith("Accepted")
        assert len(await get_active_derived_particles(db_session)) >= 1


class TestRuledCardLeavesTheServedQueue:
    """A ruling names its candidate, never the card's premises."""

    @pytest.mark.asyncio
    async def test_a_reject_covers_the_card_by_its_key(self, db_session) -> None:
        from datetime import timedelta

        from particles.operations.curation.cards import CurationCard
        from particles.operations.curation.session import _resolved_since

        premises = [_specific(f"claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        event_id = await _seed_candidate_event(db_session, premises)
        other_id = await _seed_candidate_event(db_session, premises)
        built_at = datetime.now(UTC) - timedelta(minutes=1)
        card = CurationCard.from_key(f"proposed_abstraction:{event_id}")
        card.particle_ids = [p.id for p in premises]
        other = CurationCard.from_key(f"proposed_abstraction:{other_id}")
        other.particle_ids = [p.id for p in premises]
        assert not (await _resolved_since(db_session, built_at)).covers(card)

        await ab.reject_candidate(db_session, event_id, reason="too vague")

        resolved = await _resolved_since(db_session, built_at)
        assert resolved.covers(card)
        # The same premises under another candidate are still to be ruled on.
        assert not resolved.covers(other)

    @pytest.mark.asyncio
    async def test_a_held_accept_says_so(self, db_session) -> None:
        from particles.operations.curation.cards import CurationCard
        from particles.operations.curation.session import apply_gesture

        premises = [_specific(f"claim {i}") for i in range(3)]
        for p in premises:
            await insert_particle(db_session, p)
        event_id = await _seed_candidate_event(db_session, premises)
        card = CurationCard.from_key(f"proposed_abstraction:{event_id}")

        async def held(session, particle, *args, **kwargs):
            return particle.model_copy(update={"status": Status.PROVENANCE_STALE})

        with (
            patch("particles.ingest.pipeline.gather_reconcile", new=AsyncMock()),
            patch("particles.ingest.pipeline.apply_reconcile", new=held),
        ):
            result = await apply_gesture(db_session, card, "accept")
        assert "PROVENANCE_STALE, not ACTIVE" in result


# Security review 2026-10-25-2, R29, adopted from the review's proofs: every
# claim the revalidation ladder moves out of ACTIVE is named by an event. Rungs
# 1 and 4 need no model call.


async def _retirement_events(db_session, particle_id: str) -> list[object]:
    events = await list_events(
        db_session, event_type=OperatorEventType.ABSTRACTION_RETIRED, ref_id=particle_id
    )
    return list(events)


@pytest.mark.asyncio
async def test_a_refresh_supersession_is_in_the_event_log(db_session) -> None:
    _enable()
    d, premises = await _seed_derived(db_session)
    await _supersede_premise(db_session, premises[0], premises[0].content)
    await ab._revalidate(db_session, ab.AbstractionReport(), ab._Budget(5))
    old = await get_particle(db_session, d.id)
    assert old is not None and old.status is Status.SUPERSEDED
    (event,) = await _retirement_events(db_session, d.id)
    successor = await get_superseding_particle(db_session, d.id)
    assert successor is not None
    assert event.payload["successor_id"] == successor.id
    assert event.payload["rung"] == 1
    assert event.payload["outcome"] == "refreshed_structural"
    assert event.payload["decided_by"].startswith("abstraction_structural@")


@pytest.mark.asyncio
async def test_a_floor_retirement_is_in_the_event_log(db_session) -> None:
    _enable()
    d, premises = await _seed_derived(db_session)
    for p in premises[:2]:
        await update_particle_status(db_session, p.id, Status.RETRACTED)
    await ab._revalidate(db_session, ab.AbstractionReport(), ab._Budget(5))
    old = await get_particle(db_session, d.id)
    assert old is not None and old.status is Status.PROVENANCE_STALE
    (event,) = await _retirement_events(db_session, d.id)
    assert event.payload["successor_id"] is None
    assert event.payload["rung"] == 4
    assert event.payload["status"] == Status.PROVENANCE_STALE.value


# ---------------------------------------------------------------------------
# Security review 2026-10-26-1, W44: the ladder re-reads D before it writes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_belief_retired_during_the_judge_call_stays_retired(db_session) -> None:
    """A derived belief leaving ACTIVE while its rung-2 judge call runs gets no ACTIVE successor."""
    _enable()
    d, premises = await _seed_derived(db_session)
    await _supersede_premise(db_session, premises[0], "a revised specific claim 0")
    await db_session.commit()

    async def _judge_while_another_writer_retires(claim: str, contents: list[str]) -> bool:
        await update_particle_status(
            db_session, d.id, Status.PROVENANCE_STALE, StatusReason.RETRACTED_DEPENDENCY
        )
        await db_session.commit()
        return True

    report = ab.AbstractionReport()
    with patch.object(ab, "_check_entailment", _judge_while_another_writer_retires):
        await ab._revalidate(db_session, report, ab._Budget(5))

    successor = await get_superseding_particle(db_session, d.id)
    old = await get_particle(db_session, d.id)
    assert old is not None and old.status is Status.PROVENANCE_STALE
    assert successor is None or successor.status is not Status.ACTIVE
    assert report.revalidation.refreshed_entailed == 0
    assert report.revalidation.deferred == 1
