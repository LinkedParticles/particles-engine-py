# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Open record enumerations: an unknown member is read, kept and disclosed.

An older SDK meets members of an open enum that a newer SDK wrote. Each test
here writes such a member straight into a record (the way a newer writer
would) and checks that this SDK decodes it without raising, keeps it verbatim,
and reads it on the cautious side at each reader the record names.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.claims import ClaimFilters, ClaimMatch, match_claim
from particles.core.modality import LensModalityRule, ModalityFacts, effective_modality
from particles.core.open_enum import (
    UnknownClosedMember,
    decode_closed,
    decode_known,
    display,
    is_recognised,
    is_unrecognised,
)
from particles.core.schema import (
    AssertionModality,
    CanonicalForm,
    ClaimTerm,
    Confidence,
    Particle,
    ParticleType,
    ProvenanceRef,
    ProvenanceRefType,
    QueryRequest,
    RelationCreatedBy,
    RelationType,
    StructuredClaim,
    TermKind,
    TrustLensModalityRule,
    UncertaintyNature,
    is_truth_apt,
    readable_structured_claim,
    unrecognised_members,
)
from particles.core.scoring import confidence as confidence_mod
from particles.core.scoring.confidence import CalibrationSource, compute_effective_confidence
from particles.core.status import Status, StatusReason


def _particle(**overrides: Any) -> Particle:
    fields: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "content": "The river freezes in January.",
        "confidence": Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        "uncertainty_nature": UncertaintyNature.EPISTEMIC,
        "asserted_by": "general-extractor",
        "asserted_at": datetime.now(UTC),
        "status": Status.ACTIVE,
        "provenance": [
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id="entry-1", snapshot_id="snap-1"
            )
        ],
    }
    fields.update(overrides)
    return Particle(**fields)


def _claim(kind: str = "URI") -> StructuredClaim:
    return StructuredClaim(
        subject=ClaimTerm(
            kind=TermKind(kind), value="River", datatype="xsd:x" if kind == "BLANK" else None
        ),
        predicate=ClaimTerm(kind=TermKind.TOKEN, value="freezes in"),
        object=ClaimTerm(kind=TermKind.LITERAL, value="January"),
        structurizer_id="structurizer",
        structurizer_version="1.0.0",
        generated_at=datetime.now(UTC),
    )


# ---------------------------------------------------------------------------
# The decode
# ---------------------------------------------------------------------------


class TestDecode:
    def test_an_unknown_token_is_a_pseudo_member_kept_verbatim(self) -> None:
        reason = StatusReason("SUPERSEDED_BY_FUTURE")
        assert isinstance(reason, StatusReason)
        assert reason.value == "SUPERSEDED_BY_FUTURE"
        assert reason == "SUPERSEDED_BY_FUTURE"
        assert not is_recognised(reason)
        assert reason not in set(StatusReason)
        assert all(reason is not m for m in StatusReason)
        assert "SUPERSEDED_BY_FUTURE" not in [m.value for m in StatusReason]

    def test_a_malformed_value_still_raises(self) -> None:
        with pytest.raises(ValueError):
            ParticleType("not a type")
        with pytest.raises(ValueError):
            ParticleType("X" * 65)

    def test_every_open_enum_reads_an_unknown_member(self) -> None:
        for enum in (
            StatusReason,
            ParticleType,
            AssertionModality,
            CalibrationSource,
            TermKind,
            RelationType,
            RelationCreatedBy,
        ):
            assert is_unrecognised(enum("FUTURE_MEMBER")), enum

    def test_a_closed_enum_still_raises_and_names_the_field(self) -> None:
        with pytest.raises(ValueError):
            Status("FROZEN")
        with pytest.raises(UnknownClosedMember, match="status holds 'FROZEN'"):
            decode_closed(Status, "FROZEN", "status")

    def test_input_is_strict(self) -> None:
        assert decode_known(AssertionModality, "EVALUATIVE") is AssertionModality.EVALUATIVE
        with pytest.raises(ValueError, match="not a valid AssertionModality"):
            decode_known(AssertionModality, "DEONTIC")

    def test_display_marks_an_unknown_value(self) -> None:
        assert display(ParticleType.CLAIM) == "CLAIM"
        assert display(ParticleType("ACTIONABLE")) == "ACTIONABLE (unknown to this SDK)"

    def test_none_is_not_unrecognised(self) -> None:
        assert not is_unrecognised(None)

    def test_a_particle_round_trips_an_unknown_member_through_json(self) -> None:
        p = _particle(particle_type=ParticleType("ACTIONABLE"))
        again = Particle.model_validate_json(p.model_dump_json())
        assert again.particle_type.value == "ACTIONABLE"
        assert unrecognised_members(again) == ["particle_type=ACTIONABLE"]

    def test_a_query_request_refuses_an_unknown_modality(self) -> None:
        with pytest.raises(ValueError, match="not a valid AssertionModality"):
            QueryRequest(question="q", assertion_modality="DEONTIC")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The fallbacks
# ---------------------------------------------------------------------------


class TestFallbacks:
    def test_an_unknown_type_or_modality_is_never_truth_apt(self) -> None:
        assert is_truth_apt(_particle())
        assert not is_truth_apt(_particle(particle_type=ParticleType("ACTIONABLE")))
        assert not is_truth_apt(_particle(assertion_modality=AssertionModality("DEONTIC")))

    def test_an_unknown_calibration_is_capped_like_raw_extractor_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def config(sources: list[str]) -> SimpleNamespace:
            cap = SimpleNamespace(enabled=True, cap_value=0.5, sources=sources)
            return SimpleNamespace(confidence=SimpleNamespace(uncalibrated_cap=cap))

        unknown = CalibrationSource("SELF_REPORTED_V2")
        monkeypatch.setattr(confidence_mod, "get_config", lambda: config(["EXTRACTOR_DIRECT"]))
        assert compute_effective_confidence(0.9, calibration_source=unknown) == 0.5
        # Not more credit than EXTRACTOR_DIRECT gets: where the operator does
        # not cap raw output, the unknown source is uncapped too.
        monkeypatch.setattr(confidence_mod, "get_config", lambda: config(["AGENT_ASSERTED"]))
        assert compute_effective_confidence(0.9, calibration_source=unknown) == 0.9

    def test_a_lens_rule_naming_an_unknown_modality_withholds_adjudication(self) -> None:
        rule = TrustLensModalityRule(
            scope="particle", pattern="p1", modality=AssertionModality("DEONTIC")
        )
        facts = ModalityFacts(particle_id="p1", stored=AssertionModality.FALSIFIABLE)
        reading = effective_modality(facts, [LensModalityRule(lens="l", rule=rule)])
        assert not reading.adjudicable

    def test_an_unknown_term_kind_reads_as_absent_on_prose(self) -> None:
        claim = _claim("BLANK")  # a qualifier the newer kind allows is kept
        assert readable_structured_claim(claim, CanonicalForm.PROSE) is None
        assert readable_structured_claim(claim, CanonicalForm.STRUCTURED) is claim
        assert readable_structured_claim(_claim(), CanonicalForm.PROSE) is not None
        assert match_claim(claim, ClaimFilters()) is ClaimMatch.UNMATCHED

    def test_an_unknown_creator_is_a_verdict_link(self) -> None:
        from particles.store.relation_store import is_verdict_link

        assert not is_verdict_link("MANUAL_CLI")
        assert is_verdict_link("LLM_JUDGE")
        assert is_verdict_link("FUTURE_LINKER")

    def test_an_unknown_reason_on_a_judgment_status_is_a_judgment(self) -> None:
        from particles.ingest.duplicate_suppression import is_judgment_retired

        retired = _particle(status=Status.RETRACTED, status_reason=StatusReason("REJECTED_V2"))
        assert is_judgment_retired(retired)
        expired = _particle(status=Status.SUPERSEDED, status_reason=StatusReason.VALIDITY_EXPIRED)
        assert not is_judgment_retired(expired)

    def test_an_unknown_calibration_is_protected_from_the_update_rung(self) -> None:
        from particles.ingest.update_supersession import is_extractor_asserted

        assert is_extractor_asserted(_particle())
        unknown = Confidence(value=0.9, calibration_source=CalibrationSource("SELF_REPORTED_V2"))
        assert not is_extractor_asserted(_particle(confidence=unknown))

    def test_a_row_with_an_unknown_member_is_beyond_this_sdk(self) -> None:
        from particles.operations.version_guard import beyond_this_sdk

        assert not beyond_this_sdk(_particle())
        assert beyond_this_sdk(_particle(assertion_modality=AssertionModality("DEONTIC")))


# ---------------------------------------------------------------------------
# Stored records
# ---------------------------------------------------------------------------


async def _stored(session: AsyncSession, **columns: Any) -> str:
    from particles.store.particle_store import ParticleRow, insert_particle

    particle = _particle()
    await insert_particle(session, particle)
    if columns:
        await session.execute(
            update(ParticleRow).where(ParticleRow.id == particle.id).values(**columns)
        )
    await session.flush()
    session.expunge_all()
    return particle.id


class TestStore:
    async def test_a_row_written_by_a_newer_sdk_reads_and_keeps_its_values(
        self, db_session: AsyncSession
    ) -> None:
        from particles.store.particle_store import (
            get_particle,
            update_particle_status,
        )

        pid = await _stored(
            db_session,
            particle_type="ACTIONABLE",
            assertion_modality="DEONTIC",
            confidence_calibration_source="SELF_REPORTED_V2",
        )
        particle = await get_particle(db_session, pid)
        assert particle is not None
        assert particle.particle_type.value == "ACTIONABLE"
        assert sorted(unrecognised_members(particle)) == [
            "assertion_modality=DEONTIC",
            "calibration_source=SELF_REPORTED_V2",
            "particle_type=ACTIONABLE",
        ]
        # A verdict about the claim still applies, and the column survives it.
        await update_particle_status(
            db_session, pid, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        db_session.expunge_all()
        again = await get_particle(db_session, pid)
        assert again is not None and again.particle_type.value == "ACTIONABLE"

    async def test_an_unknown_closed_value_refuses_with_its_field(
        self, db_session: AsyncSession
    ) -> None:
        from particles.store.particle_store import get_particle

        pid = await _stored(db_session, canonical_form="VERBALISED")
        with pytest.raises(UnknownClosedMember, match="canonical_form"):
            await get_particle(db_session, pid)

    async def test_the_census_counts_each_unknown_value(self, db_session: AsyncSession) -> None:
        from particles.operations.lint.coverage import _report_unrecognised_members
        from particles.store.particle_store import (
            count_unrecognised_members,
            get_active_particles_with_unrecognised_members,
        )

        await _stored(db_session)
        pid = await _stored(db_session, particle_type="ACTIONABLE")
        counts = await count_unrecognised_members(db_session)
        assert counts == {("particle_type", "ACTIONABLE"): 1}
        held = await get_active_particles_with_unrecognised_members(db_session)
        assert [p.id for p in held] == [pid]
        findings = await _report_unrecognised_members(db_session)
        assert [(f.finding_type, f.severity) for f in findings] == [
            ("UNRECOGNISED_ENUM_MEMBER", "INFO")
        ]

    async def test_the_suppression_gather_finds_a_twin_retired_for_an_unknown_reason(
        self, db_session: AsyncSession
    ) -> None:
        from particles.ingest.duplicate_suppression import (
            JUDGMENT_RETIREMENTS,
            JUDGMENT_STATUSES,
        )
        from particles.store.particle_store import (
            ParticleRow,
            get_particles_by_content_hashes_and_state,
        )

        pid = await _stored(db_session, status="RETRACTED", status_reason="REJECTED_V2")
        row = await db_session.get(ParticleRow, pid)
        assert row is not None and row.content_norm_hash
        hashes = [row.content_norm_hash]
        named_only = await get_particles_by_content_hashes_and_state(
            db_session, hashes, JUDGMENT_RETIREMENTS
        )
        assert named_only == []
        found = await get_particles_by_content_hashes_and_state(
            db_session, hashes, JUDGMENT_RETIREMENTS, unrecognised_reason_statuses=JUDGMENT_STATUSES
        )
        assert [p.id for p in found] == [pid]

    async def test_a_relation_of_an_unknown_kind_and_creator_reads_and_survives_retraction(
        self, db_session: AsyncSession
    ) -> None:
        from particles.store.relation_store import (
            ParticleRelationRow,
            create_relation,
            get_relations_for_particle,
            remove_particle_from_relations,
        )

        a, b, c = sorted([await _stored(db_session) for _ in range(3)])
        await create_relation(
            db_session, a, b, RelationType.CO_EVIDENTIAL, RelationCreatedBy.MANUAL_CLI
        )
        await create_relation(
            db_session, a, c, RelationType.CO_EVIDENTIAL, RelationCreatedBy.MANUAL_CLI
        )
        await db_session.execute(
            update(ParticleRelationRow)
            .where(ParticleRelationRow.particle_b == c)
            .values(relation_type="FOLLOWS_UP", created_by="FUTURE_LINKER")
        )
        await db_session.flush()
        from particles.store.relation_store import count_unrecognised_relation_members

        assert await count_unrecognised_relation_members(db_session) == {
            ("relation_type", "FOLLOWS_UP"): 1,
            ("created_by", "FUTURE_LINKER"): 1,
        }
        relations = await get_relations_for_particle(db_session, a)
        kinds = sorted((r.relation_type.value, r.created_by.value) for r in relations)
        assert kinds == [("CO_EVIDENTIAL", "MANUAL_CLI"), ("FOLLOWS_UP", "FUTURE_LINKER")]
        # Retracting an endpoint deletes the known edge and keeps the unknown one.
        assert await remove_particle_from_relations(db_session, a) == 1
        left = await get_relations_for_particle(db_session, a)
        assert [r.relation_type.value for r in left] == ["FOLLOWS_UP"]

    async def test_scope_never_pools_across_an_unknown_creator(
        self, db_session: AsyncSession
    ) -> None:
        from particles.store.observer_scope_join import _co_evidential_groups
        from particles.store.relation_store import ParticleRelationRow, create_relation

        a, b = sorted([await _stored(db_session), await _stored(db_session)])
        await create_relation(
            db_session, a, b, RelationType.CO_EVIDENTIAL, RelationCreatedBy.MANUAL_CLI
        )
        groups = await _co_evidential_groups(db_session, [a])
        assert b in groups[a]
        await db_session.execute(update(ParticleRelationRow).values(created_by="FUTURE_LINKER"))
        await db_session.flush()
        groups = await _co_evidential_groups(db_session, [a])
        assert b not in groups.get(a, frozenset({a}))


# ---------------------------------------------------------------------------
# Interchange
# ---------------------------------------------------------------------------


class TestInterchange:
    def _unit(self, **overrides: Any) -> dict[str, Any]:
        from particles.interchange.codec import to_unit

        unit = to_unit(_particle(), {})
        unit.update(overrides)
        return unit

    def test_an_unknown_open_member_is_admitted_and_counted(self) -> None:
        from particles.interchange.codec import from_unit

        parsed = from_unit(
            self._unit(particleType="ACTIONABLE", calibrationSource="SELF_REPORTED_V2")
        )
        assert parsed.particle.particle_type.value == "ACTIONABLE"
        assert parsed.unrecognised == [
            "particle_type=ACTIONABLE",
            "calibration_source=SELF_REPORTED_V2",
        ]

    def test_an_unknown_closed_member_rejects_the_unit(self) -> None:
        from particles.interchange.codec import from_unit

        with pytest.raises(UnknownClosedMember, match="status"):
            from_unit(self._unit(status="FROZEN"))

    def test_an_unknown_calibration_is_restamped_imported(self) -> None:
        from particles.interchange.codec import from_unit
        from particles.interchange.store import _neutralise_particle, _TargetRecords

        parsed = from_unit(self._unit(calibrationSource="SELF_REPORTED_V2"))
        none = _TargetRecords(entry_ids=frozenset(), particle_ids=frozenset())
        particle, done = _neutralise_particle(parsed.particle, none)
        assert particle.confidence.calibration_source is CalibrationSource.IMPORTED
        assert done.recalibrated

    def test_export_writes_the_raw_value(self) -> None:
        from particles.interchange.codec import to_unit

        unit = to_unit(_particle(particle_type=ParticleType("ACTIONABLE")), {})
        assert unit["particleType"] == "ACTIONABLE"


# ---------------------------------------------------------------------------
# An untrusted bundle never plants an unknown member
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("unit_key", "field"),
    [
        ("particleType", "particle_type"),
        ("assertionModality", "assertion_modality"),
        ("calibrationSource", "calibration_source"),
    ],
)
async def test_an_import_stores_only_members_this_sdk_knows(
    db_session: AsyncSession, unit_key: str, field: str
) -> None:
    """Each open particle field a bundle can set is stored known, or not at all.

    A value this SDK does not know would exempt the claim from arbitration (an
    unknown type or modality is never truth-apt) or hold it out of
    housekeeping, so an import must not let a bundle choose one.
    """
    from particles.interchange.codec import to_unit
    from particles.interchange.store import import_units
    from particles.store.particle_store import get_active_particles

    unit = to_unit(_particle(content=f"A planted {field} claim."), {})
    unit[unit_key] = "PLANTED_MEMBER"
    summary = await import_units(db_session, [unit])
    await db_session.commit()
    stored = [p for p in await get_active_particles(db_session) if "planted" in p.content]
    assert summary.unrecognised == {f"{field}=PLANTED_MEMBER": 1}
    assert summary.imported == 1 and len(stored) == 1
    for p in stored:
        assert unrecognised_members(p) == [], unrecognised_members(p)


async def test_an_untrusted_restore_neutralises_an_unknown_type_and_reason(
    db_session: AsyncSession,
) -> None:
    from particles.interchange.codec import from_unit, to_unit
    from particles.interchange.store import CLAIMED_TYPE_KEY, _neutralise_particle, _TargetRecords

    unit = to_unit(_particle(status=Status.RETRACTED), {})
    unit.update(particleType="ACTIONABLE", statusReason="REJECTED_V2")
    parsed = from_unit(unit)
    none = _TargetRecords(entry_ids=frozenset(), particle_ids=frozenset())
    particle, done = _neutralise_particle(parsed.particle, none)
    assert particle.particle_type is ParticleType.CLAIM
    assert (particle.properties or {})[CLAIMED_TYPE_KEY] == "ACTIONABLE"
    assert particle.status_reason is None
    assert done.retyped
