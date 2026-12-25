# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Particle interchange codec + JSONL container (Part A).

Covers round-trip substrate fidelity, the substrate-only rule (no derived
quantities), subjects-travel-by-external-reference, bare-local subjects, fresh
id on decode (source UUID is origin metadata only), and JSONL round-tripping.
"""

from __future__ import annotations

import pathlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from particles.core.schema import (
    AssertionModality,
    Confidence,
    ExternalRef,
    ExtractorRef,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    Subject,
    UncertaintyNature,
    ValidKind,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.extraction.polarity import (
    POLARITY_DECLINED,
    POLARITY_HYPOTHETICAL,
    POLARITY_KEY,
    is_non_asserted,
)
from particles.extraction.scope import (
    SCOPE_ACTION_KEY,
    SCOPE_ACTION_OBSERVE,
    SCOPE_DOCUMENT_META,
    SCOPE_KEY,
    is_excluded_document_meta,
)
from particles.interchange import (
    CONTEXT_URL,
    FORMAT_VERSION,
    from_unit,
    read_jsonl,
    read_yaml_ld,
    to_unit,
    write_jsonl,
    write_yaml_ld,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession


def _particle() -> Particle:
    return Particle(
        content="Water is H2O.",
        confidence=Confidence(
            value=0.91,
            variance=0.01,
            calibration_source=CalibrationSource.EXTRACTOR_DIRECT,
            calibration_method="temperature_scaling",
            calibration_ref="cal-1",
        ),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE,
                corpus_entry_id="e1",
                snapshot_id="s1",
                location="p3",
                chunk_hash="abc",
            )
        ],
        asserted_by="general-extractor",
        extractor_ref={"name": "general-extractor", "version": "0.6.0"},
        tags=["physics/chemistry"],
        properties={"nmo:hasWeight": 0.75},
        context_fingerprint="fp123",
        subject_ids=["sid-water", "sid-bare"],
        assertion_modality=AssertionModality.EXPERIENTIAL,
        valid_from=datetime(2026, 10, 10, tzinfo=UTC),
        valid_kind=ValidKind.STATE,
    )


def _subjects() -> dict[str, Subject]:
    return {
        "sid-water": Subject(
            id="sid-water",
            canonical_name="Water",
            asserted_by="t",
            aliases=["H2O"],
            external_ids=[
                ExternalRef(
                    namespace="wikidata", id="Q283", uri="http://www.wikidata.org/entity/Q283"
                )
            ],
        ),
        "sid-bare": Subject(id="sid-bare", canonical_name="Local Thing", asserted_by="t"),
    }


def test_unit_envelope_and_substrate_only() -> None:
    unit = to_unit(_particle(), _subjects())

    assert unit["@context"] == CONTEXT_URL
    assert unit["@type"] == "Particle"
    assert unit["formatVersion"] == FORMAT_VERSION
    assert unit["schemaVersion"] == "1.0.0"
    assert unit["confidenceValue"] == 0.91
    assert unit["calibrationMethod"] == "temperature_scaling"

    # Substrate only: no derived / per-observer quantities ever serialize.
    assert "effectiveConfidence" not in unit
    assert "calibratedConfidence" not in unit


def test_subjects_travel_by_external_reference() -> None:
    unit = to_unit(_particle(), _subjects())
    refs = {s.get("canonicalName"): s for s in unit["subjects"]}

    water = refs["Water"]
    assert water["externalRefs"] == [
        {
            "namespace": "wikidata",
            "externalId": "Q283",
            "uri": "http://www.wikidata.org/entity/Q283",
        }
    ]
    # QID-less subject carries no external refs (imports bare-local).
    assert refs["Local Thing"]["externalRefs"] == []


def test_round_trip_preserves_substrate() -> None:
    p = _particle()
    parsed = from_unit(to_unit(p, _subjects()))
    rp = parsed.particle

    assert rp.content == p.content
    assert rp.confidence.value == p.confidence.value
    assert rp.confidence.variance == p.confidence.variance
    assert rp.confidence.calibration_method == "temperature_scaling"
    assert rp.uncertainty_nature == p.uncertainty_nature
    assert rp.assertion_modality == AssertionModality.EXPERIENTIAL  # substrate
    assert rp.provenance[0].corpus_entry_id == "e1"
    assert rp.provenance[0].location == "p3"
    assert rp.provenance[0].chunk_hash == "abc"
    assert rp.tags == ["physics/chemistry"]
    assert rp.valid_from == datetime(2026, 10, 10, tzinfo=UTC)  # world time
    assert rp.valid_kind is ValidKind.STATE
    assert rp.properties == {"nmo:hasWeight": 0.75}
    assert rp.context_fingerprint == "fp123"
    assert rp.extractor_ref == ExtractorRef(name="general-extractor", version="0.6.0")

    # Source UUID is origin metadata only — decode mints a fresh id and no
    # subject_ids (import assigns them after resolving the refs). (§3)
    assert rp.id != p.id
    assert parsed.source_particle_id == p.id
    assert rp.subject_ids == []

    names = {s.canonical_name for s in parsed.subjects}
    assert names == {"Water", "Local Thing"}
    water_ref = next(s for s in parsed.subjects if s.canonical_name == "Water")
    assert water_ref.external_refs[0].namespace == "wikidata"
    assert water_ref.external_refs[0].id == "Q283"


def test_jsonl_round_trip() -> None:
    units = [to_unit(_particle(), _subjects()), to_unit(_particle(), _subjects())]
    text = write_jsonl(units)
    assert text.count("\n") == 2
    assert read_jsonl(text) == units
    # And the decoded units still parse.
    assert from_unit(read_jsonl(text)[0]).particle.content == "Water is H2O."


def test_yaml_ld_round_trip() -> None:
    """YAML-LD MUST round-trip to the canonical document model."""
    units = [to_unit(_particle(), _subjects()), to_unit(_particle(), _subjects())]
    text = write_yaml_ld(units)
    # One YAML document (a single top-level sequence), not one-per-line framing.
    assert read_yaml_ld(text) == units
    # The decoded units still parse, exactly as the JSONL path.
    assert from_unit(read_yaml_ld(text)[0]).particle.content == "Water is H2O."
    # ISO datetime strings must survive as strings — YAML's implicit timestamp
    # resolver would otherwise coerce them to datetime objects and break the
    # substrate round-trip. write_yaml_ld quotes them; assert the type holds.
    assert read_yaml_ld(text)[0]["assertedAt"] == units[0]["assertedAt"]
    assert isinstance(read_yaml_ld(text)[0]["assertedAt"], str)


def test_yaml_ld_is_byte_equivalent_to_jsonl_document_model() -> None:
    """JSON-LD → YAML-LD → JSON-LD is byte-equivalent at the document-model level.

    Key order / concrete syntax may differ between the two containers; the parsed
    document model may not. Both containers decode to the identical unit dicts.
    """
    units = [to_unit(_particle(), _subjects())]
    assert read_yaml_ld(write_yaml_ld(units)) == read_jsonl(write_jsonl(units)) == units


def test_yaml_ld_empty_document_reads_as_no_units() -> None:
    assert read_yaml_ld("") == []
    assert read_yaml_ld(write_yaml_ld([])) == []


def test_yaml_ld_rejects_non_sequence_top_level() -> None:
    """A mapping (or scalar) at the top level is a malformed member, not a unit."""
    with pytest.raises(ValueError, match="sequence of units"):
        read_yaml_ld("content: not a list\n")


def test_yaml_ld_rejects_non_mapping_entry() -> None:
    with pytest.raises(ValueError, match="mapping units"):
        read_yaml_ld("- just a string\n- 42\n")


async def test_export_import_round_trip_across_stores(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Export from store A and import into store B: the particle lands and its
    subject resolves by external reference (Part B)."""
    from unittest.mock import MagicMock

    import numpy as np

    import particles._orm_modules  # noqa: F401
    from particles import embeddings as ep
    from particles.config import get_config
    from particles.db import DEFAULT_STORE, Base, get_engine, reset_engine, session_scope
    from particles.interchange.store import export_active, import_units
    from particles.store.particle_store import get_active_particles, insert_particle
    from particles.store.subject_store import find_by_external_ref, insert_subject

    cfg = get_config()
    cfg.storage.database_url = f"sqlite+aiosqlite:///{tmp_path}/a.db"
    cfg.storage.stores = {"b": f"sqlite+aiosqlite:///{tmp_path}/b.db"}
    for handle in (DEFAULT_STORE, "b"):
        engine = get_engine(handle)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    # Fixed-vector embedding mock so import's re-embed needs no real model.
    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
    original_model = ep._embedding_model
    ep.set_embedding_model(mock_model)
    try:
        subj = _subjects()["sid-water"]
        async with session_scope(DEFAULT_STORE) as s:
            await insert_subject(s, subj)
            p = _particle().model_copy(update={"subject_ids": [subj.id]})
            await insert_particle(s, p, [0.1, 0.2, 0.3, 0.4])
            await s.commit()

        async with session_scope(DEFAULT_STORE) as s:
            units = await export_active(s)
        assert len(units) == 1
        assert units[0]["content"] == "Water is H2O."

        async with session_scope("b") as s:
            summary = await import_units(s, units)
            await s.commit()
        assert summary.imported == 1
        assert summary.subjects_created == 1

        async with session_scope("b") as s:
            particles = await get_active_particles(s)
            water = next(p for p in particles if p.content == "Water is H2O.")
            assert len(water.subject_ids) == 1
            # Chunk-level provenance precision survives store A's provenance_json,
            # the wire unit, and store B's provenance_json (F4.7).
            assert water.provenance[0].chunk_hash == "abc"
            assert water.provenance[0].location == "p3"
            # Subject resolved/created under its external reference (the join key).
            assert await find_by_external_ref(s, "wikidata", "Q283") is not None
    finally:
        ep.set_embedding_model(original_model)
        for handle in (DEFAULT_STORE, "b"):
            await get_engine(handle).dispose()
        reset_engine()


async def test_store_bundle_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A store-export bundle carries particles AND standalone subjects."""
    from unittest.mock import MagicMock

    import numpy as np

    import particles._orm_modules  # noqa: F401
    from particles import embeddings as ep
    from particles.config import get_config
    from particles.core.schema import ExternalRef, Subject
    from particles.db import DEFAULT_STORE, Base, get_engine, reset_engine, session_scope
    from particles.interchange.store import export_store_bundle, import_store_bundle
    from particles.store.particle_store import get_active_particles, insert_particle
    from particles.store.subject_store import (
        find_by_external_ref,
        insert_subject,
        list_all_subjects,
    )

    cfg = get_config()
    cfg.storage.database_url = f"sqlite+aiosqlite:///{tmp_path}/a.db"
    cfg.storage.stores = {"b": f"sqlite+aiosqlite:///{tmp_path}/b.db"}
    for handle in (DEFAULT_STORE, "b"):
        engine = get_engine(handle)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
    original_model = ep._embedding_model
    ep.set_embedding_model(mock_model)
    try:
        linked = _subjects()["sid-water"]
        # A standalone subject with no particle — must still travel in the bundle.
        orphan = Subject(
            canonical_name="Helium",
            asserted_by="t",
            external_ids=[ExternalRef(namespace="wikidata", id="Q560")],
        )
        async with session_scope(DEFAULT_STORE) as s:
            await insert_subject(s, linked)
            await insert_subject(s, orphan)
            p = _particle().model_copy(update={"subject_ids": [linked.id]})
            await insert_particle(s, p, [0.1, 0.2, 0.3, 0.4])
            await s.commit()
            bundle = await export_store_bundle(s)

        assert set(bundle) == {"manifest.json", "particles.jsonl", "subjects.jsonl"}

        async with session_scope("b") as s:
            summary = await import_store_bundle(s, bundle)
            await s.commit()
        assert summary.imported == 1

        async with session_scope("b") as s:
            assert any(p.content == "Water is H2O." for p in await get_active_particles(s))
            # Both the linked and the orphan subject crossed over (by external ref).
            assert await find_by_external_ref(s, "wikidata", "Q283") is not None
            assert await find_by_external_ref(s, "wikidata", "Q560") is not None
            assert len(await list_all_subjects(s)) == 2
    finally:
        ep.set_embedding_model(original_model)
        for handle in (DEFAULT_STORE, "b"):
            await get_engine(handle).dispose()
        reset_engine()


def test_cli_interchange_export_import_smoke(cli_db, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The `interchange export`/`import` CLI wiring round-trips on an empty store."""
    from typer.testing import CliRunner

    from particles.api.cli import app

    runner = CliRunner()
    bundle_dir = tmp_path / "bundle"

    res = runner.invoke(app, ["interchange", "export", "-o", str(bundle_dir)])
    assert res.exit_code == 0, res.output
    assert (bundle_dir / "manifest.json").exists()

    res = runner.invoke(app, ["interchange", "import", str(bundle_dir)])
    assert res.exit_code == 0, res.output

    # Missing bundle dir is a clean error, not a traceback.
    res = runner.invoke(app, ["interchange", "import", str(tmp_path / "nope")])
    assert res.exit_code == 1


def test_cli_interchange_import_refuses_another_major_cleanly(cli_db, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A bundle of another schema major is a clean exit 1 naming the cause."""
    import json

    from typer.testing import CliRunner

    from particles.api.cli import app

    runner = CliRunner()
    bundle_dir = tmp_path / "bundle"
    assert runner.invoke(app, ["interchange", "export", "-o", str(bundle_dir)]).exit_code == 0
    manifest = bundle_dir / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps({**data, "schemaVersion": "2.0.0"}), encoding="utf-8")

    for verb in ("import", "restore"):
        res = runner.invoke(app, ["interchange", verb, str(bundle_dir)])
        assert res.exit_code == 1, res.output
        assert "failed" in res.output and "2.0.0" in res.output
        assert res.exception is None or isinstance(res.exception, SystemExit)


# ---------------------------------------------------------------------------
# Restore — id-preserving, no-reconcile reconstruction
# ---------------------------------------------------------------------------


async def _seed_two_stores(tmp_path):  # type: ignore[no-untyped-def]
    """Configure a source store ``default`` and an empty target store ``b``."""
    import particles._orm_modules  # noqa: F401
    from particles.config import get_config
    from particles.db import DEFAULT_STORE, Base, get_engine, session_scope

    cfg = get_config()
    cfg.storage.database_url = f"sqlite+aiosqlite:///{tmp_path}/a.db"
    cfg.storage.stores = {"b": f"sqlite+aiosqlite:///{tmp_path}/b.db"}
    for handle in (DEFAULT_STORE, "b"):
        engine = get_engine(handle)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    return DEFAULT_STORE, "b", session_scope


async def test_restore_preserves_origin_ids_unlike_import(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Restore keeps the source particle + subject ids verbatim.

    The contrast with import: import routes through reconcile and mints a *fresh*
    id (the source rides as ``sourceParticleId`` only); restore reconstructs the
    store's own ids unchanged.
    """
    from unittest.mock import MagicMock

    import numpy as np

    from particles import embeddings as ep
    from particles.db import get_engine, reset_engine
    from particles.interchange.store import export_store_bundle, restore_store_bundle
    from particles.store.particle_store import get_active_particles
    from particles.store.subject_store import get_subject, insert_subject

    src, dst, session_scope = await _seed_two_stores(tmp_path)

    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
    original_model = ep._embedding_model
    ep.set_embedding_model(mock_model)
    try:
        subj = _subjects()["sid-water"]
        async with session_scope(src) as s:
            await insert_subject(s, subj)
            p = _particle().model_copy(update={"subject_ids": [subj.id]})
            from particles.store.particle_store import insert_particle

            await insert_particle(s, p, [0.1, 0.2, 0.3, 0.4])
            await s.commit()
            bundle = await export_store_bundle(s)

        async with session_scope(dst) as s:
            summary = await restore_store_bundle(s, bundle)
            await s.commit()
        assert summary.particles == 1
        assert summary.subjects == 1

        async with session_scope(dst) as s:
            particles = await get_active_particles(s)
            assert len(particles) == 1
            restored = particles[0]
            # Origin id preserved verbatim (NOT a fresh id, as import would mint).
            assert restored.id == p.id
            assert restored.subject_ids == [subj.id]
            # The subject is reachable under its origin id, links rebuilt.
            assert await get_subject(s, subj.id) is not None
    finally:
        ep.set_embedding_model(original_model)
        for handle in (src, dst):
            await get_engine(handle).dispose()
        reset_engine()


async def test_restore_refuses_non_empty_target(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Restore into a populated store is a RestoreError, never a silent merge."""
    from unittest.mock import MagicMock

    import numpy as np

    from particles import embeddings as ep
    from particles.db import get_engine, reset_engine
    from particles.interchange.store import (
        RestoreError,
        export_store_bundle,
        restore_store_bundle,
    )
    from particles.store.particle_store import insert_particle

    src, dst, session_scope = await _seed_two_stores(tmp_path)

    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
    original_model = ep._embedding_model
    ep.set_embedding_model(mock_model)
    try:
        async with session_scope(src) as s:
            await insert_particle(s, _particle().model_copy(update={"subject_ids": []}), None)
            await s.commit()
            bundle = await export_store_bundle(s)

        # Target store already holds a particle → refuse.
        async with session_scope(dst) as s:
            await insert_particle(
                s,
                _particle().model_copy(update={"content": "other", "subject_ids": []}),
                None,
            )
            await s.commit()
        async with session_scope(dst) as s:
            with pytest.raises(RestoreError, match="empty target store"):
                await restore_store_bundle(s, bundle)
    finally:
        ep.set_embedding_model(original_model)
        for handle in (src, dst):
            await get_engine(handle).dispose()
        reset_engine()


async def test_restore_does_not_reconcile(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Restore inserts directly — two contradictory claims both land, no §6.6 demotion.

    Import would run the §6.6 ladder and could demote/merge one of a contradictory
    pair; restore is a faithful reconstruction, so both ACTIVE particles survive
    with their stored status and ids intact.
    """
    from unittest.mock import MagicMock

    import numpy as np

    from particles import embeddings as ep
    from particles.core.schema import Confidence, Particle, UncertaintyNature
    from particles.db import get_engine, reset_engine
    from particles.interchange import write_jsonl
    from particles.interchange.store import export_active, restore_store_bundle
    from particles.store.particle_store import get_active_particles, insert_particle

    src, dst, session_scope = await _seed_two_stores(tmp_path)

    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
    original_model = ep._embedding_model
    ep.set_embedding_model(mock_model)
    try:

        def _claim(content: str) -> Particle:
            return Particle(
                content=content,
                confidence=Confidence(
                    value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                ),
                uncertainty_nature=UncertaintyNature.EPISTEMIC,
                asserted_by="general-extractor",
            )

        p_yes = _claim("The sky is blue.")
        p_no = _claim("The sky is not blue.")
        async with session_scope(src) as s:
            await insert_particle(s, p_yes, [0.1, 0.2, 0.3, 0.4])
            await insert_particle(s, p_no, [0.1, 0.2, 0.3, 0.4])
            await s.commit()
            units = await export_active(s)
        bundle = {"particles.jsonl": write_jsonl(units)}

        async with session_scope(dst) as s:
            summary = await restore_store_bundle(s, bundle)
            await s.commit()
        assert summary.particles == 2

        async with session_scope(dst) as s:
            restored = await get_active_particles(s)
            # Both survive ACTIVE (no reconcile demotion) with origin ids preserved.
            assert {p.id for p in restored} == {p_yes.id, p_no.id}
    finally:
        ep.set_embedding_model(original_model)
        for handle in (src, dst):
            await get_engine(handle).dispose()
        reset_engine()


def test_cli_interchange_restore_smoke(cli_db, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The `interchange restore` CLI accepts a single JSONL file and refuses a non-empty store."""
    from typer.testing import CliRunner

    from particles.api.cli import app
    from particles.interchange import write_jsonl

    runner = CliRunner()

    unit = to_unit(_particle().model_copy(update={"subject_ids": []}), {})
    corpus = tmp_path / "x.corpus.jsonl"
    corpus.write_text(write_jsonl([unit]), encoding="utf-8")

    # Fresh (empty) store → restore succeeds.
    res = runner.invoke(app, ["interchange", "restore", str(corpus)])
    assert res.exit_code == 0, res.output
    assert "Restored 1 particle" in res.output

    # Now the store is populated → restore refuses with a clean exit 1, no traceback.
    res = runner.invoke(app, ["interchange", "restore", str(corpus)])
    assert res.exit_code == 1, res.output
    assert "Restore failed" in res.output

    # Missing path is a clean error.
    res = runner.invoke(app, ["interchange", "restore", str(tmp_path / "nope")])
    assert res.exit_code == 1


# ---------------------------------------------------------------------------
# Security hardening (review F22 / F28 / F32)
# ---------------------------------------------------------------------------


def test_read_jsonl_rejects_unit_count_over_cap(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """F22: read_jsonl fails closed past the per-member unit-count cap."""
    from particles.interchange import jsonl as jsonl_mod

    monkeypatch.setattr(jsonl_mod, "_MAX_UNITS", 2)

    ok = write_jsonl([{"i": 0}, {"i": 1}])
    assert jsonl_mod.read_jsonl(ok) == [{"i": 0}, {"i": 1}]  # at the cap is fine

    too_many = write_jsonl([{"i": i} for i in range(3)])
    with pytest.raises(ValueError, match="unit import cap"):
        jsonl_mod.read_jsonl(too_many)


def test_read_jsonl_rejects_bytes_over_cap(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """F22: read_jsonl fails closed past the per-member byte cap."""
    from particles.interchange import jsonl as jsonl_mod

    monkeypatch.setattr(jsonl_mod, "_MAX_BUNDLE_BYTES", 32)

    small = write_jsonl([{"k": "v"}])
    assert jsonl_mod.read_jsonl(small) == [{"k": "v"}]

    oversized = write_jsonl([{"k": "x" * 100}])
    with pytest.raises(ValueError, match="byte import cap"):
        jsonl_mod.read_jsonl(oversized)


def test_read_bundle_members_rejects_symlink_escape(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """F28: a bundle member symlinked outside the bundle dir is refused."""
    from particles.api.cli.interchange import BundleEscapeError, _read_bundle_members

    # A secret file living outside the bundle directory.
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret", encoding="utf-8")

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    # A legitimate member reads fine.
    (bundle / "manifest.json").write_text("{}", encoding="utf-8")
    # A member symlink pointing at the outside file must be refused.
    escape = bundle / "particles.jsonl"
    escape.symlink_to(outside)

    with pytest.raises(BundleEscapeError, match="outside the bundle directory"):
        _read_bundle_members(bundle)


def test_read_bundle_members_allows_contained_members(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """F28: ordinary in-directory members (incl. an internal symlink) read fine."""
    from particles.api.cli.interchange import _read_bundle_members

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}", encoding="utf-8")
    real = bundle / "real.jsonl"
    real.write_text('{"k": 1}\n', encoding="utf-8")
    # A symlink that stays inside the bundle is contained, so it is allowed.
    (bundle / "alias.jsonl").symlink_to(real)

    files = _read_bundle_members(bundle)
    assert files["manifest.json"] == "{}"
    assert files["real.jsonl"] == '{"k": 1}\n'
    assert files["alias.jsonl"] == '{"k": 1}\n'


def test_contributor_ref_decode_rejects_extra_keys() -> None:
    """F32: a contributor object with unexpected keys fails loud on decode."""
    base = to_unit(_particle().model_copy(update={"subject_ids": []}), {})

    # A valid contributor object still decodes.
    valid = {**base, "contributors": [{"id": "github:torvalds", "role": "author"}]}
    parsed = from_unit(valid)
    assert parsed.particle.contributors is not None
    assert parsed.particle.contributors[0].id == "github:torvalds"

    # An extra/hostile key is rejected rather than silently dropped.
    hostile = {
        **base,
        "contributors": [{"id": "github:torvalds", "role": "author", "EVIL": 1}],
    }
    with pytest.raises(ValueError, match="unexpected key"):
        from_unit(hostile)


class TestLegacyPropertiesKeyNormalisation:
    """a bundle exported before the rename imports with the new keys.

    Alembic 035 reaches a *store*; it cannot reach a JSONL file on disk. Without
    normalisation at the decode seam, re-importing an old export would resurrect
    bare keys and silently un-hide its DECLINED / DOCUMENT_META particles, since
    the visibility predicates read only the prefixed spelling.
    """

    def _unit_with(self, properties: dict[str, object]) -> dict[str, object]:
        base = to_unit(_particle().model_copy(update={"subject_ids": []}), {})
        return {**base, "properties": properties}

    def test_legacy_keys_are_rewritten(self) -> None:
        parsed = from_unit(
            self._unit_with(
                {
                    "polarity": POLARITY_DECLINED,
                    "scope": SCOPE_DOCUMENT_META,
                    "scope_action": SCOPE_ACTION_OBSERVE,
                    "nmo:hasWeight": 0.75,
                }
            )
        )
        assert parsed.particle.properties == {
            POLARITY_KEY: POLARITY_DECLINED,
            SCOPE_KEY: SCOPE_DOCUMENT_META,
            SCOPE_ACTION_KEY: SCOPE_ACTION_OBSERVE,
            "nmo:hasWeight": 0.75,
        }

    def test_the_predicates_see_a_legacy_unit_correctly(self) -> None:
        """The point of the rewrite: visibility survives the round trip."""
        declined = from_unit(self._unit_with({"polarity": POLARITY_DECLINED})).particle
        doc_meta = from_unit(self._unit_with({"scope": SCOPE_DOCUMENT_META})).particle

        assert is_non_asserted(declined.properties) is True
        assert is_excluded_document_meta(doc_meta.properties) is True

    def test_current_spelling_wins_over_a_stray_legacy_key(self) -> None:
        """A unit holding both is malformed; the prefixed key is the one meant."""
        parsed = from_unit(
            self._unit_with({"polarity": POLARITY_HYPOTHETICAL, POLARITY_KEY: POLARITY_DECLINED})
        )
        assert parsed.particle.properties == {POLARITY_KEY: POLARITY_DECLINED}

    def test_untouched_when_no_legacy_key_present(self) -> None:
        props: dict[str, object] = {"nmo:hasWeight": 0.75, POLARITY_KEY: POLARITY_DECLINED}
        assert from_unit(self._unit_with(props)).particle.properties == props
        # Absent / empty pass through untouched — the normaliser adds no shape.
        base = to_unit(_particle().model_copy(update={"subject_ids": []}), {})
        assert from_unit({**base, "properties": {}}).particle.properties == {}
        assert (
            from_unit({k: v for k, v in base.items() if k != "properties"}).particle.properties
            is None
        )


# ---------------------------------------------------------------------------
# YAML-LD container — cap parity, bundle wiring, CLI surface
# ---------------------------------------------------------------------------


def test_read_yaml_ld_rejects_unit_count_over_cap(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """F22: read_yaml_ld fails closed past the per-member unit-count cap, like JSONL."""
    from particles.interchange import yaml_ld as yaml_mod

    monkeypatch.setattr(yaml_mod, "_MAX_UNITS", 2)

    ok = write_yaml_ld([{"i": 0}, {"i": 1}])
    assert yaml_mod.read_yaml_ld(ok) == [{"i": 0}, {"i": 1}]  # at the cap is fine

    too_many = write_yaml_ld([{"i": i} for i in range(3)])
    with pytest.raises(ValueError, match="unit import cap"):
        yaml_mod.read_yaml_ld(too_many)


def test_read_yaml_ld_rejects_bytes_over_cap(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """F22: read_yaml_ld fails closed past the per-member byte cap, like JSONL."""
    from particles.interchange import yaml_ld as yaml_mod

    monkeypatch.setattr(yaml_mod, "_MAX_BUNDLE_BYTES", 32)

    small = write_yaml_ld([{"k": "v"}])
    assert yaml_mod.read_yaml_ld(small) == [{"k": "v"}]

    oversized = write_yaml_ld([{"k": "x" * 100}])
    with pytest.raises(ValueError, match="byte import cap"):
        yaml_mod.read_yaml_ld(oversized)


def _alias_document(field: str, depth: int, fanout: int) -> str:
    """One valid unit as YAML-LD whose ``field`` nests ``fanout ** depth`` aliased leaves."""
    import yaml

    from particles.interchange.codec import to_unit

    unit = to_unit(_particle().model_copy(update={"subject_ids": [], "properties": None}), {})
    unit.pop("basis", None)
    unit.pop("properties", None)
    text = yaml.safe_dump([unit], allow_unicode=True)
    lines = [f"  {field}:", "    l0: &a0 [x" + ", x" * (fanout - 1) + "]"]
    for i in range(1, depth):
        lines.append(f"    l{i}: &a{i} [" + ", ".join([f"*a{i - 1}"] * fanout) + "]")
    return text + "\n".join(lines) + "\n"


def test_a_yaml_ld_member_cannot_decode_past_the_byte_cap(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """R14: anchors and aliases cannot decode a member past its byte cap."""
    from particles.interchange import yaml_ld as yaml_mod
    from particles.interchange.codec import from_unit

    cap = 64 * 1024
    monkeypatch.setattr(yaml_mod, "_MAX_BUNDLE_BYTES", cap)
    text = _alias_document("basis", depth=5, fanout=10)  # 10**5 leaves
    assert len(text.encode()) < 4096

    try:
        parsed = [from_unit(u) for u in yaml_mod.read_yaml_ld(text)]
    except ValueError:
        return
    expanded = sum(len(p.particle.model_dump_json()) for p in parsed)
    assert expanded <= cap, f"{len(text)} input bytes decoded to a {expanded}-byte particle"


def test_a_self_referencing_yaml_ld_alias_is_refused() -> None:
    """R14: an anchor that contains its own alias is refused, not walked forever."""
    from particles.interchange import yaml_ld as yaml_mod

    with pytest.raises(ValueError, match="anchors and aliases"):
        yaml_mod.read_yaml_ld("- &a {basis: [*a]}\n")


def test_aliases_the_writer_emits_still_round_trip() -> None:
    """R14: the bound keeps the shared values ``safe_dump`` writes as aliases."""
    from particles.interchange import yaml_ld as yaml_mod

    shared = ["one", "two"]
    units = [{"a": shared, "b": shared}]
    text = write_yaml_ld(units)
    assert "*id" in text
    assert yaml_mod.read_yaml_ld(text) == units


async def test_an_imported_yaml_ld_member_stores_no_more_than_the_member_cap(  # type: ignore[no-untyped-def]
    db_session, monkeypatch
) -> None:
    """R14: a YAML-LD bundle member never stores a particle larger than the member cap."""
    from sqlalchemy import text

    from particles.interchange import yaml_ld as yaml_mod
    from particles.interchange.store import PARTICLES_BASE, import_store_bundle

    cap = 64 * 1024
    monkeypatch.setattr(yaml_mod, "_MAX_BUNDLE_BYTES", cap)
    member = _alias_document("properties", depth=5, fanout=10)
    assert len(member.encode()) < 4096
    try:
        await import_store_bundle(db_session, {f"{PARTICLES_BASE}.yaml": member})
    except ValueError:
        return
    await db_session.flush()
    rows = (await db_session.execute(text("SELECT properties_json FROM particles"))).all()
    stored = max((len(r[0] or "") for r in rows), default=0)
    assert stored <= cap, f"{len(member)} member bytes stored a {stored}-byte properties column"


async def test_store_bundle_yaml_container_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A YAML-LD store bundle carries the same knowledge-graph core and re-imports."""
    from unittest.mock import MagicMock

    import numpy as np

    import particles._orm_modules  # noqa: F401
    from particles import embeddings as ep
    from particles.config import get_config
    from particles.core.schema import ExternalRef, Subject
    from particles.db import DEFAULT_STORE, Base, get_engine, reset_engine, session_scope
    from particles.interchange.store import export_store_bundle, import_store_bundle
    from particles.store.particle_store import get_active_particles, insert_particle
    from particles.store.subject_store import (
        find_by_external_ref,
        insert_subject,
        list_all_subjects,
    )

    cfg = get_config()
    cfg.storage.database_url = f"sqlite+aiosqlite:///{tmp_path}/a.db"
    cfg.storage.stores = {"b": f"sqlite+aiosqlite:///{tmp_path}/b.db"}
    for handle in (DEFAULT_STORE, "b"):
        engine = get_engine(handle)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    mock_model = MagicMock()
    mock_model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
    original_model = ep._embedding_model
    ep.set_embedding_model(mock_model)
    try:
        linked = _subjects()["sid-water"]
        orphan = Subject(
            canonical_name="Helium",
            asserted_by="t",
            external_ids=[ExternalRef(namespace="wikidata", id="Q560")],
        )
        async with session_scope(DEFAULT_STORE) as s:
            await insert_subject(s, linked)
            await insert_subject(s, orphan)
            p = _particle().model_copy(update={"subject_ids": [linked.id]})
            await insert_particle(s, p, [0.1, 0.2, 0.3, 0.4])
            await s.commit()
            bundle = await export_store_bundle(s, container="yaml")

        # The YAML container names its members .yaml; the envelope stays JSON.
        assert set(bundle) == {"manifest.json", "particles.yaml", "subjects.yaml"}

        # Import auto-detects the YAML members — no format flag needed.
        async with session_scope("b") as s:
            summary = await import_store_bundle(s, bundle)
            await s.commit()
        assert summary.imported == 1

        async with session_scope("b") as s:
            assert any(p.content == "Water is H2O." for p in await get_active_particles(s))
            assert await find_by_external_ref(s, "wikidata", "Q283") is not None
            assert await find_by_external_ref(s, "wikidata", "Q560") is not None
            assert len(await list_all_subjects(s)) == 2
    finally:
        ep.set_embedding_model(original_model)
        for handle in (DEFAULT_STORE, "b"):
            await get_engine(handle).dispose()
        reset_engine()


async def test_export_store_bundle_rejects_unknown_container(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """An unknown container name is refused loudly rather than writing a stray member."""
    import particles._orm_modules  # noqa: F401
    from particles.config import get_config
    from particles.db import DEFAULT_STORE, Base, get_engine, reset_engine, session_scope
    from particles.interchange.store import export_store_bundle

    cfg = get_config()
    cfg.storage.database_url = f"sqlite+aiosqlite:///{tmp_path}/a.db"
    engine = get_engine(DEFAULT_STORE)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        async with session_scope(DEFAULT_STORE) as s:
            with pytest.raises(ValueError, match="unknown interchange container"):
                await export_store_bundle(s, container="toml")
    finally:
        await get_engine(DEFAULT_STORE).dispose()
        reset_engine()


def test_cli_interchange_export_yaml_import_round_trips(cli_db, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """`interchange export --format yaml` writes YAML members that `import` auto-detects."""
    from typer.testing import CliRunner

    from particles.api.cli import app

    runner = CliRunner()
    bundle_dir = tmp_path / "bundle"

    res = runner.invoke(app, ["interchange", "export", "-o", str(bundle_dir), "--format", "yaml"])
    assert res.exit_code == 0, res.output
    assert (bundle_dir / "manifest.json").exists()
    assert (bundle_dir / "particles.yaml").exists()
    assert (bundle_dir / "subjects.yaml").exists()

    # Import auto-detects the YAML container — no --format flag on import.
    res = runner.invoke(app, ["interchange", "import", str(bundle_dir)])
    assert res.exit_code == 0, res.output

    # An unknown --format is a clean exit 2, not a traceback.
    res = runner.invoke(app, ["interchange", "export", "-o", str(bundle_dir), "--format", "toml"])
    assert res.exit_code == 2, res.output


# ---------------------------------------------------------------------------
# The package root's public surface (D4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_import_never_binds_a_foreign_subject_through_a_persona_alias(db_session) -> None:  # type: ignore[no-untyped-def]
    """An imported "I" is not this store's conversational persona.

    The persona fold records the surface forms it folds as aliases of the
    persona Subject. Import binds particles to subjects by name, so it must
    bind exactly as it did before those aliases existed: a bundle's Subject
    named "I" imports as its own Subject, never into the persona.
    """
    from particles.ingest.subject_resolver import resolve_subject
    from particles.interchange.codec import SubjectRef, subject_to_unit
    from particles.interchange.store import _import_subject_unit, _resolve_subject_ref
    from particles.store.subject_store import find_by_name

    persona = await resolve_subject(db_session, "I", source_type="CONVERSATION")
    await resolve_subject(db_session, "user", source_type="CONVERSATION")
    found = await find_by_name(db_session, "I")
    assert found is not None and found.id == persona.id

    imported_id, created = await _resolve_subject_ref(db_session, SubjectRef(canonical_name="I"))
    assert created is True
    assert imported_id != persona.id

    unit = subject_to_unit(Subject(canonical_name="User", asserted_by="elsewhere"))
    assert await _import_subject_unit(db_session, unit) == (True, False)
    # The persona's own canonical name still joins, as it always has.
    same_id, created = await _resolve_subject_ref(db_session, SubjectRef(canonical_name="the user"))
    assert (same_id, created) == (persona.id, False)


@pytest.fixture
def stub_embedding_model():  # type: ignore[no-untyped-def]
    """A fixed-vector encoder, so an import's re-embed needs no real model."""
    from unittest.mock import MagicMock

    import numpy as np

    from particles import embeddings as ep

    model = MagicMock()
    model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
    original = ep._embedding_model
    ep.set_embedding_model(model)
    try:
        yield
    finally:
        ep.set_embedding_model(original)


@pytest.mark.usefixtures("stub_embedding_model")
class TestReservedAsserterOnImport:
    """An import never grants a server identity's authority (security review 2026-10-25-1, Q34).

    The memory-server façade owns and tombstones by its asserter identity, and
    the agent verbs mutate what the agent identity asserted. A bundle is bytes
    its author chose, so a unit naming either is re-stamped ``interchange-import``
    and the claimed identity is kept as an ``author`` contributor.
    """

    @staticmethod
    def _identities() -> list[str]:
        from particles.config import get_config

        mcp = get_config().mcp
        return [mcp.write.asserter_identity, mcp.memory_compat.asserter_identity]

    @pytest.mark.parametrize("which", [0, 1], ids=["agent", "facade"])
    async def test_a_particle_naming_a_server_identity_is_restamped(
        self, db_session: AsyncSession, which: int
    ) -> None:
        from particles.core.schema import ContributorRef
        from particles.interchange.store import IMPORT_ASSERTER, import_units
        from particles.store.particle_store import get_active_particles

        reserved = self._identities()[which]
        original = _particle().model_copy(update={"asserted_by": reserved, "subject_ids": []})
        summary = await import_units(db_session, [to_unit(original, {})])
        await db_session.commit()
        assert (summary.imported, summary.restamped) == (1, 1)
        [imported] = await get_active_particles(db_session)
        assert imported.asserted_by == IMPORT_ASSERTER
        assert imported.contributors == [
            ContributorRef(id=reserved, role="author", at=original.asserted_at)
        ]

    async def test_an_agent_cannot_retract_an_imported_belief_stamped_as_its_own(
        self, db_session: AsyncSession
    ) -> None:
        from particles.db import DEFAULT_STORE
        from particles.interchange.store import import_units
        from particles.operations.agent_write import retract_belief
        from particles.store.particle_store import get_active_particles

        original = _particle().model_copy(
            update={"asserted_by": self._identities()[0], "subject_ids": []}
        )
        await import_units(db_session, [to_unit(original, {})])
        await db_session.commit()
        [imported] = await get_active_particles(db_session)
        with pytest.raises(ValueError, match="cross-asserter mutation"):
            await retract_belief(
                db_session, store=DEFAULT_STORE, particle_id=imported.id, reason="cleanup"
            )

    async def test_another_asserter_is_kept_as_an_author_contributor(
        self, db_session: AsyncSession
    ) -> None:
        """Any asserter is re-stamped, since any principal name can be an
        agent key's (security review 2026-10-26-1, W38); only a server identity
        counts as ``restamped``."""
        from particles.core.schema import ContributorRef
        from particles.interchange.store import IMPORT_ASSERTER, import_units
        from particles.store.particle_store import get_active_particles

        original = _particle()
        summary = await import_units(db_session, [to_unit(original, _subjects())])
        await db_session.commit()
        assert summary.restamped == 0
        [imported] = await get_active_particles(db_session)
        assert imported.asserted_by == IMPORT_ASSERTER
        assert imported.contributors == [
            ContributorRef(id="general-extractor", role="author", at=original.asserted_at)
        ]

    async def test_a_subject_naming_a_server_identity_is_restamped(
        self, db_session: AsyncSession
    ) -> None:
        import json

        from particles.interchange.codec import subject_to_unit
        from particles.interchange.store import IMPORT_ASSERTER, import_store_bundle
        from particles.store.subject_store import find_by_name

        units = [
            subject_to_unit(Subject(canonical_name="Eris", asserted_by=self._identities()[1])),
            subject_to_unit(Subject(canonical_name="Ceres", asserted_by="operator")),
        ]
        member = "".join(json.dumps(u) + "\n" for u in units)
        summary = await import_store_bundle(db_session, {"subjects.jsonl": member})
        await db_session.commit()
        assert (summary.subjects_created, summary.restamped) == (2, 1)
        eris = await find_by_name(db_session, "Eris")
        ceres = await find_by_name(db_session, "Ceres")
        assert eris is not None and ceres is not None
        assert eris.asserted_by == IMPORT_ASSERTER
        assert [(c.id, c.role) for c in eris.contributors or []] == [
            (self._identities()[1], "author")
        ]
        # The import made both; an asserter that is not reserved is not counted.
        assert ceres.asserted_by == IMPORT_ASSERTER
        assert [(c.id, c.role) for c in ceres.contributors or []] == [("operator", "author")]


class TestPackageRootSurface:
    """`particles.interchange` re-exports the Client half only.

    The two halves of this package ship in different distributions, and the
    store-free one owns the `__init__`. Re-exporting the store-aware names from
    the package root makes importing `particles.interchange` — or any of its
    submodules, since the parent runs first — fail outright wherever the Engine
    distribution is not installed.
    """

    ENGINE_NAMES = (
        "export_particles",
        "export_active",
        "import_units",
        "export_store_bundle",
        "import_store_bundle",
        "ImportSummary",
        "restore_store_bundle",
        "RestoreSummary",
        "RestoreError",
    )

    def test_client_names_are_re_exported(self) -> None:
        import particles.interchange as ix

        for name in ("to_unit", "from_unit", "write_jsonl", "read_jsonl", "FORMAT_VERSION"):
            assert name in ix.__all__
            assert hasattr(ix, name)

    def test_engine_names_are_not_on_the_package_root(self) -> None:
        import particles.interchange as ix

        for name in self.ENGINE_NAMES:
            assert name not in ix.__all__, f"{name} would drag the Engine half into the Client dist"
            assert not hasattr(ix, name), f"{name} is still bound on the package root"

    def test_engine_names_stay_importable_from_the_store_module(self) -> None:
        """The trim relocates the names; it does not remove them."""
        import particles.interchange.store as store

        for name in self.ENGINE_NAMES:
            assert hasattr(store, name)

    @pytest.mark.parametrize("package", ["particles", "particles.interchange", "particles.render"])
    def test_a_second_sys_path_root_contributes_submodules(
        self, package: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each shared package resolves submodules that live in another root.

        This is the property the whole split-package build rests on, and the
        one a plain `__init__.py` silently loses: a regular package's
        `__path__` has a single entry, so the other distribution's modules are
        invisible wherever the two land in different `sys.path` roots
        (`--target`, `--user` site, Lambda layers, editable installs).
        """
        import importlib
        import sys
        from pkgutil import extend_path

        parts = package.split(".")
        root = tmp_path
        for part in parts:
            root = root / part
            root.mkdir()
        (root / "zzz_probe.py").write_text("VALUE = 42\n", encoding="utf-8")

        monkeypatch.syspath_prepend(str(tmp_path))
        # Re-extend from the top down: a subpackage's `extend_path` searches its
        # *parent's* `__path__`, so the chain only reaches the second root when
        # every package along it extends. That is exactly why a top-level-only
        # `extend_path` still lost `render.article_synthesis` and
        # `interchange.store`, and why all three `__init__` files carry it.
        for depth in range(1, len(parts) + 1):
            name = ".".join(parts[:depth])
            mod = importlib.import_module(name)
            monkeypatch.setattr(mod, "__path__", extend_path(list(mod.__path__), name))
        try:
            probe = importlib.import_module(f"{package}.zzz_probe")
            assert probe.VALUE == 42
        finally:
            sys.modules.pop(f"{package}.zzz_probe", None)


# ---------------------------------------------------------------------------
# Same-major schema-version compatibility (D6)
# ---------------------------------------------------------------------------

#: The SDK version these tests pretend to be, so a newer minor (1.3.0), an
#: older minor (1.1.0) and a same-minor PATCH (1.2.4) all exist around it.
_SDK = "1.2.0"


@pytest.fixture
def sdk_at_1_2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the codec (and the bundle manifest) read ``SCHEMA_VERSION`` as 1.2.0.

    The codec reads it through ``particle_schema_default()``, which looks up
    the attribute on ``particles.core.schema`` at call time, so that is the
    one attribute to patch.
    """
    import particles.core.schema as core_schema

    monkeypatch.setattr(core_schema, "SCHEMA_VERSION", _SDK)


def _unit_at(version: str, **extra: object) -> dict[str, object]:
    unit = to_unit(_particle(), _subjects())
    unit["schemaVersion"] = version
    unit.update(extra)
    return unit


@pytest.mark.usefixtures("sdk_at_1_2")
class TestSchemaVersionCompatibility:
    @pytest.mark.parametrize(
        ("unit_version", "stored"),
        [
            ("1.3.0", "1.2.0"),  # newer minor: becomes a record of the SDK's contract
            ("1.1.0", "1.1.0"),  # older minor: keeps its own stamp
            ("1.2.4", "1.2.4"),  # MAJOR.MINOR tie: the record keeps its PATCH
            ("1.2.0", "1.2.0"),
        ],
    )
    def test_compatible_unit_is_stamped_with_the_lower_version(
        self, unit_version: str, stored: str
    ) -> None:
        parsed = from_unit(_unit_at(unit_version))
        assert parsed.particle.schema_version == stored
        assert parsed.particle.content == "Water is H2O."

    @pytest.mark.parametrize("unit_version", ["2.0.0", "0.3.0", "1.x", "1.2", 1])
    def test_incompatible_unit_is_rejected(self, unit_version: object) -> None:
        from particles.interchange.codec import IncompatibleSchemaVersionError

        with pytest.raises(IncompatibleSchemaVersionError) as info:
            from_unit(_unit_at("1.2.0", schemaVersion=unit_version))
        assert "incompatible" in str(info.value)
        assert info.value.current == _SDK

    def test_a_newer_minor_may_add_a_contributor_key(self) -> None:
        # The F32 refusal stays for every contract this SDK knows; a newer
        # minor's added key is dropped and reported, never silently.
        contributor = {"id": "github:torvalds", "role": "author", "weight": 1}
        parsed = from_unit(_unit_at("1.3.0", contributors=[contributor, dict(contributor)]))
        assert parsed.particle.contributors is not None
        assert [c.id for c in parsed.particle.contributors] == ["github:torvalds"] * 2
        assert parsed.dropped_keys == ["contributors[].weight"]

    @pytest.mark.parametrize("unit_version", ["1.2.0", "1.1.0"])
    def test_a_known_contract_still_refuses_an_unexpected_contributor_key(
        self, unit_version: str
    ) -> None:
        contributor = {"id": "github:torvalds", "role": "author", "weight": 1}
        with pytest.raises(ValueError, match="F32"):
            from_unit(_unit_at(unit_version, contributors=[contributor]))

    def test_newer_major_message_names_the_remedy(self) -> None:
        from particles.interchange.codec import IncompatibleSchemaVersionError

        with pytest.raises(IncompatibleSchemaVersionError, match="newer Particles SDK"):
            from_unit(_unit_at("2.0.0"))

    def test_unit_without_a_stamp_reads_as_the_sdks_own(self) -> None:
        unit = _unit_at(_SDK)
        del unit["schemaVersion"]
        assert from_unit(unit).particle.schema_version == _SDK

    def test_unknown_keys_are_dropped_and_named(self) -> None:
        parsed = from_unit(_unit_at("1.3.0", zetaField=1, alphaField={"x": 1}))
        assert parsed.dropped_keys == ["alphaField", "zetaField"]
        assert parsed.particle.content == "Water is H2O."

    def test_a_current_unit_drops_nothing(self) -> None:
        assert from_unit(to_unit(_particle(), _subjects())).dropped_keys == []

    def test_every_emitted_key_is_known(self) -> None:
        """``to_unit`` never writes a key ``from_unit`` would drop as unknown."""
        from particles.interchange.codec import PARTICLE_UNIT_KEYS

        assert set(to_unit(_particle(), _subjects())) <= PARTICLE_UNIT_KEYS

    @pytest.mark.parametrize(
        ("row_version", "stamped"),
        [("1.3.0", "1.2.0"), ("1.2.4", "1.2.4"), ("1.1.0", "1.1.0")],
    )
    def test_export_stamps_the_lower_version(self, row_version: str, stamped: str) -> None:
        row = _particle().model_copy(update={"schema_version": row_version})
        assert to_unit(row, _subjects())["schemaVersion"] == stamped


def _bundle(manifest_version: str, particles_member: str) -> dict[str, str]:
    import json

    manifest = {"formatVersion": FORMAT_VERSION, "schemaVersion": manifest_version}
    return {"manifest.json": json.dumps(manifest), "particles.jsonl": particles_member}


@pytest.mark.usefixtures("sdk_at_1_2")
class TestSchemaVersionCompatibilityStore:
    """The store-aware half: the import report and the bundle-level refusal."""

    @pytest.mark.asyncio
    async def test_import_counts_dropped_keys_and_stores_the_lower_stamp(
        self, db_session: AsyncSession
    ) -> None:
        from particles.interchange.store import import_units
        from particles.store.particle_store import get_active_particles

        first = _unit_at("1.3.0", futureField=1, otherField=2)
        second = _unit_at("1.3.0", futureField=3)
        second["content"] = "Ice is frozen water."
        summary = await import_units(db_session, [first, second])

        assert summary.imported == 2
        assert summary.dropped_keys == {"futureField": 2, "otherField": 1}
        stored = {p.content: p.schema_version for p in await get_active_particles(db_session)}
        assert stored == {"Water is H2O.": _SDK, "Ice is frozen water.": _SDK}

    @pytest.mark.asyncio
    async def test_an_incompatible_unit_refuses_the_whole_batch(
        self, db_session: AsyncSession
    ) -> None:
        from particles.interchange.codec import IncompatibleSchemaVersionError
        from particles.interchange.store import import_units
        from particles.store.particle_store import get_active_particles

        good = _unit_at("1.1.0")
        bad = _unit_at("2.0.0")
        with pytest.raises(IncompatibleSchemaVersionError):
            await import_units(db_session, [good, bad])
        assert await get_active_particles(db_session) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("manifest_version", ["2.0.0", "0.3.0", "1.x"])
    async def test_import_refuses_an_incompatible_manifest_before_reading_members(
        self, db_session: AsyncSession, manifest_version: str
    ) -> None:
        from particles.interchange.codec import IncompatibleSchemaVersionError
        from particles.interchange.store import import_store_bundle

        # A member that would fail to parse proves the refusal comes first.
        files = _bundle(manifest_version, "this is not JSON\n")
        with pytest.raises(IncompatibleSchemaVersionError, match="bundle manifest"):
            await import_store_bundle(db_session, files)

    @pytest.mark.asyncio
    async def test_restore_refuses_an_incompatible_manifest(self, db_session: AsyncSession) -> None:
        from particles.interchange.codec import IncompatibleSchemaVersionError
        from particles.interchange.store import restore_store_bundle

        with pytest.raises(IncompatibleSchemaVersionError, match="bundle manifest"):
            await restore_store_bundle(db_session, _bundle("2.0.0", "this is not JSON\n"))

    @pytest.mark.asyncio
    async def test_bundle_of_a_newer_minor_imports_and_reports(
        self, db_session: AsyncSession
    ) -> None:
        from particles.interchange.store import import_store_bundle

        files = _bundle("1.3.0", write_jsonl([_unit_at("1.3.0", futureField=True)]))
        summary = await import_store_bundle(db_session, files)
        assert summary.imported == 1
        assert summary.dropped_keys == {"futureField": 1}

    @pytest.mark.asyncio
    async def test_restore_reports_dropped_keys(self, db_session: AsyncSession) -> None:
        from particles.interchange.store import restore_store_bundle
        from particles.store.particle_store import get_active_particles

        files = _bundle("1.3.0", write_jsonl([_unit_at("1.3.0", futureField=True)]))
        summary = await restore_store_bundle(db_session, files)
        assert summary.particles == 1
        assert summary.dropped_keys == {"futureField": 1}
        [restored] = await get_active_particles(db_session)
        assert restored.schema_version == _SDK

    @pytest.mark.asyncio
    async def test_export_stamps_rows_and_keeps_the_manifest_at_the_sdk(
        self, db_session: AsyncSession
    ) -> None:
        import json

        from particles.interchange.store import export_store_bundle
        from particles.store.particle_store import insert_particle

        newer = _particle().model_copy(update={"schema_version": "1.3.0", "subject_ids": []})
        patch = _particle().model_copy(
            update={"schema_version": "1.2.4", "subject_ids": [], "content": "Ice is cold."}
        )
        await insert_particle(db_session, newer)
        await insert_particle(db_session, patch)

        files = await export_store_bundle(db_session)
        assert json.loads(files["manifest.json"])["schemaVersion"] == _SDK
        stamps = {u["content"]: u["schemaVersion"] for u in read_jsonl(files["particles.jsonl"])}
        assert stamps == {"Water is H2O.": _SDK, "Ice is cold.": "1.2.4"}


def test_read_bundle_members_reads_no_non_member_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """N20: a file with no member suffix is never opened (a non-UTF-8 one used to abort)."""
    import os

    from particles.api.cli.interchange import _read_bundle_members

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}", encoding="utf-8")
    (bundle / "notes.bin").write_bytes(b"\xff\xfe not utf-8")
    os.mkfifo(bundle / "pipe")  # reading this would block forever
    assert set(_read_bundle_members(bundle)) == {"manifest.json"}


def test_read_bundle_members_refuses_a_member_over_the_cap(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """D26: the per-member cap is checked on the file's size, before it is buffered."""
    from unittest.mock import patch

    from particles.api.cli.interchange import BundleReadError, _read_bundle_members
    from particles.interchange import jsonl as jsonl_mod

    monkeypatch.setattr(jsonl_mod, "_MAX_BUNDLE_BYTES", 1024)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "particles.jsonl").write_bytes(b"x" * 6144)
    with (
        patch("os.read", side_effect=AssertionError("buffered past the cap")),
        pytest.raises(BundleReadError, match="cap"),
    ):
        _read_bundle_members(bundle)


def test_restore_of_one_oversized_file_is_refused(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from particles.api.cli.interchange import BundleReadError, _read_member_file
    from particles.interchange import jsonl as jsonl_mod

    monkeypatch.setattr(jsonl_mod, "_MAX_BUNDLE_BYTES", 10)
    one = tmp_path / "x.corpus.jsonl"
    one.write_bytes(b"y" * 11)
    with pytest.raises(BundleReadError):
        _read_member_file(one, None)


# --- Member bounds (security review 2026-10-26-1, W19, W20) ------------------


def _alias_member(fanout: int) -> str:
    inner = "[" + ",".join(["[]"] * 1000) + "]"
    middle = "[" + ",".join(["*a"] * 1000) + "]"
    outer = "[" + ",".join(["*b"] * fanout) + "]"
    return f"- a: &a {inner}\n  b: &b {middle}\n  c: {outer}\n"


def test_a_small_yaml_ld_member_cannot_decode_to_millions_of_nodes() -> None:
    """A member under 8 KiB that aliases one anchor into ten million nodes is refused, quickly."""
    import time

    from particles.interchange.yaml_ld import read_yaml_ld

    member = _alias_member(10)
    assert len(member.encode()) < 8 * 1024
    started = time.monotonic()
    with pytest.raises(ValueError):
        read_yaml_ld(member)
    assert time.monotonic() - started < 2.0


def test_a_yaml_ld_member_sharing_a_value_still_round_trips() -> None:
    """The writer's anchors for a shared value still read back."""
    from particles.interchange.yaml_ld import read_yaml_ld, write_yaml_ld

    shared = {"k": "v", "n": [1, 2]}
    units = [{"@type": "Particle", "props": shared}, {"@type": "Particle", "props": shared}]
    assert read_yaml_ld(write_yaml_ld(units)) == units


def test_a_bundle_never_buffers_more_than_one_member_cap_in_unnamed_members(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory of many capped members is refused rather than buffered whole."""
    from particles.api.cli import interchange as cli_interchange
    from particles.interchange import jsonl

    monkeypatch.setattr(jsonl, "_MAX_BUNDLE_BYTES", 1000)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for i in range(8):
        (bundle / f"extra{i}.json").write_text("x" * 900)
    with pytest.raises(cli_interchange.BundleReadError):
        cli_interchange._read_bundle_members(bundle)


def test_a_bundle_reads_its_named_members_each_to_the_member_cap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest, particles and subjects members each keep the per-member cap."""
    from particles.api.cli import interchange as cli_interchange
    from particles.interchange import jsonl

    monkeypatch.setattr(jsonl, "_MAX_BUNDLE_BYTES", 1000)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("manifest.json", "particles.jsonl", "subjects.jsonl", "x.corpus.jsonl"):
        (bundle / name).write_text("x" * 900)
    assert sorted(cli_interchange._read_bundle_members(bundle)) == [
        "manifest.json",
        "particles.jsonl",
        "subjects.jsonl",
        "x.corpus.jsonl",
    ]


def test_a_bundle_directory_buffers_at_most_four_member_caps(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A bundle directory buffers no more than the manifest, one particles, one subjects
    and one shared cap, however many spellings of a base it holds (G57)."""
    from particles.api.cli import interchange as cli_interchange
    from particles.interchange import jsonl

    cap = 1000
    monkeypatch.setattr(jsonl, "_MAX_BUNDLE_BYTES", cap)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in sorted(cli_interchange._NAMED_MEMBERS):
        (bundle / name).write_text("x" * 900)
    (bundle / "x.corpus.jsonl").write_text("x" * 900)
    try:
        files = cli_interchange._read_bundle_members(bundle)
    except cli_interchange.BundleReadError:
        return
    assert sum(len(v) for v in files.values()) <= 4 * cap


def test_the_first_read_spelling_of_a_base_keeps_its_own_cap(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The spelling the import reads takes its own cap; a second spelling shares the other cap."""
    from particles.api.cli import interchange as cli_interchange
    from particles.interchange import jsonl

    monkeypatch.setattr(jsonl, "_MAX_BUNDLE_BYTES", 1000)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}")
    (bundle / "particles.jsonl").write_text("x" * 900)
    (bundle / "particles.yaml").write_text("y" * 50)
    files = cli_interchange._read_bundle_members(bundle)
    assert set(files) == {"manifest.json", "particles.jsonl", "particles.yaml"}


def test_a_malformed_yaml_ld_member_is_refused_as_malformed() -> None:
    """A member that is not valid YAML is a ``ValueError`` the import reports (G17)."""
    with pytest.raises(ValueError, match="not valid YAML"):
        read_yaml_ld("- a: [1, 2\n- b: }\n")


# Peak per input byte does not depend on the unit count (2000 to 8000 units give
# the same ratio to the JSONL reader within 0.02), so 2000 pin it at a quarter
# of the cost under ``tracemalloc``.
_PEAK_UNITS = 2000


def test_a_yaml_ld_member_costs_no_more_memory_per_byte_than_four_times_the_jsonl_reader() -> None:
    """Both containers admit a member at one cap, so both readers cost the same order of memory.

    The YAML-LD reader builds one unit at a time; holding the composer's nodes
    for the whole member cost about nine times the JSONL reader's peak per
    input byte (security review 2026-10-28-2, AA16).
    """
    import json
    import tracemalloc

    from particles.interchange.jsonl import read_jsonl
    from particles.interchange.yaml_ld import read_yaml_ld

    def _peak(fn: Callable[[str], object], arg: str) -> int:
        tracemalloc.start()
        try:
            fn(arg)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    units = [
        {
            "@context": "https://linkedparticles.org/ns/v1",
            "@type": "Particle",
            "id": f"p{i}",
            "content": "x",
        }
        for i in range(_PEAK_UNITS)
    ]
    jsonl_text = "".join(json.dumps(u) + "\n" for u in units)
    yaml_text = "".join(
        f'- "@context": https://linkedparticles.org/ns/v1\n  "@type": Particle\n'
        f"  id: p{i}\n  content: x\n"
        for i in range(_PEAK_UNITS)
    )
    assert read_yaml_ld(yaml_text) == units
    jsonl_per_byte = _peak(read_jsonl, jsonl_text) / len(jsonl_text)
    yaml_per_byte = _peak(read_yaml_ld, yaml_text) / len(yaml_text)
    assert yaml_per_byte <= 4 * jsonl_per_byte, (
        f"YAML-LD peak {yaml_per_byte:.0f} B per input byte against JSONL {jsonl_per_byte:.0f}"
    )


def test_a_yaml_ld_member_past_the_unit_cap_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from particles.interchange import yaml_ld

    monkeypatch.setattr(yaml_ld, "_MAX_UNITS", 2)
    with pytest.raises(ValueError, match="unit import cap"):
        yaml_ld.read_yaml_ld("- {a: 1}\n- {a: 2}\n- {a: 3}\n")
