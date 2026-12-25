# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the scoped epistemic graph view.

Covers the operation (``operations.graph_view.build_graph_data``) and the
``graph`` exporter shell:
  - the anti-hairball invariant: scope is mandatory; the node / cargo caps
    truncate by rank and disclose (discipline; census correctness);
  - the epistemics annotation: effective confidence computed at render time,
    supersession ghosts + chains under ``--history``, the as-of lens
    (visible-with-note, asserted-after-T exclusion, fail-closed undatable
    disclosure), the contested basis and utility
    evidence, all display-only;
  - the self-contained HTML artifact: embedded JSON parses, script-breakout
    content stays escaped, the vendored Cytoscape build inlines cleanly,
    output is deterministic for a fixed render instant.

The ``min_particle_confidence`` contract sweep for this exporter
lives with the other exporters in ``tests/test_exporter_quality_threshold.py``.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    Subject,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.operations.graph_view import build_graph_data

EMB = (np.ones(4, dtype=np.float32) / 2.0).tolist()

T1980 = datetime(1980, 1, 1, tzinfo=UTC)
T2000 = datetime(2000, 1, 1, tzinfo=UTC)


def _subject(name: str) -> Subject:
    return Subject(id=str(uuid.uuid4()), canonical_name=name, asserted_by="test")


def _particle(
    content: str,
    *,
    subject_ids: list[str],
    status: Status = Status.ACTIVE,
    status_reason: StatusReason | None = None,
    supersedes: str | None = None,
    confidence: float = 0.9,
    asserted_at: datetime | None = None,
    provenance: list[ProvenanceRef] | None = None,
) -> Particle:
    kwargs: dict[str, Any] = {}
    if asserted_at is not None:
        kwargs["asserted_at"] = asserted_at
    return Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(
            value=confidence, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
        ),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=provenance
        or [
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE,
                corpus_entry_id="entry-1",
                snapshot_id="snap-1",
            )
        ],
        asserted_by="test-agent",
        status=status,
        status_reason=status_reason,
        supersedes=supersedes,
        subject_ids=subject_ids,
        **kwargs,
    )


async def _seed_neighbourhood(session: Any) -> tuple[Subject, Subject, Subject, list[Particle]]:
    """A ── B ── C chain: cargo on A, an A–B edge, a B–C edge."""
    from particles.store.particle_store import insert_particle
    from particles.store.subject_store import insert_subject

    a, b, c = _subject("Alpha"), _subject("Beta"), _subject("Gamma")
    for s in (a, b, c):
        await insert_subject(session, s)
    cargo1 = _particle("Alpha is ancient", subject_ids=[a.id], confidence=0.9)
    cargo2 = _particle("Alpha is large", subject_ids=[a.id], confidence=0.5)
    edge_ab = _particle("Alpha borders Beta", subject_ids=[a.id, b.id])
    edge_bc = _particle("Beta borders Gamma", subject_ids=[b.id, c.id])
    for p in (cargo1, cargo2, edge_ab, edge_bc):
        await insert_particle(session, p, EMB)
    await session.flush()
    return a, b, c, [cargo1, cargo2, edge_ab, edge_bc]


@pytest.mark.asyncio
class TestScopeMandatory:
    async def test_no_scope_raises(self, db_session: Any) -> None:
        with pytest.raises(ValueError, match="scope is mandatory"):
            await build_graph_data(db_session)

    async def test_both_scopes_raise(self, db_session: Any) -> None:
        with pytest.raises(ValueError, match="scope is mandatory"):
            await build_graph_data(db_session, subject_id="s", query="q")

    async def test_unknown_subject_raises(self, db_session: Any) -> None:
        with pytest.raises(ValueError, match="unknown subject id"):
            await build_graph_data(db_session, subject_id="nope")

    async def test_unknown_id_explains_store_scoping(self, db_session: Any) -> None:
        """A missed UUID is usually another store's id — the error says so."""
        with pytest.raises(ValueError, match="store-scoped"):
            await build_graph_data(db_session, subject_id="b5f94c7b-4916-4311-9566-19f704f4a199")

    async def test_exact_name_resolves_to_anchor(self, db_session: Any) -> None:
        """An exact (case-insensitive) canonical name works as the anchor, and
        scope_ref canonicalizes to the resolved subject id."""
        a, _b, _c, _ps = await _seed_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id="alpha")
        assert data.scope_ref == a.id
        assert any(n.subject_id == a.id and n.hop == 0 for n in data.nodes)

    async def test_name_anchor_does_not_mint_a_phantom_node(self, db_session: Any) -> None:
        """Anchoring by name must not turn the name itself into a node.

        The anchor subject is force-added to the candidate set so it survives the
        node cap even when it carries no in-scope particles. Forcing the
        caller's *argument* rather than the resolved id added the raw string as a
        second node — an empty one, labelled with the name, sitting beside the
        real subject. Visible only in a rendered graph, so it is pinned here.
        """
        a, _b, _c, _ps = await _seed_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id="alpha")
        ids = [n.subject_id for n in data.nodes]
        assert ids.count(a.id) == 1
        assert "alpha" not in ids
        assert len(ids) == len(set(ids))
        assert data.census.rendered_subjects == len(ids)

    async def test_unknown_name_suggests_matches(self, db_session: Any) -> None:
        """A pasted *name* gets did-you-mean suggestions with usable ids."""
        a, _b, _c, _ = await _seed_neighbourhood(db_session)
        with pytest.raises(ValueError, match=rf"Alpha \({a.id}\)"):
            await build_graph_data(db_session, subject_id="Alph")


@pytest.mark.asyncio
class TestSubjectScope:
    async def test_one_hop_neighbourhood(self, db_session: Any) -> None:
        a, b, c, (cargo1, cargo2, edge_ab, edge_bc) = await _seed_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id=a.id, hops=1)

        assert data.scope_type == "subject"
        by_id = {n.subject_id: n for n in data.nodes}
        assert set(by_id) == {a.id, b.id}
        assert by_id[a.id].hop == 0 and by_id[b.id].hop == 1
        assert [e.particle_id for e in data.edges] == [edge_ab.id]
        # Cargo sorted by descending effective confidence.
        assert by_id[a.id].cargo == [cargo1.id, cargo2.id]
        # Gamma and its edge are outside the 1-hop scope.
        assert edge_bc.id not in data.particles
        assert data.census.rendered_subjects == 2
        assert data.disclosures == []

    async def test_two_hops_reach_gamma(self, db_session: Any) -> None:
        a, _b, c, (_c1, _c2, _ab, edge_bc) = await _seed_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id=a.id, hops=2)
        by_id = {n.subject_id: n for n in data.nodes}
        assert c.id in by_id and by_id[c.id].hop == 2
        assert edge_bc.id in data.particles

    async def test_effective_confidence_is_annotated(self, db_session: Any) -> None:
        a, _b, _c, (cargo1, _c2, _ab, _bc) = await _seed_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id=a.id)
        info = data.particles[cargo1.id]
        assert 0.0 < info.effective_confidence <= info.confidence == 0.9
        node = next(n for n in data.nodes if n.subject_id == a.id)
        assert node.max_effective_confidence == pytest.approx(
            max(data.particles[p].effective_confidence for p in node.cargo)
        )

    async def test_inconsistency_never_renders_but_contests(self, db_session: Any) -> None:
        from particles.store.particle_store import insert_particle

        a, _b, _c, (cargo1, _c2, _ab, _bc) = await _seed_neighbourhood(db_session)
        inconsistency = _particle(
            "conflict record",
            subject_ids=[a.id],
            status=Status.INCONSISTENCY,
            provenance=[
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE,
                    corpus_entry_id=cargo1.id,
                    snapshot_id="-",
                )
            ],
        )
        await insert_particle(db_session, inconsistency, EMB)
        data = await build_graph_data(db_session, subject_id=a.id)

        assert inconsistency.id not in data.particles  # never an ordinary element
        badge = data.particles[cargo1.id].contested
        assert badge is not None and "inconsistency" in badge.bases
        assert badge.inconsistency_id == inconsistency.id
        assert next(n for n in data.nodes if n.subject_id == a.id).contested


async def _seed_conflict(session: Any) -> tuple[Subject, Particle, Particle, Particle]:
    """One §6.6 conflict: ACTIVE winner, PROVENANCE_STALE quarantined loser,
    and the INCONSISTENCY record referencing both as its first two PARTICLE refs."""
    from particles.store.particle_store import insert_particle
    from particles.store.subject_store import insert_subject

    s = _subject("Pluto")
    await insert_subject(session, s)
    winner = _particle("Pluto is a planet", subject_ids=[s.id])
    loser = _particle(
        "Pluto is not a planet",
        subject_ids=[s.id],
        status=Status.PROVENANCE_STALE,
        status_reason=StatusReason.CONFLICT_PENDING,
    )
    inc = _particle(
        "conflict record",
        subject_ids=[s.id],
        status=Status.INCONSISTENCY,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.PARTICLE, corpus_entry_id=winner.id, snapshot_id="-"
            ),
            ProvenanceRef(
                type=ProvenanceRefType.PARTICLE, corpus_entry_id=loser.id, snapshot_id="-"
            ),
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id="entry-1", snapshot_id="snap-1"
            ),
        ],
    )
    for p in (winner, loser, inc):
        await insert_particle(session, p, EMB)
    await session.flush()
    return s, winner, loser, inc


@pytest.mark.asyncio
class TestUtilityDisplay:
    async def test_a_press_counts_once_in_node_size(self, db_session: Any) -> None:
        """A press's rank weight grows as λ falls; the graph never draws it."""
        from particles.store.utility_store import record_explicit_utility_event

        a, _b, _c, ps = await _seed_neighbourhood(db_session)
        cargo1 = ps[0]
        await record_explicit_utility_event(
            db_session, cargo1.id, "explicit:cli:memory-useful:2026-11-29", datetime.now(UTC)
        )
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=a.id)
        node = next(n for n in data.nodes if n.subject_id == a.id)
        assert node.utility_score == pytest.approx(1.0, abs=1e-3)


class TestInconsistencyScope:
    """scope=inconsistency — a contradiction's evidence picture."""

    async def test_evidence_renders_anchor_and_both_disputants(self, db_session: Any) -> None:
        s, winner, loser, inc = await _seed_conflict(db_session)
        data = await build_graph_data(db_session, inconsistency_id=inc.id)

        assert data.scope_type == "inconsistency"
        assert data.scope_ref == inc.id
        # The anchor renders here BY DESIGN — the one exception to the §5.2
        # never-render rule ("and, in the deferred evidence scope, as the anchor").
        assert inc.id in data.particles
        # Both disputants render with their TRUE statuses — the quarantined
        # loser would never surface on an ordinary render, but it is half
        # the evidence.
        assert data.particles[winner.id].status is Status.ACTIVE
        assert data.particles[loser.id].status is Status.PROVENANCE_STALE
        # Anchor + disputants are the highlighted foreground set.
        for pid in (inc.id, winner.id, loser.id):
            assert data.particles[pid].retrieval_hit
        assert any(n.subject_id == s.id for n in data.nodes)

    async def test_prefix_resolves_to_full_anchor(self, db_session: Any) -> None:
        # The contested badge's prose truncates to 8 chars — that handle works.
        _s, _w, _l, inc = await _seed_conflict(db_session)
        data = await build_graph_data(db_session, inconsistency_id=inc.id[:8])
        assert data.scope_ref == inc.id

    async def test_unknown_id_raises(self, db_session: Any) -> None:
        with pytest.raises(ValueError, match="unknown inconsistency id"):
            await build_graph_data(db_session, inconsistency_id=str(uuid.uuid4()))

    async def test_non_inconsistency_particle_raises(self, db_session: Any) -> None:
        _s, winner, _l, _inc = await _seed_conflict(db_session)
        with pytest.raises(ValueError, match="unknown inconsistency id"):
            await build_graph_data(db_session, inconsistency_id=winner.id)

    async def test_trigger_particle_ref_is_not_a_disputant(self, db_session: Any) -> None:
        # A derived-particle conflict's trigger ref is PARTICLE-typed too; only
        # the FIRST TWO refs are the §6.6 pair (the cascade convention).
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        s = _subject("Derived")
        await insert_subject(db_session, s)
        a = _particle("claim A", subject_ids=[s.id])
        b = _particle(
            "claim B",
            subject_ids=[s.id],
            status=Status.PROVENANCE_STALE,
            status_reason=StatusReason.CONFLICT_PENDING,
        )
        trigger = _particle("premise", subject_ids=[s.id])
        inc = _particle(
            "conflict record",
            subject_ids=[s.id],
            status=Status.INCONSISTENCY,
            provenance=[
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=a.id, snapshot_id="-"
                ),
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=b.id, snapshot_id="-"
                ),
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=trigger.id, snapshot_id="-"
                ),
            ],
        )
        for p in (a, b, trigger, inc):
            await insert_particle(db_session, p, EMB)
        data = await build_graph_data(db_session, inconsistency_id=inc.id)
        # The trigger renders (incidental cargo on the shared subject) but is
        # not part of the highlighted evidence set.
        assert not data.particles[trigger.id].retrieval_hit
        assert data.particles[a.id].retrieval_hit and data.particles[b.id].retrieval_hit

    async def test_foreground_survives_cargo_cap(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A hub subject's incidental cargo must never truncate the disputants
        # out of the panel — the cap keeps the foreground first.
        from particles.config import get_config
        from particles.store.particle_store import insert_particle

        s, winner, loser, inc = await _seed_conflict(db_session)
        for i in range(4):
            await insert_particle(
                db_session, _particle(f"filler {i}", subject_ids=[s.id], confidence=0.99), EMB
            )
        monkeypatch.setattr(get_config().graph, "max_particles_per_subject", 3)
        data = await build_graph_data(db_session, inconsistency_id=inc.id)
        node = next(n for n in data.nodes if n.subject_id == s.id)
        for pid in (inc.id, winner.id, loser.id):
            assert pid in node.cargo
        assert any("max_particles_per_subject" in line for line in data.disclosures)

    async def test_subjectless_evidence_reaches_the_payload(self, db_session: Any) -> None:
        # Real stores hold pre-subject-binding conflicts: the INCONSISTENCY
        # and both disputants may carry NO subject_ids. The graph model has
        # nothing to hang them on (0 nodes is honest), but the evidence must
        # still reach the particles payload — panel-only, disclosed.
        from particles.store.particle_store import insert_particle

        a = _particle("old claim A", subject_ids=[])
        b = _particle(
            "old claim B",
            subject_ids=[],
            status=Status.PROVENANCE_STALE,
            status_reason=StatusReason.CONFLICT_PENDING,
        )
        inc = _particle(
            "conflict record",
            subject_ids=[],
            status=Status.INCONSISTENCY,
            provenance=[
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=a.id, snapshot_id="-"
                ),
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=b.id, snapshot_id="-"
                ),
            ],
        )
        for p in (a, b, inc):
            await insert_particle(db_session, p, EMB)
        data = await build_graph_data(db_session, inconsistency_id=inc.id)
        assert not data.nodes
        for pid in (inc.id, a.id, b.id):
            assert pid in data.particles
            assert data.particles[pid].retrieval_hit
        assert any("no linked subject" in line for line in data.disclosures)

    async def test_missing_disputant_is_disclosed(self, db_session: Any) -> None:
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        s = _subject("Orphaned")
        await insert_subject(db_session, s)
        a = _particle("surviving claim", subject_ids=[s.id])
        inc = _particle(
            "conflict record",
            subject_ids=[s.id],
            status=Status.INCONSISTENCY,
            provenance=[
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=a.id, snapshot_id="-"
                ),
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE,
                    corpus_entry_id=str(uuid.uuid4()),  # hard-deleted disputant
                    snapshot_id="-",
                ),
            ],
        )
        for p in (a, inc):
            await insert_particle(db_session, p, EMB)
        data = await build_graph_data(db_session, inconsistency_id=inc.id)
        assert any("disputant" in line for line in data.disclosures)


@pytest.mark.asyncio
class TestProjectionScope:
    """scope=projection — a manifest section's deterministic selection."""

    async def _seed_tagged(self, session: Any) -> tuple[Subject, Particle, Particle]:
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject
        from particles.store.taxonomy_store import add_particle_tags

        s = _subject("Tagged")
        await insert_subject(session, s)
        hit = _particle("tagged claim", subject_ids=[s.id])
        other = _particle("untagged claim", subject_ids=[s.id])
        for p in (hit, other):
            await insert_particle(session, p, EMB)
        # The tag cage reads the taxonomy edge table, not the tags_json column.
        await add_particle_tags(session, hit.id, ["graph-test"])
        await session.flush()
        return s, hit, other

    def _write_manifest(self, tmp_path: Path) -> Path:
        path = tmp_path / "m.yaml"
        path.write_text(
            "name: graph-test\n"
            "sections:\n"
            "  - title: Tagged claims\n"
            "    region: tagged-claims\n"
            "    tags: [graph-test]\n",
            encoding="utf-8",
        )
        return path

    async def test_section_selection_renders_as_foreground(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        s, hit, _other = await self._seed_tagged(db_session)
        path = self._write_manifest(tmp_path)
        data = await build_graph_data(
            db_session, manifest=str(path), section="tagged-claims", read_any_manifest=True
        )
        assert data.scope_type == "projection"
        assert data.scope_ref == f"{path}#tagged-claims"
        assert data.particles[hit.id].retrieval_hit
        assert any(n.subject_id == s.id for n in data.nodes)

    async def test_section_addressable_by_title(self, db_session: Any, tmp_path: Path) -> None:
        await self._seed_tagged(db_session)
        path = self._write_manifest(tmp_path)
        data = await build_graph_data(
            db_session,
            manifest=str(path),
            section="tagged claims",  # ci title
            read_any_manifest=True,
        )
        assert data.scope_ref == f"{path}#tagged-claims"  # resolved to the region

    async def test_unknown_manifest_raises(self, db_session: Any, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="unknown manifest"):
            await build_graph_data(
                db_session,
                manifest=str(tmp_path / "missing.yaml"),
                section="x",
                read_any_manifest=True,
            )

    async def test_unknown_section_lists_available(self, db_session: Any, tmp_path: Path) -> None:
        path = self._write_manifest(tmp_path)
        with pytest.raises(ValueError, match="unknown section.*tagged-claims"):
            await build_graph_data(
                db_session, manifest=str(path), section="nope", read_any_manifest=True
            )

    async def test_manifest_without_section_raises(self, db_session: Any) -> None:
        with pytest.raises(ValueError, match="both selectors"):
            await build_graph_data(db_session, manifest="m.yaml")

    async def test_local_directory_reads_as_unknown_manifest(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        # In-process callers keep the detail, but a directory is a refused read,
        # not an IsADirectoryError escaping the operation.
        with pytest.raises(ValueError, match="unknown manifest"):
            await build_graph_data(
                db_session, manifest=str(tmp_path), section="x", read_any_manifest=True
            )


@pytest.mark.asyncio
class TestProjectionManifestRoot:
    """Security review 2026-10-24-2, P1: a contained manifest read for GET /graph."""

    _SENTINEL = "SENTINEL-0123abcd"

    def _root(self, tmp_path: Path) -> Path:
        root = tmp_path / "manifests"
        root.mkdir()
        (root / "m.yaml").write_text(
            "name: graph-test\n"
            "sections:\n"
            "  - title: Tagged claims\n"
            "    region: tagged-claims\n"
            "    tags: [graph-test]\n",
            encoding="utf-8",
        )
        return root

    def _outside(self, tmp_path: Path) -> Path:
        target = tmp_path / "hosts.yml"
        target.write_text(f"oauth_token: {self._SENTINEL}\n", encoding="utf-8")
        return target

    async def test_relative_name_resolves_under_the_root(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        root = self._root(tmp_path)
        data = await build_graph_data(
            db_session, manifest="m.yaml", section="tagged-claims", manifest_root=root
        )
        assert data.scope_type == "projection"
        # The address is the caller's own name, never the resolved host path.
        assert data.scope_ref == "m.yaml#tagged-claims"

    @pytest.mark.parametrize("kind", ["absolute", "dotdot", "tilde", "empty"])
    async def test_a_name_outside_the_root_is_refused(
        self, db_session: Any, tmp_path: Path, kind: str
    ) -> None:
        root = self._root(tmp_path)
        outside = self._outside(tmp_path)
        name = {
            "absolute": str(outside),
            "dotdot": "../hosts.yml",
            "tilde": "~/hosts.yml",
            "empty": "",
        }[kind]
        with pytest.raises(ValueError) as exc:
            await build_graph_data(db_session, manifest=name, section="x", manifest_root=root)
        assert str(exc.value) == f"unknown manifest: {name!r}"

    async def test_symlinks_out_of_the_root_are_refused(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        root = self._root(tmp_path)
        outside = self._outside(tmp_path)
        (root / "link.yaml").symlink_to(outside)
        (root / "sub").symlink_to(tmp_path)
        for name in ("link.yaml", "sub/hosts.yml"):
            with pytest.raises(ValueError) as exc:
                await build_graph_data(db_session, manifest=name, section="x", manifest_root=root)
            assert str(exc.value) == f"unknown manifest: {name!r}"

    async def test_missing_directory_and_oversized_read_alike(
        self, db_session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        root = self._root(tmp_path)
        (root / "dir").mkdir()
        monkeypatch.setattr(get_config().graph, "manifest_max_bytes", 16)
        for name in ("absent.yaml", "dir", "m.yaml"):
            with pytest.raises(ValueError) as exc:
                await build_graph_data(db_session, manifest=name, section="x", manifest_root=root)
            assert str(exc.value) == f"unknown manifest: {name!r}"

    async def test_no_root_and_no_opt_in_reads_nothing(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        """Security review 2026-10-25, Q11: an in-process caller that sets neither
        ``manifest_root`` nor ``read_any_manifest`` opens no file."""
        outside = self._outside(tmp_path)
        with pytest.raises(ValueError) as exc:
            await build_graph_data(db_session, manifest=str(outside), section="x")
        assert str(exc.value) == f"unknown manifest: {str(outside)!r}"

    async def test_an_invalid_manifest_echoes_none_of_its_values(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        root = self._root(tmp_path)
        (root / "creds.yaml").write_text(f"oauth_token: {self._SENTINEL}\n", encoding="utf-8")
        (root / "list.yaml").write_text(f"- {self._SENTINEL}\n", encoding="utf-8")
        (root / "broken.yaml").write_text(f"a: [{self._SENTINEL}\n", encoding="utf-8")
        for name in ("creds.yaml", "list.yaml", "broken.yaml"):
            with pytest.raises(ValueError) as exc:
                await build_graph_data(db_session, manifest=name, section="x", manifest_root=root)
            # One answer for a missing and an invalid file, so it says nothing
            # about which names exist (security review 2026-10-25, Q43).
            assert str(exc.value) == f"unknown manifest: {name!r}"


@pytest.mark.asyncio
class TestHistoryAndAsOf:
    async def _seed_chain(self, session: Any) -> tuple[Subject, Particle, Particle]:
        """old (asserted 1980, later retired) ⟶ new (ACTIVE successor)."""
        from particles.store.particle_store import insert_particle, update_particle_status
        from particles.store.subject_store import insert_subject

        s = _subject("Pluto")
        await insert_subject(session, s)
        old = _particle("Pluto is a planet", subject_ids=[s.id], asserted_at=T1980)
        await insert_particle(session, old, EMB)
        new = _particle("Pluto is a dwarf planet", subject_ids=[s.id], supersedes=old.id)
        await insert_particle(session, new, EMB)
        await update_particle_status(
            session, old.id, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )
        await session.flush()
        return s, old, new

    async def test_default_render_is_current_belief_only(self, db_session: Any) -> None:
        s, old, new = await self._seed_chain(db_session)
        data = await build_graph_data(db_session, subject_id=s.id)
        assert new.id in data.particles and old.id not in data.particles
        assert data.history is False

    async def test_history_includes_ghost_and_chain(self, db_session: Any) -> None:
        s, old, new = await self._seed_chain(db_session)
        data = await build_graph_data(db_session, subject_id=s.id, history=True)
        assert data.particles[old.id].ghost is True
        assert data.particles[old.id].status == Status.SUPERSEDED
        assert data.particles[new.id].ghost is False
        assert [(x.predecessor_id, x.successor_id) for x in data.supersessions] == [
            (old.id, new.id)
        ]

    async def test_as_of_shows_the_old_belief_with_note(self, db_session: Any) -> None:
        s, old, new = await self._seed_chain(db_session)
        data = await build_graph_data(db_session, subject_id=s.id, as_of=T2000)
        # At T2000 the old belief was in force; the successor did not exist yet.
        assert old.id in data.particles and new.id not in data.particles
        note = data.particles[old.id].as_of_note
        assert note is not None and note.status == Status.SUPERSEDED
        assert data.as_of == T2000

    async def test_undatable_retirement_is_disclosed(self, db_session: Any) -> None:
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        s = _subject("Mystery")
        await insert_subject(db_session, s)
        # Born SUPERSEDED with no retired_at, no successor, no event, no
        # valid_until: the §2b ladder ends at rung 4 → fail-closed + disclosed.
        p = _particle(
            "undatable retired belief",
            subject_ids=[s.id],
            status=Status.SUPERSEDED,
            status_reason=StatusReason.SUPERSEDED_BY_REINDEX,
            asserted_at=T1980,
        )
        await insert_particle(db_session, p, EMB)
        data = await build_graph_data(db_session, subject_id=s.id, as_of=T2000)
        assert p.id not in data.particles
        assert data.census.excluded_undatable == 1
        assert any("fail-closed" in line for line in data.disclosures)


@pytest.mark.asyncio
class TestCaps:
    async def test_max_nodes_truncates_and_discloses(self, db_session: Any) -> None:
        a, b, _c, _ = await _seed_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id=a.id, hops=1, max_nodes=1)
        assert [n.subject_id for n in data.nodes] == [a.id]  # anchor outranks hop 1
        assert data.census.candidate_subjects == 2
        assert data.census.rendered_subjects == 1
        assert any("graph.max_nodes" in line for line in data.disclosures)
        # The A–B edge lost an endpoint: its particle becomes Alpha cargo.
        node = data.nodes[0]
        assert len(node.cargo) == 3 and data.edges == []

    async def test_cargo_cap_truncates_and_discloses(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        a, _b, _c, (cargo1, _c2, _ab, _bc) = await _seed_neighbourhood(db_session)
        monkeypatch.setattr(get_config().graph, "max_particles_per_subject", 1)
        data = await build_graph_data(db_session, subject_id=a.id)
        node = next(n for n in data.nodes if n.subject_id == a.id)
        assert node.cargo == [cargo1.id]  # highest effective confidence kept
        assert node.cargo_truncated == 1
        assert any("graph.max_particles_per_subject" in line for line in data.disclosures)

    async def test_hops_clamped_to_config_max(self, db_session: Any) -> None:
        a, _b, c, _ = await _seed_neighbourhood(db_session)
        # graph.max_hops defaults to 2, so hops=10 is clamped — Gamma (hop 2)
        # still renders but the request cannot widen past the config cap.
        data = await build_graph_data(db_session, subject_id=a.id, hops=10)
        assert "2 hops" in data.census.scope
        assert c.id in {n.subject_id for n in data.nodes}


async def _seed_linked_neighbours(session: Any) -> dict[str, Any]:
    """Anchor A with neighbours B, C, D; B and C share particles A is not in.

    E is linked to B and not to A, so it is outside A's one-hop scope.
    """
    from particles.store.particle_store import insert_particle
    from particles.store.subject_store import insert_subject

    subjects = {name: _subject(name) for name in ("Anchor", "Beta", "Gamma", "Delta", "Echo")}
    for s in subjects.values():
        await insert_subject(session, s)
    a, b, c, d, e = (subjects[n].id for n in ("Anchor", "Beta", "Gamma", "Delta", "Echo"))
    particles = {
        "ab": _particle("Anchor uses Beta", subject_ids=[a, b]),
        "ac": _particle("Anchor uses Gamma", subject_ids=[a, c]),
        "ad": _particle("Anchor uses Delta", subject_ids=[a, d]),
        "bc_strong": _particle("Beta feeds Gamma", subject_ids=[b, c], confidence=0.9),
        "bc_weak": _particle("Beta resembles Gamma", subject_ids=[b, c], confidence=0.3),
        "be": _particle("Beta borders Echo", subject_ids=[b, e]),
    }
    for p in particles.values():
        await insert_particle(session, p, EMB)
    await session.flush()
    return {"ids": {"a": a, "b": b, "c": c, "d": d, "e": e}, "p": particles}


@pytest.mark.asyncio
class TestNeighbourLinks:
    """a subject scope carries the links among its rendered subjects."""

    async def test_links_between_neighbours_render_and_never_widen_the_scope(
        self, db_session: Any
    ) -> None:
        w = await _seed_linked_neighbours(db_session)
        ids, p = w["ids"], w["p"]
        data = await build_graph_data(db_session, subject_id=ids["a"])
        assert {n.subject_id for n in data.nodes} == {ids["a"], ids["b"], ids["c"], ids["d"]}
        assert p["bc_strong"].id in data.particles and p["bc_weak"].id in data.particles
        assert p["be"].id not in data.particles  # Echo is not rendered, so no link reaches it
        pair = tuple(sorted((ids["b"], ids["c"])))
        assert (pair[0], pair[1], p["bc_strong"].id) in {
            (e.source, e.target, e.particle_id) for e in data.edges
        }
        link = next(x for x in data.links if (x.source, x.target) == pair)
        assert (link.particle_count, link.truncated) == (2, 0)
        # Boundary subjects still carry no cargo: Beta's link to Echo is not its cargo.
        assert all(n.cargo == [] for n in data.nodes if n.subject_id != ids["a"])

    async def test_grouped_subjects_are_listed_together_after_the_anchor(
        self, db_session: Any
    ) -> None:
        w = await _seed_linked_neighbours(db_session)
        ids = w["ids"]
        data = await build_graph_data(db_session, subject_id=ids["a"])
        clusters = {n.subject_id: n.cluster for n in data.nodes}
        assert clusters[ids["a"]] is None and clusters[ids["d"]] is None
        assert clusters[ids["b"]] == clusters[ids["c"]] == 0
        order = [n.subject_id for n in data.nodes]
        assert order[0] == ids["a"] and order[-1] == ids["d"]
        assert set(order[1:3]) == {ids["b"], ids["c"]}

    async def test_the_cap_keeps_the_best_supported_and_discloses(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        w = await _seed_linked_neighbours(db_session)
        ids, p = w["ids"], w["p"]
        monkeypatch.setattr(get_config().graph, "max_particles_per_link", 1)
        data = await build_graph_data(db_session, subject_id=ids["a"])
        assert p["bc_strong"].id in data.particles and p["bc_weak"].id not in data.particles
        pair = tuple(sorted((ids["b"], ids["c"])))
        link = next(x for x in data.links if (x.source, x.target) == pair)
        assert (link.particle_count, link.truncated) == (2, 1)
        assert data.census.link_particles_omitted == 1
        assert (
            "1 particle(s) on links between neighbours omitted (graph.max_particles_per_link = 1)"
        ) in data.disclosures

    async def test_switched_off_the_render_is_the_earlier_one(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        w = await _seed_linked_neighbours(db_session)
        ids, p = w["ids"], w["p"]
        monkeypatch.setattr(get_config().graph, "neighbour_links", False)
        data = await build_graph_data(db_session, subject_id=ids["a"])
        # The anchor's particles only, no counts, no groups, and the cut order
        # by support then id as before.
        assert set(data.particles) == {p["ab"].id, p["ac"].id, p["ad"].id}
        assert data.links == []
        assert all(n.cluster is None for n in data.nodes)
        assert [n.subject_id for n in data.nodes] == [
            ids["a"],
            *sorted((ids["b"], ids["c"], ids["d"])),
        ]
        assert data.census.link_particles_omitted == 0

    async def test_a_retired_link_particle_neither_renders_nor_counts(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import update_particle_status

        w = await _seed_linked_neighbours(db_session)
        ids, p = w["ids"], w["p"]
        await update_particle_status(
            db_session, p["bc_weak"].id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=ids["a"])
        assert p["bc_weak"].id not in data.particles
        pair = tuple(sorted((ids["b"], ids["c"])))
        link = next(x for x in data.links if (x.source, x.target) == pair)
        assert (link.particle_count, link.truncated) == (1, 0)

    async def test_a_link_particle_below_the_floor_is_dropped_and_disclosed(
        self, db_session: Any
    ) -> None:
        w = await _seed_linked_neighbours(db_session)
        ids, p = w["ids"], w["p"]
        data = await build_graph_data(db_session, subject_id=ids["a"], min_particle_confidence=0.5)
        assert p["bc_strong"].id in data.particles and p["bc_weak"].id not in data.particles
        pair = tuple(sorted((ids["b"], ids["c"])))
        link = next(x for x in data.links if (x.source, x.target) == pair)
        assert link.particle_count == 1
        assert data.census.dropped_below_threshold == 1

    async def test_a_dropped_scope_particle_is_disclosed_once(self, db_session: Any) -> None:
        from particles.store.particle_store import insert_particle

        w = await _seed_linked_neighbours(db_session)
        ids = w["ids"]
        # One of the anchor's own particles, naming two rendered subjects and
        # below the floor: the scope pass drops it, and the link gather, which
        # asks for every particle joining rendered subjects, must not drop it
        # a second time.
        weak = _particle("Anchor doubts Beta", subject_ids=[ids["a"], ids["b"]], confidence=0.2)
        await insert_particle(db_session, weak, EMB)
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=ids["a"], min_particle_confidence=0.5)
        assert weak.id not in data.particles
        # The anchor's weak particle and the weak Beta-Gamma link: two, not three.
        assert data.census.dropped_below_threshold == 2
        assert "2 particle(s) below min_particle_confidence = 0.5 dropped" in (data.disclosures)

    async def test_a_link_asserted_after_the_as_of_instant_is_not_shown(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        a, b, c = _subject("Then"), _subject("Left"), _subject("Right")
        for s in (a, b, c):
            await insert_subject(db_session, s)
        early = [
            _particle("Then knew Left", subject_ids=[a.id, b.id], asserted_at=T1980),
            _particle("Then knew Right", subject_ids=[a.id, c.id], asserted_at=T1980),
            _particle("Left met Right", subject_ids=[b.id, c.id], asserted_at=T1980),
        ]
        late = _particle("Left married Right", subject_ids=[b.id, c.id])
        for p in (*early, late):
            await insert_particle(db_session, p, EMB)
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=a.id, as_of=T2000)
        assert early[2].id in data.particles and late.id not in data.particles
        pair = tuple(sorted((b.id, c.id)))
        link = next(x for x in data.links if (x.source, x.target) == pair)
        assert link.particle_count == 1

    async def test_badges_are_computed_for_rendered_particles_only(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config
        from particles.operations import graph_view

        w = await _seed_linked_neighbours(db_session)
        ids, p = w["ids"], w["p"]
        monkeypatch.setattr(get_config().graph, "max_particles_per_link", 1)
        seen: list[set[str]] = []
        real = graph_view.compute_contested_badges

        async def spy(session: Any, targets: list[Particle], **kwargs: Any) -> Any:
            seen.append({t.id for t in targets})
            return await real(session, targets, **kwargs)

        monkeypatch.setattr(graph_view, "compute_contested_badges", spy)
        data = await build_graph_data(db_session, subject_id=ids["a"])
        assert seen == [set(data.particles)]
        assert p["bc_weak"].id not in seen[0]

    async def test_same_store_same_payload_and_an_unrelated_change_moves_nothing(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import insert_particle

        w = await _seed_linked_neighbours(db_session)
        ids = w["ids"]
        first = await build_graph_data(db_session, subject_id=ids["a"])
        again = await build_graph_data(db_session, subject_id=ids["a"])
        assert first.model_dump_json() == again.model_dump_json()
        # A new particle that joins no two rendered subjects: Echo is not rendered.
        await insert_particle(db_session, _particle("Echo is distant", subject_ids=[ids["e"]]), EMB)
        await insert_particle(
            db_session, _particle("Beta also borders Echo", subject_ids=[ids["b"], ids["e"]]), EMB
        )
        await db_session.flush()
        after = await build_graph_data(db_session, subject_id=ids["a"])
        assert [(n.subject_id, n.cluster) for n in after.nodes] == [
            (n.subject_id, n.cluster) for n in first.nodes
        ]
        assert after.links == first.links

    async def test_two_hops_join_the_boundary_subjects_too(self, db_session: Any) -> None:
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        a, b, c, d = (_subject(n) for n in ("Hub", "Near", "FarOne", "FarTwo"))
        for s in (a, b, c, d):
            await insert_subject(db_session, s)
        chain = [
            _particle("Hub knows Near", subject_ids=[a.id, b.id]),
            _particle("Near knows FarOne", subject_ids=[b.id, c.id]),
            _particle("Near knows FarTwo", subject_ids=[b.id, d.id]),
        ]
        far = _particle("FarOne knows FarTwo", subject_ids=[c.id, d.id])
        for p in (*chain, far):
            await insert_particle(db_session, p, EMB)
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=a.id, hops=2)
        # FarOne and FarTwo are boundary subjects at hop 2: their link is not one
        # of the scope's own particles, and the link gather adds it.
        assert far.id in data.particles


@pytest.mark.asyncio
class TestQueryScope:
    async def test_retrieval_hits_are_flagged(self, db_session: Any) -> None:
        from particles import embeddings as ep

        a, _b, _c, (cargo1, cargo2, edge_ab, _bc) = await _seed_neighbourhood(db_session)
        model = MagicMock()
        model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
        original = ep._embedding_model
        ep.set_embedding_model(model)
        try:
            data = await build_graph_data(db_session, query="what borders alpha?")
        finally:
            ep.set_embedding_model(original)

        assert data.scope_type == "query"
        assert data.census.scope.startswith("query retrieval set")
        # Every hit subject renders at hop 0; hits are flagged.
        assert all(n.hop == 0 for n in data.nodes)
        hits = {pid for pid, info in data.particles.items() if info.retrieval_hit}
        assert cargo1.id in hits and edge_ab.id in hits

    async def test_query_scope_never_reaches_the_llm(self, db_session: Any) -> None:
        """retrieve_ranked generates no NL answer — no API key needed."""
        from particles import embeddings as ep

        await _seed_neighbourhood(db_session)
        model = MagicMock()
        model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
        original = ep._embedding_model
        ep.set_embedding_model(model)
        try:
            data = await build_graph_data(db_session, query="anything")
        finally:
            ep.set_embedding_model(original)
        assert data.census.rendered_particles > 0


@pytest.mark.asyncio
class TestUtilityEvidence:
    async def test_utility_scores_size_nodes_not_opacity(self, db_session: Any) -> None:
        from particles.store.utility_store import record_utility_events

        a, _b, _c, (cargo1, _c2, _ab, _bc) = await _seed_neighbourhood(db_session)
        baseline = await build_graph_data(db_session, subject_id=a.id)
        await record_utility_events(
            db_session, "session-1", {cargo1.id: "literal"}, observed_at=datetime.now(UTC)
        )
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=a.id)

        assert data.particles[cargo1.id].utility_score > 0.0
        node = next(n for n in data.nodes if n.subject_id == a.id)
        assert node.utility_score > 0.0
        # Display-only: utility never modulates effective confidence.
        assert (
            data.particles[cargo1.id].effective_confidence
            == baseline.particles[cargo1.id].effective_confidence
        )


@pytest.mark.asyncio
class TestHtmlArtifact:
    def _extract_payload(self, html_text: str) -> Any:
        marker = '<script type="application/json" id="graph-data">'
        start = html_text.index(marker) + len(marker)
        end = html_text.index("</script>", start)
        return json.loads(html_text[start:end])

    async def test_export_writes_self_contained_html(self, db_session: Any, tmp_path: Path) -> None:
        from particles.exporters.graph import GraphExporter

        a, _b, _c, particles = await _seed_neighbourhood(db_session)
        out = tmp_path / "graph.html"
        summary = await GraphExporter().export(db_session, out, subject=a.id)

        assert summary.format == "graph"
        assert summary.files_written == 1
        assert summary.subjects == 2 and summary.candidate_subjects == 2
        assert summary.particles_dropped_below_threshold == 0

        html_text = out.read_text(encoding="utf-8")
        assert "Cytoscape Consortium" in html_text  # vendored lib present
        payload = self._extract_payload(html_text)
        assert {n["subject_id"] for n in payload["nodes"]} == {a.id, _b.id}
        assert payload["census"]["rendered_subjects"] == 2

    async def test_export_carries_the_links_and_draws_one_line_per_pair(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        """the page gets the exact counts and bundles by pair."""
        from particles.exporters.graph import GraphExporter

        w = await _seed_linked_neighbours(db_session)
        ids = w["ids"]
        out = tmp_path / "graph.html"
        await GraphExporter().export(db_session, out, subject=ids["a"])

        html_text = out.read_text(encoding="utf-8")
        payload = self._extract_payload(html_text)
        pair = sorted((ids["b"], ids["c"]))
        link = next(x for x in payload["links"] if [x["source"], x["target"]] == pair)
        assert link["particle_count"] == 2
        assert payload["nodes"][0]["subject_id"] == ids["a"]  # ring order: anchor first
        # The page's script reads the counts and draws a line per pair, where it
        # used to draw one curve per particle.
        assert "DATA.links" in html_text and "bundleWidth(b.standsFor)" in html_text
        assert "DATA.edges.forEach((e, i)" not in html_text

    async def test_script_breakout_content_stays_escaped(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        from particles.exporters.graph import GraphExporter
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        s = _subject("Evil")
        await insert_subject(db_session, s)
        evil = "</script><script>alert(1)</script>"
        await insert_particle(db_session, _particle(evil, subject_ids=[s.id]), EMB)
        out = tmp_path / "evil.html"
        await GraphExporter().export(db_session, out, subject=s.id)

        html_text = out.read_text(encoding="utf-8")
        payload = self._extract_payload(html_text)  # parse fails on a breakout
        [info] = payload["particles"].values()
        assert info["content"] == evil

    async def test_artifact_carries_the_embed_hooks(self, db_session: Any, tmp_path: Path) -> None:
        """The export is normally embedded in a page that owns its own palette,
        and an iframe cannot read its parent's DOM — so the artifact takes the
        theme from `?theme=` at load and from a `particles-graph-theme`
        postMessage afterwards, and its details panel is dismissible without
        covering the element that opened it.
        """
        from particles.exporters.graph import GraphExporter

        a, _b, _c, _ = await _seed_neighbourhood(db_session)
        out = tmp_path / "graph.html"
        await GraphExporter().export(db_session, out, subject=a.id)
        html_text = out.read_text(encoding="utf-8")

        assert 'get("theme")' in html_text and "particles-graph-theme" in html_text
        # Still light by default: the encodings are calibrated on a light canvas.
        assert '<html lang="en" data-theme="light">' in html_text
        # The drawer shares the row with the canvas and can always be closed.
        assert 'id="panel-close"' in html_text
        assert "#panel.open { display: flex; }" in html_text
        # The legend entry must fold at iframe widths, not push a scrollbar.
        legend_rule = html_text.split(".legend span {", 1)[1].split("}", 1)[0]
        assert "nowrap" not in legend_rule

    async def test_vendored_cytoscape_is_inline_safe(self) -> None:
        from particles.exporters.graph._assets import cytoscape_js, graph_assets_dir

        assert (graph_assets_dir() / "LICENSE.cytoscape.txt").exists()
        assert "</script" not in cytoscape_js().lower()

    async def test_render_is_deterministic(self, db_session: Any) -> None:
        from particles.exporters.graph.render import render_html

        a, _b, _c, _ = await _seed_neighbourhood(db_session)
        data1 = await build_graph_data(db_session, subject_id=a.id)
        data2 = await build_graph_data(db_session, subject_id=a.id)
        assert data1.model_dump() == data2.model_dump()
        stamp = datetime(2026, 7, 23, tzinfo=UTC)
        assert render_html(data1, generated_at=stamp) == render_html(data2, generated_at=stamp)

    async def test_a_subject_label_cannot_splice_the_payload_into_markup(
        self, db_session: Any
    ) -> None:
        """Security review D33: a placeholder name in a label stays literal text."""
        from particles.exporters.graph.render import render_html

        a, _b, _c, _ = await _seed_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id=a.id)
        anchor = next(n for n in data.nodes if n.subject_id == a.id)
        anchor.label = "__GRAPH_DATA_JSON__ __CYTOSCAPE_JS__"
        page = render_html(data, generated_at=datetime(2026, 7, 23, tzinfo=UTC))
        title = page.split("<title>", 1)[1].split("</title>", 1)[0]
        assert "__GRAPH_DATA_JSON__" in title and "{" not in title
        heading = page.split("<h1>", 1)[1].split("</h1>", 1)[0]
        assert "__CYTOSCAPE_JS__" in heading and "{" not in heading

    async def test_exporter_requires_output_and_scope(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        from particles.exporters.graph import GraphExporter

        with pytest.raises(ValueError, match="output file path"):
            await GraphExporter().export(db_session, None, subject="s")
        with pytest.raises(ValueError, match="scope is mandatory"):
            await GraphExporter().export(db_session, tmp_path / "x.html")


class TestCliUsageErrors:
    """Exporter usage errors reach the operator as one clean stderr line
    with exit code 2 — never a traceback."""

    def test_unknown_subject_is_a_clean_cli_error(self, cli_db: Path, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from particles.api.cli import app

        result = CliRunner().invoke(
            app,
            [
                "export",
                "graph",
                str(tmp_path / "g.html"),
                "--subject",
                "b5f94c7b-4916-4311-9566-19f704f4a199",
            ],
        )
        assert result.exit_code == 2
        assert "unknown subject id" in result.output
        assert "store-scoped" in result.output
        assert "Traceback" not in result.output

    def test_missing_scope_is_a_clean_cli_error(self, cli_db: Path, tmp_path: Path) -> None:
        from typer.testing import CliRunner

        from particles.api.cli import app

        result = CliRunner().invoke(app, ["export", "graph", str(tmp_path / "g.html")])
        assert result.exit_code == 2
        assert "scope is mandatory" in result.output
        assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# D33 residual: the payload escapes every '<' (security review 2026-10-24-2, P51)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d33_the_graph_payload_cannot_open_a_script_escape(db_session: Any) -> None:
    """A stored label cannot make the JSON block swallow the glue script.

    An HTML comment opener followed by a script start tag inside a script
    element sends the parser into its double-escaped state, where the block's
    own closing tag no longer ends it. ``render_html`` escapes only the
    closing-tag sequence.
    """
    from particles.exporters.graph.render import render_html
    from particles.operations.graph_view import build_graph_data

    a, _b, _c, _ = await _seed_neighbourhood(db_session)
    data = await build_graph_data(db_session, subject_id=a.id)
    anchor = next(n for n in data.nodes if n.subject_id == a.id)
    anchor.label = "Alpha <!--<script>"
    page = render_html(data, generated_at=datetime(2026, 7, 23, tzinfo=UTC))
    block = page.split('<script type="application/json" id="graph-data">', 1)[1]
    block = block.split("</script>", 1)[0]
    assert "<!--" not in block and "<script" not in block.lower()


async def _seed_grouped_neighbourhood(session: Any) -> dict[str, Any]:
    """Anchor with six neighbours: Beta, Gamma and Delta share particles, so do
    Echo and Foxtrot, and Golf is tied to the anchor alone.

    Hotel is linked to Beta and not to the anchor, so it is outside the
    one-hop scope. Gamma and Echo share one particle, which joins the two
    groups without merging them.
    """
    from particles.store.particle_store import insert_particle
    from particles.store.subject_store import insert_subject

    names = ("Anchor", "Beta", "Gamma", "Delta", "Echo", "Foxtrot", "Golf", "Hotel")
    subjects = {name: _subject(name) for name in names}
    for s in subjects.values():
        await insert_subject(session, s)
    ids = {key: subjects[name].id for key, name in zip("abcdefgh", names, strict=True)}
    a, b, c, d, e, f, g, h = (ids[k] for k in "abcdefgh")
    particles = {
        "own": _particle("Anchor stands alone", subject_ids=[a]),
        "ab": _particle("Anchor uses Beta", subject_ids=[a, b]),
        "ab2": _particle("Anchor ships Beta", subject_ids=[a, b]),
        "ac": _particle("Anchor uses Gamma", subject_ids=[a, c]),
        "ad": _particle("Anchor uses Delta", subject_ids=[a, d]),
        "ae": _particle("Anchor uses Echo", subject_ids=[a, e]),
        "af": _particle("Anchor uses Foxtrot", subject_ids=[a, f]),
        "ag": _particle("Anchor uses Golf", subject_ids=[a, g]),
        "bc1": _particle("Beta feeds Gamma", subject_ids=[b, c]),
        "bc2": _particle("Beta wraps Gamma", subject_ids=[b, c]),
        "cd": _particle("Gamma feeds Delta", subject_ids=[c, d]),
        "ef": _particle("Echo feeds Foxtrot", subject_ids=[e, f]),
        "ce": _particle("Gamma calls Echo", subject_ids=[c, e], confidence=0.3),
        "bh": _particle("Beta borders Hotel", subject_ids=[b, h]),
    }
    for p in particles.values():
        await insert_particle(session, p, EMB)
    await session.flush()
    return {"ids": ids, "p": particles}


@pytest.mark.asyncio
class TestNeighbourhoodOverview:
    """a one-hop subject scope has a second view, of counted parts."""

    async def test_the_overview_counts_every_neighbour_in_one_part(self, db_session: Any) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert data.view == "groups"
        assert [n.subject_id for n in data.nodes] == [ids["a"]]
        assert [(x.kind, x.part, x.member_count, x.caption) for x in data.groups] == [
            ("group", ids["c"], 3, "Gamma, Beta, Delta"),
            ("group", ids["e"], 2, "Echo, Foxtrot"),
            ("ungrouped", ids["g"], 1, "linked only to Anchor"),
        ]
        assert sum(x.member_count for x in data.groups) == data.census.candidate_subjects - 1
        assert data.census.grouped_subjects == 6 and data.census.rendered_subjects == 1
        # Hotel is not one hop from the anchor, so no part holds it.
        assert ids["h"] not in {m.subject_id for x in data.groups for m in x.members}
        # The anchor's particles that name a neighbour are counted, never listed.
        assert [x.particle_count for x in data.groups] == [4, 2, 1]
        assert set(data.particles) == {p["own"].id}
        assert data.nodes[0].cargo == [p["own"].id]
        assert data.links == [] and data.edges == []
        link = data.group_links[0]
        assert (link.source, link.target, link.particle_count) == (ids["c"], ids["e"], 1)
        assert not any("graph.max_nodes" in line for line in data.disclosures)

    async def test_a_call_without_view_is_the_subject_render(self, db_session: Any) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        data = await build_graph_data(db_session, subject_id=ids["a"])
        explicit = await build_graph_data(db_session, subject_id=ids["a"], view="subjects")
        assert data.model_dump_json() == explicit.model_dump_json()
        assert data.view == "subjects" and data.groups == [] and data.group_links == []
        assert data.census.grouped_subjects == 0
        assert len(data.nodes) == 7

    async def test_auto_switches_at_the_node_cap(self, db_session: Any) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        # Seven subjects: a cap of seven draws them all, a cap of six does not.
        fits = await build_graph_data(db_session, subject_id=ids["a"], view="auto", max_nodes=7)
        assert fits.view == "subjects" and len(fits.nodes) == 7 and fits.groups == []
        over = await build_graph_data(db_session, subject_id=ids["a"], view="auto", max_nodes=6)
        assert over.view == "groups" and len(over.nodes) == 1
        # At two hops, and on another scope, auto is the subject render.
        far = await build_graph_data(
            db_session, subject_id=ids["a"], view="auto", max_nodes=6, hops=2
        )
        assert far.view == "subjects"

    async def test_auto_with_links_off_is_the_subject_render(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        w = await _seed_grouped_neighbourhood(db_session)
        monkeypatch.setattr(get_config().graph, "neighbour_links", False)
        data = await build_graph_data(
            db_session, subject_id=w["ids"]["a"], view="auto", max_nodes=6
        )
        assert data.view == "subjects" and data.groups == []

    async def test_a_part_opens_as_a_subject_render_of_its_members(self, db_session: Any) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        # Addressed by any member, not only the part's own address.
        data = await build_graph_data(db_session, subject_id=ids["a"], part=ids["d"])
        assert data.view == "subjects"
        assert {n.subject_id for n in data.nodes} == {ids[k] for k in "abcd"}
        assert [(x.kind, x.part, x.member_count) for x in data.groups] == [("group", ids["c"], 3)]
        assert data.disclosures[0] == ("showing the group of Gamma, Beta, Delta: 3 of 6 neighbours")
        assert data.census.candidate_subjects == 4
        # The links inside the part render with their particles; the one that
        # crosses to another part does not.
        assert {p["bc1"].id, p["bc2"].id, p["cd"].id} <= set(data.particles)
        assert p["ce"].id not in data.particles and p["ef"].id not in data.particles
        # The anchor keeps its own claim and the ones that name a member. A
        # claim about a subject of another part is that part's, not its cargo.
        anchor = next(n for n in data.nodes if n.subject_id == ids["a"])
        assert anchor.cargo == [p["own"].id]
        assert p["ae"].id not in data.particles and p["ag"].id not in data.particles
        pair = tuple(sorted((ids["b"], ids["c"])))
        link = next(x for x in data.links if (x.source, x.target) == pair)
        assert link.particle_count == 2

    async def test_the_ungrouped_part_opens_too(self, db_session: Any) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        data = await build_graph_data(
            db_session, subject_id=ids["a"], part=ids["g"], part_kind="ungrouped"
        )
        assert {n.subject_id for n in data.nodes} == {ids["a"], ids["g"]}
        assert data.disclosures == ["showing the ungrouped subjects: 1 of 6 neighbours"]

    async def test_an_opened_part_says_when_its_kind_has_changed(self, db_session: Any) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        data = await build_graph_data(
            db_session, subject_id=ids["a"], part=ids["b"], part_kind="ungrouped"
        )
        assert data.groups[0].kind == "group"
        assert "this subject was in the ungrouped part and is now in a group" in data.disclosures

    async def test_groups_past_the_limit_are_counted_together(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        monkeypatch.setattr(get_config().graph, "max_groups", 1)
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert [(x.kind, x.group_count, x.member_count) for x in data.groups] == [
            ("group", 1, 3),
            ("smaller_groups", 1, 2),
            ("ungrouped", 0, 1),
        ]
        opened = await build_graph_data(db_session, subject_id=ids["a"], part=ids["f"])
        assert {n.subject_id for n in opened.nodes} == {ids["a"], ids["e"], ids["f"]}
        assert opened.disclosures[0] == "showing the 1 smaller group: 2 of 6 neighbours"

    async def test_a_neighbourhood_past_the_read_limit_is_bounded_and_says_so(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        # Only the neighbour that shares most with the anchor is read for
        # links, so nothing is grouped, and every neighbour is still counted.
        monkeypatch.setattr(get_config().graph, "max_overview_subjects", 1)
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert [(x.kind, x.member_count) for x in data.groups] == [("ungrouped", 6)]
        assert data.group_links == []
        assert data.census.grouped_subjects == 6
        assert (
            "5 subject(s) share the fewest particles with the anchor and are past "
            "graph.max_overview_subjects = 1: their links to other subjects were not "
            "read, and they are counted as ungrouped"
        ) in data.disclosures
        # At the default the limit does not bind and nothing is said.
        monkeypatch.setattr(get_config().graph, "max_overview_subjects", 2000)
        whole = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert not any("max_overview_subjects" in line for line in whole.disclosures)
        assert [x.kind for x in whole.groups] == ["group", "group", "ungrouped"]

    async def test_a_particle_outside_the_lens_counts_in_no_part(self, db_session: Any) -> None:
        from particles.store.particle_store import update_particle_status

        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        # Below the confidence floor: the one particle between the two groups.
        floored = await build_graph_data(
            db_session, subject_id=ids["a"], view="groups", min_particle_confidence=0.5
        )
        assert floored.group_links == []
        assert floored.census.dropped_below_threshold == 1
        # Retired: an anchor particle no longer counts on its part.
        await update_particle_status(
            db_session, p["ab2"].id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert [x.particle_count for x in data.groups] == [3, 2, 1]

    async def test_a_link_asserted_after_the_as_of_instant_joins_no_group(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        a, b, c = _subject("Then"), _subject("Left"), _subject("Right")
        for s in (a, b, c):
            await insert_subject(db_session, s)
        world = [
            _particle("Then knew Left", subject_ids=[a.id, b.id], asserted_at=T1980),
            _particle("Then knew Right", subject_ids=[a.id, c.id], asserted_at=T1980),
            _particle("Left married Right", subject_ids=[b.id, c.id]),
        ]
        for p in world:
            await insert_particle(db_session, p, EMB)
        await db_session.flush()
        then = await build_graph_data(db_session, subject_id=a.id, view="groups", as_of=T2000)
        assert [x.kind for x in then.groups] == ["ungrouped"]
        now = await build_graph_data(db_session, subject_id=a.id, view="groups")
        assert [x.kind for x in now.groups] == ["group"]

    async def test_a_subject_with_no_neighbours_has_an_empty_overview(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        lone = _subject("Lone")
        await insert_subject(db_session, lone)
        claim = _particle("Lone stands alone", subject_ids=[lone.id])
        await insert_particle(db_session, claim, EMB)
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=lone.id, view="groups")
        assert data.view == "groups" and data.groups == [] and data.group_links == []
        assert data.nodes[0].cargo == [claim.id]
        # There is no part to open, so nothing says to open one.
        assert data.disclosures == []

    async def test_the_same_store_gives_the_same_bytes(self, db_session: Any) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        for kwargs in ({"view": "groups"}, {"part": ids["c"]}):
            first = await build_graph_data(db_session, subject_id=ids["a"], **kwargs)
            second = await build_graph_data(db_session, subject_id=ids["a"], **kwargs)
            assert first.model_dump_json() == second.model_dump_json()

    async def test_requests_the_overview_cannot_answer_are_refused(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        a = ids["a"]
        with pytest.raises(ValueError, match="names no subject one hop"):
            await build_graph_data(db_session, subject_id=a, part=ids["h"])
        with pytest.raises(ValueError, match="at one hop"):
            await build_graph_data(db_session, subject_id=a, view="groups", hops=2)
        with pytest.raises(ValueError, match="at one hop"):
            await build_graph_data(db_session, subject_id=a, part=ids["b"], hops=2)
        with pytest.raises(ValueError, match="subject scope only"):
            await build_graph_data(db_session, query="anything", view="groups")
        with pytest.raises(ValueError, match="pass part with it"):
            await build_graph_data(db_session, subject_id=a, part_kind="group")
        with pytest.raises(ValueError, match="depth is 1"):
            await build_graph_data(db_session, subject_id=a, part=ids["b"], depth=3)
        with pytest.raises(ValueError, match="pass part with it"):
            await build_graph_data(db_session, subject_id=a, depth=2)
        with pytest.raises(ValueError, match="no third level"):
            await build_graph_data(db_session, subject_id=a, part=ids["b"], depth=2, view="groups")
        monkeypatch.setattr(get_config().graph, "neighbour_links", False)
        with pytest.raises(ValueError, match=r"graph\.neighbour_links"):
            await build_graph_data(db_session, subject_id=a, view="groups")


async def _seed_two_level_neighbourhood(session: Any) -> dict[str, Any]:
    """An anchor whose neighbourhood has a group that divides again.

    Seven subjects (Z0 to Z6) all share a particle with each other. Two
    triangles, B-C-D and E-F-G, are joined by one particle, C with E. Beside
    the seven, the two triangles fall in one group of the neighbourhood;
    taken alone, they are two groups with one line between them. Solo is tied
    to the anchor and to nothing else.
    """
    from itertools import combinations

    from particles.store.particle_store import insert_particle
    from particles.store.subject_store import insert_subject

    names = ["Anchor", "Beta", "Gamma", "Delta", "Echo", "Foxtrot", "Golf", "Solo"]
    names += [f"Zulu{i}" for i in range(7)]
    subjects = {name: _subject(name) for name in names}
    for s in subjects.values():
        await insert_subject(session, s)
    ids = {name: s.id for name, s in subjects.items()}
    pairs = [
        ("Beta", "Gamma"),
        ("Gamma", "Delta"),
        ("Beta", "Delta"),
        ("Echo", "Foxtrot"),
        ("Foxtrot", "Golf"),
        ("Echo", "Golf"),
        ("Gamma", "Echo"),
        *combinations([f"Zulu{i}" for i in range(7)], 2),
    ]
    particles = [_particle("Anchor stands alone", subject_ids=[ids["Anchor"]])]
    particles += [
        _particle(f"Anchor uses {name}", subject_ids=[ids["Anchor"], ids[name]])
        for name in names[1:]
    ]
    particles += [_particle(f"{x} meets {y}", subject_ids=[ids[x], ids[y]]) for x, y in pairs]
    for particle in particles:
        await insert_particle(session, particle, EMB)
    await session.flush()
    return ids


@pytest.mark.asyncio
class TestPartOverview:
    """a group part of an overview has a second view, its own groups."""

    async def test_each_part_states_its_lines_and_those_between_its_groups(
        self, db_session: Any
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        data = await build_graph_data(db_session, subject_id=ids["Anchor"], view="groups")
        assert [
            (x.kind, x.member_count, x.member_links, x.cross_group_links) for x in data.groups
        ] == [
            ("group", 7, 21, 0),
            ("group", 6, 7, 1),
            ("ungrouped", 1, 0, 0),
        ]
        assert data.enclosing is None

    async def test_a_part_opens_as_its_own_groups_when_asked(self, db_session: Any) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        first = (await build_graph_data(db_session, subject_id=a, view="groups")).groups[1]
        data = await build_graph_data(db_session, subject_id=a, part=ids["Foxtrot"], view="groups")
        assert data.view == "groups"
        assert [n.subject_id for n in data.nodes] == [a]
        assert data.links == [] and data.edges == []
        assert data.enclosing is not None and data.enclosing.part == first.part
        assert data.enclosing.member_count == 6 and data.enclosing.cross_group_links == 1
        assert [(x.kind, x.member_count, x.title) for x in data.groups] == [
            ("group", 3, None),
            ("group", 3, None),
        ]
        members = {m.subject_id for x in data.groups for m in x.members}
        assert members == {ids[n] for n in ("Beta", "Gamma", "Delta", "Echo", "Foxtrot", "Golf")}
        # Each second-level part counts the particles its members share with
        # the anchor, and the one line between the two is a count.
        assert [x.particle_count for x in data.groups] == [3, 3]
        assert [link.particle_count for link in data.group_links] == [1]
        assert data.census.grouped_subjects == 6 and data.census.rendered_subjects == 1
        assert data.disclosures == [
            f"6 subject(s) of the group of {', '.join(m.label for m in first.members[:3])} "
            "are counted in 2 part(s) and not drawn: open a part to see its subjects"
        ]
        assert data.notices[0].kind == "scope"
        # A caller who expected another kind of part is told it has moved.
        stale = await build_graph_data(
            db_session, subject_id=a, part=ids["Foxtrot"], view="groups", part_kind="ungrouped"
        )
        moved = "this subject was in the ungrouped part and is now in a group"
        assert stale.disclosures == [*data.disclosures, moved]

    async def test_auto_opens_a_part_as_groups_at_the_threshold(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        # One line runs between the two groups inside the part: under the
        # default threshold the part opens as its subjects, exactly as a call
        # with no view does.
        below = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="auto")
        plain = await build_graph_data(db_session, subject_id=a, part=ids["Beta"])
        assert below.model_dump_json() == plain.model_dump_json()
        assert below.view == "subjects" and below.enclosing is None
        monkeypatch.setattr(get_config().graph, "part_groups_min_crossing_lines", 1)
        at = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="auto")
        assert at.view == "groups" and len(at.groups) == 2
        # A part with no line between groups inside it stays a picture.
        whole = await build_graph_data(db_session, subject_id=a, part=ids["Zulu0"], view="auto")
        assert whole.view == "subjects" and len(whole.nodes) == 8
        # A call with no view is the subject render whatever the threshold.
        still = await build_graph_data(db_session, subject_id=a, part=ids["Beta"])
        assert still.model_dump_json() == plain.model_dump_json()

    async def test_a_part_over_the_node_cap_that_meets_the_condition_opens_as_groups(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        # Six members against a cap of three. Below the threshold the part is
        # its subjects, cut and disclosed, as before this record.
        cut = await build_graph_data(
            db_session, subject_id=a, part=ids["Beta"], view="auto", max_nodes=3
        )
        assert cut.view == "subjects" and len(cut.nodes) == 3
        assert any("graph.max_nodes" in d for d in cut.disclosures)
        # At the threshold the condition is read before any cut, and the
        # part's overview counts every member (§3).
        monkeypatch.setattr(get_config().graph, "part_groups_min_crossing_lines", 1)
        at = await build_graph_data(
            db_session, subject_id=a, part=ids["Beta"], view="auto", max_nodes=3
        )
        assert at.view == "groups"
        assert sum(g.member_count for g in at.groups) == 6
        assert not any("graph.max_nodes" in d for d in at.disclosures)

    async def test_depth_two_opens_a_part_of_a_part(self, db_session: Any) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        data = await build_graph_data(
            db_session, subject_id=a, part=ids["Golf"], depth=2, part_kind="group"
        )
        assert data.view == "subjects"
        assert {n.subject_id for n in data.nodes} == {a, ids["Echo"], ids["Foxtrot"], ids["Golf"]}
        assert [(x.kind, x.member_count) for x in data.groups] == [("group", 3)]
        assert data.enclosing is not None and data.enclosing.member_count == 6
        assert data.disclosures[0].startswith("showing the group of ")
        assert ": 3 of 6 subjects of the group of " in data.disclosures[0]
        # The three lines among its members are drawn; the one that crosses to
        # the other second-level part is not.
        drawn = {(x.source, x.target) for x in data.links if a not in (x.source, x.target)}
        assert len(drawn) == 3
        assert tuple(sorted((ids["Gamma"], ids["Echo"]))) not in drawn
        # auto at the second level is the subject render.
        auto = await build_graph_data(
            db_session, subject_id=a, part=ids["Golf"], depth=2, part_kind="group", view="auto"
        )
        assert auto.model_dump_json() == data.model_dump_json()

    async def test_a_part_with_no_groups_of_its_own_opens_as_its_subjects(
        self, db_session: Any
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        note = "this part has no groups of its own to open, so its subjects are shown"
        plain = await build_graph_data(db_session, subject_id=a, part=ids["Zulu3"])
        assert note not in plain.disclosures
        # A kind named for a part of a part is not compared with the part
        # the render fell back to.
        for kwargs in ({"view": "groups"}, {"depth": 2, "part_kind": "smaller_groups"}):
            data = await build_graph_data(db_session, subject_id=a, part=ids["Zulu3"], **kwargs)
            assert data.view == "subjects" and data.enclosing is None
            assert len(data.nodes) == 8
            assert data.disclosures == [*plain.disclosures, note]
            assert data.notices[-1].kind == "note"
        # The part in no group is not a group, so it has no second level.
        solo = await build_graph_data(db_session, subject_id=a, part=ids["Solo"], view="groups")
        assert solo.view == "subjects" and note in solo.disclosures

    async def test_the_same_store_gives_the_same_bytes(self, db_session: Any) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        for kwargs in ({"view": "groups"}, {"depth": 2}):
            first = await build_graph_data(
                db_session, subject_id=ids["Anchor"], part=ids["Delta"], **kwargs
            )
            second = await build_graph_data(
                db_session, subject_id=ids["Anchor"], part=ids["Delta"], **kwargs
            )
            assert first.model_dump_json() == second.model_dump_json()
