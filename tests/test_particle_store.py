# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for particles/store/particle_store.py — row (de)serialization.

Regression coverage for review finding F4.7: ``ParticleRow.from_model`` /
``to_model`` dropped ``ProvenanceRef.chunk_hash`` from ``provenance_json``,
so any consumer of the JSON column (interchange export, reconcile-and-insert)
saw a lossy provenance ref even though the edge table kept the hash.

Also covers the chunk-hash carry-forward extractor match (2026-06-11 review
§4.2): the lookup must exact-match the parsed ``extractor_ref`` name/version,
not substring-match the JSON column.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from particles.core.schema import (
    Confidence,
    Particle,
    ParticleType,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.store.particle_store import (
    ParticleRow,
    get_active_particle_by_id_or_prefix,
    get_active_particles_for_chunk_hash,
    get_active_particles_with_extractor_id,
    get_active_particles_with_extractor_version,
    get_inconsistency_backrefs,
    insert_particle,
)


def _particle() -> Particle:
    return Particle(
        content="Water is H2O.",
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE,
                corpus_entry_id="e1",
                snapshot_id="s1",
                location="bytes 0-120",
                chunk_hash="a" * 64,
            )
        ],
        asserted_by="general-extractor",
        subject_ids=["sid-water"],
    )


class TestQuarantineBirthSeam:
    """insert_particle enforces the §6.6 quarantine-birth condition.

    The transition table admits ``(new) → PROVENANCE_STALE`` keyed on status
    alone; the *reason* condition — permitted only with
    ``status_reason = CONFLICT_PENDING`` — lives at this persistence seam.
    """

    @pytest.mark.asyncio
    async def test_born_provenance_stale_without_conflict_pending_refused(
        self, db_session: Any
    ) -> None:
        from particles.core.status import Status, StatusReason

        p = _particle().model_copy(
            update={"status": Status.PROVENANCE_STALE, "status_reason": StatusReason.TRUST_DEMOTED}
        )
        with pytest.raises(ValueError, match="CONFLICT_PENDING"):
            await insert_particle(db_session, p)

    @pytest.mark.asyncio
    async def test_born_provenance_stale_without_any_reason_refused(self, db_session: Any) -> None:
        from particles.core.status import Status

        p = _particle().model_copy(update={"status": Status.PROVENANCE_STALE})
        with pytest.raises(ValueError, match="CONFLICT_PENDING"):
            await insert_particle(db_session, p)

    @pytest.mark.asyncio
    async def test_born_provenance_stale_with_conflict_pending_accepted(
        self, db_session: Any
    ) -> None:
        from particles.core.status import Status, StatusReason
        from particles.store.particle_store import get_particle

        p = _particle().model_copy(
            update={
                "status": Status.PROVENANCE_STALE,
                "status_reason": StatusReason.CONFLICT_PENDING,
            }
        )
        await insert_particle(db_session, p)
        stored = await get_particle(db_session, p.id)
        assert stored is not None
        assert stored.status is Status.PROVENANCE_STALE
        assert stored.status_reason is StatusReason.CONFLICT_PENDING

    @pytest.mark.asyncio
    async def test_born_active_and_born_inconsistency_unaffected(self, db_session: Any) -> None:
        """The seam's first validation must not break the existing birth paths."""
        from particles.core.status import Status
        from particles.store.particle_store import get_particle

        active = _particle()
        inc = _particle().model_copy(update={"status": Status.INCONSISTENCY})
        await insert_particle(db_session, active)
        await insert_particle(db_session, inc)
        assert (await get_particle(db_session, active.id)) is not None
        assert (await get_particle(db_session, inc.id)) is not None


def test_provenance_round_trips_chunk_hash_and_location() -> None:
    """model → row → model preserves every ProvenanceRef field (F4.7)."""
    p = _particle()
    rp = ParticleRow.from_model(p).to_model()

    assert len(rp.provenance) == 1
    ref = rp.provenance[0]
    assert ref.type == ProvenanceRefType.SOURCE
    assert ref.corpus_entry_id == "e1"
    assert ref.snapshot_id == "s1"
    assert ref.location == "bytes 0-120"
    assert ref.chunk_hash == "a" * 64


def test_provenance_reads_legacy_rows_without_chunk_hash() -> None:
    """Rows written before the F4.7 fix have no chunk_hash key — read as None."""
    row = ParticleRow.from_model(_particle())
    legacy = json.loads(row.provenance_json)
    for ref in legacy:
        del ref["chunk_hash"]
        del ref["location"]
    row.provenance_json = json.dumps(legacy)

    ref = row.to_model().provenance[0]
    assert ref.chunk_hash is None
    assert ref.location is None
    assert ref.corpus_entry_id == "e1"


async def _seed_with_extractor_ref(
    session: Any,
    *,
    extractor_id: str,
    extractor_version: str,
    chunk_hash: str = "0" * 64,
) -> str:
    """Insert an ACTIVE particle carrying a given ``extractor_ref`` (and chunk hash)."""
    p = Particle(
        content=f"seeded claim from {extractor_id}",
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by=extractor_id,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE,
                corpus_entry_id="entry-1",
                snapshot_id="seed-snap",
                chunk_hash=chunk_hash,
            )
        ],
        extractor_ref={"name": extractor_id, "version": extractor_version},
    )
    await insert_particle(session, p, embedding=None)
    await session.commit()
    return p.id


class TestChunkHashExtractorMatch:
    """The carry-forward lookup exact-matches extractor id and version."""

    @pytest.mark.asyncio
    async def test_substring_extractor_id_is_not_a_hit(self, db_session: Any) -> None:
        """An id that is a substring of another extractor's id must miss.

        Regression for the 2026-06-11 review §4.2 nit: the lookup matched
        extractor id/version by JSON-text ``contains``, so a particle written
        by ``github-gist-extractor`` was a carry-forward hit for an extractor
        whose id is ``gist``.
        """
        chunk_hash = "b" * 64
        await _seed_with_extractor_ref(
            db_session,
            chunk_hash=chunk_hash,
            extractor_id="github-gist-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_for_chunk_hash(
            db_session, "entry-1", chunk_hash, "gist", "1.0.0"
        )
        assert hits == []

    @pytest.mark.asyncio
    async def test_substring_version_is_not_a_hit(self, db_session: Any) -> None:
        """A version that is a substring of the stored one (1.0 vs 1.0.0) must miss."""
        chunk_hash = "c" * 64
        await _seed_with_extractor_ref(
            db_session,
            chunk_hash=chunk_hash,
            extractor_id="test-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_for_chunk_hash(
            db_session, "entry-1", chunk_hash, "test-extractor", "1.0"
        )
        assert hits == []

    @pytest.mark.asyncio
    async def test_exact_match_is_a_hit(self, db_session: Any) -> None:
        """Positive control: the exact (id, version) pair still carries forward."""
        chunk_hash = "d" * 64
        pid = await _seed_with_extractor_ref(
            db_session,
            chunk_hash=chunk_hash,
            extractor_id="github-gist-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_for_chunk_hash(
            db_session, "entry-1", chunk_hash, "github-gist-extractor", "1.0.0"
        )
        assert [p.id for p in hits] == [pid]


class TestReindexExtractorSelectors:
    """the two reindex selector helpers exact-match the parsed key.

    ``get_active_particles_with_extractor_version`` /
    ``…_with_extractor_id`` used to select on ``extractor_ref_json.contains``
    alone — a raw substring match over the serialized JSON with no key
    discrimination, so a version false-hit on a *name* (and vice versa) and a
    nested id over-selected. These helpers back ``reindex
    --extractor-version`` / ``--extractor-id``, and reindex supersedes what it
    re-extracts, so over-selection silently retires particles the operator
    never scoped.
    """

    @pytest.mark.asyncio
    async def test_version_does_not_false_hit_on_extractor_name(self, db_session: Any) -> None:
        """A version string that appears inside the extractor *name* must miss."""
        await _seed_with_extractor_ref(
            db_session,
            extractor_id="legacy-2.0.0-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_with_extractor_version(db_session, "2.0.0")
        assert hits == []

    @pytest.mark.asyncio
    async def test_version_substring_is_not_a_hit(self, db_session: Any) -> None:
        """``1.0`` must not select a particle stamped ``1.0.0``."""
        await _seed_with_extractor_ref(
            db_session,
            extractor_id="test-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_with_extractor_version(db_session, "1.0")
        assert hits == []

    @pytest.mark.asyncio
    async def test_exact_version_is_a_hit(self, db_session: Any) -> None:
        """Positive control: the exact recorded version still selects."""
        pid = await _seed_with_extractor_ref(
            db_session,
            extractor_id="test-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_with_extractor_version(db_session, "1.0.0")
        assert [p.id for p in hits] == [pid]

    @pytest.mark.asyncio
    async def test_id_does_not_false_hit_on_version(self, db_session: Any) -> None:
        """An id string that appears inside the recorded *version* must miss."""
        await _seed_with_extractor_ref(
            db_session,
            extractor_id="general-extractor",
            extractor_version="2026.06-nightly",
        )

        hits = await get_active_particles_with_extractor_id(db_session, "nightly")
        assert hits == []

    @pytest.mark.asyncio
    async def test_nested_id_is_not_a_hit(self, db_session: Any) -> None:
        """``gist`` must not select a particle written by ``github-gist-extractor``."""
        await _seed_with_extractor_ref(
            db_session,
            extractor_id="github-gist-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_with_extractor_id(db_session, "gist")
        assert hits == []

    @pytest.mark.asyncio
    async def test_exact_id_is_a_hit(self, db_session: Any) -> None:
        """Positive control: the exact extractor id still selects, any version."""
        pid = await _seed_with_extractor_ref(
            db_session,
            extractor_id="github-gist-extractor",
            extractor_version="1.0.0",
        )

        hits = await get_active_particles_with_extractor_id(db_session, "github-gist-extractor")
        assert [p.id for p in hits] == [pid]


class TestInconsistencyBackrefs:
    """get_inconsistency_backrefs maps each particle referenced by
    an open INCONSISTENCY -> that INCONSISTENCY id, so the read tools can mark a
    returned ACTIVE belief as contested."""

    @pytest.mark.asyncio
    async def test_backrefs_map_referenced_particles_to_inconsistency(
        self, db_session: Any
    ) -> None:
        from particles.core.status import Status

        a = _particle().model_copy(update={"content": "Deploy key rotates monthly."})
        b = _particle().model_copy(update={"content": "Deploy key never rotates."})
        await insert_particle(db_session, a)

        inc = Particle(
            content=f"INCONSISTENCY: conflict.\nParticle A: {a.id}\nParticle B: {b.id}",
            confidence=Confidence(value=0.5, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            provenance=[
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=a.id, snapshot_id=a.id
                ),
                ProvenanceRef(
                    type=ProvenanceRefType.PARTICLE, corpus_entry_id=b.id, snapshot_id=b.id
                ),
                ProvenanceRef(
                    type=ProvenanceRefType.SOURCE, corpus_entry_id="e1", snapshot_id="s1"
                ),
            ],
            asserted_by="extract-pipeline",
            status=Status.INCONSISTENCY,
        )
        await insert_particle(db_session, inc)

        backrefs = await get_inconsistency_backrefs(db_session)
        # Both conflicting sides resolve to the INCONSISTENCY; the SOURCE ref is ignored.
        assert backrefs.get(a.id) == inc.id
        assert backrefs.get(b.id) == inc.id
        assert "e1" not in backrefs

    @pytest.mark.asyncio
    async def test_uncontested_particle_absent(self, db_session: Any) -> None:
        a = _particle()
        await insert_particle(db_session, a)
        backrefs = await get_inconsistency_backrefs(db_session)
        assert backrefs.get(a.id) is None


class TestParticleIdsForEntries:
    """``get_particle_ids_for_entries`` — the harvested-scope lookup."""

    @pytest.mark.asyncio
    async def test_maps_entries_to_their_particles(self, db_session: Any) -> None:
        from particles.store.particle_store import get_particle_ids_for_entries

        a = _particle()  # provenance → e1
        b = _particle().model_copy(
            update={
                "provenance": [ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e2")]
            }
        )
        c = _particle().model_copy(
            update={
                "provenance": [ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e3")]
            }
        )
        for p in (a, b, c):
            await insert_particle(db_session, p)

        ids = await get_particle_ids_for_entries(db_session, ["e1", "e2"])
        assert ids == {a.id, b.id}
        # Duplicate entry ids collapse; unknown entries contribute nothing.
        assert await get_particle_ids_for_entries(db_session, ["e3", "e3", "nope"]) == {c.id}
        assert await get_particle_ids_for_entries(db_session, []) == set()


class TestActiveParticleIdsForSnapshot:
    """``get_active_particle_ids_for_snapshot`` — what an entry's snapshot currently states."""

    @pytest.mark.asyncio
    async def test_only_active_beliefs_anchored_to_that_snapshot(self, db_session: Any) -> None:
        from sqlalchemy import update

        from particles.store.particle_store import get_active_particle_ids_for_snapshot

        def anchored(snapshot_id: str) -> Particle:
            ref = ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id="e1", snapshot_id=snapshot_id
            )
            return _particle().model_copy(update={"provenance": [ref]})

        current, older, retired = anchored("s2"), anchored("s1"), anchored("s2")
        for p in (current, older, retired):
            await insert_particle(db_session, p)
        await db_session.execute(
            update(ParticleRow)
            .where(ParticleRow.id == retired.id)
            .values(status=Status.RETRACTED.value)
        )

        assert await get_active_particle_ids_for_snapshot(db_session, "e1", "s2") == [current.id]
        assert await get_active_particle_ids_for_snapshot(db_session, "e1", "s1") == [older.id]
        assert await get_active_particle_ids_for_snapshot(db_session, "e2", "s2") == []


class TestGetActiveNarratives:
    """the NARRATIVE-only read the wiki exporter uses
    instead of paying a second full-store ACTIVE load."""

    @staticmethod
    def _p(content: str, *, particle_type: ParticleType, status: Status) -> Particle:
        return Particle(
            content=content,
            confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            asserted_by="test",
            particle_type=particle_type,
            status=status,
        )

    @pytest.mark.asyncio
    async def test_returns_only_active_narratives(self, db_session: Any) -> None:
        from particles.store.particle_store import get_active_narratives

        wanted = self._p("A hard day.", particle_type=ParticleType.NARRATIVE, status=Status.ACTIVE)
        retracted = self._p(
            "A retracted arc.", particle_type=ParticleType.NARRATIVE, status=Status.RETRACTED
        )
        claim = self._p("A plain claim.", particle_type=ParticleType.CLAIM, status=Status.ACTIVE)
        for p in (wanted, retracted, claim):
            await insert_particle(db_session, p)
        await db_session.commit()

        found = await get_active_narratives(db_session)
        assert [p.id for p in found] == [wanted.id]


class TestActiveEmbeddingLoader:
    """The semantic query's loader: its order and its subject-filtered plan."""

    @staticmethod
    def _p(confidence: float, subjects: list[str]) -> Particle:
        return _particle().model_copy(
            update={
                "id": str(uuid.uuid4()),
                "confidence": Confidence(
                    value=confidence, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                ),
                "subject_ids": subjects,
            }
        )

    @pytest.mark.asyncio
    async def test_rows_come_back_by_confidence_then_insertion(self, db_session: Any) -> None:
        from particles.store.particle_store import get_active_particles_with_embeddings

        wanted = [self._p(c, ["s"]) for c in (0.9, 0.4, 0.9, 0.7, 0.4, 0.9)]
        for p in wanted:
            await insert_particle(db_session, p, [1.0, 0.0])
        await db_session.commit()
        expected = [
            p.id for _, p in sorted(enumerate(wanted), key=lambda t: (t[1].confidence.value, t[0]))
        ]
        for subject in (None, "s"):
            rows = await get_active_particles_with_embeddings(db_session, subject_id=subject)
            assert [p.id for p, _ in rows] == expected

    @pytest.mark.asyncio
    async def test_a_subject_filter_starts_from_the_subjects_links(self, db_session: Any) -> None:
        from particles.store.particle_store import get_active_particles_with_embeddings
        from tests._query_plan import plans_of

        for i in range(20):
            await insert_particle(
                db_session, self._p(0.8, ["hub" if i % 2 else "rare"]), [1.0, 0.0]
            )
        await db_session.commit()
        ((_, plan),) = await plans_of(
            db_session,
            lambda: get_active_particles_with_embeddings(db_session, subject_id="rare"),
        )
        # The outer loop walks the subject's index entries; particles is only
        # looked up by id, never ranged over by status.
        assert plan[0].startswith("SEARCH particle_subjects USING")
        assert "(subject_id=?)" in plan[0]
        assert plan[1] == "SEARCH particles USING INDEX sqlite_autoindex_particles_1 (id=?)"
        assert not any("ix_particles_status_confidence" in d for d in plan)


class TestIdPrefixIsLiteral:
    """Security review 2026-10-25-2, R35: the ACTIVE-id prefix resolver keeps the
    single row its LIKE matched with no exact re-filter, so its text must be literal."""

    @pytest.mark.asyncio
    async def test_a_pin_resolves_only_to_an_id_it_literally_prefixes(
        self, db_session: Any
    ) -> None:
        pid = "abcd1234-0000-0000-0000-000000000000"
        await insert_particle(db_session, _particle().model_copy(update={"id": pid}))
        await db_session.flush()
        for pin in ("ab_d", "%1234", "abc%", "_"):
            assert await get_active_particle_by_id_or_prefix(db_session, pin) is None, pin
        found = await get_active_particle_by_id_or_prefix(db_session, "abcd12")
        assert found is not None and found.id == pid


class TestActiveWithEmbeddingsByIds:
    """The bounded re-read a belief write runs under the writer lock (security
    review 2026-10-31-2, AE5): the named rows only, filtered and ordered as the
    whole-set loader is."""

    @pytest.mark.asyncio
    async def test_returns_the_named_active_rows_in_the_loaders_order(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import (
            get_active_particles_with_embeddings,
            get_active_particles_with_embeddings_by_ids,
        )

        def _at(value: float, status: Status = Status.ACTIVE) -> Particle:
            return _particle().model_copy(
                update={
                    "id": str(uuid.uuid4()),
                    "confidence": Confidence(
                        value=value, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                    ),
                    "status": status,
                }
            )

        high, low, other = _at(0.9), _at(0.3), _at(0.5)
        retired = _at(0.7, Status.INCONSISTENCY)
        for p in (high, low, other, retired):
            await insert_particle(db_session, p, [1.0, 0.0])
        bare = _at(0.6)
        await insert_particle(db_session, bare, None)
        await db_session.flush()

        named = {high.id, low.id, retired.id, bare.id, "no-such-id"}
        got = await get_active_particles_with_embeddings_by_ids(db_session, named)
        whole = await get_active_particles_with_embeddings(db_session)

        assert [p.id for p, _ in got] == [p.id for p, _ in whole if p.id in named]
        assert [p.id for p, _ in got] == [low.id, high.id]
        assert await get_active_particles_with_embeddings_by_ids(db_session, []) == []


@pytest.mark.asyncio
async def test_a_record_naming_one_particle_twice_stores_one_edge_for_it(
    db_session: Any,
) -> None:
    """An INCONSISTENCY record whose candidate has no SOURCE ref names it as
    particle B and as the trigger; the record keeps both refs and one edge."""
    from sqlalchemy import select

    from particles.store.particle_store import ProvenanceEdgeRow, get_particle

    other = str(uuid.uuid4())
    record = _particle().model_copy(
        update={
            "status": Status.INCONSISTENCY,
            "provenance": [
                ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id="particle-a"),
                ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=other),
                ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=other),
            ],
        }
    )
    await insert_particle(db_session, record)
    await db_session.flush()
    edges = (
        await db_session.execute(
            select(ProvenanceEdgeRow.corpus_entry_id).where(
                ProvenanceEdgeRow.particle_id == record.id
            )
        )
    ).scalars()
    assert sorted(edges) == sorted(["particle-a", other])
    stored = await get_particle(db_session, record.id)
    assert stored is not None and len(stored.provenance) == 3


@pytest.mark.asyncio
async def test_active_particles_by_ids_keep_the_status_listing_order(db_session: Any) -> None:
    """The scoped read lists what get_particles_by_status lists, in its order, for those ids."""
    from sqlalchemy import update

    from particles.store.particle_store import get_active_particles_by_ids, get_particles_by_status

    made = []
    for i in range(6):
        p = _particle().model_copy(update={"id": f"p-{5 - i}", "content": f"claim {i}"})
        await insert_particle(db_session, p)
        made.append(p)
    await db_session.execute(
        update(ParticleRow).where(ParticleRow.id == "p-2").values(status=Status.RETRACTED.value)
    )
    await db_session.commit()

    wanted = ["p-0", "p-2", "p-3", "p-5", "p-missing", "p-3"]
    scoped = await get_active_particles_by_ids(db_session, wanted)
    listing = [p for p in await get_particles_by_status(db_session, Status.ACTIVE)]
    assert [p.id for p in scoped] == [p.id for p in listing if p.id in set(wanted)]
    assert [p.id for p in scoped] == ["p-5", "p-3", "p-0"]  # insertion (rowid) order
    assert await get_active_particles_by_ids(db_session, []) == []


@pytest.mark.asyncio
async def test_asserted_at_reads_the_named_claims_without_building_them(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The date map covers the ids asked for, by status when asked, and builds no model."""
    from sqlalchemy import update

    from particles.store.particle_store import get_asserted_at, get_particles_by_ids

    ids = [f"p-{i}" for i in range(4)]
    for i, pid in enumerate(ids):
        await insert_particle(
            db_session, _particle().model_copy(update={"id": pid, "content": f"claim {i}"})
        )
    await db_session.execute(
        update(ParticleRow).where(ParticleRow.id == "p-2").values(status=Status.RETRACTED.value)
    )
    await db_session.commit()
    expected = {
        pid: p.asserted_at for pid, p in (await get_particles_by_ids(db_session, ids)).items()
    }

    def refuse(self: ParticleRow) -> Particle:
        raise AssertionError("a date read built a particle model")

    monkeypatch.setattr(ParticleRow, "to_model", refuse)
    wanted = ["p-0", "p-2", "p-3", "p-missing", "p-3"]
    every = await get_asserted_at(db_session, wanted)
    assert every.keys() == {"p-0", "p-2", "p-3"}
    assert all(
        at.replace(tzinfo=None) == expected[pid].replace(tzinfo=None) for pid, at in every.items()
    )
    active = await get_asserted_at(db_session, wanted, active_only=True)
    assert active.keys() == {"p-0", "p-3"}
    assert await get_asserted_at(db_session, []) == {}


class TestResolveParticleId:
    """``resolve_particle_id``: a full id, an unambiguous prefix, or the ``p-`` form."""

    PID = "724db7b8-0000-4000-8000-000000000001"

    async def _seed(self, db_session: Any, *ids: str) -> None:
        for pid in ids:
            await insert_particle(db_session, _particle().model_copy(update={"id": pid}))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("form", [PID, PID[:8], f"p-{PID[:8]}", f"p:{PID[:12]}", f"p-{PID}"])
    async def test_resolves_to_the_full_id(self, db_session: Any, form: str) -> None:
        from particles.store.particle_store import resolve_particle_id

        await self._seed(db_session, self.PID)
        assert await resolve_particle_id(db_session, form) == self.PID

    @pytest.mark.asyncio
    async def test_unresolved_forms_come_back_unchanged(self, db_session: Any) -> None:
        from particles.store.particle_store import resolve_particle_id

        other = "724db7b8-0000-4000-8000-000000000002"
        await self._seed(db_session, self.PID, other)
        assert await resolve_particle_id(db_session, "724db7b8") == "724db7b8"  # ambiguous
        assert await resolve_particle_id(db_session, "ffffffff") == "ffffffff"  # no match
        assert await resolve_particle_id(db_session, "724db7b") == "724db7b"  # too short
        assert await resolve_particle_id(db_session, "724db7b_") == "724db7b_"  # literal _
        assert await resolve_particle_id(db_session, other) == other
