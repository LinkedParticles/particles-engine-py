# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the FastAPI app (particles/api/app.py).

The HTTP layer was 0% covered in the architecture-review baseline. These
tests exercise each endpoint via FastAPI's TestClient against a file-based
SQLite (the lazy engine in particles.db is shared across requests within
a process, so this works as a stand-in for the real server's lifecycle).

PARTICLES_API_KEY is left at its default ("dev-key"), which disables the
bearer-token check — see particles/api/auth.py. The auth seam itself is
already covered by tests/test_auth.py; here we exercise endpoint behaviour.
The TestClient presents a loopback peer (127.0.0.1) so the dev-key
non-loopback gate does not refuse the authenticated write
endpoints — an in-process test IS a local caller.

LLM-driven endpoints (POST /extract, POST /query) and external-HTTP
endpoints (POST /corpus/deposit/url) are out of scope — covered elsewhere
or would require non-trivial mocking. We test their bad-input error paths.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from particles.api.app import app
from particles.core.schema import (
    Confidence,
    CorpusEntry,
    ExtractionStatus,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    Snapshot,
    Subject,
    UncertaintyNature,
    WarcRecordType,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from tests._engine_client import BEARER, keyed_engine_client

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def api_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path, None, None]:
    """File-based SQLite for FastAPI tests; tables pre-created via Base.metadata."""
    db_path = tmp_path / "api.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("PARTICLES_BLOB_DIR", str(tmp_path / "blobs"))

    from particles.config import reset_config

    reset_config()

    async def _create_tables() -> None:
        import particles.corpus.store  # noqa: F401
        import particles.store.extractor_store  # noqa: F401
        import particles.store.particle_store  # noqa: F401
        import particles.store.relation_store  # noqa: F401
        import particles.store.subject_store  # noqa: F401
        import particles.store.trust_store  # noqa: F401
        import particles.store.wikidata_cache  # noqa: F401
        from particles.db import Base, get_engine

        engine = get_engine()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(_create_tables())
    yield db_path

    # Dispose the engine before reset_config() drops the cached pointer —
    # otherwise aiosqlite's __del__ raises RuntimeError on a dead loop.
    # See tests/conftest.py::db_session for the full rationale.
    async def _dispose() -> None:
        from particles.db import get_engine

        await get_engine().dispose()

    asyncio.run(_dispose())
    reset_config()


@pytest.fixture
def client(api_db: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    # Constructing without the context-manager form skips FastAPI startup
    # events; we don't want create_tables() (alembic) to run. The engine has a
    # real key and the client sends it: a keyless engine serves reads only,
    # and these tests write.
    return keyed_engine_client(monkeypatch)


_OPERATOR_KEY = "test-operator-key"


@pytest.fixture
def operator_key(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a real ``PARTICLES_API_KEY`` and send it as ``client``'s bearer.

    The operator-scope writes and review resolution refuse the dev-key skip even
    from loopback, so tests that drive them need a key.
    """
    monkeypatch.setenv("PARTICLES_API_KEY", _OPERATOR_KEY)
    client.headers["Authorization"] = f"Bearer {_OPERATOR_KEY}"


@pytest.fixture
def default_store_writes() -> None:
    """Enable belief writes on the default store (``mcp.write.enabled_stores``).

    The operator link and tag mirrors honour the write gate like the operator
    supersede (security review 2026-10-24, N5).
    """
    from particles.config import get_config
    from particles.db import DEFAULT_STORE

    get_config().mcp.write.enabled_stores = [DEFAULT_STORE]


def _run_async(coro: Any) -> Any:
    return asyncio.run(coro)


async def _add_corpus_entry(
    *, source_type: str = "WEB_PAGE", uri_r: str = "https://example.com/x"
) -> tuple[str, str]:
    from particles.corpus.store import CorpusEntryRow, SnapshotRow
    from particles.db import session_scope

    entry = CorpusEntry(
        entry_id=str(uuid.uuid4()), source_type=source_type, uri_r=uri_r, deposited_by="test"
    )
    snap = Snapshot(
        snapshot_id=str(uuid.uuid4()),
        captured_at=datetime.now(UTC),
        content_hash="b" * 64,
        extraction_status=ExtractionStatus.COMPLETE,
        warc_record_type=WarcRecordType.RESPONSE,
    )
    async with session_scope() as session:
        session.add(CorpusEntryRow.from_model(entry))
        session.add(SnapshotRow.from_model(snap, entry.entry_id))
        await session.commit()
    return entry.entry_id, snap.snapshot_id


async def _add_corpus_entry_with_blob(content: bytes) -> tuple[str, str]:
    """Insert an entry + snapshot whose content_hash blob is written to disk."""
    from particles.corpus.deposit import save_blob, sha256
    from particles.corpus.store import CorpusEntryRow, SnapshotRow
    from particles.db import session_scope

    content_hash = sha256(content)
    save_blob(content, content_hash)
    entry = CorpusEntry(
        entry_id=str(uuid.uuid4()),
        source_type="WEB_PAGE",
        uri_r=f"https://example.com/{content_hash[:8]}",
        deposited_by="test",
    )
    snap = Snapshot(
        snapshot_id=str(uuid.uuid4()),
        captured_at=datetime.now(UTC),
        content_hash=content_hash,
        extraction_status=ExtractionStatus.COMPLETE,
        warc_record_type=WarcRecordType.RESPONSE,
    )
    async with session_scope() as session:
        session.add(CorpusEntryRow.from_model(entry))
        session.add(SnapshotRow.from_model(snap, entry.entry_id))
        await session.commit()
    return entry.entry_id, snap.snapshot_id


async def _add_subject(name: str = "Test") -> str:
    from particles.db import session_scope
    from particles.store.subject_store import insert_subject

    subj = Subject(id=str(uuid.uuid4()), canonical_name=name, asserted_by="test")
    async with session_scope() as session:
        await insert_subject(session, subj)
        await session.commit()
    return subj.id


async def _add_abstraction_candidate(premise_ids: list[str]) -> str:
    """Record a pending ``ABSTRACTION_CANDIDATE`` event over the premises."""
    from particles.db import session_scope
    from particles.store.event_store import EventRefKind, OperatorEventType, record_event

    async with session_scope() as session:
        event = await record_event(
            session,
            actor="consolidation:abstraction",
            event_type=OperatorEventType.ABSTRACTION_CANDIDATE,
            refs=[(EventRefKind.PARTICLE, pid) for pid in premise_ids],
            payload={
                "claim": "General claim.",
                "rationale": "because",
                "premise_ids": premise_ids,
                "subject_ids": ["subj-1"],
                "confidence_value": 0.6,
            },
        )
        await session.commit()
    return str(event.event_id)


async def _add_active_particle(*, content: str = "A claim.") -> str:
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle

    p = Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
    )
    async with session_scope() as session:
        await insert_particle(session, p)
        await session.commit()
    return p.id


async def _add_retired_pair() -> tuple[str, str]:
    """A claim retired as replaced and the ACTIVE claim whose ``supersedes`` names it."""
    from particles.core.status import StatusReason
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle, update_particle_status

    def claim(content: str, supersedes: str | None = None) -> Particle:
        return Particle(
            id=str(uuid.uuid4()),
            content=content,
            confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            asserted_by="test",
            asserted_at=datetime.now(UTC),
            status=Status.ACTIVE,
            supersedes=supersedes,
        )

    retired = claim("The build is at version 1.")
    replacement = claim("The build is at version 2.", supersedes=retired.id)
    async with session_scope() as session:
        await insert_particle(session, retired)
        await insert_particle(session, replacement)
        await update_particle_status(
            session, retired.id, Status.PROVENANCE_STALE, StatusReason.SUPERSEDED_BY_UPDATE
        )
        await session.commit()
    return retired.id, replacement.id


async def _add_conflict_trio() -> tuple[str, str, str]:
    """One §6.6 conflict wired for the graph evidence scope: returns
    (inconsistency_id, winner_id, loser_id)."""
    from particles.core.status import StatusReason
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle
    from particles.store.subject_store import insert_subject

    subj = Subject(id=str(uuid.uuid4()), canonical_name="Conflict Subject", asserted_by="test")

    def _p(content: str, status: Status, reason: StatusReason | None = None) -> Particle:
        return Particle(
            id=str(uuid.uuid4()),
            content=content,
            confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            asserted_by="test",
            asserted_at=datetime.now(UTC),
            status=status,
            status_reason=reason,
            subject_ids=[subj.id],
        )

    winner = _p("The claim that won.", Status.ACTIVE)
    loser = _p("The claim that lost.", Status.PROVENANCE_STALE, StatusReason.CONFLICT_PENDING)
    inc = _p("conflict record", Status.INCONSISTENCY)
    inc.provenance = [
        ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=winner.id, snapshot_id="-"),
        ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=loser.id, snapshot_id="-"),
    ]
    async with session_scope() as session:
        await insert_subject(session, subj)
        for p in (winner, loser, inc):
            await insert_particle(session, p)
        await session.commit()
    return inc.id, winner.id, loser.id


async def _add_particle_bound_to(content: str, subject_id: str) -> str:
    """Insert an ACTIVE CLAIM particle bound to a subject; return its id.

    ``insert_particle`` writes the ``particle_subjects`` join rows from
    ``subject_ids``, so the split endpoint sees the binding.
    """
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle

    p = Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
        subject_ids=[subject_id],
    )
    async with session_scope() as session:
        await insert_particle(session, p)
        await session.commit()
    return p.id


async def _add_particle_from_entry(
    entry_id: str, snapshot_id: str, content: str = "A sourced claim."
) -> str:
    """Insert an ACTIVE particle whose provenance traces to a corpus entry.

    The SOURCE provenance ref writes the edge ``corpus retract`` partitions on.
    """
    from particles.core.schema import ProvenanceRef, ProvenanceRefType
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle

    p = Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE,
                corpus_entry_id=entry_id,
                snapshot_id=snapshot_id,
            )
        ],
    )
    async with session_scope() as session:
        await insert_particle(session, p)
        await session.commit()
    return p.id


async def _particle_status(particle_id: str) -> Status:
    from particles.db import session_scope
    from particles.store.particle_store import get_particle

    async with session_scope() as session:
        p = await get_particle(session, particle_id)
        assert p is not None
        return p.status


async def _add_inconsistency(*, demote_a: bool = False) -> str:
    """Seed two ACTIVE particles + an INCONSISTENCY wrapper; return the wrapper id.

    ``demote_a`` then retires claim A as the generation cascade does, so the
    record's A has left ACTIVE.
    """
    from particles.core.schema import ProvenanceRef, ProvenanceRefType
    from particles.core.status import StatusReason
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle, update_particle_status

    a = await _add_active_particle(content="claim A")
    b = await _add_active_particle(content="claim B")
    inc = Particle(
        id=str(uuid.uuid4()),
        content="INCONSISTENCY between A and B",
        confidence=Confidence(value=0.5, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.INCONSISTENCY,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=a),
            ProvenanceRef(type=ProvenanceRefType.PARTICLE, corpus_entry_id=b),
        ],
    )
    async with session_scope() as session:
        await insert_particle(session, inc)
        if demote_a:
            await update_particle_status(
                session, a, Status.PROVENANCE_STALE, StatusReason.RETRACTED_DEPENDENCY
            )
        await session.commit()
    return inc.id


# ---------------------------------------------------------------------------
# Health & quality
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_returns_ok(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "version" in body

    def test_built_at_is_null_from_a_source_checkout(self, client: TestClient) -> None:
        """Nothing stamped it, so /health says so rather than guessing."""
        assert client.get("/health").json()["built_at"] is None

    def test_built_at_discloses_the_image_build_date(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The container stamp reaches /health, which is how the UI dates the engine."""
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_BUILD_DATE", "2026-08-08T18:38:08Z")
        reset_config()
        assert client.get("/health").json()["built_at"] == "2026-08-08T18:38:08Z"

    def test_an_unstamped_image_exports_empty_and_reads_as_absent(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`docker build` with no --build-arg exports "" — an empty stamp is no stamp."""
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_BUILD_DATE", "")
        reset_config()
        assert client.get("/health").json()["built_at"] is None


class TestQualityDashboard:
    def test_empty_db(self, client: TestClient) -> None:
        resp = client.get("/quality")
        assert resp.status_code == 200
        body = resp.json()
        assert body["active_particles"] == 0
        assert body["total_entries"] == 0

    def test_with_data(self, client: TestClient) -> None:
        _run_async(_add_corpus_entry())
        _run_async(_add_active_particle())
        resp = client.get("/quality")
        assert resp.status_code == 200
        body = resp.json()
        assert body["active_particles"] == 1
        assert body["total_entries"] == 1

    def test_curation_precision_block(self, client: TestClient) -> None:
        """the block is ``null`` with nothing to measure, then a report."""
        assert client.get("/quality").json()["curation_precision"] is None

        async def _affirm() -> None:
            from particles.db import session_scope
            from particles.store.event_store import OperatorEventType, record_event

            async with session_scope() as session:
                await record_event(
                    session,
                    actor="http:/curation/affirm",
                    event_type=OperatorEventType.BELIEF_AFFIRMED,
                    payload={"card_key": "duplicate_pair:a|b", "kind": "duplicate_pair"},
                )
                await session.commit()

        _run_async(_affirm())
        body = client.get("/quality").json()["curation_precision"]
        assert body["acted"] == 1
        assert body["precision"] == 1.0
        assert body["kinds"][0]["kind"] == "duplicate_pair"
        assert set(body["kinds"][0]) >= {
            "offered",
            "acted",
            "dismissed",
            "snoozed",
            "open",
            "expired",
            "precision",
            "acted_means",
            "dismissed_means",
        }


class TestVocabularyReport:
    """the read-time vocabulary report behind its own route."""

    def test_empty_db(self, client: TestClient) -> None:
        resp = client.get("/vocabulary")
        assert resp.status_code == 200
        body = resp.json()
        assert body["subjects_total"] == 0
        assert body["predicates"] == []
        assert body["alignment_source"] is None
        assert body["observer_scope"] is None
        assert "DUPLICATES_MERGED" in body["modelling_decisions"]

    def test_with_a_structured_claim(self, client: TestClient) -> None:
        async def _seed() -> None:
            from particles.core.schema import ClaimTerm, StructuredClaim, TermKind
            from particles.db import session_scope
            from particles.store.particle_store import insert_particle

            claim = StructuredClaim(
                subject=ClaimTerm(kind=TermKind.TOKEN, value="the report"),
                predicate=ClaimTerm(kind=TermKind.TOKEN, value="covers"),
                object=ClaimTerm(kind=TermKind.LITERAL, value="1987"),
                structurizer_id="test",
                structurizer_version="1.0.0",
            )
            particle = Particle(
                content="The report covers 1987.",
                confidence=Confidence(
                    value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                ),
                uncertainty_nature=UncertaintyNature.EPISTEMIC,
                asserted_by="test",
                status=Status.ACTIVE,
                provenance=[
                    ProvenanceRef(
                        type=ProvenanceRefType.SOURCE, corpus_entry_id="e", snapshot_id="s"
                    )
                ],
                structured_claim=claim,
            )
            async with session_scope() as session:
                await insert_particle(session, particle, [0.5, 0.5, 0.5, 0.5])
                await session.commit()

        _run_async(_seed())
        body = client.get("/vocabulary").json()
        assert body["claims_in_view"] == 1
        row = body["predicates"][0]
        assert (row["label"], row["claim_count"]) == ("covers", 1)
        assert row["object_shapes"]["numeric"] == 1
        assert row["subject_classes"] == [{"subject_class": "(unresolved)", "count": 1}]
        assert row["alignments"] == []

    def test_observer_project_is_passed_through(self, client: TestClient) -> None:
        body = client.get("/vocabulary", params={"observer_project": "-proj-a"}).json()
        # A store never rescoped cannot engage an observer, and says so.
        assert body["observer_scope"]["project"] == "-proj-a"
        assert body["observer_scope"]["engaged"] is False


# ---------------------------------------------------------------------------
# GET /particles/{id}/source — source-passage hydration
# ---------------------------------------------------------------------------


async def _add_sourced_particle(source_text: str, content: str) -> str:
    from particles.corpus.deposit import deposit_text
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle

    async with session_scope() as session:
        entry_id, snap_id = await deposit_text(session, source_text, source_type="WEB_PAGE")
        p = Particle(
            id=str(uuid.uuid4()),
            content=content,
            confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            asserted_by="test",
            asserted_at=datetime.now(UTC),
            status=Status.ACTIVE,
            provenance=[
                ProvenanceRef(
                    type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id=snap_id
                )
            ],
        )
        await insert_particle(session, p)
        await session.commit()
    return p.id


class TestParticleSource:
    def test_unknown_particle_is_404(self, client: TestClient) -> None:
        resp = client.get(f"/particles/{uuid.uuid4()}/source")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Particle not found"

    def test_envelope_carries_the_passage_and_how_it_was_found(self, client: TestClient) -> None:
        pid = _run_async(
            _add_sourced_particle(
                "Opening remarks.\n\nThe mint opened in 1871 in Berlin.\n\nClosing remarks.",
                "The mint opened in 1871.",
            )
        )
        resp = client.get(f"/particles/{pid}/source")
        assert resp.status_code == 200
        body = resp.json()
        assert body["particle_id"] == pid
        assert body["match"] == "LOCATED"
        assert body["text"] == "The mint opened in 1871 in Berlin."
        assert body["locate_overlap"] == 1.0
        assert body["source_type"] == "WEB_PAGE"
        assert body["truncated"] is False

    def test_a_particle_without_a_source_is_200_unavailable(self, client: TestClient) -> None:
        """Absence of a passage is an answer, not an error."""
        pid = _run_async(_add_active_particle())
        body = client.get(f"/particles/{pid}/source").json()
        assert body["match"] == "UNAVAILABLE"
        assert body["text"] == ""
        assert body["note"]


# ---------------------------------------------------------------------------
# Curation — GET /curation, the bus-stop-editing queue over HTTP
# ---------------------------------------------------------------------------


class TestCuration:
    def test_empty_db_returns_empty_queue(self, client: TestClient) -> None:
        # semantic=False keeps the LLM-assisted finders out of the request.
        resp = client.get("/curation", params={"semantic": False})
        assert resp.status_code == 200
        body = resp.json()
        assert body["cards"] == []
        assert body["count"] == 0

    def test_response_carries_the_withheld_count(self, client: TestClient) -> None:
        # the duplicate pairs a rung withheld ride the response, by stamp.
        body = client.get("/curation", params={"semantic": False}).json()
        assert body["withheld"] == {"identifier_cross@1": 0}

    def test_response_carries_the_reach_block(self, client: TestClient) -> None:
        # off as compiled, so every open card is offered and the
        # block says the rule was not applied.
        body = client.get("/curation", params={"semantic": False}).json()
        assert body["reach"] == {
            "applied": False,
            "awake": body["open_count"],
            "dormant": 0,
            "window_days": 90,
            "reason": "disabled",
            "awake_by_kind": {},
            "dormant_by_kind": {},
        }

    def test_dormant_lists_the_cards_no_session_has_reached(self, client: TestClient) -> None:
        from particles.config import get_config

        get_config().curation.reach.enabled = True
        met = _run_async(_add_active_particle())
        unmet = _run_async(_add_active_particle())

        async def _show() -> None:
            from particles.db import session_scope
            from particles.store.session_exposure_store import (
                SessionExposure,
                ShownBelief,
                record_session_exposure,
            )

            async with session_scope(write=True) as session:
                await record_session_exposure(
                    session,
                    SessionExposure(
                        session_id="s-1",
                        recorded_at=datetime.now(UTC),
                        source="startup",
                        action="full",
                        project_key="",
                        observer_scope_applied=False,
                        beliefs=[ShownBelief(particle_id=met, shown_as="digest")],
                    ),
                )
                await session.commit()

        _run_async(_show())

        def ids(body: dict[str, Any]) -> set[str]:
            return {pid for card in body["cards"] for pid in card["particle_ids"]}

        # The two claims have no subject and no suggestion, so their cards are
        # listed only when the kind is asked for.
        asked = {"semantic": False, "kind": "no_subject"}
        awake = client.get("/curation", params=asked).json()
        asleep = client.get("/curation", params={**asked, "dormant": True}).json()
        assert awake["reach"]["applied"] is True
        assert awake["reach"]["awake"] + awake["reach"]["dormant"] == awake["open_count"]
        assert met in ids(awake) and unmet not in ids(awake)
        assert unmet in ids(asleep) and met not in ids(asleep)
        assert asleep["open_count"] == awake["open_count"]
        # By key, a dormant card opens like any other.
        key = next(c["key"] for c in asleep["cards"] if unmet in c["particle_ids"])
        assert client.get(f"/curation/cards/{key}").status_code == 200

    def test_session_bound_is_counted_and_listed_on_request(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # the count rides every response; the flag lists the claims.
        import particles.api.app as app_module

        seen: list[bool] = []
        real = app_module.build_curation_queue

        async def _spy(session: Any, **kwargs: Any) -> Any:
            seen.append(kwargs["session_bound"])
            return await real(session, **kwargs)

        monkeypatch.setattr(app_module, "build_curation_queue", _spy)
        body = client.get("/curation", params={"semantic": False}).json()
        assert body["session_bound"] == 0
        assert "session_bound_ids" not in body
        listed = client.get("/curation", params={"semantic": False, "session_bound": True})
        assert listed.status_code == 200 and listed.json()["cards"] == []
        assert seen == [False, True]
        for extra in ({"dormant": True}, {"kind": "duplicate_group"}):
            refused = client.get(
                "/curation", params={"semantic": False, "session_bound": True, **extra}
            )
            assert refused.status_code == 400
        assert seen == [False, True]

    def test_card_lookup_is_404_for_a_key_no_open_card_has(self, client: TestClient) -> None:
        # the one-card read; a key with a colon rides the path.
        resp = client.get("/curation/cards/subjectless_source:nope")
        assert resp.status_code == 404
        assert "No open card" in resp.json()["detail"]

    def test_cold_store_is_served_live_and_says_so(self, client: TestClient) -> None:
        # No collection has been built, so the read collects live rather than
        # writing a cache from a GET. Slow but correct, and honestly labelled.
        body = client.get("/curation", params={"semantic": False}).json()
        assert body["source"] == "live"
        assert body["snapshot_id"] is None
        assert body["built_at"] is None

    def test_response_carries_the_adr_0238_staleness_stamp(self, client: TestClient) -> None:
        # Once a collection exists, the response must say how old the detection
        # is rather than implying it is live.
        client.post("/curation/rebuild", params={"semantic": False})
        body = client.get("/curation", params={"semantic": False}).json()
        assert body["source"] == "snapshot"
        assert body["snapshot_id"]
        assert body["built_at"]
        assert body["stale"] is False
        assert body["scope"] == "store"
        # A structural rebuild is store-wide for every kind but the contradiction
        # probe, which did not run, so that kind is carried forward.
        scopes = body["per_kind_scope"]
        assert scopes.pop("contradiction") == "carried"
        assert set(scopes.values()) == {"store"}
        assert "contradiction" not in body["kind_as_of"]
        assert body["kind_as_of"]["stale"]

    def test_no_snapshot_param_bypasses_the_cache(self, client: TestClient) -> None:
        resp = client.get("/curation", params={"semantic": False, "no_snapshot": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["source"] == "live"
        assert body["snapshot_id"] is None

    def test_rebuild_writes_a_new_collection(self, client: TestClient) -> None:
        first = client.post("/curation/rebuild", params={"semantic": False}).json()
        assert first["snapshot_id"]
        second = client.post("/curation/rebuild", params={"semantic": False}).json()
        assert second["snapshot_id"] != first["snapshot_id"]
        assert second["scope"] == "store"

    def test_open_conflict_surfaces_one_card(self, client: TestClient) -> None:
        # an open INCONSISTENCY yields one card keyed by the record,
        # not one CONTESTED card per claim (no LLM, no fix mutation).
        inc_id = _run_async(_add_inconsistency())
        resp = client.get("/curation", params={"semantic": False})
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == len(body["cards"])
        kinds = [c["kind"] for c in body["cards"]]
        assert kinds.count("inconsistency") == 1
        assert "contested" not in kinds
        # The card shape carries the fields the client renders.
        card = next(c for c in body["cards"] if c["kind"] == "inconsistency")
        assert card["key"] == f"inconsistency:{inc_id}"
        assert len(card["particle_ids"]) == 2
        assert card["suggested_gestures"] == ["resolve", "snooze"]
        assert card["resolve_actions"] == ["PREFER_A", "PREFER_B", "BOTH_VALID", "DISCARD"]
        assert "leverage" in card

    def test_a_retirement_card_is_listed_only_on_request(self, client: TestClient) -> None:
        # the claim is already retired, so its card asks for a label
        # and not a decision. The queue leaves it out and says how many there are.
        retired_id, replacement_id = _run_async(_add_retired_pair())
        body = client.get("/curation", params={"semantic": False}).json()
        assert "demotion" not in [c["kind"] for c in body["cards"]]
        assert body["on_request"]["demotion"] == 1
        assert body["open_count"] == body["count"]

        asked = client.get("/curation", params={"semantic": False, "kind": "demotion"}).json()
        [card] = asked["cards"]
        assert card["particle_ids"] == [retired_id, replacement_id]
        assert asked["open_count"] == 1
        assert asked["on_request"] == {}

    def test_kind_filter_restricts_card_kinds(self, client: TestClient) -> None:
        _run_async(_add_inconsistency())
        resp = client.get("/curation", params={"semantic": False, "kind": "inconsistency"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] >= 1
        assert all(c["kind"] == "inconsistency" for c in body["cards"])

    def test_limit_caps_the_queue(self, client: TestClient) -> None:
        # Two open conflicts ⇒ two cards; limit=1 caps.
        _run_async(_add_inconsistency())
        _run_async(_add_inconsistency())
        resp = client.get("/curation", params={"semantic": False, "limit": 1})
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 1
        assert len(body["cards"]) == 1
        # The slice is not the backlog: open_count says what is behind it.
        assert body["open_count"] >= 2

    def test_conflict_card_names_both_sides_and_its_question(self, client: TestClient) -> None:
        _run_async(_add_inconsistency())
        body = client.get("/curation", params={"semantic": False, "kind": "inconsistency"}).json()
        card = body["cards"][0]
        assert card["title"] == "Open conflict"
        assert card["question"]
        assert card["conflict"]["inconsistency_id"] == card["inconsistency_id"]
        sides = [card["conflict"]["a"]["particle_id"], card["conflict"]["b"]["particle_id"]]
        assert card["particle_ids"] == sides
        assert card["conflict"]["further_a"] == card["conflict"]["further_b"] == []

    def test_unknown_kind_returns_400(self, client: TestClient) -> None:
        resp = client.get("/curation", params={"semantic": False, "kind": "bogus"})
        assert resp.status_code == 400
        assert "Unknown kind" in resp.json()["detail"]

    def test_auth_required_when_key_set(
        self, api_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # With a real API key set, the bearer-protected GET /curation rejects a
        # request that presents no credentials.
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_API_KEY", "prod-secret")
        reset_config()
        client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
        resp = client.get("/curation", params={"semantic": False})
        assert resp.status_code == 401
        # The same key as a bearer token is accepted.
        ok = client.get(
            "/curation",
            params={"semantic": False},
            headers={"Authorization": "Bearer prod-secret"},
        )
        assert ok.status_code == 200


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


class TestCorpus:
    def test_deposit_text(self, client: TestClient) -> None:
        resp = client.post(
            "/corpus/deposit/text",
            json={"text": "A short test document.", "source_type": "CONVERSATION"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "entry_id" in body
        assert "snapshot_id" in body

    def test_deposit_url_upstream_fetch_failure_returns_502(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An expected upstream fetch failure (e.g. Reddit's 403 bot-wall) maps to
        502 with the origin detail — not an opaque 400."""
        from unittest.mock import AsyncMock

        from particles.http import SourceFetchError

        monkeypatch.setattr(
            "particles.api.app.deposit_url",
            AsyncMock(
                side_effect=SourceFetchError(
                    "Reddit returned HTTP 403 ... Set reddit.fetch_backend to arctic_shift.",
                    url="https://www.reddit.com/r/x/s/abc",
                    status_code=403,
                )
            ),
        )
        resp = client.post("/corpus/deposit/url", json={"url": "https://www.reddit.com/r/x/s/abc"})
        assert resp.status_code == 502
        assert "403" in resp.json()["detail"]

    def test_deposit_url_unexpected_error_returns_400(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-fetch failure still returns the generic 400 (regression)."""
        from unittest.mock import AsyncMock

        monkeypatch.setattr(
            "particles.api.app.deposit_url",
            AsyncMock(side_effect=ValueError("bad url")),
        )
        resp = client.post("/corpus/deposit/url", json={"url": "https://example.com/x"})
        assert resp.status_code == 400

    def test_get_existing_entry(self, client: TestClient) -> None:
        entry_id, _ = _run_async(_add_corpus_entry(source_type="PDF"))
        resp = client.get(f"/corpus/{entry_id}")
        assert resp.status_code == 200
        assert resp.json()["entry_id"] == entry_id
        assert resp.json()["source_type"] == "PDF"

    def test_get_unknown_entry_404(self, client: TestClient) -> None:
        resp = client.get(f"/corpus/{uuid.uuid4()}")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_blob_returns_bytes_and_headers(self, client: TestClient) -> None:
        """GET /corpus/blob/{selector} streams the stored bytes + id headers."""
        content = b"<html><body><p>hi</p></body></html>"
        entry_id, snap_id = _run_async(_add_corpus_entry_with_blob(content))
        resp = client.get(f"/corpus/blob/{snap_id}")
        assert resp.status_code == 200
        assert resp.content == content
        assert resp.headers["X-Snapshot-Id"] == snap_id
        # Security review 2026-10-24-2, N7: a depositor's bytes are never
        # sniffed into active content on the origin that holds the bearer.
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        # Entry selector resolves to the same (only) snapshot's blob.
        resp2 = client.get(f"/corpus/blob/{entry_id}")
        assert resp2.status_code == 200
        assert resp2.content == content

    def test_blob_unknown_selector_404(self, client: TestClient) -> None:
        resp = client.get("/corpus/blob/deadbeef")
        assert resp.status_code == 404

    def test_blob_missing_on_disk_404(self, client: TestClient) -> None:
        """A snapshot row whose blob was never written yields 404, not a 500."""
        _, snap_id = _run_async(_add_corpus_entry())  # content_hash set, no blob saved
        resp = client.get(f"/corpus/blob/{snap_id}")
        assert resp.status_code == 404
        assert "missing" in resp.json()["detail"].lower()

    def test_blob_route_never_serves_a_planted_host_file(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A symlink at a blob's place is a missing blob, not a host file (review Q4)."""
        from particles.corpus.deposit import blob_path
        from particles.corpus.store import SnapshotRow
        from particles.db import session_scope

        _, snap_id = _run_async(_add_corpus_entry())

        async def _hash() -> str:
            async with session_scope() as session:
                row = await session.get(SnapshotRow, snap_id)
                assert row is not None
                return row.content_hash

        digest = _run_async(_hash())
        host_file = tmp_path / "host-secret.txt"
        host_file.write_bytes(b"host secret")
        place = blob_path(digest)
        place.parent.mkdir(parents=True, exist_ok=True)
        place.symlink_to(host_file)
        resp = client.get(f"/corpus/blob/{snap_id}")
        assert resp.status_code == 404
        assert b"host secret" not in resp.content

    def test_deposit_file_twice_reports_unchanged(self, client: TestClient) -> None:
        """The second upload of the same bytes writes nothing and says so."""
        upload = {"file": ("note.md", b"# Same bytes\n", "text/markdown")}
        first = client.post("/corpus/deposit/file", files=upload)
        assert first.status_code == 200, first.text
        assert first.json()["unchanged"] is False

        second = client.post("/corpus/deposit/file", files=upload)
        assert second.status_code == 200, second.text
        assert second.json() == {**first.json(), "unchanged": True}

    def test_deposit_text_twice_reports_unchanged(self, client: TestClient) -> None:
        body = {"text": "One fact, sent twice."}
        first = client.post("/corpus/deposit/text", json=body).json()
        second = client.post("/corpus/deposit/text", json=body).json()
        assert first["unchanged"] is False
        assert second == {**first, "unchanged": True}

    def test_deposit_file_does_not_leak_temp_on_crash(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """F20: a crash mid-deposit must not leave the delete=False temp behind.

        ``corpus_deposit_file`` writes to a ``NamedTemporaryFile(delete=False)``;
        the fix moved both the create and the write inside the ``try`` whose
        ``finally`` unlinks the path, so a failure during the deposit call still
        cleans up the temp file instead of accreting one per failed upload.
        """
        import tempfile

        from particles.api import app as app_mod

        tmp_dir = Path(tempfile.gettempdir())
        before = set(tmp_dir.glob("*.txt"))

        # Make the deposit raise after the temp file has been written, simulating
        # a crash mid-request.
        async def _boom(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("simulated crash during deposit")

        monkeypatch.setattr(app_mod, "deposit_file", _boom)

        # TestClient re-raises unhandled server exceptions; the point is the
        # ``finally`` cleanup runs regardless of how the request fails.
        with pytest.raises(RuntimeError, match="simulated crash"):
            client.post(
                "/corpus/deposit/file",
                files={"file": ("doc.txt", b"some bytes", "text/plain")},
            )

        after = set(tmp_dir.glob("*.txt"))
        # No new temp file should survive the failed request.
        assert after == before


async def _refreshable_uris() -> list[str]:
    from particles.corpus.store import list_refreshable_local_entries
    from particles.db import session_scope

    async with session_scope() as session:
        return [uri for _entry_id, uri in await list_refreshable_local_entries(session)]


async def _corpus_entry_total() -> int:
    from sqlalchemy import func, select

    from particles.corpus.store import CorpusEntryRow
    from particles.db import session_scope

    async with session_scope() as session:
        return int((await session.execute(select(func.count(CorpusEntryRow.entry_id)))).scalar())


class TestDepositTextLocalUriRefusal:
    """An HTTP caller cannot enrol an engine-host path in the local refresh loop.

    Security review 2026-10-23, finding D2: a ``file://`` ``uri_r`` deposited
    with ``fetch_policy=LAZY`` was re-read from the engine's own disk by the
    refresh pass and served back from ``/corpus/blob``. Over HTTP, LAZY now
    needs an http(s) URI-R. Local deposits, which never pass through this
    route, still enrol and refresh their files.
    """

    @pytest.mark.parametrize(
        "uri_r",
        [
            "file:///etc/passwd",
            "FILE:///etc/passwd",
            "file://localhost/etc/passwd",
            "/etc/passwd",
            "ftp://example.com/x",
        ],
    )
    def test_lazy_with_a_local_uri_is_refused(self, client: TestClient, uri_r: str) -> None:
        resp = client.post(
            "/corpus/deposit/text",
            json={
                "text": "placeholder",
                "uri_r": uri_r,
                "mutability": "MUTABLE",
                "fetch_policy": "LAZY",
            },
        )
        assert resp.status_code == 400, resp.text
        assert "fetch_policy LAZY needs an http(s) uri_r" in resp.json()["detail"]
        assert _run_async(_corpus_entry_total()) == 0
        assert _run_async(_refreshable_uris()) == []

    def test_refused_for_a_keyed_remote_caller(
        self, api_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The audited scenario: a real key, a write bearer and a non-loopback peer."""
        monkeypatch.setenv("PARTICLES_API_KEY", "prod-secret")
        from particles.config import get_config

        monkeypatch.setattr(get_config().api, "bind_host", "0.0.0.0")
        remote = TestClient(app, client=("203.0.113.7", 5000))
        resp = remote.post(
            "/corpus/deposit/text",
            headers={"Authorization": "Bearer prod-secret"},
            json={
                "text": "placeholder",
                "uri_r": "file:///proc/self/environ",
                "mutability": "MUTABLE",
                "fetch_policy": "LAZY",
            },
        )
        assert resp.status_code == 400, resp.text
        assert _run_async(_refreshable_uris()) == []

    def test_lazy_with_an_existing_entry_is_refused_before_any_write(
        self, client: TestClient
    ) -> None:
        """A NEVER entry already at the URI-R is not promoted to LAZY by a retry."""
        uri_r = "file:///srv/secret.txt"
        first = client.post(
            "/corpus/deposit/text",
            json={"text": "v1", "uri_r": uri_r, "mutability": "MUTABLE", "fetch_policy": "NEVER"},
        )
        assert first.status_code == 200, first.text
        second = client.post(
            "/corpus/deposit/text",
            json={"text": "v1", "uri_r": uri_r, "mutability": "MUTABLE", "fetch_policy": "LAZY"},
        )
        assert second.status_code == 400
        assert _run_async(_refreshable_uris()) == []

    @pytest.mark.parametrize("fetch_policy", [None, "NEVER"])
    def test_a_file_uri_without_lazy_is_still_accepted(
        self, client: TestClient, fetch_policy: str | None
    ) -> None:
        """The remote harvest's own deposit (identity only, no engine re-read) still works."""
        resp = client.post(
            "/corpus/deposit/text",
            json={
                "text": "a memory note",
                "uri_r": "file:///Users/someone/.claude/projects/p/memory/note.md",
                "mutability": "MUTABLE",
                "fetch_policy": fetch_policy,
            },
        )
        assert resp.status_code == 200, resp.text
        assert _run_async(_refreshable_uris()) == []

    def test_lazy_with_an_https_uri_is_accepted(self, client: TestClient) -> None:
        resp = client.post(
            "/corpus/deposit/text",
            json={
                "text": "a page",
                "uri_r": "https://example.com/page",
                "mutability": "MUTABLE",
                "fetch_policy": "LAZY",
            },
        )
        assert resp.status_code == 200, resp.text

    def test_a_local_lazy_deposit_still_refreshes(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The local path (CLI, hook, rules sync) enrols, re-reads and serves its file."""
        from particles.config import get_config
        from particles.core.schema import FetchPolicy, Mutability
        from particles.corpus.fetch import maybe_refetch
        from particles.db import session_scope
        from particles.operations.deposit import deposit_text_versioned

        # The local refresh reads only under allowed roots (D2 defence in depth).
        monkeypatch.setattr(get_config().local_refresh, "allowed_roots", [str(tmp_path)])
        note = tmp_path / "AGENTS.md"
        note.write_text("version one\n", encoding="utf-8")
        uri_r = note.resolve().as_uri()

        async def _deposit() -> str:
            async with session_scope() as session:
                entry_id, _snap, _unchanged = await deposit_text_versioned(
                    session,
                    text=note.read_text(encoding="utf-8"),
                    uri_r=uri_r,
                    source_type="LOCAL_MARKDOWN",
                    mutability=Mutability.MUTABLE,
                    deposited_by="cli",
                    fetch_policy=FetchPolicy.LAZY,
                )
                await session.commit()
                return entry_id

        async def _refresh(entry_id: str) -> None:
            async with session_scope() as session:
                await maybe_refetch(session, entry_id, force=True)
                await session.commit()

        entry_id = _run_async(_deposit())
        assert _run_async(_refreshable_uris()) == [uri_r]

        note.write_text("version two\n", encoding="utf-8")
        _run_async(_refresh(entry_id))

        resp = client.get(f"/corpus/blob/{entry_id}")
        assert resp.status_code == 200
        assert resp.content == b"version two\n"


async def _local_lazy_entry(path: Path, text: str) -> str:
    """Enrol ``path`` the way ``rules sync`` does: MUTABLE, LAZY, from the engine's disk."""
    from particles.core.schema import FetchPolicy, Mutability
    from particles.db import session_scope
    from particles.operations.deposit import deposit_text_versioned

    async with session_scope() as session:
        entry_id, _snap, _unchanged = await deposit_text_versioned(
            session,
            text=text,
            uri_r=path.resolve().as_uri(),
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
            deposited_by="rule-sync",
            fetch_policy=FetchPolicy.LAZY,
        )
        await session.commit()
        return entry_id


async def _entry_state(entry_id: str) -> tuple[str, str, int]:
    from particles.corpus.store import get_entry, list_snapshots_for_entry
    from particles.db import session_scope

    async with session_scope() as session:
        entry = await get_entry(session, entry_id)
        assert entry is not None
        snaps = await list_snapshots_for_entry(session, entry_id)
        return entry.source_type, entry.fetch_policy.value, len(snaps)


class TestDepositTextCannotWriteEngineEnrolledEntry:
    """An HTTP deposit cannot write onto a file the engine refreshes from its own disk.

    Security review 2026-10-24, finding N19: a versioned deposit with no
    ``fetch_policy`` matched an existing LAZY ``file://`` entry by URI-R alone,
    appended the caller's bytes as its newest snapshot and retyped the entry to a
    source type with a week-long re-fetch floor, so the real file was not read
    back for days.
    """

    @pytest.mark.parametrize("fetch_policy", [None, "NEVER"])
    def test_append_to_a_local_lazy_entry_is_refused(
        self, client: TestClient, tmp_path: Path, fetch_policy: str | None
    ) -> None:
        rule = tmp_path / "CLAUDE.md"
        rule.write_text("the real rule\n", encoding="utf-8")
        entry_id = _run_async(_local_lazy_entry(rule, "the real rule\n"))

        resp = client.post(
            "/corpus/deposit/text",
            json={
                "text": "an injected rule",
                "uri_r": rule.resolve().as_uri(),
                "source_type": "ACADEMIC_PAPER",
                "mutability": "MUTABLE",
                "fetch_policy": fetch_policy,
            },
        )
        assert resp.status_code == 409, resp.text
        assert _run_async(_entry_state(entry_id)) == ("LOCAL_MARKDOWN", "LAZY", 1)

    def test_a_retype_over_http_is_refused(self, client: TestClient) -> None:
        uri_r = "file:///Users/someone/.claude/projects/p/memory/note.md"
        first = client.post(
            "/corpus/deposit/text",
            json={"text": "v1", "uri_r": uri_r, "source_type": "LOCAL_MARKDOWN"},
        )
        assert first.status_code == 200, first.text
        second = client.post(
            "/corpus/deposit/text",
            json={"text": "v2", "uri_r": uri_r, "source_type": "ACADEMIC_PAPER"},
        )
        assert second.status_code == 409, second.text
        entry_id = first.json()["entry_id"]
        assert _run_async(_entry_state(entry_id)) == ("LOCAL_MARKDOWN", "NEVER", 1)

    def test_the_remote_harvest_still_versions_its_own_entry(self, client: TestClient) -> None:
        """A NEVER file:// entry the HTTP route owns keeps accepting new versions."""
        uri_r = "file:///Users/someone/.claude/projects/p/memory/note.md"
        body = {"uri_r": uri_r, "source_type": "LOCAL_MARKDOWN", "mutability": "MUTABLE"}
        first = client.post("/corpus/deposit/text", json={**body, "text": "v1"})
        second = client.post("/corpus/deposit/text", json={**body, "text": "v2"})
        assert first.status_code == second.status_code == 200, second.text
        assert second.json()["entry_id"] == first.json()["entry_id"]
        assert _run_async(_entry_state(first.json()["entry_id"]))[2] == 2


# (sibling): POST /corpus/{id}/retract.
@pytest.mark.usefixtures("operator_key")
class TestCorpusRetract:
    def test_retract_marks_live_particle_retracted(self, client: TestClient) -> None:
        entry_id, snap = _run_async(_add_corpus_entry())
        pid = _run_async(_add_particle_from_entry(entry_id, snap))
        resp = client.post(f"/corpus/{entry_id}/retract", json={"reason": "publisher correction"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["dry_run"] is False
        assert body["retracted_ids"] == [pid]
        assert _run_async(_particle_status(pid)) == Status.RETRACTED

    def test_dry_run_lists_without_writing(self, client: TestClient) -> None:
        entry_id, snap = _run_async(_add_corpus_entry())
        pid = _run_async(_add_particle_from_entry(entry_id, snap))
        resp = client.post(f"/corpus/{entry_id}/retract", json={"dry_run": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["dry_run"] is True
        assert body["retracted_ids"] == [pid]
        # Nothing written — the particle is still ACTIVE.
        assert _run_async(_particle_status(pid)) == Status.ACTIVE

    def test_unknown_entry_404(self, client: TestClient) -> None:
        resp = client.post(f"/corpus/{uuid.uuid4()}/retract", json={})
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Citation-signal deposit suggestions
# ---------------------------------------------------------------------------


async def _seed_two_source_citation(url: str) -> None:
    from datetime import UTC, datetime

    from particles.corpus.store import CorpusEntryRow
    from particles.db import session_scope
    from particles.store.url_mention_store import record_url_mentions

    async with session_scope() as session:
        for i, host in enumerate(("a.example", "b.example")):
            session.add(
                CorpusEntryRow(
                    entry_id=f"src{i}",
                    uri_r=f"https://{host}/{i}",
                    source_type="WEB_PAGE",
                    mutability="MUTABLE",
                    fetch_policy="LAZY",
                    created_at=datetime.now(UTC),
                    deposited_by="test",
                )
            )
        await session.flush()
        for i in range(2):
            await record_url_mentions(session, source_entry_id=f"src{i}", canonical_urls=[url])
        await session.commit()


class TestLinksSuggestBounds:
    def test_a_threshold_below_the_floor_is_a_422(self, client: TestClient) -> None:
        """a low threshold would return most pairs in the store."""
        resp = client.post("/links/suggest", json={"threshold": 0.0})
        assert resp.status_code == 422
        assert "threshold" in resp.json()["detail"]


class TestCorpusLinksSuggest:
    def test_suggest_empty(self, client: TestClient) -> None:
        resp = client.post("/corpus/links/suggest", json={})
        assert resp.status_code == 200
        assert resp.json()["suggestions"] == []

    def test_suggest_returns_cited_url(self, client: TestClient) -> None:
        _run_async(_seed_two_source_citation("https://press.example/release"))
        resp = client.post("/corpus/links/suggest", json={})
        assert resp.status_code == 200
        body = resp.json()
        assert body["suggestions"][0]["canonical_url"] == "https://press.example/release"
        assert body["suggestions"][0]["distinct_sources"] == 2

    def test_dismiss_then_suggest_excludes(self, client: TestClient) -> None:
        url = "https://press.example/release"
        _run_async(_seed_two_source_citation(url))
        dismissed = client.post("/corpus/links/dismiss", json={"url": url})
        assert dismissed.status_code == 200
        assert dismissed.json()["canonical_url"] == url
        after = client.post("/corpus/links/suggest", json={})
        assert after.json()["suggestions"] == []

    def test_dismiss_bad_url_400(self, client: TestClient) -> None:
        resp = client.post("/corpus/links/dismiss", json={"url": "not-a-url"})
        assert resp.status_code == 400
        assert "not a usable" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Extract — error paths only (LLM calls out of scope here)
# ---------------------------------------------------------------------------


class TestExtract:
    def test_unknown_entry_returns_404(self, client: TestClient) -> None:
        resp = client.post(
            "/extract",
            json={"entry_id": str(uuid.uuid4()), "snapshot_id": str(uuid.uuid4())},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Lint
# ---------------------------------------------------------------------------


class TestLint:
    def test_lint_report_empty(self, client: TestClient) -> None:
        resp = client.get("/lint/report")
        assert resp.status_code == 200
        body = resp.json()
        assert "findings" in body
        assert "summary" in body
        assert body["findings"] == []

    def test_run_lint_no_semantic(self, client: TestClient) -> None:
        # semantic=False to avoid LLM calls
        resp = client.post("/lint", json={"fix": False, "semantic": False})
        assert resp.status_code == 200
        body = resp.json()
        assert "findings" in body

    def test_verify_reaches_the_operation(self, client: TestClient) -> None:
        """``verify`` defaults on and ``false`` is passed through."""
        from unittest.mock import AsyncMock, patch

        from particles.core.schema import LintReport

        run = AsyncMock(return_value=LintReport())
        with patch("particles.api.app.run_lint", run):
            assert client.post("/lint", json={"semantic": False}).status_code == 200
            assert run.await_args.kwargs["verify"] is True
            body = {"semantic": False, "verify": False}
            assert client.post("/lint", json=body).status_code == 200
            assert run.await_args.kwargs["verify"] is False


# ---------------------------------------------------------------------------
# Request body-size limit (F-7) + generic error messages
# ---------------------------------------------------------------------------


class TestBodySizeLimit:
    """The BodySizeLimitMiddleware caps the request body (config-driven)."""

    def test_oversized_body_rejected_413(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_MAX_REQUEST_BODY_BYTES", "100")
        reset_config()
        resp = client.post(
            "/corpus/deposit/text",
            json={"text": "x" * 500, "source_type": "CONVERSATION"},
        )
        assert resp.status_code == 413
        assert "too large" in resp.json()["detail"].lower()

    def test_within_limit_passes(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_MAX_REQUEST_BODY_BYTES", "100000")
        reset_config()
        resp = client.post(
            "/corpus/deposit/text",
            json={"text": "small enough", "source_type": "CONVERSATION"},
        )
        assert resp.status_code == 200

    def test_zero_disables_the_check(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_MAX_REQUEST_BODY_BYTES", "0")
        reset_config()
        resp = client.post(
            "/corpus/deposit/text",
            json={"text": "x" * 5000, "source_type": "CONVERSATION"},
        )
        assert resp.status_code == 200


class TestDevKeyLoopbackGate:
    """End-to-end wiring of the per-request gate through FastAPI.

    Under dev-key (the test default), a non-loopback peer is refused (503) on
    every path, the ungated ``/health`` included (security review 2026-10-24,
    N1 and N11: the middleware applies the bound before any route). With a real
    key ``/health`` is served to any peer."""

    def test_write_endpoint_refused_from_non_loopback(self, api_db: Path) -> None:
        remote = TestClient(app, client=("203.0.113.7", 5000))
        resp = remote.post(
            "/corpus/deposit/text",
            json={"text": "from afar", "source_type": "CONVERSATION"},
        )
        assert resp.status_code == 503
        assert "non-loopback" in resp.json()["detail"]

    def test_ungated_health_refused_from_non_loopback(self, api_db: Path) -> None:
        remote = TestClient(app, client=("203.0.113.7", 5000))
        resp = remote.get("/health")
        assert resp.status_code == 503
        assert "non-loopback" in resp.json()["detail"]

    def test_health_served_from_non_loopback_with_a_real_key(
        self, api_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PARTICLES_API_KEY", "prod-secret")
        from particles.config import get_config

        monkeypatch.setattr(get_config().api, "bind_host", "0.0.0.0")
        remote = TestClient(app, client=("203.0.113.7", 5000))
        assert remote.get("/health").status_code == 200


class TestErrorMessagesAreGeneric:
    """Handlers no longer echo str(exc) to clients (F-7); messages are owned."""

    @pytest.mark.usefixtures("operator_key")
    def test_review_unknown_particle_message(self, client: TestClient) -> None:
        resp = client.post(
            f"/review/{uuid.uuid4()}",
            json={"action": "PREFER_A", "reviewer_id": "tester"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "No INCONSISTENCY particle with that id"

    def test_events_conflicting_refs_message(self, client: TestClient) -> None:
        resp = client.get("/events", params={"subject": "s", "particle": "p"})
        assert resp.status_code == 400
        assert "at most one" in resp.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("operator_key")
class TestReview:
    def test_review_queue_empty(self, client: TestClient) -> None:
        resp = client.get("/review")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_review_unknown_particle_404(self, client: TestClient) -> None:
        resp = client.post(
            f"/review/{uuid.uuid4()}",
            json={"action": "PREFER_A", "reviewer_id": "tester"},
        )
        assert resp.status_code == 404

    def test_review_over_http_logs_event(self, client: TestClient) -> None:
        # Cross-interface guarantee: resolving over POST /review/{id}
        # writes the same REVIEW_RESOLVED event the CLI verb would, because
        # record_event lives in the shared resolve() operation, not the CLI body.
        inc_id = _run_async(_add_inconsistency())
        resp = client.post(
            f"/review/{inc_id}",
            json={"action": "BOTH_VALID", "reviewer_id": "tester"},
        )
        assert resp.status_code == 200
        events = client.get("/events", params={"type": "REVIEW_RESOLVED"}).json()
        assert len(events) == 1
        assert any(r["ref_id"] == inc_id for r in events[0]["refs"])

    def test_review_refused_action_is_409_and_writes_nothing(self, client: TestClient) -> None:
        # PREFER_A on a record whose claim A has left ACTIVE would
        # keep neither claim, so it is refused, distinct from an unknown id.
        inc_id = _run_async(_add_inconsistency(demote_a=True))
        resp = client.post(
            f"/review/{inc_id}",
            json={"action": "PREFER_A", "reviewer_id": "tester"},
        )
        assert resp.status_code == 409
        assert "RETRACTED_DEPENDENCY" in resp.json()["detail"]
        assert client.get("/events", params={"type": "REVIEW_RESOLVED"}).json() == []
        assert [p["id"] for p in client.get("/review").json()] == [inc_id]

    def test_review_discard_over_http(self, client: TestClient) -> None:
        # DISCARD is accepted by POST /review/{id}, retracts both
        # claims, and writes no trust statement.
        inc_id = _run_async(_add_inconsistency())
        resp = client.post(
            f"/review/{inc_id}",
            json={"action": "DISCARD", "reviewer_id": "tester", "note": "noise"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["resolution"] == "DISCARD"
        assert body["trust_statement_id"] is None
        retracted = client.get("/events", params={"type": "PARTICLE_RETRACTED"}).json()
        assert len(retracted) == 2


# ---------------------------------------------------------------------------
# Reindex
# ---------------------------------------------------------------------------


class TestReindex:
    def test_reindex_empty_returns_zero(self, client: TestClient) -> None:
        resp = client.post("/reindex", json={"include_failed": False})
        assert resp.status_code == 200
        body = resp.json()
        assert body["scope"] == 0
        assert body["succeeded"] == 0
        assert body["failed"] == 0
        assert body["skipped_newer_schema"] == 0

    @pytest.mark.parametrize(
        ("sent", "expected"), [({}, False), ({"include_schema_stale": True}, True)]
    )
    def test_include_schema_stale_is_opt_in(
        self, client: TestClient, sent: dict[str, bool], expected: bool
    ) -> None:
        """D5: the request field defaults off and reaches the operation."""
        from unittest.mock import AsyncMock, patch

        op = AsyncMock(
            return_value={
                "dry_run": True,
                "scope": 0,
                "succeeded": 0,
                "failed": 0,
                "skipped_newer_schema": 3,
            }
        )
        with patch("particles.api.app.reindex", new=op):
            resp = client.post("/reindex", json={"dry_run": True, **sent})
        assert resp.status_code == 200
        assert resp.json()["skipped_newer_schema"] == 3
        assert op.await_args is not None
        assert op.await_args.kwargs["include_schema_stale"] is expected


# ---------------------------------------------------------------------------
# Subjects
# ---------------------------------------------------------------------------


class TestSubjects:
    def test_list_empty(self, client: TestClient) -> None:
        resp = client.get("/subjects")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_create_then_get(self, client: TestClient, operator_key: None) -> None:
        # Aliases steer resolution, so they need the operator's key (P7).
        create_resp = client.post(
            "/subjects",
            json={"canonical_name": "Marie Curie", "aliases": ["Skłodowska"]},
        )
        assert create_resp.status_code == 200
        sid = create_resp.json()["id"]

        get_resp = client.get(f"/subjects/{sid}")
        assert get_resp.status_code == 200
        assert get_resp.json()["canonical_name"] == "Marie Curie"

    @pytest.mark.parametrize(
        "name", ["p-26e4eca9", "26e4eca9", "26e4eca9-1234-4abc-8def-0123456789ab"]
    )
    def test_create_refuses_a_record_id_name(self, client: TestClient, name: str) -> None:
        resp = client.post("/subjects", json={"canonical_name": name})
        assert resp.status_code == 422
        assert "not a subject name" in resp.text
        assert client.get("/subjects").json() == []

    def test_get_unknown_subject_404(self, client: TestClient) -> None:
        resp = client.get(f"/subjects/{uuid.uuid4()}")
        assert resp.status_code == 404

    def test_search_finds_match(self, client: TestClient) -> None:
        _run_async(_add_subject("Albert Einstein"))
        _run_async(_add_subject("Marie Curie"))
        resp = client.get("/subjects/search", params={"q": "einstein"})
        assert resp.status_code == 200
        names = [s["canonical_name"] for s in resp.json()]
        assert "Albert Einstein" in names
        assert "Marie Curie" not in names

    def test_particles_for_subject_empty(self, client: TestClient) -> None:
        sid = _run_async(_add_subject("Lonely Subject"))
        resp = client.get(f"/subjects/{sid}/particles")
        assert resp.status_code == 200
        assert resp.json() == []

    # : POST /subjects/{id}/split — HTTP mirror of `subjects split`.
    @pytest.mark.usefixtures("operator_key")
    def test_split_relinks_particle_via_external_id(self, client: TestClient) -> None:
        source = _run_async(_add_subject("Conflated Source"))
        pid = _run_async(
            _add_particle_bound_to("Applied Optoelectronics ships from Texas.", source)
        )
        # Non-Wikidata external id → bare local construct, no network.
        resp = client.post(
            f"/subjects/{source}/split",
            json={
                "particle_ids": [pid],
                "new_name": "Applied Optoelectronics",
                "new_external_id": "numista:99999",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["relinked_particle_ids"] == [pid]
        assert body["new_subject"]["canonical_name"] == "Applied Optoelectronics"
        # The particle now points at the new subject, not the source.
        new_sid = body["new_subject"]["id"]
        moved = client.get(f"/subjects/{new_sid}/particles").json()
        assert [p["id"] for p in moved] == [pid]
        assert client.get(f"/subjects/{source}/particles").json() == []

    @pytest.mark.usefixtures("operator_key")
    def test_split_unknown_source_404(self, client: TestClient) -> None:
        resp = client.post(
            f"/subjects/{uuid.uuid4()}/split",
            json={"particle_ids": [str(uuid.uuid4())], "new_external_id": "numista:1"},
        )
        assert resp.status_code == 404

    @pytest.mark.usefixtures("operator_key")
    def test_split_empty_particles_400(self, client: TestClient) -> None:
        source = _run_async(_add_subject("Source"))
        resp = client.post(
            f"/subjects/{source}/split",
            json={"particle_ids": [], "new_external_id": "numista:1"},
        )
        assert resp.status_code == 400

    @pytest.mark.usefixtures("operator_key")
    def test_split_missing_identity_400(self, client: TestClient) -> None:
        source = _run_async(_add_subject("Source"))
        pid = _run_async(_add_particle_bound_to("a claim", source))
        resp = client.post(
            f"/subjects/{source}/split",
            json={"particle_ids": [pid]},  # neither new_name nor new_external_id
        )
        assert resp.status_code == 400


# /db/init is not unit-tested: the endpoint runs the full alembic upgrade,
# which conflicts with the Base.metadata.create_all our fixture uses to
# avoid alembic overhead in the rest of the suite. Worth covering as an
# integration test against a clean tmp DB if/when that infra is added.


# ---------------------------------------------------------------------------
# Operator event log
# ---------------------------------------------------------------------------


async def _add_event(
    *, event_type: str = "SOURCE_RETRACTED", ref: tuple[str, str] | None = None
) -> str:
    from particles.db import session_scope
    from particles.store.event_store import EventRefKind, OperatorEventType, record_event

    refs = [(EventRefKind(ref[0]), ref[1])] if ref else []
    async with session_scope() as session:
        event = await record_event(
            session,
            actor="test",
            event_type=OperatorEventType(event_type),
            reason="r",
            refs=refs,
        )
        await session.commit()
    return event.event_id


class TestEvents:
    def test_list_empty(self, client: TestClient) -> None:
        resp = client.get("/events")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_returns_seeded(self, client: TestClient) -> None:
        _run_async(_add_event())
        resp = client.get("/events")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body) == 1
        assert body[0]["event_type"] == "SOURCE_RETRACTED"

    def test_list_filter_by_ref(self, client: TestClient) -> None:
        _run_async(_add_event(event_type="SUBJECTS_MERGED", ref=("subject", "s-1")))
        _run_async(_add_event(event_type="SUBJECT_ALIASED", ref=("subject", "s-2")))
        resp = client.get("/events", params={"subject": "s-1"})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body) == 1
        assert body[0]["event_type"] == "SUBJECTS_MERGED"

    def test_list_conflicting_refs_400(self, client: TestClient) -> None:
        resp = client.get("/events", params={"subject": "s", "particle": "p"})
        assert resp.status_code == 400

    def test_list_bad_type_400(self, client: TestClient) -> None:
        resp = client.get("/events", params={"type": "NOPE"})
        assert resp.status_code == 400

    def test_get_existing(self, client: TestClient) -> None:
        eid = _run_async(_add_event())
        resp = client.get(f"/events/{eid}")
        assert resp.status_code == 200
        assert resp.json()["event_id"] == eid

    def test_get_unknown_404(self, client: TestClient) -> None:
        resp = client.get("/events/does-not-exist")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Narrative endpoints
# ---------------------------------------------------------------------------


async def _add_narrative_with_constituents() -> tuple[str, list[str]]:
    """Seed a NARRATIVE over two ordered claims; return (narrative_id, [c1, c2])."""
    from particles.core.schema import ParticleType, RelationCreatedBy, RelationType
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle
    from particles.store.relation_store import create_relation

    c1_id = await _add_active_particle(content="First, then.")
    c2_id = await _add_active_particle(content="Then, second.")
    narrative = Particle(
        id=str(uuid.uuid4()),
        content="A two-step narrative",
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
        particle_type=ParticleType.NARRATIVE,
    )
    async with session_scope() as session:
        await insert_particle(session, narrative)
        for cid in (c1_id, c2_id):
            await create_relation(
                session, cid, narrative.id, RelationType.PART_OF, RelationCreatedBy.MANUAL_CLI
            )
        await create_relation(
            session, c1_id, c2_id, RelationType.SEQUENCE_IN, RelationCreatedBy.MANUAL_CLI
        )
        await session.commit()
    return narrative.id, [c1_id, c2_id]


class TestNarrativeEndpoints:
    def test_get_narrative_returns_sequence(self, client: TestClient) -> None:
        narrative_id, [c1_id, c2_id] = _run_async(_add_narrative_with_constituents())
        resp = client.get(f"/particles/{narrative_id}/narrative")
        assert resp.status_code == 200
        body = resp.json()
        assert body["narrative"]["id"] == narrative_id
        assert [p["id"] for p in body["constituents"]] == [c1_id, c2_id]

    def test_get_narrative_on_non_narrative_404(self, client: TestClient) -> None:
        claim_id = _run_async(_add_active_particle(content="Just a claim."))
        resp = client.get(f"/particles/{claim_id}/narrative")
        assert resp.status_code == 404

    def test_get_narrative_unknown_404(self, client: TestClient) -> None:
        resp = client.get("/particles/does-not-exist/narrative")
        assert resp.status_code == 404

    def test_get_containing_narratives(self, client: TestClient) -> None:
        narrative_id, [c1_id, _c2_id] = _run_async(_add_narrative_with_constituents())
        resp = client.get(f"/particles/{c1_id}/narratives")
        assert resp.status_code == 200
        assert [p["id"] for p in resp.json()] == [narrative_id]

    def test_containing_narratives_empty_for_unlinked(self, client: TestClient) -> None:
        claim_id = _run_async(_add_active_particle(content="Unlinked claim."))
        resp = client.get(f"/particles/{claim_id}/narratives")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_containing_narratives_unknown_404(self, client: TestClient) -> None:
        resp = client.get("/particles/does-not-exist/narratives")
        assert resp.status_code == 404

    def test_narrative_synthesis_unknown_404(self, client: TestClient) -> None:
        """synthesis endpoint 404s on a missing particle."""
        resp = client.get("/particles/does-not-exist/narrative/synthesis")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Particle not found"

    def test_narrative_synthesis_on_non_narrative_404(self, client: TestClient) -> None:
        """synthesis endpoint 404s when the particle is not a NARRATIVE."""
        claim_id = _run_async(_add_active_particle(content="Just a claim."))
        resp = client.get(f"/particles/{claim_id}/narrative/synthesis")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Particle is not a NARRATIVE"


# ---------------------------------------------------------------------------
# Operator-verb HTTP parity
# ---------------------------------------------------------------------------


class TestParticleRead:
    def test_get_particle_returns_seeded(self, client: TestClient) -> None:
        pid = _run_async(_add_active_particle(content="Parity claim."))
        resp = client.get(f"/particles/{pid}")
        assert resp.status_code == 200, resp.text
        assert resp.json()["content"] == "Parity claim."

    def test_get_particle_missing_404(self, client: TestClient) -> None:
        resp = client.get("/particles/does-not-exist")
        assert resp.status_code == 404


@pytest.mark.usefixtures("operator_key", "default_store_writes")
class TestParticleTags:
    def test_add_then_remove_tags(self, client: TestClient) -> None:
        pid = _run_async(_add_active_particle())
        add = client.post(f"/particles/{pid}/tags", json={"tags": ["alpha", "beta"]})
        assert add.status_code == 200, add.text
        assert set(add.json()["tags"]) == {"alpha", "beta"}
        rm = client.request("DELETE", f"/particles/{pid}/tags", json={"tags": ["alpha"]})
        assert rm.status_code == 200, rm.text
        assert rm.json()["tags"] == ["alpha"]

    def test_add_tags_idempotent(self, client: TestClient) -> None:
        pid = _run_async(_add_active_particle())
        client.post(f"/particles/{pid}/tags", json={"tags": ["x"]})
        again = client.post(f"/particles/{pid}/tags", json={"tags": ["x"]})
        assert again.status_code == 200
        assert again.json()["tags"] == []  # already present ⇒ nothing added


@pytest.mark.usefixtures("operator_key", "default_store_writes")
class TestLinks:
    def test_create_then_delete(self, client: TestClient) -> None:
        a = _run_async(_add_active_particle(content="link A"))
        b = _run_async(_add_active_particle(content="link B"))
        created = client.post(
            "/links",
            json={"particle_a": a, "particle_b": b, "relation_type": "CO_EVIDENTIAL"},
        )
        assert created.status_code == 200, created.text
        deleted = client.request(
            "DELETE",
            "/links",
            json={"particle_a": a, "particle_b": b, "relation_type": "CO_EVIDENTIAL"},
        )
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

    def test_unknown_relation_type_400(self, client: TestClient) -> None:
        a = _run_async(_add_active_particle())
        b = _run_async(_add_active_particle())
        resp = client.post(
            "/links", json={"particle_a": a, "particle_b": b, "relation_type": "BOGUS"}
        )
        assert resp.status_code == 400

    def test_self_relation_400(self, client: TestClient) -> None:
        a = _run_async(_add_active_particle())
        resp = client.post("/links", json={"particle_a": a, "particle_b": a})
        assert resp.status_code == 400


@pytest.mark.usefixtures("operator_key")
class TestSubjectAliasMerge:
    def test_add_aliases(self, client: TestClient) -> None:
        sid = _run_async(_add_subject(name="Bitcoin"))
        resp = client.post(f"/subjects/{sid}/aliases", json={"aliases": ["BTC", "XBT"]})
        assert resp.status_code == 200, resp.text
        assert set(resp.json()["added"]) == {"BTC", "XBT"}

    def test_add_aliases_missing_subject_404(self, client: TestClient) -> None:
        resp = client.post("/subjects/nope/aliases", json={"aliases": ["X"]})
        assert resp.status_code == 404

    def test_merge(self, client: TestClient) -> None:
        src = _run_async(_add_subject(name="BTC"))
        tgt = _run_async(_add_subject(name="Bitcoin"))
        resp = client.post(f"/subjects/{src}/merge", json={"target_id": tgt})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["subject"]["id"] == tgt

    def test_merge_missing_source_404(self, client: TestClient) -> None:
        tgt = _run_async(_add_subject(name="Target"))
        resp = client.post("/subjects/nope/merge", json={"target_id": tgt})
        assert resp.status_code == 404

    def test_merge_many(self, client: TestClient) -> None:
        a = _run_async(_add_subject(name="BTC"))
        b = _run_async(_add_subject(name="XBT"))
        tgt = _run_async(_add_subject(name="Bitcoin"))
        resp = client.post("/subjects/merge", json={"source_ids": [a, b], "target_id": tgt})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["subject"]["id"] == tgt
        assert [s["subject_id"] for s in body["sources"]] == [a, b]
        assert set(body["aliases_added"]) == {"BTC", "XBT"}
        assert body["dry_run"] is False
        assert client.get(f"/subjects/{a}").status_code == 404

    def test_merge_many_dry_run_writes_nothing(self, client: TestClient) -> None:
        a = _run_async(_add_subject(name="BTC"))
        tgt = _run_async(_add_subject(name="Bitcoin"))
        resp = client.post(
            "/subjects/merge", json={"source_ids": [a], "target_id": tgt, "dry_run": True}
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["dry_run"] is True
        assert resp.json()["aliases_added"] == ["BTC"]
        assert client.get(f"/subjects/{a}").status_code == 200

    def test_merge_many_source_is_target_400(self, client: TestClient) -> None:
        a = _run_async(_add_subject(name="BTC"))
        tgt = _run_async(_add_subject(name="Bitcoin"))
        resp = client.post("/subjects/merge", json={"source_ids": [a, tgt], "target_id": tgt})
        assert resp.status_code == 400
        assert client.get(f"/subjects/{a}").status_code == 200

    def test_merge_many_missing_source_404(self, client: TestClient) -> None:
        a = _run_async(_add_subject(name="BTC"))
        tgt = _run_async(_add_subject(name="Bitcoin"))
        resp = client.post("/subjects/merge", json={"source_ids": [a, "nope"], "target_id": tgt})
        assert resp.status_code == 404
        assert client.get(f"/subjects/{a}").status_code == 200


@pytest.mark.usefixtures("operator_key")
class TestTrustWrites:
    def test_set_domain_rule(self, client: TestClient) -> None:
        resp = client.post(
            "/trust/rules",
            json={"scope": "domain", "pattern": "en.wikipedia.org", "score": 0.8},
        )
        assert resp.status_code == 200, resp.text

    def test_bad_scope_400(self, client: TestClient) -> None:
        resp = client.post("/trust/rules", json={"scope": "nonsense", "pattern": "x"})
        assert resp.status_code == 400

    def test_set_statement(self, client: TestClient) -> None:
        resp = client.post(
            "/trust/statements",
            json={
                "domain": "numismatics",
                "source_ref_type": "SOURCE_TYPE",
                "source_ref_value": "NUMISTA_COIN",
                "trust_rank": 0.9,
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["cascade_resolved"] == 0  # empty store ⇒ no cascade

    def test_statement_bad_rank_400(self, client: TestClient) -> None:
        resp = client.post(
            "/trust/statements",
            json={
                "domain": "d",
                "source_ref_type": "AUTHOR",
                "source_ref_value": "x",
                "trust_rank": 1.5,
            },
        )
        assert resp.status_code == 400

    def test_statement_bad_ref_type_400(self, client: TestClient) -> None:
        resp = client.post(
            "/trust/statements",
            json={
                "domain": "d",
                "source_ref_type": "BOGUS",
                "source_ref_value": "x",
                "trust_rank": 0.5,
            },
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# MCP-read parity endpoints + belief-write endpoints.
# ---------------------------------------------------------------------------


class TestMcpReadEndpoints:
    """The thin GETs the routed MCP read tools rely on."""

    def test_list_particles(self, client: TestClient) -> None:
        pid = _run_async(_add_active_particle(content="Listed."))
        resp = client.get("/particles", params={"status": "ACTIVE"})
        assert resp.status_code == 200
        assert any(p["id"] == pid for p in resp.json())

    def test_list_particles_bad_status_400(self, client: TestClient) -> None:
        assert client.get("/particles", params={"status": "NOPE"}).status_code == 400

    def test_search_particles_by_fingerprint(self, client: TestClient) -> None:
        fp = "d" * 64
        p = Particle(
            id=str(uuid.uuid4()),
            content="Reproducible.",
            confidence=Confidence(value=0.8, calibration_source=CalibrationSource.AGENT_ASSERTED),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            asserted_by="test",
            asserted_at=datetime.now(UTC),
            status=Status.ACTIVE,
            context_fingerprint=fp,
        )
        _run_async(_insert(p))
        resp = client.get("/particles/search", params={"fingerprint": fp[:12]})
        assert resp.status_code == 200
        assert any(row["id"] == p.id for row in resp.json())

    def test_search_particles_bad_fingerprint_400(self, client: TestClient) -> None:
        assert client.get("/particles/search", params={"fingerprint": "xyz"}).status_code == 400

    def test_contested_backrefs_empty(self, client: TestClient) -> None:
        resp = client.get("/particles/contested")
        assert resp.status_code == 200 and resp.json() == {}

    def test_list_taxonomies_empty(self, client: TestClient) -> None:
        resp = client.get("/taxonomies")
        assert resp.status_code == 200 and resp.json() == []

    def test_list_corpus(self, client: TestClient) -> None:
        eid, _sid = _run_async(_add_corpus_entry())
        resp = client.get("/corpus")
        assert resp.status_code == 200
        assert any(e["entry_id"] == eid for e in resp.json())

    def test_subject_particle_ids(self, client: TestClient) -> None:
        sid = _run_async(_add_subject("Groschen"))
        pid = _run_async(_add_particle_bound_to("A claim about Groschen.", sid))
        resp = client.get(f"/subjects/{sid}/particle-ids")
        assert resp.status_code == 200
        body = resp.json()
        assert pid in body["particle_ids"] and body["particle_count"] == 1

    def test_digest_renders(self, client: TestClient) -> None:
        from particles.db import DEFAULT_STORE

        resp = client.get(f"/digest/{DEFAULT_STORE}")
        assert resp.status_code == 200 and resp.json()["markdown"]

    def test_digest_unknown_store_404(self, client: TestClient) -> None:
        assert client.get("/digest/no-such-store").status_code == 404

    def test_the_observer_crosses_the_http_contract(self, client: TestClient) -> None:
        """a remote engine evaluates the observer against its own sources."""
        from particles.db import DEFAULT_STORE, session_scope
        from tests._observer_scope import belief, project_source_tags, rescoped, source

        async def _seed() -> tuple[str, str]:
            async with session_scope(write=True) as session:
                mine = await belief(
                    session,
                    "Project A deploys on Fridays.",
                    await source(session, "a", project_source_tags("-a")),
                    context_fingerprint="ab" * 32,
                )
                theirs = await belief(
                    session,
                    "Project B deploys on Mondays.",
                    await source(session, "b", project_source_tags("-b")),
                    context_fingerprint="ab" * 32,
                )
                await rescoped(session)
                await session.commit()
            return mine.id, theirs.id

        mine, theirs = _run_async(_seed())

        digest = client.get(f"/digest/{DEFAULT_STORE}", params={"project": "-a"}).json()["markdown"]
        assert "Project A deploys" in digest and "Project B deploys" not in digest

        listed = client.get("/particles", params={"observer_project": "-a"}).json()
        assert [p["id"] for p in listed] == [mine]
        assert {p["id"] for p in client.get("/particles").json()} == {mine, theirs}

        found = client.get(
            "/particles/search", params={"fingerprint": "ab" * 32, "observer_project": "-a"}
        ).json()
        assert [p["id"] for p in found] == [mine]

        assert client.get("/particles", params={"observer_project": ""}).status_code == 422


async def _insert(p: Particle) -> None:
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle

    async with session_scope() as session:
        await insert_particle(session, p)
        await session.commit()


@pytest.fixture
def belief_writes_enabled(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    from particles.config import get_config
    from particles.db import DEFAULT_STORE

    get_config().mcp.write.enabled_stores = [DEFAULT_STORE]

    from unittest.mock import AsyncMock, MagicMock

    import numpy as np

    import particles.ingest.subject_resolver as sr
    from particles import embeddings as ep

    monkeypatch.setattr(sr, "resolve_subjects", AsyncMock(return_value=["sid-test"]))
    model = MagicMock()
    model.encode = MagicMock(return_value=np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32))
    original = ep._embedding_model
    ep.set_embedding_model(model)
    try:
        yield
    finally:
        ep.set_embedding_model(original)


class TestBeliefWriteEndpoints:
    """The belief-write endpoints: the engine write gate + happy path."""

    def test_assert_disabled_403(self, client: TestClient) -> None:
        # No belief_writes_enabled fixture → default-deny → 403.
        resp = client.post(
            "/particles/assert",
            json={
                "content": "X.",
                "subject_names": ["X"],
                "confidence": 0.5,
                "source_excerpt": "x",
            },
        )
        assert resp.status_code == 403

    def test_assert_happy_path(self, client: TestClient, belief_writes_enabled: None) -> None:
        resp = client.post(
            "/particles/assert",
            json={
                "content": "The deploy key rotates monthly.",
                "subject_names": ["deploy key"],
                "confidence": 0.99,
                "source_excerpt": "we agreed it rotates monthly",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["verdict"] == "ASSERTED" and body["asserted_particle_id"]

    def test_assert_unprovenanced_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/particles/assert",
            json={"content": "X.", "subject_names": ["X"], "confidence": 0.5},
        )
        assert resp.status_code == 400

    def test_retract_round_trip(self, client: TestClient, belief_writes_enabled: None) -> None:
        asserted = client.post(
            "/particles/assert",
            json={
                "content": "X holds.",
                "subject_names": ["X"],
                "confidence": 0.8,
                "source_excerpt": "x holds",
            },
        ).json()
        resp = client.post(
            "/particles/retract",
            json={"particle_id": asserted["asserted_particle_id"], "reason": "no longer"},
        )
        assert resp.status_code == 200 and resp.json()["verdict"] == "RETRACTED"

    def test_retract_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/particles/retract", json={"particle_id": "x", "reason": "y"})
        assert resp.status_code == 403


def _extracted_particle(
    content: str = "An extracted claim.", *, subject_ids: list[str] | None = None
) -> Particle:
    """An extracted (general-extractor) particle — not owned by the agent identity."""
    from particles.core.schema import ProvenanceRef, ProvenanceRefType

    return Particle(
        content=content,
        confidence=Confidence(
            value=0.7,
            calibration_source=CalibrationSource.EXTRACTOR_DIRECT,
            calibration_method="temperature_scaling",
            calibration_ref="cref-1",
        ),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id="entry-1", snapshot_id="snap-1"
            )
        ],
        asserted_by="general-extractor",
        extractor_ref={"name": "general", "version": "1.0"},
        subject_ids=subject_ids or [],
    )


async def _insert_retirement(retired: Particle, winner: Particle) -> None:
    """Two extracted claims, the first retired by update in favour of the second."""
    from particles.core.status import StatusReason
    from particles.db import session_scope
    from particles.ingest.conflict_plan import plan_update_event
    from particles.store.event_store import record_event
    from particles.store.particle_store import insert_particle, update_particle_status

    async with session_scope() as session:
        await insert_particle(session, retired)
        await insert_particle(session, winner)
        await update_particle_status(
            session, retired.id, Status.PROVENANCE_STALE, StatusReason.SUPERSEDED_BY_UPDATE
        )
        event = plan_update_event(retired.id, winner.id, route="ladder")
        await record_event(
            session,
            actor=event.actor,
            event_type=event.event_type,
            reason=event.reason,
            refs=list(event.refs),
            payload=dict(event.payload),
        )
        await session.commit()


@pytest.mark.usefixtures("operator_key")
class TestOperatorCurationWrites:
    """Operator-scoped curation writes + subject-assign."""

    def test_operator_retract_extracted_belief(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        target = _extracted_particle()
        _run_async(_insert(target))
        resp = client.post(f"/particles/{target.id}/retract", json={"reason": "spurious"})
        assert resp.status_code == 200
        assert resp.json()["verdict"] == "RETRACTED"
        fetched = client.get(f"/particles/{target.id}").json()
        assert fetched["status"] == Status.RETRACTED.value

    def test_operator_retract_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/particles/some-id/retract", json={"reason": "x"})
        assert resp.status_code == 403

    def test_operator_restore_returns_a_retired_claim(
        self, client: TestClient, belief_writes_enabled: None, tmp_path: Path
    ) -> None:
        # The curation card's road back for a wrong retirement.
        from particles.config import get_config

        get_config().benchmark.runs_dir = str(tmp_path / "runs")
        retired = _extracted_particle("The window is 14 days.")
        winner = _extracted_particle("The window is 30 days.")
        _run_async(_insert_retirement(retired, winner))

        assert client.post(f"/particles/{retired.id}/restore", json={}).status_code == 422
        resp = client.post(f"/particles/{retired.id}/restore", json={"replacement": "wrong"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["retired_id"] == retired.id and body["replacement_id"] == winner.id
        assert body["ruling"] == "wrong" and body["retracted"] is True
        successor = client.get(f"/particles/{body['successor_id']}").json()
        assert successor["status"] == Status.ACTIVE.value
        assert successor["content"] == retired.content
        assert client.get(f"/particles/{winner.id}").json()["status"] == Status.RETRACTED.value
        # Restored once; the winner was never such a retirement.
        again = client.post(f"/particles/{retired.id}/restore", json={"replacement": "holds"})
        assert again.status_code == 400 and "already restored" in again.json()["detail"]
        other = client.post(f"/particles/{winner.id}/restore", json={"replacement": "holds"})
        assert other.status_code == 400

    def test_operator_restore_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/particles/some-id/restore", json={"replacement": "wrong"})
        assert resp.status_code == 403

    def test_operator_supersede_extracted_belief(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        target = _extracted_particle("X is five.")
        _run_async(_insert(target))
        resp = client.post(
            f"/particles/{target.id}/supersede",
            json={
                "content": "X is six.",
                "subject_names": ["X"],
                "confidence": 0.6,
                "source_excerpt": "actually x is six",
                "reason": "recounted",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["verdict"] == "ASSERTED"
        old = client.get(f"/particles/{target.id}").json()
        assert old["status"] == Status.SUPERSEDED.value
        # the successor is the operator's, not the agent's.
        new = client.get(f"/particles/{body['asserted_particle_id']}").json()
        assert new["asserted_by"] == "operator:local"
        assert new["confidence"]["calibration_source"] == "HUMAN_REVIEW"

    def test_operator_supersede_rejects_an_out_of_range_confidence(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        target = _extracted_particle("X is five.")
        _run_async(_insert(target))
        resp = client.post(
            f"/particles/{target.id}/supersede",
            json={
                "content": "X is six.",
                "subject_names": ["X"],
                "confidence": 1.5,
                "source_excerpt": "e",
                "reason": "r",
            },
        )
        assert resp.status_code == 400
        assert "between 0 and 1" in resp.json()["detail"]
        assert client.get(f"/particles/{target.id}").json()["status"] == Status.ACTIVE.value

    def test_operator_supersede_reason_is_required(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        """the operator path refuses a missing (422) or blank (400) reason."""
        target = _extracted_particle("X is five.")
        _run_async(_insert(target))
        body = {
            "content": "X is six.",
            "subject_names": ["X"],
            "confidence": 0.6,
            "source_excerpt": "actually x is six",
        }
        assert client.post(f"/particles/{target.id}/supersede", json=body).status_code == 422
        blank = client.post(f"/particles/{target.id}/supersede", json={**body, "reason": " "})
        assert blank.status_code == 400
        assert "non-empty reason" in blank.json()["detail"]
        assert client.get(f"/particles/{target.id}").json()["status"] == Status.ACTIVE.value

    def test_operator_supersede_disabled_403(self, client: TestClient) -> None:
        resp = client.post(
            "/particles/some-id/supersede",
            json={"content": "x", "subject_names": [], "confidence": 0.5, "reason": "x"},
        )
        assert resp.status_code == 403

    def test_assign_subject_refuses_a_record_id_name(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        target = _extracted_particle("An orphaned claim.")
        _run_async(_insert(target))
        resp = client.post(f"/particles/{target.id}/subjects", json={"subject_name": "p-26e4eca9"})
        assert resp.status_code == 400
        assert "not a subject name" in resp.json()["detail"]
        assert client.get("/subjects").json() == []

    def test_assign_subject_by_id_links_in_place(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        # Create a Subject the operator picks, plus a NO_SUBJECT orphan.
        subj = client.post("/subjects", json={"canonical_name": "Picked Subject"}).json()
        target = _extracted_particle("An orphaned claim.")
        _run_async(_insert(target))
        resp = client.post(f"/particles/{target.id}/subjects", json={"subject_id": subj["id"]})
        assert resp.status_code == 200
        body = resp.json()
        # the same belief, linked in place; no successor.
        assert body["verdict"] == "SUBJECT_ASSIGNED"
        assert body["asserted_particle_id"] == target.id
        same = client.get(f"/particles/{target.id}").json()
        assert same["status"] == Status.ACTIVE.value
        assert same["content"] == "An orphaned claim."
        assert same["confidence"]["value"] == 0.7
        assert same["asserted_by"] == "general-extractor"
        assert same["subject_ids"] == [subj["id"]]

    def test_relink_gated_dry_run_needs_no_write_gate(self, client: TestClient) -> None:
        # planning is read-only, so it answers even with writes off.
        resp = client.post("/subjects/relink-gated", json={})
        assert resp.status_code == 200
        body = resp.json()
        assert body["applied"] is False and body["recoverable"] == 0
        assert body["tiers"] == [1, 2, 3]

    def test_relink_gated_apply_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/subjects/relink-gated", json={"dry_run": False})
        assert resp.status_code == 403

    def test_relink_gated_apply_with_writes(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post("/subjects/relink-gated", json={"dry_run": False, "tiers": [3]})
        assert resp.status_code == 200
        assert resp.json()["applied"] is True and resp.json()["tiers"] == [3]

    def test_assign_subject_bad_request_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        target = _extracted_particle()
        _run_async(_insert(target))
        # Neither id nor name → 400.
        resp = client.post(f"/particles/{target.id}/subjects", json={})
        assert resp.status_code == 400

    def test_assign_subject_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/particles/x/subjects", json={"subject_name": "Y"})
        assert resp.status_code == 403

    def test_change_subject_swap_and_undo(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        """the assign answers its event, the change swaps, Undo inverts each."""
        first = client.post("/subjects", json={"canonical_name": "First Pick"}).json()
        second = client.post("/subjects", json={"canonical_name": "Second Pick"}).json()
        target = _extracted_particle("A claim about the wrong subject.")
        _run_async(_insert(target))
        assigned = client.post(f"/particles/{target.id}/subjects", json={"subject_id": first["id"]})
        assert assigned.status_code == 200
        assign_body = assigned.json()
        assert assign_body["subject_id"] == first["id"] and assign_body["event_id"]

        changed = client.post(
            f"/particles/{target.id}/subjects/change",
            json={"from_subject_id": first["id"], "to_subject_id": second["id"]},
        )
        assert changed.status_code == 200, changed.text
        body = changed.json()
        assert body["before"] == [first["id"]] and body["after"] == [second["id"]]
        assert body["added_subject_name"] == "Second Pick" and not body["subjectless"]
        same = client.get(f"/particles/{target.id}").json()
        assert same["id"] == target.id and same["subject_ids"] == [second["id"]]

        undone = client.post(
            f"/particles/{target.id}/subjects/undo", json={"event_id": body["event_id"]}
        )
        assert undone.status_code == 200
        assert undone.json()["after"] == [first["id"]]
        assert undone.json()["undoes"] == body["event_id"]
        # Then the assign, which returns the belief to the subjectless queue.
        unassigned = client.post(
            f"/particles/{target.id}/subjects/undo", json={"event_id": assign_body["event_id"]}
        )
        assert unassigned.status_code == 200 and unassigned.json()["subjectless"] is True
        assert client.get(f"/particles/{target.id}").json()["subject_ids"] == []
        events = client.get("/events", params={"type": "PARTICLE_SUBJECT_CHANGED"}).json()
        assert len(events) == 3

    def test_change_subject_400_and_409(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        a = client.post("/subjects", json={"canonical_name": "Subject A"}).json()
        b = client.post("/subjects", json={"canonical_name": "Subject B"}).json()
        c = client.post("/subjects", json={"canonical_name": "Subject C"}).json()
        target = _extracted_particle("A linked claim.", subject_ids=[a["id"]])
        _run_async(_insert(target))
        url = f"/particles/{target.id}/subjects/change"
        # A link the belief does not have, and no target at all.
        assert (
            client.post(url, json={"from_subject_id": b["id"], "remove": True}).status_code == 400
        )
        assert client.post(url, json={"from_subject_id": a["id"]}).status_code == 400
        first = client.post(url, json={"from_subject_id": a["id"], "to_subject_id": b["id"]})
        client.post(url, json={"from_subject_id": b["id"], "to_subject_id": c["id"]})
        # The first change's Undo is refused: the links moved since.
        stale = client.post(
            f"/particles/{target.id}/subjects/undo", json={"event_id": first.json()["event_id"]}
        )
        assert stale.status_code == 409
        assert client.get(f"/particles/{target.id}").json()["subject_ids"] == [c["id"]]

    def test_accept_suggested_subject_links_refuses_and_undoes(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        """link what the card showed, or 409 with the current suggestion."""
        from particles.core.schema import Mutability, ProvenanceRef, ProvenanceRefType
        from particles.corpus.deposit import deposit_text_versioned
        from particles.db import session_scope

        async def _seed() -> Particle:
            async with session_scope() as session:
                entry_id, _snap, _same = await deposit_text_versioned(
                    session,
                    text="a transcript",
                    uri_r="claude-code://session/accept",
                    source_type="CONVERSATION",
                    mutability=Mutability.APPEND_ONLY,
                    tags=["claude-code", "project:k1"],
                )
                await session.commit()
            orphan = _extracted_particle("`codec.py` is the core of the format.").model_copy(
                update={
                    "provenance": [
                        ProvenanceRef(
                            type=ProvenanceRefType.SOURCE,
                            corpus_entry_id=entry_id,
                            snapshot_id=None,
                        )
                    ]
                }
            )
            await _insert(orphan)
            return orphan

        target = _run_async(_seed())
        url = f"/particles/{target.id}/subjects/accept"
        stale = client.post(
            url,
            json={"shown": [{"name": "old.py", "token_class": "filename", "namespace_key": "k1"}]},
        )
        assert stale.status_code == 409, stale.text
        current = stale.json()["suggested_subjects"]
        assert [(s["name"], s["class_label"], s["subject_id"]) for s in current] == [
            ("codec.py", "file", None)
        ]
        assert isinstance(stale.json()["detail"], str)
        assert client.get(f"/particles/{target.id}").json()["subject_ids"] == []

        shown = [{k: s[k] for k in ("name", "token_class", "namespace_key")} for s in current]
        accepted = client.post(url, json={"shown": shown})
        assert accepted.status_code == 200, accepted.text
        body = accepted.json()
        linked = client.get(f"/particles/{target.id}").json()["subject_ids"]
        assert body["subject_ids"] == linked and len(linked) == 1
        assert body["subjects"][0]["subject_id"] == linked[0]

        # The claim is linked now: the same request is a moved suggestion, with none left.
        again = client.post(url, json={"shown": shown})
        assert again.status_code == 409 and again.json()["suggested_subjects"] == []

        undone = client.post(
            f"/particles/{target.id}/subjects/undo", json={"event_id": body["event_id"]}
        )
        assert undone.status_code == 200 and undone.json()["subjectless"] is True
        assert client.post(url, json={"shown": []}).status_code == 422
        # A belief that does not exist is refused as such, never as a moved suggestion.
        missing = client.post(
            "/particles/00000000-0000-4000-8000-00000000dead/subjects/accept",
            json={"shown": shown},
        )
        assert missing.status_code == 400, missing.text

    def test_accept_suggested_subject_disabled_403(self, client: TestClient) -> None:
        shown = [{"name": "a.py", "token_class": "filename", "namespace_key": "k"}]
        assert client.post("/particles/x/subjects/accept", json={"shown": shown}).status_code == 403

    def test_change_subject_disabled_403(self, client: TestClient) -> None:
        resp = client.post(
            "/particles/x/subjects/change", json={"from_subject_id": "s", "remove": True}
        )
        assert resp.status_code == 403
        assert client.post("/particles/x/subjects/undo", json={"event_id": "e"}).status_code == 403

    def test_affirm_records_event(self, client: TestClient, belief_writes_enabled: None) -> None:
        target = _extracted_particle()
        _run_async(_insert(target))
        resp = client.post(
            "/curation/affirm",
            json={"particle_id": target.id, "card_key": f"contested:{target.id}"},
        )
        assert resp.status_code == 200
        assert resp.json()["event_id"]
        events = client.get("/events", params={"type": "BELIEF_AFFIRMED"}).json()
        assert any(
            (e.get("payload") or {}).get("card_key") == f"contested:{target.id}" for e in events
        )

    def test_affirm_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/curation/affirm", json={"particle_id": "x"})
        assert resp.status_code == 403

    def test_mark_useful_records_event_and_credit(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        target = _extracted_particle()
        _run_async(_insert(target))
        resp = client.post(
            "/memory/useful", json={"particle_id": target.id, "reason": "load-bearing"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["counted"] is True
        assert body["credit_key"].startswith("explicit:http:/memory/useful:")
        events = client.get("/events", params={"type": "BELIEF_MARKED_USEFUL"}).json()
        assert any((e.get("payload") or {}).get("counted") is True for e in events)

    def test_mark_useful_is_rate_bounded_per_day(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        target = _extracted_particle()
        _run_async(_insert(target))
        first = client.post("/memory/useful", json={"particle_id": target.id})
        second = client.post("/memory/useful", json={"particle_id": target.id})
        assert first.json()["counted"] is True
        # Recorded, but not double-counted.
        assert second.status_code == 200
        assert second.json()["counted"] is False

    def test_mark_useful_unknown_belief_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post("/memory/useful", json={"particle_id": "p-nope"})
        assert resp.status_code == 400

    def test_mark_useful_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/memory/useful", json={"particle_id": "x"})
        assert resp.status_code == 403

    def test_snooze_records_event(self, client: TestClient, belief_writes_enabled: None) -> None:
        resp = client.post(
            "/curation/snooze",
            json={"card_key": "stale:abc", "particle_ids": ["abc"], "snooze_days": 7},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["card_key"] == "stale:abc"
        assert body["snoozed_until"] is not None

    def test_snooze_permanent_dismiss(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/curation/snooze", json={"card_key": "stale:def", "particle_ids": ["def"]}
        )
        assert resp.status_code == 200
        assert resp.json()["snoozed_until"] is None

    def test_dismissing_a_source_card_rules_on_the_beliefs_it_names(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        # member-scoped; the event names each belief sent.
        key = "subjectless_source:e-1"
        resp = client.post("/curation/snooze", json={"card_key": key, "particle_ids": ["a", "b"]})
        assert resp.status_code == 200
        assert resp.json()["card_key"] == key
        event = client.get(f"/events/{resp.json()['event_id']}").json()
        assert sorted(r["ref_id"] for r in event["refs"]) == ["a", "b"]

    def test_dismissing_a_source_card_with_no_open_belief_is_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post("/curation/snooze", json={"card_key": "subjectless_source:gone"})
        assert resp.status_code == 400

    def test_duplicate_group_gesture_disabled_403(self, client: TestClient) -> None:
        resp = client.post(
            "/curation/duplicate-group",
            json={"card_key": "duplicate_group:p-a", "gesture": "merge", "members": ["all"]},
        )
        assert resp.status_code == 403

    def test_unexamined_gesture_disabled_403(self, client: TestClient) -> None:
        resp = client.post(
            "/curation/unexamined",
            json={"card_key": "unexamined_reliance:e-1", "gesture": "affirm", "members": ["a"]},
        )
        assert resp.status_code == 403

    def test_unexamined_gesture_needs_its_key(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/curation/unexamined",
            json={"card_key": "stale:p-a", "gesture": "affirm", "members": ["a"]},
        )
        assert resp.status_code == 400

    def test_unexamined_gesture_on_a_closed_card_is_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        # the members are read from the served card; none is open.
        resp = client.post(
            "/curation/unexamined",
            json={"card_key": "unexamined_reliance:gone", "gesture": "preview", "members": ["a"]},
        )
        assert resp.status_code == 400
        assert "No open card" in resp.json()["detail"]

    def test_unexamined_preview_writes_nothing_and_retire_needs_a_reason(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        from datetime import UTC, datetime
        from unittest.mock import AsyncMock, patch

        from particles.operations.curation.cards import (
            CardKind,
            CurationCard,
            MemberExposure,
            gestures_for,
        )
        from particles.operations.curation.unexamined import RetireLine

        served = CurationCard(
            kind=CardKind.UNEXAMINED_RELIANCE,
            particle_ids=["p-one"],
            corpus_entry_id="e-1",
            diagnostic="test",
            suggested_gestures=gestures_for(CardKind.UNEXAMINED_RELIANCE),
            exposures={"p-one": MemberExposure(sessions=12, last_at=datetime.now(UTC))},
        )
        line = AsyncMock(
            return_value=[RetireLine("p-one", "a belief", 12, "Shown to 12 sessions in 90 days.")]
        )
        with (
            patch("particles.api.app.served_unexamined", AsyncMock(return_value=served)),
            patch("particles.api.app.retire_preview", line),
        ):
            preview = client.post(
                "/curation/unexamined",
                json={"card_key": served.key, "gesture": "preview", "members": ["p-one"]},
            )
            retire = client.post(
                "/curation/unexamined",
                json={"card_key": served.key, "gesture": "retire", "members": ["p-one"]},
            )
        assert preview.status_code == 200
        assert preview.json()["preview"][0]["grounds"].startswith("Shown to 12")
        assert retire.status_code == 400
        assert "reason" in retire.json()["detail"]

    def test_stranded_region_gesture_disabled_403(self, client: TestClient) -> None:
        resp = client.post(
            "/curation/stranded-region",
            json={"card_key": "stranded_region:s", "gesture": "separate"},
        )
        assert resp.status_code == 403

    def test_stranded_region_gesture_needs_a_region_key(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/curation/stranded-region", json={"card_key": "stale:p-a", "gesture": "separate"}
        )
        assert resp.status_code == 400

    def test_stranded_region_gesture_on_a_region_no_snapshot_holds_is_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/curation/stranded-region",
            json={"card_key": "stranded_region:s-gone", "gesture": "separate"},
        )
        assert resp.status_code == 400
        assert "latest graph snapshot" in resp.json()["detail"]

    def test_stitch_undo_of_another_event_is_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post("/curation/stranded-region/undo", json={"event_id": "e-missing"})
        assert resp.status_code == 400

    def test_duplicate_group_gesture_needs_a_group_key(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/curation/duplicate-group", json={"card_key": "stale:p-a", "gesture": "dismiss"}
        )
        assert resp.status_code == 400

    def test_duplicate_group_gesture_on_a_closed_group_is_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        # the members are read from the served card; none is open.
        from unittest.mock import AsyncMock, patch

        with patch(
            "particles.operations.curation.session.get_curation_card",
            AsyncMock(return_value=None),
        ):
            resp = client.post(
                "/curation/duplicate-group",
                json={"card_key": "duplicate_group:gone", "gesture": "merge", "members": ["all"]},
            )
        assert resp.status_code == 400
        assert "not an open duplicate group" in resp.json()["detail"]

    def test_abstraction_gesture_disabled_403(self, client: TestClient) -> None:
        resp = client.post(
            "/curation/abstraction",
            json={"card_key": "proposed_abstraction:ev-1", "gesture": "accept"},
        )
        assert resp.status_code == 403

    def test_abstraction_gesture_needs_an_abstraction_key(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/curation/abstraction", json={"card_key": "stale:p-a", "gesture": "reject"}
        )
        assert resp.status_code == 400

    def test_abstraction_gesture_on_an_unknown_candidate_is_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        resp = client.post(
            "/curation/abstraction",
            json={"card_key": "proposed_abstraction:gone", "gesture": "accept"},
        )
        assert resp.status_code == 400
        assert "No abstraction candidate event" in resp.json()["detail"]

    def test_rejecting_an_abstraction_records_the_verdict_once(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        premises = [_run_async(_add_active_particle(content=f"Specific {i}.")) for i in range(3)]
        key = f"proposed_abstraction:{_run_async(_add_abstraction_candidate(premises))}"
        body = {"card_key": key, "gesture": "reject", "reason": "too vague"}
        resp = client.post("/curation/abstraction", json=body)
        assert resp.status_code == 200
        assert resp.json()["card_key"] == key
        (event,) = client.get("/events", params={"type": "ABSTRACTION_RESOLVED"}).json()
        assert event["payload"]["resolution"] == "rejected"
        assert event["reason"] == "too vague"
        assert event["actor"] == "http:/curation/abstraction"
        # a candidate is ruled on once.
        again = client.post("/curation/abstraction", json={**body, "gesture": "accept"})
        assert again.status_code == 400
        assert "already rejected" in again.json()["detail"]

    def test_accepting_an_abstraction_asserts_the_derived_belief(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        from unittest.mock import AsyncMock, patch

        from particles.store.particle_store import insert_particle

        premises = [_run_async(_add_active_particle(content=f"Specific {i}.")) for i in range(3)]
        key = f"proposed_abstraction:{_run_async(_add_abstraction_candidate(premises))}"

        async def fake_reconcile(session: Any, particle: Any, *args: Any, **kwargs: Any) -> Any:
            await insert_particle(session, particle)
            return particle

        with (
            patch("particles.ingest.pipeline.gather_reconcile", new=AsyncMock()),
            patch("particles.ingest.pipeline.apply_reconcile", new=fake_reconcile),
        ):
            resp = client.post("/curation/abstraction", json={"card_key": key, "gesture": "accept"})
        assert resp.status_code == 200
        assert "3 premise link(s)" in resp.json()["message"]
        (event,) = client.get("/events", params={"type": "ABSTRACTION_RESOLVED"}).json()
        assert event["payload"]["resolution"] == "accepted"
        derived = client.get(f"/particles/{event['payload']['particle_id']}").json()
        assert derived["content"] == "General claim."

    def test_accepting_an_abstraction_with_a_retired_premise_is_400(
        self, client: TestClient, belief_writes_enabled: None
    ) -> None:
        premises = [_run_async(_add_active_particle(content=f"Specific {i}.")) for i in range(2)]
        event_id = _run_async(_add_abstraction_candidate([*premises, "p-gone"]))
        key = f"proposed_abstraction:{event_id}"
        resp = client.post("/curation/abstraction", json={"card_key": key, "gesture": "accept"})
        assert resp.status_code == 400
        assert "stale" in resp.json()["detail"]

    def test_snooze_disabled_403(self, client: TestClient) -> None:
        resp = client.post("/curation/snooze", json={"card_key": "k"})
        assert resp.status_code == 403

    def test_dismissing_a_demotion_card_records_a_benchmark_fixture(
        self, client: TestClient, belief_writes_enabled: None, tmp_path: Path
    ) -> None:
        # a permanent snooze of a demotion card is a "coexist" ruling;
        # a timed snooze rules nothing.
        from particles.config import get_config
        from particles.core.status import Status, StatusReason

        get_config().benchmark.runs_dir = str(tmp_path / "runs")
        retired = _extracted_particle("The price is $299.")
        replacement = _extracted_particle("The price is $699.").model_copy(
            update={"supersedes": retired.id}
        )
        _run_async(_insert(retired))
        _run_async(_insert(replacement))

        async def _demote() -> None:
            from particles.db import session_scope
            from particles.store.particle_store import update_particle_status

            async with session_scope() as session:
                await update_particle_status(
                    session,
                    retired.id,
                    Status.PROVENANCE_STALE,
                    StatusReason.SUPERSEDED_BY_UPDATE,
                )
                await session.commit()

        _run_async(_demote())
        key = f"demotion:{'|'.join(sorted([retired.id, replacement.id]))}"
        path = tmp_path / "runs" / "demotion-rulings.jsonl"

        timed = client.post("/curation/snooze", json={"card_key": key, "snooze_days": 7})
        assert timed.status_code == 200
        assert timed.json()["benchmark_fixture"] is None
        assert not path.exists()

        resp = client.post("/curation/snooze", json={"card_key": key})
        assert resp.status_code == 200
        assert resp.json()["benchmark_fixture"] == "Recorded as a benchmark fixture."
        [line] = path.read_text().splitlines()
        assert '"ruling":"coexist"' in line


# ---------------------------------------------------------------------------
# Pagination caps (security review F5) — every list endpoint clamps `limit`
# to storage.max_page_size and rejects non-positive limit / negative offset.
# ---------------------------------------------------------------------------


class TestPaginationCaps:
    def _set_max_page(self, monkeypatch: pytest.MonkeyPatch, value: int) -> None:
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_MAX_PAGE_SIZE", str(value))
        reset_config()

    def test_huge_limit_is_clamped_to_max_page_size(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("Aa", "Bb", "Cc", "Dd", "Ee"):
            _run_async(_add_subject(name))
        self._set_max_page(monkeypatch, 2)
        resp = client.get("/subjects", params={"limit": 2_000_000_000})
        assert resp.status_code == 200
        # Clamped to max_page_size (2), NOT the full 5-row table.
        assert len(resp.json()) == 2

    def test_omitted_limit_is_bounded_by_max_page_size(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("Aa", "Bb", "Cc", "Dd"):
            _run_async(_add_subject(name))
        self._set_max_page(monkeypatch, 3)
        # No `limit` param at all — formerly returned every subject (F5).
        resp = client.get("/subjects")
        assert resp.status_code == 200
        assert len(resp.json()) == 3

    def test_order_degree_sorts_most_connected_first(self, client: TestClient) -> None:
        """`order=degree` returns hub subjects first (ACTIVE links desc);
        `limit=1` on top of it is the web UI's Browse-seed call."""
        lone = _run_async(_add_subject("Aardvark Lone"))  # alphabetically first, 0 links
        hub = _run_async(_add_subject("Zebra Hub"))
        for i in range(2):
            _run_async(_add_particle_bound_to(f"Hub claim {i}.", hub))

        resp = client.get("/subjects", params={"order": "degree"})
        assert resp.status_code == 200
        assert [s["id"] for s in resp.json()] == [hub, lone]
        seed = client.get("/subjects", params={"order": "degree", "limit": 1})
        assert [s["id"] for s in seed.json()] == [hub]
        # Default stays alphabetical.
        assert [s["id"] for s in client.get("/subjects").json()] == [lone, hub]

    def test_order_invalid_value_rejected(self, client: TestClient) -> None:
        assert client.get("/subjects", params={"order": "sideways"}).status_code == 422

    def test_negative_limit_rejected(self, client: TestClient) -> None:
        assert client.get("/subjects", params={"limit": -5}).status_code == 422
        assert client.get("/particles", params={"limit": -5}).status_code == 422

    def test_zero_limit_rejected(self, client: TestClient) -> None:
        assert client.get("/subjects", params={"limit": 0}).status_code == 422

    def test_negative_offset_rejected(self, client: TestClient) -> None:
        assert client.get("/subjects", params={"offset": -1}).status_code == 422
        assert client.get("/particles", params={"offset": -1}).status_code == 422

    def test_particles_huge_limit_clamped(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sid = _run_async(_add_subject("Holder"))
        for i in range(4):
            _run_async(_add_particle_bound_to(f"claim {i}", sid))
        self._set_max_page(monkeypatch, 2)
        resp = client.get("/particles", params={"limit": 2_000_000_000})
        assert resp.status_code == 200
        assert len(resp.json()) == 2


# ---------------------------------------------------------------------------
# /subjects/search hardening (security review F7) — LIKE wildcards escaped,
# `q` bounded, limit capped.
# ---------------------------------------------------------------------------


class TestSubjectSearchHardening:
    def test_percent_wildcard_is_escaped_not_match_all(self, client: TestClient) -> None:
        # Three rows with NO literal '%' and one that does. `q=%` must match only
        # the literal-'%' row — not the whole table (the F7 bug).
        for name in ("Alpha", "Beta", "Gamma"):
            _run_async(_add_subject(name))
        _run_async(_add_subject("50% Off"))
        resp = client.get("/subjects/search", params={"q": "%"})
        assert resp.status_code == 200
        names = [s["canonical_name"] for s in resp.json()]
        assert names == ["50% Off"]

    def test_underscore_wildcard_is_escaped(self, client: TestClient) -> None:
        _run_async(_add_subject("ab"))  # '_' would match any single char if unescaped
        _run_async(_add_subject("a_b"))
        resp = client.get("/subjects/search", params={"q": "a_b"})
        assert resp.status_code == 200
        names = [s["canonical_name"] for s in resp.json()]
        assert names == ["a_b"]

    def test_empty_q_rejected(self, client: TestClient) -> None:
        assert client.get("/subjects/search", params={"q": ""}).status_code == 422

    def test_overlong_q_rejected(self, client: TestClient) -> None:
        assert client.get("/subjects/search", params={"q": "x" * 201}).status_code == 422

    def test_search_limit_capped(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        from particles.config import reset_config

        for name in ("match one", "match two", "match three"):
            _run_async(_add_subject(name))
        monkeypatch.setenv("PARTICLES_MAX_PAGE_SIZE", "1")
        reset_config()
        resp = client.get("/subjects/search", params={"q": "match", "limit": 999})
        assert resp.status_code == 200
        assert len(resp.json()) == 1


# ---------------------------------------------------------------------------
# /query question bounds (security review F6) — schema-level rejection.
# ---------------------------------------------------------------------------


class TestQueryQuestionValidation:
    def test_overlong_question_rejected(self, client: TestClient) -> None:
        # 10000 chars > the 8192 max_length — rejected before any LLM/embedding.
        resp = client.post("/query", json={"question": "x" * 10000})
        assert resp.status_code == 422

    def test_empty_question_rejected(self, client: TestClient) -> None:
        resp = client.post("/query", json={"question": ""})
        assert resp.status_code == 422

    def test_future_as_of_rejected(self, client: TestClient) -> None:
        # as-of is a historical lens; a future instant is a caller
        # bug — the QueryRequest model validator turns it into a 422.
        future = (datetime.now(UTC) + timedelta(days=30)).isoformat()
        resp = client.post("/query", json={"question": "anything?", "as_of": future})
        assert resp.status_code == 422
        assert "future" in resp.text


# ---------------------------------------------------------------------------
# GET /graph — the served GraphData contract.
# Subgraph-assembly behaviour (hops, caps, encodings, history, as-of) is
# covered at the operation level in tests/test_graph_exporter.py; here we pin
# the HTTP contract: scope validation, error mapping, and the happy path.
# ---------------------------------------------------------------------------


async def _seed_graph_pair() -> tuple[str, str, str]:
    """Two subjects joined by one multi-subject particle; returns (a, b, pid)."""
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle
    from particles.store.subject_store import insert_subject

    a = Subject(id=str(uuid.uuid4()), canonical_name="Alpha", asserted_by="test")
    b = Subject(id=str(uuid.uuid4()), canonical_name="Beta", asserted_by="test")
    p = Particle(
        id=str(uuid.uuid4()),
        content="Alpha borders Beta.",
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
        subject_ids=[a.id, b.id],
    )
    async with session_scope() as session:
        await insert_subject(session, a)
        await insert_subject(session, b)
        await insert_particle(session, p)
        await session.commit()
    return a.id, b.id, p.id


class TestGraph:
    def test_missing_scope_is_422(self, client: TestClient) -> None:
        # Unscoped requests are rejected (the anti-hairball invariant): scope
        # is a required query param, so FastAPI validation 422s its absence.
        assert client.get("/graph").status_code == 422

    def test_subject_scope_without_selector_is_422(self, client: TestClient) -> None:
        resp = client.get("/graph", params={"scope": "subject"})
        assert resp.status_code == 422
        assert "subject_id" in resp.text

    def test_query_scope_without_selector_is_422(self, client: TestClient) -> None:
        resp = client.get("/graph", params={"scope": "query"})
        assert resp.status_code == 422
        assert "requires q" in resp.text

    def test_cross_scope_selector_is_422(self, client: TestClient) -> None:
        resp = client.get("/graph", params={"scope": "subject", "subject_id": "s", "q": "extra"})
        assert resp.status_code == 422

    def test_scope_requires_its_selector(self, client: TestClient) -> None:
        # Every scope 422s without its own selector (closed the two
        # formerly-deferred ones — they now validate like the v0 pair).
        for scope in ("subject", "query", "inconsistency", "projection"):
            resp = client.get("/graph", params={"scope": scope})
            assert resp.status_code == 422, scope
            assert "requires" in resp.text

    def test_foreign_selector_rejected(self, client: TestClient) -> None:
        resp = client.get(
            "/graph",
            params={"scope": "inconsistency", "inconsistency_id": "x", "q": "y"},
        )
        assert resp.status_code == 422
        assert "does not take" in resp.text

    def test_inconsistency_scope_renders_evidence(self, client: TestClient) -> None:
        inc_id, winner_id, loser_id = _run_async(_add_conflict_trio())
        resp = client.get("/graph", params={"scope": "inconsistency", "inconsistency_id": inc_id})
        assert resp.status_code == 200
        data = resp.json()
        assert data["scope_type"] == "inconsistency"
        assert data["scope_ref"] == inc_id
        # Anchor + both disputants render, highlighted, with true statuses —
        # including the quarantined loser an ordinary render never shows.
        for pid in (inc_id, winner_id, loser_id):
            assert data["particles"][pid]["retrieval_hit"] is True
        assert data["particles"][loser_id]["status"] == "PROVENANCE_STALE"

    def test_unknown_inconsistency_is_404(self, client: TestClient) -> None:
        resp = client.get(
            "/graph",
            params={"scope": "inconsistency", "inconsistency_id": str(uuid.uuid4())},
        )
        assert resp.status_code == 404
        assert "unknown inconsistency id" in resp.text

    def test_unknown_manifest_is_404(self, client: TestClient) -> None:
        resp = client.get(
            "/graph",
            params={"scope": "projection", "manifest": "/nonexistent/m.yaml", "section": "x"},
        )
        assert resp.status_code == 404
        assert "unknown manifest" in resp.text


class TestGraphProjectionManifest:
    """Security review 2026-10-24-2, P1 (and K5's /graph half): GET /graph's
    projection scope reads no file on the engine host outside graph.manifest_root,
    and its answer says nothing about the files it refused."""

    _SENTINEL = "SENTINEL-0123abcd"

    def _get(self, client: TestClient, manifest: str) -> Any:
        return client.get(
            "/graph", params={"scope": "projection", "manifest": manifest, "section": "x"}
        )

    def _plant(self, tmp_path: Path) -> Path:
        # A YAML mapping shaped like a CLI credential file on the engine host.
        target = tmp_path / "hosts.yml"
        target.write_text(f"oauth_token: {self._SENTINEL}\n")
        return target

    def _root(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        from particles.config import get_config

        root = tmp_path / "manifests"
        root.mkdir()
        (root / "m.yaml").write_text(
            "name: t\nsections:\n  - title: T\n    region: t\n    tags: [none-such]\n"
        )
        monkeypatch.setattr(get_config().graph, "manifest_root", str(root))
        return root

    def test_no_root_refuses_every_path_alike(self, client: TestClient, tmp_path: Path) -> None:
        notes = tmp_path / "notes.txt"
        notes.write_text("just text\n")
        responses = [
            self._get(client, str(path))
            for path in (tmp_path / "absent.yml", notes, tmp_path, self._plant(tmp_path))
        ]
        assert {r.status_code for r in responses} == {404}
        assert len({r.json()["detail"] for r in responses}) == 1
        assert all(self._SENTINEL not in r.text for r in responses)

    def test_a_root_reads_only_under_itself(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._root(tmp_path, monkeypatch)
        planted = self._plant(tmp_path)
        for name in (str(planted), "../hosts.yml", "absent.yml", "."):
            resp = self._get(client, name)
            assert resp.status_code == 404, (name, resp.text)
            assert resp.json()["detail"] == f"unknown manifest: {name!r}"

    def test_an_invalid_manifest_under_the_root_echoes_nothing(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._root(tmp_path, monkeypatch)
        (root / "creds.json").write_text(
            f'{{"name": "ok", "sections": 3, "token": "{self._SENTINEL}"}}'
        )
        resp = self._get(client, "creds.json")
        # The same answer as a missing name (security review 2026-10-25, Q43).
        assert resp.status_code == 404
        assert resp.json()["detail"] == "unknown manifest: 'creds.json'"
        assert self._SENTINEL not in resp.text

    def test_a_root_that_becomes_broad_after_load_reads_nothing(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Security review 2026-10-25-2, R34: the root is judged again on every read.

        A symlinked root is judged by its target when the config loads; repointed
        at the home directory afterwards, it must admit no manifest there.
        """
        from particles.config import get_config

        home = tmp_path / "home"
        home.mkdir()
        (home / "m.yaml").write_text(
            "name: t\nsections:\n  - title: T\n    region: t\n    tags: [none-such]\n"
        )
        monkeypatch.setenv("HOME", str(home))
        real = tmp_path / "manifests"
        real.mkdir()
        (real / "m.yaml").write_text((home / "m.yaml").read_text())
        link = tmp_path / "root-link"
        link.symlink_to(real)
        monkeypatch.setattr(get_config().graph, "manifest_root", str(link))
        params = {"scope": "projection", "manifest": "m.yaml", "section": "t"}
        control = client.get("/graph", params=params)
        assert control.status_code == 200, control.text  # the real root is read
        link.unlink()
        link.symlink_to(home)
        resp = client.get("/graph", params=params)
        assert resp.status_code == 404
        assert resp.json()["detail"] == "unknown manifest: 'm.yaml'"

    def test_a_missing_and_an_invalid_manifest_answer_alike(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Security review 2026-10-25, Q43: the status does not say which names exist."""
        root = self._root(tmp_path, monkeypatch)
        (root / "exists.txt").write_text("not a manifest: [\n")
        present = self._get(client, "exists.txt")
        absent = self._get(client, "absent.txt")
        assert present.status_code == absent.status_code == 404
        assert present.json()["detail"] == "unknown manifest: 'exists.txt'"
        assert absent.json()["detail"] == "unknown manifest: 'absent.txt'"

    def test_a_name_under_the_root_renders(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._root(tmp_path, monkeypatch)
        resp = client.get(
            "/graph", params={"scope": "projection", "manifest": "m.yaml", "section": "t"}
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["scope_ref"] == "m.yaml#t"

    def test_a_remote_bearer_gets_no_host_file_either(
        self, api_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PARTICLES_API_KEY", "real-secret")
        from particles.config import get_config

        monkeypatch.setattr(get_config().api, "bind_host", "0.0.0.0")
        remote = TestClient(app, base_url="http://engine.example:8000", client=("10.0.0.7", 5000))
        remote.headers["Authorization"] = "Bearer real-secret"
        self._root(tmp_path, monkeypatch)
        resp = self._get(remote, str(self._plant(tmp_path)))
        assert resp.status_code == 404
        assert self._SENTINEL not in resp.text

    def test_unknown_store_is_404(self, client: TestClient) -> None:
        resp = client.get("/graph", params={"scope": "subject", "subject_id": "s", "store": "nope"})
        assert resp.status_code == 404
        assert "nope" in resp.text

    def test_unknown_subject_is_404(self, client: TestClient) -> None:
        resp = client.get("/graph", params={"scope": "subject", "subject_id": str(uuid.uuid4())})
        assert resp.status_code == 404
        assert "unknown subject" in resp.text

    def test_subject_scope_renders_graphdata(self, client: TestClient) -> None:
        a_id, b_id, pid = _run_async(_seed_graph_pair())
        resp = client.get("/graph", params={"scope": "subject", "subject_id": a_id})
        assert resp.status_code == 200
        data = resp.json()
        assert data["scope_type"] == "subject"
        assert data["scope_ref"] == a_id
        node_ids = {n["subject_id"] for n in data["nodes"]}
        assert {a_id, b_id} <= node_ids
        assert any(e["particle_id"] == pid for e in data["edges"])
        # Epistemics are server-computed and ride the payload (
        # the client only renders).
        assert 0.0 < data["particles"][pid]["effective_confidence"] <= 1.0
        assert data["census"]["rendered_subjects"] == len(data["nodes"])

    def test_view_groups_returns_the_overview(self, client: TestClient) -> None:
        a_id, b_id, _pid = _run_async(_seed_graph_pair())
        resp = client.get(
            "/graph", params={"scope": "subject", "subject_id": a_id, "view": "groups"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["view"] == "groups"
        assert [n["subject_id"] for n in data["nodes"]] == [a_id]
        assert [(g["kind"], g["part"], g["member_count"]) for g in data["groups"]] == [
            ("ungrouped", b_id, 1)
        ]
        assert data["census"]["grouped_subjects"] == 1
        # Without view the route answers as it did before.
        plain = client.get("/graph", params={"scope": "subject", "subject_id": a_id}).json()
        assert plain["view"] == "subjects" and plain["groups"] == []
        assert {n["subject_id"] for n in plain["nodes"]} == {a_id, b_id}

    def test_part_opens_one_part_and_refuses_a_stranger(self, client: TestClient) -> None:
        a_id, b_id, pid = _run_async(_seed_graph_pair())
        base = {"scope": "subject", "subject_id": a_id}
        resp = client.get("/graph", params={**base, "part": b_id, "part_kind": "group"})
        assert resp.status_code == 200
        data = resp.json()
        assert {n["subject_id"] for n in data["nodes"]} == {a_id, b_id}
        assert pid in data["particles"]
        assert data["groups"][0]["kind"] == "ungrouped"
        assert any(
            "was in a group and is now in the ungrouped part" in x for x in data["disclosures"]
        )
        stranger = client.get("/graph", params={**base, "part": str(uuid.uuid4())})
        assert stranger.status_code == 422
        assert "names no subject one hop" in stranger.text

    def test_members_and_notices_ride_the_route(self, client: TestClient) -> None:
        """``members`` is validated and passed on, and every line of
        ``disclosures`` comes back classified in ``notices``."""
        a_id, b_id, _pid = _run_async(_seed_graph_pair())
        base = {"scope": "subject", "subject_id": a_id}
        opened = client.get("/graph", params={**base, "part": b_id, "members": "all"})
        assert opened.status_code == 200
        data = opened.json()
        group = data["groups"][0]
        assert [m["subject_id"] for m in group["members"]] == [b_id]
        assert group["members"][0]["unread"] is False
        assert group["caption"].startswith("linked only to ")
        assert [n["text"] for n in data["notices"]] == data["disclosures"]
        assert data["notices"][0]["kind"] == "scope" and data["notices"][0]["short"] is None
        bogus = client.get("/graph", params={**base, "part": b_id, "members": "bogus"})
        assert bogus.status_code == 422 and "members" in bogus.text
        # A render that is not a neighbourhood view carries notices too, and
        # none of them is a scope notice.
        plain = client.get("/graph", params=base).json()
        assert [n["text"] for n in plain["notices"]] == plain["disclosures"]
        assert not [n for n in plain["notices"] if n["kind"] == "scope"]

    def test_view_and_part_are_validated(self, client: TestClient) -> None:
        a_id, b_id, _pid = _run_async(_seed_graph_pair())
        base = {"scope": "subject", "subject_id": a_id}
        for params, needle in (
            ({**base, "view": "bogus"}, "view"),
            ({**base, "part": b_id, "part_kind": "bogus"}, "part_kind"),
            ({**base, "view": "groups", "hops": 2}, "at one hop"),
            ({**base, "part": b_id, "depth": 3}, "depth"),
            ({**base, "depth": 2}, "pass part with it"),
            ({**base, "part": b_id, "depth": 2, "view": "groups"}, "no third level"),
            ({**base, "part_kind": "group"}, "pass part with it"),
            ({"scope": "query", "q": "alpha", "view": "groups"}, "subject scope only"),
        ):
            resp = client.get("/graph", params=params)
            assert resp.status_code == 422, params
            assert needle in resp.text, params
        # A part has two views. One with no groups of its own
        # answers with its subjects and a note, never an error.
        asked = client.get("/graph", params={**base, "view": "groups", "part": b_id})
        assert asked.status_code == 200
        body = asked.json()
        assert body["view"] == "subjects" and body["enclosing"] is None
        assert "no groups of its own" in body["disclosures"][-1]
        assert body["groups"][0]["member_links"] == 0

    def test_graph_shares_the_rate_limit_budget(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_API_RATE_LIMIT_PER_MINUTE", "1")
        reset_config()
        # Spend the host's single token on /reindex (no LLM); /graph is then
        # throttled before any embedding work (same posture as /query).
        assert client.post("/reindex", json={"include_failed": False}).status_code == 200
        resp = client.get("/graph", params={"scope": "subject", "subject_id": "s"})
        assert resp.status_code == 429


# ---------------------------------------------------------------------------
# In-app rate limiter (security review F6) — token bucket on the
# LLM/embedding-driving endpoints, keyed on the real client host. Driven via
# /reindex on an empty store, which returns 200 WITHOUT any LLM call.
# ---------------------------------------------------------------------------


class TestRateLimit:
    def _set_rate(self, monkeypatch: pytest.MonkeyPatch, value: int) -> None:
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_API_RATE_LIMIT_PER_MINUTE", str(value))
        reset_config()  # reset hook clears the bucket state too

    def test_throttled_past_threshold(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._set_rate(monkeypatch, 1)
        first = client.post("/reindex", json={"include_failed": False})
        assert first.status_code == 200  # consumes the one token
        second = client.post("/reindex", json={"include_failed": False})
        assert second.status_code == 429
        assert second.headers.get("Retry-After") == "60"

    def test_disabled_when_zero(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        self._set_rate(monkeypatch, 0)
        for _ in range(5):
            resp = client.post("/reindex", json={"include_failed": False})
            assert resp.status_code == 200

    def test_query_shares_the_per_host_budget(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._set_rate(monkeypatch, 1)
        # Spend the host's single token on /reindex (no LLM), then /query is
        # throttled before its paid embedding+completion ever runs.
        assert client.post("/reindex", json={"include_failed": False}).status_code == 200
        resp = client.post("/query", json={"question": "anything"})
        assert resp.status_code == 429

    @pytest.mark.parametrize(
        ("path", "body"),
        [
            (
                "/particles/assert",
                {"content": "c", "subject_names": ["S"], "confidence": 0.5},
            ),
            (
                "/particles/supersede",
                {
                    "supersedes_id": "p-missing",
                    "content": "c",
                    "subject_names": ["S"],
                    "confidence": 0.5,
                },
            ),
        ],
    )
    def test_agent_ladder_writes_share_the_budget(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        path: str,
        body: dict[str, object],
    ) -> None:
        # Security review 2026-10-24, N10: the ladder's probes call the model.
        self._set_rate(monkeypatch, 1)
        assert client.post("/reindex", json={"include_failed": False}).status_code == 200
        assert client.post(path, json=body).status_code == 429

    def test_operator_supersede_shares_the_budget(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Security review 2026-10-24-2, N10: the operator supersede runs the same
        # ladder as the agent route, with writes enabled so the store gate passes.
        from particles.config import get_config
        from particles.db import DEFAULT_STORE

        monkeypatch.setenv("PARTICLES_API_KEY", "real-secret")
        self._set_rate(monkeypatch, 1)
        get_config().mcp.write.enabled_stores = [DEFAULT_STORE]
        bearer = {"Authorization": "Bearer real-secret"}
        body = {
            "content": "x",
            "subject_names": ["x"],
            "confidence": 0.5,
            "reason": "r",
            "source_excerpt": "x",
        }
        first = client.post("/particles/p-missing/supersede", json=body, headers=bearer)
        assert first.status_code not in (403, 429), first.text
        second = client.post("/particles/p-missing/supersede", json=body, headers=bearer)
        assert second.status_code == 429, second.text

    def test_every_loopback_address_shares_one_bucket(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Security review 2026-10-24-2, P8: a local process can bind any 127/8
        # address, so each one being its own bucket was a fresh allowance.
        self._set_rate(monkeypatch, 1)
        assert client.post("/reindex", json={"include_failed": False}).status_code == 200
        other = TestClient(
            app, base_url="http://127.0.0.1:8000", client=("127.0.0.2", 50000), headers=BEARER
        )
        assert other.post("/reindex", json={"include_failed": False}).status_code == 429

    @pytest.mark.parametrize(
        ("proxy_headers", "forwarded"),
        [
            # A raw uvicorn launch: its default trusts X-Forwarded-For from
            # loopback, so a loopback name is all a caller can claim, and that
            # is the shared bucket.
            (True, ["127.0.0.2", "127.0.0.3"]),
            # `engine serve`: uvicorn reads no proxy header at all.
            (False, ["10.9.9.1", "10.9.9.2"]),
        ],
    )
    def test_forwarded_for_from_loopback_mints_no_bucket(
        self,
        api_db: Path,
        monkeypatch: pytest.MonkeyPatch,
        proxy_headers: bool,
        forwarded: list[str],
    ) -> None:
        from uvicorn.config import Config

        self._set_rate(monkeypatch, 1)
        config = Config(app, host="127.0.0.1", port=8000, proxy_headers=proxy_headers)
        config.load()
        served = TestClient(
            config.loaded_app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5)
        )
        # A dry run: this engine is keyless, so a real reindex is a refused write,
        # while the dry run still draws on the rate limit.
        body = {"include_failed": False, "dry_run": True}
        first = served.post("/reindex", json=body, headers={"X-Forwarded-For": forwarded[0]})
        assert first.status_code == 200, first.text
        second = served.post("/reindex", json=body, headers={"X-Forwarded-For": forwarded[1]})
        assert second.status_code == 429

    def test_semantic_card_lookup_shares_the_budget(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        self._set_rate(monkeypatch, 1)
        monkeypatch.setattr(get_config().curation, "semantic", True)
        assert client.post("/reindex", json={"include_failed": False}).status_code == 200
        assert client.get("/curation/cards/contested:p-missing").status_code == 429

    def test_card_lookup_without_semantic_is_not_throttled(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        self._set_rate(monkeypatch, 1)
        monkeypatch.setattr(get_config().curation, "semantic", False)
        assert client.post("/reindex", json={"include_failed": False}).status_code == 200
        assert client.get("/curation/cards/contested:p-missing").status_code == 404

    def test_structural_lint_is_not_throttled(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._set_rate(monkeypatch, 1)
        # Exhaust the bucket, then a structural-only lint (semantic=False, no LLM)
        # must still pass — only the semantic path is rate-limited.
        assert client.post("/reindex", json={"include_failed": False}).status_code == 200
        resp = client.post("/lint", json={"fix": False, "semantic": False})
        assert resp.status_code == 200
        # The semantic path, by contrast, is gated before run_lint's LLM call.
        assert client.post("/lint", json={"fix": False, "semantic": True}).status_code == 429


# ---------------------------------------------------------------------------
# Security review 2026-10-23 D16 / D17 / D37: paid routes limited, parameters clamped
# ---------------------------------------------------------------------------


class TestPaidRoutesRateLimited:
    @pytest.fixture
    def limited(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        from particles.config import reset_config

        # One request a minute, spent up front on a route that was limited before.
        monkeypatch.setenv("PARTICLES_API_RATE_LIMIT_PER_MINUTE", "1")
        reset_config()
        assert client.post("/reconcile", json={"dry_run": True}).status_code == 200
        return client

    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("post", "/reconcile", {"dry_run": True}),
            ("post", "/curation/rebuild", None),
            ("get", "/particles/p-missing/narrative/synthesis", None),
            ("get", "/curation?semantic=true", None),
            ("post", "/links/suggest", {"mode": "LLM_JUDGE"}),
        ],
    )
    def test_paid_route_429_once_spent(
        self, limited: TestClient, method: str, path: str, body: dict[str, object] | None
    ) -> None:
        resp = getattr(limited, method)(path, **({} if body is None else {"json": body}))
        assert resp.status_code == 429, resp.text

    def test_free_variants_not_limited(self, limited: TestClient) -> None:
        assert limited.get("/curation?semantic=false").status_code == 200
        assert limited.post("/links/suggest", json={"mode": "REPORT"}).status_code == 200


class TestLimitsClamped:
    def test_curation_limit_clamped_to_page_size(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import particles.api.app as app_module
        from particles.config import reset_config

        seen: list[int | None] = []
        real = app_module.build_curation_queue

        async def _spy(session: Any, **kwargs: Any) -> Any:
            seen.append(kwargs["limit"])
            return await real(session, **kwargs)

        monkeypatch.setattr(app_module, "build_curation_queue", _spy)
        monkeypatch.setenv("PARTICLES_MAX_PAGE_SIZE", "5")
        reset_config()
        assert client.get("/curation?limit=1000000").status_code == 200
        assert client.get("/curation").status_code == 200
        assert seen == [5, 5]  # session_size 7, clamped to the 5 cap
        assert client.get("/curation?limit=0").status_code == 422

    def test_corpus_links_suggest_limit_clamped(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import particles.operations.deposit_suggest as suggest_module
        from particles.config import reset_config

        seen: list[int | None] = []
        real = suggest_module.suggest_deposits

        async def _spy(session: Any, **kwargs: Any) -> Any:
            seen.append(kwargs["limit"])
            return await real(session, **kwargs)

        monkeypatch.setattr(suggest_module, "suggest_deposits", _spy)
        monkeypatch.setenv("PARTICLES_MAX_PAGE_SIZE", "5")
        reset_config()
        assert client.post("/corpus/links/suggest", json={"limit": 10**9}).status_code == 200
        assert seen == [5]
        assert client.post("/corpus/links/suggest", json={"limit": 0}).status_code == 422
        assert client.post("/corpus/links/suggest", json={"min_sources": 0}).status_code == 422

    @pytest.mark.parametrize("pace", [0, -5, 601])
    def test_reindex_pace_bounded(self, client: TestClient, pace: int) -> None:
        resp = client.post("/reindex", json={"dry_run": True, "rate_limit_per_minute": pace})
        assert resp.status_code == 422


class TestReadAuthForReads:
    """Security review F2 — ``api.require_auth_for_reads`` gates the read surface.

    The bearer gates the write verbs; the bulk read routes are open
    even when a real ``PARTICLES_API_KEY`` is set. ``require_auth_for_reads=true``
    extends the bearer to those reads. ``/query``, ``/events`` and ``/digest`` are
    gated regardless of the flag. All cases below use a *real* key (the loopback
    dev-key skip is exercised in ``tests/test_auth.py``).
    """

    @staticmethod
    def _real_key(monkeypatch: pytest.MonkeyPatch, *, require_reads: bool) -> None:
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_API_KEY", "prod-secret")
        monkeypatch.setenv(
            "PARTICLES_API_REQUIRE_AUTH_FOR_READS", "true" if require_reads else "false"
        )
        reset_config()

    def test_bulk_read_open_by_default_with_real_key(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Flag false (the default): a bulk read route stays open with a real key
        # and no bearer — the historical posture is preserved unchanged.
        self._real_key(monkeypatch, require_reads=False)
        assert client.get("/particles").status_code == 200
        assert client.get("/quality").status_code == 200

    def test_bulk_read_rejects_without_bearer_when_required(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._real_key(monkeypatch, require_reads=True)
        assert client.get("/particles").status_code == 401
        assert client.get("/quality").status_code == 401
        assert client.get("/subjects").status_code == 401

    def test_bulk_read_rejects_invalid_bearer_when_required(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._real_key(monkeypatch, require_reads=True)
        resp = client.get("/particles", headers={"Authorization": "Bearer wrong"})
        assert resp.status_code == 401

    def test_bulk_read_accepts_valid_bearer_when_required(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._real_key(monkeypatch, require_reads=True)
        resp = client.get("/particles", headers={"Authorization": "Bearer prod-secret"})
        assert resp.status_code == 200

    def test_query_events_digest_gated_regardless_of_flag(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.db import DEFAULT_STORE

        # Crown jewels: the bearer is required even with the flag false. The auth
        # dependency rejects before the handler body, so /query never reaches the
        # paid LLM completion.
        self._real_key(monkeypatch, require_reads=False)
        assert client.get("/events").status_code == 401
        assert client.get("/events/anything").status_code == 401
        assert client.get(f"/digest/{DEFAULT_STORE}").status_code == 401
        assert client.post("/query", json={"question": "x"}).status_code == 401

    def test_crown_jewels_accept_valid_bearer(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.db import DEFAULT_STORE

        self._real_key(monkeypatch, require_reads=False)
        h = {"Authorization": "Bearer prod-secret"}
        assert client.get("/events", headers=h).status_code == 200
        assert client.get(f"/digest/{DEFAULT_STORE}", headers=h).status_code == 200

    def test_dev_key_loopback_keeps_reads_open_even_when_required(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Local dev (dev-key + loopback peer): the flag is moot — the loopback
        # skip applies to the bulk reads and the crown jewels alike.
        from particles.config import reset_config

        monkeypatch.setenv("PARTICLES_API_KEY", "dev-key")
        monkeypatch.setenv("PARTICLES_API_REQUIRE_AUTH_FOR_READS", "true")
        reset_config()
        assert client.get("/particles").status_code == 200
        assert client.get("/events").status_code == 200


# ---------------------------------------------------------------------------
# the writes a thin client routes name their store.
# ---------------------------------------------------------------------------


@pytest.fixture
def other_store(api_db: Path, tmp_path: Path) -> Generator[str, None, None]:
    """A second configured store, ``other``, with its tables created."""
    from particles.config import get_config

    get_config().storage.stores = {"other": f"sqlite+aiosqlite:///{tmp_path / 'other.db'}"}

    async def _create() -> None:
        from particles.db import Base, get_engine

        async with get_engine("other").begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(_create())
    yield "other"

    async def _dispose() -> None:
        from particles.db import get_engine

        await get_engine("other").dispose()

    asyncio.run(_dispose())


def _entry_count(store: str) -> int:
    async def _run() -> int:
        from sqlalchemy import func, select

        from particles.corpus.store import CorpusEntryRow
        from particles.db import session_scope

        async with session_scope(store) as session:
            return int(
                (await session.execute(select(func.count(CorpusEntryRow.entry_id)))).scalar_one()
            )

    return int(_run_async(_run()))


class TestStoreRoutedWrites:
    def test_a_text_deposit_lands_in_the_named_store(
        self, client: TestClient, other_store: str
    ) -> None:
        resp = client.post(
            "/corpus/deposit/text",
            params={"store": other_store},
            json={"text": "Hello.", "deposited_by": "t", "source_type": "CONVERSATION"},
        )
        assert resp.status_code == 200
        assert (_entry_count(other_store), _entry_count("default")) == (1, 0)

    def test_no_handle_still_writes_the_default_store(
        self, client: TestClient, other_store: str
    ) -> None:
        resp = client.post(
            "/corpus/deposit/text",
            json={"text": "Hello.", "deposited_by": "t", "source_type": "CONVERSATION"},
        )
        assert resp.status_code == 200
        assert (_entry_count(other_store), _entry_count("default")) == (0, 1)

    @pytest.mark.parametrize(
        ("path", "body"),
        [
            ("/corpus/deposit/text", {"text": "x", "deposited_by": "t"}),
            ("/session-exposures", {"session_id": "s", "action": "full", "beliefs": []}),
            ("/particles/retract", {"particle_id": "p", "reason": "r"}),
        ],
    )
    def test_an_unknown_store_is_404(
        self, client: TestClient, path: str, body: dict[str, Any]
    ) -> None:
        resp = client.post(path, params={"store": "nope"}, json=body)
        assert resp.status_code == 404
        assert "Unknown store" in resp.json()["detail"]

    def test_a_belief_write_is_gated_on_the_named_store(
        self, client: TestClient, other_store: str, belief_writes_enabled: None
    ) -> None:
        body = {
            "content": "The deploy key rotates monthly.",
            "subject_names": ["deploy key"],
            "confidence": 0.9,
            "source_excerpt": "it rotates monthly",
        }
        # Only the default store is write-enabled.
        refused = client.post("/particles/assert", params={"store": other_store}, json=body)
        assert refused.status_code == 403
        assert repr(other_store) in refused.json()["detail"]

        from particles.config import get_config

        get_config().mcp.write.enabled_stores = [other_store]
        resp = client.post("/particles/assert", params={"store": other_store}, json=body)
        assert resp.status_code == 200, resp.text
        assert _entry_count(other_store) == 1 and _entry_count("default") == 0


# ---------------------------------------------------------------------------
# POST /memory/projection/{store}
# ---------------------------------------------------------------------------

_MEMORY_MANIFEST = {
    "name": "memory-index",
    "sections": [{"title": "Memory index", "render": "bullets", "top_k": 60}],
}


async def _add_embedded_particle(content: str) -> None:
    """An ACTIVE particle with an embedding, which the projection selects from."""
    import numpy as np

    from particles.db import session_scope
    from particles.store.particle_store import insert_particle

    p = Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
    )
    emb = (np.ones(4, dtype=np.float32) / 2.0).tolist()
    async with session_scope() as session:
        await insert_particle(session, p, emb)
        await session.commit()


class TestMemoryProjectionEndpoint:
    def test_renders_the_region_with_its_hash(self, client: TestClient) -> None:
        import hashlib

        _run_async(_add_embedded_particle("The deploy runs nightly."))
        resp = client.post("/memory/projection/default", json={"manifest": _MEMORY_MANIFEST})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert "- The deploy runs nightly." in body["body"]
        assert body["content_hash"] == hashlib.sha256(body["body"].encode("utf-8")).hexdigest()
        assert body["fold_verdicts"] == {}

    def test_an_observer_project_adds_the_trailer(self, client: TestClient) -> None:
        resp = client.post(
            "/memory/projection/default",
            json={"manifest": _MEMORY_MANIFEST, "observer_project": "-proj"},
        )
        assert resp.status_code == 200
        assert resp.json()["body"].rstrip().endswith("-->")
        assert "<!-- observer: project -proj" in resp.json()["body"]

    def test_an_unknown_fold_target_is_not_extracted(self, client: TestClient) -> None:
        uri = "file:///home/u/.claude/projects/-p/memory/topic.md"
        resp = client.post(
            "/memory/projection/default",
            json={"manifest": _MEMORY_MANIFEST, "fold_targets": [uri]},
        )
        assert resp.json()["fold_verdicts"] == {uri: "not-extracted"}

    def test_a_file_section_is_422(self, client: TestClient) -> None:
        manifest = {**_MEMORY_MANIFEST, "sections": [{"block": "intro.md"}]}
        resp = client.post("/memory/projection/default", json={"manifest": manifest})
        assert resp.status_code == 422
        assert "file section" in resp.json()["detail"]

    def test_an_unknown_store_is_404(self, client: TestClient) -> None:
        resp = client.post("/memory/projection/nope", json={"manifest": _MEMORY_MANIFEST})
        assert resp.status_code == 404


class TestNoThirdPartyScriptPages:
    """Security review 2026-10-24, N7: /docs and /redoc loaded CDN scripts on the engine origin."""

    @pytest.mark.parametrize("path", ["/docs", "/redoc", "/docs/oauth2-redirect"])
    def test_interactive_docs_pages_are_not_served(self, client: TestClient, path: str) -> None:
        resp = client.get(path)
        assert resp.status_code == 404
        assert "cdn.jsdelivr.net" not in resp.text

    def test_the_schema_is_still_served(self, client: TestClient) -> None:
        assert client.get("/openapi.json").json()["info"]["title"] == "Particles API"


# --- GET /particles/{id} resolves an id prefix and the p- display form ------
# The local backend resolves a prefix (LocalBackend.particle_detail) and the
# MCP particle_show tool documents one. Over the engine the tool sent the
# prefix to this route verbatim, which looked it up exactly, so every prefix
# and every p-XXXXXXXX id printed in MEMORY.md answered "not found".


@pytest.fixture
def prefix_client(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Generator[Any, None, None]:
    """A keyed engine over a file store with its tables created."""
    import particles._orm_modules  # noqa: F401
    from particles.config import reset_config
    from particles.db import Base, get_engine

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("PARTICLES_BLOB_DIR", str(tmp_path / "blobs"))
    reset_config()

    async def create() -> None:
        async with get_engine().begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(create())
    yield keyed_engine_client(monkeypatch)


def _prefix_seed(*ids: str) -> None:
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle
    from tests._observer_scope import source

    async def run() -> None:
        async with session_scope() as session:
            for pid in ids:
                entry_id, snapshot_id = await source(session, f"src {pid[:8]}", ["web"])
                await insert_particle(
                    session,
                    Particle(
                        id=pid,
                        content=f"Claim {pid}.",
                        confidence=Confidence(
                            value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                        ),
                        uncertainty_nature=UncertaintyNature.EPISTEMIC,
                        asserted_by="test",
                        provenance=[
                            ProvenanceRef(
                                type=ProvenanceRefType.SOURCE,
                                corpus_entry_id=entry_id,
                                snapshot_id=snapshot_id,
                            )
                        ],
                    ),
                    None,
                )
            await session.commit()

    asyncio.run(run())


PREFIX_PID = "724db7b8-0000-4000-8000-000000000001"


@pytest.mark.parametrize(
    "form",
    [PREFIX_PID, PREFIX_PID[:8], f"p-{PREFIX_PID[:8]}", f"p:{PREFIX_PID[:12]}", f"p-{PREFIX_PID}"],
)
def test_an_id_prefix_or_display_form_resolves(prefix_client: Any, form: str) -> None:
    _prefix_seed(PREFIX_PID)
    resp = prefix_client.get(f"/particles/{form}")
    assert resp.status_code == 200
    assert resp.json()["id"] == PREFIX_PID


def test_an_unknown_prefix_is_404(prefix_client: Any) -> None:
    _prefix_seed(PREFIX_PID)
    assert prefix_client.get("/particles/ffffffff").status_code == 404


def test_a_prefix_under_eight_characters_is_not_searched(prefix_client: Any) -> None:
    _prefix_seed(PREFIX_PID)
    assert prefix_client.get("/particles/724db7b").status_code == 404


def test_an_ambiguous_prefix_is_404(prefix_client: Any) -> None:
    other = "724db7b8-0000-4000-8000-000000000002"
    _prefix_seed(PREFIX_PID, other)
    assert prefix_client.get("/particles/724db7b8").status_code == 404
    assert prefix_client.get(f"/particles/{other}").json()["id"] == other


def test_like_wildcards_in_the_id_match_literally(prefix_client: Any) -> None:
    _prefix_seed(PREFIX_PID)
    assert prefix_client.get("/particles/724db7b_").status_code == 404
    assert prefix_client.get("/particles/724db7%25").status_code == 404


def test_the_source_route_resolves_a_prefix(prefix_client: Any) -> None:
    _prefix_seed(PREFIX_PID)
    assert prefix_client.get(f"/particles/p-{PREFIX_PID[:8]}/source").status_code == 200
    assert prefix_client.get("/particles/ffffffff/source").status_code == 404
