# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The history log and its feed.

Acceptance 1 (every writer is seen), 3 (monotonic), 4 (late fact), 6
(backends and states), 7 (scope) and 9 (redaction) run on stores built with
``create_all``, which installs the same triggers migration 069 does; the DDL
agreement test pins that. Acceptance 5 (reproducible backfill) drives the real
migration in ``tests/test_migration_069_history_log.py``. Acceptance 2
(append-only) is the static scan in ``tests/test_history_log_append_only.py``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import uuid
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from particles.api import _keys
from particles.api._keys import Role
from particles.api.app import _HISTORY_SCOPE_REFUSAL
from particles.config import get_config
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
from particles.core.status import Status, StatusReason
from particles.store.event_store import EventRefKind, OperatorEventType, record_event
from particles.store.history_log import HISTORY_DDL, HISTORY_TRIGGERS, read_history
from particles.store.particle_store import (
    insert_particle,
    set_supersedes_if_unset,
    update_particle_status,
)
from particles.store.subject_store import (
    SubjectRow,
    delete_subject,
    insert_subject,
    replace_subject_links,
)
from tests._engine_client import keyed_engine_client

MIGRATION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "069_history_log.py"


def _particle(
    *, entry_id: str | None = None, subject_ids: list[str] | None = None, **kwargs: Any
) -> Particle:
    provenance = (
        [ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id)] if entry_id else []
    )
    return Particle(
        content=f"A claim {uuid.uuid4()}.",
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        provenance=provenance,
        subject_ids=subject_ids or [],
        **kwargs,
    )


async def _head(session: AsyncSession) -> int:
    return int(
        (await session.execute(text("SELECT coalesce(max(seq), 0) FROM history_log"))).scalar_one()
    )


async def _kinds_since(session: AsyncSession, seq: int) -> list[tuple[str, str | None, str | None]]:
    await session.flush()
    return [
        (c.kind, c.particle_id, c.subject_id)
        for c in await read_history(session, after=seq, limit=1000)
    ]


async def _add_entry(session: AsyncSession) -> str:
    from particles.corpus.store import CorpusEntryRow, SnapshotRow

    entry = CorpusEntry(
        entry_id=str(uuid.uuid4()),
        source_type="WEB_PAGE",
        uri_r=f"https://example.test/{uuid.uuid4()}",
        deposited_by="test",
    )
    snap = Snapshot(
        snapshot_id=str(uuid.uuid4()),
        captured_at=datetime.now(UTC),
        content_hash="a" * 64,
        extraction_status=ExtractionStatus.COMPLETE,
        warc_record_type=WarcRecordType.RESPONSE,
    )
    session.add(CorpusEntryRow.from_model(entry))
    session.add(SnapshotRow.from_model(snap, entry.entry_id))
    await session.flush()
    return entry.entry_id


# ---------------------------------------------------------------------------
# The trigger DDL create_all installs is the migration's
# ---------------------------------------------------------------------------


def test_create_all_ddl_matches_migration_069() -> None:
    spec = importlib.util.spec_from_file_location("migration_069", MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._HISTORY_DDL == HISTORY_DDL
    assert module._TRIGGERS == HISTORY_TRIGGERS


# ---------------------------------------------------------------------------
# Acceptance 1: every writer is seen, once, in write order
# ---------------------------------------------------------------------------


async def test_create_all_makes_seq_autoincrement(db_session: AsyncSession) -> None:
    ddl = (
        await db_session.execute(
            text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'history_log'")
        )
    ).scalar_one()
    assert "AUTOINCREMENT" in ddl


async def test_every_writer_is_seen_once_in_write_order(db_session: AsyncSession) -> None:
    s = db_session
    entry_id = await _add_entry(s)

    seq = await _head(s)
    p1 = _particle(entry_id=entry_id)
    await insert_particle(s, p1)
    assert await _kinds_since(s, seq) == [("asserted", p1.id, None)]
    (row,) = await read_history(s, after=seq, limit=10)
    assert row.value == {
        "asserted_by": "test",
        "asserted_at": row.value["asserted_at"] if row.value else None,
        "supersedes": None,
        "born_retired": False,
        "source_entry_id": entry_id,
    }
    assert row.principal == "test"

    seq = await _head(s)
    await update_particle_status(s, p1.id, Status.RETRACTED, StatusReason.SOURCE_RETRACTED)
    changes = await read_history(s, after=seq, limit=10)
    assert [(c.kind, c.particle_id) for c in changes] == [("status_changed", p1.id)]
    assert changes[0].value is not None
    assert changes[0].value["status"] == "RETRACTED"
    assert changes[0].value["reason"] == StatusReason.SOURCE_RETRACTED.value
    assert changes[0].value["retired_at"] is not None

    # A backfilled retired_at, as a sweep writes it.
    p2 = _particle()
    await insert_particle(s, p2)
    seq = await _head(s)
    await s.execute(
        text("UPDATE particles SET retired_at = '2026-01-01 00:00:00.000000' WHERE id = :id"),
        {"id": p2.id},
    )
    assert await _kinds_since(s, seq) == [("status_changed", p2.id, None)]

    # The write-once pointer fill.
    p3 = _particle()
    await insert_particle(s, p3)
    seq = await _head(s)
    assert await set_supersedes_if_unset(s, p3.id, p1.id)
    assert await _kinds_since(s, seq) == [("pointer_set", p3.id, None)]

    seq = await _head(s)
    subject = Subject(canonical_name="Old name", asserted_by="test")
    await insert_subject(s, subject)
    assert await _kinds_since(s, seq) == [("subject_created", None, subject.id)]

    # A link change through compare-and-set.
    seq = await _head(s)
    await replace_subject_links(s, p3.id, [], [subject.id])
    assert await _kinds_since(s, seq) == [("linked", p3.id, subject.id)]
    seq = await _head(s)
    await replace_subject_links(s, p3.id, [subject.id], [])
    assert await _kinds_since(s, seq) == [("unlinked", p3.id, subject.id)]

    seq = await _head(s)
    row_obj = await s.get(SubjectRow, subject.id)
    assert row_obj is not None
    row_obj.canonical_name = "New name"
    await s.flush()
    changes = await read_history(s, after=seq, limit=10)
    assert [(c.kind, c.value) for c in changes] == [
        ("renamed", {"old": "Old name", "new": "New name"})
    ]

    seq = await _head(s)
    await delete_subject(s, subject.id, actor="test")
    kinds = [k for k, _, _ in await _kinds_since(s, seq)]
    # The delete records its own operator event beside the row it removes.
    assert sorted(kinds) == ["operator_event", "subject_deleted"]

    seq = await _head(s)
    event = await record_event(
        s,
        actor="test",
        event_type=OperatorEventType.PARTICLE_RETRACTED,
        refs=[(EventRefKind.PARTICLE, p1.id)],
        payload={"note": "text the log never copies"},
    )
    changes = await read_history(s, after=seq, limit=10)
    assert [(c.kind, c.event_id) for c in changes] == [("operator_event", event.event_id)]
    assert changes[0].value == {
        "type": OperatorEventType.PARTICLE_RETRACTED.value,
        "refs": [{"kind": EventRefKind.PARTICLE.value, "id": p1.id}],
    }
    assert changes[0].principal == "test"

    seq = await _head(s)
    born = _particle(status=Status.INCONSISTENCY, born_retired=True)
    await insert_particle(s, born)
    changes = await read_history(s, after=seq, limit=10)
    assert [c.kind for c in changes] == ["asserted", "status_changed"]
    assert changes[0].value is not None and changes[0].value["born_retired"] is True


async def test_an_unchanged_update_writes_no_row(db_session: AsyncSession) -> None:
    p = _particle()
    await insert_particle(db_session, p)
    seq = await _head(db_session)
    await db_session.execute(
        text("UPDATE particles SET status = status, supersedes = supersedes, tags_json = '[]'")
    )
    assert await _kinds_since(db_session, seq) == []


# ---------------------------------------------------------------------------
# Acceptance 3 and 4: monotonic time, and a late fact after the cursor
# ---------------------------------------------------------------------------


async def test_recorded_at_never_decreases_when_the_clock_steps_back(
    db_session: AsyncSession,
) -> None:
    # A row written while the clock ran a year ahead; the clock has since
    # stepped back to now.
    ahead = "2099-01-01 00:00:00.000000"
    await db_session.execute(
        text("INSERT INTO history_log (recorded_at, kind) VALUES (:t, 'operator_event')"),
        {"t": ahead},
    )
    seq = await _head(db_session)
    await insert_subject(db_session, Subject(canonical_name="After the step", asserted_by="t"))
    await db_session.flush()
    (change,) = await read_history(db_session, after=seq, limit=10)
    assert change.recorded_at >= datetime(2099, 1, 1, tzinfo=UTC)


async def test_a_late_retired_at_appears_after_the_readers_cursor(
    db_session: AsyncSession,
) -> None:
    p = _particle()
    await insert_particle(db_session, p)
    await update_particle_status(db_session, p.id, Status.RETRACTED)
    await db_session.execute(
        text("UPDATE particles SET retired_at = NULL WHERE id = :id"), {"id": p.id}
    )
    cursor = await _head(db_session)

    # The fact is dated before the cursor's rows, and recorded after them.
    await db_session.execute(
        text("UPDATE particles SET retired_at = '2020-01-01 00:00:00.000000' WHERE id = :id"),
        {"id": p.id},
    )
    changes = await read_history(db_session, after=cursor, limit=10)
    assert [(c.kind, c.particle_id) for c in changes] == [("status_changed", p.id)]
    assert changes[0].seq > cursor
    assert changes[0].value is not None
    assert changes[0].value["retired_at"].startswith("2020-01-01")


# ---------------------------------------------------------------------------
# Acceptance 9: a hard delete redacts only purged Subjects' names
# ---------------------------------------------------------------------------


async def _log_rows(session: AsyncSession) -> list[tuple[Any, ...]]:
    return list(
        (
            await session.execute(
                text(
                    "SELECT seq, recorded_at, kind, particle_id, subject_id, event_id, value_json "
                    "FROM history_log ORDER BY seq"
                )
            )
        ).all()
    )


async def test_hard_delete_nulls_purged_subjects_names_and_nothing_else(
    db_session: AsyncSession,
) -> None:
    from particles.operations.corpus_delete import delete_entry

    s = db_session
    doomed_entry = await _add_entry(s)
    kept_entry = await _add_entry(s)
    orphaned = Subject(canonical_name="Private name", asserted_by="test")
    kept = Subject(canonical_name="Public name", asserted_by="test")
    await insert_subject(s, orphaned)
    await insert_subject(s, kept)
    renamed = await s.get(SubjectRow, orphaned.id)
    assert renamed is not None
    renamed.canonical_name = "Private name, renamed"
    doomed = _particle(entry_id=doomed_entry, subject_ids=[orphaned.id, kept.id])
    survivor = _particle(entry_id=kept_entry, subject_ids=[kept.id])
    await insert_particle(s, doomed)
    await insert_particle(s, survivor)
    successor = _particle(entry_id=kept_entry, supersedes=survivor.id)
    await insert_particle(s, successor)
    await s.flush()
    before = await _log_rows(s)

    await delete_entry(s, doomed_entry, actor="test")
    await s.flush()
    after = await _log_rows(s)

    # Every row that existed keeps its seq, time, kind and ids.
    assert [r[:6] for r in after[: len(before)]] == [r[:6] for r in before]
    changed = [
        (old, new) for old, new in zip(before, after[: len(before)], strict=True) if old != new
    ]
    assert {(new[2], new[4]) for _, new in changed} == {
        ("subject_created", orphaned.id),
        ("renamed", orphaned.id),
    }
    for old, new in changed:
        old_value, new_value = json.loads(old[6]), json.loads(new[6])
        assert set(old_value) == set(new_value)
        assert all(v is None for v in new_value.values())
    # The kept Subject's name is untouched.
    kept_created = [r for r in after if r[2] == "subject_created" and r[4] == kept.id]
    assert json.loads(kept_created[0][6]) == {"name": "Public name"}

    # A replay still finds the delete, the deleted entry's rows and the survivors.
    replay = await read_history(s, after=0, limit=1000)
    assert any(
        c.kind == "operator_event"
        and c.value is not None
        and c.value["type"] == OperatorEventType.CORPUS_ENTRY_DELETED.value
        for c in replay
    )
    assert [
        c.particle_id
        for c in replay
        if c.kind == "asserted" and c.value and c.value["source_entry_id"] == doomed_entry
    ] == [doomed.id]
    assert ("deleted", doomed.id) in {(c.kind, c.particle_id) for c in replay}
    assert ("subject_deleted", orphaned.id) in {(c.kind, c.subject_id) for c in replay}
    successor_row = [c for c in replay if c.kind == "asserted" and c.particle_id == successor.id]
    assert successor_row[0].value is not None
    assert successor_row[0].value["supersedes"] == survivor.id


async def test_prune_orphans_redacts_the_names_it_purges(db_session: AsyncSession) -> None:
    from particles.operations.corpus_delete import purge_orphan_subjects

    s = db_session
    orphan = Subject(canonical_name="Left behind", asserted_by="test")
    linked = Subject(canonical_name="Still linked", asserted_by="test")
    await insert_subject(s, orphan)
    await insert_subject(s, linked)
    await insert_particle(s, _particle(subject_ids=[linked.id]))
    await s.flush()

    # The whole-store sweep `corpus prune-orphans` runs.
    removed, _ = await purge_orphan_subjects(s, None)
    await s.flush()

    assert removed == 1
    names = {r[4]: json.loads(r[6]) for r in await _log_rows(s) if r[2] == "subject_created"}
    assert names[orphan.id] == {"name": None}
    assert names[linked.id] == {"name": "Still linked"}


# ---------------------------------------------------------------------------
# The feed: paging, scope, backends and states (acceptance 6 and 7)
# ---------------------------------------------------------------------------


def _seed(n_subjects: int, store: str = "default") -> list[str]:
    async def go() -> list[str]:
        from particles.db import get_engine, session_scope

        ids = []
        try:
            async with session_scope(store) as session:
                for i in range(n_subjects):
                    subject = Subject(canonical_name=f"Subject {i}", asserted_by="test")
                    await insert_subject(session, subject)
                    ids.append(subject.id)
                p = _particle(subject_ids=ids[:1])
                await insert_particle(session, p)
                ids.append(p.id)
                await session.commit()
        finally:
            await get_engine(store).dispose()
        return ids

    return asyncio.run(go())


def _served_rows() -> list[tuple[Any, ...]]:
    async def go() -> list[tuple[Any, ...]]:
        from particles.db import get_engine, session_scope

        try:
            async with session_scope() as session:
                rows = await session.execute(
                    text(
                        "SELECT r.surface, r.retrieved, b.particle_id FROM served_results r "
                        "LEFT JOIN served_beliefs b ON b.result_id = r.id ORDER BY r.id, b.position"
                    )
                )
                return list(rows.all())
        finally:
            await get_engine().dispose()

    return asyncio.run(go())


@pytest.fixture
def client(cli_db: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return keyed_engine_client(monkeypatch)


class TestFeed:
    def test_pages_from_a_cursor_and_resumes_where_it_left_off(self, client: TestClient) -> None:
        _seed(3)
        first = client.get("/history", params={"limit": 2})
        assert first.status_code == 200, first.text
        body = first.json()
        assert [c["seq"] for c in body["changes"]] == [1, 2]
        assert body["next"] == 2
        rest = client.get("/history", params={"after": body["next"]}).json()
        assert [c["kind"] for c in rest["changes"]] == ["subject_created", "asserted", "linked"]
        assert rest["next"] is None
        assert client.get("/history", params={"after": 99}).json() == {"changes": [], "next": None}

    def test_limit_is_clamped_to_max_page_size(self, client: TestClient) -> None:
        _seed(5)
        get_config().storage.max_page_size = 3
        body = client.get("/history", params={"limit": 100}).json()
        assert len(body["changes"]) == 3
        assert body["next"] == 3

    def test_the_default_page_fits_one_served_result(self, client: TestClient) -> None:
        from particles.store.session_exposure_store import MAX_SERVED_BELIEFS

        _seed(MAX_SERVED_BELIEFS + 10)
        body = client.get("/history").json()
        assert len(body["changes"]) == MAX_SERVED_BELIEFS
        assert body["next"] == MAX_SERVED_BELIEFS

    def test_records_one_served_result_listing_the_beliefs_returned(
        self, client: TestClient
    ) -> None:
        ids = _seed(1)
        assert client.get("/history").status_code == 200
        rows = _served_rows()
        assert [(r[0], r[1], r[2]) for r in rows] == [("http:history", 1, ids[-1])]

    def test_a_keyless_engine_serves_it(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed(1)
        monkeypatch.setenv("PARTICLES_API_KEY", "dev-key")
        bare = TestClient(client.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 1))
        resp = bare.get("/history")
        assert resp.status_code == 200, resp.text
        assert len(resp.json()["changes"]) == 3

    def test_an_observer_project_is_refused_naming_the_deferral(self, client: TestClient) -> None:
        resp = client.get("/history", params={"observer_project": "repo"})
        assert resp.status_code == 400
        assert resp.json()["detail"].endswith(_HISTORY_SCOPE_REFUSAL)

    def test_each_store_has_its_own_log(self, client: TestClient, tmp_path: Path) -> None:
        import particles._orm_modules  # noqa: F401
        from particles.db import Base, get_engine

        get_config().storage.stores = {"other": f"sqlite+aiosqlite:///{tmp_path / 'other.db'}"}

        async def create() -> None:
            engine = get_engine("other")
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            await engine.dispose()

        asyncio.run(create())
        _seed(2)
        _seed(0, store="other")
        default = client.get("/history").json()["changes"]
        other = client.get("/history", params={"store": "other"}).json()["changes"]
        assert len(default) == 4
        assert [c["kind"] for c in other] == ["asserted"]

    def test_an_unmigrated_store_answers_503(self, client: TestClient) -> None:
        async def drop() -> None:
            from particles.db import get_engine

            engine = get_engine()
            async with engine.begin() as conn:
                await conn.execute(text("DROP TABLE history_log"))
            await engine.dispose()

        asyncio.run(drop())
        resp = client.get("/history")
        assert resp.status_code == 503
        assert "particles db init" in resp.text

    def test_a_store_on_another_backend_answers_501(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def postgres_bind(self: AsyncSession, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        monkeypatch.setattr(AsyncSession, "get_bind", postgres_bind)
        resp = client.get("/history")
        assert resp.status_code == 501
        assert "SQLite" in resp.text


class TestBoundKey:
    @pytest.fixture
    def keys_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Generator[Path, None, None]:
        from particles.config import reset_config

        path = tmp_path / "engine-keys.json"
        monkeypatch.setenv("PARTICLES_API_KEYS_FILE", str(path))
        reset_config()
        _keys.reset_key_cache()
        yield path
        _keys.reset_key_cache()
        _keys.forget_key_files()

    def test_a_project_bound_agent_key_is_refused_naming_the_deferral(
        self, client: TestClient, keys_file: Path
    ) -> None:
        bound, _ = _keys.mint(Role.AGENT, "agent:bound", project="repo")
        unbound, _ = _keys.mint(Role.READER, "reader:all")
        resp = client.get("/history", headers={"Authorization": f"Bearer {bound}"})
        assert resp.status_code == 403
        assert resp.json()["detail"].endswith(_HISTORY_SCOPE_REFUSAL)
        ok = client.get("/history", headers={"Authorization": f"Bearer {unbound}"})
        assert ok.status_code == 200, ok.text


# ---------------------------------------------------------------------------
# The log survives a rebuild, and a failed served record never fails the read
# ---------------------------------------------------------------------------


def _log_kinds_sync() -> list[tuple[int, str]]:
    async def go() -> list[tuple[int, str]]:
        from particles.db import get_engine, session_scope

        try:
            async with session_scope() as session:
                rows = await session.execute(text("SELECT seq, kind FROM history_log ORDER BY seq"))
                return [(int(r[0]), str(r[1])) for r in rows.all()]
        finally:
            await get_engine().dispose()

    return asyncio.run(go())


def test_db_init_force_keeps_the_log_and_records_the_wipe(cli_db: Path) -> None:
    from particles.api.cli.db import _db_init_force

    ids = _seed(1)
    before = _log_kinds_sync()
    asyncio.run(_db_init_force())
    after = _log_kinds_sync()
    # Every row survives with its seq, and the wipe's deletions follow them.
    assert after[: len(before)] == before
    wiped = {kind for _, kind in after[len(before) :]}
    assert {"deleted", "unlinked", "subject_deleted"} <= wiped
    assert ids


def test_a_failed_served_record_still_serves_the_page(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import particles.operations.served_results as served_results

    async def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("store is locked")

    monkeypatch.setattr(served_results, "record_served", broken)
    _seed(1)
    resp = client.get("/history")
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["changes"]) == 3
