# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""``GET /history/records``: the records a reader of the history feed needs (§6)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from particles.api import _keys
from particles.api._keys import Role
from particles.api.app import _HISTORY_SCOPE_REFUSAL
from particles.core.schema import (
    Confidence,
    CorpusEntry,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.operations.history_records import LINEAGE_PAYLOAD_KEYS
from particles.store.event_store import EventRefKind, OperatorEventType, record_event
from tests._engine_client import keyed_engine_client


def _seed() -> dict[str, str]:
    async def go() -> dict[str, str]:
        from particles.corpus.store import CorpusEntryRow
        from particles.db import get_engine, session_scope
        from particles.store.particle_store import insert_particle

        try:
            async with session_scope() as session:
                entry = CorpusEntry(
                    entry_id=str(uuid.uuid4()),
                    source_type="WEB_PAGE",
                    uri_r="https://example.test/src",
                    deposited_by="test",
                )
                session.add(CorpusEntryRow.from_model(entry))
                particle = Particle(
                    content="The first wording.",
                    confidence=Confidence(
                        value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                    ),
                    uncertainty_nature=UncertaintyNature.EPISTEMIC,
                    asserted_by="test",
                    provenance=[
                        ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry.entry_id)
                    ],
                )
                await insert_particle(session, particle)
                merged = await record_event(
                    session,
                    actor="cli:links",
                    event_type=OperatorEventType.DUPLICATES_MERGED,
                    refs=[(EventRefKind.PARTICLE, particle.id)],
                    reason="free text the operator typed",
                    payload={"superseded": [particle.id], "survivor": "s1", "note": "private"},
                )
                await session.commit()
                return {
                    "particle": particle.id,
                    "entry": entry.entry_id,
                    "event": merged.event_id,
                }
        finally:
            await get_engine().dispose()

    return asyncio.run(go())


def _served() -> list[tuple[Any, ...]]:
    async def go() -> list[tuple[Any, ...]]:
        from particles.db import get_engine, session_scope

        try:
            async with session_scope() as session:
                rows = await session.execute(
                    text(
                        "SELECT r.surface, r.retrieved, b.particle_id FROM served_results r "
                        "LEFT JOIN served_beliefs b ON b.result_id = r.id ORDER BY r.id"
                    )
                )
                return list(rows.all())
        finally:
            await get_engine().dispose()

    return asyncio.run(go())


@pytest.fixture
def client(cli_db: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return keyed_engine_client(monkeypatch)


def _ask(client: TestClient, **params: Any) -> Any:
    return client.get("/history/records", params={"after": 0, **params})


def test_serves_text_uri_and_only_the_lineage_keys(client: TestClient) -> None:
    ids = _seed()
    resp = _ask(client)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["particles"] == {ids["particle"]: "The first wording."}
    assert body["entries"] == {ids["entry"]: "https://example.test/src"}
    event = body["events"][ids["event"]]
    assert event["event_type"] == "DUPLICATES_MERGED"
    assert event["lineage"] == {"superseded": [ids["particle"]], "survivor": "s1"}
    assert "reason" not in event
    assert "free text the operator typed" not in resp.text


def test_serves_only_the_rows_in_the_range(client: TestClient) -> None:
    _seed()
    head = client.get("/history").json()["changes"][-1]["seq"]
    assert _ask(client, after=head).json() == {
        "particles": {},
        "entries": {},
        "events": {},
        "next": None,
    }
    first = _ask(client, through=1).json()
    assert len(first["particles"]) == 1 and first["events"] == {}


def test_pages_cover_the_range_once_with_one_served_result_each(client: TestClient) -> None:
    _seed()
    whole = _ask(client).json()
    assert whole["next"] is None
    before = len(_served())
    merged: dict[str, dict[str, Any]] = {"particles": {}, "entries": {}, "events": {}}
    pages_with_text, after = 0, 0
    while True:
        page = _ask(client, after=after, limit=1).json()
        pages_with_text += bool(page["particles"])
        for key in merged:
            merged[key].update(page[key])
        if page["next"] is None:
            break
        assert page["next"] > after
        after = page["next"]
    assert merged == {key: whole[key] for key in merged}
    reads = _served()[before:]
    assert len(reads) == pages_with_text
    assert all(retrieved == 1 for _surface, retrieved, _pid in reads)


def test_no_caller_gets_an_events_reason(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance 9: no operator event's free-text reason, keyed caller or keyless."""
    _seed()
    keyed = _ask(client)
    assert keyed.status_code == 200, keyed.text
    monkeypatch.setenv("PARTICLES_API_KEY", "dev-key")
    bare = TestClient(client.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 1))
    keyless = _ask(bare)
    assert keyless.status_code == 200, keyless.text
    for resp in (keyed, keyless):
        assert "free text the operator typed" not in resp.text
        assert all("reason" not in event for event in resp.json()["events"].values())


def _seed_many(count: int) -> None:
    async def go() -> None:
        from particles.db import get_engine, session_scope
        from particles.store.particle_store import insert_particle

        try:
            async with session_scope() as session:
                for i in range(count):
                    await insert_particle(
                        session,
                        Particle(
                            content=f"Claim {i}.",
                            confidence=Confidence(
                                value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                            ),
                            uncertainty_nature=UncertaintyNature.EPISTEMIC,
                            asserted_by="test",
                        ),
                    )
                await session.commit()
        finally:
            await get_engine().dispose()

    asyncio.run(go())


def test_a_page_over_the_cap_lists_the_first_200_and_counts_the_rest(client: TestClient) -> None:
    """Acceptance 9: one served row per page; at most 200 beliefs listed, ``retrieved`` full."""
    _seed_many(205)
    resp = _ask(client, limit=1000)
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["particles"]) == 205
    reads = _served()
    assert {(surface, retrieved) for surface, retrieved, _pid in reads} == {
        ("http:history-records", 205)
    }
    assert len(reads) == 200  # one served_results row, joined to its 200 listed beliefs


def test_records_one_served_result_listing_the_texts_returned(client: TestClient) -> None:
    ids = _seed()
    assert _ask(client).status_code == 200
    assert [tuple(r) for r in _served()] == [("http:history-records", 1, ids["particle"])]


def test_an_observer_project_is_refused(client: TestClient) -> None:
    resp = _ask(client, observer_project="repo")
    assert resp.status_code == 400
    assert resp.json()["detail"] == _HISTORY_SCOPE_REFUSAL


@pytest.fixture
def keys_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path, None, None]:
    from particles.config import reset_config

    path = tmp_path / "engine-keys.json"
    monkeypatch.setenv("PARTICLES_API_KEYS_FILE", str(path))
    reset_config()
    _keys.reset_key_cache()
    yield path
    _keys.reset_key_cache()
    _keys.forget_key_files()


def test_a_project_bound_key_is_refused(client: TestClient, keys_file: Path) -> None:
    bound, _ = _keys.mint(Role.AGENT, "agent:bound", project="repo")
    resp = client.get("/history/records", headers={"Authorization": f"Bearer {bound}"})
    assert resp.status_code == 403
    assert resp.json()["detail"].endswith(_HISTORY_SCOPE_REFUSAL)


def test_every_lineage_event_type_has_keys() -> None:
    assert LINEAGE_PAYLOAD_KEYS["DUPLICATES_MERGED"] == frozenset({"superseded", "survivor"})
    assert all(LINEAGE_PAYLOAD_KEYS.values())
