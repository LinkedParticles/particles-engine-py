# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""An agent's restatement changes only a belief that agent may change (RD1).

Security review 2026-12-23-1: the exact-duplicate rung keys on text, subjects
and holder, never on who asserted the claim, so an agent asserting another
principal's text appended its own source to that principal's belief. The event
and the reply then named the candidate's id, which was never stored.

The invariant, for every agent entry point and every kind of foreign belief: a
verbatim restatement leaves the foreign row as it was, and every particle id in
a reply or an event resolves in the store.
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlalchemy import select

from particles.config import get_config, reset_config
from particles.core.observer_scope import project_tag
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    SourceType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.corpus.deposit import deposit_text
from particles.db import DEFAULT_STORE, session_scope
from particles.operations.agent_write import AgentWriteResult, assert_belief, supersede_belief
from particles.store.event_store import OperatorEventRefRow, OperatorEventType, record_event
from particles.store.observer_scope_join import load_scopes
from particles.store.particle_store import get_particle, insert_particle

TEXT = "The deploy key rotates monthly."
AGENT = "agent:two"

FOREIGN = [
    pytest.param("general-extractor", CalibrationSource.EXTRACTOR_DIRECT, id="extractor"),
    pytest.param("agent:one", CalibrationSource.AGENT_ASSERTED, id="other-agent"),
    pytest.param("operator", CalibrationSource.HUMAN_REVIEW, id="operator"),
    pytest.param("interchange-import", CalibrationSource.IMPORTED, id="import"),
    # The agent's own name on a belief a pipeline wrote (W5).
    pytest.param(AGENT, CalibrationSource.EXTRACTOR_DIRECT, id="same-label"),
]


@pytest.fixture(autouse=True)
def model() -> Generator[None, None, None]:
    from particles import embeddings as ep

    stub = MagicMock()
    stub.encode = MagicMock(
        side_effect=lambda texts, **_: np.array(
            [[1.0, 0.0] if t == TEXT else [0.0, 1.0] for t in texts], dtype=np.float32
        )
    )
    original = ep._embedding_model
    ep.set_embedding_model(stub)
    try:
        yield
    finally:
        ep.set_embedding_model(original)


async def _seed(
    asserted_by: str,
    calibration: CalibrationSource,
    *,
    project: str | None = None,
    status: Status = Status.ACTIVE,
    reason: StatusReason | None = None,
) -> str:
    async with session_scope(DEFAULT_STORE) as s:
        entry, snap = await deposit_text(
            s,
            f"notes stating it, by {asserted_by}",
            deposited_by="operator",
            source_type=SourceType.CONVERSATION,
            tags=[project_tag(project)] if project else None,
        )
        p = Particle(
            content=TEXT,
            confidence=Confidence(value=0.8, calibration_source=calibration),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            asserted_by=asserted_by,
            status=status,
            status_reason=reason,
            provenance=[
                ProvenanceRef(
                    type=ProvenanceRefType.SOURCE, corpus_entry_id=entry, snapshot_id=snap
                )
            ],
        )
        await insert_particle(s, p)
        await s.commit()
        return p.id


async def _get(pid: str | None) -> Particle | None:
    async with session_scope(DEFAULT_STORE) as s:
        return await get_particle(s, pid or "")


async def _assert(text: str = TEXT, **kwargs: Any) -> AgentWriteResult:
    kwargs.setdefault("identity", AGENT)
    async with session_scope(DEFAULT_STORE) as s:
        return await assert_belief(
            s,
            store=DEFAULT_STORE,
            content=text,
            subject_names=[],
            confidence=0.5,
            source_excerpt=kwargs.pop("source_excerpt", f"the agent says: {text}"),
            commit_under_lock=True,
            **kwargs,
        )


async def _supersede() -> AgentWriteResult:
    mine = await _assert("Bananas are yellow.")
    async with session_scope(DEFAULT_STORE) as s:
        return await supersede_belief(
            s,
            store=DEFAULT_STORE,
            supersedes_id=mine.asserted_particle_id or "",
            content=TEXT,
            subject_names=[],
            confidence=0.5,
            source_excerpt="the agent revises",
            identity=AGENT,
            commit_under_lock=True,
        )


async def _facade() -> AgentWriteResult:
    from particles.mcp.memory_compat import ops

    async with session_scope(DEFAULT_STORE) as s:
        entry = await ops._deposit(s, "add_observations", {"text": TEXT})
        result = await ops._assert(
            s, store=DEFAULT_STORE, content=TEXT, subject_ids=[], corpus_entry_id=entry, tags=[]
        )
        assert isinstance(result, AgentWriteResult)
        return result


async def _assert_every_id_resolves(*ids: str | None) -> None:
    async with session_scope(DEFAULT_STORE) as s:
        named = set(
            (
                await s.execute(
                    select(OperatorEventRefRow.ref_id).where(
                        OperatorEventRefRow.ref_kind == "PARTICLE"
                    )
                )
            ).scalars()
        )
        for pid in {*named, *ids}:
            assert pid is not None and await get_particle(s, pid) is not None, pid


@pytest.mark.parametrize("write", [_assert, _supersede, _facade])
@pytest.mark.parametrize(("asserted_by", "calibration"), FOREIGN)
async def test_a_restatement_leaves_a_foreign_belief_as_it_was(
    db_session: Any, write: Any, asserted_by: str, calibration: CalibrationSource
) -> None:
    foreign = await _seed(asserted_by, calibration)
    before = await _get(foreign)
    result = await write()
    assert await _get(foreign) == before

    own = await _get(result.asserted_particle_id)
    assert own is not None and own.id != foreign
    assert own.content == TEXT and own.status is Status.ACTIVE
    await _assert_every_id_resolves(result.asserted_particle_id)


async def test_a_repeated_assertion_stays_idempotent_beside_a_foreign_twin(
    db_session: Any,
) -> None:
    """The agent's own copy absorbs its next restatement, and is the id returned."""
    foreign = await _seed("general-extractor", CalibrationSource.EXTRACTOR_DIRECT)
    first = await _assert()
    second = await _assert(source_excerpt="and says it again")
    assert first.asserted_particle_id == second.asserted_particle_id != foreign
    own = await _get(first.asserted_particle_id)
    assert own is not None and len(own.provenance) == 2
    assert second.verdict == "ASSERTED" and second.superseded_particle_id is None
    await _assert_every_id_resolves(second.asserted_particle_id)


async def test_a_belief_out_of_view_is_not_moved_into_the_agents_project(
    db_session: Any,
) -> None:
    """Every project's server shares one identity, so ownership alone is not enough."""
    foreign = await _seed(AGENT, CalibrationSource.AGENT_ASSERTED, project="-b")
    async with session_scope(DEFAULT_STORE) as s:
        await record_event(
            s, actor="t", event_type=OperatorEventType.OBSERVER_SCOPE_RESCOPED, refs=[], payload={}
        )
        await s.commit()
    result = await _assert(project_key="-a")
    assert result.asserted_particle_id != foreign
    async with session_scope(DEFAULT_STORE) as s:
        p = await get_particle(s, foreign)
        assert p is not None
        assert (await load_scopes(s, [p]))[foreign].keys == frozenset({"-b"})


@pytest.mark.parametrize(
    ("status", "reason", "verdict"),
    [
        (Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION, "RETRACTION_CARRIED"),
        (Status.PROVENANCE_STALE, StatusReason.CONFLICT_PENDING, "HELD_FOR_REVIEW"),
    ],
)
@pytest.mark.parametrize("owner", ["general-extractor", AGENT])
async def test_a_retracted_or_held_claim_records_only_its_owners_restatement(
    db_session: Any, status: Status, reason: StatusReason, verdict: str, owner: str
) -> None:
    calibration = (
        CalibrationSource.AGENT_ASSERTED if owner == AGENT else CalibrationSource.EXTRACTOR_DIRECT
    )
    twin = await _seed(owner, calibration, status=status, reason=reason)
    result = await _assert()
    assert (result.verdict, result.asserted_particle_id) == (verdict, twin)
    after = await _get(twin)
    assert after is not None and after.status is status
    assert len(after.provenance) == (2 if owner == AGENT else 1)
    await _assert_every_id_resolves(result.asserted_particle_id)


async def test_cross_asserter_mutation_keeps_folding_when_the_operator_allows_it(
    db_session: Any,
) -> None:
    get_config().mcp.write.allow_cross_asserter = True
    foreign = await _seed("agent:one", CalibrationSource.AGENT_ASSERTED)
    result = await _assert()
    assert result.asserted_particle_id == foreign
    await _assert_every_id_resolves(foreign)


async def test_an_operator_supersede_into_an_existing_text_names_a_stored_belief(
    db_session: Any,
) -> None:
    twin = await _seed("general-extractor", CalibrationSource.EXTRACTOR_DIRECT)
    mine = await _assert("Bananas are yellow.")
    async with session_scope(DEFAULT_STORE) as s:
        result = await supersede_belief(
            s,
            store=DEFAULT_STORE,
            supersedes_id=mine.asserted_particle_id or "",
            content=TEXT,
            subject_names=[],
            confidence=0.9,
            source_excerpt="the operator revises",
            operator=True,
            reason="wrong fruit",
            commit_under_lock=True,
        )
    assert result.asserted_particle_id == twin
    await _assert_every_id_resolves(result.asserted_particle_id)


def test_over_http_one_agent_key_leaves_anothers_belief_alone(
    cli_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from particles.api import _keys
    from particles.api.app import app
    from particles.db import get_engine

    monkeypatch.setenv("PARTICLES_API_KEYS_FILE", str(tmp_path / "engine-keys.json"))
    reset_config()
    get_config().mcp.write.enabled_stores = [DEFAULT_STORE]

    def client(principal: str) -> TestClient:
        minted = _keys.mint(_keys.Role.AGENT, principal)
        parts = minted if isinstance(minted, tuple) else (minted,)
        token = next(p for p in parts if isinstance(p, str))
        _keys.reset_key_cache()
        return TestClient(
            app,
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 50000),
            headers={"Authorization": f"Bearer {token}"},
        )

    def post(principal: str) -> str:
        response = client(principal).post(
            "/particles/assert",
            json={
                "content": TEXT,
                "subject_names": [],
                "confidence": 0.5,
                "source_excerpt": f"{principal} says so",
            },
        )
        assert response.status_code == 200, response.text
        return str(response.json()["asserted_particle_id"])

    def read(pid: str) -> Particle | None:
        async def go() -> Particle | None:
            try:
                return await _get(pid)
            finally:
                await get_engine(DEFAULT_STORE).dispose()

        return asyncio.run(go())

    first = post("agent:one")
    before = read(first)
    second = post("agent:two")
    assert before is not None and read(first) == before
    own = read(second)
    assert own is not None and own.id != first and own.asserted_by == "agent:two"
