# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""the surface that serves a query result or an opened belief records it.

The record's acceptance tests 1 to 12: what the MCP tools and the CLI verbs
report after their own cut, the session id, the fail-open write, the HTTP
route, the opt-in question text, the primary-record standing, the purge, the
absence of any read surface, and the per-belief read.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from sqlalchemy import func, select, text
from typer.testing import CliRunner

from particles.api.cli import app
from particles.api.client import served as served_writes
from particles.config import get_config
from particles.core.schema import (
    AnswerAttribution,
    AttributedSentence,
    AttributionKind,
    ContestedBadge,
    QueryRequest,
    QueryResponse,
    RelevanceNote,
)
from particles.mcp.observer import bind_project, bind_session
from particles.store.event_store import OperatorEventType, list_events
from particles.store.session_exposure_store import (
    MAX_SERVED_BELIEFS,
    PRESERVED_TABLES,
    REPLICATION_SURFACES,
    RankingConfigRow,
    ServedBelief,
    ServedBeliefRow,
    ServedQuestionRow,
    ServedResult,
    ServedResultRow,
    StoredServedResult,
    served_belief_ids_since,
    served_results_between,
    served_results_for,
)
from tests._engine_client import TEST_ENGINE_KEY, keyed_engine_client
from tests.test_mcp_server import _call_tool, _make_particle
from tests.test_memory_projection import _seed

_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
_FAR = datetime(2100, 1, 1, tzinfo=UTC)

# ---------------------------------------------------------------------------
# fixtures + helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _unbound_server() -> Generator[None, None, None]:
    """Each test starts on a server bound to no project and no session."""
    bind_project(None)
    bind_session(None)
    served_writes._warned = False
    yield
    bind_project(None)
    bind_session(None)


def _response(n: int = 5, **kwargs: Any) -> QueryResponse:
    particles = [_make_particle(content=f"claim {i}") for i in range(n)]
    return QueryResponse(
        answer="The answer.",
        particles=particles,
        effective_confidences=[round(0.9 - 0.1 * i, 2) for i in range(n)],
        **kwargs,
    )


async def _query(resp: QueryResponse, args: dict[str, Any]) -> Any:
    """Call the MCP ``query`` tool over ``resp`` and wait for its served write."""
    from particles.mcp import build_server

    with patch("particles.operations.query.query", new=AsyncMock(return_value=resp)):
        result = await _call_tool(build_server(), "query", args)
    await served_writes.drain()
    return result


async def _all_rows() -> list[StoredServedResult]:
    from particles.db import session_scope

    async with session_scope() as session:
        return await served_results_between(session, _EPOCH, _FAR)


def _rows_sync() -> list[StoredServedResult]:
    return asyncio.run(_all_rows())


async def _count(table: Any) -> int:
    from particles.db import session_scope

    async with session_scope() as session:
        return int((await session.execute(select(func.count()).select_from(table))).scalar_one())


def _served(**kwargs: Any) -> ServedResult:
    kwargs.setdefault("surface", "mcp:query")
    return ServedResult(**kwargs)


# ---------------------------------------------------------------------------
# 1, 2. the MCP query tool records what it lists, after its cut
# ---------------------------------------------------------------------------


class TestMcpQuery:
    @pytest.mark.asyncio
    async def test_records_the_listed_hits_in_order_and_none_it_left_out(
        self, db_session: Any
    ) -> None:
        resp = _response(
            5, relevance=RelevanceNote(max_similarity=0.61, floor=0.25, below_floor=False)
        )
        result = await _query(resp, {"question": "what holds?", "detail": "summary", "hits": 2})

        assert result["hits_omitted"] == 3
        (row,) = await _all_rows()
        assert row.surface == "mcp:query"
        assert [(b.particle_id, b.shown_as, b.rank) for b in row.beliefs] == [
            (resp.particles[0].id, "listed", 0),
            (resp.particles[1].id, "listed", 1),
        ]
        assert [b.effective_confidence for b in row.beliefs] == [0.9, 0.8]
        assert row.retrieved == 5
        assert row.refused is False
        assert row.max_similarity == pytest.approx(0.61)
        assert row.result_chars > 0
        assert row.question_chars == len("what holds?")
        assert row.session_id is None

    @pytest.mark.asyncio
    async def test_a_cited_list_records_listing_order_with_each_hits_rank(
        self, db_session: Any
    ) -> None:
        resp = _response(4)
        resp.answer_attribution = AnswerAttribution(
            sentences=[
                AttributedSentence(
                    text="First.", kind=AttributionKind.CITED, cited_ids=[resp.particles[3].id]
                ),
                AttributedSentence(
                    text="Second.", kind=AttributionKind.CITED, cited_ids=[resp.particles[1].id]
                ),
            ]
        )
        resp.contested = [None, ContestedBadge(bases=["stance"]), None, None]

        await _query(resp, {"question": "what holds?"})

        (row,) = await _all_rows()
        assert [(b.particle_id, b.rank) for b in row.beliefs] == [
            (resp.particles[3].id, 3),
            (resp.particles[1].id, 1),
        ]
        assert [b.contested_bases for b in row.beliefs] == [[], ["stance"]]

    @pytest.mark.asyncio
    async def test_a_refused_answer_records_a_row_with_no_beliefs(self, db_session: Any) -> None:
        resp = QueryResponse(
            answer="Nothing relevant.",
            particles=[],
            effective_confidences=[],
            answer_refused=True,
            withheld_candidates=5,
        )
        await _query(resp, {"question": "anything?"})

        (row,) = await _all_rows()
        assert row.beliefs == []
        assert row.refused is True
        assert row.retrieved == 5

    @pytest.mark.asyncio
    async def test_a_structural_listing_records_the_claims_it_lists(self, db_session: Any) -> None:
        resp = _response(2)
        await _query(resp, {"predicate": "ex:holds", "detail": "summary"})

        (row,) = await _all_rows()
        assert [b.particle_id for b in row.beliefs] == [p.id for p in resp.particles]
        assert row.question_chars is None

    @pytest.mark.asyncio
    async def test_a_call_that_serves_no_belief_and_asks_nothing_records_nothing(
        self, db_session: Any
    ) -> None:
        resp = QueryResponse(answer="", particles=[], effective_confidences=[])
        await _query(resp, {"list_predicates": True})

        assert await _all_rows() == []


# ---------------------------------------------------------------------------
# 3. particle_show
# ---------------------------------------------------------------------------


class TestParticleShow:
    def test_records_the_one_belief_as_opened(self, cli_db: Path) -> None:
        (pid,) = _seed(("DCO is enforced.", 0.9))

        async def _show() -> Any:
            from particles.mcp import build_server

            result = await _call_tool(build_server(), "particle_show", {"particle_id": pid})
            await served_writes.drain()
            return result

        result = asyncio.run(_show())

        assert result["particle"]["id"] == pid
        (row,) = _rows_sync()
        assert row.surface == "mcp:particle_show"
        assert [(b.particle_id, b.shown_as, b.rank) for b in row.beliefs] == [(pid, "opened", None)]
        assert row.observer_scope_applied is False
        assert row.question_chars is None


# ---------------------------------------------------------------------------
# 4. the session id and the reader's project
# ---------------------------------------------------------------------------


class TestSessionAndProject:
    @pytest.mark.asyncio
    async def test_a_bound_session_and_project_are_carried(self, db_session: Any) -> None:
        bind_session("sess-1")
        bind_project("-Users-me-repo")
        await _query(_response(1), {"question": "q?", "detail": "summary"})
        await _query(_response(1), {"question": "q?", "detail": "summary", "all_projects": True})

        scoped, widened = await _all_rows()
        assert scoped.session_id == widened.session_id == "sess-1"
        assert scoped.project_key == widened.project_key == "-Users-me-repo"
        assert scoped.observer_scope_applied is True
        assert widened.observer_scope_applied is False

        from particles.db import session_scope

        async with session_scope() as session:
            assert len(await served_results_for(session, "sess-1")) == 2
            assert await served_results_for(session, "another") == []

    @pytest.mark.asyncio
    async def test_without_a_session_the_row_is_written_with_none(self, db_session: Any) -> None:
        await _query(_response(1), {"question": "q?", "detail": "summary"})

        (row,) = await _all_rows()
        assert row.session_id is None
        assert row.project_key == ""
        assert row.observer_scope_applied is False

    def test_the_harness_session_id_is_read_from_claude_codes_variable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.api.cli._claude_code import SESSION_ID_ENV, harness_session_id

        monkeypatch.delenv(SESSION_ID_ENV, raising=False)
        assert harness_session_id() is None
        monkeypatch.setenv(SESSION_ID_ENV, " d89cd7a5-df63-4204-b7bb-b8bd9480f26f ")
        assert harness_session_id() == "d89cd7a5-df63-4204-b7bb-b8bd9480f26f"
        monkeypatch.setenv(SESSION_ID_ENV, "x" * 129)
        assert harness_session_id() is None


# ---------------------------------------------------------------------------
# 5, 11. the write never changes the result
# ---------------------------------------------------------------------------


class TestFailOpen:
    @pytest.mark.asyncio
    async def test_a_failed_write_is_logged_and_the_result_is_unchanged(
        self, db_session: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        args = {"question": "q?", "detail": "summary"}
        resp = _response(2)
        expected = await _query(resp, args)
        assert len(await _all_rows()) == 1

        async def _boom(self: object, store: str, served: ServedResult) -> None:
            raise RuntimeError("store unavailable")

        with (
            caplog.at_level(logging.DEBUG, logger="particles.api.client.served"),
            patch("particles.api.client.local.LocalBackend.record_served_result", _boom),
        ):
            first = await _query(resp, args)
            second = await _query(resp, args)

        assert first == second == expected
        assert len(await _all_rows()) == 1
        records = [r for r in caplog.records if "served-result write failed" in r.getMessage()]
        # Reported once at WARNING, then at DEBUG: a refusing engine refuses every write.
        assert [r.levelno for r in records] == [logging.WARNING, logging.DEBUG]

    @pytest.mark.asyncio
    async def test_a_write_past_its_deadline_is_abandoned(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(served_writes, "WRITE_DEADLINE_SECONDS", 0.01)
        started = asyncio.Event()

        async def _hang(self: object, store: str, served: ServedResult) -> None:
            started.set()
            await asyncio.Event().wait()

        with patch("particles.api.client.local.LocalBackend.record_served_result", _hang):
            result = await _query(_response(1), {"question": "q?", "detail": "summary"})

        assert started.is_set()
        assert result["answer"] == "The answer."
        assert await _all_rows() == []

    @pytest.mark.asyncio
    async def test_a_report_that_cannot_be_built_is_dropped_and_the_result_stands(
        self, db_session: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A project key too long for the report: building it raises.
        bind_project("-" + "x" * 2000)
        with caplog.at_level(logging.WARNING, logger="particles.api.client.served"):
            result = await _query(_response(1), {"question": "q?", "detail": "summary"})

        assert result["answer"] == "The answer."
        assert await _all_rows() == []
        assert any("served-result write failed" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_disabled_writes_nothing_and_leaves_the_result_unchanged(
        self, db_session: Any
    ) -> None:
        args = {"question": "q?", "detail": "summary"}
        resp = _response(2)
        recorded = await _query(resp, args)
        get_config().served_results.enabled = False
        unrecorded = await _query(resp, args)

        assert recorded == unrecorded
        assert len(await _all_rows()) == 1


# ---------------------------------------------------------------------------
# 7. question text is opt-in
# ---------------------------------------------------------------------------

_SECRET = "sk-" + "a1B2c3D4e5F6g7H8i9J0"


class TestQuestions:
    @pytest.mark.asyncio
    async def test_by_default_no_question_text_is_stored_anywhere(self, db_session: Any) -> None:
        await _query(_response(1), {"question": "who is Maria Lopez?", "tags": ["people"]})

        (row,) = await _all_rows()
        assert row.question is None
        assert row.filters == {}
        assert row.question_chars == len("who is Maria Lopez?")
        assert await _count(ServedQuestionRow) == 0
        from particles.db import session_scope

        async with session_scope() as session:
            for table in sorted(PRESERVED_TABLES):
                dump = (await session.execute(text(f"select * from {table}"))).all()  # noqa: S608
                assert "Maria" not in repr(dump)

    @pytest.mark.asyncio
    async def test_text_keeps_the_question_masked_and_cut_in_its_own_table(
        self, db_session: Any
    ) -> None:
        get_config().served_results.questions = "text"
        get_config().served_results.max_question_chars = 60
        question = f"does {_SECRET} still work for Maria Lopez? " + "x" * 100
        await _query(_response(1), {"question": question, "tags": ["people"], "top_k": 7})

        (row,) = await _all_rows()
        assert row.question is not None
        assert _SECRET not in row.question
        assert "[REDACTED API KEY]" in row.question
        # The mask removes credentials, not names.
        assert "Maria Lopez" in row.question
        assert len(row.question) == 60
        assert row.question_chars == len(question)
        assert row.filters["tags"] == ["people"]
        assert row.filters["top_k"] == 7
        assert "question" not in row.filters
        assert await _count(ServedQuestionRow) == 1

    @pytest.mark.asyncio
    async def test_kept_filters_go_through_the_same_mask_as_the_question(
        self, db_session: Any
    ) -> None:
        from particles.operations.served_results import record_served

        get_config().served_results.questions = "text"
        served = _served(
            question="q?",
            filters={"tags": [f"key/{_SECRET}"], "object_contains": _SECRET, "top_k": 7},
        )
        await record_served(db_session, served)
        await db_session.commit()

        (row,) = await _all_rows()
        assert _SECRET not in json.dumps(row.filters)
        assert row.filters["object_contains"] == "[REDACTED API KEY]"
        assert row.filters["tags"] == ["key/[REDACTED API KEY]"]
        assert row.filters["top_k"] == 7

    @pytest.mark.asyncio
    async def test_filters_too_large_to_keep_are_left_out(self, db_session: Any) -> None:
        from particles.operations.served_results import MAX_FILTER_CHARS, record_served

        get_config().served_results.questions = "text"
        served = _served(question="q?", filters={"tags": ["t" * (MAX_FILTER_CHARS + 1)]})
        await record_served(db_session, served)
        await db_session.commit()

        (row,) = await _all_rows()
        assert row.question == "q?"
        assert row.filters == {"omitted": "too large"}


# ---------------------------------------------------------------------------
# the ranking configuration in force
# ---------------------------------------------------------------------------


class TestRankingConfiguration:
    @pytest.mark.asyncio
    async def test_each_distinct_configuration_is_stored_once(self, db_session: Any) -> None:
        from particles.operations.served_results import ranking_configuration

        args = {"question": "q?", "detail": "summary"}
        await _query(_response(1), args)
        await _query(_response(1), args)
        get_config().query.exact_token_weight = 0.1
        await _query(_response(1), args)

        first, second, third = await _all_rows()
        assert first.ranking_digest == second.ranking_digest != third.ranking_digest
        assert await _count(RankingConfigRow) == 2
        digest, settings = ranking_configuration(get_config())
        assert digest == third.ranking_digest
        assert settings["query.exact_token_weight"] == 0.1
        assert "query.relevance_floor" in settings
        assert any(path.endswith(".rank_lift") for path in settings)
        assert any(path.startswith("embeddings.") for path in settings)
        assert not any(path.startswith("served_results.") for path in settings)


# ---------------------------------------------------------------------------
# 6. the HTTP backend and the route's contract
# ---------------------------------------------------------------------------


@pytest.fixture
def engine(cli_db: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[list[str], None, None]:
    """Route ``HttpBackend`` through the in-process engine; yield the recorded paths."""
    monkeypatch.setenv("PARTICLES_ENGINE_BASE_URL", "https://engine.test")
    monkeypatch.setenv("PARTICLES_API_KEY", TEST_ENGINE_KEY)
    monkeypatch.setenv("PARTICLES_ENGINE_TOKEN", TEST_ENGINE_KEY)
    from particles.config import reset_config

    reset_config()
    get_config().api.allowed_hosts = ["engine.test"]
    get_config().mcp.write.enabled_stores = ["default"]
    from particles.api.app import app as fastapi_app

    recorded: list[str] = []

    async def _recorder(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            recorded.append(scope["path"])
        await fastapi_app(scope, receive, send)

    real_async_client = httpx.AsyncClient

    def _asgi_client(
        *, base_url: str, timeout: float, headers: dict[str, str], purpose: str = ""
    ) -> httpx.AsyncClient:
        return real_async_client(
            transport=httpx.ASGITransport(app=_recorder), base_url=base_url, headers=headers
        )

    monkeypatch.setattr("particles.api.client.http.egress_client", _asgi_client)
    yield recorded


class TestRemote:
    def test_the_row_lands_in_the_engines_store_with_its_principal_and_time(
        self, engine: list[str]
    ) -> None:
        from particles.api.client import get_backend

        before = datetime.now(UTC) - timedelta(seconds=5)
        served = _served(
            session_id="sess-http",
            beliefs=[ServedBelief(particle_id="p-" + "a" * 36, shown_as="listed", rank=0)],
            retrieved=1,
            question="q?",
        )
        asyncio.run(get_backend().record_served_result("default", served))

        assert engine == ["/served-results"]
        (row,) = _rows_sync()
        assert row.session_id == "sess-http"
        assert [b.particle_id for b in row.beliefs] == ["a" * 36]
        assert before <= row.served_at <= datetime.now(UTC) + timedelta(seconds=5)

        async def _writer() -> str | None:
            from particles.db import session_scope

            async with session_scope() as session:
                return (await session.execute(select(ServedResultRow.recorded_by))).scalar_one()

        writer = asyncio.run(_writer())
        assert writer  # the key's principal, never the in-process blank

    def test_a_refused_write_reaches_the_surface_as_a_logged_drop(
        self, engine: list[str], caplog: pytest.LogCaptureFixture
    ) -> None:
        get_config().mcp.write.enabled_stores = []
        with caplog.at_level(logging.WARNING, logger="particles.api.client.served"):
            asyncio.run(served_writes.record_served("default", _served(question="q?")))

        assert engine == ["/served-results"]
        assert _rows_sync() == []
        assert any("served-result write failed" in r.getMessage() for r in caplog.records)


class TestRoute:
    def _client(self, monkeypatch: pytest.MonkeyPatch) -> Any:
        client = keyed_engine_client(monkeypatch)
        get_config().mcp.write.enabled_stores = ["default"]
        return client

    def test_appends_and_returns_the_row_id(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._client(monkeypatch)
        resp = client.post("/served-results", json={"surface": "mcp:query", "question": "q?"})

        assert resp.status_code == 200, resp.text
        assert isinstance(resp.json()["id"], int)
        assert len(_rows_sync()) == 1

    def test_more_beliefs_than_one_query_retrieves_is_refused(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._client(monkeypatch)
        beliefs = [
            {"particle_id": f"{i:036d}", "shown_as": "listed", "rank": i}
            for i in range(MAX_SERVED_BELIEFS + 1)
        ]
        resp = client.post("/served-results", json={"surface": "mcp:query", "beliefs": beliefs})

        assert resp.status_code == 422
        assert "at most 200 beliefs" in resp.text
        assert _rows_sync() == []

    def test_a_store_that_is_not_write_enabled_refuses(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._client(monkeypatch)
        get_config().mcp.write.enabled_stores = []
        resp = client.post("/served-results", json={"surface": "mcp:query"})

        assert resp.status_code == 403
        assert _rows_sync() == []

    def test_disabled_answers_with_no_id_and_writes_nothing(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._client(monkeypatch)
        get_config().served_results.enabled = False
        resp = client.post("/served-results", json={"surface": "mcp:query", "question": "q?"})

        assert resp.status_code == 200
        assert resp.json() == {"id": None}
        assert _rows_sync() == []

    def test_recording_spends_the_write_bucket_and_never_a_querys_allowance(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._client(monkeypatch)
        get_config().api.rate_limit_per_minute = 1
        get_config().api.write_rate_limit_per_minute = 2
        codes = [
            client.post("/served-results", json={"surface": "mcp:query"}).status_code
            for _ in range(3)
        ]

        # Two writes pass on the write bucket and the third is refused; the
        # model-call bucket, sized at one, was never the limit.
        assert codes == [200, 200, 429]

    def test_a_keyless_engine_refuses_the_write(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._client(monkeypatch)
        monkeypatch.setenv("PARTICLES_API_KEY", "dev-key")
        resp = client.post("/served-results", json={"surface": "mcp:query"})

        assert resp.status_code == 503
        assert _rows_sync() == []


# ---------------------------------------------------------------------------
# 10. no surface returns a row or a question
# ---------------------------------------------------------------------------


class TestNoReadSurface:
    def test_the_only_route_is_the_write(self) -> None:
        from particles.api.app import app as fastapi_app

        served_routes = [
            (sorted(route.methods), route.path)  # type: ignore[attr-defined]
            for route in fastapi_app.routes
            if "served" in getattr(route, "path", "")
        ]
        assert served_routes == [(["POST"], "/served-results")]

    @pytest.mark.asyncio
    async def test_no_mcp_tool_or_resource_names_the_record(self, db_session: Any) -> None:
        from particles.mcp import build_server

        server = build_server()
        names = [tool.name for tool in await server.list_tools()]
        names += [str(resource.uri) for resource in await server.list_resources()]
        assert not [name for name in names if "served" in name or "exposure" in name]

    @pytest.mark.asyncio
    async def test_an_interchange_export_carries_no_question(self, db_session: Any) -> None:
        from particles.db import session_scope
        from particles.interchange.store import export_store_bundle

        get_config().served_results.questions = "text"
        await _query(_response(1), {"question": "is the marker zebra-quartz kept?"})
        assert await _count(ServedQuestionRow) == 1

        async with session_scope() as session:
            bundle = await export_store_bundle(session)
        assert "zebra-quartz" not in json.dumps(bundle)


# ---------------------------------------------------------------------------
# 8. a primary record, outside every rebuild path
# ---------------------------------------------------------------------------


def _record_one(question: str = "q?", *, served_at: datetime | None = None) -> None:
    async def _run() -> None:
        from particles.db import session_scope
        from particles.operations.served_results import kept_question, ranking_configuration
        from particles.store.session_exposure_store import record_served_result

        served = _served(
            beliefs=[ServedBelief(particle_id="b" * 36, shown_as="listed", rank=0)],
            retrieved=1,
            question=question,
        )
        digest, settings = ranking_configuration(get_config())
        async with session_scope(write=True) as session:
            await record_served_result(
                session,
                served,
                served_at=served_at or datetime.now(UTC),
                kept_question=kept_question(served, get_config()),
                ranking_digest=digest,
                ranking_settings=settings,
            )
            await session.commit()

    asyncio.run(_run())


def _table_counts() -> dict[str, int]:
    async def _run() -> dict[str, int]:
        return {
            "served_results": await _count(ServedResultRow),
            "served_beliefs": await _count(ServedBeliefRow),
            "served_questions": await _count(ServedQuestionRow),
            "ranking_configs": await _count(RankingConfigRow),
        }

    return asyncio.run(_run())


class TestPrimaryRecord:
    def test_the_four_tables_are_kept_by_a_store_rebuild(self) -> None:
        assert {
            "served_results",
            "served_beliefs",
            "served_questions",
            "ranking_configs",
        } <= PRESERVED_TABLES

    def test_rebuild_utility_and_db_reset_leave_the_tables(self, cli_db: Path) -> None:
        get_config().served_results.questions = "text"
        _record_one()
        before = _rows_sync()
        counts = _table_counts()
        assert counts == {
            "served_results": 1,
            "served_beliefs": 1,
            "served_questions": 1,
            "ranking_configs": 1,
        }

        async def _clear_and_rebuild() -> None:
            from particles.db import session_scope
            from particles.operations.utility_mining import rebuild_store_utility
            from particles.store.utility_store import clear_utility_events

            async with session_scope() as session:
                await clear_utility_events(session)
                await session.commit()
            await rebuild_store_utility("default")

        asyncio.run(_clear_and_rebuild())
        assert _rows_sync() == before

        from particles.api.cli.db import _db_init_force

        asyncio.run(_db_init_force())
        assert _rows_sync() == before
        assert _table_counts() == counts

    def test_a_consolidation_run_leaves_the_tables(
        self, cli_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests._claude_projects import isolate_claude_code

        isolate_claude_code(monkeypatch, tmp_path)
        get_config().served_results.questions = "text"
        _seed(("DCO is enforced.", 0.9))
        _record_one()
        before = _rows_sync()
        counts = _table_counts()

        result = CliRunner().invoke(app, ["memory", "consolidate"])
        # A real structural cycle: the LLM-priced passes skip with no API key.
        assert result.exit_code == 0, result.output

        assert _rows_sync() == before
        assert _table_counts() == counts


# ---------------------------------------------------------------------------
# 9. the purge removes question text and leaves the rows
# ---------------------------------------------------------------------------


class TestPurge:
    def test_removes_older_question_text_writes_one_event_and_keeps_every_row(
        self, cli_db: Path
    ) -> None:
        get_config().served_results.questions = "text"
        old = datetime(2026, 9, 1, tzinfo=UTC)
        _record_one("an old question", served_at=old)
        _record_one("a recent question", served_at=datetime(2026, 11, 20, tzinfo=UTC))

        dry = CliRunner().invoke(
            app, ["memory", "purge-questions", "--before", "2026-10-01", "--dry-run"]
        )
        assert dry.exit_code == 0, dry.output
        assert "1 kept question(s)" in dry.output
        assert _table_counts()["served_questions"] == 2

        result = CliRunner().invoke(
            app, ["memory", "purge-questions", "--before", "2026-10-01", "--yes"]
        )
        assert result.exit_code == 0, result.output
        assert "Removed the text of 1 question(s)" in result.output

        rows = _rows_sync()
        assert [(r.question, r.question_chars) for r in rows] == [
            (None, len("an old question")),
            ("a recent question", len("a recent question")),
        ]
        assert [len(r.beliefs) for r in rows] == [1, 1]
        counts = _table_counts()
        assert (counts["served_results"], counts["served_beliefs"]) == (2, 2)

        async def _events() -> list[Any]:
            from particles.db import session_scope

            async with session_scope() as session:
                return await list_events(
                    session, event_type=OperatorEventType.SERVED_QUESTIONS_PURGED
                )

        (event,) = asyncio.run(_events())
        assert event.actor == "cli:memory-purge-questions"
        assert event.payload["removed"] == 1
        assert event.payload["before"].startswith("2026-10-01")
        assert "question" not in json.dumps(event.payload).replace("questions", "")

    def test_a_cutoff_with_an_offset_is_compared_as_its_utc_instant(self, cli_db: Path) -> None:
        get_config().served_results.questions = "text"
        # 04:00 UTC on 1 October: before a cutoff of midnight at UTC-8 (08:00 UTC).
        _record_one("early that day", served_at=datetime(2026, 10, 1, 4, tzinfo=UTC))
        _record_one("later that day", served_at=datetime(2026, 10, 1, 9, tzinfo=UTC))

        result = CliRunner().invoke(
            app, ["memory", "purge-questions", "--before", "2026-10-01T00:00:00-08:00", "--yes"]
        )

        assert result.exit_code == 0, result.output
        assert [r.question for r in _rows_sync()] == [None, "later that day"]

    def test_a_declined_confirmation_removes_nothing(self, cli_db: Path) -> None:
        get_config().served_results.questions = "text"
        _record_one("kept", served_at=datetime(2026, 9, 1, tzinfo=UTC))

        result = CliRunner().invoke(
            app, ["memory", "purge-questions", "--before", "2026-10-01"], input="n\n"
        )

        assert result.exit_code == 1
        assert _table_counts()["served_questions"] == 1

    def test_an_invalid_date_is_refused(self, cli_db: Path) -> None:
        result = CliRunner().invoke(app, ["memory", "purge-questions", "--before", "last week"])

        assert result.exit_code == 2
        assert "Invalid --before value" in result.output


# ---------------------------------------------------------------------------
# 12. the per-belief read
# ---------------------------------------------------------------------------


class TestPerBeliefRead:
    @pytest.mark.asyncio
    async def test_returns_the_distinct_beliefs_served_inside_the_window(
        self, db_session: Any
    ) -> None:
        from particles.store.session_exposure_store import record_served_result

        now = datetime.now(UTC)
        old, recent = "c" * 36, "d" * 36
        for particle_id, age_days in ((old, 120), (recent, 10), (recent, 3)):
            await record_served_result(
                db_session,
                _served(beliefs=[ServedBelief(particle_id=particle_id, shown_as="listed", rank=0)]),
                served_at=now - timedelta(days=age_days),
            )
        await db_session.commit()

        assert await served_belief_ids_since(db_session, now - timedelta(days=90)) == {recent}
        assert await served_belief_ids_since(db_session, now - timedelta(days=365)) == {
            old,
            recent,
        }

    @pytest.mark.asyncio
    async def test_a_history_read_is_recorded_and_reaches_no_one(self, db_session: Any) -> None:
        """a clone-sized burst of history pages leaves the reached set as it was."""
        from particles.store.session_exposure_store import record_served_result

        now = datetime.now(UTC)
        read, both = "e" * 36, "f" * 36
        cloned = [f"{i:036d}" for i in range(MAX_SERVED_BELIEFS * 2)]
        for surface in sorted(REPLICATION_SURFACES):
            for page in (cloned[:MAX_SERVED_BELIEFS], [*cloned[MAX_SERVED_BELIEFS:][:-1], both]):
                await record_served_result(
                    db_session,
                    ServedResult(
                        surface=surface,
                        beliefs=[ServedBelief(particle_id=pid, shown_as="listed") for pid in page],
                        retrieved=len(page),
                    ),
                    served_at=now - timedelta(hours=1),
                )
        await record_served_result(
            db_session,
            _served(
                beliefs=[
                    ServedBelief(particle_id=read, shown_as="listed", rank=0),
                    ServedBelief(particle_id=both, shown_as="listed", rank=1),
                ]
            ),
            served_at=now - timedelta(hours=2),
        )
        await db_session.commit()

        assert await served_belief_ids_since(db_session, now - timedelta(days=90)) == {read, both}
        # Recorded all the same: the history rows stay.
        assert await _count(ServedResultRow) == 2 * len(REPLICATION_SURFACES) + 1

    def test_the_replication_surfaces_are_the_history_feeds(self) -> None:
        assert {"http:history", "http:history-records"} == REPLICATION_SURFACES

    @pytest.mark.asyncio
    async def test_reads_the_windows_results_and_their_beliefs_by_key(
        self, db_session: Any
    ) -> None:
        """The read skips a clone's beliefs: it reaches beliefs only through kept results."""
        from sqlalchemy.dialects import sqlite

        from particles.store.session_exposure_store import served_belief_ids_query

        statement = served_belief_ids_query(datetime(2026, 1, 1, tzinfo=UTC)).compile(
            dialect=sqlite.dialect(), compile_kwargs={"literal_binds": True}
        )
        plan = await db_session.execute(text(f"explain query plan {statement}"))
        detail = " ".join(str(row[-1]) for row in plan)

        assert "ix_served_results_time" in detail
        assert "result_id=?" in detail
        assert "ix_served_beliefs_time_belief" not in detail

    @pytest.mark.asyncio
    async def test_the_store_refuses_more_beliefs_than_one_query_retrieves(
        self, db_session: Any
    ) -> None:
        from particles.store.session_exposure_store import record_served_result

        too_many = [
            ServedBelief(particle_id=f"{i:036d}", shown_as="listed", rank=i)
            for i in range(MAX_SERVED_BELIEFS + 1)
        ]
        with pytest.raises(ValueError, match="at most 200 beliefs"):
            await record_served_result(
                db_session, _served(beliefs=too_many), served_at=datetime.now(UTC)
            )


# ---------------------------------------------------------------------------
# the CLI surfaces
# ---------------------------------------------------------------------------


class TestCli:
    def test_printed_indices_follow_what_each_output_shape_prints(self) -> None:
        from particles.api.cli.query import _printed_indices

        resp = _response(4)
        question = QueryRequest(question="q?")
        assert _printed_indices(resp, question, show_particles=False) == []
        assert _printed_indices(resp, question, show_particles=True) == [0, 1, 2, 3]
        limit = get_config().source_passage.query_show_limit
        assert _printed_indices(resp, question, show_particles=False, show_source=True) == list(
            range(min(4, limit))
        )

        resp.answer_attribution = AnswerAttribution(
            sentences=[
                AttributedSentence(
                    text="A.", kind=AttributionKind.CITED, cited_ids=[resp.particles[2].id]
                )
            ]
        )
        resp.contested = [ContestedBadge(bases=["stance"]), None, None, None]
        assert _printed_indices(resp, question, show_particles=False) == [0, 2]

        listing = QueryRequest(predicate="ex:holds")
        assert _printed_indices(resp, listing, show_particles=False) == [0, 1, 2, 3]

    def test_query_records_what_it_printed_with_the_harness_session(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from particles.api.cli._claude_code import SESSION_ID_ENV

        monkeypatch.setenv(SESSION_ID_ENV, "sess-cli")
        monkeypatch.chdir(tmp_path)
        resp = _response(3)
        with patch("particles.operations.query.query", new=AsyncMock(return_value=resp)):
            result = CliRunner().invoke(app, ["query", "what holds?", "--show-particles"])

        assert result.exit_code == 0, result.output
        (row,) = _rows_sync()
        assert row.surface == "cli:query"
        assert row.session_id == "sess-cli"
        assert [(b.particle_id, b.rank) for b in row.beliefs] == [
            (p.id, i) for i, p in enumerate(resp.particles)
        ]
        assert row.question_chars == len("what holds?")

    def test_particle_show_records_the_belief_as_opened(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (pid,) = _seed(("DCO is enforced.", 0.9))

        result = CliRunner().invoke(app, ["particle", "show", pid])

        assert result.exit_code == 0, result.output
        (row,) = _rows_sync()
        assert row.surface == "cli:particle-show"
        assert [(b.particle_id, b.shown_as) for b in row.beliefs] == [(pid, "opened")]
