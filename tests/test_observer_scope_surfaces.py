# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Observer scope on the session-facing surfaces (§3/§4).

The digest, the graph view, and a project-bound MCP server — its reads, its
explicit widening, and the rules that keep the project key the server's to name.
The candidate-selection sites themselves are in
``tests/test_query_negative_retrieval.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from particles.config import get_config
from particles.core.scoring.confidence import CalibrationSource
from particles.db import DEFAULT_STORE
from particles.mcp.observer import bind_project
from tests._engine_client import TEST_ENGINE_KEY
from tests._observer_scope import belief, project_source_tags, rescoped, source

A, B = "-proj-a", "-proj-b"


@pytest.fixture
def bound_to_a() -> Iterator[None]:
    bind_project(A)
    try:
        yield
    finally:
        bind_project(None)


AGENT = CalibrationSource.AGENT_ASSERTED


async def _world(session: Any, *, rescope: bool = True) -> dict[str, str]:
    in_a = await source(session, "a", project_source_tags(A))
    in_b = await source(session, "b", project_source_tags(B))
    # Agent-asserted, as every belief an agent route may change is.
    mine = await belief(session, "Project A deploys on Fridays.", in_a, calibration_source=AGENT)
    theirs = await belief(session, "Project B deploys on Mondays.", in_b, calibration_source=AGENT)
    world = await belief(
        session,
        "Pluto has five known moons.",
        await source(session, "p", ["web"]),
        calibration_source=AGENT,
    )
    if rescope:
        await rescoped(session)
    await session.commit()
    return {
        "mine": mine.id,
        "theirs": theirs.id,
        "world": world.id,
        "entry_a": in_a[0],
        "entry_b": in_b[0],
    }


async def _call(name: str, args: dict[str, Any]) -> Any:
    from particles.mcp import build_server

    result = await build_server().call_tool(name, args)
    return result[1] if isinstance(result, tuple) and len(result) == 2 else result


class TestDigest:
    async def test_a_project_digest_ranks_only_what_is_in_view_and_says_so(
        self, db_session: Any
    ) -> None:
        from particles.operations.digest import build_digest

        await _world(db_session)

        digest = await build_digest(DEFAULT_STORE, A)

        assert "Project A deploys on Fridays." in digest and "Pluto has five" in digest
        assert "Project B deploys" not in digest
        assert f"_Observer: project `{A}` — 2 of 3 ACTIVE belief(s) in scope" in digest
        assert "_2 of 2 ACTIVE belief(s), ranked by effective confidence._" in digest

    async def test_no_observer_is_the_digest_as_it_always_was(self, db_session: Any) -> None:
        from particles.operations.digest import build_digest

        await _world(db_session)

        digest = await build_digest(DEFAULT_STORE)

        assert "Project B deploys on Mondays." in digest
        assert "Observer" not in digest and "observer" not in digest

    async def test_an_observer_on_a_store_never_rescoped_stays_store_wide_and_says_so(
        self, db_session: Any
    ) -> None:
        from particles.operations.digest import build_digest

        await _world(db_session, rescope=False)

        digest = await build_digest(DEFAULT_STORE, A)

        assert "Project B deploys on Mondays." in digest  # nothing silently emptied
        assert f"Project observer `{A}` not applied" in digest
        assert "particles memory rescope" in digest


_REGION_MANIFEST = """\
name: memory-index
sections:
  - title: "Memory index"
    render: bullets
    top_k: 60
"""


async def _reference_world(session: Any) -> dict[str, str]:
    """The world above plus one hand-deposited article marked reference."""
    w = await _world(session)
    article = await source(session, "dk", ["scope:reference"])
    dk = await belief(session, "Donkey Kong was released in 1981.", article)
    await session.commit()
    return {**w, "dk": dk.id, "entry_dk": article[0]}


class TestReferenceEntries:
    """A reference entry answers questions everywhere and stays out of digests."""

    async def test_a_project_digest_withholds_it_and_counts_it(self, db_session: Any) -> None:
        from particles.operations.digest import build_digest

        await _reference_world(db_session)

        digest = await build_digest(DEFAULT_STORE, A)

        assert "Donkey Kong" not in digest
        assert "Pluto has five" in digest and "Project A deploys" in digest
        assert (
            f"_Observer: project `{A}` — 2 of 4 ACTIVE belief(s) in scope (global, or "
            "observed in this project); 1 reference belief(s) answer questions but are "
            "not listed" in digest
        )

    async def test_the_store_wide_digest_withholds_it_too(self, db_session: Any) -> None:
        from particles.operations.digest import build_digest

        await _reference_world(db_session)

        digest = await build_digest(DEFAULT_STORE)

        assert "Donkey Kong" not in digest and "Project B deploys" in digest
        assert "_1 reference belief(s) answer questions but are not listed" in digest

    async def test_a_store_with_no_marked_entry_is_unchanged(self, db_session: Any) -> None:
        from particles.operations.digest import build_digest

        await _world(db_session)

        assert "reference belief" not in await build_digest(DEFAULT_STORE)
        assert "reference belief" not in await build_digest(DEFAULT_STORE, A)

    async def test_a_widening_admits_it(self, db_session: Any) -> None:
        from particles.operations.digest import build_digest
        from particles.operations.observer_scope import widen
        from particles.store.observer_scope_store import ScopeTarget

        w = await _reference_world(db_session)
        await widen(db_session, ScopeTarget.PARTICLE, w["dk"], actor="test")
        await db_session.commit()

        assert "Donkey Kong" in await build_digest(DEFAULT_STORE, A)

    async def test_every_question_surface_still_finds_it(self, db_session: Any) -> None:
        from particles.operations.query.observer_scope import filter_visible
        from particles.store.particle_store import get_particles_by_ids

        w = await _reference_world(db_session)
        found = list((await get_particles_by_ids(db_session, [w["dk"]])).values())

        for observer in (A, B, None):
            assert w["dk"] in (await filter_visible(db_session, found, observer)).visible_ids
            standing = await filter_visible(db_session, found, observer, standing_only=True)
            assert w["dk"] not in standing.visible_ids
            assert standing.reference_withheld == 1

    async def test_the_write_gate_counts_it_global(self, db_session: Any) -> None:
        from particles.core.observer_scope import PairPrecondition, pair_precondition
        from particles.ingest.observer_gate import ObserverGate

        w = await _reference_world(db_session)
        gate = await ObserverGate.open(db_session)
        scope = await gate.entry_scope(db_session, w["entry_dk"])

        assert scope.is_global and scope.reference
        assert (
            pair_precondition(await gate.entry_scope(db_session, w["entry_a"]), scope)
            is PairPrecondition.REVIEW
        )

    async def test_the_memory_region_withholds_it_and_counts_it(
        self, db_session: Any, tmp_path: Any
    ) -> None:
        from particles.operations.projection import load_manifest
        from particles.operations.projection.memory_region import render_memory_region

        await _reference_world(db_session)
        path = tmp_path / "memory.yaml"
        path.write_text(_REGION_MANIFEST)

        region = await render_memory_region(
            db_session,
            load_manifest(path),
            base_dir=tmp_path,
            observer_project=A,
            exclude_source_tags=["rule-file"],
        )

        assert "Donkey Kong" not in region.body and "Pluto has five" in region.body
        assert "<!-- 1 reference belief(s) answer questions but are not listed" in region.body
        assert region.body.rstrip().endswith(f"<!-- observer: project {A} -->")


class TestBoundMcpServer:
    async def test_reads_go_through_the_bound_project(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        w = await _world(db_session)

        listed = await _call("particles_list", {"status": "ACTIVE"})

        assert {p["id"] for p in listed["particles"]} == {w["mine"], w["world"]}
        assert listed["observer"] == {"project": A, "all_projects": False}

    async def test_widening_one_call_is_explicit_and_disclosed(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        w = await _world(db_session)

        listed = await _call("particles_list", {"status": "ACTIVE", "all_projects": True})

        assert w["theirs"] in {p["id"] for p in listed["particles"]}
        assert listed["observer"] == {"project": A, "all_projects": True}

    async def test_a_belief_is_still_addressable_by_id(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        """Reading by id is addressing, not retrieval: a contested badge's drill-down must work."""
        w = await _world(db_session)
        shown = await _call("particle_show", {"particle_id": w["theirs"]})
        assert w["theirs"] in str(shown) and "Project B deploys on Mondays." in str(shown)

    async def test_an_unbound_server_is_unchanged(self, db_session: Any) -> None:
        w = await _world(db_session)

        listed = await _call("particles_list", {"status": "ACTIVE"})

        assert w["theirs"] in {p["id"] for p in listed["particles"]}
        assert "observer" not in listed

    async def test_the_digest_resource_reads_through_the_bound_project(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        from particles.mcp.resources import _render_digest

        await _world(db_session)

        assert "Project B deploys" not in await _render_digest(DEFAULT_STORE)
        assert "Project B deploys" in await _render_digest(DEFAULT_STORE, B)


def test_every_mcp_read_tool_has_decided_how_it_meets_the_observer() -> None:
    """A new read tool cannot skip the decision.

    A tool that selects beliefs by anything other than their id reads through
    the observer and takes ``all_projects``. One that addresses a record by id
    does not. One that returns maintenance records rather than beliefs does not.
    """
    import inspect

    from particles.mcp.server import _TOOL_REGISTRATION_ORDER

    filtered = {"query", "particles_list", "particle_search", "graph_view"}
    by_id = {"particle_show", "subjects_show", "event_show"}
    maintenance = {
        "subjects_list",
        "subjects_search",
        "list_taxonomies",
        "list_corpus_entries",
        "lint",
        "quality_report",
        "links_suggest",
        "corpus_links_suggest",
        "events_list",
    }
    names = {fn.__name__ for fn in _TOOL_REGISTRATION_ORDER}

    assert names == filtered | by_id | maintenance, "classify the new tool in this test"
    for fn in _TOOL_REGISTRATION_ORDER:
        takes_flag = "all_projects" in inspect.signature(fn).parameters
        assert takes_flag == (fn.__name__ in filtered), fn.__name__


class TestBoundMcpWrites:
    @pytest.fixture(autouse=True)
    def _writes_enabled(self) -> None:
        get_config().mcp.write.enabled_stores = [DEFAULT_STORE]

    async def _entry_tags(self, entry_id: str) -> list[str]:
        from particles.corpus.store import get_entry
        from particles.db import session_scope

        async with session_scope() as session:
            entry = await get_entry(session, entry_id)
        assert entry is not None
        return entry.tags

    async def test_a_deposit_is_stamped_with_the_servers_key_not_the_callers(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        out = await _call("deposit_text", {"text": "notes", "tags": ["scratch", f"project:{B}"]})
        assert await self._entry_tags(out["corpus_entry_id"]) == ["scratch", f"project:{A}"]

    async def test_a_caller_cannot_name_a_project_on_an_unbound_server_either(
        self, db_session: Any
    ) -> None:
        out = await _call("deposit_text", {"text": "notes", "tags": [f"project:{B}"]})
        # No key, and no global entry either: the agent's write is unattributed.
        assert await self._entry_tags(out["corpus_entry_id"]) == ["scope:unattributed"]

    async def test_an_assertion_may_cite_its_own_projects_source_only(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        from mcp.server.fastmcp.exceptions import ToolError

        w = await _world(db_session)
        args = {"content": "A claim.", "subject_names": ["x"], "confidence": 0.5}
        page = await source(db_session, "page2", ["web"])
        await db_session.commit()

        for foreign in (w["entry_b"], page[0]):  # another project's, and a global one
            with pytest.raises(ToolError, match="is not a source of project"):
                await _call("particle_assert", {**args, "corpus_entry_id": foreign})


class TestBoundMcpLinks:
    """A bound agent may link beliefs only within one observer scope.

    A ``CO_EVIDENTIAL`` edge unions the two groups' sources in the scope join,
    so a link across scopes would move a belief into another project's view.
    """

    @pytest.fixture(autouse=True)
    def _writes_enabled(self) -> None:
        get_config().mcp.write.enabled_stores = [DEFAULT_STORE]
        # The world's beliefs are this agent's, so the ownership guard passes and
        # each test reaches the scope rule it pins.
        get_config().mcp.write.asserter_identity = "test-agent"

    async def _link(self, a: str, b: str) -> Any:
        return await _call("link_add", {"particle_a": a, "particle_b": b})

    async def test_a_link_within_the_bound_project_is_written(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        w = await _world(db_session)
        also_mine = await belief(
            db_session,
            "Project A deploys weekly.",
            await source(db_session, "a2", project_source_tags(A)),
            calibration_source=AGENT,
        )
        await db_session.commit()
        out = await self._link(w["mine"], also_mine.id)
        assert out["verdict"] == "LINKED"

    @pytest.mark.parametrize(
        ("partner", "refusal"),
        [
            # Not in view for the bound project: refused before any link is weighed.
            ("theirs", "is not in view for project"),
            ("unattributed", "is not in view for project"),
            # In view (global), but the link would widen this project's belief.
            ("world", "particles links add"),
        ],
    )
    async def test_a_link_across_scopes_is_refused(
        self, db_session: Any, bound_to_a: None, partner: str, refusal: str
    ) -> None:
        from mcp.server.fastmcp.exceptions import ToolError

        from particles.store.relation_store import get_relations_for_particle

        w = await _world(db_session)
        keyless = await belief(
            db_session,
            "A harvested note.",
            await source(db_session, "u", ["claude-code"]),
            calibration_source=AGENT,
        )
        await db_session.commit()
        other = keyless.id if partner == "unattributed" else w[partner]
        with pytest.raises(ToolError, match=refusal):
            await self._link(w["mine"], other)
        assert await get_relations_for_particle(db_session, w["mine"]) == []

    async def test_an_unbound_server_links_across_scopes(self, db_session: Any) -> None:
        w = await _world(db_session)
        assert (await self._link(w["mine"], w["theirs"]))["verdict"] == "LINKED"

    async def test_a_store_never_rescoped_is_not_checked(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        w = await _world(db_session, rescope=False)
        assert (await self._link(w["mine"], w["world"]))["verdict"] == "LINKED"


class TestBoundMcpMutations:
    """A bound agent changes only beliefs in view for its project.

    Every project's server shares one asserter identity, so the ownership guard
    alone let a server bound to one project retract, revise or retag a belief
    only another project sees (security review D11). Scope stays a relevance
    default: an unbound server, or the operator, still can.
    """

    @pytest.fixture(autouse=True)
    def _writes_enabled(self) -> None:
        get_config().mcp.write.enabled_stores = [DEFAULT_STORE]
        get_config().mcp.write.asserter_identity = "test-agent"

    @pytest.mark.parametrize(
        ("tool", "args"),
        [
            ("particle_retract", {"reason": "stale"}),
            ("particle_tag", {"tags": ["x"]}),
            ("particle_untag", {"tags": ["x"]}),
        ],
    )
    async def test_another_projects_belief_is_refused(
        self, db_session: Any, bound_to_a: None, tool: str, args: dict[str, Any]
    ) -> None:
        from mcp.server.fastmcp.exceptions import ToolError

        from particles.core.status import Status
        from particles.store.particle_store import get_particle

        w = await _world(db_session)
        with pytest.raises(ToolError, match="is not in view for project '-proj-a'"):
            await _call(tool, {"particle_id": w["theirs"], **args})
        theirs = await get_particle(db_session, w["theirs"])
        assert theirs is not None and theirs.status is Status.ACTIVE

    async def test_a_supersede_of_another_projects_belief_is_refused(
        self, db_session: Any, bound_to_a: None
    ) -> None:
        from mcp.server.fastmcp.exceptions import ToolError

        w = await _world(db_session)
        with pytest.raises(ToolError, match="is not in view for project"):
            await _call(
                "particle_supersede",
                {
                    "supersedes_id": w["theirs"],
                    "content": "Project B deploys on Tuesdays.",
                    "subject_names": ["deploys"],
                    "confidence": 0.5,
                    "source_excerpt": "B moved its deploys",
                },
            )

    async def test_a_belief_in_view_is_changed(self, db_session: Any, bound_to_a: None) -> None:
        w = await _world(db_session)
        assert (await _call("particle_tag", {"particle_id": w["mine"], "tags": ["x"]}))[
            "added"
        ] == ["x"]
        out = await _call("particle_retract", {"particle_id": w["mine"], "reason": "stale"})
        assert out["verdict"] == "RETRACTED"

    async def test_an_unbound_server_is_not_checked(self, db_session: Any) -> None:
        w = await _world(db_session)
        out = await _call("particle_retract", {"particle_id": w["theirs"], "reason": "stale"})
        assert out["verdict"] == "RETRACTED"


def test_the_link_rule_holds_over_the_http_transport(
    cli_db: Any, monkeypatch: pytest.MonkeyPatch, bound_to_a: None
) -> None:
    """``HttpBackend`` carries the binding and ``POST /particles/link`` enforces it."""
    import asyncio

    import httpx

    from particles.config import reset_config
    from particles.db import session_scope

    monkeypatch.setenv("PARTICLES_ENGINE_BASE_URL", "https://engine.test")
    # A keyless engine serves reads only: key the engine and send it.
    monkeypatch.setenv("PARTICLES_API_KEY", TEST_ENGINE_KEY)
    monkeypatch.setenv("PARTICLES_ENGINE_TOKEN", TEST_ENGINE_KEY)
    reset_config()
    get_config().mcp.write.enabled_stores = [DEFAULT_STORE]
    get_config().mcp.write.asserter_identity = "test-agent"
    # Served only for loopback names and api.allowed_hosts (security review
    # 2026-10-24, N1).
    get_config().api.allowed_hosts = ["engine.test"]

    from particles.api.app import app as fastapi_app

    recorded: list[str] = []

    async def _recorder(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            recorded.append(scope["path"])
        await fastapi_app(scope, receive, send)

    real_async_client = httpx.AsyncClient

    def _asgi_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_async_client(
            transport=httpx.ASGITransport(app=_recorder),
            base_url=kwargs["base_url"],
            headers=kwargs["headers"],
        )

    monkeypatch.setattr("particles.api.client.http.egress_client", _asgi_client)

    async def _seed() -> dict[str, str]:
        async with session_scope() as session:
            return await _world(session)

    w = asyncio.run(_seed())

    from mcp.server.fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match="particles links add"):
        asyncio.run(_call("link_add", {"particle_a": w["mine"], "particle_b": w["world"]}))
    with pytest.raises(ToolError, match="is not in view for project"):
        asyncio.run(_call("link_add", {"particle_a": w["mine"], "particle_b": w["theirs"]}))
    assert "/particles/link" in recorded


class TestGraphView:
    async def test_a_subjects_neighbourhood_is_read_through_the_observer(
        self, db_session: Any
    ) -> None:
        from particles.core.schema import Subject
        from particles.operations.graph_view import build_graph_data
        from particles.store.subject_store import insert_subject

        subject = Subject(canonical_name="deploys", asserted_by="t")
        await insert_subject(db_session, subject)
        in_a = await source(db_session, "a", project_source_tags(A))
        in_b = await source(db_session, "b", project_source_tags(B))
        mine = await belief(db_session, "A deploys on Fridays.", in_a, subject_ids=[subject.id])
        theirs = await belief(db_session, "B deploys on Mondays.", in_b, subject_ids=[subject.id])
        await rescoped(db_session)
        await db_session.commit()

        def particle_ids(graph: Any) -> set[str]:
            return {pid for pid in (mine.id, theirs.id) if pid in graph.model_dump_json()}

        scoped = await build_graph_data(db_session, subject_id=subject.id, observer_project=A)
        whole = await build_graph_data(db_session, subject_id=subject.id)

        assert particle_ids(scoped) == {mine.id}
        assert particle_ids(whole) == {mine.id, theirs.id}

    async def test_a_link_between_neighbours_is_read_through_the_observer(
        self, db_session: Any
    ) -> None:
        """The link gather selects beliefs by subject, not by id.

        So it passes the observer predicate like the scope's own particles: a
        belief another project states neither renders on a link nor counts
        toward the link's particle count.
        """
        from particles.core.schema import Subject
        from particles.operations.graph_view import build_graph_data
        from particles.store.subject_store import insert_subject

        anchor, left, right = (
            Subject(canonical_name=name, asserted_by="t") for name in ("hub", "left", "right")
        )
        for s in (anchor, left, right):
            await insert_subject(db_session, s)
        in_a = await source(db_session, "a", project_source_tags(A))
        in_b = await source(db_session, "b", project_source_tags(B))
        await belief(db_session, "The hub uses left.", in_a, subject_ids=[anchor.id, left.id])
        await belief(db_session, "The hub uses right.", in_a, subject_ids=[anchor.id, right.id])
        mine = await belief(db_session, "Left feeds right.", in_a, subject_ids=[left.id, right.id])
        theirs = await belief(
            db_session, "Left blocks right.", in_b, subject_ids=[left.id, right.id]
        )
        await rescoped(db_session)
        await db_session.commit()

        def link_count(graph: Any) -> int:
            pair = tuple(sorted((left.id, right.id)))
            return next(x.particle_count for x in graph.links if (x.source, x.target) == pair)

        scoped = await build_graph_data(db_session, subject_id=anchor.id, observer_project=A)
        whole = await build_graph_data(db_session, subject_id=anchor.id)

        assert mine.id in scoped.particles and theirs.id not in scoped.particles
        assert link_count(scoped) == 1
        assert {mine.id, theirs.id} <= set(whole.particles)
        assert link_count(whole) == 2

    async def test_the_overview_groups_through_the_observer(self, db_session: Any) -> None:
        """The overview reads the whole neighbourhood's links, and
        each passes the observer predicate: a belief another project states
        joins no group and counts on no part."""
        from particles.core.schema import Subject
        from particles.operations.graph_view import build_graph_data
        from particles.store.subject_store import insert_subject

        anchor, left, right = (
            Subject(canonical_name=name, asserted_by="t") for name in ("hub", "left", "right")
        )
        for s in (anchor, left, right):
            await insert_subject(db_session, s)
        in_a = await source(db_session, "a", project_source_tags(A))
        in_b = await source(db_session, "b", project_source_tags(B))
        await belief(db_session, "The hub uses left.", in_a, subject_ids=[anchor.id, left.id])
        await belief(db_session, "The hub uses right.", in_a, subject_ids=[anchor.id, right.id])
        await belief(db_session, "The hub ships right.", in_b, subject_ids=[anchor.id, right.id])
        await belief(db_session, "Left blocks right.", in_b, subject_ids=[left.id, right.id])
        await rescoped(db_session)
        await db_session.commit()

        scoped = await build_graph_data(
            db_session, subject_id=anchor.id, view="groups", observer_project=A
        )
        whole = await build_graph_data(db_session, subject_id=anchor.id, view="groups")

        assert [(g.kind, g.member_count, g.particle_count) for g in scoped.groups] == [
            ("ungrouped", 2, 2)
        ]
        assert [(g.kind, g.member_count, g.particle_count) for g in whole.groups] == [
            ("group", 2, 3)
        ]


class TestWidenedMcpReads:
    """Every filtered MCP read, unwidened and widened, on a project-bound server.

    Pins today's behaviour: ``all_projects=False`` sees global beliefs plus the
    bound project's and never another project's; ``all_projects=True`` also
    returns the other project's belief and discloses the widening in
    ``observer``. Widening is the caller's to lift, one call at a time.

    That the caller may lift it at all is an open question: the Atlas report
    lists caller-liftable widening under "Avoid", and removing it would mean
    amending the per-call widening rule. If that changes, change
    this test with it.
    """

    FINGERPRINT = "ab" * 32

    @pytest.fixture(autouse=True)
    def _no_model(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        """The embedding model and the NL answer are the only seams replaced."""
        import particles.operations.query.main as qmain
        from particles import embeddings as ep

        model = MagicMock()
        model.encode = MagicMock(return_value=[np.ones(4, dtype=np.float32)])
        original = ep._embedding_model
        ep.set_embedding_model(model)
        monkeypatch.setattr(qmain, "_generate_response", AsyncMock(return_value="answer"))
        try:
            yield
        finally:
            ep.set_embedding_model(original)

    async def _world(self, session: Any) -> dict[str, str]:
        """One subject and one fingerprint shared by all three beliefs, so each
        tool's selector reaches every one of them and only the observer decides."""
        from particles.core.schema import Subject
        from particles.store.subject_store import insert_subject

        subject = Subject(canonical_name="deploys", asserted_by="t")
        await insert_subject(session, subject)
        shared = {"subject_ids": [subject.id], "context_fingerprint": self.FINGERPRINT}
        in_a = await source(session, "a", project_source_tags(A))
        in_b = await source(session, "b", project_source_tags(B))
        mine = await belief(session, "Project A deploys on Fridays.", in_a, **shared)
        theirs = await belief(session, "Project B deploys on Mondays.", in_b, **shared)
        world = await belief(
            session, "Pluto has five known moons.", await source(session, "p", ["web"]), **shared
        )
        await rescoped(session)
        await session.commit()
        return {"mine": mine.id, "theirs": theirs.id, "world": world.id, "subject": subject.id}

    @staticmethod
    def _args(tool: str, w: dict[str, str]) -> dict[str, Any]:
        match tool:
            case "query":
                return {"question": "When does each project deploy?"}
            case "particles_list":
                return {"status": "ACTIVE"}
            case "particle_search":
                return {"fingerprint": TestWidenedMcpReads.FINGERPRINT}
            case "graph_view":
                return {"subject_id": w["subject"]}
        raise AssertionError(tool)

    @staticmethod
    def _ids(tool: str, out: dict[str, Any]) -> set[str]:
        if tool == "graph_view":
            return set(out["particles"])
        return {p["id"] for p in out["particles"]}

    @pytest.mark.parametrize("tool", ["query", "particles_list", "particle_search", "graph_view"])
    async def test_widening_crosses_projects_and_says_so(
        self, db_session: Any, bound_to_a: None, tool: str
    ) -> None:
        w = await self._world(db_session)
        args = self._args(tool, w)

        unwidened = await _call(tool, args)
        widened = await _call(tool, {**args, "all_projects": True})

        assert self._ids(tool, unwidened) == {w["mine"], w["world"]}
        assert unwidened["observer"] == {"project": A, "all_projects": False}
        assert self._ids(tool, widened) == {w["mine"], w["world"], w["theirs"]}
        assert widened["observer"] == {"project": A, "all_projects": True}
