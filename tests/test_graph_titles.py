# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Written group titles end to end: ``operations/graph_titles.py``.

The writer (plan, request, answer check, storage), the read path of
``build_graph_data`` (match, reader's check, wire field) and the store. The
model is never called: every test stubs the one completion call the writer
makes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from particles.config import NetworkConfig, get_config
from particles.core.status import Status
from particles.operations import graph_titles
from particles.operations.graph_titles import (
    INNER_GROUPS_RULE,
    INNER_PROMPT_VERSION,
    PROMPT_VERSION,
    TitlesUnavailable,
    parse_answer,
    plan_inner_titles,
    plan_titles,
    unavailable_reason,
    write_inner_titles,
    write_titles,
)
from particles.operations.graph_view import build_graph_data, lens_visible_ids
from particles.store.graph_title_store import (
    SECOND_LEVEL,
    add_title,
    delete_titles_touching,
    list_titles,
)
from particles.store.particle_store import insert_particle, update_particle_status
from tests.test_graph_exporter import (
    EMB,
    T2000,
    _particle,
    _seed_grouped_neighbourhood,
    _seed_two_level_neighbourhood,
)

WRITER = "anthropic:test-model"


class FakeModel:
    """Stands in for the one completion call, and records what it was sent."""

    def __init__(self, *titles: object, reply: str | None = None) -> None:
        self.titles = titles
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self, purpose: str, prompt: str, *, max_tokens: int, system: str | None = None
    ) -> tuple[str, str]:
        self.calls.append({"purpose": purpose, "prompt": prompt, "system": system})
        if self.reply is not None:
            return self.reply, WRITER
        entries = [{"group": i, "title": title} for i, title in enumerate(self.titles, start=1)]
        return json.dumps({"titles": entries}), WRITER


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An engine that holds a key for the title purpose's provider."""
    monkeypatch.setattr("particles.secrets.get_anthropic_api_key_optional", lambda: "test-key")


def _model(monkeypatch: pytest.MonkeyPatch, *titles: object, reply: str | None = None) -> FakeModel:
    fake = FakeModel(*titles, reply=reply)
    monkeypatch.setattr(graph_titles, "complete_with_provider_model", fake)
    return fake


def _answers(monkeypatch: pytest.MonkeyPatch, *each: tuple[object, ...]) -> FakeModel:
    """A model that answers its first request with ``each[0]``, its second with ``each[1]``."""
    fake = FakeModel()
    replies = iter(each)

    async def answer(
        purpose: str, prompt: str, *, max_tokens: int, system: str | None = None
    ) -> tuple[str, str]:
        fake.titles = next(replies)
        return await fake(purpose, prompt, max_tokens=max_tokens, system=system)

    monkeypatch.setattr(graph_titles, "complete_with_provider_model", answer)
    return fake


def _titles(data: Any) -> list[str | None]:
    return [g.title.text if g.title is not None else None for g in data.groups]


@pytest.mark.asyncio
class TestWriteAndRead:
    async def test_a_written_title_is_shown_above_its_caption(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        fake = _model(monkeypatch, "Feed pipeline stages", "Echo and Foxtrot links")
        report = await write_titles(db_session, ids["a"])
        assert (report.requests, report.written, report.declined, report.kept) == (1, 2, 0, 0)
        assert report.provider_model == WRITER
        assert [call["purpose"] for call in fake.calls] == ["group_title"]

        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert _titles(data) == ["Feed pipeline stages", "Echo and Foxtrot links", None]
        # The caption is unchanged, on every part.
        assert [g.caption for g in data.groups] == [
            "Gamma, Beta, Delta",
            "Echo, Foxtrot",
            "linked only to Anchor",
        ]
        title = data.groups[0].title
        assert title is not None
        assert (title.source, title.written_by, title.members) == ("model", WRITER, 3)
        assert title.claims == len(title.basis_particle_ids) > 0
        assert set(title.basis_particle_ids) <= {p.id for p in w["p"].values()}
        assert any(
            line.startswith(f"2 group title(s) were written by {WRITER}")
            and "not a belief the store holds" in line
            for line in data.disclosures
        )

    async def test_the_request_quotes_claims_inside_a_fence(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        fake = _model(monkeypatch, "One", "Two")
        await write_titles(db_session, w["ids"]["a"])
        call = fake.calls[0]
        assert call["system"].startswith("You name groups of subjects")
        assert "SECURITY:" in call["system"]
        # A first writing carries no kept or earlier title, so it is sent
        # under the instruction the owner read and nothing more.
        assert "Further rules for this request" not in call["system"]
        prompt = call["prompt"]
        assert prompt.startswith('<groups nonce="') and "Anchor: Anchor" in prompt
        assert "## Group 1 (3 members)" in prompt and "## Group 2 (2 members)" in prompt
        assert "- Gamma (links inside the group: 3, leaving it: 1)" in prompt
        assert "* Beta feeds Gamma" in prompt
        # The instruction is never in the fenced, untrusted turn.
        assert "Reply with JSON only" not in prompt

    async def test_a_render_calls_no_model_and_is_the_same_twice(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        _model(monkeypatch, "One", "Two")
        await write_titles(db_session, w["ids"]["a"])

        async def refuse(*_: Any, **__: Any) -> tuple[str, str]:
            raise AssertionError("a render called the model")

        monkeypatch.setattr(graph_titles, "complete_with_provider_model", refuse)
        monkeypatch.setattr("particles.llm.registry.complete_with_provider_model", refuse)
        first = await build_graph_data(db_session, subject_id=w["ids"]["a"], view="groups")
        again = await build_graph_data(db_session, subject_id=w["ids"]["a"], view="groups")
        assert first.model_dump_json() == again.model_dump_json()
        assert _titles(first)[:2] == ["One", "Two"]

    async def test_a_second_run_sends_nothing(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        fake = _model(monkeypatch, "One", "Two")
        await write_titles(db_session, w["ids"]["a"])
        report = await write_titles(db_session, w["ids"]["a"])
        assert (report.requests, report.written, report.kept) == (0, 0, 2)
        assert len(fake.calls) == 1

    async def test_an_opened_part_carries_its_title(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        _model(monkeypatch, "One", "Two")
        await write_titles(db_session, ids["a"])
        opened = await build_graph_data(db_session, subject_id=ids["a"], part=ids["e"])
        assert _titles(opened) == ["Two"]

    async def test_an_answer_that_fails_the_check_is_stored_as_no_title(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        fake = _model(monkeypatch, "x" * 81, "Two\nlines")
        report = await write_titles(db_session, w["ids"]["a"])
        assert (report.written, report.declined) == (0, 2)
        assert [verdict for _, _, verdict in report.outcomes] == [
            "over 80 characters",
            "more than one line",
        ]
        rows = await list_titles(db_session, w["ids"]["a"])
        assert [row.title for row in rows] == [None, None]
        data = await build_graph_data(db_session, subject_id=w["ids"]["a"], view="groups")
        assert _titles(data) == [None, None, None]
        # A recorded "no title" is not asked again while the group stands.
        again = await write_titles(db_session, w["ids"]["a"])
        assert again.requests == 0 and len(fake.calls) == 1

    async def test_an_answer_that_names_the_anchor_is_stored_as_no_title(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        # "the anchor" is a common noun; "Anchor" is the subject's name.
        _model(monkeypatch, "What the anchor feeds", "Echo and Foxtrot beside Anchor")
        report = await write_titles(db_session, w["ids"]["a"])
        assert [(title, verdict) for _, title, verdict in report.outcomes] == [
            ("What the anchor feeds", "ok"),
            (None, "names the anchor"),
        ]
        assert (report.written, report.declined) == (1, 1)

    async def test_a_url_and_a_repeated_title_are_refused(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        _model(monkeypatch, "Feed stages", "feed stages")
        report = await write_titles(db_session, w["ids"]["a"])
        assert [(t, v) for _, t, v in report.outcomes] == [
            ("Feed stages", "ok"),
            (None, "repeats another title"),
        ]

    async def test_an_unreadable_reply_stores_nothing(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        _model(monkeypatch, reply="I cannot help with that.")
        report = await write_titles(db_session, w["ids"]["a"])
        assert report.failed is not None and report.failed.startswith("ValueError")
        assert await list_titles(db_session, w["ids"]["a"]) == []


@pytest.mark.asyncio
class TestReadersCheck:
    """A title is shown only to a reader who can see everything it was written from."""

    async def _written(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        w = await _seed_grouped_neighbourhood(db_session)
        _model(monkeypatch, "One", "Two")
        await write_titles(db_session, w["ids"]["a"])
        return w["ids"], w["p"]

    async def test_a_retracted_claim_withholds_the_title_that_quotes_it(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids, p = await self._written(db_session, monkeypatch)
        await update_particle_status(db_session, p["bc1"].id, Status.RETRACTED)
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        by_caption = {g.caption: g.title for g in data.groups}
        assert by_caption["Gamma, Beta, Delta"] is None
        assert by_caption["Echo, Foxtrot"] is not None

    async def test_a_claim_below_the_readers_floor_withholds_the_title(
        self, db_session: Any, keyed: None
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        await add_title(
            db_session,
            anchor_subject_id=ids["a"],
            title="Rests on a weak claim",
            member_ids=[ids["c"], ids["b"], ids["d"]],
            listed_ids=[ids["c"], ids["b"], ids["d"]],
            basis_particle_ids=[p["bc1"].id, p["ce"].id],
            provider_model=WRITER,
            prompt_version=PROMPT_VERSION,
        )
        shown = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert _titles(shown)[0] == "Rests on a weak claim"
        floored = await build_graph_data(
            db_session, subject_id=ids["a"], view="groups", min_particle_confidence=0.5
        )
        assert all(g.title is None for g in floored.groups)

    async def test_a_listed_member_outside_the_neighbourhood_withholds_the_title(
        self, db_session: Any, keyed: None
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        # Hotel is not one hop from the anchor; the title still matches the
        # group, since three of its four listed members are in it.
        listed = [ids["c"], ids["b"], ids["d"], ids["h"]]
        await add_title(
            db_session,
            anchor_subject_id=ids["a"],
            title="Names a subject the reader cannot see",
            member_ids=listed,
            listed_ids=listed,
            basis_particle_ids=[p["bc1"].id],
            provider_model=WRITER,
            prompt_version=PROMPT_VERSION,
        )
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert all(g.title is None for g in data.groups)

    async def test_a_claim_outside_the_observers_view_withholds_the_title(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids, p = await self._written(db_session, monkeypatch)
        from particles.operations import graph_view
        from particles.operations.query.observer_scope import ScopeFilter

        # Hiding one of the two Beta-Gamma claims leaves the division as it
        # was and takes one quoted claim out of this reader's view.
        hidden = p["bc2"].id

        async def scoped(_session: Any, particles: Any, _project: Any, **_: Any) -> ScopeFilter:
            kept = frozenset(q.id for q in particles) - {hidden}
            return ScopeFilter(kept, engaged=True, total=len(particles), unattributed=0)

        monkeypatch.setattr(graph_view, "filter_visible", scoped)
        data = await build_graph_data(
            db_session, subject_id=ids["a"], view="groups", observer_project="proj"
        )
        by_caption = {g.caption: g.title for g in data.groups}
        assert by_caption["Gamma, Beta, Delta"] is None
        assert by_caption["Echo, Foxtrot"] is not None
        unscoped = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert _titles(unscoped)[:2] == ["One", "Two"]

    async def test_the_lens_hides_a_claim_asserted_after_the_as_of_instant(
        self, db_session: Any
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        from particles.operations.query.as_of import load_as_of_view

        ids = {w["p"]["bc1"].id, "no-such-particle"}
        common: dict[str, Any] = {
            "include_non_asserted": False,
            "observer_project": None,
            "min_particle_confidence": 0.0,
        }
        now = await lens_visible_ids(db_session, ids, view=None, as_of=None, **common)
        assert now == {w["p"]["bc1"].id}
        view = await load_as_of_view(db_session, T2000)
        then = await lens_visible_ids(db_session, ids, view=view, as_of=T2000, **common)
        assert then == set()


@pytest.mark.asyncio
class TestStoredRowsOverTime:
    async def test_a_title_that_quotes_a_retired_claim_is_dropped_and_offered_to_no_request(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        _model(monkeypatch, "Old words for the feed group", "Two")
        await write_titles(db_session, ids["a"])
        await update_particle_status(db_session, p["bc1"].id, Status.RETRACTED)
        await db_session.flush()

        plan = await plan_titles(db_session, ids["a"])
        assert len(plan.stale_ids) == 1 and len(plan.groups) == 1
        assert "Old words for the feed group" not in plan.prompt
        assert plan.groups[0].earlier is None
        # The other group keeps its title, which the new one must differ from.
        assert plan.kept_titles == ("Two",)
        assert "Titles already in use by the anchor's other groups:\n- Two" in plan.prompt
        assert graph_titles.KEPT_TITLES_RULE in plan.system
        assert graph_titles.EARLIER_TITLE_RULE not in plan.system

        fake = _model(monkeypatch, "New words")
        report = await write_titles(db_session, ids["a"])
        assert (report.written, report.dropped, report.reworded) == (1, 1, 0)
        assert "Old words" not in fake.calls[0]["prompt"]
        assert sorted(row.title or "" for row in await list_titles(db_session, ids["a"])) == [
            "New words",
            "Two",
        ]

    async def test_a_title_of_a_changed_group_is_offered_to_be_kept(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        # A title written for a group whose listed members were Beta, Delta
        # and two subjects that have since left: it shares two members with
        # the present group and does not match it.
        gone = ["gone-1", "gone-2"]
        await add_title(
            db_session,
            anchor_subject_id=ids["a"],
            title="Earlier name",
            member_ids=[ids["b"], ids["d"], *gone],
            listed_ids=[ids["b"], ids["d"], *gone],
            basis_particle_ids=[p["cd"].id],
            provider_model=WRITER,
            prompt_version=PROMPT_VERSION,
            written_at=datetime.now(UTC) - timedelta(days=2),
        )
        plan = await plan_titles(db_session, ids["a"])
        assert len(plan.groups) == 2 and len(plan.unmatched_ids) == 1
        assert "Earlier title of a group much like this one: Earlier name" in plan.prompt
        assert graph_titles.EARLIER_TITLE_RULE in plan.system
        assert graph_titles.KEPT_TITLES_RULE not in plan.system
        assert [g.earlier.title if g.earlier else None for g in plan.groups] == [
            "Earlier name",
            None,
        ]

        _model(monkeypatch, "A different name", "Two")
        report = await write_titles(db_session, ids["a"])
        assert (report.written, report.reworded, report.dropped) == (2, 1, 1)
        assert sorted(row.title or "" for row in await list_titles(db_session, ids["a"])) == [
            "A different name",
            "Two",
        ]

    async def test_a_kept_title_is_not_counted_as_reworded(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        await add_title(
            db_session,
            anchor_subject_id=ids["a"],
            title="Earlier name",
            member_ids=[ids["b"], ids["d"], "gone-1", "gone-2"],
            listed_ids=[ids["b"], ids["d"], "gone-1", "gone-2"],
            basis_particle_ids=[p["cd"].id],
            provider_model=WRITER,
            prompt_version=PROMPT_VERSION,
        )
        _model(monkeypatch, "Earlier name", "Two")
        report = await write_titles(db_session, ids["a"])
        assert (report.written, report.reworded) == (2, 0)

    async def test_an_older_prompt_version_is_shown_until_it_is_rewritten(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        members = [ids["c"], ids["b"], ids["d"]]
        await add_title(
            db_session,
            anchor_subject_id=ids["a"],
            title="From the old prompt",
            member_ids=members,
            listed_ids=members,
            basis_particle_ids=[p["bc1"].id],
            provider_model=WRITER,
            prompt_version="group-title-v0",
            written_at=datetime.now(UTC) - timedelta(days=1),
        )
        before = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert _titles(before)[0] == "From the old prompt"
        _model(monkeypatch, "From the new prompt", "Two")
        report = await write_titles(db_session, ids["a"])
        assert (report.written, report.dropped) == (2, 1)
        after = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert _titles(after)[:2] == ["From the new prompt", "Two"]

    async def test_a_title_of_a_group_counted_with_the_smaller_ones_is_kept_and_not_asked(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        _model(monkeypatch, "One", "Two")
        await write_titles(db_session, ids["a"])
        monkeypatch.setattr(get_config().graph, "max_groups", 1)
        plan = await plan_titles(db_session, ids["a"])
        # Echo and Foxtrot now sit in the "smaller groups" part: their title
        # still belongs to a group of the division, and that part gets none.
        assert (plan.shown_groups, plan.kept, plan.unmatched_ids, plan.groups) == (1, 1, (), ())
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert _titles(data) == ["One", None, None]

    async def test_one_new_member_does_not_move_a_title(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        fake = _model(monkeypatch, "One", "Two")
        await write_titles(db_session, ids["a"])
        # Golf joins Echo and Foxtrot's group through one new particle.
        await insert_particle(
            db_session, _particle("Golf feeds Echo", subject_ids=[ids["g"], ids["e"]]), EMB
        )
        await insert_particle(
            db_session, _particle("Golf feeds Foxtrot", subject_ids=[ids["g"], ids["f"]]), EMB
        )
        await db_session.flush()
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        by_lead = {g.members[0].label: g.title.text for g in data.groups if g.title}
        # The group is now three subjects, and its title stayed on it.
        assert by_lead == {"Gamma": "One", "Echo": "Two"}
        assert {g.member_count for g in data.groups if g.title} == {3}
        again = await write_titles(db_session, ids["a"])
        assert again.requests == 0 and len(fake.calls) == 1


@pytest.mark.asyncio
class TestUnavailable:
    async def test_no_key_refuses_before_anything_is_read_or_sent(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        fake = _model(monkeypatch, "One", "Two")
        assert unavailable_reason() == "no API key for the group_title provider"
        with pytest.raises(TitlesUnavailable, match="no API key"):
            await write_titles(db_session, w["ids"]["a"])
        assert fake.calls == [] and await list_titles(db_session, w["ids"]["a"]) == []

    async def test_refused_egress_is_named_and_reroutes_nothing(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        fake = _model(monkeypatch, "One", "Two")
        monkeypatch.setattr(get_config(), "network", NetworkConfig(egress="none"))
        reason = unavailable_reason()
        assert reason is not None and reason.startswith("egress: network.egress does not allow")
        with pytest.raises(TitlesUnavailable, match="egress"):
            await write_titles(db_session, w["ids"]["a"])
        assert fake.calls == [] and await list_titles(db_session, w["ids"]["a"]) == []

    async def test_no_overview_means_nothing_to_title(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import run_cycle_pass

        w = await _seed_grouped_neighbourhood(db_session)
        monkeypatch.setattr(get_config().graph, "max_nodes", 6)
        monkeypatch.setattr(get_config().graph, "neighbour_links", False)
        fake = _model(monkeypatch, "One", "Two")
        # With the links off no render is an overview, so no title can be shown.
        assert unavailable_reason() == (
            "graph.neighbour_links is false, so no overview is shown to title"
        )
        assert (await plan_titles(db_session, w["ids"]["a"])).overview is False
        run = await run_cycle_pass(db_session)
        assert (run.subjects, run.requests) == (0, 0) and fake.calls == []

    async def test_a_provider_failure_is_reported_and_stores_nothing(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)

        async def broken(*_: Any, **__: Any) -> tuple[str, str]:
            raise RuntimeError("upstream timed out")

        monkeypatch.setattr(graph_titles, "complete_with_provider_model", broken)
        report = await write_titles(db_session, w["ids"]["a"])
        assert report.failed == "RuntimeError: upstream timed out"
        assert (report.written, report.requests) == (0, 1)
        assert await list_titles(db_session, w["ids"]["a"]) == []

    async def test_the_switch_stops_writing_and_not_reading(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        fake = _model(monkeypatch, "One", "Two")
        await write_titles(db_session, ids["a"])
        monkeypatch.setattr(get_config().graph, "group_titles", False)
        assert unavailable_reason() == "graph.group_titles is false"
        with pytest.raises(TitlesUnavailable):
            await write_titles(db_session, ids["a"])
        assert len(fake.calls) == 1
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")
        assert _titles(data)[:2] == ["One", "Two"]


@pytest.mark.asyncio
class TestCyclePass:
    """The consolidation cycle's pass: which subjects it covers, and the budget."""

    async def test_it_titles_the_subjects_shown_as_an_overview(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import plan_cycle_pass, run_cycle_pass

        w = await _seed_grouped_neighbourhood(db_session)
        # Seven subjects in the anchor's neighbourhood, five in the next largest.
        monkeypatch.setattr(get_config().graph, "max_nodes", 6)
        assert (await plan_cycle_pass(db_session))[:2] == (1, 2)
        fake = _model(monkeypatch, "One", "Two")
        run = await run_cycle_pass(db_session)
        assert (run.subjects, run.requests, run.written, run.kept) == (1, 1, 2, 0)
        assert len(fake.calls) == 1 and "Anchor: Anchor" in fake.calls[0]["prompt"]
        assert len(await list_titles(db_session, w["ids"]["a"])) == 2
        # A night on which every shown group has its title sends nothing.
        again = await run_cycle_pass(db_session)
        assert (again.requests, again.written, again.kept) == (0, 0, 2)
        assert len(fake.calls) == 1
        assert (await plan_cycle_pass(db_session))[1] == 0

    async def test_a_refusing_budget_leaves_the_subjects_as_they_were(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import run_cycle_pass

        w = await _seed_grouped_neighbourhood(db_session)
        monkeypatch.setattr(get_config().graph, "max_nodes", 6)
        fake = _model(monkeypatch, "One", "Two")
        asked: list[float | None] = []

        def refuse(estimate: Any, what: str) -> str | None:
            asked.append(estimate.usd)
            return "spent it all"

        run = await run_cycle_pass(db_session, budget_refusal=refuse)
        assert (run.requests, run.subjects, run.budget_reason) == (0, 0, "spent it all")
        # Only the anchor is shown as an overview, so one subject was due titles.
        assert run.not_reached == 1 and len(asked) == 1 and asked[0] is not None
        assert fake.calls == [] and await list_titles(db_session, w["ids"]["a"]) == []
        assert "not reached" in graph_titles.render_cycle_line(run)

    async def test_subjects_past_the_cap_with_an_overview_are_counted(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import run_cycle_pass
        from particles.store.subject_store import count_active_neighbours

        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        assert await count_active_neighbours(db_session, ids["a"]) == 6
        assert await count_active_neighbours(db_session, ids["h"]) == 1
        monkeypatch.setattr(get_config().graph, "max_nodes", 3)
        monkeypatch.setattr(get_config().graph, "max_titled_anchors", 1)
        _model(monkeypatch, "One", "Two")
        run = await run_cycle_pass(db_session)
        # The next subject in line has four subjects in its neighbourhood.
        assert (run.subjects, run.uncovered) == (1, 1)
        assert "at least 1 further subject(s)" in graph_titles.render_cycle_line(run)
        assert run.payload()["uncovered"] == 1 and "budget_reason" not in run.payload()

    async def test_no_subject_is_covered_at_a_cap_of_zero(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import run_cycle_pass

        await _seed_grouped_neighbourhood(db_session)
        monkeypatch.setattr(get_config().graph, "max_titled_anchors", 0)
        fake = _model(monkeypatch, "One", "Two")
        run = await run_cycle_pass(db_session)
        assert (run.subjects, run.requests, run.uncovered) == (0, 0, 0) and fake.calls == []

    async def test_it_titles_the_groups_inside_a_crowded_group_after_the_subjects_own(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import plan_cycle_pass, run_cycle_pass

        ids = await _seed_two_level_neighbourhood(db_session)
        # Fifteen subjects in the anchor's neighbourhood, eight in the next largest.
        monkeypatch.setattr(get_config().graph, "max_nodes", 10)
        planned = await plan_cycle_pass(db_session)
        assert (planned.subjects, planned.groups) == (1, 2)
        assert (planned.inner_parts, planned.inner_groups, planned.estimate.calls) == (1, 2, 2)

        fake = _answers(
            monkeypatch, ("Seven alike", "Two triangles"), ("First triangle", "Second triangle")
        )
        run = await run_cycle_pass(db_session)
        assert (run.subjects, run.requests, run.written) == (1, 1, 2)
        inner = run.inner
        assert (inner.parts, inner.requests, inner.written, inner.kept) == (1, 1, 2, 0)
        assert run.llm_calls == 2
        # The subject's own request first, then the one that adds the rule.
        assert INNER_GROUPS_RULE not in fake.calls[0]["system"]
        assert INNER_GROUPS_RULE in fake.calls[1]["system"]
        rows = await list_titles(db_session, ids["Anchor"])
        assert sorted(row.level for row in rows) == [1, 1, 2, 2]
        line = graph_titles.render_cycle_line(run)
        assert "; inside 1 crowded group(s): 2 written, 0 kept, 0 dropped" in line
        assert run.payload()["inner"]["written"] == 2

        # A night on which every group of both levels has its title sends nothing.
        again = await run_cycle_pass(db_session)
        assert (again.llm_calls, again.kept, again.inner.kept) == (0, 2, 2)
        assert len(fake.calls) == 2
        assert (await plan_cycle_pass(db_session)).estimate.calls == 0

    async def test_a_budget_that_stops_inside_a_subject_keeps_what_it_did_not_reach(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import run_cycle_pass

        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        monkeypatch.setattr(get_config().graph, "max_nodes", 10)
        # A second-level row that is the title of no group.
        await add_title(
            db_session,
            anchor_subject_id=a,
            title="Of a group long gone",
            member_ids=["gone-1", "gone-2", "gone-3"],
            listed_ids=["gone-1", "gone-2", "gone-3"],
            basis_particle_ids=[],
            provider_model=WRITER,
            prompt_version=INNER_PROMPT_VERSION,
            level=SECOND_LEVEL,
        )
        fake = _answers(
            monkeypatch, ("Seven alike", "Two triangles"), ("First triangle", "Second triangle")
        )
        asked: list[str] = []

        def refuse(estimate: Any, what: str) -> str | None:
            asked.append(what)
            return "spent it all" if what == "next crowded group" else None

        run = await run_cycle_pass(db_session, budget_refusal=refuse)
        assert asked == ["next subject", "next crowded group"]
        # The subject's own titles were written; nothing inside its group was.
        assert (run.subjects, run.requests, run.written) == (1, 1, 2)
        inner = run.inner
        assert (inner.parts, inner.requests, inner.not_reached, inner.dropped) == (1, 0, 1, 0)
        assert (run.budget_reason, run.not_reached) == ("spent it all", 0)
        assert len(fake.calls) == 1
        # The row of no group stays, so a later run can still offer its words.
        assert sorted(row.level for row in await list_titles(db_session, a)) == [1, 1, 2]
        assert "1 request(s) not sent" in graph_titles.render_cycle_line(run)

        later = await run_cycle_pass(db_session)
        assert (later.requests, later.inner.written, later.inner.dropped) == (0, 2, 1)
        titles = {row.title for row in await list_titles(db_session, a, level=SECOND_LEVEL)}
        assert titles == {"First triangle", "Second triangle"}

    async def test_a_failed_request_inside_a_subject_is_counted_and_keeps_the_spare_rows(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import run_cycle_pass

        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        monkeypatch.setattr(get_config().graph, "max_nodes", 10)
        await add_title(
            db_session,
            anchor_subject_id=a,
            title="Of a group long gone",
            member_ids=["gone-1", "gone-2", "gone-3"],
            listed_ids=["gone-1", "gone-2", "gone-3"],
            basis_particle_ids=[],
            provider_model=WRITER,
            prompt_version=INNER_PROMPT_VERSION,
            level=SECOND_LEVEL,
        )
        # One reply only: the subject's own request is answered, the next raises.
        fake = _answers(monkeypatch, ("Seven alike", "Two triangles"))
        run = await run_cycle_pass(db_session)
        assert (run.requests, run.written, run.failed) == (1, 2, 0)
        inner = run.inner
        assert (inner.requests, inner.written, inner.failed, inner.dropped) == (1, 0, 1, 0)
        assert (run.budget_reason, inner.not_reached) == (None, 0)
        assert len(fake.calls) == 1
        assert sorted(row.level for row in await list_titles(db_session, a)) == [1, 1, 2]
        assert "1 request(s) failed" in graph_titles.render_cycle_line(run)


@pytest.mark.asyncio
class TestStore:
    async def test_a_title_goes_with_a_deleted_claim_or_subject(self, db_session: Any) -> None:
        async def row(anchor: str, members: list[str], basis: list[str]) -> str:
            stored = await add_title(
                db_session,
                anchor_subject_id=anchor,
                title="t",
                member_ids=members,
                listed_ids=members,
                basis_particle_ids=basis,
                provider_model=WRITER,
                prompt_version=PROMPT_VERSION,
            )
            return stored.id

        quotes = await row("anchor-1", ["s1", "s2"], ["p1", "p2"])
        names = await row("anchor-1", ["s3", "s4"], ["p3"])
        anchored = await row("anchor-2", ["s5"], ["p4"])
        untouched = await row("anchor-1", ["s6"], ["p5"])
        assert await delete_titles_touching(db_session) == 0
        removed = await delete_titles_touching(
            db_session, particle_ids=["p2"], subject_ids=["s4", "anchor-2"]
        )
        assert removed == 3
        left = [r.id for r in await list_titles(db_session, "anchor-1")]
        assert left == [untouched] and quotes not in left and names not in left
        assert await list_titles(db_session, "anchor-2") == [] and anchored

    async def test_the_corpus_hard_delete_sweeps_titles(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.corpus_delete import purge_particle_index_rows

        w = await _seed_grouped_neighbourhood(db_session)
        ids, p = w["ids"], w["p"]
        _model(monkeypatch, "One", "Two")
        await write_titles(db_session, ids["a"])
        # "Echo feeds Foxtrot" is quoted by the second group's title only.
        await purge_particle_index_rows(db_session, [p["ef"].id])
        assert [row.title for row in await list_titles(db_session, ids["a"])] == ["One"]

    async def test_a_title_is_rendered_through_the_mcp_tool_without_its_claim_ids(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.mcp.tools import graph as graph_tool

        w = await _seed_grouped_neighbourhood(db_session)
        ids = w["ids"]
        _model(monkeypatch, "One", "Two")
        await write_titles(db_session, ids["a"])
        data = await build_graph_data(db_session, subject_id=ids["a"], view="groups")

        class Backend:
            async def graph(self, **_: Any) -> Any:
                return data

        monkeypatch.setattr("particles.api.client.get_backend", lambda: Backend())
        monkeypatch.setattr(graph_tool, "admit", lambda *_, **__: None)
        slim = await graph_tool.graph_view(subject_id=ids["a"], view="groups")
        full = await graph_tool.graph_view(subject_id=ids["a"], view="groups", title_basis=True)
        assert "basis_particle_ids" not in slim["groups"][0]["title"]
        assert slim["groups"][0]["title"]["text"] == "One"
        assert slim["groups"][0]["title"]["claims"] == len(
            full["groups"][0]["title"]["basis_particle_ids"]
        )
        assert slim["groups"][2]["title"] is None


class TestInstruction:
    def test_it_is_the_instruction_the_owners_reading_was_taken_on(self) -> None:
        # The owner read the titles this exact text produced (the second trial
        # of 2026-11-28). A change to it is a change of prompt version and is
        # read again: update the digest only together with PROMPT_VERSION.
        digest = hashlib.sha256(graph_titles.INSTRUCTIONS.encode()).hexdigest()
        assert digest == "7d794a45b001f1c645d7ed9fbdef2805949d281a23a4b6e457428bf810d4a72b"
        assert PROMPT_VERSION == "group-title-v1"


class TestParseAnswer:
    def test_titles_are_read_in_group_order(self) -> None:
        reply = (
            'Here you go:\n{"titles": [{"group": 2, "title": null}, {"group": 1, "title": "A"}]}'
        )
        assert parse_answer(reply, 3) == ["A", None, None]

    @pytest.mark.parametrize("reply", ["no json here", '{"other": 1}', '{"titles": "x"}'])
    def test_a_reply_without_a_titles_list_is_unreadable(self, reply: str) -> None:
        with pytest.raises(ValueError):
            parse_answer(reply, 1)


@pytest.fixture
def crowded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A group with one line between two groups inside it opens as its groups."""
    monkeypatch.setattr(get_config().graph, "part_groups_min_crossing_lines", 1)


@pytest.mark.asyncio
class TestInnerTitles:
    """the groups inside a group that opens as its groups have titles."""

    async def test_they_are_written_stored_at_their_level_and_shown_inside_the_part(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        fake = _model(monkeypatch, "First triangle", "Second triangle")
        reports = await write_inner_titles(db_session, a)
        # One request for the one part that opens as its groups; the seven
        # that all share a particle have no line between groups inside them.
        assert [(r.requests, r.written, r.declined) for r in reports] == [(1, 2, 0)]
        assert len(fake.calls) == 1
        rows = await list_titles(db_session, a)
        assert {row.level for row in rows} == {SECOND_LEVEL}
        assert {row.prompt_version for row in rows} == {INNER_PROMPT_VERSION}

        inside = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="groups")
        assert _titles(inside) == ["First triangle", "Second triangle"]
        assert any(d.startswith("2 group title(s) were written by") for d in inside.disclosures)
        golf = next(g for g in inside.groups if ids["Golf"] in {m.subject_id for m in g.members})
        opened = await build_graph_data(
            db_session, subject_id=a, part=ids["Golf"], depth=2, part_kind="group"
        )
        assert golf.title is not None and _titles(opened) == [golf.title.text]
        # They are titles of no group of the neighbourhood itself.
        top = await build_graph_data(db_session, subject_id=a, view="groups")
        assert all(g.title is None for g in top.groups)

    async def test_the_request_adds_one_rule_and_a_first_level_request_does_not(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        fake = _model(monkeypatch, "One", "Two")
        await write_inner_titles(db_session, ids["Anchor"])
        system = fake.calls[0]["system"]
        assert system.startswith("You name groups of subjects")
        assert f"Further rules for this request:\n{INNER_GROUPS_RULE}" in system
        assert "## Group 1 (3 members)" in fake.calls[0]["prompt"]
        # A member's two counts are its links inside its own triangle, and
        # the one that leaves it for the other triangle.
        assert "- Gamma (links inside the group: 2, leaving it: 1)" in fake.calls[0]["prompt"]
        first = _model(monkeypatch, "Three", "Four")
        await write_titles(db_session, ids["Anchor"])
        assert INNER_GROUPS_RULE not in first.calls[0]["system"]

    async def test_a_second_run_sends_nothing_and_each_level_leaves_the_other_alone(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        fake = _model(monkeypatch, "One", "Two")
        await write_inner_titles(db_session, a)
        assert await write_inner_titles(db_session, a) == [] and len(fake.calls) == 1
        # Writing the neighbourhood's own titles drops no second-level row,
        # though none of them is the title of a group of the neighbourhood.
        _model(monkeypatch, "Seven alike", "Two triangles")
        report = await write_titles(db_session, a)
        assert (report.written, report.dropped) == (2, 0)
        assert sorted(row.level for row in await list_titles(db_session, a)) == [1, 1, 2, 2]
        plan = await plan_inner_titles(db_session, a)
        assert (plan.crowded_parts, plan.shown_groups, plan.kept) == (1, 2, 2)
        assert plan.requests == () and plan.unmatched_ids == () and plan.stale_ids == ()

    async def test_the_enclosing_title_is_never_sent_and_may_not_be_repeated(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        _model(monkeypatch, "Seven alike", "Two triangles")
        await write_titles(db_session, a)
        fake = _model(monkeypatch, "two triangles", "Second triangle")
        reports = await write_inner_titles(db_session, a)
        call = fake.calls[0]
        assert "Two triangles" not in call["system"] and "Two triangles" not in call["prompt"]
        assert "Titles already in use" not in call["prompt"]
        assert [(title, verdict) for _, title, verdict in reports[0].outcomes] == [
            (None, "repeats another title"),
            ("Second triangle", "ok"),
        ]
        inside = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="groups")
        assert _titles(inside) == [None, "Second triangle"]
        assert inside.enclosing is not None and inside.enclosing.title is not None
        assert inside.enclosing.title.text == "Two triangles"

    async def test_a_title_and_a_group_of_different_levels_are_never_matched(
        self, db_session: Any, keyed: None, crowded: None
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        triangle = [ids["Gamma"], ids["Beta"], ids["Delta"]]
        seven = [ids[f"Zulu{i}"] for i in range(7)]

        async def store(title: str, members: list[str], level: int) -> None:
            await add_title(
                db_session,
                anchor_subject_id=a,
                title=title,
                member_ids=members,
                listed_ids=members,
                basis_particle_ids=[],
                provider_model=WRITER,
                prompt_version=PROMPT_VERSION if level == 1 else INNER_PROMPT_VERSION,
                level=level,
            )

        # A first-level row with exactly a second-level group's members, as a
        # group that changed level would leave behind, and the converse.
        await store("Written for a group of the neighbourhood", triangle, 1)
        await store("Written for a group inside one", seven, SECOND_LEVEL)
        inside = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="groups")
        top = await build_graph_data(db_session, subject_id=a, view="groups")
        assert all(g.title is None for g in (*inside.groups, *top.groups))
        # Stored at the right level, each is shown.
        await store("Seven alike", seven, 1)
        await store("First triangle", triangle, SECOND_LEVEL)
        inside = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="groups")
        top = await build_graph_data(db_session, subject_id=a, view="groups")
        assert "First triangle" in _titles(inside) and _titles(top)[0] == "Seven alike"

    async def test_a_part_below_the_threshold_keeps_its_titles_and_is_not_asked(
        self, db_session: Any, keyed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        triangle = [ids["Gamma"], ids["Beta"], ids["Delta"]]
        for title, members in (("Kept", triangle), ("Of no group", [ids["Solo"]])):
            await add_title(
                db_session,
                anchor_subject_id=a,
                title=title,
                member_ids=members,
                listed_ids=members,
                basis_particle_ids=[],
                provider_model=WRITER,
                prompt_version=INNER_PROMPT_VERSION,
                level=SECOND_LEVEL,
            )
        # One line between the two triangles, against the default threshold:
        # the part opens as its subjects, so nothing is asked for it.
        fake = _model(monkeypatch, "Unused")
        plan = await plan_inner_titles(db_session, a)
        assert (plan.crowded_parts, plan.requests) == (0, ())
        assert await write_inner_titles(db_session, a) == [] and fake.calls == []
        # The title of a group inside it stays; the title of no group goes.
        assert [row.title for row in await list_titles(db_session, a)] == ["Kept"]

    async def test_a_failed_request_keeps_the_rows_of_no_group(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        await add_title(
            db_session,
            anchor_subject_id=a,
            title="Of no group",
            member_ids=[ids["Solo"]],
            listed_ids=[ids["Solo"]],
            basis_particle_ids=[],
            provider_model=WRITER,
            prompt_version=INNER_PROMPT_VERSION,
            level=SECOND_LEVEL,
        )
        _model(monkeypatch, reply="no json here")
        reports = await write_inner_titles(db_session, a)
        assert reports[0].failed is not None and reports[0].dropped == 0
        assert [row.title for row in await list_titles(db_session, a)] == ["Of no group"]
        _model(monkeypatch, "One", "Two")
        reports = await write_inner_titles(db_session, a)
        assert reports[0].dropped == 1
        assert sorted(row.title or "" for row in await list_titles(db_session, a)) == ["One", "Two"]

    async def test_a_retracted_claim_withholds_the_title_that_quotes_it(
        self, db_session: Any, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await _seed_two_level_neighbourhood(db_session)
        a = ids["Anchor"]
        # A second claim that names the anchor and Beta. Retiring it leaves
        # Beta a neighbour and changes no link among the neighbours, so the
        # groups stay as they were.
        extra = _particle("Anchor relies on Beta", subject_ids=[a, ids["Beta"]])
        await insert_particle(db_session, extra, EMB)
        triangle = [ids["Gamma"], ids["Beta"], ids["Delta"]]
        await add_title(
            db_session,
            anchor_subject_id=a,
            title="First triangle",
            member_ids=triangle,
            listed_ids=triangle,
            basis_particle_ids=[extra.id],
            provider_model=WRITER,
            prompt_version=INNER_PROMPT_VERSION,
            level=SECOND_LEVEL,
        )
        await db_session.flush()
        inside = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="groups")
        assert sorted(_titles(inside), key=str) == ["First triangle", None]

        await update_particle_status(db_session, extra.id, Status.RETRACTED)
        await db_session.flush()
        inside = await build_graph_data(db_session, subject_id=a, part=ids["Beta"], view="groups")
        assert _titles(inside) == [None, None]
        # The writer drops the row, and its words are offered to no request.
        fake = _model(monkeypatch, "One", "Two")
        reports = await write_inner_titles(db_session, a)
        assert (reports[0].written, reports[0].dropped) == (2, 1)
        assert "First triangle" not in fake.calls[0]["prompt"]
        assert "Earlier title" not in fake.calls[0]["prompt"]


class TestVerb:
    def test_clear_and_dry_run_together_are_refused(self, cli_db: Path) -> None:
        from particles.api.cli import app

        result = CliRunner().invoke(app, ["graph", "titles", "x", "--clear", "--dry-run"])
        assert result.exit_code == 2
        assert "pass --clear or --dry-run, not both" in result.output

    def test_an_unknown_subject_is_an_error(self, cli_db: Path) -> None:
        from particles.api.cli import app

        result = CliRunner().invoke(app, ["graph", "titles", "no such subject", "--dry-run"])
        assert result.exit_code == 1
        assert "unknown subject id" in result.output

    def _seed_two_levels(self) -> dict[str, Any]:
        import asyncio

        from particles.db import reset_engine, session_scope

        async def seed() -> dict[str, Any]:
            async with session_scope() as session:
                ids = await _seed_two_level_neighbourhood(session)
                await session.commit()
                return ids

        ids = asyncio.run(seed())
        reset_engine()
        return ids

    def test_a_dry_run_prices_both_levels_and_sends_nothing(
        self, cli_db: Path, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.api.cli import app

        ids = self._seed_two_levels()
        fake = _model(monkeypatch, "Unused")
        result = CliRunner().invoke(app, ["graph", "titles", ids["Anchor"], "--dry-run"])
        assert result.exit_code == 0, result.output
        assert "Anchor: 2 group(s) shown, 0 with a title, 2 to write." in result.output
        assert (
            "1 of them open as their own groups: 2 group(s) inside, 0 with a title, 2 to write."
            in result.output
        )
        assert "1 request(s) for the groups inside:" in result.output
        assert "In all: estimated" in result.output
        assert "Dry run: nothing sent, nothing stored." in result.output
        assert fake.calls == []

    def test_it_writes_both_levels_and_a_second_run_has_nothing_to_do(
        self, cli_db: Path, keyed: None, crowded: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.api.cli import app

        ids = self._seed_two_levels()
        # The same two answers serve both requests. The second answer of the
        # first request titles the group the second request is inside, so the
        # second request's second answer repeats its enclosing group's title.
        fake = _model(monkeypatch, "Seven alike", "Two triangles")
        result = CliRunner().invoke(app, ["graph", "titles", ids["Anchor"], "--yes"])
        assert result.exit_code == 0, result.output
        assert len(fake.calls) == 2
        assert "2 title(s) written, 0 group(s) left without one, 0 kept" in result.output
        assert "Inside Two triangles:" in result.output
        assert "(no title: repeats another title)" in result.output
        assert (
            "Inside the groups that open as their own groups: 1 title(s) written, "
            "1 group(s) left without one, 0 kept, 0 stored title(s) deleted." in result.output
        )
        assert "Two triangles" not in fake.calls[1]["prompt"]
        again = CliRunner().invoke(app, ["graph", "titles", ids["Anchor"], "--yes"])
        assert again.exit_code == 0, again.output
        assert "Nothing to do." in again.output and len(fake.calls) == 2

    def test_writing_without_a_key_names_the_reason(self, cli_db: Path) -> None:
        from particles.api.cli import app

        result = CliRunner().invoke(app, ["graph", "titles", "x"])
        assert result.exit_code == 1
        assert "Titles cannot be written here: no API key" in result.output
