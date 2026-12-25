# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A change the census finds is put to the update question."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from particles.config import get_config
from particles.core.conflict_resolution import DECIDED_BY_KEY, SlotVerdict
from particles.core.contradiction_disclosure import (
    ADMITTED_KEY,
    BASIS_UPDATE,
    CENSUS_ORIGIN,
    CENSUS_UPDATE_ORIGIN,
    ORIGIN_KEY,
    ChangeRoute,
    ConfirmedPair,
    is_census_record,
    route_census_change,
)
from particles.core.probe_verdict import ProbeKind, verdict_key
from particles.core.status import Status
from particles.ingest.pipeline import SlotReading, update_prompt_hash
from particles.ingest.second_reading import second_reading_prompt_hash
from particles.ingest.update_supersession import SourceInterval
from particles.operations import census_changes
from particles.operations.census_changes import order_by_observation, put_census_changes
from particles.operations.contradiction_disclosure import run_disclosure
from particles.store.particle_store import get_census_records
from particles.store.probe_verdict_store import record_verdicts
from tests._observer_scope import belief, generation

EARLY = datetime(2026, 9, 18, tzinfo=UTC)
MIDDLE = datetime(2026, 9, 21, tzinfo=UTC)
LATE = datetime(2026, 9, 25, tzinfo=UTC)


class TestRoute:
    @pytest.mark.parametrize(
        ("verdict", "in_view", "route"),
        [
            (SlotVerdict.CHANGES, True, ChangeRoute.DISCLOSE),
            (SlotVerdict.FIXED, True, ChangeRoute.DISCLOSE),
            (SlotVerdict.CHANGES, False, ChangeRoute.KEEP),
            (SlotVerdict.FIXED, False, ChangeRoute.KEEP),
            (SlotVerdict.DIFFERENT, True, ChangeRoute.KEEP),
            (None, True, ChangeRoute.KEEP),
        ],
    )
    def test_each_row_of_the_table(
        self, verdict: SlotVerdict | None, in_view: bool, route: ChangeRoute
    ) -> None:
        assert route_census_change(verdict, in_view) is route


class TestOrder:
    def test_only_observations_strictly_apart_fix_an_order(self) -> None:
        a, b = object(), object()
        early = SourceInterval(EARLY, EARLY)
        late = SourceInterval(LATE, LATE)
        assert order_by_observation(a, late, b, early) == (b, a)  # type: ignore[arg-type]
        assert order_by_observation(a, early, b, late) == (a, b)  # type: ignore[arg-type]
        span = SourceInterval(EARLY, LATE)
        assert order_by_observation(a, span, b, SourceInterval(MIDDLE, MIDDLE)) is None  # type: ignore[arg-type]
        assert order_by_observation(a, None, b, late) is None  # type: ignore[arg-type]


class TestPair:
    def test_an_update_pair_round_trips_and_a_contradiction_pair_is_unchanged(self) -> None:
        change = ConfirmedPair(
            "a", "b", False, "moved", basis=BASIS_UPDATE, decided_by="update_slot@x", admitted=True
        )
        assert ConfirmedPair.from_payload(change.to_payload()) == change
        plain = ConfirmedPair("a", "b", False, "disagree")
        assert set(plain.to_payload()) == {"a", "b", "same_source", "reason", "reading"}
        assert ConfirmedPair.from_payload(plain.to_payload()) == plain

    @pytest.mark.asyncio
    async def test_the_second_reading_never_rereads_a_change(self) -> None:
        from particles.operations.lint.contradictions import reread_stale_pairs

        change = ConfirmedPair("a", "b", False, "moved", reading="old/0", basis=BASIS_UPDATE)
        outcome = await reread_stale_pairs(
            None,  # type: ignore[arg-type]
            [change],
            {"a": object(), "b": object()},  # type: ignore[dict-item]
            budget=5,
        )
        assert (outcome.read, outcome.deferred) == (0, 0)


#: When each test claim was observed, by its text: the notes carry no content date.
WHEN: dict[str, datetime] = {}


@pytest.fixture(autouse=True)
def _dated(monkeypatch: pytest.MonkeyPatch) -> None:
    WHEN.clear()

    async def interval(session: Any, particle: Any, cache: Any = None) -> SourceInterval | None:
        at = WHEN.get(particle.content)
        return None if at is None else SourceInterval(at, at)

    monkeypatch.setattr(census_changes, "latest_source_interval", interval)


async def _two(
    session: Any, text_a: str, text_b: str, *, when_b: datetime = LATE
) -> tuple[Any, Any]:
    n1 = await generation(session, f"{text_a}.md", text_a, [], captured_at=EARLY)
    n2 = await generation(session, f"{text_b}.md", text_b, [], captured_at=when_b)
    a = await belief(session, text_a, n1)
    b = await belief(session, text_b, n2)
    WHEN[text_a], WHEN[text_b] = EARLY, when_b
    return a, b


class _Ladder:
    """Stands in for the update ladder: a verdict per earlier claim's text."""

    def __init__(self, verdicts: dict[str, SlotVerdict | None]) -> None:
        self.verdicts = verdicts
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, session: Any, older: Any, newer: Any) -> SlotReading:
        self.asked.append((older.content, newer.content))
        return SlotReading(self.verdicts[older.content], "semantic_lint", None)


@pytest.mark.asyncio
async def test_tonight_then_the_backlog_each_routed_and_counted(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = await _two(db_session, "the db is at a", "the db is at b")
    other = await _two(db_session, "the hooks run x", "the server runs y")
    same_day = await _two(db_session, "a cap of 10", "a cap of 20", when_b=EARLY)
    backlog = await _two(db_session, "the port is 1", "the port is 2")
    asked_before = await _two(db_session, "the key is k1", "the key is k2")
    await db_session.commit()
    # The ledger: two recorded rejections, one already put to the update question.
    for a, b in (backlog, asked_before):
        await record_verdicts(
            db_session,
            ProbeKind.SECOND_READING,
            second_reading_prompt_hash(),
            {verdict_key(ProbeKind.CONTRADICTION, a.content, b.content): False},
            model="test/model",
        )
    await record_verdicts(
        db_session,
        ProbeKind.UPDATE_SLOT,
        update_prompt_hash(),
        {verdict_key(ProbeKind.UPDATE_SLOT, *(p.content for p in asked_before)): True},
        model="test/model",
    )
    await db_session.commit()

    ladder = _Ladder(
        {
            "the db is at a": SlotVerdict.CHANGES,
            "the hooks run x": SlotVerdict.DIFFERENT,
            "the port is 1": SlotVerdict.FIXED,
        }
    )
    monkeypatch.setattr(census_changes, "ask_update_slot", ladder)
    # Probe order may name the later claim first; the question is asked earlier first.
    tonight = [(moved[1], moved[0]), other, same_day]
    out = await put_census_changes(db_session, tonight)

    assert ladder.asked == [
        ("the db is at a", "the db is at b"),
        ("the hooks run x", "the server runs y"),
        ("the port is 1", "the port is 2"),
    ]
    r = out.report
    assert (r.census_changes, r.census_changes_disclosed, r.census_changes_kept) == (3, 2, 1)
    assert (r.change_unordered, r.census_changes_backlog) == (1, 0)
    assert r.verdicts == {"changes": 1, "different": 1, "fixed": 1}
    assert [(p.a, p.b, p.basis) for p in out.pairs] == [
        (moved[0].id, moved[1].id, BASIS_UPDATE),
        (backlog[0].id, backlog[1].id, BASIS_UPDATE),
    ]

    # The cap: the first is asked, the rest wait in the backlog.
    get_config().audit.max_census_change_readings = 1
    ladder.asked.clear()
    out = await put_census_changes(db_session, [moved, other])
    assert len(ladder.asked) == 1
    assert out.report.census_changes_backlog == 2

    # Off: nothing is asked.
    get_config().audit.census_changes_to_update = False
    ladder.asked.clear()
    out = await put_census_changes(db_session, [moved])
    assert ladder.asked == [] and out.pairs == [] and not out.report.enabled


@pytest.mark.asyncio
async def test_an_admitted_change_is_disclosed_and_marked_never_retired(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = await _two(db_session, "the plan is p1", "the plan is p2")
    await db_session.commit()

    async def ordered(*_args: Any, **_kwargs: Any) -> int:
        return 1

    monkeypatch.setattr(census_changes, "_pair_update_order", ordered)
    monkeypatch.setattr(
        census_changes, "ask_update_slot", _Ladder({a.content: SlotVerdict.CHANGES})
    )
    out = await put_census_changes(db_session, [(a, b)])
    assert out.report.census_changes_admitted == 1
    assert out.pairs[0].admitted

    report = await run_disclosure(db_session, confirmed=out.pairs, mint=True)
    assert report.opened_records == 1
    (record,) = [
        r for r in await get_census_records(db_session) if r.status is Status.INCONSISTENCY
    ]
    props = record.properties or {}
    assert props[ORIGIN_KEY] == CENSUS_UPDATE_ORIGIN and is_census_record(record)
    assert props[ADMITTED_KEY] is True
    assert DECIDED_BY_KEY in props
    assert record.content.startswith("INCONSISTENCY: a value changed between two sources")
    from particles.store.particle_store import get_particle

    for claim in (a, b):
        stored = await get_particle(db_session, claim.id)
        assert stored is not None and stored.status is Status.ACTIVE


@pytest.mark.asyncio
async def test_a_change_never_displaces_a_contradiction_under_the_cap(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_config().consolidation.contradiction_disclosure, "max_per_run", 1)
    c1, c2 = await _two(db_session, "the endpoint exists", "the endpoint returns not found")
    u1, u2 = await _two(db_session, "the region is east", "the region is west")
    await db_session.commit()
    change = ConfirmedPair(u1.id, u2.id, False, "moved", basis=BASIS_UPDATE, decided_by="u@1")
    contradiction = ConfirmedPair(c1.id, c2.id, False, "disagree")
    report = await run_disclosure(db_session, confirmed=[change, contradiction], mint=True)
    assert report.opened_records == 1
    (record,) = [
        r for r in await get_census_records(db_session) if r.status is Status.INCONSISTENCY
    ]
    assert (record.properties or {})[ORIGIN_KEY] == CENSUS_ORIGIN
    assert [(p["a"], p["b"]) for p in report.waiting] == [(u1.id, u2.id)]


@pytest.mark.asyncio
async def test_a_change_no_reader_sees_both_sides_of_is_kept(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._observer_scope import project_source_tags, rescoped

    alpha = await generation(db_session, "alpha.md", "x", project_source_tags("alpha"))
    beta = await generation(db_session, "beta.md", "y", project_source_tags("beta"))
    a = await belief(db_session, "the build uses tool one", alpha)
    b = await belief(db_session, "the build uses tool two", beta)
    WHEN[a.content], WHEN[b.content] = EARLY, LATE
    await db_session.commit()
    await rescoped(db_session)
    await db_session.commit()
    monkeypatch.setattr(
        census_changes, "ask_update_slot", _Ladder({a.content: SlotVerdict.CHANGES})
    )
    out = await put_census_changes(db_session, [(a, b)])
    assert out.pairs == []
    assert (out.report.census_changes, out.report.census_changes_kept) == (1, 1)


@pytest.mark.asyncio
async def test_one_question_per_pair_of_texts_and_none_for_one_source(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = await _two(db_session, "the dir is d1", "the dir is d2")
    n3 = await generation(db_session, "copy.md", "copy", [], captured_at=EARLY)
    a_copy = await belief(db_session, "the dir is d1", n3)
    note = await generation(db_session, "one.md", "one", [], captured_at=EARLY)
    s1 = await belief(db_session, "the mode is m1", note)
    s2 = await belief(db_session, "the mode is m2", note)
    WHEN[s1.content], WHEN[s2.content] = EARLY, LATE
    await db_session.commit()
    ladder = _Ladder({a.content: SlotVerdict.CHANGES, s1.content: SlotVerdict.CHANGES})
    monkeypatch.setattr(census_changes, "ask_update_slot", ladder)
    out = await put_census_changes(db_session, [(a, b), (a_copy, b), (s1, s2)])
    assert ladder.asked == [(a.content, b.content)]
    assert len(out.pairs) == 1
    assert out.report.change_same_source == 1
