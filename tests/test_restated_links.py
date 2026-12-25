# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Link a claim another source restates, where the judge is admitted.

The pure half pins the bands, the scope match and the group rule; the shell
half pins each §1 guard over a store, the representative check, the judge's
failure, the admission stamp, and the extraction hook; the last part pins the
§5 confidence rule.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.observer_scope import BeliefScope
from particles.core.schema import (
    Confidence,
    JudgeVerdictKind,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    Subject,
    UncertaintyNature,
)
from particles.core.scoring.confidence import (
    CalibrationSource,
    merge_co_evidential_confidence,
    merge_co_evidential_parts,
)
from particles.operations import restated_links as rl
from particles.operations.restated_links import PairFacts, Skip, plan_links, same_view
from particles.store.relation_store import (
    create_relation,
    delete_relation,
    get_all_relations,
    get_co_evidential_parts,
    split_parts,
)
from tests._observer_scope import project_source_tags, rescoped, source

# --- Pure: bands and scope ----------------------------------------------------------


def test_bands_and_admission() -> None:
    assert [rl.band_of(s) for s in (0.99, 0.97, 0.969, 0.95, 0.94)] == [
        "high",
        "high",
        "mid",
        "mid",
        "low",
    ]
    assert rl.ADMITTED_BANDS["none"] == frozenset()
    assert rl.ADMITTED_BANDS["high"] == frozenset({"high"})
    assert rl.ADMITTED_BANDS["all"] == frozenset({"high", "mid", "low"})


def test_same_view_matches_scopes_and_fails_closed() -> None:
    glob, widened = BeliefScope(is_global=True), BeliefScope(widened=True)
    a, b = BeliefScope(keys=frozenset({"p1"})), BeliefScope(keys=frozenset({"p2"}))
    nowhere = BeliefScope()
    assert same_view(glob, widened)
    assert same_view(a, BeliefScope(keys=frozenset({"p1"})))
    assert not same_view(a, b)
    assert not same_view(a, glob)
    assert not same_view(nowhere, nowhere)


# --- Pure: the group rule -------------------------------------------------------------


def _same(table: dict[frozenset[str], bool]) -> Callable[[str, str], bool | None]:
    return lambda x, y: table.get(frozenset((x, y)))


def test_a_same_pair_links_and_each_other_answer_does_not() -> None:
    pairs = [PairFacts("a", "b", 0.99), PairFacts("c", "d", 0.98), PairFacts("e", "f", 0.98)]
    plan = plan_links(
        pairs,
        components={},
        representative={},
        same=_same({frozenset("ab"): True, frozenset("cd"): False}),
    )
    assert [(p.a, p.b) for p in plan.links] == [("a", "b")]
    assert plan.skipped == {Skip.NOT_SAME: 1, Skip.UNANSWERED: 1}


def test_joining_a_group_needs_its_representative() -> None:
    group = frozenset({"g1", "g2"})
    components = {"g1": group, "g2": group}
    pair = [PairFacts("c", "g2", 0.99)]
    kept = plan_links(
        pair,
        components=components,
        representative={group: "g1"},
        same=_same({frozenset(("c", "g2")): True, frozenset(("c", "g1")): True}),
    )
    assert [(p.a, p.b) for p in kept.links] == [("c", "g2")]
    refused = plan_links(
        pair,
        components=components,
        representative={group: "g1"},
        same=_same({frozenset(("c", "g2")): True, frozenset(("c", "g1")): False}),
    )
    assert refused.links == [] and refused.skipped == {Skip.REPRESENTATIVE: 1}


def test_a_group_with_no_representative_is_not_joined() -> None:
    group = frozenset({"g1", "g2"})
    plan = plan_links(
        [PairFacts("c", "g2", 0.99)],
        components={"g1": group, "g2": group},
        representative={},
        same=lambda x, y: True,
    )
    assert plan.links == [] and plan.skipped == {Skip.UNANSWERED: 1}


def test_two_groups_are_never_joined() -> None:
    g, h = frozenset({"a", "b"}), frozenset({"d", "e"})
    plan = plan_links(
        [PairFacts("b", "d", 0.99)],
        components={"a": g, "b": g, "d": h, "e": h},
        representative={g: "a", h: "d"},
        same=lambda x, y: True,
    )
    assert plan.links == [] and plan.skipped == {Skip.TWO_GROUPS: 1}


def test_a_claim_makes_one_link_a_run() -> None:
    # c is SAME with both x and y: it links to the first (highest cosine) only.
    plan = plan_links(
        [PairFacts("c", "x", 0.99), PairFacts("c", "y", 0.98)],
        components={},
        representative={},
        same=lambda x, y: True,
    )
    assert [(p.a, p.b) for p in plan.links] == [("c", "x")]
    assert plan.skipped == {Skip.ONE_LINK: 1}


def test_an_already_linked_pair_is_skipped() -> None:
    group = frozenset({"a", "b"})
    plan = plan_links(
        [PairFacts("a", "b", 0.99)],
        components={"a": group, "b": group},
        representative={group: "a"},
        same=lambda x, y: True,
    )
    assert plan.links == [] and plan.skipped == {Skip.LINKED: 1}


# --- The shell, over a store ------------------------------------------------------------


def _vec(cos: float) -> list[float]:
    """A unit vector whose cosine with ``[1, 0, 0, 0]`` is ``cos``."""
    x = math.sqrt(1.0 / (cos * cos) - 1.0)
    v = np.asarray([1.0, x, 0.0, 0.0], dtype=np.float32)
    return (v / np.linalg.norm(v)).tolist()  # type: ignore[no-any-return]


BASE = [1.0, 0.0, 0.0, 0.0]


async def _subject(session: AsyncSession) -> Subject:
    from particles.store.subject_store import insert_subject

    s = Subject(canonical_name="the repository", asserted_by="test")
    await insert_subject(session, s)
    return s


async def _claim(
    session: AsyncSession,
    text: str,
    vector: list[float],
    subject: Subject,
    *,
    tags: list[str] | None = None,
) -> Particle:
    from particles.store.particle_store import insert_particle

    entry_id, snapshot_id = await source(session, text[:24], tags or ["web"])
    p = Particle(
        content=text,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        subject_ids=[subject.id],
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id=snapshot_id
            )
        ],
    )
    await insert_particle(session, p, vector)
    return p


def _admit(monkeypatch: pytest.MonkeyPatch, admitted: str = "high") -> None:
    from particles.config import get_config

    monkeypatch.setattr(get_config().links_suggest.cross_source, "admitted", admitted)


@contextmanager
def _judge(same: set[frozenset[str]]) -> Iterator[AsyncMock]:
    """The judge says PARAPHRASE for the text pairs in ``same``, DISTINCT otherwise."""

    async def answer(pairs: list[tuple[str, str]]) -> list[JudgeVerdictKind | None]:
        return [
            JudgeVerdictKind.PARAPHRASE if frozenset((a, b)) in same else JudgeVerdictKind.DISTINCT
            for a, b in pairs
        ]

    mock = AsyncMock(side_effect=answer)
    with patch("particles.operations.restated_links._judge_pairs", mock):
        yield mock


async def _links(session: AsyncSession) -> set[frozenset[str]]:
    rels = await get_all_relations(session, RelationType.CO_EVIDENTIAL)
    return {frozenset((r.particle_a, r.particle_b)) for r in rels}


A = "The repository is located at /src/particles-engine-py."
B = "The repo lives at /src/particles-engine-py."


async def test_nothing_is_asked_or_linked_unless_a_band_is_admitted(
    db_session: AsyncSession,
) -> None:
    s = await _subject(db_session)
    await _claim(db_session, A, BASE, s)
    await _claim(db_session, B, _vec(0.99), s)
    with _judge({frozenset((A, B))}) as judge:
        report = await rl.link_restated_claims(db_session)
    assert report.skipped_reason == "links_suggest.cross_source.admitted is none"
    judge.assert_not_called()
    assert await _links(db_session) == set()


async def test_another_judge_stamp_links_nothing(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.config import get_config

    _admit(monkeypatch)
    monkeypatch.setattr(get_config().links_suggest.cross_source, "admitted_stamp", "judge@old")
    s = await _subject(db_session)
    await _claim(db_session, A, BASE, s)
    await _claim(db_session, B, _vec(0.99), s)
    with _judge({frozenset((A, B))}) as judge:
        report = await rl.link_restated_claims(db_session)
    assert report.skipped_reason is not None and "judge@old" in report.skipped_reason
    judge.assert_not_called()


async def test_a_high_band_same_pair_is_linked_and_a_mid_one_is_not(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.store.event_store import OperatorEventType, list_events

    _admit(monkeypatch)
    s = await _subject(db_session)
    a = await _claim(db_session, A, BASE, s)
    b = await _claim(db_session, B, _vec(0.98), s)
    other = await _claim(
        db_session, "Its source is kept in /src/particles-engine-py.", _vec(0.96), s
    )
    await db_session.commit()
    with _judge({frozenset((A, B)), frozenset((A, other.content))}):
        report = await rl.link_restated_claims(db_session)
    assert await _links(db_session) == {frozenset((a.id, b.id))}
    assert report.withheld.get("band_not_admitted", 0) >= 1
    [event] = await list_events(db_session, event_type=OperatorEventType.RELATION_ADDED)
    assert (event.payload or {}).get("created_by") == RelationCreatedBy.LLM_JUDGE.value
    # The verdict is in the ledger: a second run asks nothing.
    with _judge(set()) as judge:
        again = await rl.link_restated_claims(db_session)
    judge.assert_not_called()
    assert again.linked == []


async def test_crossed_identifiers_are_withheld_before_the_judge(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _admit(monkeypatch)
    s = await _subject(db_session)
    await _claim(db_session, "The engine image is release v1.250.0.", BASE, s)
    await _claim(db_session, "The engine image is release v1.263.8.", _vec(0.99), s)
    with _judge(set()) as judge:
        report = await rl.link_restated_claims(db_session)
    judge.assert_not_called()
    assert report.withheld == {"identifier_cross": 1}


async def test_a_dismissed_pair_and_a_removed_link_stay_apart(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.operations.curation.cards import CurationCard
    from particles.operations.curation.session import apply_gesture

    _admit(monkeypatch)
    s = await _subject(db_session)
    a = await _claim(db_session, A, BASE, s)
    b = await _claim(db_session, B, _vec(0.99), s)
    c = await _claim(db_session, "The project repo is at /src/particles-engine-py.", _vec(0.98), s)
    card = CurationCard.from_key(f"duplicate_pair:{'|'.join(sorted([a.id, b.id]))}")
    await apply_gesture(db_session, card, "dismiss")
    await create_relation(
        db_session, a.id, c.id, RelationType.CO_EVIDENTIAL, RelationCreatedBy.MANUAL_CLI
    )
    await delete_relation(db_session, a.id, c.id, RelationType.CO_EVIDENTIAL)
    await db_session.commit()
    same = {frozenset((A, B)), frozenset((A, c.content)), frozenset((B, c.content))}
    with _judge(same):
        report = await rl.link_restated_claims(db_session)
    assert report.withheld.get("ruling") == 1
    assert report.withheld.get("link_removed") == 1
    assert await _links(db_session) == {frozenset((b.id, c.id))}


async def test_a_pair_in_view_for_different_projects_is_not_linked(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _admit(monkeypatch)
    s = await _subject(db_session)
    await _claim(db_session, A, BASE, s, tags=project_source_tags("-proj-a"))
    await _claim(db_session, B, _vec(0.99), s, tags=project_source_tags("-proj-b"))
    await rescoped(db_session)
    await db_session.commit()
    with _judge({frozenset((A, B))}) as judge:
        report = await rl.link_restated_claims(db_session)
    judge.assert_not_called()
    assert report.withheld == {"observer_scope": 1}


async def test_a_claim_joins_a_group_only_when_its_representative_agrees(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    _admit(monkeypatch)
    s = await _subject(db_session)
    first = await _claim(db_session, A, _vec(0.995), s)  # read first: the representative
    member = await _claim(db_session, B, BASE, s)
    await create_relation(
        db_session, first.id, member.id, RelationType.CO_EVIDENTIAL, RelationCreatedBy.MANUAL_CLI
    )
    c = await _claim(db_session, "The checkout sits at /src/particles-engine-py.", _vec(0.999), s)
    await db_session.commit()
    with _judge({frozenset((B, c.content))}):
        refused = await rl.link_restated_claims(db_session)
    assert refused.skipped.get(Skip.REPRESENTATIVE.value) == 1
    assert frozenset((c.id, member.id)) not in await _links(db_session)


async def test_a_failed_judge_call_links_nothing_and_writes_no_verdict(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.store.probe_verdict_store import ProbeVerdictRow

    _admit(monkeypatch)
    s = await _subject(db_session)
    await _claim(db_session, A, BASE, s)
    await _claim(db_session, B, _vec(0.99), s)
    with patch(
        "particles.operations.restated_links._judge_pairs",
        AsyncMock(side_effect=RuntimeError("provider down")),
    ):
        report = await rl.link_restated_claims(db_session)
    assert report.linked == [] and report.waiting == 1
    assert any("RuntimeError" in w for w in report.warnings)
    from sqlalchemy import func, select

    rows = (await db_session.execute(select(func.count()).select_from(ProbeVerdictRow))).scalar()
    assert rows == 0


async def test_the_extraction_hook_never_fails_extraction(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.ingest.pipeline import _link_restated

    s = await _subject(db_session)
    p = await _claim(db_session, A, BASE, s)
    broken = AsyncMock(side_effect=RuntimeError("boom"))
    with patch("particles.operations.restated_links.link_restated_claims", broken):
        await _link_restated(db_session, [p])  # admitted none: not called
        broken.assert_not_called()
        _admit(monkeypatch)
        await _link_restated(db_session, [p])  # raises inside, swallowed
    broken.assert_awaited_once()
    assert broken.await_args is not None
    assert broken.await_args.kwargs["scope_ids"] == frozenset({p.id})


# --- §5: a verdict link adds no corroboration -----------------------------------------


def test_parts_merge_within_and_show_the_highest() -> None:
    one = [(0.8, "e1"), (0.7, "e2")]
    assert merge_co_evidential_parts([one]) == merge_co_evidential_confidence(one)
    assert merge_co_evidential_parts([[(0.8, "e1")], [(0.7, "e2")]]) == pytest.approx(0.8)
    assert merge_co_evidential_parts([]) == 0.0


def test_split_parts_cuts_where_only_a_verdict_joins() -> None:
    assert split_parts({"a", "b", "c"}, [("a", "b")]) == [frozenset("ab"), frozenset("c")]
    assert split_parts({"a", "b"}, []) == [frozenset("a"), frozenset("b")]


async def test_a_verdict_link_is_its_own_part(db_session: AsyncSession) -> None:
    s = await _subject(db_session)
    a = await _claim(db_session, A, BASE, s)
    b = await _claim(db_session, B, _vec(0.99), s)
    c = await _claim(db_session, "The project repo is at /src/particles-engine-py.", _vec(0.98), s)
    await create_relation(
        db_session, a.id, b.id, RelationType.CO_EVIDENTIAL, RelationCreatedBy.MANUAL_CLI
    )
    await create_relation(
        db_session,
        b.id,
        c.id,
        RelationType.CO_EVIDENTIAL,
        RelationCreatedBy.LLM_JUDGE,
        decided_by="duplicate_judge@x",
        run_id="run-1",
    )
    parts = await get_co_evidential_parts(db_session, c.id)
    assert sorted(parts, key=len) == [frozenset({c.id}), frozenset({a.id, b.id})]
