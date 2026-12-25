# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The stitch card: its build, its actions and their undo, and the stake line."""

from __future__ import annotations

from typing import Any

import pytest

from particles.operations.curation.cards import RETIRES_OR_MERGES, CardKind, CurationCard
from particles.operations.curation.precision import Outcome, classify_event
from particles.operations.curation.session import _take_live_cards, apply_gesture
from particles.operations.curation.stitch import (
    attach_stake_notes,
    stranded_region_cards,
    undo_stitch,
)
from particles.operations.curation.suppression import (
    dismissed_card_keys,
    separate_subjects,
    suppressed_keys,
)
from particles.store.event_store import OperatorEventType, list_events
from particles.store.particle_store import get_particle
from particles.store.subject_store import get_subject

from ._stitch_store import StitchStore, admit, belief, build, run_pass, subject


async def _carded(
    session: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[StitchStore, CurationCard]:
    store = await build(session)
    admit(monkeypatch)
    await run_pass(session, judge_calls=0)
    [card] = await stranded_region_cards(session)
    return store, card


def _candidate(card: CurationCard, kind: str) -> str:
    assert card.region is not None
    return next(c.id for c in card.region.candidates if c.kind == kind)


class TestBuild:
    @pytest.mark.asyncio
    async def test_no_card_without_an_admitted_yes(self, db_session: Any) -> None:
        await build(db_session)
        await run_pass(db_session, judge_calls=0)
        assert await stranded_region_cards(db_session) == []

    @pytest.mark.asyncio
    async def test_one_card_per_region_with_its_candidates(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, card = await _carded(db_session, monkeypatch)
        assert card.kind is CardKind.STRANDED_REGION
        assert card.key == f"stranded_region:{min(store.stranded, store.other)}"
        assert CurationCard.from_key(card.key).region_key == card.region_key
        assert card.region is not None and card.region.island
        assert {s.name for s in card.region.subjects} == {"curation_core", "pane bundle"}
        assert "Merge 'curation_core' into 'Curation Core'" in card.diagnostic
        assert card.suggested_gestures == ["merge-subjects", "link-subject", "separate", "snooze"]

    def test_every_kind_declares_whether_it_retires_or_merges(self) -> None:
        assert set(RETIRES_OR_MERGES) == set(CardKind)


class TestMerge:
    @pytest.mark.asyncio
    async def test_merge_then_undo(self, db_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        store, card = await _carded(db_session, monkeypatch)
        line = await apply_gesture(
            db_session,
            CurationCard.from_key(card.key),
            "merge-subjects",
            members=[_candidate(card, "identity")],
        )
        assert "Merged 'curation_core' into 'Curation Core'" in line
        assert await get_subject(db_session, store.stranded) is None
        moved = await get_particle(db_session, store.mention_belief)
        assert moved is not None and store.main in moved.subject_ids

        [event] = await list_events(
            db_session, event_type=OperatorEventType.SUBJECTS_MERGED, limit=5
        )
        assert (event.payload or {})["stitch_action"] == "merge"
        assert classify_event(event, membership={}, deposited_urls=()) == [
            (card.key, Outcome.ACTED)
        ]
        await undo_stitch(db_session, event.event_id, store="default", actor="t")
        assert await get_subject(db_session, store.stranded) is not None
        back = await get_particle(db_session, store.mention_belief)
        assert back is not None and back.subject_ids == [store.stranded]
        with pytest.raises(ValueError, match="already been undone"):
            await undo_stitch(db_session, event.event_id, store="default", actor="t")

    @pytest.mark.asyncio
    async def test_a_merge_needs_a_candidate_of_its_kind(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, card = await _carded(db_session, monkeypatch)
        with pytest.raises(ValueError, match="--members"):
            await apply_gesture(db_session, card, "merge-subjects")
        with pytest.raises(ValueError, match="is a mention candidate"):
            await apply_gesture(
                db_session, card, "merge-subjects", members=[_candidate(card, "mention")]
            )


class TestLink:
    @pytest.mark.asyncio
    async def test_link_keeps_the_other_subjects_and_undoes(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, card = await _carded(db_session, monkeypatch)
        await apply_gesture(db_session, card, "link-subject", members=[_candidate(card, "mention")])
        linked = await get_particle(db_session, store.mention_belief)
        assert linked is not None and linked.subject_ids == [store.stranded, store.web]
        [event] = await list_events(
            db_session, event_type=OperatorEventType.PARTICLE_SUBJECT_CHANGED, limit=5
        )
        assert (event.payload or {})["stitch_card"] == card.key
        await undo_stitch(db_session, event.event_id, store="default", actor="t")
        undone = await get_particle(db_session, store.mention_belief)
        assert undone is not None and undone.subject_ids == [store.stranded]

    @pytest.mark.asyncio
    async def test_the_card_goes_when_no_candidate_is_open(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, card = await _carded(db_session, monkeypatch)
        await apply_gesture(db_session, card, "link-subject", members=[_candidate(card, "mention")])
        [live] = await _take_live_cards(db_session, [card], 5)
        assert live.region is not None
        assert [c.kind for c in live.region.candidates] == ["identity"]
        await apply_gesture(
            db_session, card, "merge-subjects", members=[_candidate(card, "identity")]
        )
        assert await _take_live_cards(db_session, [card], 5) == []

    @pytest.mark.asyncio
    async def test_undo_refuses_an_event_that_is_not_a_stitch(self, db_session: Any) -> None:
        with pytest.raises(ValueError, match="not a stitch"):
            await undo_stitch(db_session, "no-such-event", store="default", actor="t")


class TestSeparate:
    @pytest.mark.asyncio
    async def test_separate_hides_the_region_until_a_subject_joins(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, card = await _carded(db_session, monkeypatch)
        await apply_gesture(db_session, card, "separate")
        assert await separate_subjects(db_session) == {store.stranded, store.other}
        # Member-scoped: the key itself is not hidden.
        assert card.key not in await suppressed_keys(db_session)
        assert card.key not in await dismissed_card_keys(db_session)
        assert await stranded_region_cards(db_session) == []

        newcomer = await subject(db_session, "pane cache")
        await belief(db_session, [store.other, newcomer], "The pane cache sits beside the bundle.")
        # The newcomer makes the region as large as the main body; one more
        # main-body belief keeps the main body the largest part.
        await belief(db_session, [store.main, store.a], "Alpha store is backed up nightly.")
        await run_pass(db_session, judge_calls=0)
        [back] = await stranded_region_cards(db_session)
        assert back.region is not None
        assert sorted(back.region.separate) == sorted([store.stranded, store.other])

    @pytest.mark.asyncio
    async def test_dismiss_is_the_separate_ruling(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store, card = await _carded(db_session, monkeypatch)
        await apply_gesture(db_session, card, "dismiss")
        assert await separate_subjects(db_session) == {store.stranded, store.other}


class TestStakeLine:
    @pytest.mark.asyncio
    async def test_the_holder_of_a_carded_region_gets_the_line(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await build(db_session)
        # Hold the region on through one belief, so it is pendant, not an island.
        holder = await belief(
            db_session, [store.a, store.other], "Alpha store builds the pane bundle."
        )
        admit(monkeypatch)
        await run_pass(db_session, judge_calls=0)
        [stitch] = await stranded_region_cards(db_session)
        assert stitch.region is not None and stitch.region.held_by == [holder]

        retire = CurationCard(kind=CardKind.CONTRADICTION, particle_ids=[holder], diagnostic="")
        keep = CurationCard(kind=CardKind.STALE, particle_ids=[holder], diagnostic="")
        await attach_stake_notes(db_session, [retire, keep])
        assert retire.stake_note is not None
        assert retire.stake_note.startswith("This claim alone joins")
        assert retire.stake_card == stitch.key
        assert keep.stake_note is None  # a kind that retires nothing shows no line

    @pytest.mark.asyncio
    async def test_no_line_without_an_open_stitch_card(self, db_session: Any) -> None:
        store = await build(db_session)
        holder = await belief(
            db_session, [store.a, store.other], "Alpha store builds the pane bundle."
        )
        await run_pass(db_session, judge_calls=0)  # shadow: no stitch card
        card = CurationCard(kind=CardKind.CONTRADICTION, particle_ids=[holder], diagnostic="")
        await attach_stake_notes(db_session, [card])
        assert card.stake_note is None
