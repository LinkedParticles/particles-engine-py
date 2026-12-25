# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""One curation card per connected group of duplicate candidates.

The pure grouping and regrouping, the partition rulings, the election, and the
three gestures (merge, split, dismiss) with their refusals.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.schema import (
    Confidence,
    JudgeVerdictKind,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.operations.curation import apply_gesture
from particles.operations.curation.cards import (
    CardKind,
    CurationCard,
    DuplicateEdge,
    DuplicateVerdict,
    describe_gesture,
)
from particles.operations.curation.collect import duplicate_group_cards, election_ranks
from particles.operations.curation.duplicate_groups import (
    GroupRulings,
    all_distinct,
    brief_ids,
    cross_subject_counts,
    election_key,
    group_pairs,
    regroup,
    resolve_members,
    split_card,
    split_reply,
)
from particles.operations.curation.precision import classify_event
from particles.operations.curation.suppression import group_rulings, suppressed_keys
from particles.store.event_store import OperatorEventType, list_events
from particles.store.particle_store import insert_particle
from particles.store.relation_store import create_relation, get_co_evidential_group

_T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _edge(
    a: str, b: str, sim: float = 0.95, verdict: JudgeVerdictKind | None = None
) -> DuplicateEdge:
    return DuplicateEdge(
        a=a,
        b=b,
        similarity=sim,
        subject_id="s1",
        verdict=DuplicateVerdict(verdict=verdict) if verdict is not None else None,
    )


def _rank(*ids: str) -> dict[str, tuple[bool, datetime | None, datetime | None, str]]:
    """Election keys in the order given: the first id is elected."""
    return {
        pid: election_key(
            pid, subject_linked=True, first_read=_T0 + timedelta(days=i), asserted_at=_T0
        )
        for i, pid in enumerate(ids)
    }


def _group(edges: list[DuplicateEdge], *, rank: dict | None = None, linked=None, rulings=None):  # type: ignore[no-untyped-def]
    ids = sorted({p for e in edges for p in (e.a, e.b)})
    return group_pairs(
        edges,
        linked=linked or {},
        withheld=(rulings or GroupRulings()).withholds,
        rank=rank or _rank(*ids),
        rulings=rulings or GroupRulings(),
    )


class TestGroupPairs:
    def test_a_chain_is_one_card_keyed_by_its_survivor(self) -> None:
        cards = _group(
            [_edge("a", "b"), _edge("b", "c"), _edge("x", "y")], rank=_rank("c", "a", "b", "x", "y")
        )
        assert [len(c.particle_ids) for c in cards] == [3, 2]
        chain = next(c for c in cards if "c" in c.particle_ids)
        assert chain.kind is CardKind.DUPLICATE_GROUP
        assert chain.survivor_id == "c"
        assert chain.key == "duplicate_group:c"
        assert chain.particle_ids[0] == "c"
        assert len(chain.pairs or []) == 2
        assert chain.suggested_gestures == ["merge", "split", "dismiss", "snooze"]

    def test_members_follow_the_survivor_weakest_linked_first(self) -> None:
        cards = _group([_edge("a", "b", 0.99), _edge("a", "c", 0.93)], rank=_rank("a", "b", "c"))
        assert cards[0].particle_ids == ["a", "c", "b"]

    def test_a_withheld_pair_splits_the_component(self) -> None:
        rulings = GroupRulings(((frozenset({"a"}), frozenset({"b"})),))
        cards = _group([_edge("a", "b"), _edge("b", "c")], rulings=rulings)
        assert [c.particle_ids for c in cards] == [["b", "c"]]

    def test_a_linked_set_is_one_member(self) -> None:
        linked = {"a": frozenset({"a", "b"}), "b": frozenset({"a", "b"})}
        # The a–b pair is inside one node; c pairs with both.
        cards = _group([_edge("a", "b"), _edge("a", "c"), _edge("b", "c")], linked=linked)
        assert len(cards) == 1
        assert cards[0].linked_sets == [["a", "b"]]
        assert set(cards[0].particle_ids) == {"a", "b", "c"}
        # A group whose members are all linked is no question at all.
        assert _group([_edge("a", "b")], linked=linked) == []

    def test_a_bridged_cut_is_shown_on_the_card(self) -> None:
        rulings = GroupRulings(((frozenset({"a"}), frozenset({"b"})),))
        cards = _group([_edge("a", "n"), _edge("n", "b")], rulings=rulings)
        assert cards[0].prior_rulings == [[["a"], ["b"]]]

    def test_a_one_pair_group_carries_its_verdict(self) -> None:
        (card,) = _group([_edge("a", "b", verdict=JudgeVerdictKind.DISTINCT)])
        assert card.verdict is not None and card.verdict.verdict is JudgeVerdictKind.DISTINCT
        assert all_distinct(card)
        (mixed,) = _group([_edge("a", "b", verdict=JudgeVerdictKind.DISTINCT), _edge("b", "c")])
        assert mixed.verdict is None
        assert not all_distinct(mixed)


class TestRulings:
    def test_a_pair_is_withheld_only_across_classes_of_one_ruling(self) -> None:
        rulings = GroupRulings(((frozenset({"a", "b"}), frozenset({"c"})),))
        assert rulings.withholds("a", "c")
        assert rulings.withholds("c", "b")
        assert not rulings.withholds("a", "b")
        assert not rulings.withholds("a", "z")


class TestRegroup:
    def _card(self) -> CurationCard:
        (card,) = _group(
            [_edge("a", "b"), _edge("b", "c"), _edge("c", "d")], rank=_rank("a", "b", "c", "d")
        )
        return card

    def test_nothing_changed_is_the_same_card(self) -> None:
        card = self._card()
        assert regroup(card, active=None, linked={}, rulings=GroupRulings()) is card

    def test_a_retired_member_leaves_and_may_cut_the_chain(self) -> None:
        out = regroup(self._card(), active={"a", "b", "d"}, linked={}, rulings=GroupRulings())
        assert out is not None
        assert out.particle_ids == ["a", "b"]
        assert out.key == "duplicate_group:a"

    def test_a_split_keeps_the_survivors_side(self) -> None:
        rulings = GroupRulings(((frozenset({"c", "d"}), frozenset({"a", "b"})),))
        out = regroup(self._card(), active=None, linked={}, rulings=rulings)
        assert out is not None and out.particle_ids == ["a", "b"]

    def test_a_merge_of_everything_drops_the_card(self) -> None:
        everyone = frozenset({"a", "b", "c", "d"})
        linked = {pid: everyone for pid in everyone}
        assert regroup(self._card(), active=None, linked=linked, rulings=GroupRulings()) is None

    def test_a_gone_survivor_hands_the_key_to_the_election(self) -> None:
        out = regroup(
            self._card(),
            active={"b", "c", "d"},
            linked={},
            rulings=GroupRulings(),
            rank=_rank("d", "c", "b"),
        )
        assert out is not None
        assert out.survivor_id == "d"
        assert out.key == "duplicate_group:d"

    def test_a_split_that_leaves_the_survivor_alone_hands_the_card_on(self) -> None:
        # The owner's 2026-11-26 run: the survivor's side was one linked set,
        # so after the split the other side stands, with its own key and count.
        (card,) = _group(
            [_edge("a", "c"), _edge("b", "c"), _edge("c", "d"), _edge("d", "e")],
            rank=_rank("a", "b", "c", "d", "e"),
            linked={"a": frozenset("ab"), "b": frozenset("ab")},
        )
        rulings = GroupRulings(((frozenset({"a", "b"}), frozenset({"c", "d", "e"})),))
        out = regroup(
            card,
            active=None,
            linked={"a": frozenset("ab"), "b": frozenset("ab")},
            rulings=rulings,
            subject_names={"s1": "particles-engine-py"},
        )
        assert out is not None
        assert out.particle_ids == ["c", "d", "e"]
        assert out.key == "duplicate_group:c"
        assert out.diagnostic.startswith(
            "3 possible duplicates in 'particles-engine-py' (2 similar pairs"
        )

    def test_a_split_naming_the_survivors_side_keeps_the_named_set(self) -> None:
        # `_rule_group` writes the named class first, but the
        # rulings hold unordered classes, so the survivor's side stays
        # whichever side the curator named.
        rulings = GroupRulings(((frozenset({"a", "b"}), frozenset({"c", "d"})),))
        out = regroup(self._card(), active=None, linked={}, rulings=rulings)
        assert out is not None
        assert out.particle_ids == ["a", "b"]
        assert out.key == "duplicate_group:a"

    def test_a_hand_off_with_two_parts_left_serves_the_first_listed(self) -> None:
        # the survivor is split off alone and two parts remain.
        # The card lists d and e (similarity 0.92) before b and c (0.99), so
        # d's part stands under d's key, although the election ranks b first.
        (card,) = _group(
            [
                _edge("a", "b", 0.99),
                _edge("b", "c", 0.99),
                _edge("a", "d", 0.92),
                _edge("d", "e", 0.92),
            ],
            rank=_rank("a", "b", "c", "d", "e"),
        )
        assert card.particle_ids == ["a", "d", "e", "b", "c"]
        rulings = GroupRulings(((frozenset({"a"}), frozenset({"b", "c", "d", "e"})),))
        out = regroup(card, active=None, linked={}, rulings=rulings)
        assert out is not None
        assert out.particle_ids == ["d", "e"]
        assert out.key == "duplicate_group:d"

    def test_a_linked_set_stays_whole_when_its_only_pair_is_inside_it(self) -> None:
        # x's only candidate pair is with a, inside their linked set, so the
        # card's pairs never name x. Regrouping must still show the set whole
        # (§ Implementation, settled point 1).
        linked = {"a": frozenset("ax"), "x": frozenset("ax")}
        (card,) = _group(
            [_edge("a", "x"), _edge("a", "b"), _edge("b", "c")],
            rank=_rank("a", "x", "b", "c"),
            linked=linked,
        )
        assert card.particle_ids == ["a", "x", "b", "c"]
        assert regroup(card, active=None, linked=linked, rulings=GroupRulings()) is card
        rulings = GroupRulings(((frozenset({"c"}), frozenset({"a", "x", "b"})),))
        out = regroup(card, active=None, linked=linked, rulings=rulings)
        assert out is not None
        assert out.particle_ids == ["a", "x", "b"]
        assert out.linked_sets == [["a", "x"]]

    def test_a_retired_linked_member_leaves_the_set(self) -> None:
        linked = {"a": frozenset("ax"), "x": frozenset("ax")}
        (card,) = _group(
            [_edge("a", "x"), _edge("a", "b"), _edge("b", "c")],
            rank=_rank("a", "x", "b", "c"),
            linked=linked,
        )
        out = regroup(card, active={"a", "b", "c"}, linked=linked, rulings=GroupRulings())
        assert out is not None
        assert out.particle_ids == ["a", "b", "c"]

    def test_the_input_is_not_mutated(self) -> None:
        card = self._card()
        before = list(card.particle_ids)
        regroup(card, active={"a", "b"}, linked={}, rulings=GroupRulings())
        assert card.particle_ids == before


class TestSplitReply:
    """The reply names what the card holds after a split (R1)."""

    def _chain(self) -> CurationCard:
        (card,) = _group(
            [_edge("a", "b"), _edge("b", "c"), _edge("c", "d")], rank=_rank("a", "b", "c", "d")
        )
        return card

    @staticmethod
    def _reply(
        stored: CurationCard, served: CurationCard, *rulings: list[list[str]], linked=None
    ) -> str:  # type: ignore[no-untyped-def]
        """The reply to the last ruling, with the queue's card from ``stored``."""
        after = regroup(
            stored,
            active=None,
            linked=linked or {},
            rulings=GroupRulings(tuple(tuple(frozenset(c) for c in r) for r in rulings)),
        )
        return split_reply(served, rulings[-1], after)

    def test_the_survivors_side_stays_under_the_same_key(self) -> None:
        card = self._chain()
        reply = self._reply(card, card, [["c", "d"], ["a", "b"]])
        assert reply.startswith("Split 2 belief(s) off duplicate_group:a;")
        assert "now holds 2 belief(s) under the same key" in reply
        assert "the other 2 belief(s) of this card wait for the next build" in reply

    def test_naming_the_survivors_side_says_it_stays(self) -> None:
        card = self._chain()
        reply = self._reply(card, card, [["a", "b"], ["c", "d"]])
        assert "now holds 2 belief(s) under the same key" in reply

    def test_a_hand_off_names_the_new_key(self) -> None:
        linked = {"a": frozenset("ab"), "b": frozenset("ab")}
        (card,) = _group(
            [_edge("a", "c"), _edge("b", "c"), _edge("c", "d"), _edge("d", "e")],
            rank=_rank("a", "b", "c", "d", "e"),
            linked=linked,
        )
        reply = self._reply(card, card, [["c", "d", "e"], ["a", "b"]], linked=linked)
        assert "now holds 3 belief(s) under duplicate_group:c" in reply
        assert "the other 2 belief(s) of this card have no pair left to ask about" in reply

    def test_a_second_split_can_hand_the_card_to_a_waiting_part(self) -> None:
        # The first split leaves c and d waiting; a second split leaves the
        # survivor alone, and the queue hands the stored group's card to c
        # and d, which the served card never held.
        (stored,) = _group(
            [_edge("a", "b", 0.99), _edge("a", "c", 0.95), _edge("c", "d", 0.95)],
            rank=_rank("a", "b", "c", "d"),
        )
        first = [["c", "d"], ["a", "b"]]
        served = regroup(
            stored,
            active=None,
            linked={},
            rulings=GroupRulings((tuple(frozenset(c) for c in first),)),
        )
        assert served is not None and served.particle_ids == ["a", "b"]
        reply = self._reply(stored, served, first, [["b"], ["a"]])
        assert "now holds 2 belief(s) under duplicate_group:c" in reply

    def test_a_split_pair_leaves_the_queue(self) -> None:
        (card,) = _group([_edge("a", "b")])
        reply = self._reply(card, card, [["b"], ["a"]])
        assert reply.endswith(
            "No part of the group has a pair left to ask about, so the card leaves the queue."
        )


class TestMembers:
    def _card(self, n: int) -> CurationCard:
        ids = [f"{i:02d}-member" for i in range(n)]
        (card,) = _group([_edge(ids[0], other) for other in ids[1:]], rank=_rank(*ids))
        return card

    def test_prefixes_resolve_and_linked_sets_come_whole(self) -> None:
        linked = {
            "01-member": frozenset({"01-member", "02-member"}),
            "02-member": frozenset({"01-member", "02-member"}),
        }
        ids = ["00-member", "01-member", "02-member", "03-member"]
        (card,) = _group([_edge("00-member", x) for x in ids[1:]], rank=_rank(*ids), linked=linked)
        assert resolve_members(card, ["00", "01"]) == ["00-member", "01-member", "02-member"]

    def test_all_is_limited_to_ten(self) -> None:
        assert len(resolve_members(self._card(10), ["all"])) == 10
        with pytest.raises(ValueError, match="group of 10 or fewer"):
            resolve_members(self._card(11), ["all"])

    def test_a_value_naming_no_single_member_is_refused(self) -> None:
        with pytest.raises(ValueError, match="matches no member"):
            resolve_members(self._card(3), ["zz"])
        with pytest.raises(ValueError, match="more than one member"):
            resolve_members(self._card(3), ["0"])
        with pytest.raises(ValueError, match="Name the members"):
            resolve_members(self._card(3), [])

    def test_the_slice_briefs_a_small_group_whole_and_samples_a_large_one(self) -> None:
        assert len(brief_ids(self._card(10), full=False)) == 10
        assert len(brief_ids(self._card(12), full=False)) == 6
        assert len(brief_ids(self._card(12), full=True)) == 12


def test_the_audit_split_regroups_what_is_left() -> None:
    (card,) = _group([_edge("a", "b"), _edge("b", "c")], rank=_rank("a", "b", "c"))
    parts = split_card(card, lambda e: {e.a, e.b} != {"a", "b"})
    assert [p.particle_ids for p in parts] == [["b", "c"]]


def test_the_audit_split_keeps_a_linked_set_whole() -> None:
    linked = {"a": frozenset("ax"), "x": frozenset("ax")}
    (card,) = _group(
        [_edge("a", "x"), _edge("a", "b"), _edge("b", "c"), _edge("c", "d")],
        rank=_rank("a", "x", "b", "c", "d"),
        linked=linked,
    )
    parts = split_card(card, lambda e: {e.a, e.b} != {"c", "d"})
    assert [sorted(p.particle_ids) for p in parts] == [["a", "b", "c", "x"]]


def test_the_merge_help_says_an_answer_shows_one_member() -> None:
    card = CurationCard.from_key("duplicate_group:abc")
    assert card.kind is CardKind.DUPLICATE_GROUP and card.survivor_id == "abc"
    text = describe_gesture(card, "merge", snooze_days=14)
    assert "every belief stays active" in text
    assert "split off one that states less" in text


# --- store-level -------------------------------------------------------------


def _belief(
    content: str, *, subjects: list[str] | None = None, asserted: datetime = _T0
) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e1", snapshot_id=None)
        ],
        asserted_by="general-extractor",
        subject_ids=["sid"] if subjects is None else subjects,
        asserted_at=asserted,
    )


async def _store(session: AsyncSession, *particles: Particle) -> list[Particle]:
    for p in particles:
        await insert_particle(session, p)
    await session.flush()
    return list(particles)


async def _served(session: AsyncSession, edges: list[DuplicateEdge]) -> CurationCard:
    (card,) = await duplicate_group_cards(session, edges)
    return card


class TestElection:
    @pytest.mark.asyncio
    async def test_subject_linked_first_then_the_older(self, db_session: AsyncSession) -> None:
        old_orphan, newer, older = await _store(
            db_session,
            _belief("The repo is at /src.", subjects=[], asserted=_T0),
            _belief("The repository is at /src.", asserted=_T0 + timedelta(days=2)),
            _belief("The repo lives at /src.", asserted=_T0 + timedelta(days=1)),
        )
        ranks = await election_ranks(db_session, [old_orphan.id, newer.id, older.id])
        assert min(ranks, key=lambda pid: ranks[pid][2] or _T0) == old_orphan.id
        card = await _served(
            db_session, [_edge(old_orphan.id, newer.id), _edge(newer.id, older.id)]
        )
        assert card.survivor_id == older.id

    @pytest.mark.asyncio
    async def test_an_old_pair_dismissal_still_withholds_its_pair(
        self, db_session: AsyncSession
    ) -> None:
        a, b, c = await _store(db_session, _belief("A x."), _belief("A y."), _belief("A z."))
        card = CurationCard.from_key(f"duplicate_pair:{'|'.join(sorted([a.id, b.id]))}")
        await apply_gesture(db_session, card, "dismiss")
        cards = await duplicate_group_cards(db_session, [_edge(a.id, b.id), _edge(b.id, c.id)])
        assert [sorted(x.particle_ids) for x in cards] == [sorted([b.id, c.id])]


class TestGestures:
    @pytest.mark.asyncio
    async def test_merge_all_links_every_member_to_the_hub(self, db_session: AsyncSession) -> None:
        a, b, c = await _store(
            db_session,
            _belief("Deploys run Fridays."),
            _belief("Deploys are Fridays."),
            _belief("We deploy Fridays."),
        )
        card = await _served(db_session, [_edge(a.id, b.id), _edge(b.id, c.id)])
        with patch(
            "particles.operations.curation.session.get_curation_card", AsyncMock(return_value=card)
        ):
            line = await apply_gesture(
                db_session, CurationCard.from_key(card.key), "merge", members=["all"]
            )
        assert "every belief stays active" in line
        group = await get_co_evidential_group(db_session, a.id)
        assert group == {a.id, b.id, c.id}
        events = await list_events(db_session, event_type=OperatorEventType.RELATION_ADDED)
        assert len(events) == 2
        # The served card regroups away: every member is now one linked set.
        state = await duplicate_group_cards(db_session, [_edge(a.id, b.id), _edge(b.id, c.id)])
        assert state == []

    @pytest.mark.asyncio
    async def test_merge_with_keep_uses_that_hub_and_leaves_the_rest(
        self, db_session: AsyncSession
    ) -> None:
        a, b, c = await _store(
            db_session, _belief("X one."), _belief("X two."), _belief("X three.")
        )
        card = await _served(db_session, [_edge(a.id, b.id), _edge(b.id, c.id)])
        with patch(
            "particles.operations.curation.session.get_curation_card", AsyncMock(return_value=card)
        ):
            line = await apply_gesture(
                db_session,
                CurationCard.from_key(card.key),
                "merge",
                members=[b.id, c.id],
                keep=c.id,
            )
        assert "1 member(s) stay on the card" in line
        assert await get_co_evidential_group(db_session, c.id) == {b.id, c.id}
        (left,) = await duplicate_group_cards(db_session, [_edge(a.id, b.id), _edge(b.id, c.id)])
        assert left.linked_sets == [sorted([b.id, c.id])]

        # Naming only beliefs already linked merges nothing, and the refusal
        # says to add one from outside their set (the owner's live run,
        # 2026-11-26: a 20-belief set listed first, checked alone).
        with (
            patch(
                "particles.operations.curation.session.get_curation_card",
                AsyncMock(return_value=left),
            ),
            pytest.raises(ValueError, match="already linked to each other"),
        ):
            await apply_gesture(
                db_session, CurationCard.from_key(left.key), "merge", members=[b.id]
            )
        events = await list_events(db_session, event_type=OperatorEventType.RELATION_ADDED)
        assert len(events) == 1

    @pytest.mark.asyncio
    async def test_merge_refuses_a_pair_a_split_withholds(self, db_session: AsyncSession) -> None:
        a, b, n = await _store(
            db_session, _belief("Y one."), _belief("Y two."), _belief("Y three.")
        )
        first = await _served(db_session, [_edge(a.id, b.id)])
        with patch(
            "particles.operations.curation.session.get_curation_card", AsyncMock(return_value=first)
        ):
            await apply_gesture(
                db_session, CurationCard.from_key(first.key), "split", members=[b.id]
            )
        # A later claim bridges the two sides into one group again.
        bridged = await _served(db_session, [_edge(a.id, n.id), _edge(n.id, b.id)])
        assert bridged.prior_rulings is not None
        with (
            patch(
                "particles.operations.curation.session.get_curation_card",
                AsyncMock(return_value=bridged),
            ),
            pytest.raises(ValueError, match="ruled not the same claim"),
        ):
            await apply_gesture(
                db_session, CurationCard.from_key(bridged.key), "merge", members=["all"]
            )
        assert await get_co_evidential_group(db_session, a.id) == {a.id}

    @pytest.mark.asyncio
    async def test_merge_refuses_a_recorded_contradiction(self, db_session: AsyncSession) -> None:
        a, b = await _store(
            db_session, _belief("The header is required."), _belief("The header is not required.")
        )
        await create_relation(
            db_session, a.id, b.id, RelationType.CONTRADICTS, RelationCreatedBy.MANUAL_CLI
        )
        card = await _served(db_session, [_edge(a.id, b.id)])
        with (
            patch(
                "particles.operations.curation.session.get_curation_card",
                AsyncMock(return_value=card),
            ),
            pytest.raises(ValueError, match="recorded as contradicting"),
        ):
            await apply_gesture(
                db_session, CurationCard.from_key(card.key), "merge", members=["all"]
            )

    @pytest.mark.asyncio
    async def test_a_member_outside_the_group_is_refused(self, db_session: AsyncSession) -> None:
        a, b, other = await _store(
            db_session, _belief("Z one."), _belief("Z two."), _belief("Z three.")
        )
        card = await _served(db_session, [_edge(a.id, b.id)])
        with (
            patch(
                "particles.operations.curation.session.get_curation_card",
                AsyncMock(return_value=card),
            ),
            pytest.raises(ValueError, match="matches no member"),
        ):
            await apply_gesture(
                db_session, CurationCard.from_key(card.key), "merge", members=[a.id, other.id]
            )

    @pytest.mark.asyncio
    async def test_split_and_dismiss_record_partitions(self, db_session: AsyncSession) -> None:
        a, b, c = await _store(
            db_session, _belief("W one."), _belief("W two."), _belief("W three.")
        )
        card = await _served(db_session, [_edge(a.id, b.id), _edge(b.id, c.id), _edge(a.id, c.id)])
        from particles.operations.curation import session as sess
        from particles.operations.curation.snapshot import CurationQueueResult

        with (
            patch(
                "particles.operations.curation.session.get_curation_card",
                AsyncMock(return_value=card),
            ),
            # The reply reads the stored group the queue would regroup.
            patch.object(
                sess,
                "_collection_for",
                AsyncMock(return_value=([card], CurationQueueResult(source="snapshot"))),
            ),
        ):
            reply = await apply_gesture(
                db_session, CurationCard.from_key(card.key), "split", members=[c.id]
            )
        # The election ties on time here, so the survivor is whichever id sorts
        # first: splitting it off alone hands the card to the other two.
        if card.survivor_id == c.id:
            assert "now holds 2 belief(s) under duplicate_group:" in reply
        else:
            assert "now holds 2 belief(s) under the same key" in reply
        rulings = await group_rulings(db_session)
        assert rulings.withholds(a.id, c.id) and rulings.withholds(b.id, c.id)
        assert not rulings.withholds(a.id, b.id)
        (event,) = await list_events(db_session, event_type=OperatorEventType.CURATION_CARD_SNOOZED)
        assert event.payload["ruling"] == "split"
        assert len(event.payload["pairs"]) == 2
        # A group ruling hides no key: a later claim may still join one side.
        assert card.key not in await suppressed_keys(db_session)
        # The precision ledger counts the card once; the withheld pairs stay in
        # the event payload as labelled data, not as cards.
        labels = classify_event(event, membership={}, deposited_urls=set())
        assert [k for k, _ in labels] == [card.key]

        left = await _served(db_session, [_edge(a.id, b.id), _edge(b.id, c.id), _edge(a.id, c.id)])
        with patch(
            "particles.operations.curation.session.get_curation_card", AsyncMock(return_value=left)
        ):
            await apply_gesture(db_session, CurationCard.from_key(left.key), "dismiss")
        assert (await group_rulings(db_session)).withholds(a.id, b.id)
        assert await duplicate_group_cards(db_session, [_edge(a.id, b.id), _edge(b.id, c.id)]) == []

    @pytest.mark.asyncio
    async def test_members_on_another_kind_are_refused(self, db_session: AsyncSession) -> None:
        card = CurationCard.from_key("stale:x")
        with pytest.raises(ValueError, match="only to a duplicate_group"):
            await apply_gesture(db_session, card, "snooze", members=["x"])


@pytest.mark.asyncio
async def test_a_classless_group_dismissal_hides_the_key(db_session: AsyncSession) -> None:
    """A plain permanent snooze on a group key (an older client) is never a no-op."""
    from particles.store.event_store import EventRefKind, record_event

    await record_event(
        db_session,
        actor="http:/curation/snooze",
        event_type=OperatorEventType.CURATION_CARD_SNOOZED,
        refs=[(EventRefKind.PARTICLE, "p-a")],
        payload={"card_key": "duplicate_group:p-a", "snoozed_until": None, "snooze_days": None},
    )
    assert "duplicate_group:p-a" in await suppressed_keys(db_session)
    assert (await group_rulings(db_session)).rulings == ()


@pytest.mark.asyncio
async def test_an_old_pair_dismissal_after_the_build_applies_to_the_served_group(
    db_session: AsyncSession,
) -> None:
    from particles.operations.curation.duplicate_groups import pair_withheld

    a, b, c = await _store(db_session, _belief("V one."), _belief("V two."), _belief("V three."))
    card = await _served(db_session, [_edge(a.id, b.id), _edge(b.id, c.id)])
    await apply_gesture(
        db_session,
        CurationCard.from_key(f"duplicate_pair:{'|'.join(sorted([b.id, c.id]))}"),
        "dismiss",
    )
    rulings = await group_rulings(db_session)
    out = regroup(
        card,
        active=None,
        linked={},
        rulings=rulings,
        withheld=pair_withheld(await suppressed_keys(db_session), rulings),
    )
    assert out is not None and sorted(out.particle_ids) == sorted([a.id, b.id])


class TestLookupAfterARuling:
    @pytest.mark.asyncio
    async def test_the_lookup_finds_a_group_under_its_regrouped_key(
        self, db_session: AsyncSession
    ) -> None:
        # A stored group whose survivor's side a later split left one node is
        # served under the other side's survivor; merge looks the card up by
        # that key, so the lookup must regroup before matching it.
        from particles.operations.curation import session as sess
        from particles.operations.curation.snapshot import CurationQueueResult

        a, b, c, d = await _store(
            db_session,
            _belief("R at /src."),
            _belief("R lives at /src."),
            _belief("R is on GH."),
            _belief("R is hosted on GH."),
        )
        linked = {a.id: frozenset({a.id, b.id}), b.id: frozenset({a.id, b.id})}
        (stored,) = _group(
            [_edge(a.id, c.id), _edge(b.id, c.id), _edge(c.id, d.id)],
            rank=_rank(a.id, b.id, c.id, d.id),
            linked=linked,
        )
        rulings = GroupRulings(((frozenset({a.id, b.id}), frozenset({c.id, d.id})),))
        state = sess._GroupState(linked=linked, rulings=rulings, withheld=rulings.withholds)
        with (
            patch.object(
                sess,
                "_collection_for",
                AsyncMock(return_value=([stored], CurationQueueResult(source="snapshot"))),
            ),
            patch.object(sess._GroupState, "read", AsyncMock(return_value=state)),
        ):
            assert await sess.get_curation_card(db_session, stored.key) is None
            found = await sess.get_curation_card(db_session, f"duplicate_group:{c.id}")
        assert found is not None and found.particle_ids == [c.id, d.id]
        assert found.diagnostic.startswith("2 possible duplicates")


# --- Pairs across Subjects ---------------------------------------


def _crossed(a: str, b: str, sim: float = 0.95) -> DuplicateEdge:
    return DuplicateEdge(a=a, b=b, similarity=sim, subject_id=None, cross_subject=True)


class TestCrossSubjectGroups:
    def test_a_card_holds_every_subject_its_members_are_linked_to(self) -> None:
        (card,) = group_pairs(
            [_edge("a", "b"), _crossed("b", "c")],
            linked={},
            withheld=GroupRulings().withholds,
            rank=_rank("a", "b", "c"),
            rulings=GroupRulings(),
            subjects={"a": ["s1"], "b": ["s1", "s2"], "c": ["s3"]},
        )
        # The Subject the pairs were found under first, then the members'.
        assert card.subject_ids == ["s1", "s2", "s3"]

    def test_without_member_subjects_only_the_pairs_subjects_are_named(self) -> None:
        (card,) = _group([_crossed("a", "b")])
        assert card.subject_ids == []

    def test_the_line_says_when_claims_were_filed_apart(self) -> None:
        (apart,) = _group([_crossed("a", "b")])
        assert "filed under different subjects" in apart.diagnostic
        (mixed,) = _group([_edge("a", "b"), _crossed("b", "c")])
        assert "1 of them across subjects" in mixed.diagnostic
        (same,) = _group([_edge("a", "b")])
        assert "subjects" not in same.diagnostic

    def test_counts_read_off_the_collection(self) -> None:
        cards = _group([_edge("a", "b"), _crossed("b", "c"), _crossed("x", "y"), _edge("p", "q")])
        assert cross_subject_counts(cards) == {"pairs": 2, "groups": 2}
        assert cross_subject_counts([]) == {"pairs": 0, "groups": 0}

    def test_a_regrouped_card_keeps_its_members_subjects(self) -> None:
        (card,) = group_pairs(
            [_crossed("a", "b"), _crossed("b", "c")],
            linked={},
            withheld=GroupRulings().withholds,
            rank=_rank("a", "b", "c"),
            rulings=GroupRulings(),
            subjects={"a": ["s1"], "b": ["s2"], "c": ["s3"]},
        )
        after = regroup(
            card,
            active={"a", "b"},
            linked={},
            rulings=GroupRulings(),
            subjects={"a": ["s1"], "b": ["s2"]},
        )
        assert after is not None
        assert after.subject_ids == ["s1", "s2"]

    @pytest.mark.asyncio
    async def test_the_built_card_names_its_members_subjects(
        self, db_session: AsyncSession
    ) -> None:
        from particles.core.schema import Subject
        from particles.store.subject_store import insert_subject

        one = Subject(canonical_name="particles.db", asserted_by="test")
        two = Subject(canonical_name="particles-engine-py", asserted_by="test")
        await insert_subject(db_session, one)
        await insert_subject(db_session, two)
        a, b = await _store(
            db_session,
            _belief("The store is at /data/particles.db.", subjects=[one.id]),
            _belief("The database lives at /data/particles.db.", subjects=[two.id]),
        )

        card = await _served(db_session, [_crossed(a.id, b.id)])

        assert sorted(card.subject_ids) == sorted([one.id, two.id])
        assert "'particles.db'" in card.diagnostic
        assert "'particles-engine-py'" in card.diagnostic
        assert card.pairs is not None and card.pairs[0].cross_subject is True
