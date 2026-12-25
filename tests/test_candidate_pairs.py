# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Pure unit tests for the shared candidate-pair decide step.

``enumerate_candidate_pairs`` and ``co_evidential_components`` take plain
values, so every candidacy rule is exercised here with no session, no store
and no mocks (D2). The DB-backed behaviour of the two callers stays
covered by ``test_lint.py`` and ``test_links_suggest.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from particles.core.equivalence import co_evidential_components
from particles.core.schema import (
    AssertionModality,
    Confidence,
    Particle,
    ParticleRelation,
    ProvenanceRef,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.stance import STANCE_HOLDER_KEY
from particles.extraction.polarity import POLARITY_DECLINED, POLARITY_KEY
from particles.operations.candidate_pairs import (
    CandidatePair,
    enumerate_candidate_pairs,
    enumerate_pair_table,
    is_pair_eligible,
)


def _p(
    pid: str,
    *,
    properties: dict[str, object] | None = None,
    modality: AssertionModality = AssertionModality.FALSIFIABLE,
) -> Particle:
    return Particle(
        id=pid,
        content=f"claim {pid}",
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        provenance=[ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="ce")],
        assertion_modality=modality,
        properties=properties or {},
    )


def _emb(angle: float) -> np.ndarray:
    """A unit vector in the plane; cosine between two is cos(Δangle)."""
    return np.array([np.cos(angle), np.sin(angle), 0.0, 0.0], dtype=np.float32)


def _edge(a: str, b: str, confidence: float = 1.0) -> ParticleRelation:
    return ParticleRelation(
        particle_a=a,
        particle_b=b,
        relation_type=RelationType.CO_EVIDENTIAL,
        created_by=RelationCreatedBy.HUMAN_REVIEW,
        confidence=confidence,
    )


def _ids(pairs: list[CandidatePair]) -> list[tuple[str, str]]:
    return [(c.a.id, c.b.id) for c in pairs]


# ---------------------------------------------------------------------------
# co_evidential_components
# ---------------------------------------------------------------------------


class TestCoEvidentialComponents:
    def test_empty(self) -> None:
        assert co_evidential_components([], 0.0) == {}

    def test_transitive_closure_maps_every_member(self) -> None:
        comps = co_evidential_components([_edge("a", "b"), _edge("c", "b"), _edge("x", "y")], 0.0)
        abc = frozenset({"a", "b", "c"})
        assert comps == {
            "a": abc,
            "b": abc,
            "c": abc,
            "x": frozenset({"x", "y"}),
            "y": frozenset({"x", "y"}),
        }

    def test_edges_below_min_confidence_are_not_traversed(self) -> None:
        comps = co_evidential_components([_edge("a", "b", 0.9), _edge("b", "c", 0.4)], 0.5)
        assert comps["a"] == frozenset({"a", "b"})
        assert "c" not in comps

    def test_accepts_any_iterable(self) -> None:
        comps = co_evidential_components(iter([_edge("a", "b")]), 0.0)
        assert comps["b"] == frozenset({"a", "b"})


# ---------------------------------------------------------------------------
# is_pair_eligible
# ---------------------------------------------------------------------------


class TestIsPairEligible:
    def test_falsifiable_asserted_is_eligible(self) -> None:
        assert is_pair_eligible(_p("a"))

    def test_non_truth_apt_is_not(self) -> None:
        assert not is_pair_eligible(_p("a", modality=AssertionModality.EVALUATIVE))

    def test_non_asserted_is_not(self) -> None:
        assert not is_pair_eligible(_p("a", properties={POLARITY_KEY: POLARITY_DECLINED}))


# ---------------------------------------------------------------------------
# enumerate_candidate_pairs
# ---------------------------------------------------------------------------


class TestEnumerateCandidatePairs:
    def test_fewer_than_two_candidates(self) -> None:
        assert enumerate_candidate_pairs([], threshold=0.5, linked={}) == []
        assert enumerate_candidate_pairs([(_p("a"), _emb(0.0))], threshold=0.5, linked={}) == []

    def test_threshold_is_inclusive_and_similarity_on_unit_scale(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(0.0)), (_p("c"), _emb(np.pi / 2))]
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked={})
        assert _ids(pairs) == [("a", "b")]
        assert pairs[0].similarity == np.float32(1.0)
        assert pairs[0].tier == 0

    def test_anti_correlated_pair_clamps_to_zero(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(np.pi))]
        pairs = enumerate_candidate_pairs(cands, threshold=0.0, linked={})
        assert [c.similarity for c in pairs] == [0.0]

    def test_unnormalised_vectors_are_normalised(self) -> None:
        cands = [(_p("a"), 3 * _emb(0.0)), (_p("b"), 0.5 * _emb(0.0))]
        pairs = enumerate_candidate_pairs(cands, threshold=0.99, linked={})
        assert _ids(pairs) == [("a", "b")]

    def test_orientation_follows_candidate_order(self) -> None:
        cands = [(_p("z"), _emb(0.0)), (_p("a"), _emb(0.0))]
        assert _ids(enumerate_candidate_pairs(cands, threshold=0.5, linked={})) == [("z", "a")]

    def test_ordered_by_similarity_then_ids(self) -> None:
        cands = [
            (_p("a"), _emb(0.0)),
            (_p("b"), _emb(0.3)),
            (_p("c"), _emb(0.1)),
            (_p("d"), _emb(0.1)),
        ]
        pairs = enumerate_candidate_pairs(cands, threshold=0.9, linked={})
        sims = [c.similarity for c in pairs]
        assert sims == sorted(sims, reverse=True)
        # c and d are identical, so (c, d) leads; a is equidistant-ish to c/d
        # and the id tie-break orders (a, c) before (a, d).
        assert _ids(pairs)[0] == ("c", "d")
        assert _ids(pairs).index(("a", "c")) < _ids(pairs).index(("a", "d"))

    def test_already_linked_pairs_are_skipped_in_either_direction(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(0.0)), (_p("c"), _emb(0.0))]
        linked = co_evidential_components([_edge("b", "a")], 0.0)
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked=linked)
        assert sorted(_ids(pairs)) == [("a", "c"), ("b", "c")]

    def test_transitively_linked_pair_is_skipped(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("c"), _emb(0.0))]
        linked = co_evidential_components([_edge("a", "b"), _edge("b", "c")], 0.0)
        assert enumerate_candidate_pairs(cands, threshold=0.5, linked=linked) == []

    def test_self_pair_is_never_a_candidate(self) -> None:
        # A particle's co-evidential group always includes itself.
        cands = [(_p("a"), _emb(0.0)), (_p("a"), _emb(0.0))]
        assert enumerate_candidate_pairs(cands, threshold=0.5, linked={}) == []

    def test_excluded_pair_is_skipped_unordered(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(0.0)), (_p("c"), _emb(0.0))]
        pairs = enumerate_candidate_pairs(
            cands, threshold=0.5, linked={}, exclude={frozenset({"b", "a"})}
        )
        assert ("a", "b") not in _ids(pairs)
        assert len(pairs) == 2

    def test_stance_pairs_only_with_same_holder(self) -> None:
        cands = [
            (_p("plain"), _emb(0.0)),
            (_p("alice1", properties={STANCE_HOLDER_KEY: "alice"}), _emb(0.0)),
            (_p("alice2", properties={STANCE_HOLDER_KEY: "alice"}), _emb(0.0)),
            (_p("bob", properties={STANCE_HOLDER_KEY: "bob"}), _emb(0.0)),
            (_p("plain2"), _emb(0.0)),
        ]
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked={})
        assert sorted(_ids(pairs)) == [("alice1", "alice2"), ("plain", "plain2")]

    def test_scope_drops_out_of_scope_pairs_and_tiers_the_rest(self) -> None:
        # (h1, s) is the most similar pair but mixed; (h1, h2) is intra-scope.
        cands = [(_p("h1"), _emb(0.0)), (_p("h2"), _emb(0.2)), (_p("s"), _emb(0.01))]
        cands.append((_p("t"), _emb(0.02)))
        pairs = enumerate_candidate_pairs(
            cands, threshold=0.9, linked={}, scope=frozenset({"h1", "h2"})
        )
        tiers = [c.tier for c in pairs]
        assert tiers == sorted(tiers)
        assert _ids(pairs)[0] == ("h1", "h2")
        assert pairs[0].tier == 0
        assert ("s", "t") not in _ids(pairs)  # neither side in scope
        assert all(c.tier == 1 for c in pairs[1:])

    def test_empty_scope_keeps_nothing(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(0.0))]
        assert enumerate_candidate_pairs(cands, threshold=0.5, linked={}, scope=frozenset()) == []

    def test_no_scope_is_all_tier_zero(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(0.1)), (_p("c"), _emb(0.2))]
        pairs = enumerate_candidate_pairs(cands, threshold=0.9, linked={})
        assert pairs and all(c.tier == 0 for c in pairs)


# ---------------------------------------------------------------------------
# Cross-source ordering
# ---------------------------------------------------------------------------


def _from(pid: str, *entries: str) -> Particle:
    """A synthetic particle cut from the named corpus entries."""
    return _p(pid).model_copy(
        update={
            "provenance": [
                ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=e) for e in entries
            ]
        }
    )


class TestCrossSourceFirst:
    def test_same_source_flag(self) -> None:
        cands = [
            (_from("a", "note-1"), _emb(0.0)),
            (_from("b", "note-1"), _emb(0.0)),
            (_from("c", "note-2"), _emb(0.0)),
        ]
        by_ids = {
            (c.a.id, c.b.id): c.same_source
            for c in enumerate_candidate_pairs(cands, threshold=0.5, linked={})
        }
        assert by_ids == {("a", "b"): True, ("a", "c"): False, ("b", "c"): False}

    def test_one_shared_entry_is_enough(self) -> None:
        cands = [(_from("a", "note-1", "note-2"), _emb(0.0)), (_from("b", "note-2"), _emb(0.0))]
        [pair] = enumerate_candidate_pairs(cands, threshold=0.5, linked={})
        assert pair.same_source is True

    def test_particles_without_a_source_are_not_same_source(self) -> None:
        cands = [(_from("a"), _emb(0.0)), (_from("b"), _emb(0.0))]
        [pair] = enumerate_candidate_pairs(cands, threshold=0.5, linked={})
        assert pair.same_source is False

    def test_cross_source_pairs_precede_closer_same_source_pairs(self) -> None:
        # (a, b) is identical and from one note; (a, c) is less similar and
        # crosses notes. The cross-note pair is probed first.
        cands = [
            (_from("a", "note-1"), _emb(0.0)),
            (_from("b", "note-1"), _emb(0.0)),
            (_from("c", "note-2"), _emb(0.4)),
        ]
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked={}, cross_source_first=True)
        assert _ids(pairs) == [("a", "c"), ("b", "c"), ("a", "b")]

    def test_default_order_is_unchanged(self) -> None:
        cands = [
            (_from("a", "note-1"), _emb(0.0)),
            (_from("b", "note-1"), _emb(0.0)),
            (_from("c", "note-2"), _emb(0.4)),
        ]
        assert _ids(enumerate_candidate_pairs(cands, threshold=0.5, linked={}))[0] == ("a", "b")

    def test_scope_tier_still_leads(self) -> None:
        # Both-in-scope same-source pair (a, b) stays ahead of the mixed
        # cross-source pair (a, c): the harvest's own pairs come first.
        cands = [
            (_from("a", "note-1"), _emb(0.0)),
            (_from("b", "note-1"), _emb(0.0)),
            (_from("c", "note-2"), _emb(0.4)),
        ]
        pairs = enumerate_candidate_pairs(
            cands,
            threshold=0.5,
            linked={},
            scope=frozenset({"a", "b"}),
            cross_source_first=True,
        )
        assert _ids(pairs) == [("a", "b"), ("a", "c"), ("b", "c")]


class TestBlockScan:
    """The scan in blocks finds what the per-row loop found."""

    def test_the_scan_crosses_block_boundaries(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import particles.operations.candidate_pairs as cp

        monkeypatch.setattr(cp, "_BLOCK_ROWS", 2)
        cands = [(_p(f"p{k}"), _emb(0.01 * k)) for k in range(7)]
        pairs = enumerate_candidate_pairs(cands, threshold=0.999, linked={})
        expected = {
            (f"p{i}", f"p{j}")
            for i in range(7)
            for j in range(i + 1, 7)
            if np.cos(0.01 * (j - i)) >= 0.999
        }
        assert set(_ids(pairs)) == expected

    def test_a_reached_pair_after_the_last_in_scope_claim_is_found(self) -> None:
        cands = [
            (_p("s"), _emb(1.5)),
            (_p("r1"), _emb(0.0)),
            (_p("r2"), _emb(0.001)),
        ]
        pairs = enumerate_candidate_pairs(
            cands,
            threshold=0.99,
            linked={},
            scope=frozenset({"s"}),
            reached=frozenset({"r1", "r2"}),
        )
        assert _ids(pairs) == [("r1", "r2")]
        assert pairs[0].tier == 2

    def test_rows_past_the_scope_are_not_scanned(self) -> None:
        cands = [(_p("s"), _emb(0.0)), (_p("x"), _emb(1.0)), (_p("y"), _emb(1.0005))]
        pairs = enumerate_candidate_pairs(cands, threshold=0.99, linked={}, scope=frozenset({"s"}))
        assert pairs == []

    def test_a_zero_threshold_admits_an_opposite_pair_at_zero(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(np.pi))]
        [pair] = enumerate_candidate_pairs(cands, threshold=0.0, linked={})
        assert pair.similarity == 0.0


class TestBoundedScan:
    """The scan never holds every hit at once, and a scope masks hits per block."""

    def test_hits_come_one_block_at_a_time(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import particles.operations.candidate_pairs as cp

        monkeypatch.setattr(cp, "_BLOCK_ROWS", 2)
        matrix = np.asarray([_emb(0.0)] * 7, dtype=np.float32)
        blocks = cp._similar_blocks(matrix, 0.5, 7)
        first_i, first_j, first_sim = next(blocks)
        # Rows 0 and 1 only: 6 + 5 pairs, as arrays, before any later block runs.
        assert sorted(set(first_i.tolist())) == [0, 1]
        assert len(first_i) == len(first_j) == len(first_sim) == 11
        assert sum(len(i) for i, _, _ in blocks) == 21 - 11

    def test_out_of_scope_hits_never_reach_the_pair_rules(self) -> None:
        asked: list[tuple[str, str]] = []

        def decline(a: Particle, b: Particle) -> bool:
            asked.append((a.id, b.id))
            return False

        cands = [(_p("s"), _emb(0.0))] + [(_p(f"x{k}"), _emb(0.0)) for k in range(20)]
        # Order the scoped claim last, so every row is scanned.
        cands = cands[1:] + cands[:1]
        pairs = enumerate_candidate_pairs(
            cands, threshold=0.5, linked={}, scope=frozenset({"s"}), decline=decline
        )
        assert len(pairs) == 20
        assert len(asked) == 20  # not the 210 hits the scan found

    def test_matches_a_brute_force_reference(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import particles.operations.candidate_pairs as cp

        monkeypatch.setattr(cp, "_BLOCK_ROWS", 5)
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(40, 6)).astype(np.float32)
        cands = [(_p(f"p{k:02d}"), vectors[k]) for k in range(40)]
        scope = frozenset(f"p{k:02d}" for k in (3, 11, 12, 30))
        reached = frozenset(f"p{k:02d}" for k in (5, 6, 38))
        unit = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10)
        for use_scope in (False, True):
            got = enumerate_candidate_pairs(
                cands,
                threshold=0.3,
                linked={},
                scope=scope if use_scope else None,
                reached=reached,
            )
            expected = {}
            for i in range(40):
                for j in range(i + 1, 40):
                    sim = float(np.clip(unit[i] @ unit[j], 0.0, 1.0))
                    a, b = cands[i][0].id, cands[j][0].id
                    inside = (a in scope) + (b in scope)
                    if sim < 0.3:
                        continue
                    if use_scope and not inside and not (a in reached and b in reached):
                        continue
                    expected[(a, b)] = 2 - inside if use_scope else 0
            assert {(c.a.id, c.b.id): c.tier for c in got} == expected
            for c in got:
                i, j = int(c.a.id[1:]), int(c.b.id[1:])
                assert c.similarity == pytest.approx(float(unit[i] @ unit[j]), abs=1e-5)


class TestPairTable:
    """The same pairs in the same order, held as rows and built on demand."""

    def _cands(self) -> list[tuple[Particle, np.ndarray]]:  # type: ignore[type-arg]
        rng = np.random.default_rng(11)
        vectors = rng.normal(size=(30, 4)).astype(np.float32)
        # Two exact duplicates, so equal similarities fall to the id tie-break.
        vectors[7] = vectors[3]
        vectors[21] = vectors[3]
        return [
            (
                _p(f"p{(k * 7) % 30:02d}").model_copy(
                    update={
                        "provenance": [
                            ProvenanceRef(
                                type=ProvenanceRefType.SOURCE, corpus_entry_id=f"e{k % 4}"
                            )
                        ]
                    }
                ),
                vectors[k],
            )
            for k in range(30)
        ]

    def test_the_table_is_the_list_in_the_same_order(self) -> None:
        cands = self._cands()
        scope = frozenset({"p03", "p10", "p11", "p25"})
        reached = frozenset({"p01", "p02", "p28"})
        for kwargs in (
            {},
            {"cross_source_first": True},
            {"scope": scope, "reached": reached, "cross_source_first": True},
        ):
            table = enumerate_pair_table(cands, threshold=0.2, linked={}, **kwargs)  # type: ignore[arg-type]
            got = [(c.tier, c.same_source, c.similarity, c.a.id, c.b.id) for c in table]
            assert len(got) > 20
            assert got == sorted(
                got,
                key=lambda row: (
                    row[0],
                    bool(kwargs.get("cross_source_first")) and row[1],
                    -row[2],
                    row[3],
                    row[4],
                ),
            )
            assert list(table) == list(
                enumerate_candidate_pairs(cands, threshold=0.2, linked={}, **kwargs)  # type: ignore[arg-type]
            )

    def test_rows_read_as_a_sequence(self) -> None:
        cands = [(_p("a"), _emb(0.0)), (_p("b"), _emb(0.01)), (_p("c"), _emb(0.4))]
        table = enumerate_pair_table(cands, threshold=0.5, linked={})
        assert len(table) == 3
        assert [(c.a.id, c.b.id) for c in table[:2]] == [("a", "b"), ("b", "c")]
        assert table[-1] == table[2]
        assert table.side_in(frozenset({"a"})).tolist() == [True, False, True]
        assert table.side_in(frozenset()).tolist() == [False, False, False]
        kept = table.take(np.asarray([True, False, True]))
        assert [(c.a.id, c.b.id) for c in kept] == [("a", "b"), ("a", "c")]
        assert [(c.a.id, c.b.id) for c in table.take(np.asarray([2, 0]))] == [
            ("a", "c"),
            ("a", "b"),
        ]

    def test_no_candidates_is_an_empty_table(self) -> None:
        assert len(enumerate_pair_table([], threshold=0.5, linked={})) == 0
        table = enumerate_pair_table(
            [(_p("a"), _emb(0.0)), (_p("b"), _emb(1.5))], threshold=0.9, linked={}
        )
        assert list(table) == [] and table.truncated is False


class TestMaxHits:
    """The scan stops at ``max_hits`` and marks the result."""

    def test_the_scan_stops_and_marks_the_result(self) -> None:
        cands = [(_p(f"p{k}"), _emb(0.0)) for k in range(5)]
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked={}, max_hits=3)
        assert len(pairs) == 3
        assert pairs.truncated is True

    def test_the_cap_counts_hits_across_blocks(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import particles.operations.candidate_pairs as cp

        monkeypatch.setattr(cp, "_BLOCK_ROWS", 2)
        # Seven identical claims: blocks of 11, 7 and 3 hits. A cap of 15
        # falls inside the second block.
        cands = [(_p(f"p{k}"), _emb(0.0)) for k in range(7)]
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked={}, max_hits=15)
        assert len(pairs) == 15
        assert pairs.truncated is True
        # A cap that lands exactly on a block's end stops there.
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked={}, max_hits=18)
        assert len(pairs) == 18
        assert pairs.truncated is True
        assert len(enumerate_candidate_pairs(cands, threshold=0.5, linked={}, max_hits=22)) == 21

    def test_a_scan_under_the_cap_is_not_truncated(self) -> None:
        cands = [(_p(f"p{k}"), _emb(0.0)) for k in range(3)]
        pairs = enumerate_candidate_pairs(cands, threshold=0.5, linked={}, max_hits=4)
        assert len(pairs) == 3
        assert pairs.truncated is False
