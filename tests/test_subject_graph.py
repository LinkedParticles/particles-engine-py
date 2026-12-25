# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The subject graph's pure measurement."""

from __future__ import annotations

import random
import time

import pytest

from particles.core.subject_graph import Region, analyse, size_bucket, trivia

#: A fixed graph with every feature the snapshot records.
#:
#: Main body: A, B, C on a cycle (b1, b2, b3), D held on by b4, E by b6 under
#: D, F by b5 under E; G held on by b7 from B, with two beliefs of its own.
#: Islands: X-Y (one belief) and Z (one single-subject belief).
FIXTURE: dict[str, list[str]] = {
    "b1": ["A", "B"],
    "b2": ["B", "C"],
    "b3": ["C", "A"],
    "b4": ["A", "D"],
    "b6": ["D", "E"],
    "b5": ["E", "F"],
    "b7": ["B", "G"],
    "s1": ["D"],
    "s2": ["E"],
    "s3": ["E"],
    "g1": ["G"],
    "g2": ["G"],
    "x1": ["X", "Y"],
    "z1": ["Z"],
    "empty": [],
}


class TestFixture:
    def test_reproduces_its_counts(self) -> None:
        graph = analyse(FIXTURE)
        assert graph.subjects_in_graph == 10
        assert graph.beliefs_in_graph == 14  # "empty" names nothing
        assert graph.components == 3
        assert graph.main_body == frozenset("ABCDEFG")
        assert graph.main_body_beliefs == 12
        assert graph.islands == (Region(("X", "Y"), 1), Region(("Z",), 1))
        assert graph.island_subjects == 3
        assert graph.island_subject_share == pytest.approx(0.3)
        assert graph.pendant == (
            Region(("D", "E", "F"), 5, "b4"),
            Region(("G",), 2, "b7"),
        )
        assert graph.pendant_regions == 4
        assert graph.pendant_subjects == 4
        assert dict(graph.stakes) == {"b4": (3, 5), "b6": (2, 3), "b5": (1, 0), "b7": (1, 2)}
        assert dict(graph.holders) == {
            "D": ("b4",),
            "E": ("b4", "b6"),
            "F": ("b4", "b6", "b5"),
            "G": ("b7",),
        }

    def test_order_does_not_matter(self) -> None:
        shuffled = dict(reversed(list(FIXTURE.items())))
        assert analyse(shuffled) == analyse(FIXTURE)

    def test_a_cycle_has_no_load_bearing_belief(self) -> None:
        graph = analyse({"a": ["A", "B"], "b": ["B", "C"], "c": ["C", "A"]})
        assert graph.stakes == {}
        assert graph.pendant == ()

    def test_the_main_body_ties_break_on_beliefs_then_on_the_smallest_id(self) -> None:
        graph = analyse({"p": ["M", "N"], "q": ["A", "B"], "r": ["M"]})
        assert graph.main_body == frozenset({"M", "N"})
        graph = analyse({"p": ["M", "N"], "q": ["A", "B"]})
        assert graph.main_body == frozenset({"A", "B"})

    def test_an_empty_graph(self) -> None:
        graph = analyse({})
        assert graph.subjects_in_graph == 0
        assert graph.island_subject_share == 0.0

    def test_a_single_subject_main_body(self) -> None:
        graph = analyse({"s": ["A"], "t": ["A"]})
        assert graph.main_body == frozenset({"A"})
        assert graph.main_body_beliefs == 2
        assert graph.stakes == {}

    def test_trivia_is_the_marked_heavy_load_bearing_beliefs(self) -> None:
        beliefs = {"cut": ["A", "B"], "c2": ["A", "C"], "c3": ["C", "D"], "c4": ["D", "A"]}
        beliefs |= {f"w{i}": ["B"] for i in range(10)}
        graph = analyse(beliefs)
        assert graph.load_bearing_at_least() == ["cut"]
        assert trivia(graph, {"cut", "c2"}) == ["cut"]
        assert trivia(graph, {"c2"}) == []

    def test_size_buckets(self) -> None:
        assert [size_bucket(n) for n in (1, 2, 3, 9, 10, 400)] == [
            "1",
            "2",
            "3-9",
            "3-9",
            "10+",
            "10+",
        ]

    def test_a_long_chain_does_not_recurse(self) -> None:
        chain = {f"b{i}": [f"S{i:06d}", f"S{i + 1:06d}"] for i in range(20_000)}
        graph = analyse(chain)
        assert graph.components == 1
        # Every belief cuts the chain; the root block is the one holding S000000.
        assert len(graph.stakes) == 20_000
        assert graph.stakes["b0"] == (20_000, 19_999)


def _random_beliefs(rng: random.Random, subjects: int, beliefs: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for i in range(beliefs):
        k = rng.choices((1, 2, 3), weights=(6, 3, 1))[0]
        out[f"p{i}"] = [f"s{rng.randrange(subjects)}" for _ in range(k)]
    return out


class TestAgainstNetworkx:
    """Components and articulation points agree with networkx on random graphs."""

    @pytest.mark.parametrize("seed", range(12))
    def test_agrees(self, seed: int) -> None:
        nx = pytest.importorskip("networkx")
        rng = random.Random(seed)
        beliefs = _random_beliefs(rng, 60, 90)
        graph = analyse(beliefs)

        g = nx.Graph()
        for belief, subjects in beliefs.items():
            named = set(subjects)
            for s in named:
                g.add_node(("s", s))
            if len(named) > 1:
                for s in named:
                    g.add_edge(("b", belief), ("s", s))
        comps = list(nx.connected_components(g))
        assert graph.components == len(comps)
        main = min(
            comps,
            key=lambda c: (
                -sum(1 for k, _ in c if k == "s"),
                -sum(1 for subjects in beliefs.values() if any(("s", s) in c for s in subjects)),
                min(v for k, v in c if k == "s"),
            ),
        )
        assert graph.main_body == frozenset(v for k, v in main if k == "s")
        cut_beliefs = {v for k, v in nx.articulation_points(g.subgraph(main)) if k == "b"}
        assert set(graph.stakes) == cut_beliefs
        # A stake is what removing the belief cuts off the main body's largest block.
        sub = g.subgraph(main).copy()
        blocks = list(nx.biconnected_components(sub))
        root = min(blocks, key=lambda b: (-len(b), sorted(v[1] for v in b)))
        anchor = next(iter(root))
        for belief in cut_beliefs:
            h = sub.copy()
            h.remove_node(("b", belief))
            keep = anchor if anchor != ("b", belief) else next(v for v in root if v != anchor)
            stays = nx.node_connected_component(h, keep)
            cut = {v for k, v in h.nodes if k == "s"} - {v for k, v in stays if k == "s"}
            assert graph.stakes[belief][0] == len(cut), belief


class TestSlowBar:
    """the structural half takes under 10 seconds on the owner's size.

    The record's second bar (the whole pass without model rungs under 60
    seconds) mostly times the candidate scans and ledger work, which arrive
    with its second step; that step adds its benchmark.
    """

    def test_owner_sized_graph(self) -> None:
        rng = random.Random(437)
        # 25,457 subjects in the graph and 102,957 beliefs on them (2026-12-15).
        beliefs = _random_beliefs(rng, 25_457, 102_957)
        start = time.monotonic()
        graph = analyse(beliefs)
        elapsed = time.monotonic() - start
        assert graph.subjects_in_graph > 20_000
        assert elapsed < 10.0
