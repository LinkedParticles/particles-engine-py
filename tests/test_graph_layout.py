# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Pure unit tests for the graph view's layout step (D2).

:func:`plan_graph` and :func:`finish_graph` are the decide half of
``build_graph_data``: they take the gathered maps as plain values, so every
layout rule is exercised here without a store. The end-to-end behaviour
through a seeded store stays covered by ``test_graph_exporter.py``.

The neighbour-link rules are exercised the same way: the cut by
link weight, the grouping, the per-link cap with its exact counts, and the
order the subjects are listed in.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from particles.core.schema import (
    Confidence,
    GraphData,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    Subject,
    UncertaintyNature,
)
from particles.operations.graph_view import (
    GraphLayoutInputs,
    NeighbourhoodParts,
    NodeSelection,
    divide_neighbourhood,
    finish_graph,
    group_subjects,
    plan_graph,
    select_subjects,
)


def _particle(pid: str, *subject_ids: str, supersedes: str | None = None) -> Particle:
    return Particle(
        id=pid,
        content=f"claim {pid}",
        confidence=Confidence(value=0.9),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=f"e-{pid}")],
        asserted_by="test",
        subject_ids=list(subject_ids),
        supersedes=supersedes,
    )


def _inputs(particles: list[Particle], **overrides: Any) -> GraphLayoutInputs:
    by_id = {p.id: p for p in particles}
    subject_ids = sorted({sid for p in particles for sid in p.subject_ids})
    base = GraphLayoutInputs(
        scope_type="query",
        scope_ref="q",
        scope_desc="query retrieval set (top 10)",
        as_of=None,
        history=False,
        particles=by_id,
        ghosts=frozenset(),
        hit_ids=frozenset(),
        hit_rank={},
        hop_by_subject={sid: 0 for sid in subject_ids},
        eff={pid: 0.5 for pid in by_id},
        badges={},
        utility={},
        source_uris={},
        as_of_notes={},
        subjects_by_id={
            sid: Subject(id=sid, canonical_name=sid.upper(), asserted_by="test")
            for sid in subject_ids
        },
        viewer_subject_ids=frozenset(),
        min_particle_confidence=0.0,
        dropped_below_threshold=0,
        excluded_undatable=0,
        missing_disputants=0,
    )
    return replace(base, **overrides)


def _plan_and_finish(inputs: GraphLayoutInputs, **caps: Any) -> GraphData:
    """Plan then finish one scope, for a test that has every annotation in hand."""
    return finish_graph(plan_graph(inputs, **caps), inputs, **caps)


def _layout(inputs: GraphLayoutInputs, *, max_nodes: int = 50, per_subject: int = 50) -> Any:
    return _plan_and_finish(inputs, max_nodes=max_nodes, max_particles_per_subject=per_subject)


# -- node ranking -------------------------------------------------------------


def test_ranking_hop_then_support() -> None:
    particles = [_particle("p1", "a"), _particle("p2", "b"), _particle("p3", "c")]
    graph = _layout(
        _inputs(
            particles,
            scope_type="subject",
            scope_ref="c",
            hop_by_subject={"c": 0, "a": 1, "b": 1},
            eff={"p1": 0.2, "p2": 0.8, "p3": 0.1},
        )
    )
    # Hop distance first (anchor c), then descending support (b before a).
    assert [n.subject_id for n in graph.nodes] == ["c", "b", "a"]
    assert [n.hop for n in graph.nodes] == [0, 1, 1]
    assert graph.nodes[1].max_effective_confidence == 0.8


def test_ranking_viewer_adjacency_beats_support_within_a_hop() -> None:
    particles = [
        _particle("p1", "a"),
        _particle("p2", "b"),
        _particle("pv", "b", "viewer"),
    ]
    inputs = _inputs(
        particles,
        hop_by_subject={"a": 1, "b": 1, "viewer": 1},
        eff={"p1": 0.9, "p2": 0.1, "pv": 0.1},
    )
    assert [n.subject_id for n in _layout(inputs).nodes] == ["a", "b", "viewer"]
    adjacent = _layout(replace(inputs, viewer_subject_ids=frozenset({"viewer"})))
    # The viewer and the subject sharing an in-scope particle with them rank first.
    assert [n.subject_id for n in adjacent.nodes] == ["b", "viewer", "a"]


def test_ranking_hit_rank_before_support() -> None:
    particles = [_particle("p1", "a"), _particle("p2", "b")]
    graph = _layout(
        _inputs(
            particles,
            hit_ids=frozenset({"p1", "p2"}),
            hit_rank={"p2": 0, "p1": 1},
            eff={"p1": 0.9, "p2": 0.1},
        )
    )
    assert [n.subject_id for n in graph.nodes] == ["b", "a"]
    assert all(info.retrieval_hit for info in graph.particles.values())


def test_subject_anchor_always_renders() -> None:
    graph = _layout(
        _inputs(
            [_particle("p1", "a")],
            scope_type="subject",
            scope_ref="anchor",
            hop_by_subject={"anchor": 0, "a": 1},
        )
    )
    assert [n.subject_id for n in graph.nodes] == ["anchor", "a"]
    assert graph.nodes[0].label == "anchor"  # unknown subject falls back to its id
    assert graph.nodes[0].cargo == []


# -- max_nodes cut --------------------------------------------------------------


def test_max_nodes_cut_and_disclosure() -> None:
    particles = [_particle("p1", "a"), _particle("p2", "b"), _particle("p3", "c")]
    graph = _layout(
        _inputs(particles, eff={"p1": 0.9, "p2": 0.5, "p3": 0.1}),
        max_nodes=2,
    )
    assert [n.subject_id for n in graph.nodes] == ["a", "b"]
    assert "p3" not in graph.particles
    assert graph.census.candidate_subjects == 3
    assert graph.census.rendered_subjects == 2
    assert graph.census.candidate_particles == 3
    assert graph.census.rendered_particles == 2
    assert graph.disclosures == [
        "showing 2 of 3 subjects (graph.max_nodes = 2) — this view is a disclosed "
        "lower bound, not a census"
    ]


def test_no_disclosure_under_the_cap() -> None:
    assert _layout(_inputs([_particle("p1", "a")])).disclosures == []


# -- edge versus cargo ------------------------------------------------------------


def test_edge_versus_cargo_assignment() -> None:
    particles = [
        _particle("solo", "a"),
        _particle("pair", "a", "b"),
        _particle("tri", "a", "b", "c"),
    ]
    graph = _layout(_inputs(particles))
    assert [(e.source, e.target, e.particle_id) for e in graph.edges] == [
        ("a", "b", "pair"),
        ("a", "b", "tri"),
        ("a", "c", "tri"),
        ("b", "c", "tri"),
    ]
    cargo = {n.subject_id: n.cargo for n in graph.nodes}
    assert cargo == {"a": ["solo"], "b": [], "c": []}


def test_edge_degrades_to_cargo_when_one_end_is_cut() -> None:
    particles = [_particle("pair", "a", "b"), _particle("strong", "a")]
    graph = _layout(
        _inputs(particles, hop_by_subject={"a": 0, "b": 1}),
        max_nodes=1,
    )
    assert graph.edges == []
    assert graph.nodes[0].cargo == ["pair", "strong"]


def test_unrendered_particles_drop_unless_foreground() -> None:
    particles = [_particle("p1", "a"), _particle("orphan"), _particle("hit")]
    graph = _layout(_inputs(particles, hit_ids=frozenset({"hit"}), hit_rank={"hit": 0}))
    assert set(graph.particles) == {"p1", "hit"}
    assert graph.disclosures == [
        "1 foreground particle(s) have no linked subject, so no subject node "
        "carries them — they are listed in the detail panel"
    ]


# -- per-subject cargo cap ------------------------------------------------------------


def test_cargo_cap_keeps_foreground_ahead_of_higher_confidence() -> None:
    particles = [
        _particle("weak-hit", "a"),
        _particle("strong", "a"),
        _particle("mid", "a"),
        _particle("pair", "a", "b"),
    ]
    graph = _layout(
        _inputs(
            particles,
            hit_ids=frozenset({"weak-hit"}),
            hit_rank={"weak-hit": 0},
            eff={"weak-hit": 0.1, "strong": 0.9, "mid": 0.5, "pair": 0.5},
        ),
        per_subject=2,
    )
    node_a = next(n for n in graph.nodes if n.subject_id == "a")
    assert node_a.cargo == ["weak-hit", "strong"]
    assert node_a.cargo_truncated == 1
    assert "mid" not in graph.particles
    assert "pair" in graph.particles  # edges are never cargo-capped
    assert graph.disclosures == [
        "1 particle(s) beyond the per-subject panel cap omitted "
        "(graph.max_particles_per_subject = 2)"
    ]


def test_cargo_order_is_confidence_then_id() -> None:
    particles = [_particle("b", "s"), _particle("a", "s"), _particle("c", "s")]
    graph = _layout(_inputs(particles, eff={"a": 0.5, "b": 0.5, "c": 0.9}))
    assert graph.nodes[0].cargo == ["c", "a", "b"]


# -- lineage edges ----------------------------------------------------------------


def test_supersession_edges_only_between_rendered_particles() -> None:
    particles = [
        _particle("old", "a"),
        _particle("new", "a", supersedes="old"),
        _particle("newer", "a", supersedes="gone"),
    ]
    graph = _layout(_inputs(particles, history=True, ghosts=frozenset({"old"})))
    assert [(s.predecessor_id, s.successor_id) for s in graph.supersessions] == [("old", "new")]
    assert graph.particles["old"].ghost
    assert not graph.particles["new"].ghost
    assert graph.history


def test_ghosts_do_not_count_toward_node_support() -> None:
    particles = [_particle("ghost", "a"), _particle("live", "a")]
    graph = _layout(
        _inputs(particles, ghosts=frozenset({"ghost"}), eff={"ghost": 0.9, "live": 0.3})
    )
    assert graph.nodes[0].max_effective_confidence == 0.3


# -- carried annotations and settled disclosures ------------------------------------


def test_gathered_counts_become_disclosures_and_census() -> None:
    graph = _layout(
        _inputs(
            [_particle("p1", "a")],
            scope_type="inconsistency",
            scope_ref="inc",
            min_particle_confidence=0.4,
            dropped_below_threshold=2,
            excluded_undatable=1,
            missing_disputants=1,
        )
    )
    assert graph.census.dropped_below_threshold == 2
    assert graph.census.excluded_undatable == 1
    assert graph.disclosures == [
        "2 particle(s) below min_particle_confidence = 0.4 dropped",
        "1 retired particle(s) excluded fail-closed: retirement instant not reconstructible",
        "1 disputant particle(s) referenced by this INCONSISTENCY no longer exist "
        "in the store — the evidence shown is incomplete",
    ]


def test_node_utility_sums_rendered_particles() -> None:
    particles = [_particle("p1", "a"), _particle("p2", "a")]
    graph = _layout(
        _inputs(particles, utility={"p1": 1.5, "p2": 0.5}, source_uris={"p1": "https://x"})
    )
    assert graph.nodes[0].utility_score == 2.0
    assert graph.particles["p1"].source_uri == "https://x"
    assert graph.particles["p2"].source_uri is None


# -- neighbour links: the cut by link weight ---------------------------


def _linked(particles: list[Particle], **overrides: Any) -> GraphLayoutInputs:
    """A subject scope anchored on ``x`` with neighbour links on."""
    subject_ids = sorted({sid for p in particles for sid in p.subject_ids})
    defaults: dict[str, Any] = {
        "scope_type": "subject",
        "scope_ref": "x",
        "scope_desc": "subject x neighbourhood (1 hop)",
        "hop_by_subject": {sid: (0 if sid == "x" else 1) for sid in subject_ids},
        "neighbour_links": True,
    }
    return _inputs(particles, **{**defaults, **overrides})


def test_link_weight_outranks_support_within_a_hop() -> None:
    particles = [
        _particle("a1", "x", "a"),
        _particle("a2", "x", "a"),
        _particle("a3", "x", "a"),
        _particle("b1", "x", "b"),
    ]
    eff = {"a1": 0.2, "a2": 0.2, "a3": 0.2, "b1": 0.9}
    on = _layout(_linked(particles, eff=eff), max_nodes=2)
    # Three particles tie a to the anchor; one confident particle ties b.
    assert [n.subject_id for n in on.nodes] == ["x", "a"]
    off = _layout(_linked(particles, eff=eff, neighbour_links=False), max_nodes=2)
    assert [n.subject_id for n in off.nodes] == ["x", "b"]


def test_support_breaks_a_link_weight_tie() -> None:
    particles = [_particle("a1", "x", "a"), _particle("b1", "x", "b")]
    selection = select_subjects(_linked(particles, eff={"a1": 0.2, "b1": 0.9}), max_nodes=10)
    assert selection.ranked == ("x", "b", "a")
    assert selection.link_weight == {"a": 1, "b": 1}


def test_link_weight_counts_only_particles_to_a_nearer_hop() -> None:
    particles = [
        _particle("xa", "x", "a"),
        _particle("ac", "a", "c"),
        _particle("a-own", "a"),
        _particle("cc", "c", "d"),
    ]
    selection = select_subjects(
        _linked(particles, hop_by_subject={"x": 0, "a": 1, "c": 2, "d": 2}), max_nodes=10
    )
    # a is joined to the anchor once; its own claim and its link outward do not
    # count. c is joined to a hop-1 subject once; d only to another hop-2 one.
    assert selection.link_weight == {"a": 1, "c": 1}


def test_ghosts_carry_no_link_weight() -> None:
    particles = [_particle("old", "x", "a"), _particle("live", "x", "b")]
    selection = select_subjects(_linked(particles, ghosts=frozenset({"old"})), max_nodes=10)
    assert selection.link_weight == {"b": 1}


# -- neighbour links: grouping -------------------------------------------


def test_groups_are_found_from_shared_particles_and_numbered_by_size() -> None:
    weights = {
        ("a", "b"): 3,
        ("a", "c"): 3,
        ("b", "c"): 3,
        ("c", "p"): 1,  # one weak link between the two groups
        ("p", "q"): 4,
        ("lone", "lone2"): 0,
    }
    groups = group_subjects(["a", "b", "c", "p", "q", "lone", "lone2"], weights)
    assert groups == {"a": 0, "b": 0, "c": 0, "p": 1, "q": 1}


def test_groups_of_equal_size_are_numbered_by_smallest_member() -> None:
    assert group_subjects(["m", "n", "c", "d"], {("m", "n"): 1, ("c", "d"): 1}) == {
        "c": 0,
        "d": 0,
        "m": 1,
        "n": 1,
    }


def test_grouping_does_not_depend_on_the_order_it_is_given() -> None:
    subjects = [f"s{i:02d}" for i in range(12)]
    weights = {
        (subjects[i], subjects[j]): 1 + ((i * 7 + j * 3) % 4)
        for i in range(12)
        for j in range(i + 1, 12)
        if (i + j) % 3 != 0
    }
    expected = group_subjects(subjects, weights)
    assert group_subjects(subjects[::-1], dict(reversed(list(weights.items())))) == expected
    assert len(set(expected.values())) >= 2  # the fixture really has structure


def test_no_links_means_no_groups() -> None:
    assert group_subjects(["a", "b"], {}) == {}
    assert group_subjects([], {("a", "b"): 2}) == {}


# -- neighbour links: the per-link cap and exact counts -------------------


def _capped(particles: list[Particle], link_ids: set[str], cap: int, **overrides: Any) -> Any:
    return _plan_and_finish(
        _linked(particles, link_ids=frozenset(link_ids), **overrides),
        max_nodes=50,
        max_particles_per_subject=50,
        max_particles_per_link=cap,
    )


def _link(graph: Any, a: str, b: str) -> tuple[int, int]:
    link = next(x for x in graph.links if (x.source, x.target) == (a, b))
    return link.particle_count, link.truncated


def test_link_cap_keeps_the_best_supported_and_counts_them_all() -> None:
    spokes = [_particle("xa", "x", "a"), _particle("xb", "x", "b")]
    links = [_particle(f"l{i}", "a", "b") for i in range(5)]
    eff = {"xa": 0.5, "xb": 0.5, "l0": 0.1, "l1": 0.9, "l2": 0.5, "l3": 0.7, "l4": 0.3}
    graph = _capped(spokes + links, {p.id for p in links}, 2, eff=eff)
    assert {pid for pid in graph.particles if pid.startswith("l")} == {"l1", "l3"}
    assert _link(graph, "a", "b") == (5, 3)
    assert _link(graph, "a", "x") == (1, 0)
    assert graph.census.link_particles_omitted == 3
    assert graph.census.candidate_particles == 7
    assert graph.census.rendered_particles == 4
    assert graph.disclosures == [
        "3 particle(s) on links between neighbours omitted (graph.max_particles_per_link = 2)"
    ]


def test_the_scopes_own_particles_are_never_capped() -> None:
    own = [_particle(f"own{i}", "x", "a", "b") for i in range(4)]
    extra = [_particle("l0", "a", "b"), _particle("l1", "a", "b")]
    graph = _capped(own + extra, {"l0", "l1"}, 1, eff={"l0": 0.9, "l1": 0.1})
    # Four of the anchor's own particles name both neighbours, and all render;
    # the cap takes one of the two the link gather added.
    assert {pid for pid in graph.particles} == {"own0", "own1", "own2", "own3", "l0"}
    assert _link(graph, "a", "b") == (6, 1)
    assert graph.disclosures == [
        "1 particle(s) on links between neighbours omitted (graph.max_particles_per_link = 1)"
    ]


def test_a_particle_kept_for_one_pair_draws_every_segment_it_has() -> None:
    spokes = [_particle(f"x{s}", "x", s) for s in "abc"]
    links = [_particle("ab", "a", "b"), _particle("abc", "a", "b", "c")]
    graph = _capped(spokes + links, {"ab", "abc"}, 1, eff={"ab": 0.9, "abc": 0.2})
    # abc loses the a-b pair to ab but is the only particle on a-c and b-c, so
    # it renders, and a-b then shows both.
    assert {"ab", "abc"} <= set(graph.particles)
    assert _link(graph, "a", "b") == (2, 0)
    assert graph.census.link_particles_omitted == 0


def test_a_link_particle_with_one_rendered_subject_is_never_cargo() -> None:
    particles = [_particle("xa", "x", "a"), _particle("stray", "a", "gone")]
    graph = _capped(particles, {"stray"}, 3, hop_by_subject={"x": 0, "a": 1})
    assert "stray" not in graph.particles
    assert all(n.cargo == [] for n in graph.nodes)


def test_ghosts_are_history_not_links() -> None:
    particles = [_particle("old", "x", "a"), _particle("live", "x", "a")]
    graph = _capped(particles, set(), 3, ghosts=frozenset({"old"}), history=True)
    assert _link(graph, "a", "x") == (1, 0)
    assert "old" in graph.particles  # still drawn, as a ghost edge


# -- neighbour links: the order on the wire ----------------------------------


def _grouped_world() -> list[Particle]:
    spokes = [_particle(f"x-{s}", "x", s) for s in ("a", "b", "c", "p", "q", "solo")]
    spokes.append(_particle("x-q2", "x", "q"))  # q is tied to the anchor twice
    trio = [_particle("ab", "a", "b"), _particle("ac", "a", "c"), _particle("bc", "b", "c")]
    duo = [_particle("pq", "p", "q")]
    return spokes + trio + duo


def test_nodes_are_listed_anchor_then_groups_then_the_ungrouped() -> None:
    world = _grouped_world()
    graph = _capped(world, {"ab", "ac", "bc", "pq"}, 3)
    assert [n.subject_id for n in graph.nodes] == ["x", "a", "b", "c", "q", "p", "solo"]
    assert [n.cluster for n in graph.nodes] == [None, 0, 0, 0, 1, 1, None]


def test_links_off_restores_the_earlier_layout() -> None:
    world = [p for p in _grouped_world() if p.id.startswith("x-")]
    eff = {p.id: 0.5 for p in world} | {"x-solo": 0.9}
    graph = _layout(_linked(world, eff=eff, neighbour_links=False))
    # Rank order (support, then id), no counts and no groups.
    assert [n.subject_id for n in graph.nodes] == ["x", "solo", "a", "b", "c", "p", "q"]
    assert graph.links == []
    assert all(n.cluster is None for n in graph.nodes)


def test_other_scopes_carry_no_links_or_groups() -> None:
    particles = [_particle("ab", "a", "b"), _particle("bc", "b", "c")]
    graph = _layout(_inputs(particles, neighbour_links=True))
    assert graph.links == []
    assert all(n.cluster is None for n in graph.nodes)


def test_layout_is_a_function_of_the_particles_not_their_order() -> None:
    world = _grouped_world()
    forward = _capped(world, {"ab", "ac", "bc", "pq"}, 1)
    backward = _capped(world[::-1], {"ab", "ac", "bc", "pq"}, 1)
    assert forward.model_dump_json() == backward.model_dump_json()


def test_the_plan_names_what_renders_before_any_annotation() -> None:
    world = _grouped_world()
    inputs = _linked(world, link_ids=frozenset({"ab", "ac", "bc", "pq"}))
    plan = plan_graph(inputs, max_nodes=3, max_particles_per_subject=50, max_particles_per_link=1)
    # Three subjects render, so only the particles among them are annotated.
    assert plan.selection.rendered == ("x", "q", "a")
    assert set(plan.rendered_particles) == {"x-a", "x-q", "x-q2", "x-b", "x-c", "x-p", "x-solo"}


# -- the neighbourhood overview: parts (to §5) -----------------------


def _neighbourhood(extra: list[Particle] | None = None, **overrides: Any) -> GraphLayoutInputs:
    """Anchor x with neighbours b to g: b, c, d share particles, and so do e, f."""
    particles = [
        _particle("x-b", "x", "b"),
        _particle("x-b2", "x", "b"),
        _particle("x-c", "x", "c"),
        _particle("x-d", "x", "d"),
        _particle("x-e", "x", "e"),
        _particle("x-f", "x", "f"),
        _particle("x-g", "x", "g"),
        _particle("bc1", "b", "c"),
        _particle("bc2", "b", "c"),
        _particle("cd", "c", "d"),
        _particle("ef", "e", "f"),
        _particle("ce", "c", "e"),
        *(extra or []),
    ]
    subject_ids = sorted({sid for p in particles for sid in p.subject_ids})
    hops = {sid: (0 if sid == "x" else 1) for sid in subject_ids}
    return _inputs(
        particles,
        **{
            "scope_type": "subject",
            "scope_ref": "x",
            "hop_by_subject": hops,
            "neighbour_links": True,
            **overrides,
        },
    )


def _divide(inputs: GraphLayoutInputs, max_groups: int = 12) -> NeighbourhoodParts:
    neighbours = [sid for sid in inputs.hop_by_subject if sid != inputs.scope_ref]
    return divide_neighbourhood(inputs, neighbours, max_groups=max_groups)


def test_every_neighbour_falls_in_exactly_one_part() -> None:
    parts = _divide(_neighbourhood())
    assert [(p.kind, p.number, p.members) for p in parts.parts] == [
        ("group", 0, ("c", "b", "d")),
        ("group", 1, ("e", "f")),
        ("ungrouped", None, ("g",)),
    ]
    assert sorted(parts.part_of) == ["b", "c", "d", "e", "f", "g"]
    assert sum(len(p.members) for p in parts.parts) == 6


def test_members_are_ordered_by_links_among_neighbours_then_anchor_then_id() -> None:
    # c is on four particles that join neighbours (bc1, bc2, cd, ce), b on two, d on one.
    assert _divide(_neighbourhood()).parts[0].members == ("c", "b", "d")
    # Two subjects no neighbour links: the one sharing more with the anchor is first.
    extra = [_particle("x-h", "x", "h"), _particle("x-h2", "x", "h")]
    assert _divide(_neighbourhood(extra)).parts[-1].members == ("h", "g")


def test_a_part_counts_the_anchors_particles_and_keeps_the_best_confidence() -> None:
    inputs = _neighbourhood()
    eff = {pid: 0.5 for pid in inputs.particles} | {"x-b2": 0.9, "bc1": 0.99}
    parts = _divide(replace(inputs, eff=eff))
    first = parts.parts[0]
    # x-b, x-b2, x-c and x-d name the anchor and a member; bc1 does not name the anchor.
    assert (first.particle_count, first.max_effective_confidence) == (4, 0.9)
    assert parts.anchor_weight == {"b": 2, "c": 1, "d": 1, "e": 1, "f": 1, "g": 1}


def test_groups_past_the_limit_fold_into_one_part() -> None:
    parts = _divide(_neighbourhood(), max_groups=1)
    assert [(p.kind, p.group_count, p.members) for p in parts.parts] == [
        ("group", 1, ("c", "b", "d")),
        ("smaller_groups", 1, ("e", "f")),
        ("ungrouped", 0, ("g",)),
    ]


def test_links_between_parts_count_each_particle_once() -> None:
    assert _divide(_neighbourhood()).links == ((0, 1, 1),)
    # A second particle between the same two parts is counted beside the first.
    twice = _divide(_neighbourhood([_particle("df", "d", "f")]))
    assert twice.links == ((0, 1, 2),)


def test_an_anchor_particle_naming_two_neighbours_links_them() -> None:
    parts = _divide(_neighbourhood([_particle("x-g-d", "x", "g", "d")]))
    # g now shares a particle with d, so it is no longer ungrouped.
    assert all(p.kind == "group" for p in parts.parts)
    assert "g" in {sid for p in parts.parts for sid in p.members}


def test_ghosts_count_in_no_part() -> None:
    inputs = _neighbourhood([_particle("old-df", "d", "f"), _particle("old-x-g", "x", "g")])
    parts = _divide(replace(inputs, ghosts=frozenset({"old-df", "old-x-g"})))
    assert parts.links == ((0, 1, 1),)
    assert parts.parts[-1].particle_count == 1


def test_the_division_does_not_depend_on_the_order_it_is_given() -> None:
    inputs = _neighbourhood()
    backward = replace(inputs, particles=dict(reversed(list(inputs.particles.items()))))
    assert _divide(inputs) == _divide(backward)
    neighbours = sorted(inputs.hop_by_subject, reverse=True)
    assert divide_neighbourhood(inputs, neighbours, max_groups=12) == _divide(inputs)


def test_a_neighbour_whose_links_were_not_read_joins_no_group() -> None:
    inputs = _neighbourhood()
    neighbours = [sid for sid in inputs.hop_by_subject if sid != "x"]
    parts = divide_neighbourhood(inputs, neighbours, max_groups=12, unread=["c"])
    # c tied b, d and e together. Unread, it links nothing, whatever the
    # particles in hand say, and it is still counted once.
    assert [(p.kind, set(p.members)) for p in parts.parts] == [
        ("group", {"e", "f"}),
        ("ungrouped", {"b", "c", "d", "g"}),
    ]
    assert parts.unread == 1
    assert sum(len(p.members) for p in parts.parts) == 6
    assert _divide(inputs).unread == 0


def _overview(inputs: GraphLayoutInputs, **kwargs: Any) -> Any:
    """Finish a divided neighbourhood as the build does: the overview, or one part."""
    parts = _divide(inputs, kwargs.pop("max_groups", 12))
    opened = kwargs.pop("opened", None)
    if opened is None:
        drawn = replace(
            inputs,
            particles={
                pid: p
                for pid, p in inputs.particles.items()
                if parts.part_of.keys().isdisjoint(p.subject_ids)
            },
            selection=NodeSelection(ranked=("x",), rendered=("x",), link_weight={}),
        )
    else:
        members = set(parts.parts[opened].members)
        drawn = replace(
            inputs,
            hop_by_subject={
                sid: hop
                for sid, hop in inputs.hop_by_subject.items()
                if sid == "x" or sid in members
            },
        )
    plan = plan_graph(drawn, max_nodes=50, max_particles_per_subject=50)
    return finish_graph(
        plan,
        drawn,
        max_nodes=50,
        max_particles_per_subject=50,
        parts=parts,
        opened=opened,
        **kwargs,
    )


def test_the_overview_draws_the_anchor_and_counts_the_rest() -> None:
    graph = _overview(_neighbourhood([_particle("x-own", "x")]))
    assert graph.view == "groups"
    assert [n.subject_id for n in graph.nodes] == ["x"]
    # The anchor's cargo is the claims that name no neighbour.
    assert graph.nodes[0].cargo == ["x-own"] and set(graph.particles) == {"x-own"}
    assert graph.links == [] and graph.edges == []
    assert [(g.kind, g.part, g.member_count, g.caption) for g in graph.groups] == [
        ("group", "c", 3, "C, B, D"),
        ("group", "e", 2, "E, F"),
        ("ungrouped", "g", 1, "linked only to X"),
    ]
    assert [(x.source, x.target, x.particle_count) for x in graph.group_links] == [("c", "e", 1)]
    census = graph.census
    assert census.candidate_subjects == 7 and census.rendered_subjects == 1
    assert census.grouped_subjects == 6
    assert sum(g.member_count for g in graph.groups) == census.candidate_subjects - 1
    # No subject is omitted, so there is no node-cap line.
    assert not any("graph.max_nodes" in line for line in graph.disclosures)
    assert graph.disclosures[0] == (
        "6 subject(s) one hop from the anchor are counted in 3 part(s) and not drawn: "
        "open a part to see its subjects"
    )


def test_the_anchors_shade_in_an_overview_covers_its_parts() -> None:
    inputs = _neighbourhood()
    eff = {pid: 0.5 for pid in inputs.particles} | {"x-e": 0.8}
    graph = _overview(replace(inputs, eff=eff))
    # Every one of the anchor's claims names a neighbour, so it has no cargo,
    # and its best-supported claim is still the best one counted on a part.
    assert graph.nodes[0].cargo == []
    assert graph.nodes[0].max_effective_confidence == 0.8
    assert [g.max_effective_confidence for g in graph.groups] == [0.5, 0.8, 0.5]


def test_a_caption_names_three_members_and_counts_the_rest() -> None:
    extra = [_particle("bh", "b", "h"), _particle("x-h", "x", "h")]
    first = _overview(_neighbourhood(extra), members_listed=2).groups[0]
    assert first.member_count == 4 and first.caption == "C, B, D and 1 more"
    # The members listed are capped apart from the caption.
    assert [m.subject_id for m in first.members] == ["c", "b"]
    assert [m.link_weight for m in first.members] == [1, 2]
    folded = _overview(_neighbourhood(), max_groups=1).groups[1]
    assert (folded.kind, folded.group_count) == ("smaller_groups", 1)
    assert folded.caption == "1 smaller group"


def test_a_part_carries_its_members_classes() -> None:
    inputs = _neighbourhood()
    classed = dict(inputs.subjects_by_id) | {
        "b": Subject(id="b", canonical_name="B", asserted_by="test", subject_class="kind:one"),
        "c": Subject(id="c", canonical_name="C", asserted_by="test", subject_class="kind:one"),
    }
    first = _overview(replace(inputs, subjects_by_id=classed)).groups[0]
    assert (first.classes, first.unclassed) == ({"kind:one": 2}, 1)
    assert [m.subject_class for m in first.members] == ["kind:one", "kind:one", None]


def test_an_opened_part_is_a_subject_render_that_names_its_part() -> None:
    graph = _overview(_neighbourhood(), opened=0)
    assert graph.view == "subjects"
    assert {n.subject_id for n in graph.nodes} == {"x", "b", "c", "d"}
    assert [(g.kind, g.part) for g in graph.groups] == [("group", "c")]
    assert graph.group_links == [] and graph.census.grouped_subjects == 0
    assert graph.disclosures[0] == "showing the group of C, B, D: 3 of 6 neighbours"


def test_an_opened_part_says_when_it_is_no_longer_the_kind_expected() -> None:
    same = _overview(_neighbourhood(), opened=0, expected_kind="group")
    assert not [x for x in same.disclosures if x.startswith("this subject")]
    moved = _overview(_neighbourhood(), opened=0, expected_kind="ungrouped")
    assert "this subject was in the ungrouped part and is now in a group" in moved.disclosures
    rest = _overview(_neighbourhood(), opened=2, expected_kind="smaller_groups")
    assert rest.disclosures[:2] == [
        "showing the ungrouped subjects: 1 of 6 neighbours",
        "this subject was in the smaller groups and is now in the ungrouped part",
    ]


# --- the member list, the caption and the notices ------------------------------


def test_the_part_in_no_group_is_captioned_by_what_ties_it_to_the_anchor() -> None:
    graph = _overview(_neighbourhood())
    assert graph.groups[-1].caption == "linked only to X"
    # Opened, the part keeps the caption, and the sentence in ``disclosures``
    # keeps its words.
    opened = _overview(_neighbourhood(), opened=2)
    assert opened.groups[0].caption == "linked only to X"
    assert opened.disclosures[0] == "showing the ungrouped subjects: 1 of 6 neighbours"


def _unread_overview(**kwargs: Any) -> Any:
    """An overview, or an opened part, of a neighbourhood whose subject c was not read."""
    inputs = _neighbourhood()
    neighbours = [sid for sid in inputs.hop_by_subject if sid != "x"]
    parts = divide_neighbourhood(inputs, neighbours, max_groups=12, unread=["c"])
    opened = kwargs.pop("opened", None)
    if opened is None:
        drawn = replace(
            inputs,
            particles={
                pid: p
                for pid, p in inputs.particles.items()
                if parts.part_of.keys().isdisjoint(p.subject_ids)
            },
            selection=NodeSelection(ranked=("x",), rendered=("x",), link_weight={}),
        )
    else:
        members = set(parts.parts[opened].members)
        drawn = replace(
            inputs,
            hop_by_subject={
                sid: hop
                for sid, hop in inputs.hop_by_subject.items()
                if sid == "x" or sid in members
            },
        )
    plan = plan_graph(drawn, max_nodes=50, max_particles_per_subject=50)
    return finish_graph(
        plan,
        drawn,
        max_nodes=50,
        max_particles_per_subject=50,
        parts=parts,
        opened=opened,
        max_overview_subjects=5,
        **kwargs,
    )


def test_a_part_holding_unread_subjects_keeps_the_plain_caption_and_marks_them() -> None:
    graph = _unread_overview()
    last = graph.groups[-1]
    # c is in the part because its links were not read, so "linked only to the
    # anchor" is not known of every member.
    assert (last.kind, last.caption) == ("ungrouped", "ungrouped subjects")
    opened = _unread_overview(opened=1, all_members=True)
    marks = {m.subject_id: m.unread for m in opened.groups[0].members}
    assert marks == {"b": False, "c": True, "d": False, "g": False}
    # The count of particles shared with the anchor is known for an unread
    # subject: the anchor's own particles are always read.
    assert {m.subject_id: m.link_weight for m in opened.groups[0].members}["c"] == 1


def test_an_opened_part_lists_every_member_only_when_asked() -> None:
    extra = [_particle("bh", "b", "h"), _particle("x-h", "x", "h")]
    listed = _overview(_neighbourhood(extra), opened=0, members_listed=2)
    assert [m.subject_id for m in listed.groups[0].members] == ["c", "b"]
    everyone = _overview(_neighbourhood(extra), opened=0, members_listed=2, all_members=True)
    assert [m.subject_id for m in everyone.groups[0].members] == ["c", "b", "d", "h"]
    assert everyone.groups[0].member_count == 4
    # An overview lists the first few of each part whatever is asked.
    overview = _overview(_neighbourhood(extra), members_listed=2, all_members=True)
    assert [len(g.members) for g in overview.groups] == [2, 2, 1]


def test_the_member_list_is_bounded_and_says_when_it_is_cut() -> None:
    extra = [_particle("bh", "b", "h"), _particle("x-h", "x", "h")]
    cut = _overview(_neighbourhood(extra), opened=0, all_members=True, max_overview_subjects=3)
    assert [m.subject_id for m in cut.groups[0].members] == ["c", "b", "d"]
    bound = [n for n in cut.notices if n.short == "3 of 4 members listed"]
    assert [(n.kind, n.where, n.knob) for n in bound] == [
        ("limit", "view", "graph.max_overview_subjects")
    ]
    whole = _overview(_neighbourhood(extra), opened=0, all_members=True, max_overview_subjects=4)
    assert not [n for n in whole.notices if n.short and "members listed" in n.short]
    # Unasked, nothing is said about a list nobody requested.
    plain = _overview(_neighbourhood(extra), opened=0, max_overview_subjects=3)
    assert not [n for n in plain.notices if n.short and "members listed" in n.short]


def test_a_member_list_at_the_bound_stays_small() -> None:
    """The bound of the member list is the read limit, 2000 by default.
    At the label length and the share of classed subjects measured on the
    owner's store (about 133 bytes an entry), a list at the bound is under the
    0.3 MB the record allows it."""
    import uuid

    from particles.config import get_config
    from particles.core.schema import GraphGroup, GraphGroupMember

    bound = get_config().graph.max_overview_subjects
    group = GraphGroup(
        kind="ungrouped",
        part=str(uuid.UUID(int=0)),
        member_count=bound,
        caption="ungrouped subjects",
        members=[
            GraphGroupMember(
                subject_id=str(uuid.UUID(int=n)),
                label=f"subject number {n:05d}",
                subject_class="artifact:file" if n % 8 == 0 else None,
                link_weight=n % 7,
                unread=n % 2 == 0,
            )
            for n in range(bound)
        ],
    )
    assert bound == 2000
    assert len(group.model_dump_json().encode()) < 300_000


def test_notices_carry_every_disclosure_in_order_with_what_it_is() -> None:
    for graph in (
        _overview(_neighbourhood()),
        _overview(_neighbourhood(), opened=0),
        _overview(_neighbourhood(), opened=0, expected_kind="ungrouped"),
        _unread_overview(),
        _unread_overview(opened=1, all_members=True),
    ):
        assert [n.text for n in graph.notices] == graph.disclosures
        for notice in graph.notices:
            # A scope notice has no short form: a page states it in its header.
            assert (notice.short is None) == (notice.kind == "scope")
            assert notice.short is None or len(notice.short) <= 48
    overview = _overview(_neighbourhood())
    assert [(n.kind, n.where) for n in overview.notices] == [("scope", "view")]
    moved = _overview(_neighbourhood(), opened=0, expected_kind="ungrouped")
    assert [(n.kind, n.short) for n in moved.notices] == [
        ("scope", None),
        ("note", "this subject has moved part"),
    ]
    unread = _unread_overview()
    assert [(n.kind, n.short, n.knob) for n in unread.notices] == [
        ("scope", None, None),
        ("limit", "1 subject past the read limit", "graph.max_overview_subjects"),
    ]


def test_a_cap_on_a_panels_list_is_a_panel_notice_and_a_cut_picture_a_view_notice() -> None:
    inputs = _neighbourhood([_particle(f"own-{n}", "x") for n in range(3)])
    parts = _divide(inputs)
    members = set(parts.parts[0].members)
    drawn = replace(
        inputs,
        hop_by_subject={
            sid: hop for sid, hop in inputs.hop_by_subject.items() if sid == "x" or sid in members
        },
    )
    # Two of the anchor's own claims fit its panel, and two subjects fit the picture.
    plan = plan_graph(drawn, max_nodes=2, max_particles_per_subject=2)
    graph = finish_graph(
        plan, drawn, max_nodes=2, max_particles_per_subject=2, parts=parts, opened=0
    )
    by_knob = {n.knob: n for n in graph.notices if n.knob}
    cut = by_knob["graph.max_nodes"]
    # The short form counts the part's members: the anchor is in neither figure.
    assert (cut.kind, cut.where, cut.short) == ("limit", "view", "1 of 3 subjects drawn")
    assert cut.text.startswith("showing 2 of 4 subjects (graph.max_nodes = 2)")
    panel = by_knob["graph.max_particles_per_subject"]
    assert (panel.kind, panel.where) == ("limit", "panel")
    assert panel.short is not None and panel.short.endswith("not listed in a panel")
    assert [n.text for n in graph.notices] == graph.disclosures


def test_a_render_outside_the_neighbourhood_views_carries_no_scope_notice() -> None:
    graph = _plan_and_finish(
        _inputs([_particle("p", "a", "b")]), max_nodes=50, max_particles_per_subject=50
    )
    assert [n.text for n in graph.notices] == graph.disclosures
    assert not [n for n in graph.notices if n.kind == "scope"]
