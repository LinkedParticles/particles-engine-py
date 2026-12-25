# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Scoped epistemic subgraph assembly.

The one build behind both graph presentation surfaces: the static HTML
``graph`` exporter embeds the resulting :class:`~particles.core.schema.GraphData`
as JSON, and the deferred ``GET /graph`` endpoint will return the same model on
the wire. Scope resolution → store reads → read-time epistemics annotation
(effective confidence, as-of visibility, contested
badges, utility evidence)
→ anti-hairball caps with bounded-view-style
disclosures.

A subject scope runs gather, score, select, gather links, plan, annotate,
assemble: the cut is settled before the store is read for the
particles that join the rendered subjects, and the contested badge, utility and
source are computed for the particles a render shows, never for the whole
scope. Every step between the reads is a pure function (D2).

The anti-hairball invariant is enforced here, not at the surfaces: scope is
mandatory (exactly one of ``subject_id`` / ``query``), and the
``graph.max_nodes`` / ``graph.max_particles_per_subject`` / ``graph.max_hops``
caps bound every render. A capped render carries both a human-readable
disclosure line naming the knob and the machine-readable census — a disclosed
lower bound, never a silent truncation.

Every epistemic quantity annotated here is computed at read time and never
stored (the spine); the build never writes.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config, is_broad_root
from particles.core.group_titles import StoredTitleKey, match_titles
from particles.core.provisional import ProvisionalMark
from particles.core.schema import (
    AsOfNote,
    ContestedBadge,
    GraphCensus,
    GraphData,
    GraphEdge,
    GraphGroup,
    GraphGroupLink,
    GraphGroupMember,
    GraphGroupTitle,
    GraphLink,
    GraphMembersChoice,
    GraphNode,
    GraphNotice,
    GraphNoticeKind,
    GraphNoticeWhere,
    GraphParticleInfo,
    GraphPartKind,
    GraphSupersession,
    GraphViewChoice,
    LinkBand,
    Particle,
    ProvenanceRefType,
    QueryRequest,
    Subject,
)
from particles.core.status import Status
from particles.core.subject_class import ClassOrigin, SubjectClassReading
from particles.corpus.store import get_particle_source_uris
from particles.operations.lineage import successor_particle, successors_of
from particles.operations.query.as_of import (
    AsOfView,
    ensure_utc,
    is_never_believed,
    load_as_of_view,
)
from particles.operations.query.contested import compute_contested_badges
from particles.operations.query.effective_confidence import score_effective_confidence
from particles.operations.query.main import retrieve_ranked
from particles.operations.query.observer_scope import filter_visible
from particles.operations.query.owner_policy import load_owner_policy
from particles.operations.subject_classes import read_subject_classes
from particles.render.markdown import build_subject_naming, exclude_non_asserted
from particles.store.graph_title_store import (
    FIRST_LEVEL,
    SECOND_LEVEL,
    StoredTitle,
    list_titles,
)
from particles.store.particle_store import (
    ParticleRow,
    get_particle,
    get_particles_by_ids,
    get_retired_at,
    is_born_retired,
)
from particles.store.subject_provisional import list_marks
from particles.store.subject_store import (
    find_by_name,
    get_particles_for_subject,
    get_subject,
    list_all_subjects,
    list_particles_joining_subjects,
    search_subjects,
)
from particles.store.utility_store import get_reinforcement_scores

if TYPE_CHECKING:
    from particles.operations.projection.manifest import DocManifest

log = logging.getLogger(__name__)


async def build_graph_data(
    session: AsyncSession,
    *,
    subject_id: str | None = None,
    query: str | None = None,
    inconsistency_id: str | None = None,
    manifest: str | None = None,
    section: str | None = None,
    hops: int = 1,
    history: bool = False,
    as_of: datetime | None = None,
    max_nodes: int | None = None,
    min_particle_confidence: float = 0.0,
    include_non_asserted: bool = False,
    observer_project: str | None = None,
    manifest_root: Path | None = None,
    read_any_manifest: bool = False,
    view: GraphViewChoice = "subjects",
    part: str | None = None,
    part_kind: GraphPartKind | None = None,
    members: GraphMembersChoice = "listed",
    depth: int = 1,
) -> GraphData:
    """Assemble one scoped subgraph.

    ``observer_project`` keeps only the beliefs in view for that
    project observer in the subject, query and projection scopes. The
    inconsistency scope is a drill-down *by id* from a contested badge —
    addressing, not retrieval — and is never filtered.

    Exactly one scope must be given — an unscoped render is a ``ValueError``,
    not a default: ``subject_id`` (neighbourhood), ``query`` (retrieval set),
    ``inconsistency_id`` (a contradiction's evidence), or
    ``manifest`` + ``section`` together (a projection section's selection).
    ``subject_id`` accepts a subject id or an exact
    (case-insensitive) canonical name / alias; ``inconsistency_id`` accepts a
    full particle id or a unique prefix (the badge prose truncates to 8
    chars). The returned ``scope_ref`` is always the resolved anchor address.
    ``hops`` applies to subject scope only and is clamped to
    ``graph.max_hops``. ``history`` additionally includes the retired
    supersession-chain ancestors of in-scope particles (rendered as ghosts;
    they never expand the neighbourhood). ``as_of`` renders the graph as
    believed at T (visibility + decay move to T; trust / utility /
    contested stay current). ``max_nodes`` is clamped to ``graph.max_nodes``.

    ``manifest_root`` confines the projection scope's manifest read: when set,
    ``manifest`` is a relative name under that directory, read as a regular
    file within ``graph.manifest_max_bytes``, and every refusal, an invalid
    manifest included, reads as one fixed ``unknown manifest`` error that
    carries no exception text and no host path. ``GET /graph`` and the
    in-process MCP backend always set it, since their caller names a path on
    the engine host (security review 2026-10-24-2, P1; 2026-10-25, Q11).
    ``read_any_manifest`` reads ``manifest`` as the path it is instead, with
    the loader's own error detail: only ``export graph`` passes it, because
    the operator who runs it names the file. With neither, the projection
    scope reads nothing.

    ``view`` picks between the two shapes of a one-hop subject scope.
    ``"subjects"`` draws the neighbourhood's subjects, cut to the
    node cap. ``"groups"`` returns the overview: the whole neighbourhood divided
    into counted parts, with the anchor the only subject drawn. ``"auto"``
    returns the overview when the neighbourhood holds more subjects than the
    node cap would draw, and the subject render otherwise; on any other scope,
    at two hops, or with ``graph.neighbour_links`` off, it is the subject
    render. ``part`` names a subject of the neighbourhood and renders the
    anchor with the part that holds it, in place of the whole neighbourhood;
    ``part_kind`` is the kind the caller expected, and the render says so when
    the subject now sits in a part of another kind. ``members`` is how many
    members an opened part lists: ``"listed"`` is the first
    ``graph.group_members_listed``, and ``"all"`` is every member up to
    ``graph.max_overview_subjects``, with a notice when that bound cuts the
    list. An overview lists the first few whatever is asked.

    A part of kind ``group`` has the same two views. ``part`` with
    ``view="groups"`` returns the part's own overview: its members divided
    into counted parts as the neighbourhood is, with ``enclosing`` naming the
    part. ``part`` with ``view="auto"`` returns that overview when at least
    ``graph.part_groups_min_crossing_lines`` lines join two different groups
    inside the part, and its subjects otherwise. ``depth=2`` reads ``part`` as
    a subject of a part of a part and renders the second-level part that
    holds it, as its subjects. A part with no groups of its own renders as its
    subjects whatever is asked, with a note.
    """
    cfg = get_config().graph
    if (manifest is None) != (section is None):
        raise ValueError(
            "projection scope needs both selectors: pass manifest (the manifest "
            "path) and section (a section's region or title) together"
        )
    selectors = [s for s in (subject_id, query, inconsistency_id, manifest) if s is not None]
    if len(selectors) != 1:
        raise ValueError(
            "graph scope is mandatory: pass exactly one of subject_id, query, "
            "inconsistency_id, or manifest+section (a whole-store render does "
            "not exist)"
        )
    node_cap = cfg.max_nodes if max_nodes is None else min(max_nodes, cfg.max_nodes)
    hops = min(hops, cfg.max_hops)
    if part_kind is not None and part is None:
        raise ValueError("part_kind says what kind of part was expected: pass part with it")
    if depth not in (1, 2):
        raise ValueError("depth is 1 for a part of the neighbourhood or 2 for a part of that part")
    if depth == 2 and part is None:
        raise ValueError("depth says how far down a part is: pass part with it")
    if depth == 2 and view == "groups":
        raise ValueError(
            "a part of a part opens as its subjects: there is no third level of groups"
        )
    if view == "groups" or part is not None:
        asked = "view=groups" if part is None else "part"
        if subject_id is None:
            raise ValueError(f"{asked} applies to the subject scope only")
        if hops != 1:
            raise ValueError(f"{asked} applies to a subject scope at one hop")
        if not cfg.neighbour_links:
            raise ValueError(
                f"{asked} groups a neighbourhood by the links among its subjects, "
                "which graph.neighbour_links: false turns off"
            )

    view_at = await load_as_of_view(session, as_of) if as_of is not None else None

    scope_type: Literal["subject", "query", "inconsistency", "projection"]
    hit_ids: set[str] = set()
    hit_rank: dict[str, int] = {}
    missing_disputants = 0
    if subject_id is not None:
        scope_type = "subject"
        particles, hop_by_subject, excluded_undatable, anchor_id = await _gather_subject_scope(
            session, subject_id, hops, view_at, include_non_asserted
        )
        # scope_ref is always the RESOLVED anchor id (the model documents it as
        # "the anchor subject id"), even when the caller passed a name — so
        # deep links and re-anchoring stay canonical.
        scope_ref = anchor_id
        scope_desc = f"subject {anchor_id} neighbourhood ({hops} hop{'s' if hops != 1 else ''})"
    elif inconsistency_id is not None:
        scope_type = "inconsistency"
        (
            particles,
            hop_by_subject,
            hit_ids,
            hit_rank,
            excluded_undatable,
            anchor_pid,
            missing_disputants,
        ) = await _gather_inconsistency_scope(
            session, inconsistency_id, view_at, include_non_asserted
        )
        scope_ref = anchor_pid
        scope_desc = f"INCONSISTENCY {anchor_pid[:8]} evidence"
    elif manifest is not None:
        assert section is not None
        scope_type = "projection"
        (
            particles,
            hop_by_subject,
            hit_ids,
            hit_rank,
            excluded_undatable,
            resolved_section,
        ) = await _gather_projection_scope(
            session,
            manifest,
            section,
            view_at,
            include_non_asserted,
            manifest_root,
            read_any_manifest,
        )
        scope_ref = f"{manifest}#{resolved_section}"
        scope_desc = f"projection section {resolved_section!r} selection"
    else:
        assert query is not None
        scope_type = "query"
        scope_ref = query
        scope_desc = f"query retrieval set (top {cfg.query_top_k})"
        (
            particles,
            hop_by_subject,
            hit_ids,
            hit_rank,
            excluded_undatable,
        ) = await _gather_query_scope(session, query, view_at, as_of, include_non_asserted)

    if observer_project is not None and scope_type != "inconsistency":
        observed = await filter_visible(
            session, list(particles.values()), observer_project, as_of=as_of
        )
        particles = {pid: p for pid, p in particles.items() if pid in observed.visible_ids}

    # History: pull the retired supersession-chain ancestors of what's in
    # scope (plus successors of retired in-scope particles), as ghosts.
    ghosts: set[str] = set()
    if history:
        ghosts = await _extend_history(session, particles, view_at)

    # Epistemics annotation — all read-time, never stored.
    # `apply_utility_factor` stays False on purpose: the rule
    # that utility never touches truth/query surfaces holds in the visual
    # channel too, so utility reaches the graph only as node *diameter*. The
    # owner lens inherits that stance exactly — it is applied to the
    # node *selection* key below, never to `eff`, so it can decide which nodes
    # survive `max_nodes` but can never alter a rendered confidence.
    eff = await score_effective_confidence(
        session, list(particles.values()), populate_cache=True, now=as_of
    )

    # cross-exporter contract: the effective-confidence floor applies
    # before any downstream step. Ghosts are epistemic history, not the
    # current surface — the floor applies to them identically.
    dropped_below_threshold = 0
    if min_particle_confidence > 0.0:
        surviving: dict[str, Particle] = {}
        for pid, p in particles.items():
            if eff.get(pid, 0.0) < min_particle_confidence:
                dropped_below_threshold += 1
            else:
                surviving[pid] = p
        particles = surviving
        ghosts &= set(particles)

    subjects_by_id, class_readings = await _subjects_with_classes(session)
    owner_policy = await load_owner_policy(session)

    links_on = scope_type == "subject" and cfg.neighbour_links
    inputs = GraphLayoutInputs(
        scope_type=scope_type,
        scope_ref=scope_ref,
        scope_desc=scope_desc,
        as_of=as_of,
        history=history,
        particles=particles,
        ghosts=frozenset(ghosts),
        hit_ids=frozenset(hit_ids),
        hit_rank=hit_rank,
        hop_by_subject=hop_by_subject,
        eff=eff,
        badges={},
        utility={},
        source_uris={},
        as_of_notes={},
        subjects_by_id=subjects_by_id,
        class_readings=class_readings,
        viewer_subject_ids=owner_policy.viewer_subject_ids,
        min_particle_confidence=min_particle_confidence,
        dropped_below_threshold=dropped_below_threshold,
        excluded_undatable=excluded_undatable,
        missing_disputants=missing_disputants,
        provisional=dict(await list_marks(session)),
        neighbour_links=links_on,
        lineage_successors=await _lineage_successors(session, particles),
    )

    # The overview and an opened part both start from the whole one-hop
    # neighbourhood, grouped with no cut. The reads are here; the
    # division is the pure `divide_neighbourhood`.
    parts: NeighbourhoodParts | None = None
    opened: int | None = None
    # A part's own overview, and a part of a part, are inside a first-level
    # part: the division it belongs to, and its index there.
    outer: NeighbourhoodParts | None = None
    outer_at: int | None = None
    undivided = False
    if links_on and hops == 1 and (view != "subjects" or part is not None):
        everyone = select_subjects(inputs, max_nodes=len(hop_by_subject) + 1).ranked
        if part is not None or view == "groups" or len(everyone) > node_cap:
            # The link read is bounded: the anchor and the neighbours that
            # share the most particles with it, up to the configured number.
            # The rest are counted, ungrouped, and disclosed, so one request
            # on a very large hub reads a bounded neighbourhood.
            read = everyone[: 1 + cfg.max_overview_subjects]
            joining = await _gather_link_particles(
                session,
                read,
                known=particles,
                expanded=frozenset({scope_ref}),
                view=view_at,
                as_of=as_of,
                include_non_asserted=include_non_asserted,
                observer_project=observer_project,
                min_particle_confidence=min_particle_confidence,
            )
            divided = replace(
                inputs,
                particles={**particles, **joining.particles},
                eff={**eff, **joining.eff},
            )
            parts = divide_neighbourhood(
                divided,
                everyone,
                max_groups=cfg.max_groups,
                unread=everyone[len(read) :],
            )
            neighbours = parts.part_of.keys()
            if part is not None:
                first_at = parts.part_of.get(part)
                if first_at is None:
                    raise ValueError(
                        f"part {part!r} names no subject one hop from {scope_ref} in this "
                        "lens: pass the part address an overview of the subject gave"
                    )
                first = parts.parts[first_at]
                as_groups = view == "groups" or (
                    view == "auto"
                    and depth == 1
                    and first.kind == "group"
                    and first.cross_group_links >= cfg.part_groups_min_crossing_lines
                )
                second: NeighbourhoodParts | None = None
                if depth == 2 or as_groups:
                    second = divide_part(divided, parts, first, max_groups=cfg.max_groups)
                if second is not None:
                    outer, outer_at, parts = parts, first_at, second
                    opened = None if depth == 1 else second.part_of[part]
                else:
                    opened = first_at
                    # Asked for a level this part does not have: it renders as
                    # its subjects and says so, so a saved link never becomes
                    # an error because the store has changed.
                    undivided = depth == 2 or view == "groups"
            if opened is None:
                # The overview draws the anchor alone, with the claims that
                # name no neighbour as its cargo; every other particle of the
                # scope is counted on a part.
                inputs = replace(
                    inputs,
                    particles={
                        pid: p
                        for pid, p in particles.items()
                        if neighbours.isdisjoint(p.subject_ids)
                    },
                    selection=NodeSelection(
                        ranked=(scope_ref,), rendered=(scope_ref,), link_weight={}
                    ),
                    dropped_below_threshold=(
                        dropped_below_threshold + joining.dropped_below_threshold
                    ),
                    excluded_undatable=excluded_undatable + joining.excluded_undatable,
                )
            else:
                # The scope narrows to the anchor and the part's members; the
                # rest of the build is the subject render. A claim
                # that names a neighbour outside the part belongs to another
                # part, so it is not the anchor's cargo here: the anchor keeps
                # the claims that name no neighbour, as in the overview, and
                # the ones that name a member.
                in_part = set(parts.parts[opened].members)
                particles = {
                    pid: p
                    for pid, p in particles.items()
                    if neighbours.isdisjoint(p.subject_ids) or not in_part.isdisjoint(p.subject_ids)
                }
                hop_by_subject = {
                    sid: hop
                    for sid, hop in hop_by_subject.items()
                    if sid == scope_ref or sid in in_part
                }
                inputs = replace(inputs, particles=particles, hop_by_subject=hop_by_subject)

    # The cut, then the particles that join what it kept. Only
    # pairs of rendered subjects are joined, so the scope is never widened.
    overview = parts is not None and opened is None
    selection = inputs.selection or select_subjects(inputs, max_nodes=node_cap)
    inputs = replace(inputs, selection=selection)
    if links_on and not overview:
        # The scope gather read every particle of the subjects it expanded:
        # the anchor, and each hop short of the last.
        expanded = frozenset(sid for sid, hop in hop_by_subject.items() if hop < max(hops, 1))
        gathered = await _gather_link_particles(
            session,
            selection.rendered,
            known=particles,
            expanded=expanded,
            view=view_at,
            as_of=as_of,
            include_non_asserted=include_non_asserted,
            observer_project=observer_project,
            min_particle_confidence=min_particle_confidence,
        )
        inputs = replace(
            inputs,
            particles={**particles, **gathered.particles},
            eff={**eff, **gathered.eff},
            link_ids=frozenset(gathered.particles),
            dropped_below_threshold=dropped_below_threshold + gathered.dropped_below_threshold,
            excluded_undatable=excluded_undatable + gathered.excluded_undatable,
        )

    link_cap = cfg.max_particles_per_link if links_on else None
    plan = plan_graph(
        inputs,
        max_nodes=node_cap,
        max_particles_per_subject=cfg.max_particles_per_subject,
        max_particles_per_link=link_cap,
    )
    rendered = plan.rendered_particles

    # The annotations below are computed for the particles the plan renders,
    # never for the whole scope: nothing else shows them, and the contested
    # badge was most of a large render's time when it ran over every scope
    # particle. All read-time, never stored.

    # As-of notes: annotate visible-but-since-retired particles.
    as_of_notes: dict[str, AsOfNote] = {}
    if view_at is not None:
        retired_at_map = await _load_retired_at(session, list(rendered))
        for pid, p in rendered.items():
            if pid in ghosts:
                continue
            evaluation = view_at.evaluate(p, retired_at_map.get(pid))
            if evaluation.visible and evaluation.note is not None:
                as_of_notes[pid] = evaluation.note

    # Contested badges for the current (non-ghost) surface, gated by
    # the §7 kill switch like every other call site — off leaves every node's
    # ``contested`` flag False and every ``GraphParticleInfo.contested`` None,
    # the pre-badge render exactly. The gate was missing here until.
    badges: dict[str, ContestedBadge | None] = {}
    if get_config().contestedness.badge_enabled:
        current = [p for pid, p in rendered.items() if pid not in ghosts]
        badges = dict(
            zip(
                [p.id for p in current],
                await compute_contested_badges(session, current),
                strict=True,
            )
        )

    # Utility evidence: raw reinforcement scores, display-only —
    # node size, never opacity; absent evidence is the neutral 0.0. A press
    # counts once here, never at its rank weight, which grows as λ falls and
    # would draw one press as thousands of uses.
    utility_cfg = get_config().utility
    utility: dict[str, float] = {}
    if utility_cfg.enabled and rendered:
        utility = await get_reinforcement_scores(
            session, list(rendered), utility_cfg.default.half_life_uses_days, explicit_weight=1.0
        )

    source_uris = await get_particle_source_uris(session, list(rendered.values()))

    # Written titles: read, matched and checked against this
    # request's lens. A render never writes one and never calls a model.
    # A title has a level and is matched only against groups of that level:
    # inside a part the enclosing part's title is a first-level
    # one, and the titles of the part's own groups are second-level ones.
    titles: dict[int, GraphGroupTitle] = {}
    titled: dict[int, GraphGroupTitle] = {}
    if parts is not None:

        async def shown(
            divided_parts: NeighbourhoodParts,
            only: int | None,
            level: int,
            neighbourhood: Collection[str] | None = None,
        ) -> dict[int, GraphGroupTitle]:
            return await _shown_titles(
                session,
                scope_ref,
                divided_parts,
                only=only,
                level=level,
                listed_size=cfg.title_members,
                view=view_at,
                as_of=as_of,
                include_non_asserted=include_non_asserted,
                observer_project=observer_project,
                min_particle_confidence=min_particle_confidence,
                neighbourhood=neighbourhood,
            )

        if outer is None:
            titles = titled = await shown(parts, opened, FIRST_LEVEL)
        else:
            titled = await shown(outer, outer_at, FIRST_LEVEL)
            titles = await shown(parts, opened, SECOND_LEVEL, outer.part_of.keys())

    graph = finish_graph(
        plan,
        replace(
            inputs,
            badges=badges,
            utility=utility,
            source_uris=source_uris,
            as_of_notes=as_of_notes,
        ),
        max_nodes=node_cap,
        max_particles_per_subject=cfg.max_particles_per_subject,
        max_particles_per_link=link_cap,
        parts=parts,
        opened=opened,
        # A render that fell back from depth 2 shows a first-level part, and
        # the caller's kind named a part of it: there is nothing to compare.
        expected_kind=None if undivided and depth == 2 else part_kind,
        members_listed=cfg.group_members_listed,
        max_overview_subjects=cfg.max_overview_subjects,
        titles=titles,
        all_members=members == "all",
        outer=outer,
        outer_at=outer_at,
        outer_title=titled.get(outer_at) if outer_at is not None else None,
        undivided=undivided,
    )
    log.info(
        "graph build: %s → %d nodes, %d edges, %d particles",
        scope_desc,
        len(graph.nodes),
        len(graph.edges),
        len(graph.particles),
    )
    return graph


@dataclass(frozen=True)
class NodeSelection:
    """Which subjects one render shows, decided before the link gather.

    The link gather reads the store for the particles that join the rendered
    subjects, so the cut has to be settled first.
    """

    #: Every candidate subject, in cut order.
    ranked: tuple[str, ...]
    #: ``ranked`` under the node cap.
    rendered: tuple[str, ...]
    #: Per subject, the particles that join it to a subject one hop nearer the
    #: anchor. Empty outside a subject scope with links on.
    link_weight: Mapping[str, int]


@dataclass(frozen=True)
class GraphLayoutInputs:
    """Everything :func:`plan_graph` and :func:`finish_graph` read, gathered by
    :func:`build_graph_data`.

    Plain values only: the scope's particles already lens-filtered, observer-
    filtered and floored, and every read-time epistemic annotation already
    computed. Layout performs no I/O (D2).
    """

    scope_type: Literal["subject", "query", "inconsistency", "projection"]
    scope_ref: str
    scope_desc: str
    as_of: datetime | None
    history: bool
    particles: Mapping[str, Particle]
    ghosts: AbstractSet[str]
    #: The scope's foreground set: query hits, inconsistency evidence, or a
    #: projection selection. Empty for subject scope.
    hit_ids: AbstractSet[str]
    hit_rank: Mapping[str, int]
    hop_by_subject: Mapping[str, int]
    eff: Mapping[str, float]
    badges: Mapping[str, ContestedBadge | None]
    utility: Mapping[str, float]
    source_uris: Mapping[str, str]
    as_of_notes: Mapping[str, AsOfNote]
    #: The full subject set; node labels are disambiguated against all of it,
    #: not just the rendered nodes.
    subjects_by_id: Mapping[str, Subject]
    viewer_subject_ids: frozenset[str]
    # Disclosure inputs: counts the gather step already settled.
    min_particle_confidence: float
    dropped_below_threshold: int
    excluded_undatable: int
    missing_disputants: int
    #: The provisional marks of the subjects in scope; a
    #: confirmed Subject is absent.
    provisional: Mapping[str, ProvisionalMark] = field(default_factory=dict)
    #: Each subject's class reading. ``subjects_by_id`` already
    #: carries the effective class; this adds the Wikidata class beside it.
    class_readings: Mapping[str, SubjectClassReading] = field(default_factory=dict)
    #: ``graph.neighbour_links``. It acts on a subject scope only:
    #: the cut ranks by link weight, links carry exact counts, and the
    #: rendered subjects are grouped and listed in ring order. Off, a render
    #: is laid out as it was before that record.
    neighbour_links: bool = False
    #: The particles the link gather added to ``particles``: they join two or
    #: more rendered subjects and are not the scope's own, so the per-link cap
    #: applies to them and only to them.
    link_ids: AbstractSet[str] = frozenset()
    #: The cut, when the build settled it before the link gather; ``None``
    #: makes the layout decide it.
    selection: NodeSelection | None = None
    #: Per retired particle in scope, the claims the lineage lookup says
    #: replaced it: the pointer's and the retiring event's.
    lineage_successors: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphPlan:
    """What a render shows, before the read-time annotation of what it shows.

    The contested badge, utility and source are computed for the particles a
    render shows, never for the whole scope, so the plan comes first and the
    annotation reads ``rendered_particles``.
    """

    selection: NodeSelection
    candidate_subjects: int
    candidate_particles: int
    #: The rendered subjects in the order they are listed on the wire.
    node_order: tuple[str, ...]
    #: Group number per grouped subject; others are absent.
    clusters: Mapping[str, int]
    edges: tuple[GraphEdge, ...]
    links: tuple[GraphLink, ...]
    cargo: Mapping[str, list[str]]
    cargo_truncated: Mapping[str, int]
    rendered_particles: Mapping[str, Particle]
    #: Max effective confidence over a subject's non-ghost particles.
    support: Mapping[str, float]
    unanchored_foreground: int
    link_particles_omitted: int


def _links_on(inputs: GraphLayoutInputs) -> bool:
    return inputs.neighbour_links and inputs.scope_type == "subject"


def select_subjects(inputs: GraphLayoutInputs, *, max_nodes: int) -> NodeSelection:
    """Rank the scope's subjects and cut them to ``max_nodes``.

    Pure. Subject scope ranks by hop distance, then viewer adjacency,
    then link weight, then support; query scope by retrieval rank, then
    support. Link weight is the number of particles that join a subject to a
    subject one hop nearer the anchor, and it ranks ahead of support only with
    ``neighbour_links`` on: a subject tied to the anchor by many
    particles outranks one tied to it by a single confident one.
    """
    particles = inputs.particles
    ghosts = inputs.ghosts
    hit_rank = inputs.hit_rank
    hop_by_subject = inputs.hop_by_subject
    eff = inputs.eff
    links_on = _links_on(inputs)

    support: dict[str, float] = {}
    best_hit: dict[str, int] = {}
    link_weight: dict[str, int] = {}
    link_support: dict[str, float] = {}
    for pid, p in particles.items():
        subject_ids = set(p.subject_ids)
        rank = hit_rank.get(pid)
        if rank is not None:
            for sid in subject_ids:
                if rank < best_hit.get(sid, len(hit_rank)):
                    best_hit[sid] = rank
        if pid in ghosts:
            continue
        score = eff.get(pid, 0.0)
        for sid in subject_ids:
            if score > support.get(sid, 0.0):
                support[sid] = score
        if not links_on:
            continue
        hops = {sid: hop_by_subject[sid] for sid in subject_ids if sid in hop_by_subject}
        for sid, hop in hops.items():
            if hop > 0 and any(other == hop - 1 for t, other in hops.items() if t != sid):
                link_weight[sid] = link_weight.get(sid, 0) + 1
                if score > link_support.get(sid, 0.0):
                    link_support[sid] = score

    candidate_subject_ids = {
        sid for p in particles.values() for sid in p.subject_ids if sid in hop_by_subject
    }
    if inputs.scope_type == "subject":
        # The RESOLVED anchor, never the caller's argument: `subject_id` may be
        # a canonical name or alias, and adding that raw token here minted a
        # second, empty node labelled with the name alongside the real subject.
        candidate_subject_ids.add(inputs.scope_ref)  # the anchor always renders

    # on the graph: this surface's unit is a Subject, not a belief, so
    # the viewer is not a promoted claim here — the viewer *is a node*, and what
    # the lens does is keep their neighbourhood alive through the max_nodes cut.
    # A subject is viewer-adjacent if it is the viewer or shares an **in-scope**
    # particle with them. In-scope only, deliberately: the lens re-orders what
    # the traversal already loaded and never widens the scope, which the spec
    # makes mandatory and explicit. So at the hop boundary — where nodes render
    # without their own cargo fetch — adjacency degrades to "is the viewer",
    # which is the correct conservative answer rather than a missing one. Inert
    # (a constant key element, so the order is byte-identical) when no viewer
    # resolves.
    viewer_adjacent: set[str] = set()
    if inputs.viewer_subject_ids:
        viewer_adjacent |= inputs.viewer_subject_ids & candidate_subject_ids
        for p in particles.values():
            if not inputs.viewer_subject_ids.isdisjoint(p.subject_ids):
                viewer_adjacent.update(p.subject_ids)
        viewer_adjacent &= candidate_subject_ids

    # Node ranking for the max_nodes cap (§2/§3): subject scope ranks
    # by hop distance then link weight then support; query scope by retrieval
    # rank then support. Viewer-adjacency sits directly under hop
    # distance — scope structure still wins, but within a hop level the
    # viewer's neighbourhood survives truncation ahead of an unrelated subject.
    # Promotion-only, like every other owner-lens term.
    def _key(sid: str) -> tuple[int, int, int, int, float, str]:
        return (
            hop_by_subject.get(sid, 0),
            0 if sid in viewer_adjacent else 1,
            best_hit.get(sid, len(hit_rank)),
            -link_weight.get(sid, 0),
            -(link_support.get(sid, support.get(sid, 0.0)) if links_on else support.get(sid, 0.0)),
            sid,
        )

    ranked = tuple(sorted(candidate_subject_ids, key=_key))
    return NodeSelection(ranked=ranked, rendered=ranked[:max_nodes], link_weight=link_weight)


def group_subjects(
    subject_ids: Collection[str], weights: Mapping[tuple[str, str], int]
) -> dict[str, int]:
    """Group subjects by the particles they share.

    Greedy modularity agglomeration: each subject starts alone, and the two
    groups whose merger raises the modularity of the grouping most are merged,
    until no merger raises it. ``weights`` maps an ordered pair of subject ids
    to the number of particles that join them. The result depends on the
    weights alone: there is no order of visiting, the gain is compared in
    integers, and a tie goes to the pair of groups with the smallest member
    ids.

    Returns the group number of every subject in a group of two or more.
    Groups are numbered from 0 by size, largest first, then by smallest
    member id.
    """
    members: dict[str, list[str]] = {sid: [sid] for sid in sorted(subject_ids)}
    degree: dict[str, int] = dict.fromkeys(members, 0)
    between: dict[str, dict[str, int]] = {sid: {} for sid in members}
    total = 0
    for (a, b), weight in weights.items():
        if weight <= 0 or a == b or a not in members or b not in members:
            continue
        between[a][b] = between[a].get(b, 0) + weight
        between[b][a] = between[b].get(a, 0) + weight
        degree[a] += weight
        degree[b] += weight
        total += 2 * weight
    # A group is keyed by its smallest member id, so a key order is a member
    # order. Merging i and j changes modularity by
    # 2 * (w_ij * total - degree_i * degree_j) / total**2: the integer in the
    # brackets decides the sign and the ranking.
    while total:
        best: tuple[int, str, str] | None = None
        for i in sorted(between):
            for j, weight in between[i].items():
                if i >= j:
                    continue
                gain = weight * total - degree[i] * degree[j]
                if gain <= 0:
                    continue
                if best is None or gain > best[0] or (gain == best[0] and (i, j) < best[1:]):
                    best = (gain, i, j)
        if best is None:
            break
        _, keep, gone = best
        for other, weight in between.pop(gone).items():
            del between[other][gone]
            if other == keep:
                continue
            between[keep][other] = between[keep].get(other, 0) + weight
            between[other][keep] = between[keep][other]
        degree[keep] += degree.pop(gone)
        members[keep].extend(members.pop(gone))
    groups = sorted(
        (group for group in members.values() if len(group) > 1),
        key=lambda group: (-len(group), min(group)),
    )
    return {sid: number for number, group in enumerate(groups) for sid in group}


def _count(n: int, noun: str) -> str:
    """``n`` and its noun, plural unless one: the short form of a notice."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


#: How a caller names a part of each kind it expected and no longer got.
_PART_PHRASE: dict[str, str] = {
    "group": "a group",
    "smaller_groups": "the smaller groups",
    "ungrouped": "the ungrouped part",
}


@dataclass(frozen=True)
class NeighbourhoodPart:
    """One part of a subject's one-hop neighbourhood."""

    kind: GraphPartKind
    #: The group's number; ``None`` for the other two kinds.
    number: int | None
    #: Every member, most linked among the neighbours first, then by particles
    #: shared with the anchor, then by id. The first is the part's address.
    members: tuple[str, ...]
    #: How many groups the part holds: 1 for a group, 0 for the ungrouped.
    group_count: int
    #: Particles in the lens that name the anchor and at least one member.
    particle_count: int
    #: The highest effective confidence among those particles.
    max_effective_confidence: float
    #: Pairs of members that share a particle: the lines among them.
    member_links: int = 0
    #: Those of them that join two different groups among the members, the
    #: members grouped once more by :func:`group_subjects`.
    cross_group_links: int = 0


@dataclass(frozen=True)
class NeighbourhoodParts:
    """A whole neighbourhood divided into parts."""

    #: Groups first in number order, then the smaller groups, then the
    #: ungrouped subjects. A part with no subject is absent.
    parts: tuple[NeighbourhoodPart, ...]
    #: Per neighbour, the index of its part in ``parts``.
    part_of: Mapping[str, int]
    #: ``(i, j, count)`` with ``i < j``: the particles in the lens that name a
    #: member of part ``i`` and a member of part ``j``.
    links: tuple[tuple[int, int, int], ...]
    #: Per neighbour, the particles in the lens it shares with the anchor.
    anchor_weight: Mapping[str, int]
    #: The particles the division read: the anchor's and the ones that join
    #: its neighbours.
    particle_total: int
    #: Neighbours whose links to other neighbours were not read, because the
    #: neighbourhood is larger than ``graph.max_overview_subjects``. They are
    #: counted in the ungrouped part.
    unread: int = 0
    #: Those neighbours. A member list marks each one.
    unread_ids: frozenset[str] = frozenset()
    #: The member lists of the groups folded into the "smaller groups" part,
    #: each most linked first. A stored title is matched against these too
    #: before it is dropped as belonging to no group.
    folded_groups: tuple[tuple[str, ...], ...] = ()


def divide_neighbourhood(
    inputs: GraphLayoutInputs,
    neighbours: Collection[str],
    *,
    max_groups: int,
    unread: Collection[str] = (),
) -> NeighbourhoodParts:
    """Divide the anchor's whole one-hop neighbourhood into parts (§3).

    Pure. ``inputs.particles`` holds the anchor's particles and every particle
    that joins two or more of ``neighbours``, already through the lens. The
    subjects are grouped by :func:`group_subjects` on the links among them, as
    a subject render groups the subjects it draws, with no cut:
    the ``max_groups`` largest groups are parts of their own, every further
    group falls in one "smaller groups" part, and the subjects in no group in
    one "ungrouped" part. A read-time arrangement: it is never stored and
    feeds no rank, no confidence and no cut.

    ``unread`` names the neighbours whose links to other neighbours the caller
    did not read, the ones past ``graph.max_overview_subjects``. They join no
    group, whatever a particle in hand says, and are counted with the
    ungrouped subjects, so every neighbour still falls in exactly one part.
    """
    anchor = inputs.scope_ref
    eff = inputs.eff
    wanted = set(neighbours)
    wanted.discard(anchor)
    skipped = set(unread) & wanted
    linkable = wanted - skipped

    current: list[tuple[bool, float, list[str]]] = []
    weights: dict[tuple[str, str], int] = defaultdict(int)
    anchor_weight: dict[str, int] = defaultdict(int)
    for pid in sorted(inputs.particles):
        if pid in inputs.ghosts:
            continue  # history, never a link
        subject_ids = set(inputs.particles[pid].subject_ids)
        named = sorted(subject_ids & wanted)
        if not named:
            continue
        of_anchor = anchor in subject_ids
        current.append((of_anchor, eff.get(pid, 0.0), named))
        if of_anchor:
            for sid in named:
                anchor_weight[sid] += 1
        for pair in combinations([sid for sid in named if sid in linkable], 2):
            weights[pair] += 1

    groups = group_subjects(linkable, weights)
    degree: dict[str, int] = defaultdict(int)
    for (a, b), count in weights.items():
        degree[a] += count
        degree[b] += count

    def ordered(members: Collection[str]) -> tuple[str, ...]:
        return tuple(sorted(members, key=lambda sid: (-degree[sid], -anchor_weight[sid], sid)))

    by_number: dict[int, list[str]] = defaultdict(list)
    for sid, number in groups.items():
        by_number[number].append(sid)
    shaped: list[tuple[GraphPartKind, int | None, tuple[str, ...], int]] = [
        ("group", number, ordered(by_number[number]), 1)
        for number in sorted(by_number)
        if number < max_groups
    ]
    smaller = [number for number in sorted(by_number) if number >= max_groups]
    if smaller:
        folded = [sid for number in smaller for sid in by_number[number]]
        shaped.append(("smaller_groups", None, ordered(folded), len(smaller)))
    ungrouped = wanted - set(groups)
    if ungrouped:
        shaped.append(("ungrouped", None, ordered(ungrouped), 0))

    part_of = {sid: index for index, (_, _, members, _) in enumerate(shaped) for sid in members}
    on_part = [0] * len(shaped)
    best = [0.0] * len(shaped)
    between: dict[tuple[int, int], int] = defaultdict(int)
    for of_anchor, score, named in current:
        touched = sorted({part_of[sid] for sid in named})
        if of_anchor:
            for index in touched:
                on_part[index] += 1
                best[index] = max(best[index], score)
        for crossing in combinations(touched, 2):
            between[crossing] += 1

    # The lines among each part's own members, and how many of them cross
    # between the groups those members fall into when grouped once more.
    # The same grouping an opened part carries in its picture.
    inside: list[dict[tuple[str, str], int]] = [{} for _ in shaped]
    for pair, count in weights.items():
        if part_of[pair[0]] == part_of[pair[1]]:
            inside[part_of[pair[0]]][pair] = count
    crossing_lines = [0] * len(shaped)
    for index, lines in enumerate(inside):
        if not lines:
            continue
        deeper = group_subjects(shaped[index][2], lines)
        crossing_lines[index] = sum(
            1 for a, b in lines if deeper.get(a, f"s:{a}") != deeper.get(b, f"s:{b}")
        )

    return NeighbourhoodParts(
        parts=tuple(
            NeighbourhoodPart(
                kind=kind,
                number=number,
                members=members,
                group_count=group_count,
                particle_count=on_part[index],
                max_effective_confidence=best[index],
                member_links=len(inside[index]),
                cross_group_links=crossing_lines[index],
            )
            for index, (kind, number, members, group_count) in enumerate(shaped)
        ),
        part_of=part_of,
        links=tuple((i, j, count) for (i, j), count in sorted(between.items())),
        anchor_weight=dict(anchor_weight),
        particle_total=len(inputs.particles),
        unread=len(skipped),
        unread_ids=frozenset(skipped),
        folded_groups=tuple(ordered(by_number[number]) for number in smaller),
    )


def divide_part(
    inputs: GraphLayoutInputs,
    parts: NeighbourhoodParts,
    part: NeighbourhoodPart,
    *,
    max_groups: int,
) -> NeighbourhoodParts | None:
    """One group part's members divided as the neighbourhood was.

    Pure. ``inputs`` and ``parts`` are the neighbourhood's own division. The
    part's members are grouped once more on the links already read, with no
    further read and no cut. ``None`` when the part is not a group or does not
    divide into two parts or more: it then has no groups of its own to open.
    A render and the writer of second-level titles both divide a part through
    this one function, so a title is written for the groups a reader is shown.
    """
    if part.kind != "group":
        return None
    neighbours = parts.part_of.keys()
    held = set(part.members)
    second = divide_neighbourhood(
        replace(
            inputs,
            particles={
                pid: p
                for pid, p in inputs.particles.items()
                if neighbours.isdisjoint(p.subject_ids) or not held.isdisjoint(p.subject_ids)
            },
        ),
        part.members,
        max_groups=max_groups,
    )
    return second if len(second.parts) >= 2 else None


def _part_caption(
    part: NeighbourhoodPart,
    name: Mapping[str, str],
    *,
    anchor_name: str | None = None,
    unread: int = 0,
) -> str:
    """What a part is called: a caption, never a belief.

    ``name`` is each subject's plain canonical name. A caption names a part,
    not a subject, so it leaves out the disambiguating suffix a node label
    carries, which the part's member list keeps.

    The subjects in no group share particles with the anchor and with no
    other neighbour, and the caption says so when the anchor's name is given.
    With ``unread`` subjects among them, whose links were not
    read, that is not known of every member, and the caption stays "ungrouped
    subjects".
    """
    if part.kind == "smaller_groups":
        return f"{part.group_count} smaller group{'s' if part.group_count != 1 else ''}"
    if part.kind == "ungrouped":
        if anchor_name is not None and not unread:
            return f"linked only to {anchor_name}"
        return "ungrouped subjects"
    named = ", ".join(name[sid] for sid in part.members[:3])
    rest = len(part.members) - 3
    return f"{named} and {rest} more" if rest > 0 else named


def _part_model(
    part: NeighbourhoodPart,
    parts: NeighbourhoodParts,
    subjects_by_id: Mapping[str, Subject],
    label: Mapping[str, str],
    name: Mapping[str, str],
    *,
    members_listed: int,
    title: GraphGroupTitle | None = None,
    anchor_name: str | None = None,
    class_readings: Mapping[str, SubjectClassReading] | None = None,
) -> GraphGroup:
    """The wire form of one part, with its written title if any.

    ``members_listed`` is how many of its members the part names, most
    linked first. ``anchor_name`` is the anchor's plain name, for the caption
    of the subjects in no group.
    """
    readings = class_readings or {}
    classes: dict[str, int] = defaultdict(int)
    unclassed = 0
    wikidata_scored = 0
    for sid in part.members:
        subject = subjects_by_id.get(sid)
        if subject is None or subject.subject_class is None:
            unclassed += 1
        else:
            classes[subject.subject_class] += 1
            reading = readings.get(sid)
            if (
                reading is not None
                and reading.origin == ClassOrigin.WIKIDATA
                and reading.link_band == LinkBand.SCORED
            ):
                wikidata_scored += 1
    return GraphGroup(
        kind=part.kind,
        part=part.members[0],
        number=part.number,
        member_count=len(part.members),
        group_count=part.group_count,
        caption=_part_caption(part, name, anchor_name=anchor_name, unread=parts.unread),
        title=title,
        members=[
            GraphGroupMember(
                subject_id=sid,
                label=label[sid],
                subject_class=(
                    subjects_by_id[sid].subject_class if sid in subjects_by_id else None
                ),
                wikidata_class=(readings[sid].wikidata if sid in readings else None),
                link_weight=parts.anchor_weight.get(sid, 0),
                unread=sid in parts.unread_ids,
            )
            for sid in part.members[:members_listed]
        ],
        particle_count=part.particle_count,
        max_effective_confidence=part.max_effective_confidence,
        classes=dict(sorted(classes.items())),
        unclassed=unclassed,
        wikidata_scored=wikidata_scored,
        member_links=part.member_links,
        cross_group_links=part.cross_group_links,
    )


def plan_graph(
    inputs: GraphLayoutInputs,
    *,
    max_nodes: int,
    max_particles_per_subject: int,
    max_particles_per_link: int | None = None,
) -> GraphPlan:
    """Decide what one gathered scope shows.

    Pure: the ``max_nodes`` cut, edge-versus-cargo assignment, the per-link cap
    on the particles the link gather added, the per-subject cargo cap with
    foreground priority, the exact particle count of each rendered pair, the
    groups, and the order the subjects are listed in. ``max_nodes`` is the
    already-clamped node cap. Nothing here reads a read-time annotation other
    than effective confidence, so the costlier ones are computed afterwards,
    for ``rendered_particles`` only.
    """
    particles = inputs.particles
    ghosts = inputs.ghosts
    hit_ids = inputs.hit_ids
    eff = inputs.eff
    link_ids = inputs.link_ids
    links_on = _links_on(inputs)

    selection = inputs.selection or select_subjects(inputs, max_nodes=max_nodes)
    rendered_subject_ids = selection.rendered
    rendered_set = set(rendered_subject_ids)

    support: dict[str, float] = {}
    for pid, p in particles.items():
        if pid in ghosts:
            continue
        score = eff.get(pid, 0.0)
        for sid in set(p.subject_ids):
            if score > support.get(sid, 0.0):
                support[sid] = score

    # A particle renders as an edge iff ≥2 of its subjects survived the cap
    # (a 3+-subject particle renders as a pairwise clique sharing one id);
    # with exactly 1 it renders as that node's cargo; with 0 it drops. A
    # particle the link gather added is an edge or nothing: a boundary subject
    # carries no cargo.
    pairs_of: dict[str, list[tuple[str, str]]] = {}
    cargo_by_subject: dict[str, list[str]] = defaultdict(list)
    rendered_particles: dict[str, Particle] = {}
    unanchored_foreground = 0
    for pid in sorted(particles):
        p = particles[pid]
        in_scope = sorted(set(p.subject_ids) & rendered_set)
        if not in_scope:
            # A FOREGROUND particle (query hit, inconsistency evidence,
            # projection selection) with no rendered subject still reaches the
            # payload — real stores hold pre-subject-binding records (e.g. an
            # old INCONSISTENCY whose disputants resolved no subjects), and
            # dropping the very particles the scope exists to show would be a
            # silent lie. No subject node carries them, so they render in the
            # detail panel (the web conflict view also draws them as belief
            # nodes), and the gap is disclosed below. Incidental cargo still drops.
            if pid in hit_ids:
                rendered_particles[pid] = p
                unanchored_foreground += 1
            continue
        if len(in_scope) >= 2:
            rendered_particles[pid] = p
            pairs_of[pid] = list(combinations(in_scope, 2))
        elif pid not in link_ids:
            rendered_particles[pid] = p
            cargo_by_subject[in_scope[0]].append(pid)

    # The per-link cap. The scope's own particles always render;
    # of the particles the link gather added, a pair keeps its best-supported
    # few, and one that no pair keeps is left out. A kept particle draws every
    # segment it has, so a pair can show a little more than the cap.
    link_particles_omitted = 0
    if link_ids and max_particles_per_link is not None:
        added_on: dict[tuple[str, str], list[str]] = defaultdict(list)
        for pid, pairs in pairs_of.items():
            if pid in link_ids:
                for pair in pairs:
                    added_on[pair].append(pid)
        kept: set[str] = set()
        for pids in added_on.values():
            pids.sort(key=lambda pid: (-eff.get(pid, 0.0), pid))
            kept.update(pids[:max_particles_per_link])
        for pid in [pid for pid in pairs_of if pid in link_ids and pid not in kept]:
            del pairs_of[pid]
            del rendered_particles[pid]
            link_particles_omitted += 1

    edges = tuple(
        sorted(
            (
                GraphEdge(particle_id=pid, source=a, target=b)
                for pid, pairs in pairs_of.items()
                for a, b in pairs
            ),
            key=lambda e: (e.source, e.target, e.particle_id),
        )
    )

    # Exact counts per rendered pair, and the groups they imply (
    # §3). A count holds every current particle in the lens that names both
    # subjects, rendered or left out by the cap; ghosts are history, not links.
    links: tuple[GraphLink, ...] = ()
    clusters: dict[str, int] = {}
    if links_on:
        in_lens: dict[tuple[str, str], int] = defaultdict(int)
        shown: dict[tuple[str, str], int] = defaultdict(int)
        for pid, p in particles.items():
            if pid in ghosts:
                continue
            for pair in combinations(sorted(set(p.subject_ids) & rendered_set), 2):
                in_lens[pair] += 1
                if pid in pairs_of:
                    shown[pair] += 1
        links = tuple(
            GraphLink(source=a, target=b, particle_count=count, truncated=count - shown[(a, b)])
            for (a, b), count in sorted(in_lens.items())
        )
        anchor = inputs.scope_ref
        clusters = group_subjects(
            [sid for sid in rendered_subject_ids if sid != anchor],
            {pair: count for pair, count in in_lens.items() if anchor not in pair},
        )

    # Per-subject cargo cap (descending effective confidence, id tiebreak).
    # The scope's foreground set (query hits, inconsistency evidence,
    # projection selection) sorts ahead of incidental cargo so the cap can
    # never truncate the very particles the scope exists to show.
    cargo_truncated_by_subject: dict[str, int] = {}
    for sid in list(cargo_by_subject):
        pids = cargo_by_subject[sid]
        pids.sort(key=lambda pid: (0 if pid in hit_ids else 1, -eff.get(pid, 0.0), pid))
        if len(pids) > max_particles_per_subject:
            overflow = pids[max_particles_per_subject:]
            cargo_by_subject[sid] = pids[:max_particles_per_subject]
            cargo_truncated_by_subject[sid] = len(overflow)
            for pid in overflow:
                if pid not in pairs_of:
                    rendered_particles.pop(pid, None)

    # The order on the wire is the ring order: the anchor, then
    # each hop's groups in number order, each by link weight, then the hop's
    # ungrouped subjects. Both renderers place a hop's subjects in list order.
    node_order = rendered_subject_ids
    if links_on:
        hop_by_subject = inputs.hop_by_subject
        ungrouped = len(clusters)
        node_order = tuple(
            sorted(
                rendered_subject_ids,
                key=lambda sid: (
                    hop_by_subject.get(sid, 0),
                    clusters.get(sid, ungrouped),
                    -selection.link_weight.get(sid, 0),
                    sid,
                ),
            )
        )

    return GraphPlan(
        selection=selection,
        candidate_subjects=len(selection.ranked),
        candidate_particles=len(particles),
        node_order=node_order,
        clusters=clusters,
        edges=edges,
        links=links,
        cargo=dict(cargo_by_subject),
        cargo_truncated=cargo_truncated_by_subject,
        rendered_particles=dict(sorted(rendered_particles.items())),
        support=support,
        unanchored_foreground=unanchored_foreground,
        link_particles_omitted=link_particles_omitted,
    )


def finish_graph(
    plan: GraphPlan,
    inputs: GraphLayoutInputs,
    *,
    max_nodes: int,
    max_particles_per_subject: int,
    max_particles_per_link: int | None = None,
    parts: NeighbourhoodParts | None = None,
    opened: int | None = None,
    expected_kind: GraphPartKind | None = None,
    members_listed: int = 5,
    max_overview_subjects: int | None = None,
    titles: Mapping[int, GraphGroupTitle] | None = None,
    all_members: bool = False,
    outer: NeighbourhoodParts | None = None,
    outer_at: int | None = None,
    outer_title: GraphGroupTitle | None = None,
    undivided: bool = False,
) -> GraphData:
    """Assemble the :class:`GraphData` of a plan and its annotations.

    Pure. ``inputs`` carries the read-time annotations of the plan's rendered
    particles: the contested badges, utility, sources and as-of notes.

    ``parts`` is the neighbourhood divided by :func:`divide_neighbourhood`.
    With ``opened`` unset the result is the overview: the plan
    draws the anchor alone and every part is listed with its counts. With
    ``opened`` set the plan is the subject render of that one part, which the
    result names; ``expected_kind`` is the kind its caller expected.

    ``titles`` holds, per index into ``parts.parts``, the written title the
    reader may be shown for that group. The caller has matched
    them to the groups and checked them against the reader's lens.

    ``all_members`` lists every member of an opened part, up to
    ``max_overview_subjects``, where the default is the first
    ``members_listed``. An overview lists the first few either
    way.

    ``outer`` and ``outer_at`` name the part of the neighbourhood that
    ``parts`` divides: ``parts`` is then that part's own
    members divided, the result carries the part as ``enclosing`` with
    ``outer_title``, and the notices name it. ``undivided`` says the caller
    asked for a level the part does not have and got its subjects.

    Every disclosure sentence is classified where it is composed, so
    ``notices`` and ``disclosures`` carry the same sentences in the same
    order.
    """
    ghosts = inputs.ghosts
    hit_ids = inputs.hit_ids
    eff = inputs.eff
    badges = inputs.badges
    utility = inputs.utility
    subjects_by_id = inputs.subjects_by_id
    hop_by_subject = inputs.hop_by_subject
    rendered_particles = plan.rendered_particles

    # disambiguated node labels, computed on the FULL subject set.
    naming = build_subject_naming(subjects_by_id.values())

    utility_by_subject: dict[str, float] = defaultdict(float)
    contested_subjects: set[str] = set()
    for pid, p in rendered_particles.items():
        score = utility.get(pid, 0.0)
        badged = badges.get(pid) is not None
        for sid in set(p.subject_ids):
            utility_by_subject[sid] += score
            if badged:
                contested_subjects.add(sid)

    # In an overview the plan holds the anchor's claims that name no
    # neighbour, and the rest are counted on the parts with their own best
    # confidence. The anchor's aggregate covers both.
    support = dict(plan.support)
    if parts is not None and opened is None:
        support[inputs.scope_ref] = max(
            [
                support.get(inputs.scope_ref, 0.0),
                *(part.max_effective_confidence for part in parts.parts),
            ]
        )

    nodes = [
        GraphNode(
            subject_id=sid,
            # A provisional Subject's node carries its mark.
            provisional=inputs.provisional.get(sid),
            label=(naming.display_name(subjects_by_id[sid]) if sid in subjects_by_id else sid),
            subject_class=(subjects_by_id[sid].subject_class if sid in subjects_by_id else None),
            wikidata_class=(
                inputs.class_readings[sid].wikidata if sid in inputs.class_readings else None
            ),
            hop=hop_by_subject.get(sid, 0),
            max_effective_confidence=support.get(sid, 0.0),
            utility_score=utility_by_subject.get(sid, 0.0),
            contested=sid in contested_subjects,
            cargo=plan.cargo.get(sid, []),
            cargo_truncated=plan.cargo_truncated.get(sid, 0),
            cluster=plan.clusters.get(sid),
        )
        for sid in plan.node_order
    ]

    # The pointer's crossings in render order, then the ones only the lineage
    # lookup names, each pair once.
    crossings: dict[tuple[str, str], None] = {}
    for pid, p in rendered_particles.items():
        if p.supersedes is not None and p.supersedes in rendered_particles:
            crossings[(p.supersedes, pid)] = None
    for pid in rendered_particles:
        for successor in inputs.lineage_successors.get(pid, ()):
            if successor in rendered_particles:
                crossings.setdefault((pid, successor), None)
    supersessions = [
        GraphSupersession(predecessor_id=pred, successor_id=succ) for pred, succ in crossings
    ]

    infos = {
        pid: GraphParticleInfo(
            id=pid,
            content=p.content,
            status=p.status,
            status_reason=p.status_reason,
            confidence=p.confidence.value,
            effective_confidence=eff.get(pid, 0.0),
            subject_ids=sorted(p.subject_ids),
            asserted_at=p.asserted_at,
            valid_until=p.valid_until,
            supersedes=p.supersedes,
            contested=badges.get(pid),
            utility_score=utility.get(pid, 0.0),
            source_uri=inputs.source_uris.get(pid),
            retrieval_hit=pid in hit_ids,
            ghost=pid in ghosts,
            as_of_note=inputs.as_of_notes.get(pid),
        )
        for pid, p in rendered_particles.items()
    }

    # The parts of the neighbourhood: all of them in an
    # overview, the opened one in a subject render of a part.
    overview = parts is not None and opened is None
    groups: list[GraphGroup] = []
    group_links: list[GraphGroupLink] = []
    disclosures: list[str] = []
    notices: list[GraphNotice] = []

    def say(
        kind: GraphNoticeKind,
        text: str,
        short: str | None = None,
        *,
        where: GraphNoticeWhere = "view",
        knob: str | None = None,
    ) -> None:
        disclosures.append(text)
        notices.append(GraphNotice(kind=kind, where=where, text=text, short=short, knob=knob))

    neighbours = 0
    enclosing: GraphGroup | None = None
    if parts is not None:
        neighbours = len(parts.part_of)
        label = {
            sid: (naming.display_name(subjects_by_id[sid]) if sid in subjects_by_id else sid)
            for sid in parts.part_of
        }
        name = {
            sid: (subjects_by_id[sid].canonical_name if sid in subjects_by_id else sid)
            for sid in parts.part_of
        }
        anchor = subjects_by_id.get(inputs.scope_ref)
        shown_at = range(len(parts.parts)) if opened is None else (opened,)
        held = titles or {}
        # An opened part lists every member when asked, up to the read limit;
        # an overview lists the first few of each part.
        listed = members_listed
        if opened is not None and all_members:
            listed = len(parts.parts[opened].members)
            if max_overview_subjects is not None:
                listed = min(listed, max_overview_subjects)
        # Inside a part a member in no group still links to other members of
        # the part, so the caption never says "linked only to" the anchor.
        anchor_name = anchor.canonical_name if anchor is not None and outer is None else None
        groups = [
            _part_model(
                parts.parts[index],
                parts,
                subjects_by_id,
                label,
                name,
                members_listed=listed,
                title=held.get(index),
                anchor_name=anchor_name,
                class_readings=inputs.class_readings,
            )
            for index in shown_at
        ]
        inside_of = ""
        if outer is not None and outer_at is not None:
            enclosing = _part_model(
                outer.parts[outer_at],
                outer,
                subjects_by_id,
                label,
                name,
                members_listed=members_listed,
                title=outer_title,
                class_readings=inputs.class_readings,
            )
            inside_of = (
                f"the group of {', '.join(name[s] for s in outer.parts[outer_at].members[:3])}"
            )
        written = [g.title for g in (*groups, enclosing) if g is not None and g.title is not None]
        writers = sorted({title.written_by for title in written})
        if writers:
            titled = len(written)
            say(
                "note",
                f"{titled} group title(s) were written by {', '.join(writers)} from the "
                f"store's claims. A title is a caption the engine composed, not a belief "
                f"the store holds",
                f"{_count(titled, 'title')} written by a model",
            )
        if opened is None:
            group_links = [
                GraphGroupLink(source=groups[i].part, target=groups[j].part, particle_count=count)
                for i, j, count in parts.links
            ]
            if neighbours:
                whose = f"of {inside_of}" if inside_of else "one hop from the anchor"
                say(
                    "scope",
                    f"{neighbours} subject(s) {whose} are counted in "
                    f"{len(groups)} part(s) and not drawn: open a part to see its subjects",
                )
            # A part's overview exists for a group only, so a caller who
            # expected another kind is told the subject has moved.
            if inside_of and expected_kind is not None and expected_kind != "group":
                say(
                    "note",
                    f"this subject was in {_PART_PHRASE.get(expected_kind, expected_kind)} "
                    f"and is now in {_PART_PHRASE['group']}",
                    "this subject has moved part",
                )
        else:
            part = parts.parts[opened]
            what = {
                "group": f"the group of {', '.join(name[sid] for sid in part.members[:3])}",
                "smaller_groups": f"the {groups[0].caption}",
                "ungrouped": "the ungrouped subjects",
            }[part.kind]
            of_what = f"subjects of {inside_of}" if inside_of else "neighbours"
            say("scope", f"showing {what}: {len(part.members)} of {neighbours} {of_what}")
            if undivided:
                say(
                    "note",
                    "this part has no groups of its own to open, so its subjects are shown",
                    "this part has no groups to open",
                )
            if expected_kind is not None and expected_kind != part.kind:
                say(
                    "note",
                    f"this subject was in {_PART_PHRASE.get(expected_kind, expected_kind)} "
                    f"and is now in {_PART_PHRASE[part.kind]}",
                    "this subject has moved part",
                )
            if all_members and listed < len(part.members):
                say(
                    "limit",
                    f"listing {listed} of {len(part.members)} members of this part "
                    f"(graph.max_overview_subjects = {max_overview_subjects}), the most "
                    f"linked first",
                    f"{listed} of {len(part.members)} members listed",
                    knob="graph.max_overview_subjects",
                )
        if parts.unread:
            say(
                "limit",
                f"{parts.unread} subject(s) share the fewest particles with the anchor and "
                f"are past graph.max_overview_subjects = {max_overview_subjects}: their links "
                f"to other subjects were not read, and they are counted as ungrouped",
                f"{_count(parts.unread, 'subject')} past the read limit",
                knob="graph.max_overview_subjects",
            )

    cargo_truncated_total = sum(plan.cargo_truncated.values())
    # An overview omits no subject: each is counted in one part.
    if plan.candidate_subjects > len(nodes) and not overview:
        # An opened part names its members, so the short form leaves the
        # anchor out of both counts.
        less = 1 if opened is not None else 0
        say(
            "limit",
            f"showing {len(nodes)} of {plan.candidate_subjects} subjects "
            f"(graph.max_nodes = {max_nodes}) — this view is a disclosed lower "
            f"bound, not a census",
            f"{len(nodes) - less} of {plan.candidate_subjects - less} subjects drawn",
            knob="graph.max_nodes",
        )
    if cargo_truncated_total:
        say(
            "limit",
            f"{cargo_truncated_total} particle(s) beyond the per-subject panel cap "
            f"omitted (graph.max_particles_per_subject = {max_particles_per_subject})",
            f"{_count(cargo_truncated_total, 'claim')} not listed in a panel",
            where="panel",
            knob="graph.max_particles_per_subject",
        )
    if plan.link_particles_omitted:
        say(
            "limit",
            f"{plan.link_particles_omitted} particle(s) on links between neighbours "
            f"omitted (graph.max_particles_per_link = {max_particles_per_link})",
            f"{_count(plan.link_particles_omitted, 'link particle')} not listed",
            where="panel",
            knob="graph.max_particles_per_link",
        )
    if inputs.dropped_below_threshold:
        say(
            "limit",
            f"{inputs.dropped_below_threshold} particle(s) below "
            f"min_particle_confidence = {inputs.min_particle_confidence} dropped",
            f"{_count(inputs.dropped_below_threshold, 'claim')} below the confidence floor",
            knob="min_particle_confidence",
        )
    if inputs.excluded_undatable:
        say(
            "limit",
            f"{inputs.excluded_undatable} retired particle(s) excluded fail-closed: "
            f"retirement instant not reconstructible",
            f"{_count(inputs.excluded_undatable, 'retired claim')} not datable",
        )
    if inputs.missing_disputants:
        say(
            "limit",
            f"{inputs.missing_disputants} disputant particle(s) referenced by this "
            f"INCONSISTENCY no longer exist in the store — the evidence shown "
            f"is incomplete",
            f"{_count(inputs.missing_disputants, 'disputant')} no longer in the store",
        )
    if plan.unanchored_foreground:
        say(
            "note",
            f"{plan.unanchored_foreground} foreground particle(s) have no linked "
            f"subject, so no subject node carries them — they are listed in the "
            f"detail panel",
            f"{_count(plan.unanchored_foreground, 'claim')} with no subject, in the panel",
        )

    return GraphData(
        scope_type=inputs.scope_type,
        scope_ref=inputs.scope_ref,
        as_of=inputs.as_of,
        history=inputs.history,
        nodes=nodes,
        edges=list(plan.edges),
        links=list(plan.links),
        view="groups" if overview else "subjects",
        groups=groups,
        group_links=group_links,
        enclosing=enclosing,
        supersessions=supersessions,
        particles=infos,
        census=GraphCensus(
            scope=inputs.scope_desc,
            candidate_subjects=(neighbours + 1 if overview else plan.candidate_subjects),
            rendered_subjects=len(nodes),
            candidate_particles=(
                parts.particle_total if overview and parts is not None else plan.candidate_particles
            ),
            rendered_particles=len(infos),
            dropped_below_threshold=inputs.dropped_below_threshold,
            excluded_undatable=inputs.excluded_undatable,
            link_particles_omitted=plan.link_particles_omitted,
            grouped_subjects=neighbours if overview else 0,
        ),
        disclosures=disclosures,
        notices=notices,
    )


def _currently_visible(
    p: Particle,
    retired_at: datetime | None,
    view: AsOfView | None,
) -> tuple[bool, bool]:
    """(visible-on-the-current-lens, excluded-undatable) for one particle.

    Present-time lens: visible = ACTIVE. As-of lens: the
    predicate. INCONSISTENCY records are never rendered as ordinary elements
    on either lens (they surface only through the contested
    badge's basis).
    """
    if p.status is Status.INCONSISTENCY:
        return False, False
    if view is None:
        return p.status is Status.ACTIVE, False
    evaluation = view.evaluate(p, retired_at)
    return evaluation.visible, evaluation.excluded_undatable


def _history_eligible(p: Particle, *, born_retired: bool) -> bool:
    """A retired particle a --history render may show as a ghost.

    Once-believed retirements only: INCONSISTENCY records and born-retired
    quarantine losers were never believed and never render (the
    exclusion-set rule). Both are recognised by the ``born_retired`` column,
    which outlives the status and reason a resolution changes.
    """
    return not is_never_believed(p.status, p.status_reason, born_retired=born_retired)


async def _load_retired_at(
    session: AsyncSession, particle_ids: list[str]
) -> dict[str, datetime | None]:
    """Batch-load the ``retired_at`` storage column for the id set."""
    out: dict[str, datetime | None] = {}
    chunk = 500
    for i in range(0, len(particle_ids), chunk):
        result = await session.execute(
            select(ParticleRow.id, ParticleRow.retired_at).where(
                ParticleRow.id.in_(particle_ids[i : i + chunk])
            )
        )
        for pid, retired_at in result.all():
            out[pid] = retired_at
    return out


async def _fetch_subject_particles(
    session: AsyncSession,
    sid: str,
    view: AsOfView | None,
    include_non_asserted: bool,
) -> tuple[dict[str, Particle], int]:
    """One subject's visible particles on the current lens (+ undatable count)."""
    ids = await get_particles_for_subject(session, sid)
    by_id = await get_particles_by_ids(session, ids)
    return await _lens_visible(session, list(by_id.values()), view, include_non_asserted)


async def _lens_visible(
    session: AsyncSession,
    candidates: list[Particle],
    view: AsOfView | None,
    include_non_asserted: bool,
) -> tuple[dict[str, Particle], int]:
    """The candidates the current lens shows (+ undatable count).

    The one filter every particle of a subject scope passes, the scope's own
    and the ones the link gather adds: the non-asserted exclusion, then
    present-time or as-of visibility.
    """
    candidates = exclude_non_asserted(candidates, {"include_non_asserted": include_non_asserted})
    retired_at = await _load_retired_at(session, [p.id for p in candidates])
    visible: dict[str, Particle] = {}
    undatable = 0
    for p in candidates:
        ok, excl = _currently_visible(p, retired_at.get(p.id), view)
        if excl:
            undatable += 1
        elif ok:
            visible[p.id] = p
    return visible, undatable


@dataclass(frozen=True)
class _LinkGather:
    """The particles the link gather adds, with their scores and its counts."""

    particles: dict[str, Particle]
    eff: dict[str, float]
    dropped_below_threshold: int
    excluded_undatable: int


async def _gather_link_particles(
    session: AsyncSession,
    rendered_subject_ids: Sequence[str],
    *,
    known: Mapping[str, Particle],
    expanded: AbstractSet[str],
    view: AsOfView | None,
    as_of: datetime | None,
    include_non_asserted: bool,
    observer_project: str | None,
    min_particle_confidence: float,
) -> _LinkGather:
    """The particles that join two or more rendered subjects.

    Only particles the scope gather has not already read, through exactly the
    lens the scope's own passed: the non-asserted exclusion, as-of visibility,
    the observer predicate and the confidence floor.
    ``known`` holds the scope particles that passed; a particle naming an
    ``expanded`` subject was read by the scope gather too, and one it dropped
    is not judged, or counted in a disclosure, a second time. Effective
    confidence is scored for every one, since the per-link cap ranks by it. No
    subject is added, and no history: a link is current belief.
    """
    ids = [
        pid
        for pid in await list_particles_joining_subjects(session, rendered_subject_ids)
        if pid not in known
    ]
    if not ids:
        return _LinkGather({}, {}, 0, 0)
    by_id = await get_particles_by_ids(session, ids)
    candidates = [
        by_id[pid] for pid in ids if pid in by_id and expanded.isdisjoint(by_id[pid].subject_ids)
    ]
    visible, undatable = await _lens_visible(session, candidates, view, include_non_asserted)
    if observer_project is not None and visible:
        observed = await filter_visible(
            session, list(visible.values()), observer_project, as_of=as_of
        )
        visible = {pid: p for pid, p in visible.items() if pid in observed.visible_ids}
    eff = await score_effective_confidence(
        session, list(visible.values()), populate_cache=True, now=as_of
    )
    dropped = 0
    if min_particle_confidence > 0.0:
        floor = min_particle_confidence
        kept = {pid: p for pid, p in visible.items() if eff.get(pid, 0.0) >= floor}
        dropped = len(visible) - len(kept)
        visible = kept
    return _LinkGather(
        particles=visible,
        eff={pid: eff.get(pid, 0.0) for pid in visible},
        dropped_below_threshold=dropped,
        excluded_undatable=undatable,
    )


def stored_title_key(row: StoredTitle) -> StoredTitleKey:
    """What a stored title is matched on."""
    return StoredTitleKey(
        listed=row.listed_ids, members=frozenset(row.member_ids), written_at=row.written_at
    )


async def lens_visible_ids(
    session: AsyncSession,
    particle_ids: Collection[str],
    *,
    view: AsOfView | None,
    as_of: datetime | None,
    include_non_asserted: bool,
    observer_project: str | None,
    min_particle_confidence: float,
) -> set[str]:
    """Which of these particles one request's lens shows.

    The lens every particle of a subject scope passes: the non-asserted
    exclusion, present-time or as-of visibility, the observer predicate
    and the confidence floor. A particle that no longer
    exists is not visible.
    """
    if not particle_ids:
        return set()
    by_id = await get_particles_by_ids(session, sorted(particle_ids))
    visible, _ = await _lens_visible(session, list(by_id.values()), view, include_non_asserted)
    if observer_project is not None and visible:
        observed = await filter_visible(
            session, list(visible.values()), observer_project, as_of=as_of
        )
        visible = {pid: p for pid, p in visible.items() if pid in observed.visible_ids}
    if min_particle_confidence > 0.0 and visible:
        eff = await score_effective_confidence(
            session, list(visible.values()), populate_cache=True, now=as_of
        )
        visible = {
            pid: p for pid, p in visible.items() if eff.get(pid, 0.0) >= min_particle_confidence
        }
    return set(visible)


async def _shown_titles(
    session: AsyncSession,
    anchor_id: str,
    parts: NeighbourhoodParts,
    *,
    only: int | None,
    level: int,
    listed_size: int,
    view: AsOfView | None,
    as_of: datetime | None,
    include_non_asserted: bool,
    observer_project: str | None,
    min_particle_confidence: float,
    neighbourhood: Collection[str] | None = None,
) -> dict[int, GraphGroupTitle]:
    """The written titles this reader may be shown, per index into ``parts.parts``.

    A stored title is shown when it matches a group by the rule
    and passes the reader's check of §6: every claim it quotes is visible
    through the request's own lens, and every member it listed is in the
    reader's neighbourhood. A title is therefore never shown to a reader who
    could not have been shown everything it was written from. ``only`` limits
    the answer to one part, the opened one. Reads only.

    ``level`` is the level of the groups in ``parts``, and only stored titles
    of that level are matched. ``neighbourhood`` is the reader's
    whole neighbourhood when ``parts`` divides one part of it; it defaults to
    the subjects ``parts`` divides.
    """
    stored = await list_titles(session, anchor_id, level=level)
    if not stored:
        return {}
    within = parts.part_of.keys() if neighbourhood is None else neighbourhood
    group_at = [i for i, part in enumerate(parts.parts) if part.kind == "group"]
    matched = match_titles(
        [stored_title_key(row) for row in stored],
        [parts.parts[i].members for i in group_at],
        listed_size=listed_size,
    )
    candidates = {
        group_at[position]: stored[stored_index]
        for position, stored_index in matched.items()
        if stored[stored_index].title is not None
        and (only is None or group_at[position] == only)
        and all(sid in within for sid in stored[stored_index].listed_ids)
    }
    if not candidates:
        return {}
    visible = await lens_visible_ids(
        session,
        {pid for row in candidates.values() for pid in row.basis_particle_ids},
        view=view,
        as_of=as_of,
        include_non_asserted=include_non_asserted,
        observer_project=observer_project,
        min_particle_confidence=min_particle_confidence,
    )
    shown: dict[int, GraphGroupTitle] = {}
    for index, row in sorted(candidates.items()):
        if row.title is None or not visible.issuperset(row.basis_particle_ids):
            continue
        shown[index] = GraphGroupTitle(
            text=row.title,
            written_by=row.provider_model,
            written_at=row.written_at,
            claims=len(row.basis_particle_ids),
            members=len(row.listed_ids),
            basis_particle_ids=list(row.basis_particle_ids),
        )
    return shown


@dataclass(frozen=True)
class NeighbourhoodDivision:
    """One subject's whole one-hop neighbourhood, divided under the default lens."""

    anchor_id: str
    parts: NeighbourhoodParts
    #: What ``parts`` was divided from, for dividing a part of it in turn
    #: (:func:`divide_part`).
    inputs: GraphLayoutInputs
    #: The anchor's particles and the ones that join its neighbours.
    particles: Mapping[str, Particle]
    eff: Mapping[str, float]
    subjects_by_id: Mapping[str, Subject]
    #: Whether ``view=auto`` returns the overview for this subject: its
    #: neighbourhood holds more subjects than ``graph.max_nodes`` draws, and
    #: ``graph.neighbour_links`` is on (with it off there is no overview).
    overview: bool


async def gather_division(session: AsyncSession, subject_id: str) -> NeighbourhoodDivision:
    """Divide one subject's neighbourhood as an overview does, under the default lens.

    The lens of default overview: present time, no observer, no
    confidence floor, asserted claims only. The writer of group titles reads
    a neighbourhood through this one function, so a title is written for the
    division a default reader is shown. Reads only.
    """
    cfg = get_config().graph
    particles, hop_by_subject, _undatable, anchor_id = await _gather_subject_scope(
        session, subject_id, 1, None, False
    )
    eff = await score_effective_confidence(
        session, list(particles.values()), populate_cache=True, now=None
    )
    subjects_by_id, class_readings = await _subjects_with_classes(session)
    owner_policy = await load_owner_policy(session)
    inputs = GraphLayoutInputs(
        scope_type="subject",
        scope_ref=anchor_id,
        scope_desc=f"subject {anchor_id} neighbourhood (1 hop)",
        as_of=None,
        history=False,
        particles=particles,
        ghosts=frozenset(),
        hit_ids=frozenset(),
        hit_rank={},
        hop_by_subject=hop_by_subject,
        eff=eff,
        badges={},
        utility={},
        source_uris={},
        as_of_notes={},
        subjects_by_id=subjects_by_id,
        class_readings=class_readings,
        viewer_subject_ids=owner_policy.viewer_subject_ids,
        min_particle_confidence=0.0,
        dropped_below_threshold=0,
        excluded_undatable=0,
        missing_disputants=0,
        neighbour_links=True,
    )
    everyone = select_subjects(inputs, max_nodes=len(hop_by_subject) + 1).ranked
    read = everyone[: 1 + cfg.max_overview_subjects]
    joining = await _gather_link_particles(
        session,
        read,
        known=particles,
        expanded=frozenset({anchor_id}),
        view=None,
        as_of=None,
        include_non_asserted=False,
        observer_project=None,
        min_particle_confidence=0.0,
    )
    whole = {**particles, **joining.particles}
    scores = {**eff, **joining.eff}
    divided = replace(inputs, particles=whole, eff=scores)
    parts = divide_neighbourhood(
        divided,
        everyone,
        max_groups=cfg.max_groups,
        unread=everyone[len(read) :],
    )
    return NeighbourhoodDivision(
        anchor_id=anchor_id,
        parts=parts,
        inputs=divided,
        particles=whole,
        eff=scores,
        subjects_by_id=subjects_by_id,
        overview=cfg.neighbour_links and len(everyone) > cfg.max_nodes,
    )


async def _subjects_with_classes(
    session: AsyncSession,
) -> tuple[dict[str, Subject], dict[str, SubjectClassReading]]:
    """Every subject, carrying its effective class, and each one's class reading.

    The graph view reads the effective class: the stored class, otherwise the
    item's Wikidata instance-of. Read from the cache only.
    """
    subjects = await list_all_subjects(session)
    readings = await read_subject_classes(session, subjects)
    by_id: dict[str, Subject] = {}
    for subject in subjects:
        effective = readings[subject.id].effective
        by_id[subject.id] = (
            subject
            if effective == subject.subject_class
            else subject.model_copy(update={"subject_class": effective})
        )
    return by_id, readings


async def fetch_subject_claims(
    session: AsyncSession, subject_id: str
) -> tuple[dict[str, Particle], dict[str, float]]:
    """One subject's claims under the default lens, with their effective confidence."""
    visible, _ = await _fetch_subject_particles(session, subject_id, None, False)
    eff = await score_effective_confidence(
        session, list(visible.values()), populate_cache=True, now=None
    )
    return visible, eff


async def _gather_subject_scope(
    session: AsyncSession,
    subject_id: str,
    hops: int,
    view: AsOfView | None,
    include_non_asserted: bool,
) -> tuple[dict[str, Particle], dict[str, int], int, str]:
    """BFS one subject's neighbourhood: visible particles + hop distances.

    ``subject_id`` may be a subject id or an exact (case-insensitive)
    canonical name / alias — the same :func:`find_by_name` lookup extraction
    resolves against, so a pasted "Donkey Kong" just works. Substring /
    near-miss inputs stay an error with suggestions (a render must never
    guess its anchor). The last tuple element is the RESOLVED anchor id.

    Expansion crosses only lens-visible multi-subject particles — history
    ghosts never widen the neighbourhood. This is the *anchor's*
    neighbourhood, not the neighbours': boundary-hop subjects
    render as nodes with their connecting edges, but their own particle sets
    are not fetched — that is what re-anchoring the render on them is for.
    """
    anchor = await get_subject(session, subject_id)
    if anchor is None:
        # Not an id — try the exact (case-insensitive) name/alias lookup the
        # ingest resolver uses. Duplicate canonical names resolve
        # deterministically to the earliest subject (find_by_name logs the
        # collision), exactly as extraction does.
        anchor = await find_by_name(session, subject_id)
    if anchor is None:
        # A pasted id that misses is usually a *different store's* id (renders
        # are store-scoped); a near-miss name can still be rescued by suggestion.
        matches = await search_subjects(session, subject_id, limit=3)
        if matches:
            names = "; ".join(f"{s.canonical_name} ({s.id})" for s in matches)
            hint = f"closest name matches in this store: {names}"
        else:
            hint = (
                "subject ids are store-scoped — a render's ids resolve only "
                "against the store it was exported from (check DATABASE_URL)"
            )
        raise ValueError(f"unknown subject id: {subject_id!r} — {hint}")

    anchor_id = anchor.id
    hop_by_subject: dict[str, int] = {anchor_id: 0}
    particles: dict[str, Particle] = {}
    excluded_undatable = 0
    frontier = [anchor_id]
    for hop in range(hops + 1):
        if hop == hops and hop != 0:
            break  # boundary nodes render without their own cargo fetch
        next_frontier: list[str] = []
        for sid in frontier:
            visible, undatable = await _fetch_subject_particles(
                session, sid, view, include_non_asserted
            )
            excluded_undatable += undatable
            particles.update(visible)
            if hop < hops:
                for p in visible.values():
                    for neighbour in sorted(p.subject_ids):
                        if neighbour not in hop_by_subject:
                            hop_by_subject[neighbour] = hop + 1
                            next_frontier.append(neighbour)
        frontier = next_frontier
    return particles, hop_by_subject, excluded_undatable, anchor_id


async def _gather_query_scope(
    session: AsyncSession,
    query: str,
    view: AsOfView | None,
    as_of: datetime | None,
    include_non_asserted: bool,
) -> tuple[dict[str, Particle], dict[str, int], set[str], dict[str, int], int]:
    """One query's retrieval set + its subjects' incidental cargo.

    The retrieval hits come from the shared ranked-selection pipeline
    (:func:`retrieve_ranked` — no NL answer generated); every hit subject
    renders at hop 0, topped up with its own lens-visible particles as
    incidental cargo so the picture shows what surrounds the consulted
    beliefs.
    """
    cfg = get_config().graph
    request = QueryRequest(
        question=query,
        top_k=cfg.query_top_k,
        as_of=as_of,
        include_non_asserted=include_non_asserted,
    )
    scored = await retrieve_ranked(session, request)

    particles: dict[str, Particle] = {}
    hit_ids: set[str] = set()
    hit_rank: dict[str, int] = {}
    hop_by_subject: dict[str, int] = {}
    for rank, (p, _sim, _eff) in enumerate(scored):
        particles[p.id] = p
        hit_ids.add(p.id)
        hit_rank[p.id] = rank
        for sid in p.subject_ids:
            hop_by_subject.setdefault(sid, 0)

    excluded_undatable = 0
    for sid in sorted(hop_by_subject):
        visible, undatable = await _fetch_subject_particles(
            session, sid, view, include_non_asserted
        )
        excluded_undatable += undatable
        for pid, p in visible.items():
            particles.setdefault(pid, p)
    return particles, hop_by_subject, hit_ids, hit_rank, excluded_undatable


async def _inconsistency_by_prefix(session: AsyncSession, prefix: str) -> Particle | None:
    """Resolve a unique id prefix against INCONSISTENCY rows (badge prose is 8 chars).

    Exact-miss fallback only; ambiguity raises rather than guessing an anchor.
    """
    from particles.sql_safety import LIKE_ESCAPE, escape_like_pattern

    pattern = f"{escape_like_pattern(prefix)}%"
    result = await session.execute(
        select(ParticleRow)
        .where(
            ParticleRow.id.like(pattern, escape=LIKE_ESCAPE),
            ParticleRow.status == Status.INCONSISTENCY.value,
        )
        .limit(2)
    )
    rows = result.scalars().all()
    if len(rows) > 1:
        raise ValueError(
            f"ambiguous inconsistency id prefix {prefix!r} matches multiple "
            "INCONSISTENCY particles; use more characters"
        )
    return rows[0].to_model() if rows else None


async def _gather_inconsistency_scope(
    session: AsyncSession,
    inconsistency_id: str,
    view: AsOfView | None,
    include_non_asserted: bool,
) -> tuple[dict[str, Particle], dict[str, int], set[str], dict[str, int], int, str, int]:
    """A contradiction's evidence: the INCONSISTENCY anchor, its disputants,
    their subjects and sources.

    The anchor renders here by design — the one exception to the §5.2 rule
    that INCONSISTENCY records never render as ordinary elements ("and, in
    the deferred evidence scope, as the anchor"). Anchor + disputants form
    the scope's foreground set (``retrieval_hit``-highlighted) and are
    included with their **true statuses regardless of the current lens**: the
    quarantined loser of a §6.6 conflict is PROVENANCE_STALE and would never
    surface on an ordinary render, but it is half the evidence. Their
    subjects render at hop 0, topped up with lens-visible incidental cargo
    exactly like query scope. Accepts a full particle id or a unique prefix
    (the contested-badge prose truncates to 8 chars).

    Returns ``(particles, hop_by_subject, hit_ids, hit_rank,
    excluded_undatable, anchor_id, missing_disputants)``.
    """
    anchor = await get_particle(session, inconsistency_id)
    if anchor is None:
        anchor = await _inconsistency_by_prefix(session, inconsistency_id)
    if anchor is None or anchor.status is not Status.INCONSISTENCY:
        raise ValueError(
            f"unknown inconsistency id: {inconsistency_id!r} — pass the id of an "
            "open INCONSISTENCY particle (a contested badge's inconsistency_id)"
        )
    # The §6.6 constructor writes the conflicting pair as the FIRST TWO
    # PARTICLE-type provenance refs (the cascade resolver reads them as
    # particle A and B); a later PARTICLE-typed ref can be the trigger ref of
    # a derived-particle conflict and is not a disputant.
    disputant_ids = [
        r.corpus_entry_id for r in anchor.provenance if r.type == ProvenanceRefType.PARTICLE
    ][:2]
    disputants = await get_particles_by_ids(session, disputant_ids)
    missing_disputants = len(disputant_ids) - len(disputants)

    particles: dict[str, Particle] = {anchor.id: anchor}
    hit_ids: set[str] = {anchor.id}
    hit_rank: dict[str, int] = {anchor.id: 0}
    # Disputants rank in constructor order (A then B), after the anchor.
    for rank, pid in enumerate(disputant_ids, start=1):
        p = disputants.get(pid)
        if p is None:
            continue
        particles[p.id] = p
        hit_ids.add(p.id)
        hit_rank[p.id] = rank

    hop_by_subject: dict[str, int] = {}
    for p in particles.values():
        for sid in sorted(p.subject_ids):
            hop_by_subject.setdefault(sid, 0)

    excluded_undatable = 0
    for sid in sorted(hop_by_subject):
        visible, undatable = await _fetch_subject_particles(
            session, sid, view, include_non_asserted
        )
        excluded_undatable += undatable
        for pid, p in visible.items():
            particles.setdefault(pid, p)
    return (
        particles,
        hop_by_subject,
        hit_ids,
        hit_rank,
        excluded_undatable,
        anchor.id,
        missing_disputants,
    )


def _load_contained_manifest(root: Path, name: str) -> DocManifest:
    """Load the manifest ``name`` names under ``root``, or raise one fixed error.

    The name must be a relative path with no ``..`` component and no ``~``; the
    final component is opened without following a symlink, the opened file must
    be a regular file inside ``root`` (judged on the descriptor, so a symlinked
    parent is caught too) and no larger than ``graph.manifest_max_bytes``. A
    missing file, a refused one and a name outside the root all raise the same
    ``unknown manifest`` error, and so does a file that is not a valid
    manifest, so the answer does not say which names exist. It carries no
    exception text and no host path, so the response says nothing about the
    engine host's files beyond the root (security review 2026-10-24-2, P1;
    2026-10-25, Q43). The detail goes to the engine log.
    """
    import yaml

    from particles.operations.projection.manifest import load_manifest, manifest_error_text

    unknown = ValueError(f"unknown manifest: {name!r}")
    rel = Path(name)
    if not name or name.startswith("~") or rel.is_absolute() or ".." in rel.parts:
        raise unknown
    resolved_root = root.expanduser().resolve()
    if is_broad_root(resolved_root):
        # Judged at config load too, but a symlinked root can be repointed at
        # the home directory after it (security review 2026-10-25-2, R34).
        log.warning("graph: the manifest root now resolves to a broad directory; refused")
        raise unknown

    def _inside(real: Path) -> bool:
        return real.is_relative_to(resolved_root)

    try:
        return load_manifest(
            resolved_root / rel,
            follow_symlinks=False,
            max_bytes=get_config().graph.manifest_max_bytes,
            allowed=_inside,
        )
    except OSError as exc:
        log.info("graph: manifest %r under the manifest root refused: %s", name, exc)
        raise unknown from None
    except (ValueError, yaml.YAMLError) as exc:
        log.warning(
            "graph: manifest %r under the manifest root is invalid: %s",
            name,
            manifest_error_text(exc),
        )
        raise unknown from None


async def _gather_projection_scope(
    session: AsyncSession,
    manifest_path: str,
    section_name: str,
    view: AsOfView | None,
    include_non_asserted: bool,
    manifest_root: Path | None = None,
    read_any_manifest: bool = False,
) -> tuple[dict[str, Particle], dict[str, int], set[str], dict[str, int], int, str]:
    """A projection section's selection rendered as a graph.

    ``section_name`` addresses a derived section by its ``region`` id first,
    then by exact (case-insensitive) title. The selection is the section's
    **deterministic** drift-gate selection (``use_embeddings=False``, the same
    key-free ranking ``project --check`` snapshots) so the render is
    reproducible without an API key. Selected particles are the foreground
    set; their subjects render at hop 0 with lens-visible incidental cargo,
    exactly like query scope.

    Returns ``(particles, hop_by_subject, hit_ids, hit_rank,
    excluded_undatable, resolved_section_name)``.
    """
    import yaml

    from particles.operations.projection.manifest import (
        DerivedSection,
        load_manifest,
        manifest_error_text,
    )
    from particles.operations.projection.project import select_section_particles

    if manifest_root is not None:
        doc = _load_contained_manifest(manifest_root, manifest_path)
    elif not read_any_manifest:
        raise ValueError(f"unknown manifest: {manifest_path!r}")
    else:
        try:
            doc = load_manifest(Path(manifest_path))
        except FileNotFoundError:
            raise ValueError(f"unknown manifest: {manifest_path!r} (no such file)") from None
        except OSError as exc:
            raise ValueError(f"unknown manifest: {manifest_path!r} ({exc.strerror})") from exc
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(
                f"invalid manifest {manifest_path!r}: {manifest_error_text(exc)}"
            ) from None

    derived = [s for s in doc.sections if isinstance(s, DerivedSection)]
    target = next((s for s in derived if s.region == section_name), None)
    if target is None:
        target = next((s for s in derived if s.title.lower() == section_name.lower()), None)
    if target is None:
        names = "; ".join(s.region or s.title for s in derived) or "(no derived sections)"
        raise ValueError(
            f"unknown section {section_name!r} in {manifest_path!r} — derived sections: {names}"
        )

    selected = await select_section_particles(session, target)

    particles: dict[str, Particle] = {}
    hit_ids: set[str] = set()
    hit_rank: dict[str, int] = {}
    hop_by_subject: dict[str, int] = {}
    for rank, (p, _eff) in enumerate(selected):
        particles[p.id] = p
        hit_ids.add(p.id)
        hit_rank[p.id] = rank
        for sid in p.subject_ids:
            hop_by_subject.setdefault(sid, 0)

    excluded_undatable = 0
    for sid in sorted(hop_by_subject):
        visible, undatable = await _fetch_subject_particles(
            session, sid, view, include_non_asserted
        )
        excluded_undatable += undatable
        for pid, p in visible.items():
            particles.setdefault(pid, p)
    return (
        particles,
        hop_by_subject,
        hit_ids,
        hit_rank,
        excluded_undatable,
        target.region or target.title,
    )


async def _extend_history(
    session: AsyncSession,
    particles: dict[str, Particle],
    view: AsOfView | None,
) -> set[str]:
    """Pull supersession-chain ghosts into ``particles``; return their ids.

    Walks each in-scope particle's ``supersedes`` ancestor chain (and the
    successor of each retired in-scope particle) via the forward pointer.
    Ghosts render but never expand the neighbourhood. On an as-of lens this
    is "history as known at T": anything asserted after T stays out, and a
    chain member that was *believed* at T joins the current surface rather
    than the ghosts.
    """
    ghosts: set[str] = set()
    queue = list(particles.values())
    seen = set(particles)
    while queue:
        p = queue.pop()
        for related in await _chain_neighbours(session, p):
            if related.id in seen:
                continue
            seen.add(related.id)
            if view is not None and ensure_utc(related.asserted_at) > view.as_of:
                continue
            retired_at = await get_retired_at(session, related.id)
            visible, _excl = _currently_visible(related, retired_at, view)
            if visible:
                particles[related.id] = related
                queue.append(related)
                continue
            if not _history_eligible(
                related, born_retired=await is_born_retired(session, related.id)
            ):
                continue
            particles[related.id] = related
            ghosts.add(related.id)
            queue.append(related)
    return ghosts


async def _chain_neighbours(session: AsyncSession, p: Particle) -> list[Particle]:
    """The supersession-chain steps from one particle (predecessor + successor)."""
    out: list[Particle] = []
    if p.supersedes is not None:
        predecessor = await get_particle(session, p.supersedes)
        if predecessor is not None:
            out.append(predecessor)
    if p.status is not Status.ACTIVE:
        successor = await successor_particle(session, p.id)
        if successor is not None:
            out.append(successor)
    return out


async def _lineage_successors(
    session: AsyncSession, particles: Mapping[str, Particle]
) -> dict[str, tuple[str, ...]]:
    """The lineage lookup over the scope's retired particles."""
    retired = [pid for pid, p in particles.items() if p.status is not Status.ACTIVE]
    if not retired:
        return {}
    found = await successors_of(session, retired)
    return {pid: lin.successors for pid, lin in found.items() if lin.successors}
