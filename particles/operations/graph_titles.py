# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Writing the titles of a neighbourhood overview's groups.

A group of an overview is captioned by its three most-linked members.
This module writes a title beside that caption: one line a
model composes from the store's claims about the group's members. A render
never calls it. The consolidation cycle's ``group_titles`` pass and the
operator's ``particles graph titles`` verb are the two writers, and
``GET /graph`` and the MCP tool only read what they stored
(:func:`particles.operations.graph_view.build_graph_data`).

Gather, decide, apply (D2). :func:`plan_titles` reads the
neighbourhood, the stored rows and the claims a brief quotes, and settles
with pure functions (:mod:`particles.core.group_titles`) which rows are stale,
which groups need a title and what each is written from. :func:`write_titles`
sends one request per subject, checks each answer, and stores the result.

A title is a caption the engine composed, never a belief. It is written from
the default lens (present time, no observer, no confidence floor) and shown
only to a reader whose own lens shows every claim it quotes.

A group of the neighbourhood that opens as its own groups has
titles for those too. They are second-level titles: stored with their level,
matched only against second-level groups, and asked for one request per such
part (:func:`plan_inner_titles`). The verb writes both levels. The cycle's
pass writes the first level only.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, NamedTuple

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.group_titles import (
    TITLE_ASK_CHARS,
    TITLE_MAX_CHARS,
    BriefClaim,
    GroupBrief,
    check_title,
    choose_brief,
    match_titles,
)
from particles.core.schema import Particle, Subject
from particles.db import write_transaction
from particles.llm.fencing import fenced_prompt
from particles.llm.registry import (
    complete_with_provider_model,
    purpose_allowed,
    purpose_endpoint,
)
from particles.operations.graph_view import (
    NeighbourhoodDivision,
    divide_part,
    fetch_subject_claims,
    gather_division,
    lens_visible_ids,
    stored_title_key,
)
from particles.operations.spend_estimate import PassEstimate, chars_per_token
from particles.operations.subject_classes import class_display_names
from particles.secrets import redact_known_secrets
from particles.store.graph_title_store import (
    FIRST_LEVEL,
    SECOND_LEVEL,
    StoredTitle,
    add_title,
    delete_titles,
    delete_titles_of_anchor,
    list_titles,
)
from particles.store.subject_store import (
    count_active_neighbours,
    find_by_name,
    get_subject,
    list_all_subjects,
)

log = logging.getLogger(__name__)

#: The completion purpose a title is written on (``llm.group_title``).
PURPOSE = "group_title"

#: Bumped when the instruction or the brief's layout changes. A title of an
#: older version is shown until the next pass rewrites it.
PROMPT_VERSION = "group-title-v1"

#: The version of a second-level request: the instruction above with
#: :data:`INNER_GROUPS_RULE` added. Bumped when that rule changes.
INNER_PROMPT_VERSION = "group-title-inner-v1"

#: The output budget of one request. A model that thinks by default spends its
#: thinking from the same budget, so this is room, not an expected size.
MAX_TOKENS = 4096

#: The instruction the owner's second reading was taken on, word for word
#: (Context §4). A first writing sends exactly this. A change here is
#: a change of prompt version, and is read again; a test pins its digest.
INSTRUCTIONS = f"""You name groups of subjects for a reader of a knowledge graph.

One subject, the anchor, has many neighbours. Its neighbours have been divided into groups by how they are linked to one another. The user message lists each group: up to twelve of its members, most-linked first, and claims the store holds about them. Each member line gives the member's name, its class when the store has one, and how many of its links to the anchor's other neighbours stay inside the group and how many leave it. Claims marked "joins" name two or more members of the group.

For each group, write a title: one line of at most {TITLE_ASK_CHARS} characters that says what most of the listed members have in common.

Rules:
- Use words the claims use. Do not invent a theme the claims do not show.
- Do not name the anchor.
- Name what the members are about. State no status, count or date: a title is read long after the claims it was written from, so "proposed", "awaiting", "current", "latest", a number of items or a month would become false.
- A member's name alone is not a title. An identifier such as a record number, a commit hash or a file path tells the reader nothing: say what the records, commits or files are about.
- A member most of whose links leave the group may be set aside when it does not fit the rest.
- Every title must tell its group apart from the other groups in this message. No two titles may be the same.
- Plain text only: no URL, no markup, no quotation marks around the title, no trailing full stop.
- If the claims show no common theme for a group, give null for that group. A null is better than a vague or false title.

Reply with JSON only, in this shape, one entry per group, in order:
{{"titles": [{{"group": 1, "title": "..."}}, {{"group": 2, "title": null}}]}}"""  # noqa: E501

#: Rules added only to a request that carries what they speak of: the titles
#: the anchor's other groups keep, or an earlier title offered to a group. A
#: first writing carries neither, so it is sent under the instruction above
#: alone.
KEPT_TITLES_RULE = (
    "- Titles already in use by the anchor's other groups are listed before the groups. "
    "A new title must differ from each of them."
)
EARLIER_TITLE_RULE = (
    "- Where a group comes with an earlier title, keep that title word for word if it "
    "still fits the group, and write a new one only if it does not."
)

#: The rule added to a request for the groups inside one group of the
#: neighbourhood, and to no other. The owner read a trial's
#: titles under these words. The enclosing group's title is never sent with
#: it: the writer compares each answer with that title afterwards.
INNER_GROUPS_RULE = (
    "- The groups in this message are the groups inside one larger group of the "
    "anchor's neighbours. Say what sets each group apart from the other groups inside it."
)


class TitlesUnavailable(RuntimeError):
    """Titles cannot be written here; the message is the reason an operator reads."""


@dataclass(frozen=True)
class RequestedGroup:
    """One shown group a request asks a title for."""

    #: Index into the division's ``parts.parts``.
    part_index: int
    #: The group's caption: the names of its three most-linked members.
    caption: str
    brief: GroupBrief
    #: A stored title of a group much like this one, offered to be kept.
    earlier: StoredTitle | None


@dataclass(frozen=True)
class TitlePlan:
    """What writing one subject's titles would do; no model call is behind it."""

    anchor_id: str
    anchor_name: str
    #: Whether ``view=auto`` shows this subject as an overview.
    overview: bool
    #: Groups the overview shows as parts of their own.
    shown_groups: int
    #: Shown groups that already hold a row of the current prompt version.
    kept: int
    #: Rows that quote a claim the writer's lens no longer shows.
    stale_ids: tuple[str, ...]
    #: Rows that are the title of no group of the present division, or that a
    #: newer row of the same group has replaced.
    unmatched_ids: tuple[str, ...]
    #: Per requested part, the older rows of that group to drop once written.
    replaced_ids: Mapping[int, tuple[str, ...]]
    groups: tuple[RequestedGroup, ...]
    #: Titles the anchor's other shown groups keep.
    kept_titles: tuple[str, ...]
    system: str = ""
    prompt: str = ""
    estimate: PassEstimate = field(default_factory=PassEstimate)
    #: The level of the groups: 1 for groups of the neighbourhood, 2 for the
    #: groups inside one of them. ``part_index`` and ``replaced_ids`` then
    #: index that group's own division.
    level: int = FIRST_LEVEL
    prompt_version: str = PROMPT_VERSION
    #: Titles an answer may not repeat although the request does not carry
    #: them: the enclosing group's, at the second level.
    also_taken: tuple[str, ...] = ()
    #: What the enclosing group is called, at the second level, for a report.
    enclosing: str = ""
    #: The enclosing group's address, at the second level: its first member.
    enclosing_part: str = ""

    @property
    def requests(self) -> int:
        return 1 if self.groups else 0


@dataclass(frozen=True)
class InnerTitlesPlan:
    """What writing one subject's second-level titles would do; no model call is behind it."""

    anchor_id: str
    anchor_name: str
    #: Groups of the neighbourhood that open as their own groups.
    crowded_parts: int
    #: Groups shown inside them.
    shown_groups: int
    #: Those that already hold a current title.
    kept: int
    #: Second-level rows that quote a claim the writer's lens no longer shows.
    stale_ids: tuple[str, ...]
    #: Second-level rows that are the title of no group inside any group of
    #: the neighbourhood, or that a newer row of the same group has replaced.
    unmatched_ids: tuple[str, ...]
    #: One plan per crowded part with a group to title, the part with the most
    #: lines between its groups first.
    requests: tuple[TitlePlan, ...]

    @property
    def groups(self) -> int:
        return sum(len(plan.groups) for plan in self.requests)

    @property
    def estimate(self) -> PassEstimate:
        total = PassEstimate()
        for plan in self.requests:
            total = total + plan.estimate
        return total


@dataclass
class TitleReport:
    """What one subject's writing did."""

    anchor_id: str
    anchor_name: str
    requests: int = 0
    #: Titles stored.
    written: int = 0
    #: Groups stored as "no title": the model declined or the answer failed.
    declined: int = 0
    #: Shown groups that already held a current title and were left alone.
    kept: int = 0
    #: Stored rows deleted: stale, belonging to no group, or replaced.
    dropped: int = 0
    #: Titles written that replaced an offered earlier title with other words.
    reworded: int = 0
    provider_model: str | None = None
    estimate: PassEstimate = field(default_factory=PassEstimate)
    #: Why nothing was stored, when the request or its answer failed.
    failed: str | None = None
    #: Per requested group in order: its caption, the title stored and the
    #: check's verdict.
    outcomes: list[tuple[str, str | None, str]] = field(default_factory=list)


def unavailable_reason() -> str | None:
    """Why titles cannot be written on this engine now, or ``None`` when they can.

    The checks an operator can act on, in the order they are met: the switch,
    the knob without which no overview exists, the egress policy (
    the purpose is never rerouted to another provider), and the key of the
    purpose's provider.
    """
    cfg = get_config()
    if not cfg.graph.group_titles:
        return "graph.group_titles is false"
    if not cfg.graph.neighbour_links:
        return "graph.neighbour_links is false, so no overview is shown to title"
    if not purpose_allowed(PURPOSE):
        host, port, _ = purpose_endpoint(PURPOSE)
        return f"egress: network.egress does not allow {PURPOSE} at {host}:{port}"
    if cfg.llm.for_purpose(PURPOSE).provider == "anthropic":
        from particles.secrets import get_anthropic_api_key_optional

        if get_anthropic_api_key_optional() is None:
            return "no API key for the group_title provider"
    return None


def _link_counts(
    particles: Mapping[str, Particle], part_of: Mapping[str, Hashable]
) -> tuple[dict[str, int], dict[str, int]]:
    """Per neighbour, its links to other neighbours inside its part, and in all.

    ``part_of`` names each neighbour's part by any key: two neighbours are in
    one part when their keys are equal.
    """
    inside: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for pid in sorted(particles):
        named = sorted(set(particles[pid].subject_ids) & part_of.keys())
        for a, b in combinations(named, 2):
            total[a] += 1
            total[b] += 1
            if part_of[a] == part_of[b]:
                inside[a] += 1
                inside[b] += 1
    return inside, total


def _claim(particle: Particle, eff: Mapping[str, float]) -> BriefClaim:
    return BriefClaim(
        particle_id=particle.id,
        content=particle.content,
        subject_ids=frozenset(particle.subject_ids),
        effective_confidence=eff.get(particle.id, 0.0),
    )


def _earlier_for(
    listed: Sequence[str], current: StoredTitle | None, spare: Sequence[StoredTitle]
) -> StoredTitle | None:
    """The stored title to offer a group: its own older one, else the nearest spare.

    A spare row is one that is the title of no present group. It is offered to
    the group that shares the most of the members it listed, when it shares at
    least two: a group that overlaps a titled group without matching it.
    Ties go to the newer row, then the lower id.
    """
    if current is not None and current.title is not None:
        return current
    wanted = set(listed)
    best: tuple[int, StoredTitle] | None = None
    for row in spare:
        if row.title is None:
            continue
        shared = len(wanted.intersection(row.listed_ids))
        if shared < 2:
            continue
        if best is None or (shared, row.written_at, row.id) > (
            best[0],
            best[1].written_at,
            best[1].id,
        ):
            best = (shared, row)
    return None if best is None else best[1]


def render_request(
    anchor_name: str,
    groups: Sequence[RequestedGroup],
    names: Mapping[str, str],
    classes: Mapping[str, str | None],
    kept_titles: Sequence[str],
    *,
    inner: bool = False,
) -> tuple[str, str]:
    """The ``(system, user)`` turns of one request.

    The claims are text the store extracted from sources, so they go inside a
    data fence and the instruction stays in the system turn. ``inner`` says the
    groups are the groups inside one group of the neighbourhood, and adds
    :data:`INNER_GROUPS_RULE`.
    """
    lines = [f"Anchor: {anchor_name}", ""]
    if kept_titles:
        lines.append("Titles already in use by the anchor's other groups:")
        lines.extend(f"- {title}" for title in kept_titles)
        lines.append("")
    for number, group in enumerate(groups, start=1):
        brief = group.brief
        lines.append(f"## Group {number} ({len(brief.members)} members)")
        if group.earlier is not None and group.earlier.title is not None:
            lines.append(f"Earlier title of a group much like this one: {group.earlier.title}")
        for member in brief.listed:
            cls = classes.get(member.subject_id)
            lines.append(
                f"- {names.get(member.subject_id, member.subject_id)}"
                f"{f' [{cls}]' if cls else ''} (links inside the group: "
                f"{member.links_inside}, leaving it: {member.links_outside})"
            )
            lines.extend(f"    * {brief.claims[pid]}" for pid in member.claim_ids)
        if brief.joining_ids:
            lines.append("  joins:")
            lines.extend(f"    * {brief.claims[pid]}" for pid in brief.joining_ids)
        lines.append("")
    extra = []
    if inner:
        extra.append(INNER_GROUPS_RULE)
    if kept_titles:
        extra.append(KEPT_TITLES_RULE)
    if any(g.earlier is not None and g.earlier.title is not None for g in groups):
        extra.append(EARLIER_TITLE_RULE)
    instructions = INSTRUCTIONS
    if extra:
        instructions += "\n\nFurther rules for this request:\n" + "\n".join(extra)
    return fenced_prompt(instructions, "\n".join(lines), label="groups")


def estimate_request(system: str, prompt: str) -> PassEstimate:
    """One title request at list price, from its real size."""
    cfg = get_config()
    selection = cfg.llm.for_purpose(PURPOSE)
    price = cfg.llm.price_for(selection)
    factor = min(chars_per_token(selection), cfg.graph.title_estimate_chars_per_token)
    tokens_in = (len(system) + len(prompt)) / factor
    usd = (
        None
        if price is None
        else (tokens_in * price.input + cfg.graph.title_estimate_output_tokens * price.output)
        / 1_000_000
    )
    return PassEstimate(
        calls=1,
        usd=usd,
        basis="graph.title_estimate_chars_per_token / title_estimate_output_tokens",
    )


async def plan_titles(session: AsyncSession, subject: str) -> TitlePlan:
    """Settle what writing one subject's titles would do. Reads only."""
    cfg = get_config().graph
    division = await gather_division(session, subject)
    return await _plan(session, division, listed_size=cfg.title_members)


async def _plan(
    session: AsyncSession, division: NeighbourhoodDivision, *, listed_size: int
) -> TitlePlan:
    parts = division.parts
    anchor = division.anchor_id
    subjects = division.subjects_by_id
    anchor_name = subjects[anchor].canonical_name if anchor in subjects else anchor
    # A title of the second level is never the title of a group of the
    # neighbourhood, so only first-level rows are read here.
    stale_ids, live = await _live_rows(session, anchor, FIRST_LEVEL)

    shown_at = [i for i, part in enumerate(parts.parts) if part.kind == "group"]
    shown = [parts.parts[i].members for i in shown_at]
    every_group = [*shown, *parts.folded_groups]

    # The row a group holds is decided by the one rule the read path uses
    # (`match_titles`), so the writer and a render never disagree. Every other
    # row is spare: the title of no group, or one a newer row replaced.
    matched = match_titles(
        [stored_title_key(row) for row in live], every_group, listed_size=listed_size
    )
    holder: dict[int, StoredTitle] = {
        position: live[stored_index] for position, stored_index in matched.items()
    }
    holders = {row.id for row in holder.values()}
    spare = [row for row in live if row.id not in holders]

    needing = [
        position
        for position in range(len(shown))
        if position not in holder or holder[position].prompt_version != PROMPT_VERSION
    ]
    kept_titles = tuple(
        row.title
        for position, row in sorted(holder.items())
        if position < len(shown) and position not in needing and row.title is not None
    )
    replaced = {
        shown_at[position]: (holder[position].id,) for position in needing if position in holder
    }

    groups: list[RequestedGroup] = []
    system = prompt = ""
    estimate = PassEstimate()
    if needing:
        inside, total = _link_counts(division.particles, parts.part_of)
        joining = _joining_claims(division)
        for position in needing:
            members = shown[position]
            groups.append(
                await _requested_group(
                    session,
                    division,
                    members,
                    part_index=shown_at[position],
                    inside=inside,
                    total=total,
                    joining=joining,
                    earlier=_earlier_for(members[:listed_size], holder.get(position), spare),
                    listed_size=listed_size,
                )
            )
        names = {sid: s.canonical_name for sid, s in subjects.items()}
        classes = await _readable_classes(session, subjects)
        system, prompt = render_request(anchor_name, groups, names, classes, kept_titles)
        estimate = estimate_request(system, prompt)

    return TitlePlan(
        anchor_id=anchor,
        anchor_name=anchor_name,
        overview=division.overview,
        shown_groups=len(shown),
        kept=len(shown) - len(needing),
        stale_ids=tuple(sorted(stale_ids)),
        unmatched_ids=tuple(sorted(row.id for row in spare)),
        replaced_ids=replaced,
        groups=tuple(groups),
        kept_titles=kept_titles,
        system=system,
        prompt=prompt,
        estimate=estimate,
    )


async def _live_rows(
    session: AsyncSession, anchor: str, level: int
) -> tuple[set[str], list[StoredTitle]]:
    """One anchor's rows of one level: the ids of the stale ones, and the rest.

    A row that quotes a claim the writer's lens no longer shows is dropped
    before anything is written, and its words are offered to no request:
    a retired claim must not reach a new title unnamed.
    """
    stored = await list_titles(session, anchor, level=level)
    quoted = {pid for row in stored for pid in row.basis_particle_ids}
    visible = await lens_visible_ids(
        session,
        quoted,
        view=None,
        as_of=None,
        include_non_asserted=False,
        observer_project=None,
        min_particle_confidence=0.0,
    )
    stale_ids = {row.id for row in stored if not visible.issuperset(row.basis_particle_ids)}
    return stale_ids, [row for row in stored if row.id not in stale_ids]


def _joining_claims(division: NeighbourhoodDivision) -> list[BriefClaim]:
    """The claims that name two or more of the anchor's neighbours."""
    neighbours = division.parts.part_of.keys()
    return [
        _claim(p, division.eff)
        for p in division.particles.values()
        if len(set(p.subject_ids) & neighbours) >= 2
    ]


async def _requested_group(
    session: AsyncSession,
    division: NeighbourhoodDivision,
    members: Sequence[str],
    *,
    part_index: int,
    inside: Mapping[str, int],
    total: Mapping[str, int],
    joining: Sequence[BriefClaim],
    earlier: StoredTitle | None,
    listed_size: int,
) -> RequestedGroup:
    """One group's brief, by the rule, whatever its level."""
    cfg = get_config().graph
    subjects = division.subjects_by_id
    claims_of: dict[str, list[BriefClaim]] = {}
    for sid in members[:listed_size]:
        own, own_eff = await fetch_subject_claims(session, sid)
        claims_of[sid] = [_claim(p, own_eff) for p in own.values()]
    brief = choose_brief(
        members,
        anchor=division.anchor_id,
        neighbours=division.parts.part_of.keys(),
        claims_of=claims_of,
        joining=joining,
        links_inside=inside,
        links_total=total,
        listed_size=listed_size,
        claims_per_member=cfg.title_claims_per_member,
        joining_claims=cfg.title_joining_claims,
    )
    return RequestedGroup(
        part_index=part_index,
        caption=", ".join(
            subjects[sid].canonical_name if sid in subjects else sid for sid in members[:3]
        ),
        brief=brief,
        earlier=earlier,
    )


async def plan_inner_titles(session: AsyncSession, subject: str) -> InnerTitlesPlan:
    """Settle what writing one subject's second-level titles would do. Reads only.

    A group of the neighbourhood that opens as its own groups
    gets a title for each of those groups. Every group part is divided once
    more, as a render divides it, and a stored second-level title is kept
    while it matches a group inside any of them, whether or not that part
    meets the condition today: a part that moves back and forth across the
    threshold keeps its titles. Titles are asked for only for the parts that
    meet it, one request a part.
    """
    cfg = get_config().graph
    listed_size = cfg.title_members
    division = await gather_division(session, subject)
    parts = division.parts
    anchor = division.anchor_id
    subjects = division.subjects_by_id
    names = {sid: s.canonical_name for sid, s in subjects.items()}
    classes = await _readable_classes(session, subjects)
    anchor_name = names.get(anchor, anchor)

    stale_ids, live = await _live_rows(session, anchor, SECOND_LEVEL)

    # Every group of the neighbourhood, divided as a render divides it.
    inner = [
        (index, part, second)
        for index, part in enumerate(parts.parts)
        if (second := divide_part(division.inputs, parts, part, max_groups=cfg.max_groups))
        is not None
    ]
    # The groups inside one anchor's parts share no member, since the parts
    # share none, so one match over all of them gives a row at most one group.
    every_group: list[tuple[str, ...]] = []
    position_of: dict[tuple[int, int], int] = {}
    for index, _, second in inner:
        for at, piece in enumerate(second.parts):
            if piece.kind == "group":
                position_of[index, at] = len(every_group)
                every_group.append(piece.members)
        every_group.extend(second.folded_groups)
    matched = match_titles(
        [stored_title_key(row) for row in live], every_group, listed_size=listed_size
    )
    holder = {position: live[stored_index] for position, stored_index in matched.items()}
    holders = {row.id for row in holder.values()}
    spare = [row for row in live if row.id not in holders]

    # The title each group of the neighbourhood holds, by the rule a render
    # uses. A second-level answer may not repeat its enclosing group's.
    first_rows = await list_titles(session, anchor, level=FIRST_LEVEL)
    first_at = [i for i, part in enumerate(parts.parts) if part.kind == "group"]
    first_matched = match_titles(
        [stored_title_key(row) for row in first_rows],
        [parts.parts[i].members for i in first_at],
        listed_size=listed_size,
    )
    enclosing_title = {
        first_at[position]: first_rows[stored_index].title
        for position, stored_index in first_matched.items()
    }

    crowded = sorted(
        (
            entry
            for entry in inner
            if entry[1].cross_group_links >= cfg.part_groups_min_crossing_lines
        ),
        key=lambda entry: (-entry[1].cross_group_links, entry[0]),
    )
    joining: list[BriefClaim] | None = None
    requests: list[TitlePlan] = []
    shown_groups = kept = 0
    for index, part, second in crowded:
        shown_at = [at for at, piece in enumerate(second.parts) if piece.kind == "group"]
        shown_groups += len(shown_at)
        needing = [
            at
            for at in shown_at
            if position_of[index, at] not in holder
            or holder[position_of[index, at]].prompt_version != INNER_PROMPT_VERSION
        ]
        kept += len(shown_at) - len(needing)
        if not needing:
            continue
        kept_titles = tuple(
            title
            for at in shown_at
            if at not in needing and (title := holder[position_of[index, at]].title) is not None
        )
        # A member's links to the anchor's other neighbours: those that stay
        # inside its second-level group, and all of them, so the sentence of
        # the instruction that explains the two counts stays true.
        key: dict[str, Hashable] = {sid: ("first", at) for sid, at in parts.part_of.items()}
        key.update({sid: ("second", at) for sid, at in second.part_of.items()})
        inside, total = _link_counts(division.particles, key)
        if joining is None:
            joining = _joining_claims(division)
        groups = [
            await _requested_group(
                session,
                division,
                second.parts[at].members,
                part_index=at,
                inside=inside,
                total=total,
                joining=joining,
                earlier=_earlier_for(
                    second.parts[at].members[:listed_size],
                    holder.get(position_of[index, at]),
                    spare,
                ),
                listed_size=listed_size,
            )
            for at in needing
        ]
        system, prompt = render_request(
            anchor_name, groups, names, classes, kept_titles, inner=True
        )
        outer_title = enclosing_title.get(index)
        caption = ", ".join(names.get(sid, sid) for sid in part.members[:3])
        requests.append(
            TitlePlan(
                anchor_id=anchor,
                anchor_name=anchor_name,
                overview=division.overview,
                shown_groups=len(shown_at),
                kept=len(shown_at) - len(needing),
                stale_ids=(),
                unmatched_ids=(),
                replaced_ids={
                    at: (holder[position_of[index, at]].id,)
                    for at in needing
                    if position_of[index, at] in holder
                },
                groups=tuple(groups),
                kept_titles=kept_titles,
                system=system,
                prompt=prompt,
                estimate=estimate_request(system, prompt),
                level=SECOND_LEVEL,
                prompt_version=INNER_PROMPT_VERSION,
                also_taken=(outer_title,) if outer_title is not None else (),
                enclosing=outer_title if outer_title is not None else caption,
                enclosing_part=part.members[0],
            )
        )

    return InnerTitlesPlan(
        anchor_id=anchor,
        anchor_name=anchor_name,
        crowded_parts=len(crowded),
        shown_groups=shown_groups,
        kept=kept,
        stale_ids=tuple(sorted(stale_ids)),
        unmatched_ids=tuple(sorted(row.id for row in spare)),
        requests=tuple(requests),
    )


def parse_answer(reply: str, count: int) -> list[object]:
    """The ``count`` answers of a reply, in group order; ``ValueError`` when unreadable.

    A group the reply leaves out reads as ``None``, the same as a declined
    title.
    """
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("the reply holds no JSON object")
    data = json.loads(reply[start : end + 1])
    entries = data.get("titles") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise ValueError('the reply has no "titles" list')
    by_group: dict[int, object] = {}
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("group"), int):
            by_group[entry["group"]] = entry.get("title")
    return [by_group.get(number) for number in range(1, count + 1)]


@dataclass(frozen=True)
class TitleAnswers:
    """What the model answered for one plan's groups, or why there is no answer."""

    provider_model: str | None = None
    #: One answer per requested group, in order; ``None`` is a declined title.
    answers: tuple[object, ...] = ()
    #: Why the request or its reply could not be used.
    failed: str | None = None


async def request_titles(plan: TitlePlan) -> TitleAnswers:
    """Send one plan's request and read the reply. Touches no store.

    A request that fails, or a reply that cannot be read, is reported in
    ``failed``; nothing is raised, so a caller can still drop the dead rows.
    """
    if not plan.groups:
        return TitleAnswers()
    try:
        reply, provider_model = await complete_with_provider_model(
            "group_title", plan.prompt, max_tokens=MAX_TOKENS, system=plan.system
        )
        answers = parse_answer(reply, len(plan.groups))
    except Exception as exc:  # noqa: BLE001 — any provider failure is reported, not raised
        # A call site catches the port's own error and any provider-SDK
        # exception (`CompletionError`'s contract). The reason is cut short and
        # redacted: a provider can echo a credential, and a reply is model
        # output that is not copied whole into a log or a report.
        failed = redact_known_secrets(f"{type(exc).__name__}: {str(exc)[:160]}")
        log.warning("group titles for %s: request failed (%s)", plan.anchor_id, failed)
        return TitleAnswers(failed=failed)
    return TitleAnswers(provider_model=provider_model, answers=tuple(answers))


async def apply_titles(session: AsyncSession, plan: TitlePlan, got: TitleAnswers) -> TitleReport:
    """Store one plan's answers and delete its dead rows. Writes only; the caller commits.

    The rows that quote a retired claim go whatever happened to the request.
    The rows that belong to no group, and the older rows a new title replaces,
    go only once the request has been answered, or when none was needed: a
    failed request keeps them, so the next run can still offer their words.
    """
    report = TitleReport(
        anchor_id=plan.anchor_id,
        anchor_name=plan.anchor_name,
        requests=plan.requests,
        kept=plan.kept,
        estimate=plan.estimate,
        provider_model=got.provider_model,
        failed=got.failed,
    )
    report.dropped += await delete_titles(session, plan.stale_ids)
    if got.failed is not None:
        return report
    if not plan.groups:
        report.dropped += await delete_titles(session, plan.unmatched_ids)
        return report

    taken = {title.casefold() for title in (*plan.kept_titles, *plan.also_taken)}
    for group, answer in zip(plan.groups, got.answers, strict=True):
        title, verdict = check_title(answer, taken, anchor_name=plan.anchor_name)
        brief = group.brief
        await add_title(
            session,
            anchor_subject_id=plan.anchor_id,
            title=title,
            member_ids=brief.members,
            listed_ids=[m.subject_id for m in brief.listed],
            basis_particle_ids=brief.basis_particle_ids,
            provider_model=got.provider_model or "",
            prompt_version=plan.prompt_version,
            level=plan.level,
        )
        report.outcomes.append((group.caption, title, verdict))
        if title is None:
            report.declined += 1
            continue
        taken.add(title.casefold())
        report.written += 1
        earlier = group.earlier
        if (
            earlier is not None
            and earlier.title is not None
            and earlier.title.casefold() != title.casefold()
        ):
            report.reworded += 1
    doomed = set(plan.unmatched_ids)
    for ids in plan.replaced_ids.values():
        doomed.update(ids)
    report.dropped += await delete_titles(session, doomed)
    return report


async def finish_inner_titles(
    session: AsyncSession,
    plan: InnerTitlesPlan,
    reports: Sequence[TitleReport],
    *,
    reached_all: bool = True,
) -> int:
    """Delete one subject's dead second-level rows; returns how many went.

    Called once the plan's requests have been answered and stored. The rows
    that quote a retired claim go whatever happened. The rows that belong to
    no group go only when every request was sent and none failed, as at the
    first level: a request that failed, or that a budget stopped before
    (``reached_all`` false), keeps them, so the next run can still offer
    their words. Writes only; the caller commits.
    """
    dropped = await delete_titles(session, plan.stale_ids)
    if reached_all and all(report.failed is None for report in reports):
        dropped += await delete_titles(session, plan.unmatched_ids)
    return dropped


async def write_inner_titles(session: AsyncSession, subject: str) -> list[TitleReport]:
    """Write the second-level titles one subject's crowded parts lack.

    Plan, then one request and its storage per part, then the dead rows, on
    one session; the caller commits. Raises :class:`TitlesUnavailable` as
    :func:`write_titles` does. The enclosing group's title is read as it
    stands, so the subject's own titles are written first. The last report
    counts the dead rows dropped; a run that sent no request returns no
    report, and the rows it dropped are then not counted.
    """
    reason = unavailable_reason()
    if reason is not None:
        raise TitlesUnavailable(reason)
    plan = await plan_inner_titles(session, subject)
    reports = [
        await apply_titles(session, part, await request_titles(part)) for part in plan.requests
    ]
    dropped = await finish_inner_titles(session, plan, reports)
    if reports:
        reports[-1].dropped += dropped
    return reports


async def write_titles(
    session: AsyncSession, subject: str, *, plan: TitlePlan | None = None
) -> TitleReport:
    """Write the titles one subject's shown groups lack, and drop the dead rows.

    Plan, request, apply, on one session; the caller commits. Sends at most
    one request. Raises :class:`TitlesUnavailable` when this engine cannot
    write a title at all (the switch is off, egress is refused, or the
    provider has no key), before anything is read or stored. A caller that
    must not hold the writer lock across the model call (the consolidation
    cycle, the verb) runs the three steps itself.
    """
    reason = unavailable_reason()
    if reason is not None:
        raise TitlesUnavailable(reason)
    if plan is None:
        plan = await plan_titles(session, subject)
    return await apply_titles(session, plan, await request_titles(plan))


async def clear_titles(session: AsyncSession, subject: str) -> tuple[str, int]:
    """Delete every stored title of one subject; returns its id and the count."""
    division_anchor = await resolve_anchor(session, subject)
    return division_anchor, await delete_titles_of_anchor(session, division_anchor)


async def resolve_anchor(session: AsyncSession, subject: str) -> str:
    """The subject id ``subject`` names: an id, or an exact name or alias."""
    found = await get_subject(session, subject)
    if found is not None:
        return found.id
    by_name = await find_by_name(session, subject)
    if by_name is None:
        raise ValueError(f"no subject is named {subject!r}")
    return by_name.id


async def cycle_anchors(session: AsyncSession) -> list[str]:
    """The subjects the consolidation cycle writes titles for, most connected first."""
    limit = get_config().graph.max_titled_anchors
    if limit <= 0:
        return []
    return [s.id for s in await list_all_subjects(session, limit=limit, order="degree")]


#: The ``CONSOLIDATION_RUN`` payload key the pass's account is recorded under.
PAYLOAD_KEY = "group_titles"


class InnerTitlesRun(BaseModel):
    """The pass's second level in one run: the groups inside a crowded group."""

    #: Groups of the covered subjects that open as their own groups.
    parts: int = 0
    requests: int = 0
    written: int = 0
    #: Groups stored as "no title".
    declined: int = 0
    #: Shown groups inside them that already held a current title.
    kept: int = 0
    #: Stored rows deleted: stale, belonging to no group, or replaced.
    dropped: int = 0
    reworded: int = 0
    #: Requests that failed, or whose reply could not be read.
    failed: int = 0
    #: Requests the budget stopped before, on the subject it stopped at. The
    #: subjects after that one are counted in ``GroupTitlesRun.not_reached``.
    not_reached: int = 0


class GroupTitlesRun(BaseModel):
    """What the consolidation cycle's ``group_titles`` pass did in one run.

    The counts on the run itself are the first level's, as they were before
    the pass wrote a second level; ``inner`` holds the second level's.
    """

    #: Covered subjects whose default render is the overview.
    subjects: int = 0
    requests: int = 0
    written: int = 0
    #: Groups stored as "no title".
    declined: int = 0
    #: Shown groups that already held a current title.
    kept: int = 0
    #: Stored rows deleted: stale, belonging to no group, or replaced.
    dropped: int = 0
    #: Titles written that replaced an offered earlier title with other words.
    reworded: int = 0
    #: Requests that failed, or whose reply could not be read.
    failed: int = 0
    #: Covered subjects with an overview that the budget stopped before; they
    #: are as they were.
    not_reached: int = 0
    budget_reason: str | None = None
    #: Subjects past ``graph.max_titled_anchors`` that would get an overview
    #: and have no titles: a lower bound, from the next subjects in line.
    uncovered: int = 0
    #: The groups inside the covered subjects' crowded groups.
    inner: InnerTitlesRun = Field(default_factory=InnerTitlesRun)

    @property
    def llm_calls(self) -> int:
        """Requests sent at both levels."""
        return self.requests + self.inner.requests

    def payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"budget_reason"}) | (
            {"budget_reason": self.budget_reason} if self.budget_reason else {}
        )


def render_cycle_line(run: GroupTitlesRun) -> str:
    """One line of a run's report."""
    parts = [
        f"{run.written} written",
        f"{run.kept} kept",
        f"{run.dropped} dropped",
    ]
    if run.declined:
        parts.append(f"{run.declined} left without a title")
    if run.reworded:
        parts.append(f"{run.reworded} reworded")
    if run.failed:
        parts.append(f"{run.failed} request(s) failed")
    line = f"group titles: {', '.join(parts)} on {run.subjects} subject(s)"
    inner = run.inner
    if inner.parts or inner.dropped:
        inside = [
            f"{inner.written} written",
            f"{inner.kept} kept",
            f"{inner.dropped} dropped",
        ]
        if inner.declined:
            inside.append(f"{inner.declined} left without a title")
        if inner.reworded:
            inside.append(f"{inner.reworded} reworded")
        if inner.failed:
            inside.append(f"{inner.failed} request(s) failed")
        line += f"; inside {inner.parts} crowded group(s): {', '.join(inside)}"
        if inner.not_reached:
            line += f", {inner.not_reached} request(s) not sent (consolidation.budget_usd)"
    if run.not_reached:
        line += f"; {run.not_reached} subject(s) not reached (consolidation.budget_usd)"
    if run.uncovered:
        line += (
            f"; at least {run.uncovered} further subject(s) with an overview have no "
            f"titles (graph.max_titled_anchors = {get_config().graph.max_titled_anchors})"
        )
    return line


async def _uncovered(session: AsyncSession, covered: int) -> int:
    """Subjects just past the cap whose neighbourhood would get an overview."""
    cfg = get_config().graph
    if covered < cfg.max_titled_anchors or covered == 0:
        return 0
    nearby = await list_all_subjects(session, limit=2 * covered, order="degree")
    count = 0
    for subject in nearby[covered:]:
        if await count_active_neighbours(session, subject.id) + 1 > cfg.max_nodes:
            count += 1
    return count


class CyclePassPlan(NamedTuple):
    """What the pass would send tonight, at both levels."""

    #: Covered subjects whose default render is the overview.
    subjects: int
    #: Their shown groups with no current title.
    groups: int
    #: Every request of both levels.
    estimate: PassEstimate
    #: Their groups that open as their own groups.
    inner_parts: int = 0
    #: The groups inside those with no current title.
    inner_groups: int = 0


async def plan_cycle_pass(session: AsyncSession) -> CyclePassPlan:
    """What the pass would send tonight. Reads only.

    The second level is planned on the first-level titles as they stand, so a
    night that also writes first-level titles sends the same second-level
    requests: an enclosing group's title is in none of them.
    """
    subjects = groups = inner_parts = inner_groups = 0
    estimate = PassEstimate()
    for anchor in await cycle_anchors(session):
        plan = await plan_titles(session, anchor)
        if not plan.overview:
            continue
        subjects += 1
        if plan.groups:
            groups += len(plan.groups)
            estimate = estimate + plan.estimate
        inner = await plan_inner_titles(session, anchor)
        inner_parts += inner.crowded_parts
        inner_groups += inner.groups
        estimate = estimate + inner.estimate
    return CyclePassPlan(subjects, groups, estimate, inner_parts, inner_groups)


async def _later_overviews(session: AsyncSession, anchors: Sequence[str]) -> int:
    """How many of ``anchors`` would be shown as an overview."""
    limit = get_config().graph.max_nodes
    count = 0
    for anchor in anchors:
        if await count_active_neighbours(session, anchor) + 1 > limit:
            count += 1
    return count


async def _cycle_inner_titles(
    session: AsyncSession,
    anchor: str,
    inner: InnerTitlesRun,
    budget_refusal: Callable[[PassEstimate, str], str | None] | None,
) -> str | None:
    """Write one covered subject's second-level titles; the budget's reason when it stops.

    Planned after the subject's own titles are stored, so an answer is
    compared with the enclosing group's title as it now stands. One request
    for each crowded group that has a group without a title, the group with
    the most lines between its groups first, each stored in its
    own write transaction.
    """
    plan = await plan_inner_titles(session, anchor)
    inner.parts += plan.crowded_parts
    inner.kept += plan.kept
    reports: list[TitleReport] = []
    reason: str | None = None
    for position, part in enumerate(plan.requests):
        if budget_refusal is not None:
            reason = budget_refusal(part.estimate, "next crowded group")
            if reason is not None:
                inner.not_reached += len(plan.requests) - position
                break
        got = await request_titles(part)
        async with write_transaction(session):
            report = await apply_titles(session, part, got)
        reports.append(report)
        inner.requests += report.requests
        inner.written += report.written
        inner.declined += report.declined
        inner.dropped += report.dropped
        inner.reworded += report.reworded
        inner.failed += 1 if report.failed is not None else 0
    if plan.stale_ids or plan.unmatched_ids:
        async with write_transaction(session):
            inner.dropped += await finish_inner_titles(
                session, plan, reports, reached_all=reason is None
            )
    return reason


async def run_cycle_pass(
    session: AsyncSession,
    *,
    budget_refusal: Callable[[PassEstimate, str], str | None] | None = None,
) -> GroupTitlesRun:
    """The consolidation cycle's ``group_titles`` pass.

    Takes the ``graph.max_titled_anchors`` most-connected subjects, keeps those
    whose default render is the overview, and writes the titles each one's
    shown groups lack, then the titles the groups inside each of its crowded
    groups lack. A subject whose groups all hold a title sends nothing.
    ``budget_refusal`` is asked before each request with its estimate and what
    it is for, most-connected subject first; when it answers with a reason the
    pass stops there, and what it did not reach keeps what it had. Each
    request's answers are stored in their own write transaction, the model
    having been called outside it.
    """
    run = GroupTitlesRun()
    anchors = await cycle_anchors(session)
    for position, anchor in enumerate(anchors):
        plan = await plan_titles(session, anchor)
        if not plan.overview:
            continue
        run.subjects += 1
        if plan.groups and budget_refusal is not None:
            reason = budget_refusal(plan.estimate, "next subject")
            if reason is not None:
                run.budget_reason = reason
                run.subjects -= 1
                # This subject, and those after it that would be shown as an
                # overview: the ones a title was due to and did not get.
                run.not_reached = 1 + await _later_overviews(session, anchors[position + 1 :])
                break
        got = await request_titles(plan)
        async with write_transaction(session):
            report = await apply_titles(session, plan, got)
        run.requests += report.requests
        run.written += report.written
        run.declined += report.declined
        run.kept += report.kept
        run.dropped += report.dropped
        run.reworded += report.reworded
        run.failed += 1 if report.failed is not None else 0
        reason = await _cycle_inner_titles(session, anchor, run.inner, budget_refusal)
        if reason is not None:
            run.budget_reason = reason
            # This subject's own titles were written; the later ones got none.
            run.not_reached = await _later_overviews(session, anchors[position + 1 :])
            break
    run.uncovered = await _uncovered(session, len(anchors))
    return run


__all__ = [
    "PAYLOAD_KEY",
    "CyclePassPlan",
    "GroupTitlesRun",
    "InnerTitlesRun",
    "plan_cycle_pass",
    "render_cycle_line",
    "run_cycle_pass",
    "INNER_GROUPS_RULE",
    "INNER_PROMPT_VERSION",
    "INSTRUCTIONS",
    "InnerTitlesPlan",
    "MAX_TOKENS",
    "PROMPT_VERSION",
    "PURPOSE",
    "TITLE_MAX_CHARS",
    "RequestedGroup",
    "TitleAnswers",
    "TitlePlan",
    "TitleReport",
    "TitlesUnavailable",
    "apply_titles",
    "clear_titles",
    "cycle_anchors",
    "estimate_request",
    "finish_inner_titles",
    "parse_answer",
    "plan_inner_titles",
    "plan_titles",
    "render_request",
    "request_titles",
    "resolve_anchor",
    "unavailable_reason",
    "write_inner_titles",
    "write_titles",
]


async def _readable_classes(
    session: AsyncSession, subjects: Mapping[str, Subject]
) -> dict[str, str | None]:
    """Each subject's effective class as the prompt shows it.

    The division already carries the effective class; a Wikidata class is
    shown with its cached label, ``human (wd:Q5)``, never as a bare id.
    """
    values = {s.subject_class for s in subjects.values() if s.subject_class}
    shown = await class_display_names(session, values)
    return {
        sid: (shown.get(s.subject_class, s.subject_class) if s.subject_class else None)
        for sid, s in subjects.items()
    }
