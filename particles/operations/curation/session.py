# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Session model + gesture dispatch (§4).

``build_curation_queue`` is the public entry point: it collects the cards (§1),
scores them (§2), filters out snoozed / affirmed cards, ranks by leverage, and
returns the finite "today's N". ``apply_gesture`` dispatches a card's gesture
onto an **existing** write op — the surface is new, the writes are not.

Snooze / affirm are recorded in the operator event log keyed by the
card's stable ``key``; there is no new suppression table. ``uncited_url`` cards
reuse the existing deposit-suggestion suppression instead (``suggest_deposits``
already excludes those). Undo is the existing event log + the reversible §6.6
status machine — no bespoke undo stack.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import CurationConfig, get_config
from particles.core.conflict_review import is_retired_value, retirement_kind
from particles.core.observer_scope import BeliefScope
from particles.core.schema import (
    Particle,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    ResolutionAction,
)
from particles.core.status import Status, StatusReason
from particles.corpus.store import (
    get_entry_currency,
    get_entry_uri_map,
    get_particle_source_uris,
)
from particles.db import write_transaction
from particles.operations.abstraction import (
    AcceptGather,
    apply_accept,
    gather_accept,
    reject_candidate,
)
from particles.operations.lint.open_inconsistency import (
    open_inconsistency_findings,
    record_sides,
)
from particles.operations.query.effective_confidence import score_effective_confidence
from particles.operations.review import probe_promotions, resolve
from particles.store.curation_snapshot_store import get_snapshot, latest_snapshot
from particles.store.event_store import (
    EventRefKind,
    OperatorEvent,
    OperatorEventType,
    list_events,
    list_events_since,
    record_event,
)
from particles.store.observer_scope_join import (
    lens_may_engage,
    load_attestations,
    load_scopes,
)
from particles.store.particle_store import (
    REPLACEMENT_DEMOTIONS,
    get_particle,
    get_particles_by_ids,
    update_particle_status,
)
from particles.store.relation_store import create_relation, get_all_relations
from particles.store.subject_store import get_subject, get_subject_names

from .cards import (
    ACCEPT_SUBJECT,
    RESOLVE_ACTIONS,
    SUGGESTED_BRIEF_LIMIT,
    UNEXAMINED_MEMBER_GESTURES,
    CardKind,
    ConflictBrief,
    CurationCard,
    ParticleBrief,
    RetiredValueBrief,
    gestures_for,
    group_merge_scope_note,
    is_on_request,
    merge_scope_note,
    resolve_actions_for,
    restatement_scope_note,
    restatement_source_note,
    scope_brief,
    source_gestures,
    unexamined_grounds,
)
from .collect import cards_from_findings, collect_cards, election_ranks, linked_components
from .demotion import build_demotion_brief, restored_as
from .duplicate_groups import (
    ElectionKey,
    GroupRulings,
    cross_subject_counts,
    nodes_of,
    pair_withheld,
    regroup,
    resolve_members,
    sort_key,
    split_reply,
)
from .duplicate_groups import brief_ids as group_brief_ids
from .leverage import _as_utc, contested_ids_from, score_cards
from .reach import apply_reach
from .rulings import record_demotion_ruling, split_pair
from .snapshot import (
    CurationQueueResult,
    QueueSource,
    Resolved,
    collect_and_persist,
    lacks_conflict_cards,
    read_prior,
    stamp_from,
)
from .stitch import apply_stitch_gesture, attach_stake_notes, stitch_card_live
from .suggested import Shown, accept_suggested_subject, source_diagnostic, suggested_among
from .suppression import affirmed_particles, dismissed_members, group_rulings, suppressed_keys
from .unexamined import (
    affirm_members,
    recount_diagnostic,
    retire_members,
    single_member_card,
)

log = logging.getLogger(__name__)

# The gestures whose completion resolves a curation card without necessarily
# changing a belief's status (level 3). Every one of these is
# already recorded by the write op the gesture dispatches onto — this set is
# the read side, not a new obligation.
#
# Deliberately excludes the purely-informational events (BELIEF_MARKED_USEFUL,
# CONSOLIDATION_RUN, PARTICLE_TAGGED): marking a belief useful or tagging it
# does not resolve the finding a card reports, and suppressing on those would
# hide real work.
_RESOLVING_EVENTS: frozenset[OperatorEventType] = frozenset(
    {
        OperatorEventType.PARTICLE_RETRACTED,
        OperatorEventType.PARTICLE_SUPERSEDED,
        OperatorEventType.RELATION_ADDED,
        OperatorEventType.DUPLICATES_MERGED,
        OperatorEventType.REVIEW_RESOLVED,
        OperatorEventType.ABSTRACTION_RESOLVED,
        OperatorEventType.SUBJECT_LINK_CONFIRMED,
        OperatorEventType.DEPOSIT_SUGGESTION_DISMISSED,
        OperatorEventType.SOURCE_RETRACTED,
        # an in-place relink (a per-card assign-subject, or the batch).
        OperatorEventType.SUBJECTS_RELINKED,
        # a page of an unexamined card's members retired.
        OperatorEventType.UNEXAMINED_BELIEFS_RETIRED,
    }
)

# How many of a source card's beliefs the queue briefs: briefing
# every belief of a large source would dominate the queue's cost. The one-card
# lookup briefs them all.
_BATCH_BRIEF_SAMPLE = 5

# Tiebreak within equal leverage — more urgent kinds first. The
# leverage score is always primary; this only orders cards that tie (e.g. the
# zero-signal batch / URL cards among themselves).
_KIND_PRIORITY: dict[CardKind, int] = {
    CardKind.CONTRADICTION: 0,
    CardKind.CONTESTED: 1,
    # the conflict the store has recorded, beside the claims it touches.
    CardKind.INCONSISTENCY: 1,
    CardKind.RETRACTION_CASCADE: 2,
    # the same question as a retraction cascade, asked of an update.
    CardKind.STALE_BASIS: 2,
    CardKind.BROKEN_PROVENANCE: 3,
    CardKind.NO_SUBJECT: 4,
    CardKind.SUBJECTLESS_SOURCE: 4,
    CardKind.STALE: 5,
    CardKind.CONFIDENCE_DECAY: 6,
    CardKind.RECENCY_DECAY: 7,
    # a pending abstraction candidate outranks the housekeeping tail
    # — an operator verdict here changes the projection's population.
    CardKind.PROPOSED_ABSTRACTION: 8,
    # a ruling on a retirement already made; no belief is degraded
    # while it waits, so it sits with the housekeeping tail.
    CardKind.DEMOTION: 9,
    CardKind.FAILED_SNAPSHOTS: 9,
    # The housekeeping tail, beside failed snapshots. Stakes
    # read a belief's reliance and do not apply to a store-wide setting.
    CardKind.RANK_LIFT: 9,
    # a store-wide advisory, beside the rank-lift card.
    CardKind.UPDATE_STARVED: 9,
    # a structural repair; no belief is wrong while it waits.
    CardKind.STRANDED_REGION: 8,
    # a copy of a claim the operator already ruled wrong, beside
    # the other single-belief questions about whether a belief stands.
    CardKind.RETRACTED_RESTATEMENT: 3,
    # whether beliefs many sessions start from are right, beside
    # the other single-belief questions about whether a belief stands.
    CardKind.UNEXAMINED_RELIANCE: 3,
    CardKind.REFUSED_SNAPSHOTS: 9,
    CardKind.DUPLICATE_PAIR: 10,
    CardKind.DUPLICATE_GROUP: 10,
    CardKind.UNCITED_URL: 11,
}

# Session-model gestures available on every card regardless of kind.
_SESSION_GESTURES = frozenset({"snooze", "dismiss"})

# Gestures resolved by a different verb — surfaced (the card shows the resolving
# command) rather than dispatched. ``supersede`` left this set: its
# content arrives as a ``BeliefRevision``, so it dispatches like the others.
_SURFACED: dict[str, str] = {
    # the queue no longer links a batch of beliefs in one gesture.
    "relink": "the queue no longer links a batch; run `particles subjects relink-gated` "
    "to preview one and `--apply` to link it, or apply accept-subject to one belief's "
    "own key",
    "edit": "an edit is a supersession — run `particles curate apply supersede KEY "
    "--content TEXT --reason TEXT --confidence F`",
    "reindex": "run `particles reindex` to re-extract the failed snapshots",
    "retry-refused": "run `particles extract --all-pending --retry-refused` to send the "
    "held sources again",
}


@dataclass(frozen=True)
class BeliefRevision:
    """The operator's replacement belief for the ``supersede`` gesture.

    ``subjects`` empty means inherit the predecessor's subjects by id; otherwise
    it replaces them, each value an existing Subject id or a name for the
    standard resolver. With neither ``source_excerpt`` nor ``corpus_entry_id``
    the gesture's reason is deposited as the successor's source (§4).
    ``confidence`` has no default (§3).
    """

    content: str
    confidence: float
    subjects: list[str] = field(default_factory=list)
    source_excerpt: str | None = None
    corpus_entry_id: str | None = None


async def build_curation_queue(
    session: AsyncSession,
    *,
    limit: int | None = None,
    kind: CardKind | None = None,
    semantic: bool | None = None,
    cards: list[CurationCard] | None = None,
    source: QueueSource = QueueSource.SNAPSHOT,
    dormant: bool = False,
    session_bound: bool = False,
) -> CurationQueueResult:
    """Return the leverage-ranked, finite, snooze-filtered queue.

    Since the expensive *collection* half is served from a persisted
    snapshot and only the cheap *session* half — suppression, belief-status
    re-validation, post-snapshot event suppression, the top-N slice and briefs
    — runs live. The result carries the §5 staleness stamp so a consumer can
    say "as of 03:30" rather than implying freshness it does not have.

    Args:
        session: open DB session.
        limit: cap the returned cards; defaults to ``curation.session_size``.
        kind: restrict to a single ``CardKind``. With none, the kinds in
            ``ON_REQUEST_KINDS``, and the subjectless cards with no suggested
            member, are left out and counted in ``on_request``;
            naming a kind lists every card of it.
        semantic: run the LLM-assisted finders; defaults to ``curation.semantic``.
            Only consulted when a collection is actually built.
        cards: an already-collected card list to rank instead of reading a
            snapshot or running ``collect_cards`` — the pass-4
            reuse, so one (LLM-priced) collection feeds both the census and the
            queue. ``semantic`` is ignored when supplied; the input list is not
            mutated, and no snapshot is read or written.
        source: ``SNAPSHOT`` (default) serves the newest stored collection,
            falling back to a live collection when the store has none — this
            path never writes the cache. ``LIVE`` forces the
            finders to run for this request regardless — what ``--no-snapshot``
            and ``curation.snapshot_enabled: false`` select.
        dormant: return the dormant cards instead of the awake ones,
            in the same order. Empty when the reach rule is not applied,
            since no card is dormant then. Either way ``reach`` on the result
            counts both, and ``open_count`` counts every open card.
        session_bound: return, in place of the queue, one ``no_subject`` card
            for each claim the collection left out of the subject cards as
            reporting only its session's moment, newest first,
            while it is still ACTIVE and subjectless. ``kind`` and ``dormant``
            are not read. ``session_bound`` on the result counts them either
            way.
    """
    cfg = get_config().curation
    use_semantic = cfg.semantic if semantic is None else semantic
    collection, stamp = await _collection_for(
        session, cards=cards, semantic=use_semantic, source=source, cfg=cfg
    )
    if session_bound:
        return await _session_bound_queue(
            session, stamp, cfg.session_size if limit is None else limit
        )
    collection = _without_retired_kinds(collection)
    stamp.cross_subject = cross_subject_counts(collection)

    # the contestedness leverage signal applies to cards of every
    # kind, so it is read off the collection *before* any narrowing.
    if stamp.source == QueueSource.LIVE.value:
        contested_ids = contested_ids_from(collection)
        if kind is not None:
            collection = [c for c in collection if _kind_matches(c, kind)]
        await score_cards(session, collection, contested_ids=contested_ids)
    elif kind is not None:
        # A snapshot's cards are already scored, so narrowing is a plain filter.
        collection = [c for c in collection if _kind_matches(c, kind)]

    stamp.collection_size = len(collection)

    # --- live on every request ------------------------------
    # Level 1: snooze / affirm / dismiss. Free, and never stale.
    suppressed = await _suppressed_keys(session)
    collection = [
        c for c in await _unresolved(session, collection, stamp) if c.key not in suppressed
    ]
    if stamp.session_bound_ids:
        # the count is of claims still left out, read as the
        # listing reads them.
        stamp.session_bound = len(await _session_bound_cards(session, stamp, suppressed=suppressed))

    # a suggestion counts while its belief is still ACTIVE and
    # subjectless, so the card of a belief linked or retired since the build
    # is judged on the suggestions it has left.
    collection = await _live_suggestions(session, collection)
    # an affirmed or retired member leaves its card now, so a card
    # whose members were all ruled on since the build is not counted open.
    collection = await _live_unexamined(session, collection)

    # A card that asks for no decision is listed only when asked for by kind,
    # and so is a subjectless card with no suggested member.
    # The count is taken here, after suppression and member
    # pruning, so it is of cards a ruling has not already closed.
    if kind is None:
        stamp.on_request = dict(
            sorted(Counter(c.kind.value for c in collection if is_on_request(c)).items())
        )
        collection = [c for c in collection if not is_on_request(c)]

    collection.sort(key=queue_order)
    stamp.open_count = len(collection)
    # Reach: one more live level, after suppression and before
    # the slice. A dormant card stays in the collection and opens by key.
    stamp.reach, awake, asleep = await apply_reach(session, collection)
    collection = asleep if dormant else awake
    size = cfg.session_size if limit is None else limit
    # Level 2: belief status. Walked over the ranked list rather than the whole
    # collection, so a dropped card promotes the next real one instead of
    # shortening the session — at a bounded cost of (size + dropped) lookups.
    result = await _take_live_cards(session, collection, size)
    await _attach_particle_briefs(session, result)

    stamp.cards = result
    stamp.count = len(result)
    return stamp


#: What a left-out claim's card says.
SESSION_BOUND_DIAGNOSTIC = (
    "Reports only its session's moment, so no card asks for its subject. "
    "It still has none, and takes every gesture by this key."
)


async def _session_bound_queue(
    session: AsyncSession, stamp: CurationQueueResult, size: int
) -> CurationQueueResult:
    """The claims the collection left out of the subject cards, as one-claim cards (pure read).

    The live checks are :func:`_session_bound_cards`'. ``open_count`` and
    ``collection_size`` count the claims still left out, as a ``kind``
    narrows them, and so does ``session_bound``.
    """
    cards = await _session_bound_cards(session, stamp)
    stamp.collection_size = len(cards)
    stamp.open_count = len(cards)
    stamp.session_bound = len(cards)
    result = cards[:size]
    await _attach_particle_briefs(session, result)
    stamp.cards = result
    stamp.count = len(result)
    return stamp


async def _session_bound_cards(
    session: AsyncSession,
    stamp: CurationQueueResult,
    *,
    only: str | None = None,
    suppressed: set[str] | None = None,
) -> list[CurationCard]:
    """One ``no_subject`` card per claim the build left out that is still left out.

    The build records the claims it left out of the subject cards; this read
    keeps those still ACTIVE and subjectless that no gesture has touched
    since the build and whose key no snooze, dismissal or affirmation hides,
    the levels the queue applies to every card. Newest first. ``only`` keeps
    one claim, for a lookup by key.
    """
    ids = [pid for pid in stamp.session_bound_ids if only is None or pid == only]
    if not ids:
        return []
    if suppressed is None:
        suppressed = await _suppressed_keys(session)
    touched: frozenset[str] = frozenset()
    if stamp.built_at is not None:
        touched = (await _resolved_since(session, stamp.built_at)).particle_ids
    found = await get_particles_by_ids(session, ids)
    live = [
        p
        for pid in ids
        if (p := found.get(pid)) is not None
        and p.status is Status.ACTIVE
        and not p.subject_ids
        and pid not in touched
        and f"{CardKind.NO_SUBJECT.value}:{pid}" not in suppressed
    ]
    live.sort(key=lambda p: (p.asserted_at.replace(tzinfo=None), p.id), reverse=True)
    return [
        CurationCard(
            kind=CardKind.NO_SUBJECT,
            particle_ids=[p.id],
            diagnostic=SESSION_BOUND_DIAGNOSTIC,
            suggested_gestures=gestures_for(CardKind.NO_SUBJECT),
        )
        for p in live
    ]


def queue_order(card: CurationCard) -> tuple[float, int, int, str]:
    """The queue's sort key: leverage, then kind, then exposure, then key.

    Cards of one kind that tie on leverage list the one whose most-exposed
    member was shown to the most sessions first; every other
    kind has no exposures, so its order is unchanged.
    """
    top = max((e.sessions for e in card.exposures.values()), default=0)
    return (-card.leverage, _KIND_PRIORITY.get(card.kind, 99), -top, card.key)


#: The duplicate class: group cards, and the pair cards an older collection holds.
_DUPLICATE_KINDS = frozenset({CardKind.DUPLICATE_GROUP, CardKind.DUPLICATE_PAIR})


def _without_retired_kinds(collection: list[CurationCard]) -> list[CurationCard]:
    """Drop the cards of a kind no build emits any more.

    A collection stored before the batch ``gated_subjects`` card was retired
    still holds one. It is not served: its beliefs are on their own cards
    from the next build, and until then `particles subjects relink-gated`
    links them.
    """
    return [c for c in collection if c.kind is not CardKind.GATED_SUBJECTS]


def _kind_matches(card: CurationCard, kind: CardKind) -> bool:
    """Whether ``card`` is of ``kind``; either duplicate kind selects both."""
    if kind in _DUPLICATE_KINDS:
        return card.kind in _DUPLICATE_KINDS
    return card.kind is kind


async def _unresolved(
    session: AsyncSession, collection: list[CurationCard], stamp: CurationQueueResult
) -> list[CurationCard]:
    """Drop what was resolved after the build; prune a source card's members.

    Level 3 of the staleness ladder: gesture resolutions that are
    not status transitions, such as a merged duplicate, an assigned subject or a
    deposited URL. Every such gesture records an operator event, so anything
    touched after the collection was built is treated as resolved. Skipped on a
    live build (nothing predates it).

    A ``subjectless_source`` card is never hidden by membership: the touched
    beliefs, and the ones a source dismissal names, leave the card, and the
    card goes only when none is left.
    """
    resolved = Resolved()
    if stamp.built_at is not None:
        resolved = await _resolved_since(session, stamp.built_at)
    gone: set[str] = set(resolved.particle_ids)
    if any(c.kind is CardKind.SUBJECTLESS_SOURCE for c in collection):
        gone |= await dismissed_members(session)
    grouping = await _GroupState.read(session, collection)
    out: list[CurationCard] = []
    for card in collection:
        if resolved.covers(card):
            continue
        if card.kind is CardKind.SUBJECTLESS_SOURCE:
            pruned = _without_members(card, gone)
            if pruned is not None:
                out.append(pruned)
            continue
        if card.kind is CardKind.DUPLICATE_GROUP and grouping is not None:
            # links and rulings made since the build apply at once.
            regrouped = await _named_regroup(
                session,
                card,
                active=None,
                linked=grouping.linked,
                rulings=grouping.rulings,
                withheld=grouping.withheld,
            )
            if regrouped is not None:
                out.append(regrouped)
            continue
        out.append(card)
    return out


@dataclass(frozen=True)
class _GroupState:
    """What regrouping a served duplicate group reads."""

    linked: dict[str, frozenset[str]]
    rulings: GroupRulings
    withheld: Callable[[str, str], bool]

    @classmethod
    async def read(cls, session: AsyncSession, cards: list[CurationCard]) -> _GroupState | None:
        """The store's links and rulings, read once; ``None`` with no group card."""
        if not any(c.kind is CardKind.DUPLICATE_GROUP for c in cards):
            return None
        rulings = await group_rulings(session)
        withheld = pair_withheld(await suppressed_keys(session), rulings)
        return cls(await linked_components(session), rulings, withheld)


def _without_members(card: CurationCard, gone: set[str]) -> CurationCard | None:
    """A copy of a source card without ``gone``, or ``None`` when nothing is left.

    Copied rather than edited, so a caller-supplied collection is never mutated.
    """
    kept = [pid for pid in card.particle_ids if pid not in gone]
    if not kept:
        return None
    if len(kept) == len(card.particle_ids):
        return card
    update: dict[str, object] = {"particle_ids": kept}
    if card.exposures:
        update["exposures"] = {pid: e for pid, e in card.exposures.items() if pid in kept}
    if card.suggested_subjects:
        # The beliefs gone took their suggestions with them.
        update["suggested_subjects"] = {
            pid: s for pid, s in card.suggested_subjects.items() if pid in kept
        }
    pruned = card.model_copy(update=update)
    if card.suggested_subjects:
        pruned.diagnostic = source_diagnostic(pruned)
    elif card.kind is CardKind.UNEXAMINED_RELIANCE:
        # the card says how many members it still holds.
        pruned.diagnostic = recount_diagnostic(pruned)
    return pruned


_SUBJECTLESS_KINDS = frozenset({CardKind.NO_SUBJECT, CardKind.SUBJECTLESS_SOURCE})


async def _live_suggestions(
    session: AsyncSession, collection: list[CurationCard]
) -> list[CurationCard]:
    """Keep only the suggestions whose belief is still ACTIVE and subjectless.

    A suggestion is a display of the plan at build time. Whether a subjectless
    card is in the default queue turns on whether it still has one, so each
    suggested belief's status and links are read here, in one query over the
    few beliefs that carry a suggestion. A source card loses the suggested
    members that were linked or retired and is kept while any
    member is left; a lone card whose belief was linked or retired is dropped.
    A card is copied, never edited, so a caller-supplied collection is not
    mutated. No status is re-checked for a member with no suggestion: the
    slice walk does that (:func:`_take_live_cards`).
    """
    carrying = [c for c in collection if c.kind in _SUBJECTLESS_KINDS and c.suggested_subjects]
    if not carrying:
        return collection
    wanted = sorted({pid for c in carrying for pid in c.suggested_ids()})
    found = await get_particles_by_ids(session, wanted)
    stale = {
        pid
        for pid in wanted
        if (p := found.get(pid)) is None or p.status is not Status.ACTIVE or p.subject_ids
    }
    out: list[CurationCard] = []
    for card in collection:
        if card.kind not in _SUBJECTLESS_KINDS or not card.suggested_subjects:
            out.append(card)
            continue
        if card.kind is CardKind.NO_SUBJECT:
            if not stale.intersection(card.particle_ids):
                out.append(card)
            continue
        pruned = _without_members(card, stale)
        if pruned is None:
            continue
        if pruned is card and card.diagnostic != (worded := source_diagnostic(card)):
            # A collection stored before words the count the old way.
            pruned = card.model_copy(update={"diagnostic": worded})
        out.append(pruned)
    return out


async def _live_unexamined(
    session: AsyncSession, collection: list[CurationCard]
) -> list[CurationCard]:
    """Keep only the members still ACTIVE and unaffirmed on each unexamined card.

    The slice walk (:func:`_take_live_cards`) prunes the same way, but it runs
    after ``open_count`` and the reach counts are taken. A stored collection
    whose ``unexamined_reliance`` members were all affirmed or retired since
    the build would otherwise be counted open and awake while the walk serves
    none of it. One status read covers every member, and the affirmations are
    read once. A card is copied, never edited.
    """
    carrying = [c for c in collection if c.kind is CardKind.UNEXAMINED_RELIANCE]
    if not carrying:
        return collection
    affirmed = await affirmed_particles(session)
    found = await get_particles_by_ids(
        session, sorted({pid for c in carrying for pid in c.particle_ids})
    )
    gone = {
        pid
        for c in carrying
        for pid in c.particle_ids
        if (p := found.get(pid)) is None or p.status is not Status.ACTIVE or pid in affirmed
    }
    out: list[CurationCard] = []
    for card in collection:
        if card.kind is not CardKind.UNEXAMINED_RELIANCE:
            out.append(card)
            continue
        pruned = _without_members(card, gone)
        if pruned is not None:
            out.append(pruned)
    return out


async def get_curation_card(session: AsyncSession, key: str) -> CurationCard | None:
    """One open card by its key, with every belief it names briefed.

    Reads the same collection the queue serves and runs the same live checks
    (post-build resolutions and belief status), so it reports what the queue
    would. A snoozed card is still returned: this is a lookup, not the queue.
    An open conflict recorded since the build is returned too, built from its
    record, so a reader who meets it elsewhere can settle it before the next
    build. ``None`` when no live card has that key.
    """
    live = await _live_card(session, key)
    if live is None:
        return None
    await _attach_particle_briefs(session, [live], full=True)
    return live


async def _live_card(session: AsyncSession, key: str) -> CurationCard | None:
    """The open card with ``key`` as the queue would serve it, without its briefs."""
    cfg = get_config().curation
    collection, stamp = await _collection_for(
        session, cards=None, semantic=cfg.semantic, source=QueueSource.SNAPSHOT, cfg=cfg
    )
    candidates = [c for c in _without_retired_kinds(collection) if c.key == key]
    if not candidates and key.startswith(f"{CardKind.DUPLICATE_GROUP.value}:"):
        # A link or ruling since the build can hand a group to a new survivor,
        # and the queue serves it under that key: look among the
        # stored groups that hold the claim, and keep the one now keyed so.
        survivor = key.split(":", 1)[1]
        candidates = [
            c
            for c in collection
            if c.kind is CardKind.DUPLICATE_GROUP and survivor in c.particle_ids
        ]
    if not candidates and key.startswith(f"{CardKind.INCONSISTENCY.value}:"):
        candidates = await _conflict_card_for(session, key.split(":", 1)[1])
    if not candidates and key.startswith(f"{CardKind.NO_SUBJECT.value}:"):
        # A claim the build left out of the subject cards opens by its key;
        # a lookup returns a snoozed card, as above.
        left_out = await _session_bound_cards(
            session, stamp, only=key.split(":", 1)[1], suppressed=set()
        )
        if left_out:
            await score_cards(session, left_out, contested_ids=set())
            return left_out[0]
    matches = await _live_suggestions(session, await _unresolved(session, candidates, stamp))
    live = [c for c in await _take_live_cards(session, matches, len(matches)) if c.key == key]
    return live[0] if live else None


async def _conflict_card_for(session: AsyncSession, record_id: str) -> list[CurationCard]:
    """The card of one open conflict the collection does not hold.

    A record written since the build has no stored card until the next one. Its
    card needs only the record and its members, so the lookup builds it here,
    scored as the build would score it. Empty when the id names no open record.
    """
    record = await get_particle(session, record_id)
    if record is None or record.status is not Status.INCONSISTENCY:
        return []
    cards = cards_from_findings(await open_inconsistency_findings(session, [record]))
    await score_cards(session, cards, contested_ids=contested_ids_from(cards))
    return cards


async def _collection_for(
    session: AsyncSession,
    *,
    cards: list[CurationCard] | None,
    semantic: bool,
    source: QueueSource,
    cfg: CurationConfig,
) -> tuple[list[CurationCard], CurationQueueResult]:
    """Resolve the collection to rank, plus its staleness stamp."""
    if cards is not None:
        # Caller-supplied (pass 4): rank exactly what we were given.
        return list(cards), CurationQueueResult(source=QueueSource.LIVE.value, semantic=semantic)

    if source is QueueSource.LIVE or not cfg.snapshot_enabled:
        withheld: dict[str, int | None] = {}
        bound: list[str] = []
        collected = await collect_cards(
            session, semantic=semantic, withheld=withheld, session_bound=bound
        )
        return collected, CurationQueueResult(
            source=QueueSource.LIVE.value,
            semantic=semantic,
            withheld=withheld,
            session_bound=len(bound),
            session_bound_ids=bound,
        )

    row = await latest_snapshot(session)
    if row is not None:
        prior = read_prior(row)
        stored = list(prior.cards)
        if lacks_conflict_cards(row):
            # a collection built before open conflicts had their own
            # cards is served with them added from the cheap status scan, until
            # the next build writes the current format.
            conflicts = cards_from_findings(await open_inconsistency_findings(session))
            await score_cards(session, conflicts, contested_ids=contested_ids_from(conflicts))
            stored += conflicts
        return stored, stamp_from(
            row,
            kind_as_of=prior.kind_as_of,
            withheld=prior.withheld,
            episode=prior.episode,
            session_bound=prior.session_bound,
        )

    # Cold start: no snapshot yet, so collect live and serve
    # that — correct, just slow, exactly as before this ADR.
    #
    # **This path deliberately does not write.** Populating the cache here would
    # make a read verb commit, and a read that commits is a surprise: it would
    # end the caller's transaction under them (`GET /curation` holds a plain
    # `SessionDep`, and the CLI a `session_scope`), turning an incidental cache
    # fill into a durability boundary neither caller asked for. The cache is
    # filled by the two paths that are already writes — the nightly
    # cycle, and the explicit `--refresh` / `POST /curation/rebuild` — so the
    # read path stays a read.
    cold: dict[str, int | None] = {}
    cold_bound: list[str] = []
    collected = await collect_cards(
        session, semantic=semantic, withheld=cold, session_bound=cold_bound
    )
    return collected, CurationQueueResult(
        source=QueueSource.LIVE.value,
        semantic=semantic,
        withheld=cold,
        session_bound=len(cold_bound),
        session_bound_ids=cold_bound,
    )


async def rebuild_curation_snapshot(
    session: AsyncSession, *, semantic: bool | None = None
) -> CurationQueueResult:
    """Force a store-wide rebuild of the persisted collection.

    The operator's explicit refresh — `POST /curation/rebuild` and
    `particles curate --refresh`. Synchronous by design: it does not make the
    queue fast, and the surfaces that call it already have an honest loading
    state, so a job runtime buys nothing here.

    Returns the new stamp with no cards attached; the caller re-reads the queue.
    Commits, because the snapshot is the point of the call.
    """
    cfg = get_config().curation
    use_semantic = cfg.semantic if semantic is None else semantic
    merged, snapshot_id = await collect_and_persist(session, semantic=use_semantic)
    await session.commit()
    row = await get_snapshot(session, snapshot_id)
    if row is None:  # pragma: no cover — just written
        return CurationQueueResult(source=QueueSource.LIVE.value, semantic=use_semantic)
    stamp = stamp_from(row)
    stamp.collection_size = len(merged)
    stamp.cross_subject = cross_subject_counts(merged)
    return stamp


async def _resolved_since(session: AsyncSession, built_at: datetime) -> Resolved:
    """What an operator resolved after the collection was built.

    Level 3 of the staleness ladder. A snapshot cannot know about a merge, a
    subject assignment or a deposit that happened at 09:00 — but the operator
    event log does, because every resolving gesture records one. URL cards
    suppress by key (they carry no particle, and reuse the deposit-suggestion
    path already built for them), while belief cards suppress by
    *membership* — a card is keyed by kind plus its sorted particle ids, so the
    key cannot be reconstructed from an event ref alone, but "does this card
    name a touched belief?" answers the same question for every kind at once.
    Conflict cards are the exception, matched by record (``Resolved.covers``).

    Deliberately over-suppresses rather than under-suppresses: a belief touched
    for an unrelated reason costs the operator one card that reappears after the
    next build, whereas showing a card the operator already handled is the exact
    failure this section exists to prevent.
    """
    return Resolved.union(r for _, r in await _resolutions_since(session, built_at))


async def _resolutions_since(
    session: AsyncSession, since: datetime
) -> list[tuple[datetime, Resolved]]:
    """Each resolving event after ``since``, with when it happened.

    The per-event form of :func:`_resolved_since`: the carry-forward rule
    needs each event's time, to drop only a carried card that a
    resolution postdates.
    """
    out: list[tuple[datetime, Resolved]] = []
    for ev in await list_events_since(session, since=since, event_types=_RESOLVING_EVENTS):
        refs = [ref.ref_id for ref in ev.refs if ref.ref_kind is EventRefKind.PARTICLE]
        payload = ev.payload or {}
        records: frozenset[str] = frozenset()
        if ev.event_type is OperatorEventType.REVIEW_RESOLVED and payload.get("action") != "DEFER":
            # The record is the event's first ref; members are never records,
            # so membership in the whole ref set identifies it.
            records = frozenset(refs)
        keys: set[str] = set()
        url = payload.get("canonical_url")
        if isinstance(url, str):
            keys.add(f"uncited_url:{url}")
        candidate = payload.get("candidate_event_id")
        if ev.event_type is OperatorEventType.ABSTRACTION_RESOLVED and isinstance(candidate, str):
            # The ruling names its candidate, never the card's premises:
            # a reject refs nothing and an accept refs the new
            # belief, so the card is matched by its key.
            keys.add(f"{CardKind.PROPOSED_ABSTRACTION.value}:{candidate}")
        out.append((_as_utc(ev.occurred_at), Resolved(frozenset(keys), frozenset(refs), records)))
    return out


async def _take_live_cards(
    session: AsyncSession, ranked: list[CurationCard], size: int
) -> list[CurationCard]:
    """The top ``size`` cards whose beliefs are still ACTIVE (level 2).

    A snapshot can name a belief that was retracted or superseded since it was
    built. Rather than serving a card the operator already resolved (or worse,
    one whose gesture would now fail), each candidate's particles are checked
    as the list is walked, and a dropped card promotes the next one. Cards with
    no particles (``uncited_url`` / ``failed_snapshots``) pass through.
    """
    out: list[CurationCard] = []
    affirmed: set[str] | None = None
    for card in ranked:
        if len(out) >= size:
            break
        if card.kind is CardKind.UNEXAMINED_RELIANCE:
            # an affirmed or retired member leaves the card, not
            # the card the queue; the card goes with its last member.
            if affirmed is None:
                affirmed = await affirmed_particles(session)
            members = await get_particles_by_ids(session, card.particle_ids)
            active = {
                pid
                for pid, p in members.items()
                if p.status is Status.ACTIVE and pid not in affirmed
            }
            pruned = _without_members(card, set(card.particle_ids) - active)
            if pruned is not None:
                out.append(pruned)
            continue
        if card.kind is CardKind.INCONSISTENCY:
            # live while the record is open, whatever its members'
            # statuses. Reading the record's own status catches every closing
            # path (review, the second-reading close, a lapse).
            record = await get_particle(session, card.inconsistency_id or "")
            if record is not None and record.status is Status.INCONSISTENCY:
                out.append(card)
            continue
        if card.kind is CardKind.DEMOTION:
            # the retired claim is never ACTIVE. The card is live
            # while the retirement stands and its replacement is ACTIVE.
            if await _demotion_live(session, card):
                out.append(card)
            continue
        if card.kind is CardKind.RETRACTED_RESTATEMENT:
            # live while the copy is ACTIVE and the claim it
            # restates is still retracted.
            if await _restatement_live(session, card):
                out.append(card)
            continue
        if card.kind is CardKind.SUBJECTLESS_SOURCE:
            # a retired member leaves the card, not the card the queue.
            members = await get_particles_by_ids(session, card.particle_ids)
            active = {pid for pid, p in members.items() if p.status is Status.ACTIVE}
            pruned = _without_members(card, set(card.particle_ids) - active)
            if pruned is not None:
                out.append(pruned)
            continue
        if card.kind is CardKind.STRANDED_REGION:
            # live while a candidate is still open.
            live_region = await stitch_card_live(session, card)
            if live_region is not None:
                out.append(live_region)
            continue
        if card.kind is CardKind.DUPLICATE_GROUP:
            # a retired member leaves the group, not the group the queue.
            live = await _live_group(session, card)
            if live is not None:
                out.append(live)
            continue
        if not card.particle_ids:
            out.append(card)
            continue
        alive = True
        for pid in card.particle_ids:
            target = await get_particle(session, pid)
            if target is None or target.status is not Status.ACTIVE:
                alive = False
                break
        if alive:
            out.append(card)
    return out


async def _named_regroup(
    session: AsyncSession,
    card: CurationCard,
    *,
    active: set[str] | None,
    linked: Mapping[str, frozenset[str]],
    rulings: GroupRulings,
    rank: Mapping[str, ElectionKey] | None = None,
    withheld: Callable[[str, str], bool] | None = None,
) -> CurationCard | None:
    """``regroup``, with a changed card's subjects named in its diagnostic.

    Subjects and names are read only for a card the regroup changed, so
    serving an unchanged group costs no lookup. A changed card holds every
    Subject its members are linked to.
    """

    def run(
        names: Mapping[str, str] | None = None, subjects: Mapping[str, list[str]] | None = None
    ) -> CurationCard | None:
        return regroup(
            card,
            active=active,
            linked=linked,
            rulings=rulings,
            rank=rank,
            withheld=withheld,
            subject_names=names,
            subjects=subjects,
        )

    regrouped = run()
    if regrouped is None or regrouped is card:
        return regrouped
    members = await get_particles_by_ids(session, card.particle_ids)
    subjects = {pid: list(p.subject_ids) for pid, p in members.items()}
    regrouped = run(subjects=subjects)
    if regrouped is None or regrouped is card:
        return regrouped
    names = await get_subject_names(session, regrouped.subject_ids[:2])
    return run(names, subjects)


async def _live_group(session: AsyncSession, card: CurationCard) -> CurationCard | None:
    """A group card regrouped over its ACTIVE members, or ``None``.

    When the survivor itself has left ACTIVE, the remaining members' election
    keys decide which component stands, so the card takes its new key.
    """
    members = await get_particles_by_ids(session, card.particle_ids)
    active = {pid for pid, p in members.items() if p.status is Status.ACTIVE}
    if active >= set(card.particle_ids):
        return card
    rank = None
    if card.survivor_id not in active:
        rank = await election_ranks(session, sorted(active))
    state = await _GroupState.read(session, [card])
    assert state is not None  # the card is a group
    return await _named_regroup(
        session,
        card,
        active=active,
        linked=state.linked,
        rulings=state.rulings,
        rank=rank,
        withheld=state.withheld,
    )


async def _demotion_live(session: AsyncSession, card: CurationCard) -> bool:
    """A demotion card is live while the retirement stands and its replacement is ACTIVE."""
    if len(card.particle_ids) != 2:
        return False
    retired = await get_particle(session, card.particle_ids[0])
    replacement = await get_particle(session, card.particle_ids[1])
    stands = (
        retired is not None
        and replacement is not None
        and retired.status is not Status.ACTIVE
        and retired.status_reason in REPLACEMENT_DEMOTIONS
        and replacement.status is Status.ACTIVE
    )
    # A restore answers the card whatever it leaves the retired
    # row's reason as: the claim is back as its successor.
    return stands and retired is not None and await restored_as(session, retired.id) is None


async def _restatement_live(session: AsyncSession, card: CurationCard) -> bool:
    """A restatement card is live while its belief is ACTIVE and its anchor RETRACTED."""
    if len(card.particle_ids) != 2:
        return False
    copy = await get_particle(session, card.particle_ids[0])
    anchor = await get_particle(session, card.particle_ids[1])
    return (
        copy is not None
        and anchor is not None
        and copy.status is Status.ACTIVE
        and anchor.status is Status.RETRACTED
    )


async def _attach_particle_briefs(
    session: AsyncSession, cards: list[CurationCard], *, full: bool = False
) -> None:
    """Populate each card's ``particles`` (and ``conflict``) with compact briefs.

    One pass over the union of every (already-sliced) card's ``particle_ids``
    plus, for a card backed by an INCONSISTENCY, the record's claims A and B —
    each referenced particle and subject is loaded once — so a client can judge
    a card (which of a duplicate pair to keep, which side of a conflict is
    right) without a per-id ``particles particle show`` round-trip.
    ``effective_confidence`` is scored exactly as the query path does
    (``score_effective_confidence``), so the feed and a query cannot disagree.
    Cards with no particle (uncited_url / failed_snapshots) keep the empty
    default.

    On a rescoped store each brief also carries the belief's observer scope,
    and a duplicate pair whose sides are in view for different projects says
    what a merge would do to that. This is display only: curation
    stays observer-blind, so the scope filters no card and moves no leverage.

    A retire or merge card whose belief alone holds on a region with an open
    stitch card also gets its stake line, display only.
    """
    await attach_stake_notes(session, cards)
    sides: dict[str, tuple[list[str], list[str]]] = {}
    retired_values: set[str] = set()
    for card in cards:
        if card.inconsistency_id and card.inconsistency_id not in sides:
            record = await get_particle(session, card.inconsistency_id)
            if record is not None:
                sides[card.inconsistency_id] = record_sides(record)
                if is_retired_value(record):
                    retired_values.add(record.id)

    ids = {pid for c in cards for pid in _brief_ids(c, full=full)}
    ids |= {pid for a, b in sides.values() for pid in a + b}
    if not ids:
        return

    particles: dict[str, Particle] = {}
    for pid in ids:
        p = await get_particle(session, pid)
        if p is not None:
            particles[pid] = p
    if not particles:
        return

    eff = await score_effective_confidence(session, list(particles.values()), populate_cache=True)
    sources = await get_particle_source_uris(session, list(particles.values()))
    labels: dict[str, str] = {}
    for p in particles.values():
        for sid in p.subject_ids:
            if sid not in labels:
                subject = await get_subject(session, sid)
                if subject is not None:
                    labels[sid] = subject.canonical_name
    scopes = await _observer_scopes(session, list(particles.values()))

    def brief(pid: str | None) -> ParticleBrief | None:
        p = particles.get(pid) if pid is not None else None
        if p is None:
            return None
        return ParticleBrief(
            particle_id=p.id,
            content=p.content,
            subject_labels=[labels[s] for s in p.subject_ids if s in labels],
            effective_confidence=eff.get(p.id, p.confidence.value),
            status=p.status.value,
            status_reason=p.status_reason.value if p.status_reason is not None else None,
            source_uri=sources.get(p.id),
            asserted_at=p.asserted_at,
            observer_scope=(scope_brief(scopes[p.id]) if p.id in scopes else None),
        )

    for card in cards:
        card.particles = [b for pid in _brief_ids(card, full=full) if (b := brief(pid)) is not None]
        if card.suggested_subjects:
            # a belief that still has no subject carries what the
            # relink would link it to. Each brief is built per card, so the
            # same belief on two cards never shares a list.
            for b in card.particles:
                if not b.subject_labels:
                    b.suggested_subjects = list(card.suggested_subjects.get(b.particle_id, ()))
        if card.exposures:
            # each member's exposure, and what a gesture rests on.
            window = get_config().curation.reach.window_days
            for b in card.particles:
                if (exp := card.exposures.get(b.particle_id)) is not None:
                    b.exposure_sessions = exp.sessions
                    b.last_exposed_at = exp.last_at
                    b.grounds = unexamined_grounds(exp, window_days=window)
        if card.kind is CardKind.SUBJECTLESS_SOURCE:
            # dismiss is offered where the members it names are listed.
            card.suggested_gestures = source_gestures(card, full=full)
        if card.kind is CardKind.DUPLICATE_PAIR:
            card.scope_note = _merge_note(card, particles, scopes)
        elif card.kind is CardKind.DUPLICATE_GROUP:
            card.scope_note = _group_merge_note(card, particles, scopes)
        elif card.kind is CardKind.RETRACTED_RESTATEMENT:
            card.scope_note = _restatement_scope_note(card, scopes)
            if len(card.particle_ids) == 2:
                card.source_note = await _restatement_source_note(
                    session, particles.get(card.particle_ids[0])
                )
        elif card.kind is CardKind.DEMOTION and len(card.particle_ids) == 2:
            # A collection stored before a gesture was added still lists the
            # old set, so the served card takes the kind's current one.
            card.suggested_gestures = gestures_for(CardKind.DEMOTION)
            demoted, replacing = (particles.get(pid) for pid in card.particle_ids)
            if demoted is not None and replacing is not None:
                card.demotion = await build_demotion_brief(session, demoted, replacing)
        if card.inconsistency_id is None or card.inconsistency_id not in sides:
            continue
        a_side, b_side = sides[card.inconsistency_id]
        a_id = a_side[0] if a_side else None
        b_id = b_side[0] if b_side else None
        card.conflict = ConflictBrief(
            inconsistency_id=card.inconsistency_id,
            a=brief(a_id),
            b=brief(b_id),
            further_a=[x for pid in a_side[1:] if (x := brief(pid)) is not None],
            further_b=[x for pid in b_side[1:] if (x := brief(pid)) is not None],
        )
        if card.kind is CardKind.INCONSISTENCY:
            # offer only the actions that can do what they say.
            retired = card.inconsistency_id in retired_values
            claim_a = particles.get(a_id) if a_id else None
            card.resolve_actions = resolve_actions_for(
                claim_a,
                particles.get(b_id) if b_id else None,
                retired_value=retired,
            )
            if retired:
                card.retired_value = await _retired_value_brief(
                    session, claim_a, sources.get(b_id) if b_id else None
                )


# The operator event that retires a claim, by how it was retired.
_RETIRING_EVENT: dict[str, OperatorEventType] = {
    "retracted": OperatorEventType.PARTICLE_RETRACTED,
    "superseded": OperatorEventType.PARTICLE_SUPERSEDED,
    "reviewed": OperatorEventType.REVIEW_RESOLVED,
}


async def _retired_value_brief(
    session: AsyncSession, claim_a: Particle | None, restated_by: str | None
) -> RetiredValueBrief:
    """What a retired-value card says: how, when and why A was retired.

    The date and reason come from the newest event of the retiring kind that
    names claim A. For a lost review that is the newest PREFER review: a
    DEFER, or a BOTH_VALID ruling on another record A sits in, also names A
    and retires nothing. A claim retired by a path that wrote no such event
    keeps the card's wording without them.
    """
    kind = retirement_kind(claim_a)
    brief = RetiredValueBrief(retirement=kind, restated_by=restated_by)
    if claim_a is None or kind is None:
        return brief
    events = await list_events(
        session,
        ref_kind=EventRefKind.PARTICLE,
        ref_id=claim_a.id,
        event_type=_RETIRING_EVENT[kind],
        limit=1 if kind != "reviewed" else 50,
    )
    if kind == "reviewed":
        events = [e for e in events if (e.payload or {}).get("action") in _DEMOTING_REVIEWS]
    if not events and kind == "retracted":
        # A page of retired unexamined beliefs is a retraction too.
        events = await list_events(
            session,
            ref_kind=EventRefKind.PARTICLE,
            ref_id=claim_a.id,
            event_type=OperatorEventType.UNEXAMINED_BELIEFS_RETIRED,
            limit=1,
        )
    if events:
        brief.retired_at = _as_utc(events[0].occurred_at)
        brief.reason = events[0].reason
    return brief


# The review actions that demote a claim; the others leave it as it is.
_DEMOTING_REVIEWS = frozenset({ResolutionAction.PREFER_A.value, ResolutionAction.PREFER_B.value})


async def _observer_scopes(
    session: AsyncSession, particles: list[Particle]
) -> dict[str, BeliefScope]:
    """Each briefed belief's observer scope, widenings included, in one batch.

    Empty on a store that was never rescoped, where no project lens engages,
    so its cards render as they did before observer scope existed.
    """
    if not await lens_may_engage(session):
        return {}
    return await load_scopes(session, particles)


def _merge_note(
    card: CurationCard, particles: dict[str, Particle], scopes: dict[str, BeliefScope]
) -> str | None:
    """What merging a duplicate pair does to its observer scope (``merge_scope_note``)."""
    if len(card.particle_ids) != 2:
        return None
    pair = [particles.get(pid) for pid in card.particle_ids]
    if any(p is None or p.id not in scopes or _is_derived(p) for p in pair):
        return None
    a, b = (scopes[p.id] for p in pair if p is not None)
    return merge_scope_note(a, b)


def _group_merge_note(
    card: CurationCard, particles: dict[str, Particle], scopes: dict[str, BeliefScope]
) -> str | None:
    """What linking a duplicate group does to its observer scope.

    Read over every member, so it is written only where every member is
    briefed: a group of ten or fewer, or the full view of a larger one. A
    derived or unscoped member leaves it unwritten, as for a pair.
    """
    members = [particles.get(pid) for pid in card.particle_ids]
    if any(p is None or p.id not in scopes or _is_derived(p) for p in members):
        return None
    return group_merge_scope_note([scopes[p.id] for p in members if p is not None])


def _restatement_scope_note(card: CurationCard, scopes: dict[str, BeliefScope]) -> str | None:
    """Where the retracted claim came from, when that differs from where its copy is in view.

    Display only: the finder is observer-blind, and a claim
    retracted in one project may still hold in another, which the operator
    judges. ``None`` on a store never rescoped, or when the two scopes agree.
    """
    if len(card.particle_ids) != 2:
        return None
    copy_id, anchor_id = card.particle_ids
    if copy_id not in scopes or anchor_id not in scopes:
        return None
    return restatement_scope_note(copy=scopes[copy_id], retracted=scopes[anchor_id])


async def _restatement_source_note(session: AsyncSession, copy: Particle | None) -> str | None:
    """The changeable sources that currently state a restatement's copy, when any does.

    A retraction changes the belief, never its source: a ``MUTABLE`` source
    that still states the claim keeps it in the corpus, and a later change to
    that source can extract it again. Read from the entries that attest the
    copy now, not from its first source, which may since have
    dropped the claim. A source that cannot change (a transcript, an archived
    page) is not named: nothing re-extracts it. ``None`` when no changeable
    source states the copy.
    """
    if copy is None:
        return None
    graph = await load_attestations(session, [copy])
    attestation = graph.sourced.get(copy.id)
    if attestation is None or not attestation.now:
        return None
    currency = await get_entry_currency(session, attestation.now)
    changeable = {e for e in attestation.now if (c := currency.get(e)) is not None and c.mutable}
    if not changeable:
        return None
    uris = await get_entry_uri_map(session, changeable)
    return restatement_source_note(sorted({u for u in uris.values() if u}))


def _is_derived(p: Particle) -> bool:
    """A derived belief takes the meet of its premises, which a merge leaves alone."""
    return any(r.type is ProvenanceRefType.PARTICLE for r in p.provenance)


def _brief_ids(card: CurationCard, *, full: bool = False) -> list[str]:
    """The beliefs a card is briefed with: all of them, or a source card's sample.

    A source card with a suggested member is briefed with those members and no
    other, up to ``SUGGESTED_BRIEF_LIMIT``. One with none is
    listed only on request and keeps the head of its own order as its sample.
    ``full`` briefs every belief in the card's order: the
    one-card lookup (:func:`get_curation_card`) that reaches the others.
    """
    if not full and card.kind is CardKind.SUBJECTLESS_SOURCE:
        suggested = card.suggested_ids()
        if suggested:
            return suggested[:SUGGESTED_BRIEF_LIMIT]
        return card.particle_ids[:_BATCH_BRIEF_SAMPLE]
    if card.kind is CardKind.DUPLICATE_GROUP:
        return group_brief_ids(card, full=full)
    if not full and card.kind is CardKind.UNEXAMINED_RELIANCE:
        # the queue briefs the most-exposed members, the one-card
        # read every member; an affirm or retire covers only members briefed.
        return card.particle_ids[:_BATCH_BRIEF_SAMPLE]
    return card.particle_ids


async def _suppressed_keys(session: AsyncSession) -> set[str]:
    """The card keys hidden by an unexpired snooze or a standing affirmation."""
    return await suppressed_keys(session)


def _particle_refs(card: CurationCard) -> list[tuple[EventRefKind, str]]:
    ids = list(card.particle_ids)
    if card.kind is CardKind.INCONSISTENCY and card.inconsistency_id:
        # A conflict card's subject is its record.
        ids = [card.inconsistency_id, *(pid for pid in ids if pid != card.inconsistency_id)]
    return [(EventRefKind.PARTICLE, pid) for pid in ids]


async def apply_gesture(
    session: AsyncSession,
    card: CurationCard,
    gesture: str,
    *,
    store: str = "default",
    actor: str = "curate",
    reason: str | None = None,
    days: int | None = None,
    subject: str | None = None,
    revision: BeliefRevision | None = None,
    action: str | None = None,
    note: str | None = None,
    members: list[str] | None = None,
    keep: str | None = None,
    replacement: str | None = None,
    shown: list[Shown] | None = None,
    accept_gather: AcceptGather | None = None,
) -> str:
    """Dispatch a card's gesture onto an existing write op.

    Executes affirm / snooze / dismiss / retract / merge / deposit /
    assign-subject / accept-subject / accept / reject, supersede from the operator's
    ``revision``, and resolve with the review ``action`` and an
    optional ``note``; the gestures another verb resolves (edit / reindex) are
    *surfaced* with the resolving command rather than dispatched. ``subject``
    carries the resolved Subject id or a subject name for the
    ``assign-subject`` gesture. Does not commit — the caller owns
    the transaction, except that ``resolve`` runs ``review.resolve``, which
    commits its own work. Returns a human-readable result line.

    On a ``duplicate_group`` card ``merge``, ``split`` and a
    permanent ``dismiss`` rule on the ``members`` named (ids, unique id
    prefixes, or ``all`` on a group of ten or fewer); ``keep`` names the hub a
    ``merge`` links the others to.

    On a ``demotion`` card ``restore`` returns the retired claim through
    ``restore_retirement``; ``replacement`` is its ruling on the
    replacing claim, ``wrong`` or ``holds``, and has no default.

    On a ``no_subject`` card ``accept-subject`` links the belief to the
    subjects the store's relink recovers for it. ``shown`` is
    the suggestion a client displayed; when given and no longer what the store
    would link, the gesture writes nothing and raises ``SuggestionMoved``.

    On a ``proposed_abstraction`` card ``accept`` runs the reconciliation's
    embedding and model probes. A caller that holds the store's writer lock
    runs :func:`gather_abstraction_accept` before it and passes the result as
    ``accept_gather``, so the lock covers the write alone.
    """
    g = gesture.lower()
    if card.kind is CardKind.INCONSISTENCY:
        if g == "comment":
            # The resolving gesture's earlier name, kept as an alias.
            g = "resolve"
        if g in ("affirm", "dismiss"):
            raise ValueError(
                f"An open conflict cannot be hidden for good while it stays open ({g}). "
                "Resolve it instead: BOTH_VALID if the claims do not really conflict, "
                "DISCARD if neither is worth keeping. Snooze it to decide later."
            )
    offers_accept = g == ACCEPT_SUBJECT and card.kind is CardKind.NO_SUBJECT
    if g not in _SESSION_GESTURES and g not in card.suggested_gestures and not offers_accept:
        offered = ", ".join(card.suggested_gestures)
        raise ValueError(
            f"Card {card.kind.value} does not offer gesture {g!r} (offered: {offered})."
        )

    if g in _SURFACED:
        raise ValueError(f"Gesture {g!r}: {_SURFACED[g]}.")
    if card.kind is CardKind.DUPLICATE_GROUP:
        if g == "merge":
            return await _merge_group(session, card, members=members, keep=keep, actor=actor)
        if g == "split" or (g == "dismiss" and days is None):
            return await _rule_group(session, card, g, members=members, actor=actor)
    elif card.kind is CardKind.STRANDED_REGION and (
        g in ("merge-subjects", "link-subject", "separate") or (g == "dismiss" and days is None)
    ):
        # a permanent dismissal of a stitch card is its
        # ``separate``, so a new subject in the region brings it back.
        if keep or (members is not None and len(members) > 1):
            raise ValueError("A stitch card takes one candidate in --members, and no --keep.")
        return await apply_stitch_gesture(
            session,
            card,
            "separate" if g == "dismiss" else g,
            candidate=members[0] if members else None,
            actor=actor,
            store=store,
        )
    elif card.kind is CardKind.UNEXAMINED_RELIANCE and g in UNEXAMINED_MEMBER_GESTURES:
        if keep:
            raise ValueError("--keep applies only to a duplicate_group card.")
        return await _unexamined_gesture(
            session,
            card,
            g,
            members=members,
            actor=actor,
            store=store,
            reason=reason,
            revision=revision,
        )
    elif members or keep:
        raise ValueError(
            "--members applies only to a duplicate_group or unexamined_reliance card, "
            "and --keep only to a duplicate_group card."
        )

    match g:
        case "affirm":
            await record_event(
                session,
                actor=actor,
                event_type=OperatorEventType.BELIEF_AFFIRMED,
                refs=_particle_refs(card),
                payload={"card_key": card.key, "kind": card.kind.value},
            )
            line = f"Affirmed — {card.key} will not resurface."
            return await _with_ruling(session, card, g, line, actor=actor, store=store)

        case "snooze":
            return await _snooze(session, card, actor=actor, days=days, permanent=False)

        case "dismiss":
            line = await _snooze(session, card, actor=actor, days=days, permanent=days is None)
            return await _with_ruling(session, card, g, line, actor=actor, store=store)

        case "retract":
            return await _retract(session, card, actor=actor, reason=reason)

        case "merge":
            return await _merge(session, card)

        case "deposit":
            return await _deposit(session, card, actor=actor)

        case "assign-subject":
            return await _assign_subject(session, card, actor=actor, store=store, subject=subject)

        case "accept-subject":
            return await _accept_subject(session, card, actor=actor, store=store, shown=shown)

        case "supersede":
            return await _supersede(
                session, card, actor=actor, store=store, reason=reason, revision=revision
            )

        case "accept":
            return await _accept_abstraction(session, card, actor=actor, gathered=accept_gather)

        case "reject":
            return await _reject_abstraction(session, card, actor=actor, reason=reason)

        case "resolve":
            return await _resolve(session, card, actor=actor, action=action, note=note)

        case "restore":
            return await _restore(session, card, actor=actor, store=store, ruling=replacement)

    raise ValueError(f"Unknown gesture {g!r}.")


async def served_unexamined(session: AsyncSession, key: str) -> CurationCard:
    """The ``unexamined_reliance`` card the queue serves under ``key``.

    A gesture's members are checked against this card, never against a card
    rebuilt from the key alone. Raises ``ValueError`` when no live card has it.
    """
    served = await _live_card(session, key)
    if served is None or served.kind is not CardKind.UNEXAMINED_RELIANCE:
        raise ValueError(f"No open card {key!r}: its members were ruled on or it left the queue.")
    return served


async def _unexamined_gesture(
    session: AsyncSession,
    card: CurationCard,
    g: str,
    *,
    members: list[str] | None,
    actor: str,
    store: str,
    reason: str | None,
    revision: BeliefRevision | None,
) -> str:
    """Dispatch a member-scoped gesture of an ``unexamined_reliance`` card (§3).

    A card rebuilt from its key carries no members, so they are read from the
    card the queue serves. A caller holding a write lock reads the served card
    first (:func:`served_unexamined`) and passes it, so the lock covers the
    write alone.
    """
    served = card if card.particle_ids else await served_unexamined(session, card.key)
    if g == "affirm":
        return await affirm_members(session, served, members, actor=actor)
    if g == "retire":
        return await retire_members(session, served, members, reason=reason, actor=actor)
    one = single_member_card(served, members)
    if g == "retract":
        return await _retract(session, one, actor=actor, reason=reason)
    return await _supersede(
        session, one, actor=actor, store=store, reason=reason, revision=revision
    )


async def _restore(
    session: AsyncSession, card: CurationCard, *, actor: str, store: str, ruling: str | None
) -> str:
    """Restore a demotion card's retired claim under the operator's ruling."""
    # Deferred: retirement_restore imports this package's rulings module, so a
    # module-top import here would close the cycle (cycle break).
    from particles.operations.retirement_restore import (
        RULINGS,
        RestoreRefused,
        restore_retirement,
    )

    if ruling not in RULINGS:
        raise ValueError(
            "restore needs --replacement wrong (the replacement is retracted) or "
            "--replacement holds (both claims stay active)."
        )
    pair = split_pair(list((await get_particles_by_ids(session, card.particle_ids)).values()))
    if pair is None or pair[1].status is not Status.ACTIVE:
        # A key sorts its ids, so a pair whose replacement has itself been
        # retired cannot say which claim the card asked about.
        raise ValueError(
            f"{card.key} no longer names a retired claim and its active replacement. "
            "Restore one claim by id with `particles particle restore`."
        )
    try:
        outcome = await restore_retirement(session, pair[0].id, ruling, actor=actor, store=store)
    except RestoreRefused as exc:
        raise ValueError(str(exc)) from exc
    line = f"Restored {outcome.retired.id[:8]} as {outcome.successor.id[:8]}."
    if outcome.retracted and outcome.replacement is not None:
        line += f" Retracted the replacement {outcome.replacement.id[:8]}."
    elif ruling == "holds":
        line += " The replacement stays active."
    if outcome.reanchored:
        shown = ", ".join(pid[:8] for pid in outcome.reanchored)
        line += f" Restated claims that relied on the retired state are untouched: {shown}."
    if outcome.fixture_note:
        line += f" {outcome.fixture_note}"
    return line


async def _with_ruling(
    session: AsyncSession,
    card: CurationCard,
    gesture: str,
    line: str,
    *,
    actor: str,
    store: str,
) -> str:
    """``line``, plus the disclosure when the gesture ruled on a demotion.

    The ruling is kept as a labelled benchmark pair; the gesture's meaning is
    unchanged and no status moves.
    """
    disclosure = await record_demotion_ruling(session, card, gesture, actor=actor, store=store)
    return line if disclosure is None else f"{line} {disclosure}"


async def _resolve(
    session: AsyncSession,
    card: CurationCard,
    *,
    actor: str,
    action: str | None,
    note: str | None,
) -> str:
    """Resolve a conflict card's record through ``review.resolve``.

    Refuses an action the card withholds (``resolve_actions_for``); DEFER is
    always accepted, since it only records a note and leaves the record open.
    """
    if card.inconsistency_id is None:
        raise ValueError("Card carries no INCONSISTENCY id.")
    choices = "|".join((*RESOLVE_ACTIONS, "DEFER"))
    if not action:
        raise ValueError(f"resolve needs --action {choices}.")
    try:
        chosen = ResolutionAction(action.upper())
    except ValueError as exc:
        raise ValueError(f"Unknown action {action!r}; use {choices}.") from exc

    record = await get_particle(session, card.inconsistency_id)
    if record is None or record.status is not Status.INCONSISTENCY:
        raise ValueError(f"{card.key} is no longer an open conflict.")
    a_side, b_side = record_sides(record)
    a = await get_particle(session, a_side[0]) if a_side else None
    b = await get_particle(session, b_side[0]) if b_side else None
    offered = resolve_actions_for(a, b, retired_value=is_retired_value(record))
    if chosen is not ResolutionAction.DEFER and chosen.value not in offered:
        side, member = ("A", a) if chosen is ResolutionAction.PREFER_A else ("B", b)
        state = member.status.value if member is not None else "no longer in the store"
        raise ValueError(
            f"{chosen.value} is not offered on this conflict: claim {side} is {state}, "
            f"so it cannot be the one kept. Offered: {', '.join(offered)}."
        )

    # The probe on each claim the ruling would return to the store is asked
    # before the writer lock, and the ruling is written under it, so the caller
    # must not hold it (the supersede gesture's rule).
    probed = await probe_promotions(session, record.id, chosen)
    async with write_transaction(session):
        await resolve(
            session, record.id, chosen, reviewer_id=actor, note=note, actor=actor, probed=probed
        )
    if chosen is ResolutionAction.DEFER:
        return f"Deferred {card.key}: note recorded, the conflict stays open."
    return f"Resolved {card.key} as {chosen.value}."


async def gather_abstraction_accept(session: AsyncSession, card: CurationCard) -> AcceptGather:
    """What accepting ``card`` reads and asks before it writes.

    The embedding and the reconciliation probes, run without the store's
    writer lock. Raises ``ValueError`` for a card that is not a pending
    proposed abstraction or whose premises are no longer all ACTIVE.
    """
    if card.kind is not CardKind.PROPOSED_ABSTRACTION or card.candidate_event_id is None:
        raise ValueError("Card carries no candidate event id.")
    return await gather_accept(session, card.candidate_event_id)


async def _accept_abstraction(
    session: AsyncSession, card: CurationCard, *, actor: str, gathered: AcceptGather | None
) -> str:
    """assert a proposed abstraction from its candidate event."""
    if card.candidate_event_id is None:
        raise ValueError("Card carries no candidate event id.")
    if gathered is None:
        gathered = await gather_accept(session, card.candidate_event_id)
    elif gathered.candidate_event_id != card.candidate_event_id:
        raise ValueError("The gathered accept is for a different candidate.")
    particle = await apply_accept(session, gathered, actor=actor)
    if particle.status is not Status.ACTIVE:
        # The reconciliation held the claim instead of asserting it (an
        # unverifiable similar pair fails closed): say what was written.
        return (
            f"Accepted — the derived belief {particle.id[:8]}… was recorded as "
            f"{particle.status.value}, not ACTIVE; reconciliation held it."
        )
    return (
        f"Accepted — asserted derived belief {particle.id[:8]}… with "
        f"{len(particle.provenance)} premise link(s)."
    )


async def _reject_abstraction(
    session: AsyncSession, card: CurationCard, *, actor: str, reason: str | None
) -> str:
    """record the rejection (a labelled §8 datapoint); no store write."""
    if card.candidate_event_id is None:
        raise ValueError("Card carries no candidate event id.")
    await reject_candidate(session, card.candidate_event_id, actor=actor, reason=reason)
    return "Rejected — the candidate will not resurface (recorded for evaluation)."


async def _snooze(
    session: AsyncSession,
    card: CurationCard,
    *,
    actor: str,
    days: int | None,
    permanent: bool,
) -> str:
    """Suppress a card. URL cards reuse the deposit-suggestion path."""
    if card.kind is CardKind.UNCITED_URL and card.corpus_url is not None:
        from particles.operations.deposit_suggest import dismiss_suggestion

        snooze_days = None if permanent else (days or get_config().curation.snooze_days)
        await dismiss_suggestion(
            session, canonical_url=card.corpus_url, actor=actor, snooze_days=snooze_days
        )
        return f"{'Dismissed' if permanent else 'Snoozed'} {card.corpus_url}."

    if card.kind is CardKind.SUBJECTLESS_SOURCE and permanent:
        event = await dismiss_source_card(session, card, actor=actor)
        return (
            f"Dismissed {len(event.refs)} belief(s) with no suggested subject on {card.key}. "
            "A belief with a suggestion stays on the card, and a later subjectless "
            "belief from this source is asked about again."
        )

    snooze_days = None if permanent else (days or get_config().curation.snooze_days)
    until = None if snooze_days is None else datetime.now(UTC) + timedelta(days=snooze_days)
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.CURATION_CARD_SNOOZED,
        refs=_particle_refs(card),
        payload={
            "card_key": card.key,
            "snoozed_until": None if until is None else until.isoformat(),
            "snooze_days": snooze_days,
        },
    )
    if permanent:
        return f"Dismissed — {card.key} will not resurface."
    return f"Snoozed {card.key} for {snooze_days} day(s)."


async def dismiss_source_card(
    session: AsyncSession, card: CurationCard, *, actor: str
) -> OperatorEvent:
    """Rule that a source card's beliefs can stand without a subject.

    Member-scoped: the event names each belief, and only those leave the queue.
    A card rebuilt from its key alone carries no members, so they are read
    from the card the queue currently serves; for members the request names,
    the suggestions are read from the relink plan for those beliefs alone. A
    member with a suggested subject is never named, whoever sent it: the card is asking about that
    suggestion, so the ruling covers the members with none and the suggested
    ones stay on the card. Raises ``ValueError`` when no member
    without a suggestion is left. Does not commit.
    """
    if card.particle_ids:
        # The request names its members: only their suggestions are needed,
        # read from the plan the accept itself re-reads. The collection is
        # never loaded here, since this runs inside the caller's write.
        named = list(card.particle_ids)
        suggested = await suggested_among(session, named)
    else:
        served = await _live_card(session, card.key)
        suggested = set(served.suggested_ids()) if served is not None else set()
        named = list(served.particle_ids) if served is not None else []
    members = [pid for pid in named if pid not in suggested]
    if not members:
        if named:
            raise ValueError(
                f"Every open belief on {card.key} has a suggested subject, and dismiss "
                "rules only on beliefs with none. Accept or correct each suggestion on "
                "the belief's own key, or snooze the card."
            )
        raise ValueError(f"No open subjectless beliefs on {card.key}.")
    return await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.CURATION_CARD_SNOOZED,
        refs=[(EventRefKind.PARTICLE, pid) for pid in members],
        payload={"card_key": card.key, "snoozed_until": None, "snooze_days": None},
    )


async def _retract(
    session: AsyncSession, card: CurationCard, *, actor: str, reason: str | None
) -> str:
    """Retract a single belief via the operator status path.

    On a ``retracted_restatement`` card the belief is the ACTIVE copy, the
    card's first id, and the reason defaults to the claim it restates.
    """
    if card.kind is CardKind.RETRACTED_RESTATEMENT and len(card.particle_ids) == 2:
        reason = reason or f"restates {card.particle_ids[1]}"
    elif len(card.particle_ids) != 1:
        raise ValueError("retract resolves a single-belief card.")
    pid = card.particle_ids[0]
    target = await get_particle(session, pid)
    if target is None:
        raise ValueError(f"Particle {pid!r} not found.")
    if target.status is not Status.ACTIVE:
        raise ValueError(f"Particle {pid!r} is {target.status.value}, not ACTIVE.")
    await update_particle_status(session, pid, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION)
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.PARTICLE_RETRACTED,
        reason=reason,
        refs=[(EventRefKind.PARTICLE, pid)],
        # The card key rides the event so the precision report can
        # attribute the retraction to this card after the card has left the
        # retained collections.
        payload={"via": "curate", "card_key": card.key, "kind": card.kind.value},
    )
    return f"Retracted {pid[:8]}…"


async def _assign_subject(
    session: AsyncSession,
    card: CurationCard,
    *,
    actor: str,
    store: str,
    subject: str | None,
) -> str:
    """Assign a subject to a NO_SUBJECT orphan in place.

    ``subject`` is an existing Subject id (linked directly) or a subject name run
    through the standard resolver. The orphan keeps its id; only its subject
    link is written.
    """
    if card.kind is not CardKind.NO_SUBJECT or len(card.particle_ids) != 1:
        raise ValueError("assign-subject resolves a no_subject card.")
    if not subject or not subject.strip():
        raise ValueError("assign-subject requires a subject (id or name) via --subject.")

    # Deferred import: agent_write pulls the ingest reconciliation stack, so
    # load it only on dispatch.
    from particles.operations.agent_write import assign_subject_belief

    sval = subject.strip()
    existing = await get_subject(session, sval)
    pid = card.particle_ids[0]
    await assign_subject_belief(
        session,
        store=store,
        particle_id=pid,
        subject_id=sval if existing is not None else None,
        subject_name=None if existing is not None else sval,
        actor=actor,
        commit_under_lock=True,
    )
    return f"Assigned subject to {pid[:8]}…"


async def _accept_subject(
    session: AsyncSession,
    card: CurationCard,
    *,
    actor: str,
    store: str,
    shown: list[Shown] | None,
) -> str:
    """Link a NO_SUBJECT orphan to the subjects its suggestion names."""
    if card.kind is not CardKind.NO_SUBJECT or len(card.particle_ids) != 1:
        raise ValueError("accept-subject resolves a no_subject card.")
    pid = card.particle_ids[0]
    result = await accept_suggested_subject(
        session,
        store=store,
        particle_id=pid,
        shown=shown,
        actor=actor,
        commit_under_lock=True,
    )
    names = ", ".join(f"`{s.name}` ({s.class_label}, in {s.project})" for s in result.subjects)
    return (
        f"Linked {pid[:8]}… to {names}. Undo: "
        f"particles particle undo-subject {pid[:8]} {result.event_id}"
    )


async def _supersede(
    session: AsyncSession,
    card: CurationCard,
    *,
    actor: str,
    store: str,
    reason: str | None,
    revision: BeliefRevision | None,
) -> str:
    """Replace a card's belief with the operator's corrected one.

    Dispatches onto the operator ``supersede_belief`` path, the call
    ``POST /particles/{id}/supersede`` makes. Subjects are inherited by id
    unless the revision names its own; provenance defaults to the reason.
    """
    if len(card.particle_ids) != 1:
        raise ValueError("supersede resolves a single-belief card.")
    if revision is None or not revision.content.strip():
        raise ValueError("supersede requires the replacement belief via --content.")
    reason = reason.strip() if reason else None
    if not reason:
        raise ValueError("supersede requires a reason via --reason.")
    pid = card.particle_ids[0]
    target = await get_particle(session, pid)
    if target is None:
        raise ValueError(f"Particle {pid!r} not found.")

    ids: list[str] = []
    names: list[str] = []
    if revision.subjects:
        for value in (v.strip() for v in revision.subjects):
            if not value:
                continue
            if await get_subject(session, value) is not None:
                ids.append(value)
            else:
                names.append(value)
    else:
        ids = list(target.subject_ids)
    if not ids and not names:
        raise ValueError(
            "The belief has no subject to inherit. Name one with --subject, or use "
            "the assign-subject gesture to keep the content and fix only the subject."
        )

    source_excerpt = revision.source_excerpt
    if source_excerpt is None and revision.corpus_entry_id is None:
        source_excerpt = reason

    # Deferred import: the operator-supersede primitive lives in agent_write,
    # which pulls the ingest reconciliation stack — load it only on dispatch.
    from particles.operations.agent_write import supersede_belief

    result = await supersede_belief(
        session,
        store=store,
        supersedes_id=pid,
        content=revision.content.strip(),
        subject_names=names,
        subject_ids=ids,
        confidence=revision.confidence,
        source_excerpt=source_excerpt,
        corpus_entry_id=revision.corpus_entry_id,
        operator=True,
        actor=actor,
        reason=reason,
        card_key=card.key,
        # The gesture made only reads before this call, so its writes commit
        # under the store's writer lock and the guards are read again under it
        # (security review 2026-10-31-1, AD25).
        commit_under_lock=True,
    )
    successor = (result.asserted_particle_id or "?")[:8]
    line = f"Superseded {pid[:8]}… → successor {successor}… ({result.verdict})"
    if result.inconsistency_id is not None:
        line += (
            f". It conflicts with another belief: INCONSISTENCY "
            f"{result.inconsistency_id[:8]}… holds it until `particles review` resolves it"
        )
    if result.successor_scope is not None:
        line += f". The successor is in view as: {result.successor_scope}"
    return line + "."


async def _merge(session: AsyncSession, card: CurationCard) -> str:
    """Link a duplicate pair CO_EVIDENTIAL via the operator path."""
    if card.kind is not CardKind.DUPLICATE_PAIR or len(card.particle_ids) != 2:
        raise ValueError("merge resolves a duplicate_pair card.")
    a, b = card.particle_ids
    await create_relation(session, a, b, RelationType.CO_EVIDENTIAL, RelationCreatedBy.MANUAL_CLI)
    return f"Linked {a[:8]}… ↔ {b[:8]}… as co-evidential."


async def _served_group(session: AsyncSession, card: CurationCard) -> CurationCard:
    """The group card the queue serves now, members and all.

    A card rebuilt from its key carries only its survivor, so its membership
    is read from the live collection, the same reading the queue gives.
    """
    served = await get_curation_card(session, card.key)
    if served is None or served.kind is not CardKind.DUPLICATE_GROUP:
        raise ValueError(f"{card.key} is not an open duplicate group.")
    return served


async def _group_after(session: AsyncSession, served: CurationCard) -> CurationCard | None:
    """The card the queue serves for ``served``'s stored group now.

    Read as ``get_curation_card`` reads a card, from the stored group that
    holds ``served``'s claims, so a ruling just recorded is applied the way
    the queue applies it: over the whole stored group, whose waiting parts a
    split can hand the card to. ``None`` when that group serves no card.
    """
    cfg = get_config().curation
    collection, stamp = await _collection_for(
        session, cards=None, semantic=cfg.semantic, source=QueueSource.SNAPSHOT, cfg=cfg
    )
    members = set(served.particle_ids)
    stored = [
        c
        for c in collection
        if c.kind is CardKind.DUPLICATE_GROUP and members & set(c.particle_ids)
    ]
    live = await _take_live_cards(session, await _unresolved(session, stored, stamp), len(stored))
    return live[0] if live else None


async def _merge_group(
    session: AsyncSession,
    card: CurationCard,
    *,
    members: list[str] | None,
    keep: str | None,
    actor: str,
) -> str:
    """Link the named members of a duplicate group to one hub.

    Today's pair ``merge`` made once per member: a ``CO_EVIDENTIAL`` relation
    hub → member for each named member not yet in the hub's linked set, and
    every claim stays ACTIVE. Refused, with nothing written, for a pair of
    named members an open INCONSISTENCY names or a ``CONTRADICTS`` relation
    joins, or that a standing split or dismiss withholds.
    """
    served = await _served_group(session, card)
    named = resolve_members(served, members or [])
    nodes = [n for n in nodes_of(served) if set(n) <= set(named)]
    if len(nodes) == 1 and len(nodes[0]) > 1:
        raise ValueError(
            "These members are already linked to each other. Name a member outside "
            "their linked set to merge it with them."
        )
    if len(nodes) < 2:
        raise ValueError("merge needs two or more members that are not already linked.")
    hub = await _hub(session, named, keep)
    await _refuse_crossings(session, named)
    linked: set[str] = set(next(n for n in nodes if hub in n))
    written = 0
    for node in nodes:
        if linked & set(node):
            continue
        await create_relation(
            session,
            hub,
            node[0],
            RelationType.CO_EVIDENTIAL,
            RelationCreatedBy.MANUAL_CLI,
            actor=actor,
        )
        linked.update(node)
        written += 1
    left = len(served.particle_ids) - len(named)
    tail = f"; {left} member(s) stay on the card" if left else ""
    return (
        f"Linked {len(named)} belief(s) to {hub[:8]}… as co-evidential "
        f"({written} link(s); every belief stays active){tail}."
    )


async def _hub(session: AsyncSession, named: list[str], keep: str | None) -> str:
    """The hub ``merge`` links to: ``keep`` when named, else the elected member (§2)."""
    if keep:
        matches = [pid for pid in named if pid == keep or pid.startswith(keep)]
        if len(matches) != 1:
            raise ValueError(f"--keep {keep!r} names no single member being merged.")
        return matches[0]
    ranks = await election_ranks(session, named)
    return min(named, key=lambda pid: sort_key(pid, ranks))


async def _refuse_crossings(session: AsyncSession, named: list[str]) -> None:
    """Refuse a merge across a recorded conflict or a standing ruling (§3)."""
    wanted = set(named)
    withheld = pair_withheld(await suppressed_keys(session), await group_rulings(session))
    for i, a in enumerate(named):
        for b in named[i + 1 :]:
            if withheld(a, b):
                raise ValueError(
                    f"{a[:8]}… and {b[:8]}… were ruled not the same claim (a split or "
                    "dismiss on an earlier card). Name fewer members."
                )
    for rel in await get_all_relations(session, RelationType.CONTRADICTS):
        if rel.particle_a in wanted and rel.particle_b in wanted:
            raise ValueError(
                f"{rel.particle_a[:8]}… and {rel.particle_b[:8]}… are recorded as "
                "contradicting. Split one of them off first."
            )
    for finding in await open_inconsistency_findings(session):
        claims = {pid for side in finding.conflict_sides or [] for pid in side}
        both = sorted(claims & wanted)
        if len(both) >= 2:
            raise ValueError(
                f"{both[0][:8]}… and {both[1][:8]}… are in open conflict "
                f"inconsistency:{finding.particle_id}. Split one of them off first."
            )


async def _rule_group(
    session: AsyncSession,
    card: CurationCard,
    gesture: str,
    *,
    members: list[str] | None,
    actor: str,
) -> str:
    """Record a ``split`` or ``dismiss`` as a partition of the members.

    ``split`` partitions the group's current members into the named set and
    the rest; ``dismiss`` puts every member (each linked set whole) in its
    own class. One permanent ``CURATION_CARD_SNOOZED`` event keyed by the
    card, with a ref per member and the classes in its payload.
    """
    served = await _served_group(session, card)
    nodes = nodes_of(served)
    if gesture == "split":
        named = set(resolve_members(served, members or []))
        rest = [pid for pid in served.particle_ids if pid not in named]
        if not rest:
            raise ValueError("split names some of the members, not all of them.")
        classes = [sorted(named), sorted(rest)]
    else:
        if members and [m.lower() for m in members if m.strip()] != ["all"]:
            raise ValueError("dismiss rules on the whole group; it takes no --members.")
        classes = [sorted(n) for n in nodes]
    side = {pid: i for i, c in enumerate(classes) for pid in c}
    withheld = sorted(
        sorted((e.a, e.b))
        for e in served.pairs or []
        if e.a in side and e.b in side and side[e.a] != side[e.b]
    )
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.CURATION_CARD_SNOOZED,
        refs=[(EventRefKind.PARTICLE, pid) for pid in served.particle_ids],
        payload={
            "card_key": served.key,
            "snoozed_until": None,
            "snooze_days": None,
            "ruling": gesture,
            "classes": classes,
            # The carded pairs the ruling withholds, for the precision ledger (§7).
            "pairs": withheld,
        },
    )
    if gesture == "split":
        return split_reply(served, classes, await _group_after(session, served))
    return (
        f"Dismissed {served.key}: none of its {len(served.particle_ids)} beliefs are grouped "
        "with each other again."
    )


async def _deposit(session: AsyncSession, card: CurationCard, *, actor: str) -> str:
    """Deposit an uncited URL via the existing deposit op."""
    if card.corpus_url is None:
        raise ValueError("deposit resolves an uncited_url card.")
    from particles.operations.deposit import deposit_url
    from particles.operations.deposit_suggest import dismiss_suggestion

    entry_id, _snapshot_id = await deposit_url(session, card.corpus_url, deposited_by=actor)
    # Retire the suggestion permanently: it is resolved, not merely skipped.
    # `suggest_deposits` already excludes deposited URLs, so this changes
    # nothing for a live collection — but a persisted one has no
    # other way to learn the card was handled, and the recorded event is what
    # the §5 level-3 filter reads. Reuses the URL-card suppression path
    # already assigns to this kind.
    await dismiss_suggestion(session, canonical_url=card.corpus_url, actor=actor, snooze_days=None)
    return f"Deposited {card.corpus_url} → entry {entry_id[:8]}…"
