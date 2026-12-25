# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The normalized curation card shape (§2).

Every finder's native output projects into one ``CurationCard``; each
``CardKind`` maps 1:1 to one existing finder, so the queue is a *projection* of
work the store already knows about, not a new analysis. The card's ``key`` is a
stable, finder-output-derived identity used by snooze / affirm filtering.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from particles.config import get_config
from particles.core.conflict_review import RetirementKind, refusal_reason
from particles.core.observer_scope import BeliefScope, join
from particles.core.schema import JudgeVerdictKind, Particle, ResolutionAction
from particles.operations.lint.open_inconsistency import (
    RETIRED_VERBS,
    RETIREMENT_RULINGS,
    RETIREMENT_TITLES,
)


class CardKind(StrEnum):
    """One kind per card-producing finder."""

    STALE = "stale"  # lint STALENESS
    RETRACTION_CASCADE = "retraction_cascade"  # lint RETRACTION_CASCADE
    BROKEN_PROVENANCE = "broken_provenance"  # lint CORPUS_LINK_INTEGRITY
    CONFIDENCE_DECAY = "confidence_decay"  # lint CONFIDENCE_DECAY
    RECENCY_DECAY = "recency_decay"  # lint RECENCY_DECAY ()
    CONTRADICTION = "contradiction"  # lint CONTRADICTION (semantic)
    CONTESTED = "contested"  # lint CONTESTED (was get_inconsistency_backrefs)
    NO_SUBJECT = "no_subject"  # lint NO_SUBJECT
    # NO_SUBJECT orphans a relink recovers, as one batch. No build
    # emits it since; the kind stays so a stored card and a past
    # ledger row still read.
    GATED_SUBJECTS = "gated_subjects"
    SUBJECTLESS_SOURCE = "subjectless_source"  # NO_SUBJECT orphans of one source
    DUPLICATE_PAIR = "duplicate_pair"  # links suggest; per pair before, old keys parse
    DUPLICATE_GROUP = "duplicate_group"  # links suggest pairs, one card per connected group
    UNCITED_URL = "uncited_url"  # corpus links suggest
    FAILED_SNAPSHOTS = "failed_snapshots"  # quality report (batch)
    REFUSED_SNAPSHOTS = "refused_snapshots"  # sources the extraction model refused
    PROPOSED_ABSTRACTION = "proposed_abstraction"  # candidate events
    STALE_BASIS = "stale_basis"  # unrestated re-anchor events
    INCONSISTENCY = "inconsistency"  # lint OPEN_INCONSISTENCY, one per open record
    DEMOTION = "demotion"  # a claim retired as replaced, with its replacement
    RANK_LIFT = "rank_lift"  # the rank-lift monitor's alert, from the run record (batch)
    UPDATE_STARVED = "update_starved"  # attribution starved the update sweep (batch)
    # lint RETRACTED_RESTATEMENT: an ACTIVE belief near a claim the operator
    # retracted, as (ACTIVE belief, retracted belief)
    RETRACTED_RESTATEMENT = "retracted_restatement"
    # one source's ACTIVE beliefs that sessions keep being shown,
    # that no session used and that nobody has examined.
    UNEXAMINED_RELIANCE = "unexamined_reliance"
    # a region of subjects the main body reaches through one claim
    # or not at all, for which an admitted rung found a real link.
    STRANDED_REGION = "stranded_region"


#: Whether each kind's gestures retire or merge a belief. A
#: card of such a kind shows a belief's structural stake when the belief alone
#: holds on a region that has an open stitch card. Every kind names its
#: choice; a test enumerates them, so a new kind cannot be added without one.
RETIRES_OR_MERGES: dict[CardKind, bool] = {
    CardKind.STALE: False,
    CardKind.RETRACTION_CASCADE: False,
    CardKind.BROKEN_PROVENANCE: False,
    CardKind.CONFIDENCE_DECAY: False,
    CardKind.RECENCY_DECAY: False,
    CardKind.CONTRADICTION: True,
    CardKind.CONTESTED: False,
    CardKind.NO_SUBJECT: False,
    CardKind.GATED_SUBJECTS: False,
    CardKind.SUBJECTLESS_SOURCE: False,
    CardKind.DUPLICATE_PAIR: False,
    CardKind.DUPLICATE_GROUP: True,
    CardKind.UNCITED_URL: False,
    CardKind.FAILED_SNAPSHOTS: False,
    CardKind.REFUSED_SNAPSHOTS: False,
    CardKind.PROPOSED_ABSTRACTION: False,
    CardKind.STALE_BASIS: False,
    CardKind.INCONSISTENCY: True,
    CardKind.DEMOTION: True,
    CardKind.RANK_LIFT: False,
    CardKind.UPDATE_STARVED: False,
    CardKind.RETRACTED_RESTATEMENT: True,
    CardKind.UNEXAMINED_RELIANCE: False,
    CardKind.STRANDED_REGION: False,
}


#: The kinds the queue lists only when asked for by kind. A card of one of
#: these asks for no decision: the engine already acted, nothing is degraded
#: while the card waits, and a ruling on it is a label. The default queue
#: leaves them out and counts them apart (``CurationQueueResult.on_request``).
#: A retirement the engine made is the one such kind today: the claim is
#: already retired, and a pair the engine could not order becomes a conflict
#: card instead.
ON_REQUEST_KINDS: frozenset[CardKind] = frozenset({CardKind.DEMOTION})

#: The kinds listed only on request while the card has no suggested member.
#: A subjectless claim is ACTIVE and found by every unscoped
#: read while it waits, and for one with no suggestion the engine has nothing
#: to propose, so the default queue holds only the cards a curator can rule on
#: in one press. Decided when the queue is served, from the suggestions the
#: card still carries.
ON_REQUEST_WITHOUT_SUGGESTION: frozenset[CardKind] = frozenset(
    {CardKind.NO_SUBJECT, CardKind.SUBJECTLESS_SOURCE}
)

#: The most suggested members of a source card the queue briefs.
#: A card with more pages them from its one-card lookup.
SUGGESTED_BRIEF_LIMIT = 10

#: The question a ``retracted_restatement`` card asks when the copy is the
#: retracted claim word for word: whether it is the same claim is settled, so
#: what is left is whether the retraction holds for this copy too.
VERBATIM_RESTATEMENT_QUESTION = (
    "This belief is word for word a claim you retracted. Does the retraction hold here too?"
)

#: A source card's title and question while it has a suggested member.
#: With none it keeps the kind's own (``KIND_TITLES``).
SUGGESTED_SOURCE_TITLE: tuple[str, str] = (
    "Suggested subjects from one source",
    "Each of these names something the store can link it to. Is the suggestion right?",
)


# The gestures each kind offers. The verbs another command
# resolves (edit / reindex) are *surfaced*: the card shows the resolving
# command. Every other gesture dispatches directly, supersede with the
# operator's replacement belief as flags, and resolve with the
# review action.
_GESTURES: dict[CardKind, tuple[str, ...]] = {
    CardKind.STALE: ("affirm", "supersede", "retract", "snooze"),
    CardKind.RETRACTION_CASCADE: ("supersede", "retract", "snooze"),
    CardKind.BROKEN_PROVENANCE: ("supersede", "retract", "snooze"),
    CardKind.CONFIDENCE_DECAY: ("affirm", "supersede", "snooze"),
    # shared-seam extension: the age-discount finding becomes
    # a card, mirroring confidence_decay (an aged belief is re-affirmed,
    # superseded by a fresher claim, or snoozed).
    CardKind.RECENCY_DECAY: ("affirm", "supersede", "snooze"),
    # `comment` left every kind. A contradiction card is an
    # unrecorded pair with no record for `review` to resolve, and a conflict
    # with a record has its own card, which resolves it directly.
    CardKind.CONTRADICTION: ("supersede", "retract", "snooze"),
    # a CONTESTED card now fires only on the observer-signal
    # bases (stance, divergence); its conflicts, if any, have their own cards.
    CardKind.CONTESTED: ("affirm", "snooze"),
    # the orphan-claim card. assign-subject (the provenance-preserving
    # operator-supersede) is the resolving write; supersede / retract / snooze
    # are the standard fallbacks for a spurious orphan.
    CardKind.NO_SUBJECT: ("assign-subject", "supersede", "retract", "snooze"),
    # §5, retired: no build emits this card. The set
    # is what an echoed key parses to; `relink` is refused with the command
    # that still links a batch.
    CardKind.GATED_SUBJECTS: ("relink", "snooze"),
    # one card per source. dismiss rules on the beliefs it names
    # (member-scoped); each belief keeps its own no_subject:<id> key for
    # accept-subject / assign-subject / supersede / retract.
    CardKind.SUBJECTLESS_SOURCE: ("dismiss", "snooze"),
    CardKind.DUPLICATE_PAIR: ("merge", "dismiss", "snooze"),
    # every gesture but snooze names the members it rules on.
    CardKind.DUPLICATE_GROUP: ("merge", "split", "dismiss", "snooze"),
    CardKind.UNCITED_URL: ("deposit", "dismiss"),
    CardKind.FAILED_SNAPSHOTS: ("reindex", "snooze"),
    # an advisory about a store-wide setting. The resolving act is
    # the operator re-running the sweep and choosing λ, which no gesture does.
    CardKind.RANK_LIFT: ("snooze",),
    # an advisory about the store's sources. Attributing future
    # sources is the operator's act at deposit time, which no gesture does.
    CardKind.UPDATE_STARVED: ("snooze",),
    # sources held because the extraction model refused them.
    # retry-refused is surfaced: the card names the command that sends them.
    CardKind.REFUSED_SNAPSHOTS: ("retry-refused", "snooze"),
    # propose mode: accept asserts the candidate abstraction with
    # its premise links; reject records the verdict (a labelled datapoint for
    # the §8 faithfulness evaluation). Both resolve via ABSTRACTION_RESOLVED.
    CardKind.PROPOSED_ABSTRACTION: ("accept", "reject", "snooze"),
    # a belief that relied on a state an update retired, which the
    # re-anchor pass could not restate safely. affirm keeps it as it stands;
    # supersede / retract replace or withdraw it.
    CardKind.STALE_BASIS: ("affirm", "supersede", "retract", "snooze"),
    # an open conflict is resolved or put off. affirm and dismiss
    # would hide the record while leaving it open; a real "not a conflict" or
    # "neither is worth keeping" is a resolution (BOTH_VALID / DISCARD).
    CardKind.INCONSISTENCY: ("resolve", "snooze"),
    # A claim a later one retired as its replacement. Affirm rules
    # the replacement correct, dismiss rules that both claims hold, and each
    # ruling is kept as a labelled benchmark pair. Neither gesture changes a
    # status, because a demotion encodes a judgment. Restore rules
    # the replacement wrong, or current beside the retired claim, and returns
    # the retired claim by minting a successor.
    CardKind.DEMOTION: ("affirm", "dismiss", "restore", "snooze"),
    # retract the ACTIVE copy, or rule the pair different. A
    # similarity score never retracts anything; the operator does.
    CardKind.RETRACTED_RESTATEMENT: ("retract", "dismiss", "snooze"),
    # affirm and retire name the members they cover; supersede and
    # retract name one member. No dismiss: "this need not be examined" is an
    # affirmation or a snooze.
    CardKind.UNEXAMINED_RELIANCE: ("affirm", "retire", "supersede", "retract", "snooze"),
    # merge one stranded subject into a main-body subject, link a
    # belief to the main-body subject it names, or rule the region separate.
    # Each names the candidate it acts on with --members.
    CardKind.STRANDED_REGION: ("merge-subjects", "link-subject", "separate", "snooze"),
}

#: The stitch card's gestures that act on one named candidate.
STITCH_CANDIDATE_GESTURES = frozenset({"merge-subjects", "link-subject"})

#: The gestures an ``unexamined_reliance`` card applies to the members a
#: request names, and the ones that take exactly one.
UNEXAMINED_MEMBER_GESTURES = frozenset({"affirm", "retire", "supersede", "retract"})
UNEXAMINED_SINGLE_GESTURES = frozenset({"supersede", "retract"})

#: The key token for a belief with no ``SOURCE`` ref.
UNEXAMINED_PARTICLE_TOKEN = "particle:"


#: The review actions a conflict card can offer, in menu order.
#: DEFER is not among them: it leaves the record open, so the card offers
#: `snooze` for "decide later", and DEFER stays available to `curate apply
#: resolve --action DEFER` for recording a note.
RESOLVE_ACTIONS: tuple[str, ...] = ("PREFER_A", "PREFER_B", "BOTH_VALID", "DISCARD")


#: The gesture a subjectless belief offers first when the store's own relink
#: recovered a subject name for it. Never in a kind's static
#: set: only a belief with a suggestion offers it.
ACCEPT_SUBJECT = "accept-subject"


def gestures_for(kind: CardKind) -> list[str]:
    """The gesture names a card of this kind offers."""
    return list(_GESTURES[kind])


def is_on_request(card: CurationCard) -> bool:
    """Whether the default queue leaves ``card`` out and counts it.

    Pure, and read from the card as it is served: a subjectless card is on
    request exactly while none of its members carries a suggestion.
    """
    if card.kind in ON_REQUEST_KINDS:
        return True
    return card.kind in ON_REQUEST_WITHOUT_SUGGESTION and not card.suggested_ids()


def source_gestures(card: CurationCard, *, full: bool) -> list[str]:
    """What a served source card offers as its own gestures (pure).

    With no suggested member the card is drawn as before. With one,
    ``dismiss`` rules only on the members with no suggestion, so it is offered
    where they are listed (``full``, the one-card lookup) and only while there
    is such a member; the queue's view offers ``snooze`` alone.
    """
    if not card.suggested_ids():
        return gestures_for(CardKind.SUBJECTLESS_SOURCE)
    if full and card.unsuggested_ids():
        return ["dismiss", "snooze"]
    return ["snooze"]


def gestures_with_suggestion() -> list[str]:
    """What a lone ``no_subject`` card offers when its belief has a suggestion."""
    return [ACCEPT_SUBJECT, *gestures_for(CardKind.NO_SUBJECT)]


# A human title per kind, and the question each kind puts to the curator: what
# a listing leads with so the operator knows what is being asked before reading
# the evidence.
KIND_TITLES: dict[CardKind, tuple[str, str]] = {
    CardKind.STALE: (
        "Expired belief",
        "The belief's stated validity window (valid_until) has passed. Is it still true?",
    ),
    CardKind.RETRACTION_CASCADE: (
        "Rests on a retracted belief",
        "A belief this one depends on was retracted or superseded. Does it still stand?",
    ),
    CardKind.BROKEN_PROVENANCE: (
        "Broken provenance",
        "The source snapshot this belief cites no longer exists. Can it still be trusted?",
    ),
    CardKind.CONFIDENCE_DECAY: (
        "Uncertain confidence",
        "The confidence estimate for this belief has a high variance. "
        "Is it sound as stated, or should it be replaced with a firmer claim?",
    ),
    CardKind.RECENCY_DECAY: (
        "Aging belief",
        "The belief is old enough that its confidence is discounted. Is it still current?",
    ),
    CardKind.CONTRADICTION: (
        "Unrecorded contradiction",
        "The belief contradicts another active belief, and no conflict record pairs them yet. "
        "Which one is right?",
    ),
    CardKind.CONTESTED: (
        "Disputed by a stance or trust policy",
        "A stance disputes this belief, or two trust policies disagree about it. No conflict "
        "record is open on it. Does it stand?",
    ),
    CardKind.NO_SUBJECT: (
        "Belief with no subject",
        "The belief is attached to no subject, so subject-scoped reads never see it. "
        "Which subject is it about?",
    ),
    CardKind.GATED_SUBJECTS: (
        "Subjects the gate withheld",
        "These beliefs name files, records, identifiers or commands the extraction gate "
        "withheld as subjects. Link them to project-scoped subjects in one pass?",
    ),
    CardKind.SUBJECTLESS_SOURCE: (
        "Subjectless beliefs from one source",
        "These beliefs from one source are attached to no subject, so subject-scoped "
        "reads never see them. Can they stand without one?",
    ),
    CardKind.DUPLICATE_PAIR: (
        "Possible duplicate",
        "Are these two beliefs the same claim?",
    ),
    CardKind.DUPLICATE_GROUP: (
        "Possible duplicates",
        "These beliefs may state one claim. Which of them are the same claim?",
    ),
    CardKind.UNCITED_URL: (
        "Frequently cited, never deposited",
        "Several sources cite this URL, but it is not in the corpus. Deposit it?",
    ),
    CardKind.FAILED_SNAPSHOTS: (
        "Failed extractions",
        "Some corpus snapshots produced no beliefs because extraction failed.",
    ),
    CardKind.RANK_LIFT: (
        "Usefulness ranking out of band",
        "The usefulness weight λ no longer fits every rendered head. The reading below "
        "names the values to choose from and what each costs. Change "
        "utility.default.rank_lift in the engine's config, or snooze to keep the "
        "current value?",
    ),
    CardKind.UPDATE_STARVED: (
        "Update sweep starved",
        "Every pair the nightly update sweep gathered was refused because no common "
        "author, contributor set or owner harvest names it, so no changed fact has "
        "been replaced for days. Record an author on the sources you deposit?",
    ),
    CardKind.REFUSED_SNAPSHOTS: (
        "Declined by the extraction model",
        "The extraction model refused these sources, so they are not in memory. "
        "Send them again, or leave them held?",
    ),
    CardKind.PROPOSED_ABSTRACTION: (
        "Proposed generalization",
        "The consolidation cycle proposes a general belief over the specifics below. "
        "Is it faithful to them?",
    ),
    CardKind.INCONSISTENCY: (
        "Open conflict",
        "These claims were recorded as conflicting. Which is right, or are both?",
    ),
    CardKind.DEMOTION: (
        "Retired as replaced",
        "This claim was retired in favour of a replacement. Was the replacement "
        "right, or do both claims hold?",
    ),
    CardKind.RETRACTED_RESTATEMENT: (
        "Restates a retracted claim",
        "This belief reads like a claim you retracted. Is it the same claim?",
    ),
    CardKind.UNEXAMINED_RELIANCE: (
        "Shown to many sessions, never examined",
        "Sessions keep being shown these beliefs from one source, no session acted on "
        "them, and nobody has ruled on them. Are they right, and worth keeping?",
    ),
    CardKind.STRANDED_REGION: (
        "Stranded subjects",
        "These subjects reach the rest of the store through one claim or not at all, "
        "and a check found a link that would join them. Is it right?",
    ),
    CardKind.STALE_BASIS: (
        "Relied on a changed circumstance",
        "A belief this one relied on was replaced by an update, and it could not be "
        "restated safely. Is it still true as stated?",
    ),
}

# What each gesture does, in the curator's terms. ``{snooze_days}`` and
# ``{inconsistency_id}`` are filled per card by ``describe_gesture``. A
# (kind, gesture) entry overrides the generic one where the same verb means
# something different on that kind.
_GESTURE_HELP: dict[str, str] = {
    "affirm": "The belief is still correct. Record that, and hide this card for good.",
    "snooze": "Decide later. Hide this card for {snooze_days} days (change with --days N).",
    "dismiss": "Not a real problem. Hide this card for good.",
    "retract": "The belief is wrong. Retract it (explain with --reason TEXT).",
    "merge": "Same claim, stated twice. Link the two as co-evidential; both stay active.",
    "deposit": "Fetch the URL and deposit it into the corpus for extraction.",
    "assign-subject": "Attach the belief to a subject with --subject ID-OR-NAME.",
    ACCEPT_SUBJECT: "Attach the suggested subject. Nothing else changes.",
    "relink": "Not applied by this command: run `particles subjects relink-gated`.",
    "accept": "Assert the generalization as a derived belief linked to its premises.",
    "reject": "The generalization is wrong or unhelpful. Discard it (--reason TEXT).",
    "supersede": "The belief is outdated or imprecise. Replace it with a corrected "
    "belief (--content TEXT --reason TEXT --confidence F; subjects are kept unless "
    "you pass --subject).",
    "resolve": "Settle the conflict with --action {resolve_actions} [--note TEXT]. "
    "PREFER_A keeps A and demotes B, PREFER_B the reverse, BOTH_VALID keeps both, "
    "DISCARD retracts both. Snooze to decide later.",
    # Surfaced gestures: the card names the resolving command.
    "reindex": "Re-extract the failed snapshots. Not applied by this command: run "
    "`particles reindex`.",
    "retry-refused": "Send the held sources to the extraction model again. Not applied "
    "by this command: run `particles extract --all-pending --retry-refused`.",
    "merge-subjects": "The two subjects are one entity. Merge the stranded subject into "
    "the main-body subject named by the candidate given with --members; its beliefs and "
    "names move to the target. Undo with `particles curate stitch-undo EVENT`.",
    "link-subject": "The belief is about the main-body subject it names. Link it, keeping "
    "its other subjects, for the candidate given with --members. Undo with "
    "`particles curate stitch-undo EVENT`.",
    "separate": "These subjects are about something the rest of the store does not hold. "
    "Record that for each of them; the card returns only when a new subject joins them.",
}

_KIND_GESTURE_HELP: dict[tuple[CardKind, str], str] = {
    (CardKind.CONTESTED, "affirm"): "The belief stands despite the disagreement. Hide this "
    "card for good (a conflict it is in keeps its own card).",
    (CardKind.CONFIDENCE_DECAY, "affirm"): "The belief is sound as stated. Record that, "
    "and hide this card for good.",
    (CardKind.DUPLICATE_PAIR, "dismiss"): "They are different claims. Hide this card for good.",
    (CardKind.DUPLICATE_GROUP, "merge"): "These are one claim. Link the members named with "
    "--members (ids, or all on a group of ten or fewer) to one hub, elected or named with "
    "--keep; every belief stays active. An answer shows whichever linked member ranks highest, "
    "so name only members that state the whole claim, and split off one that states less.",
    (CardKind.DUPLICATE_GROUP, "split"): "Separate the members named with --members from "
    "the rest; name some, not all. The two sides are never grouped together again; each is "
    "asked about on its own. When none of the members are the same claim, apply dismiss.",
    (CardKind.DUPLICATE_GROUP, "dismiss"): "Not duplicates: none of these are the same claim. "
    "A lasting ruling; they are never grouped with each other again, and a later belief that "
    "joins one of them is asked about with it.",
    (CardKind.UNCITED_URL, "dismiss"): "Not worth depositing. Stop suggesting this URL.",
    (CardKind.SUBJECTLESS_SOURCE, "dismiss"): "These beliefs can stand without a subject. "
    "Hide them for good; a later subjectless belief from this source is asked about again. "
    "To fix one belief instead, apply accept-subject (where a subject is suggested), "
    "assign-subject, supersede or retract to its own key.",
    (CardKind.DEMOTION, "affirm"): "The replacement was right. Hide this card for good.",
    (CardKind.RETRACTED_RESTATEMENT, "retract"): "It is the retracted claim. Retract this "
    "belief too (the reason defaults to the claim it restates; change it with --reason TEXT).",
    (CardKind.RETRACTED_RESTATEMENT, "dismiss"): "It is a different claim, or it should "
    "stand. Hide this card for good; a later copy of the claim gets a card of its own.",
    (CardKind.DEMOTION, "dismiss"): "Both claims hold. Hide this card for good. The "
    "retired claim stays retired: apply restore with --replacement holds to make it "
    "active again as well.",
    (CardKind.UNEXAMINED_RELIANCE, "affirm"): "You have read the members named with "
    "--members and they are right. Records that for each, for good; a later belief "
    "from this source that sessions keep being shown is asked about again.",
    (CardKind.UNEXAMINED_RELIANCE, "retire"): "You have read the members named with "
    "--members and none is worth keeping. Retracts them, at most {retire_page} a press, "
    "with your --reason TEXT. Their grounds are only that sessions were shown them and "
    "none acted on them, which a true background fact also meets.",
    (CardKind.UNEXAMINED_RELIANCE, "supersede"): "One member, named with --members, is "
    "outdated or imprecise. Replace it with a corrected belief (--content TEXT --reason "
    "TEXT --confidence F).",
    (CardKind.UNEXAMINED_RELIANCE, "retract"): "One member, named with --members, is "
    "wrong. Retract it (explain with --reason TEXT).",
    (CardKind.DEMOTION, "restore"): "The retirement was wrong. Make the retired claim "
    "active again as a new belief, with --replacement wrong (the replacement is "
    "retracted) or --replacement holds (both stay active, and the restored claim is "
    "never retired by replacement again).",
}

# A retired-value record's ``resolve``: claim A is the retired claim
# and claim B its restatement, so the actions rule on the earlier retirement
# rather than pick a side. ``{ruling}`` names it ("the retraction").
_RETIRED_VALUE_RESOLVE_HELP = (
    "Rule on {ruling} with --action {resolve_actions} [--note TEXT]. PREFER_A keeps "
    "{ruling} and sets the restatement aside, PREFER_B restores the claim, BOTH_VALID "
    "restores it as one of several valid readings (the retired claim stays retired), "
    "DISCARD keeps {ruling} and retracts the restatement. Snooze to decide later."
)

#: The gestures whose ruling on a ``demotion`` card is kept as a labelled pair,
#: and the ruling each records.
DEMOTION_RULINGS: dict[str, Literal["replacement", "coexist"]] = {
    "affirm": "replacement",
    "dismiss": "coexist",
}


# on a card with suggested members, dismiss names the others only.
_SUGGESTED_SOURCE_DISMISS_HELP = (
    "The beliefs with no suggested subject can stand without one. Hide those for good; "
    "the beliefs with a suggestion stay on the card. To fix one belief instead, apply "
    "accept-subject, assign-subject, supersede or retract to its own key."
)


#: The dismiss help of a verbatim restatement: whether it is the same claim is
#: settled, so dismissing says the claim holds where the copy is stated. The
#: web twin is ``VERBATIM_DISMISS_HINT`` in the curation core's ``view.ts``.
_VERBATIM_RESTATEMENT_DISMISS_HELP = (
    "The retraction does not apply to this copy: the claim holds where it is stated. "
    "Hide this card for good; a later copy of the claim gets a card of its own."
)


def describe_gesture(card: CurationCard, gesture: str, *, snooze_days: int) -> str:
    """One line saying what ``gesture`` would do to ``card``, in the curator's terms.

    Surfaced gestures (reindex) name the command that actually resolves the
    card; ``resolve`` names the actions this card offers.
    """
    template = _KIND_GESTURE_HELP.get((card.kind, gesture)) or _GESTURE_HELP.get(gesture)
    if card.kind is CardKind.SUBJECTLESS_SOURCE and gesture == "dismiss" and card.suggested_ids():
        template = _SUGGESTED_SOURCE_DISMISS_HELP
    verbatim = card.kind is CardKind.RETRACTED_RESTATEMENT and card.restates_verbatim
    if verbatim and gesture == "dismiss":
        template = _VERBATIM_RESTATEMENT_DISMISS_HELP
    ruling = ""
    if card.retired_value is not None and gesture == "resolve":
        template = _RETIRED_VALUE_RESOLVE_HELP
        ruling = RETIREMENT_RULINGS[card.retired_value.retirement]
    if template is None:
        return ""
    actions = card.resolve_actions if card.resolve_actions is not None else RESOLVE_ACTIONS
    text = template.format(
        snooze_days=snooze_days,
        resolve_actions="|".join(actions) or "BOTH_VALID|DISCARD",
        ruling=ruling,
        retire_page=get_config().curation.unexamined.retire_page,
    )
    if (
        card.kind is CardKind.DEMOTION
        and gesture in DEMOTION_RULINGS
        and get_config().benchmark.record_demotion_rulings
    ):
        text += " The ruling is kept as a benchmark fixture."
    return text


def resolve_actions_for(
    a: Particle | None, b: Particle | None, *, retired_value: bool = False
) -> list[str]:
    """The review actions a conflict card offers, given claims A and B.

    An action is offered only when it can do what it says, by the rule the
    review verb refuses on, ``refusal_reason``. ``PREFER_A`` needs A
    ACTIVE, and ``PREFER_B`` needs B ACTIVE or quarantined, the only B it can
    keep. A card also withholds ``PREFER_B`` when B is missing, which the verb
    still allows on a wrapper whose B ref dangles. On a retired-value hold
    (``retired_value``) ``PREFER_A`` means the retirement stands and is offered
    with A retired. ``BOTH_VALID`` and ``DISCARD`` are always
    offered.
    """
    offered: list[str] = []
    for action in RESOLVE_ACTIONS:
        if action == "PREFER_B" and b is None:
            continue
        if refusal_reason(ResolutionAction(action), a, b, retired_value=retired_value):
            continue
        offered.append(action)
    return offered


class ObserverScopeKind(StrEnum):
    """Which projects a belief is in view for, as a curation card shows it."""

    GLOBAL = "global"
    """In view for every project."""
    PROJECTS = "projects"
    """In view for the projects named beside it."""
    UNATTRIBUTED = "unattributed"
    """A harness deposit no project key was stamped on: in view for no project."""
    LAPSED = "lapsed"
    """Its sources once stated it and none still does: in view for no project."""


class ObserverScopeBrief(BaseModel):
    """A belief's observer scope on a curation card: display only.

    Derived at read time from the corpus entries that currently state the
    belief, exactly as the read path derives it, and never stored. Curation
    stays observer-blind: the scope filters no card and moves no leverage.
    ``widened`` records an operator's standing judgement that the belief
    applies everywhere, which puts it in view for every project whatever its
    derived scope says.
    """

    kind: ObserverScopeKind
    projects: list[str] = Field(default_factory=list)
    widened: bool = False


def scope_brief(scope: BeliefScope) -> ObserverScopeBrief:
    """The card's reading of one derived scope; a widening is its own flag."""
    if scope.is_global:
        kind = ObserverScopeKind.GLOBAL
    elif scope.keys:
        kind = ObserverScopeKind.PROJECTS
    elif scope.lapsed:
        kind = ObserverScopeKind.LAPSED
    else:
        kind = ObserverScopeKind.UNATTRIBUTED
    projects = [] if scope.is_global else sorted(scope.keys)
    return ObserverScopeBrief(kind=kind, projects=projects, widened=scope.widened)


def group_merge_scope_note(scopes: list[BeliefScope]) -> str | None:
    """What linking a duplicate group does to its members' observer scope.

    The pair rule (``merge_scope_note``) over every member: the note is written
    only when pooling the members' sources puts one of them in view for a
    project that did not see it before.
    """
    if len(scopes) < 2:
        return None
    merged = join(tuple(scopes))
    if merged.in_view_for_no_project:
        return None
    if len({(s.is_global, s.keys) for s in scopes}) == 1:
        return None
    if merged.is_global:
        return "Merging puts every member in view for every project, because one of them is global."
    return f"Merging puts every member in view for {_project_list(sorted(merged.keys))}."


def _project_list(keys: list[str]) -> str:
    """``project a``, ``projects a and b``, ``projects a, b and c``."""
    if len(keys) == 1:
        return f"project {keys[0]}"
    return "projects " + ", ".join(keys[:-1]) + f" and {keys[-1]}"


def merge_scope_note(a: BeliefScope, b: BeliefScope) -> str | None:
    """What a merge does to the observer scope of a duplicate pair, or ``None``.

    A merge records a ``CO_EVIDENTIAL`` edge, and the observer-scope join pools
    the sources of a co-evidential group, so both beliefs take
    the union of the two scopes. The note is written only when that union puts
    a belief in view for a project that did not see it before. Both sides must
    be sourced beliefs: a derived one keeps the meet of its premises.
    """
    merged = join((a, b))
    if merged.in_view_for_no_project:
        return None
    if (a.is_global, a.keys) == (b.is_global, b.keys):
        return None
    if merged.is_global:
        return "Merging puts both beliefs in view for every project, because one of them is global."
    return f"Merging puts both beliefs in view for {_project_list(sorted(merged.keys))}."


def _scope_words(scope: BeliefScope) -> str:
    """``every project``, ``no project`` or ``project a`` for a scope note."""
    if scope.everywhere:
        return "every project"
    if not scope.keys:
        return "no project"
    return _project_list(sorted(scope.keys))


def restatement_scope_note(*, copy: BeliefScope, retracted: BeliefScope) -> str | None:
    """The scope note of a ``retracted_restatement`` card, or ``None``.

    Written when the retracted claim's sources and the copy's view differ: a
    claim retracted in one project may still hold in another. Display only.

    Not written when the retracted claim is in view for no project (its
    sources lapsed or were never attributed). That says nothing about where the
    retraction applied: the retraction is the operator's statement about the
    whole store, and the note's "came from no project" read as a
    reason to keep the copy when there was none.
    """
    if retracted.in_view_for_no_project:
        return None
    if (copy.everywhere, copy.keys) == (retracted.everywhere, retracted.keys):
        return None
    return (
        f"The retracted claim came from {_scope_words(retracted)}; this belief is in view "
        f"for {_scope_words(copy)}. A claim retracted in one project may still hold in another."
    )


def restatement_source_note(uris: list[str]) -> str | None:
    """The source note of a ``retracted_restatement`` card, or ``None`` with no URI.

    ``uris`` are the changeable sources that currently state the copy. A
    retraction leaves them as they are, and a later change to one can extract
    the claim again, so the note names where to remove it. At most three are
    named; the rest are counted.
    """
    if not uris:
        return None
    shown, more = uris[:3], len(uris) - 3
    if more > 0:
        named = ", ".join(shown) + f" and {more} more"
    elif len(shown) == 1:
        named = shown[0]
    else:
        named = ", ".join(shown[:-1]) + f" and {shown[-1]}"
    if len(uris) == 1:
        return (
            f"Its source still states the claim: {named}. Retracting the belief does not "
            "change that source, and a later change to it can extract the claim again."
        )
    return (
        f"Its sources still state the claim: {named}. Retracting the belief does not "
        "change those sources, and a later change to one can extract the claim again."
    )


#: The gate's class of a recovered name, as one plain word.
_CLASS_WORDS: dict[str, str] = {
    "filename": "file",
    "reference_code": "record",
    "snake_case": "identifier",
    "cli_command": "command",
}


def class_word(token_class: str) -> str:
    """The plain word a surface prints for a gate class."""
    return _CLASS_WORDS.get(token_class) or token_class.replace("_", " ")


class SuggestedSubject(BaseModel):
    """One subject the store's own relink would link a belief to.

    ``name`` is the name the belief itself spells, ``token_class`` the gate's
    class of it and ``class_label`` that class as a plain word. ``project`` is
    the display form of the project that scopes the name and ``namespace_key``
    that project's own key, which a write is compared on. ``subject_id`` is
    the project-scoped Subject of that name when one exists; ``None`` means
    accepting the suggestion would create it.
    """

    name: str
    token_class: str
    class_label: str = ""
    project: str
    namespace_key: str = ""
    subject_id: str | None = None

    @property
    def shown(self) -> tuple[str, str, str]:
        """What a ruling on this suggestion is a ruling on: name, class and project.

        The project is named by its key, never its display form: the display
        is a Surface's rendering and may differ between two processes.
        """
        return (self.name, self.token_class, self.namespace_key)


def suggested_line(suggestion: SuggestedSubject) -> str:
    """The brief's line for one suggestion, with "new" when accepting creates the Subject."""
    label = suggestion.class_label or class_word(suggestion.token_class)
    new = "" if suggestion.subject_id is not None else "; new"
    return f"Suggested subject: `{suggestion.name}` ({label}, in {suggestion.project}{new})"


def session_bound_line(count: int) -> str:
    """How many subjectless claims no card asks about, as each queue says it."""
    if count == 1:
        return "1 claim that reports only its session's moment is not asked for a subject."
    return f"{count:,} claims that report only their session's moment are not asked for a subject."


class ParticleBrief(BaseModel):
    """A compact summary of one particle a card references.

    Just enough context to judge the card's gesture (the claim ``content``, the
    ``subject_labels`` it attaches to, its query-time ``effective_confidence``,
    and its ``status``) so a client (the curation PWA) can
    decide *which* of a duplicate pair to keep without a second
    ``particles particle show <id>`` round-trip. Populated server-side when the queue is
    built; never stored. Deliberately **not** the full ``Particle`` (the
    provenance/expand view is deferred).
    """

    particle_id: str
    content: str
    subject_labels: list[str] = Field(default_factory=list)
    effective_confidence: float
    status: str
    # Why the belief is in that status (e.g. ``CONFLICT_PENDING`` for a claim
    # quarantined until its conflict is reviewed), verbatim from the store.
    # ``None`` for an ACTIVE belief with no recorded reason.
    status_reason: str | None = None
    # Where the belief came from: the URI of its first SOURCE corpus entry
    # (a web URL, or e.g. ``claude-code://session/…`` for a harness
    # transcript) and when it was asserted. A belief with no subject is
    # otherwise unplaceable from the card alone.
    source_uri: str | None = None
    asserted_at: datetime | None = None
    # Which projects the belief is in view for, read-only. None on a
    # store that was never rescoped, where no project lens engages.
    observer_scope: ObserverScopeBrief | None = None
    # the subjects the store's own relink would link this belief
    # to, from the card. Empty for a belief with a subject, one no tier
    # recovers a name for, and a card built before the field existed.
    suggested_subjects: list[SuggestedSubject] = Field(default_factory=list)
    # on an ``unexamined_reliance`` card, how many distinct
    # sessions were shown or served this belief inside the reach window, and
    # when last. None on every other card.
    exposure_sessions: int | None = None
    last_exposed_at: datetime | None = None
    # what the card's gestures rest on, stated for the preview.
    grounds: str | None = None


class MemberExposure(BaseModel):
    """One member's exposure on an ``unexamined_reliance`` card.

    Read at the build, like ``leverage``; never stored on the belief.
    """

    sessions: int
    last_at: datetime


def unexamined_grounds(exposure: MemberExposure, *, window_days: int) -> str:
    """The grounds a retire or affirm preview states for one member."""
    return (
        f"Shown to {exposure.sessions} sessions in {window_days} days; no session acted "
        "on it; nobody has ruled on it."
    )


class ConflictBrief(BaseModel):
    """Both sides of an open INCONSISTENCY record.

    Carried by the record's own ``INCONSISTENCY`` card, and by a ``CONTESTED``
    card whose belief also sits in a conflict. ``a`` and ``b`` are the
    record's claims A and B in the order ``review`` names them, so a client
    can offer "keep A" / "keep B" as ``PREFER_A`` / ``PREFER_B`` without
    guessing which side is which. Either may be ``None`` when the record
    names a particle that no longer exists. ``further_a`` / ``further_b`` are
    a census record's further members by side, empty for every
    other record. Attached live to the served slice, never stored.
    """

    inconsistency_id: str
    a: ParticleBrief | None = None
    b: ParticleBrief | None = None
    further_a: list[ParticleBrief] = Field(default_factory=list)
    further_b: list[ParticleBrief] = Field(default_factory=list)


class RetiredValueBrief(BaseModel):
    """What a retired-value record asks the curator to rule on.

    The record holds claim B, a later restatement of claim A, behind A's
    retirement, so its card asks whether the retirement stands rather than
    which side is right. Carried by an ``INCONSISTENCY`` card whose record is
    a retired-value hold, attached live to the served slice and never stored.
    Display only: the resolve actions are ``resolve_actions`` as for any
    record.
    """

    # How claim A was retired; None when A is gone or in a state a hold does
    # not expect.
    retirement: RetirementKind | None = None
    # When, and why, from the operator event that retired A, when one names it.
    retired_at: datetime | None = None
    reason: str | None = None
    # The source of claim B, the restatement.
    restated_by: str | None = None


def retired_value_question(brief: RetiredValueBrief) -> str:
    """The question a retired-value card puts to the curator (pure)."""
    when = f" on {brief.retired_at:%Y-%m-%d}" if brief.retired_at is not None else ""
    why = (brief.reason or "").strip().rstrip(".")
    because = f", with the reason “{why}”" if why else ""
    first = f"This claim {RETIRED_VERBS[brief.retirement]}{when}{because}."
    if brief.restated_by:
        second = f"A restatement from {brief.restated_by} is held for review."
    else:
        second = "A later source states it again, and the restatement is held for review."
    return f"{first} {second} Keep {RETIREMENT_RULINGS[brief.retirement]}, or restore the claim?"


def _utc_stamp(at: datetime, *, seconds: bool = False) -> str:
    """``2026-11-23 06:25 UTC``; a naive instant is read as UTC, as the store writes it."""
    aware = at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
    return f"{aware:%Y-%m-%d %H:%M:%S}" if seconds else f"{aware:%Y-%m-%d %H:%M}"


class DemotionBrief(BaseModel):
    """The retirement a ``demotion`` card asks about, from its own record.

    Which claims the card names, the event that retired the first in favour
    of the second, the rung that decided it, and the source dates that rung
    compared. Attached live to the served slice and never stored. Display
    only: nothing here changes what a gesture does.
    """

    retired_id: str
    replacement_id: str
    # The UPDATE_SUPERSESSION / DOCUMENT_SUPERSESSION event, when one names the
    # pair, and what its payload records. None for a retirement written before
    # the event existed and for a re-anchor restatement.
    event_id: str | None = None
    retired_at: datetime | None = None
    route: str | None = None
    decided_by: str | None = None
    # The claim was retired as it was extracted and was never ACTIVE.
    born_retired: bool = False
    # The latest dated source of each claim, as rung 2.5 reads it, as it
    # stands now. Filled only for an update retirement.
    retired_source_date: datetime | None = None
    replacement_source_date: datetime | None = None
    # Whether both claims cite one corpus entry; None when either cites none.
    same_source: bool | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def notes(self) -> list[str]:
        """The record as lines a client shows under the two claims, in order."""
        lines = [f"Retired claim {self.retired_id}, replaced by {self.replacement_id}."]
        if self.retired_at is not None:
            when = _utc_stamp(self.retired_at)
            if self.event_id is not None:
                line = f"Retired on {when} UTC by event {self.event_id}"
                if self.decided_by:
                    line += f", decided by {self.decided_by}"
                if self.route:
                    line += f" (route: {self.route})"
                lines.append(line + ".")
            else:
                lines.append(f"Retired on {when} UTC. No event records the decision.")
        if self.born_retired:
            lines.append("The retired claim was never active: it was retired as it was extracted.")
        if self.retired_source_date is not None and self.replacement_source_date is not None:
            lines.append(
                "The retired claim's source is dated "
                f"{_utc_stamp(self.retired_source_date, seconds=True)} UTC and the "
                f"replacement's source {_utc_stamp(self.replacement_source_date, seconds=True)} "
                "UTC. Each is the date of the whole source, not of the passage that states "
                "the claim."
            )
        if self.same_source is False:
            lines.append("The two claims come from different sources.")
        return lines


class DuplicateVerdict(BaseModel):
    """The LLM judge's read on a duplicate-pair card.

    Carried on a ``DUPLICATE_PAIR`` card when the queue ran the duplicate finder
    in ``LLM_JUDGE`` mode (``semantic=True``): the per-pair same-claim
    ``verdict`` (``PARAPHRASE`` = same claim, safe to merge; ``DISTINCT`` = not a
    duplicate; ``UNSURE`` = ambiguous) plus its short ``rationale`` when the
    candidate exposes one. **Advisory**: it informs the operator's Merge /
    Dismiss gesture; it never mutates the store. ``None`` on
    every non-duplicate card and on duplicate cards built in ``REPORT`` mode
    (``semantic=False`` or the LLM unavailable).
    """

    verdict: JudgeVerdictKind
    rationale: str | None = None


class DuplicateEdge(BaseModel):
    """One candidate pair inside a ``duplicate_group`` card.

    The finder's pair, with the first Subject its two sides share (``None``
    when they share none, ``cross_subject``) and, in ``LLM_JUDGE``
    mode, the judge's advisory verdict. A client draws the group's structure
    from these: a member reached only through a chain is one no edge joins to
    the survivor.
    """

    a: str
    b: str
    similarity: float
    subject_id: str | None = None
    verdict: DuplicateVerdict | None = None
    cross_subject: bool = False


class StitchCandidate(BaseModel):
    """One link an admitted rung found for a stranded region."""

    id: str
    """``identity:<stranded>:<target>`` or ``mention:<belief>:<target>``."""
    kind: Literal["identity", "mention"]
    source: str | None = None
    """The stranded subject an identity candidate would merge."""
    source_name: str | None = None
    belief: str | None = None
    """The belief a mention candidate would link."""
    target: str
    """The main-body subject."""
    target_name: str
    matched: str | None = None
    """The spelling of the target the belief contains (a mention candidate)."""
    rung: str
    """The admitted rung that found it, as ``name@version``."""


class RegionSubject(BaseModel):
    """One subject of a stranded region: its id and its name."""

    subject_id: str
    name: str


class StrandedRegionBrief(BaseModel):
    """A stitch card's region, as tonight's snapshot recorded it."""

    subjects: list[RegionSubject] = Field(default_factory=list)
    beliefs: int = 0
    """The region's size: the beliefs on its subjects."""
    held_by: list[str] = Field(default_factory=list)
    """The load-bearing beliefs that alone hold it on; empty for an island."""
    candidates: list[StitchCandidate] = Field(default_factory=list)
    separate: list[str] = Field(default_factory=list)
    """Its subjects an earlier ``separate`` ruling named."""
    snapshot: str = ""
    """The date of the graph the region was read from."""

    @property
    def island(self) -> bool:
        """Whether nothing holds the region on."""
        return not self.held_by


class CurationCard(BaseModel):
    """One bite-sized curation task, normalized from a finder's output."""

    kind: CardKind
    # The belief(s) the card is about — a pair for duplicate_pair / contradiction,
    # the flagged belief for contested, empty for uncited_url / failed_snapshots.
    particle_ids: list[str] = Field(default_factory=list)
    # Subjects touched (set for duplicate_pair). A duplicate_group card holds
    # every Subject its members are linked to, the Subjects its pairs were
    # found under first.
    subject_ids: list[str] = Field(default_factory=list)
    # Set for uncited_url.
    corpus_url: str | None = None
    # The finder's reason string + any evidence (e.g. the partner particle).
    diagnostic: str
    # The gesture names that resolve this card (§4).
    suggested_gestures: list[str] = Field(default_factory=list)
    # Per-particle briefs aligned to particle_ids, populated server-side when the
    # queue is built so a client can judge the card without a second
    # round-trip. Empty for cards with no particle (uncited_url / failed_snapshots).
    particles: list[ParticleBrief] = Field(default_factory=list)
    # The LLM judge's same-claim verdict for a DUPLICATE_PAIR card built in
    # LLM_JUDGE mode (semantic=True). None for every other kind, and
    # for duplicate cards built in REPORT mode / when the LLM was unavailable.
    # Advisory only — it informs the merge decision and demotes a DISTINCT card
    # in leverage; it never participates in key / from_key (snooze identity).
    verdict: DuplicateVerdict | None = None
    # the ABSTRACTION_CANDIDATE event a PROPOSED_ABSTRACTION card
    # fronts. The event payload is the candidate's persistence — the accept /
    # reject gestures re-read it by this id. None for every other kind.
    candidate_event_id: str | None = None
    # the bases that fired on a CONTESTED card, in the badge's
    # canonical order (stance, divergence, inconsistency). Carried structurally
    # rather than only in `diagnostic` so the census and the
    # run record can break the class down by basis instead of reporting one
    # unattributed total. None for every other kind. Never part of `key` — the
    # snooze identity stays basis-free so a suppression survives a basis change.
    contested_bases: list[str] | None = None
    # The full id of the open INCONSISTENCY behind a CONTESTED card whose
    # ``inconsistency`` basis fired (the ``diagnostic`` prose truncates it).
    # Lets a client link the card straight to the contradiction's evidence —
    # the ``scope=inconsistency`` graph render. None otherwise.
    # Never part of ``key`` (same rule as ``contested_bases``).
    inconsistency_id: str | None = None
    # Both sides of that INCONSISTENCY, briefed like ``particles``. Filled
    # with the briefs on the served slice; None when no inconsistency backs
    # the card.
    conflict: ConflictBrief | None = None
    # An INCONSISTENCY card's ``diagnostic`` without the quotes of its two
    # sides, for a client that draws the sides from ``conflict`` (
    # §2): the held-claim examination line, or "" when there is nothing more.
    # ``diagnostic`` keeps the quotes for the one-line reports. None for every
    # other kind, and on a card built before the field existed.
    conflict_note: str | None = None
    # the corpus entry a SUBJECTLESS_SOURCE card groups, its
    # first-SOURCE entry. Part of ``key``. None for every other kind.
    corpus_entry_id: str | None = None
    # the monitor alert a RANK_LIFT card fronts, the run that raised
    # it. Part of ``key``, so a snooze covers one alert and a later transition
    # raises a fresh card. None for every other kind.
    rank_lift_alert: str | None = None
    # the start of the starved streak an UPDATE_STARVED card
    # fronts (its ``since``). Part of ``key``, so one card stands for one
    # streak and a snooze holds until a later streak starts. None otherwise.
    update_starved_since: str | None = None
    # set on an INCONSISTENCY card whose record holds a restated
    # retired claim, which changes its title, question and resolve help.
    # Filled with the briefs on the served slice; None for every other card.
    retired_value: RetiredValueBrief | None = None
    # the review actions an INCONSISTENCY card offers, computed
    # from its members' statuses when the slice is served. Every client
    # renders exactly this list. None for every other kind.
    resolve_actions: list[str] | None = None
    # What merging a DUPLICATE_PAIR does to the pair's observer scope, when the
    # two sides are in view for different projects (``merge_scope_note``).
    # Display only; None for every other kind and on a store never rescoped.
    scope_note: str | None = None
    # On a RETRACTED_RESTATEMENT card: whether the finder's ``duplicate_key``
    # rung read the copy as the retracted claim word for word.
    # Then "is it the same claim?" is settled, and the card asks whether the
    # retraction holds for the copy too. None for every other kind, and on a
    # card built before the field existed.
    restates_verbatim: bool | None = None
    # On a RETRACTED_RESTATEMENT card: the sources that still state the copy,
    # when any does. Retracting the belief leaves them as they are, and a later
    # change to one of them can extract the claim again. Display only; None for
    # every other kind and for a copy no current source states.
    source_note: str | None = None
    # a DUPLICATE_GROUP card's carded pairs, the linked sets
    # among its members (claims already joined CO_EVIDENTIAL, one member of
    # the group each), the standing split / dismiss rulings that name two or
    # more of its members (each as its classes, restricted to the members),
    # and its elected survivor, which is the card's key. None for every other
    # kind.
    pairs: list[DuplicateEdge] | None = None
    linked_sets: list[list[str]] | None = None
    prior_rulings: list[list[list[str]]] | None = None
    survivor_id: str | None = None
    # A DEMOTION card's retirement record: the event, the deciding rung and the
    # source dates it compared. Filled with the briefs on the served slice;
    # None for every other kind.
    demotion: DemotionBrief | None = None
    # for each subjectless belief the card names that the relink
    # plan recovered a name for, the subjects it would be linked to. A display
    # of the plan at build time: the accept-subject write plans again and
    # refuses when the plan has moved. Empty for every other kind, and on a
    # card built before the field existed. Never part of ``key``.
    suggested_subjects: dict[str, list[SuggestedSubject]] = Field(default_factory=dict)
    # each member's exposure on an UNEXAMINED_RELIANCE card, read
    # at the build. Empty for every other kind. Never part of ``key``.
    exposures: dict[str, MemberExposure] = Field(default_factory=dict)
    # a STRANDED_REGION card's region, its key (the smallest
    # subject id) in ``region_key``, part of ``key``. None for every other kind.
    region_key: str | None = None
    region: StrandedRegionBrief | None = None
    # on a card whose gestures retire or merge a belief
    # (``RETIRES_OR_MERGES``), the line naming what a belief alone holds on to
    # the main body, when a stitch card offers a link for it. Display only;
    # never part of ``key``, leverage or any gate.
    stake_note: str | None = None
    stake_card: str | None = None
    """The key of the stitch card ``stake_note`` names."""
    # The leverage score (§2), filled by leverage.score_cards.
    leverage: float = 0.0
    # Whether an ACTIVE belief is derived from a belief this card's leverage
    # reads, as scoring counted its dependents. A build-time
    # reading, like ``leverage``; ``None`` on a card scored before it existed.
    built_on: bool | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def title(self) -> str:
        """The kind's human title, e.g. "Open conflict" (from ``KIND_TITLES``).

        A retired-value record's card names the retirement it asks about
        instead.
        """
        if self.retired_value is not None:
            return RETIREMENT_TITLES[self.retired_value.retirement]
        if self.kind is CardKind.SUBJECTLESS_SOURCE and self.suggested_ids():
            return SUGGESTED_SOURCE_TITLE[0]
        return KIND_TITLES[self.kind][0]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def question(self) -> str:
        """The question this kind puts to the curator (from ``KIND_TITLES``).

        A retired-value record's card asks whether the retirement stands
        (``retired_value_question``).
        """
        if self.retired_value is not None:
            return retired_value_question(self.retired_value)
        if self.kind is CardKind.SUBJECTLESS_SOURCE and self.suggested_ids():
            return SUGGESTED_SOURCE_TITLE[1]
        if self.kind is CardKind.RETRACTED_RESTATEMENT and self.restates_verbatim:
            return VERBATIM_RESTATEMENT_QUESTION
        return KIND_TITLES[self.kind][1]

    def suggested_ids(self) -> list[str]:
        """The card's suggested members, in the card's own order.

        A member is suggested when it carries a recovered suggestion. Empty
        for every kind but the two subjectless ones.
        """
        if not self.suggested_subjects:
            return []
        return [pid for pid in self.particle_ids if self.suggested_subjects.get(pid)]

    def unsuggested_ids(self) -> list[str]:
        """The card's members with no suggestion, in the card's own order."""
        chosen = set(self.suggested_ids())
        return [pid for pid in self.particle_ids if pid not in chosen]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def key(self) -> str:
        """Stable identity for snooze / affirm filtering.

        Finder-output-derived, so the same underlying problem yields the same
        key across sessions. Serialized into the queue response (a
        ``@computed_field``) so a client (PWA / Obsidian) can echo the exact
        ``card_key`` back to ``POST /curation/affirm`` / ``snooze``;
        the snooze/affirm filter matches on it.
        """
        if self.kind is CardKind.UNCITED_URL:
            return f"uncited_url:{self.corpus_url}"
        if self.kind is CardKind.FAILED_SNAPSHOTS:
            return "failed_snapshots"
        if self.kind is CardKind.RANK_LIFT:
            return f"rank_lift:{self.rank_lift_alert}"
        if self.kind is CardKind.UPDATE_STARVED:
            return f"update_starved:{self.update_starved_since}"
        if self.kind is CardKind.REFUSED_SNAPSHOTS:
            # A constant: the card is one batch, whatever sources it names.
            return "refused_snapshots"
        if self.kind is CardKind.GATED_SUBJECTS:
            # A constant: the card is one batch, whatever beliefs it covers.
            return "gated_subjects"
        if self.kind is CardKind.SUBJECTLESS_SOURCE:
            # the source, whatever beliefs it currently names.
            return f"subjectless_source:{self.corpus_entry_id}"
        if self.kind is CardKind.UNEXAMINED_RELIANCE:
            # the source (or ``particle:<id>`` with none), whatever
            # beliefs it currently names.
            return f"unexamined_reliance:{self.corpus_entry_id}"
        if self.kind is CardKind.PROPOSED_ABSTRACTION:
            return f"proposed_abstraction:{self.candidate_event_id}"
        if self.kind is CardKind.INCONSISTENCY:
            # one record, one key, whatever its members.
            return f"inconsistency:{self.inconsistency_id}"
        if self.kind is CardKind.STRANDED_REGION:
            # the region, whatever its subjects and candidates.
            return f"stranded_region:{self.region_key}"
        if self.kind is CardKind.DUPLICATE_GROUP:
            # the survivor, whatever members the group has.
            return f"duplicate_group:{self.survivor_id}"
        if self.kind is CardKind.CONTRADICTION and self.particle_ids:
            # Keyed by the finding's claim alone, as before the card carried
            # its partner: a snooze recorded then still holds, and the
            # apply path's ``from_key`` card names the claim its gestures act on.
            return f"{self.kind.value}:{self.particle_ids[0]}"
        if self.kind is CardKind.RETRACTED_RESTATEMENT:
            # the pair, in order (ACTIVE belief, retracted belief),
            # so a dismissal holds for this copy and a later copy of the same
            # claim, a new belief, gets a card of its own.
            return f"{self.kind.value}:" + "|".join(self.particle_ids)
        return f"{self.kind.value}:" + "|".join(sorted(self.particle_ids))

    @classmethod
    def from_key(cls, key: str) -> CurationCard:
        """Reconstruct a minimal card from its ``key`` (the apply-a-gesture path).

        The key round-trips the kind plus the particle ids / URL — enough for
        ``apply_gesture`` to dispatch (the underlying write op re-validates the
        target). ``diagnostic`` and ``leverage`` are not recoverable from the key
        and are left empty. Raises ``ValueError`` on an unparseable key.
        """
        if key == "failed_snapshots":
            return cls(
                kind=CardKind.FAILED_SNAPSHOTS,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.FAILED_SNAPSHOTS),
            )
        if key == "refused_snapshots":
            return cls(
                kind=CardKind.REFUSED_SNAPSHOTS,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.REFUSED_SNAPSHOTS),
            )
        if key == "gated_subjects":
            return cls(
                kind=CardKind.GATED_SUBJECTS,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.GATED_SUBJECTS),
            )
        prefix, sep, rest = key.partition(":")
        if not sep:
            raise ValueError(f"Unrecognized card key {key!r}.")
        if prefix == CardKind.UNCITED_URL.value:
            return cls(
                kind=CardKind.UNCITED_URL,
                corpus_url=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.UNCITED_URL),
            )
        if prefix == CardKind.RANK_LIFT.value:
            if not rest:
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.RANK_LIFT,
                rank_lift_alert=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.RANK_LIFT),
            )
        if prefix == CardKind.UPDATE_STARVED.value:
            if not rest:
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.UPDATE_STARVED,
                update_starved_since=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.UPDATE_STARVED),
            )
        if prefix == CardKind.SUBJECTLESS_SOURCE.value:
            if not rest:
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.SUBJECTLESS_SOURCE,
                corpus_entry_id=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.SUBJECTLESS_SOURCE),
            )
        if prefix == CardKind.UNEXAMINED_RELIANCE.value:
            # The members are read from the served card.
            if not rest or rest == UNEXAMINED_PARTICLE_TOKEN:
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.UNEXAMINED_RELIANCE,
                corpus_entry_id=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.UNEXAMINED_RELIANCE),
            )
        if prefix == CardKind.PROPOSED_ABSTRACTION.value:
            return cls(
                kind=CardKind.PROPOSED_ABSTRACTION,
                candidate_event_id=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.PROPOSED_ABSTRACTION),
            )
        if prefix == CardKind.DUPLICATE_GROUP.value:
            # The members are read from the served card.
            if not rest:
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.DUPLICATE_GROUP,
                survivor_id=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.DUPLICATE_GROUP),
            )
        if prefix == CardKind.STRANDED_REGION.value:
            # The candidates are read from tonight's snapshot.
            if not rest:
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.STRANDED_REGION,
                region_key=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.STRANDED_REGION),
            )
        if prefix == CardKind.INCONSISTENCY.value:
            if not rest:
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.INCONSISTENCY,
                inconsistency_id=rest,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.INCONSISTENCY),
            )
        if prefix == CardKind.RETRACTED_RESTATEMENT.value:
            ids = rest.split("|")
            if len(ids) != 2 or not all(ids):
                raise ValueError(f"Unrecognized card key {key!r}.")
            return cls(
                kind=CardKind.RETRACTED_RESTATEMENT,
                particle_ids=ids,
                diagnostic="",
                suggested_gestures=gestures_for(CardKind.RETRACTED_RESTATEMENT),
            )
        try:
            kind = CardKind(prefix)
        except ValueError as exc:
            raise ValueError(f"Unrecognized card key {key!r}.") from exc
        return cls(
            kind=kind,
            particle_ids=[s for s in rest.split("|") if s],
            diagnostic="",
            suggested_gestures=gestures_for(kind),
        )
