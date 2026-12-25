# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Cross-pass exact-duplicate suppression at write time, and the
rejected-value tombstone.

The tombstone is :data:`JUDGMENT_RETIREMENTS`: a claim retired by a judgment
about its value keeps its identity key, and a later restatement of that key is
held for review instead of re-entering ACTIVE (the pipeline's
``_hold_retired_reassertion``). The key is the one this module's duplicate
index uses, so the retired row itself is the tombstone. A ``corpus delete``
that removes the row's only source removes the tombstone with it, and a
content-free tombstone that would survive the delete is not built yet
(D1).

The prevention-side twin of Tier-A auto-merge, and the cross-pass
sibling of :mod:`particles.ingest.candidate_dedup` (which folds duplicates
*within* one extraction pass). Both share one notion of "the same
content" — :mod:`particles.core.duplicate_key`.

**The leak this closes.** ``extract_snapshot`` scopes §6.6 conflict resolution
to the *same corpus entry* (deliberate), so a claim already ACTIVE
from another entry is invisible to every rung; and widening that scope would not
help, because an exact duplicate reaches ``resolve_conflict`` step 2, finds no
contradiction signal, returns ``CORROBORATES``, and is written as a *second*
ACTIVE particle. Measured on the live store 2026-07-25: 3,411 of 21,650
particles minted over eight days were verbatim copies of claims already held
(15.8 %), one per re-extraction of re-deposited harvest material.

**The rung.** Before §6.6 sees a candidate, ask a deterministic question: *is
this exact claim already ACTIVE?* If so, do not mint a second particle — append
the candidate's provenance ref to the existing one
(:func:`particles.store.particle_store.append_provenance_ref`) so the new
source's evidence still lands, on the ACTIVE read surface rather than behind a
graph walk.

**Deliberately not similarity.** No cosine, no LLM, no threshold — ever.
Measurement showed that below exact identity cosine does not order
duplicate-likelihood (the 0.97–0.99 band hand-scores *worse* than 0.95–0.97),
and its worst false positive — ``claude-opus-4-6`` vs ``claude-opus-4-5`` —
sits at 0.9951. A threshold here would silently drop claims differing by one
load-bearing token.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.duplicate_key import content_hash, duplicate_key
from particles.core.observer_scope import BeliefScope
from particles.core.open_enum import is_unrecognised
from particles.core.schema import Particle, is_truth_apt
from particles.core.stance import holder_from_properties
from particles.core.status import Status, StatusReason
from particles.core.told import is_told
from particles.extraction.polarity import is_non_asserted
from particles.extraction.scope import is_excluded_document_meta
from particles.store.observer_scope_join import load_scopes
from particles.store.particle_store import (
    get_active_particles_by_content_hashes,
    get_particles_by_content_hashes_and_state,
    get_retired_at,
)

log = logging.getLogger(__name__)

# The identity tuple two claims must share: normalized content, subject-id set,
# stance holder.
DuplicateKey = tuple[str, frozenset[str], str | None]

# A retirement stamp older than any real one, for a row stored before the
# column existed.
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def is_suppression_eligible(particle: Particle) -> bool:
    """Whether a particle may participate in suppression at all.

    The same exclusions auto-merge inherits, for the same reasons:

    * **non-truth-apt** — an opinion or a document's constitutive
      rule has no shared truth to be "the same claim" about.
    * **DOCUMENT_META** / **non-asserted** — off the
      conflict surface entirely; these are written straight to ACTIVE and the
      duplicate machinery never touches them.

    Applied to *both* sides, so an ineligible candidate is never suppressed and
    an ineligible existing particle is never suppressed *into*.
    """
    if not is_truth_apt(particle):
        return False
    return not (
        is_excluded_document_meta(particle.properties) or is_non_asserted(particle.properties)
    )


def particle_key(particle: Particle) -> DuplicateKey:
    """The identity tuple for a stored or candidate particle."""
    return duplicate_key(
        particle.content,
        particle.subject_ids,
        holder_from_properties(particle.properties),
    )


class DuplicateIndex:
    """In-memory identity index for one write pass.

    Built once from a single indexed store probe, then **maintained in place**
    as particles are written — so a candidate suppresses against a sibling
    written earlier in the same pass, not only against pre-existing rows. This
    mirrors the ``candidate_cache`` discipline in
    :func:`particles.ingest.pipeline.reconcile_and_insert`.

    First-writer-wins: the earliest-registered particle for a key is the one
    later duplicates are suppressed into, which makes a re-run idempotent.
    """

    def __init__(
        self,
        existing: Iterable[Particle] = (),
        *,
        exclude_ids: frozenset[str] = frozenset(),
    ) -> None:
        self._by_key: dict[DuplicateKey, Particle] = {}
        self._told_by_key: dict[DuplicateKey, Particle] = {}
        self._exclude_ids = exclude_ids
        for particle in existing:
            self.add(particle)

    def add(self, particle: Particle) -> None:
        """Register a written / existing ACTIVE particle as a suppression target."""
        if particle.id in self._exclude_ids or not is_suppression_eligible(particle):
            return
        if is_told(particle.properties):
            # A told claim is never a suppression target: an
            # observed restatement folded into it would be keyed by its teller.
            # It is kept apart, so that restatement is linked to it instead.
            self._told_by_key.setdefault(particle_key(particle), particle)
            return
        self._by_key.setdefault(particle_key(particle), particle)

    def find(self, particle: Particle) -> Particle | None:
        """The ACTIVE particle already holding this exact claim, if any."""
        if not is_suppression_eligible(particle):
            return None
        return self._by_key.get(particle_key(particle))

    def find_told(self, particle: Particle) -> Particle | None:
        """The earliest told claim holding this exact claim, when no observed one does.

        An observed candidate whose only twin is told is minted, not folded,
        and linked to that twin.
        """
        if not is_suppression_eligible(particle) or is_told(particle.properties):
            return None
        return self._told_by_key.get(particle_key(particle))


async def build_duplicate_index(
    session: AsyncSession,
    contents: Sequence[str],
    *,
    exclude_ids: frozenset[str] = frozenset(),
) -> DuplicateIndex:
    """Load the suppression index for a pass in one indexed probe.

    ``exclude_ids`` is load-bearing, not an optimisation: a reindex passes the
    particles it is *about* to supersede, and suppressing a fresh candidate into
    one of those would retire the claim's only surviving copy — the claim would
    vanish from the store entirely. The §6.6 candidate set excludes the same ids
    for the analogous reason.
    """
    hashes = [content_hash(c) for c in contents]
    rows = await get_active_particles_by_content_hashes(session, hashes)
    return DuplicateIndex(rows, exclude_ids=exclude_ids)


# the retirements that encode a *judgment about the value* — a
# person (or a review-derived policy acting on a person's judgment) decided
# this claim should not be believed as stated. A re-emitted twin of any of
# these is quarantined for review rather than re-minted ACTIVE.
#
# Deliberately NOT in this set, because each encodes something other than a
# verdict on the value: SOURCE_RETRACTED (the *source* was withdrawn — another
# source making the same claim is new evidence), SUPERSEDED_BY_REINDEX and
# DOCUMENT_SUPERSEDED (a newer generation replaced it), SUPERSEDED_BY_REANCHOR
# (its referent moved and a dated restatement replaced it), DUPLICATE_MERGED (an
# identical copy folded away — the claim is still ACTIVE elsewhere),
# VALIDITY_EXPIRED (time, not judgment), and the trust-differential demotions
# TRUST_DEMOTED / LOWER_TRUST_SOURCE (a policy about sources, not a verdict on
# the claim). CONFLICT_PENDING is handled separately below: it is a hold
# awaiting judgment, not a judgment.
JUDGMENT_RETIREMENTS: tuple[tuple[Status, StatusReason], ...] = (
    (Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION),
    (Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION),
    (Status.PROVENANCE_STALE, StatusReason.CONFLICT_RESOLVED),
)

# A twin already sitting in quarantine (an ordinary §6.6 loser, or an earlier
# hold). Re-encountering it appends the new observation to the held
# row rather than opening a second hold — what makes a repeated reindex of an
# unchanged source idempotent instead of a wrapper per run.
PENDING_HOLD: tuple[tuple[Status, StatusReason], ...] = (
    (Status.PROVENANCE_STALE, StatusReason.CONFLICT_PENDING),
)


#: The asserter an interchange import stamps on every unit it stores
#: (``particles.interchange.store.IMPORT_ASSERTER``, which imports this package,
#: so the value is repeated here; a test pins the two equal).
IMPORTED_BY = "interchange-import"


async def _status_came_with_a_bundle(session: AsyncSession, particle: Particle) -> bool:
    """Whether ``particle``'s non-ACTIVE status is no judgment this store made about it.

    An import admits ACTIVE units only, and the rule reads
    provenance, not status: the import's asserter and no ``retired_at``, so the
    row never left ACTIVE in this store; an imported claim this store later
    retired carries one (security review 2026-10-31-3, AF3). Two kinds of row
    match. One is a row an import stored non-ACTIVE before, when a
    bundle's author chose the status and its reason named nobody's judgment
    here. The other is a hold this store's reconciliation opened on an
    imported claim, born non-ACTIVE the same way: a re-assertion then meets
    the claim the import was held behind, and is held again there.
    """
    return (
        particle.asserted_by == IMPORTED_BY and await get_retired_at(session, particle.id) is None
    )


#: The statuses a judgment retirement leaves a claim in. A retired claim in one
#: of them whose reason this SDK does not know is read as a judgment, because
#: reading it as none would let a value a person rejected under a newer reason
#: come back believed.
JUDGMENT_STATUSES: tuple[Status, ...] = tuple(dict.fromkeys(s for s, _ in JUDGMENT_RETIREMENTS))


def is_judgment_retired(particle: Particle) -> bool:
    """True when the particle left ACTIVE by a judgment about its value.

    An unknown reason on a judgment status counts as one.
    """
    if (particle.status, particle.status_reason) in JUDGMENT_RETIREMENTS:
        return True
    return particle.status in JUDGMENT_STATUSES and is_unrecognised(particle.status_reason)


def is_pending_hold(particle: Particle) -> bool:
    """True for a quarantined row awaiting review."""
    return (particle.status, particle.status_reason) in PENDING_HOLD


async def build_retired_value_index(
    session: AsyncSession,
    contents: Sequence[str],
    *,
    exclude_ids: frozenset[str] = frozenset(),
) -> DuplicateIndex:
    """Load the retired-value index for a pass in one indexed probe.

    Registers, under the exact-duplicate identity key, every judgment-retired twin
    (:data:`JUDGMENT_RETIREMENTS`) and every pending hold (:data:`PENDING_HOLD`)
    of some candidate. Pending holds are registered **first** so that, where
    both exist for one key, a re-emitted candidate lands on the open hold (one
    review lifts everything) rather than opening a second one.

    Consulted *after* the ACTIVE index: a claim that is currently believed
    somewhere absorbs the observation before any retired twin is
    considered — the value is not in dispute if the store holds it ACTIVE.

    A row whose status an interchange import kept is left out: its retirement
    or hold is the bundle's, not a judgment made here, and registering it
    would let a bundle hold or absorb every later assertion of its text
    (security review 2026-10-31-3, AF3, AF4). An imported claim this store
    later retired is registered as any other.
    """
    hashes = [content_hash(c) for c in contents]
    pending = await get_particles_by_content_hashes_and_state(session, hashes, PENDING_HOLD)
    retired = await get_particles_by_content_hashes_and_state(
        session, hashes, JUDGMENT_RETIREMENTS, unrecognised_reason_statuses=JUDGMENT_STATUSES
    )
    rows = [p for p in [*pending, *retired] if not await _status_came_with_a_bundle(session, p)]
    return DuplicateIndex(rows, exclude_ids=exclude_ids)


#: The one retirement that carries to a verbatim copy: the
#: operator, or the asserting principal, withdrew the claim. A supersession and
#: a conflict resolution name a replacement or a winner, so a restatement of
#: theirs keeps the hold and its review.
CARRYING_RETIREMENT: tuple[tuple[Status, StatusReason], ...] = (
    (Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION),
)

#: The key: normalized content and stance holder, no subjects.
RetractionKey = tuple[str, str | None]


def retraction_key(particle: Particle) -> RetractionKey:
    """The text-and-holder key an explicit retraction carries under.

    The subject-id set is left out on purpose: the retraction judged the
    text, and the subjects are a regenerable reading of it that varies
    between extractions. The holder is kept: a claim a document or a person is
    said to hold is a report of the claim, not the claim.
    """
    holder = holder_from_properties(particle.properties)
    norm, _, _ = duplicate_key(particle.content, (), holder)
    return norm, holder


@dataclass(frozen=True)
class Retraction:
    """An explicitly retracted claim a candidate restates, with its ever-scope."""

    particle: Particle
    scope: BeliefScope
    """The retracted claim's scope over every snapshot its sources ever
    attested."""


class RetractionIndex:
    """Explicitly retracted claims by text and holder, for one write pass.

    Where several retracted claims share a key, the one retracted most
    recently is kept (§4). Nothing is added during the pass: a carried
    candidate mints nothing, and a claim retracted mid-pass is not a
    retraction the pass was asked to honour.
    """

    def __init__(
        self, retractions: Iterable[Retraction] = (), holds: Iterable[Particle] = ()
    ) -> None:
        self._by_key: dict[RetractionKey, Retraction] = {
            retraction_key(r.particle): r for r in retractions
        }
        self._holds: dict[RetractionKey, Particle] = {}
        for hold in holds:
            self._holds.setdefault(retraction_key(hold), hold)

    def find(self, particle: Particle) -> Retraction | None:
        """The explicit retraction ``particle`` restates word for word, if any."""
        if not is_suppression_eligible(particle):
            return None
        return self._by_key.get(retraction_key(particle))

    def open_hold(self, particle: Particle) -> Particle | None:
        """An open hold of ``particle``'s text and holder, whatever its subjects.

        A copy the retraction does not cover is held under the text-and-holder
        key (§3), so a later copy whose subjects were read otherwise must land
        on that hold too, not open a second review of the same text (§4).
        """
        if not is_suppression_eligible(particle):
            return None
        return self._holds.get(retraction_key(particle))


async def build_retraction_index(session: AsyncSession, contents: Sequence[str]) -> RetractionIndex:
    """Load the explicit retractions some candidate restates, in one indexed probe.

    The probe is the retired-value one over
    :data:`CARRYING_RETIREMENT`, keyed on the content hash, which the subject
    set does not enter. A row whose status came with an interchange bundle is
    left out, as the retired-value index leaves it out: no one here retracted
    it. Each kept claim's ever-scope is read in one batch.
    """
    hashes = [content_hash(c) for c in contents]
    rows = await get_particles_by_content_hashes_and_state(session, hashes, CARRYING_RETIREMENT)
    latest: dict[RetractionKey, tuple[datetime, Particle]] = {}
    for row in rows:
        if not is_suppression_eligible(row) or await _status_came_with_a_bundle(session, row):
            continue
        when = await get_retired_at(session, row.id) or _EPOCH
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        key = retraction_key(row)
        if key not in latest or (when, row.id) > (latest[key][0], latest[key][1].id):
            latest[key] = (when, row)
    kept = [p for _, p in latest.values()]
    if not kept:
        return RetractionIndex()
    scopes = await load_scopes(session, kept, current_only=False)
    pending = await get_particles_by_content_hashes_and_state(session, hashes, PENDING_HOLD)
    holds = [
        p
        for p in pending
        if is_suppression_eligible(p) and not await _status_came_with_a_bundle(session, p)
    ]
    return RetractionIndex((Retraction(p, scopes[p.id]) for p in kept), holds)


def retraction_carried_note(count: int) -> str:
    """The disclosure line for the candidates a retraction carried to."""
    return (
        f"RETRACTION_CARRIED: {count} candidate(s) restated word for word an explicitly "
        f"retracted claim, in a scope the retraction covers; each source was "
        f"recorded on the retracted claim and no particle was minted"
    )


def retired_value_note(quarantined: int, absorbed: int) -> str:
    """The disclosure line for an extraction pass's quality notes."""
    return (
        f"RETIRED_VALUE_QUARANTINED: {quarantined} candidate(s) re-asserted a claim an "
        f"operator or reviewer had retired; each was stored quarantined "
        f"(CONFLICT_PENDING) behind an INCONSISTENCY record for review instead of "
        f"re-entering ACTIVE, and {absorbed} further observation(s) were recorded on a "
        f"hold already awaiting review"
    )


def suppression_note(count: int) -> str:
    """The disclosure line for an extraction pass's quality notes.

    Suppression must never be silent — an operator has to be able to see that a
    pass "produced N particles and suppressed M" without querying the store.
    """
    return (
        f"DUPLICATE_SUPPRESSED: {count} candidate(s) already held verbatim by an "
        f"ACTIVE particle; provenance recorded on the existing particle(s) "
        f"instead of minting duplicates"
    )
