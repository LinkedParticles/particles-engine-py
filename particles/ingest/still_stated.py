# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Ask whether the new text still states a claim the cascade would retire.

When a ``MUTABLE`` source is extracted again, the generation cascade retires
every earlier claim the new reading did not produce. A reading can leave out a
fact the document still states. This module asks the ``STATED`` question of
each such claim, after the write loop and before the cascade:

* :func:`select_asked` is the pure selection (§2): a claim is asked only when
  it has an embedding, no candidate of the pass is near it, and no reading of
  the pass spoke against it;
* :func:`keep_still_stated` gathers the cascade's candidates, runs the ladder
  on each asked claim, records a shadow rung's ``STATED`` in the probe ledger,
  and, for an admitted rung, appends the ref that keeps the claim and records
  one ``CLAIMS_CARRIED`` event;
* :func:`still_stated_notes` are the pass's quality notes.

The rung is pure, so the question costs no model call and runs under the
writer lock with the cascade it precedes. A late pass, an ``ABSENT``
generation and the backfill never reach it.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.duplicate_key import content_hash
from particles.core.ladders import still_stated_ladder
from particles.core.provenance import reobservation_ref
from particles.core.rung_ladder import QuestionKind, RungStamp, StatedVerdict, settle
from particles.core.schema import CorpusEntry, Particle, ProvenanceRefType, Snapshot
from particles.core.still_stated import (
    STILL_STATED_KEY,
    StatedInput,
    anchors,
    carried_before,
    enough_anchors,
    still_stated_annotation,
)
from particles.embeddings import cosine_similarity
from particles.ingest.generation import cascade_candidates
from particles.ingest.ladder_shell import report_settled
from particles.store.event_store import record_claims_carried
from particles.store.particle_store import (
    append_provenance_ref,
    get_embeddings_by_ids,
    get_particles_by_ids,
    set_particle_property,
)
from particles.store.probe_verdict_store import record_rung_verdicts

__all__ = [
    "STILL_STATED",
    "STILL_STATED_SHADOW",
    "StillStatedOutcome",
    "keep_still_stated",
    "select_asked",
    "still_stated_notes",
]

log = logging.getLogger(__name__)

#: Quality-note prefixes.
STILL_STATED = "STILL_STATED"
STILL_STATED_SHADOW = "STILL_STATED_SHADOW"


@dataclass
class StillStatedOutcome:
    """What the question decided for one pass."""

    asked: int = 0
    """Claims put to the ladder."""
    reasked: int = 0
    """…of those, claims an earlier generation was already kept for."""
    shadow: int = 0
    """Shadow ``STATED`` verdicts: claims that would have been kept."""
    no_anchor: int = 0
    """Abstentions because the claim names nothing literal enough to look for."""
    not_found: int = 0
    """Abstentions because an anchor or the word share was missing."""
    not_asked: int = 0
    """Claims not asked: a candidate was near, a reading spoke against the
    claim, or the claim has no embedding."""
    carried: list[str] = field(default_factory=list)
    """Claims an admitted ``STATED`` kept, in the cascade's order."""
    reasked_carried: list[str] = field(default_factory=list)
    """…of those, the re-asks."""
    decided_by: str | None = None
    """The admitted rung that kept them."""

    @property
    def carried_ids(self) -> frozenset[str]:
        return frozenset(self.carried)

    @property
    def stated(self) -> int:
        """Every ``STATED`` verdict, shadow or admitted."""
        return self.shadow + len(self.carried)


def select_asked(
    claims: Sequence[Particle],
    claim_embeddings: Mapping[str, Any],
    candidate_embeddings: Sequence[Any],
    *,
    floor: float,
    spoken_against: Collection[str],
) -> tuple[list[Particle], int]:
    """The claims the question is asked of, and how many it is not.

    A claim is asked only when no candidate of the pass has a content cosine
    of at least ``floor`` to it: one that does is the restatement match's to
    settle, and keeping it here beside its reworded candidate would leave two
    wordings of one fact. A claim with no embedding is not asked, since no
    cosine can show nothing is near it; for the same reason nothing is asked
    when a candidate of the pass has none. A claim in ``spoken_against`` (the
    earlier side of a confirmed contradiction or of an update reading that
    answered ``CHANGES``) is not asked.
    """
    if any(emb is None for emb in candidate_embeddings):
        return [], len(claims)
    asked: list[Particle] = []
    for claim in claims:
        emb = claim_embeddings.get(claim.id)
        if emb is None or claim.id in spoken_against:
            continue
        if any(cosine_similarity(c, emb) >= floor for c in candidate_embeddings):
            continue
        asked.append(claim)
    return asked, len(claims) - len(asked)


def _newest_snapshot(claim: Particle, entry_id: str) -> str | None:
    """The snapshot of ``entry_id`` the claim's latest ``SOURCE`` ref names."""
    return next(
        (
            ref.snapshot_id
            for ref in reversed(claim.provenance)
            if ref.type is ProvenanceRefType.SOURCE and ref.corpus_entry_id == entry_id
        ),
        None,
    )


async def keep_still_stated(
    session: AsyncSession,
    *,
    entry: CorpusEntry,
    snapshot: Snapshot,
    text: str,
    exclude_ids: frozenset[str],
    candidate_embeddings: Sequence[Any],
    spoken_against: Collection[str],
    actor: str = "extract",
) -> StillStatedOutcome:
    """Ask the question of one pass's cascade candidates; keep what an admitted rung finds stated.

    Runs under the writer lock, directly before
    :func:`~particles.ingest.generation.cascade_superseded_generation`, with
    the exclusions the cascade will be given. A shadow ``STATED`` is recorded
    in the probe ledger under the claim's content hash and the snapshot's, and
    the pass writes what it wrote before. An admitted ``STATED`` appends one
    ``SOURCE`` ref naming ``snapshot`` to the claim, sets its ``still_stated``
    annotation and names it in the pass's ``CLAIMS_CARRIED`` event; the caller
    adds :attr:`StillStatedOutcome.carried_ids` to the cascade's exclusions.
    Flushes only.
    """
    outcome = StillStatedOutcome()
    cfg = get_config().generation
    if not cfg.still_stated.enabled or not text.strip():
        return outcome
    gathered = await cascade_candidates(
        session,
        entry_id=entry.entry_id,
        current_snapshot_id=snapshot.snapshot_id,
        exclude_ids=exclude_ids,
    )
    # A late pass measures against a newer generation, whose text this is not;
    # an absence states nothing.
    if (
        gathered is None
        or not gathered.ids
        or gathered.current.late
        or gathered.current.absent
        or gathered.current.snapshot_id != snapshot.snapshot_id
    ):
        return outcome
    by_id = await get_particles_by_ids(session, list(gathered.ids))
    claims = [by_id[pid] for pid in gathered.ids if pid in by_id]
    asked, outcome.not_asked = select_asked(
        claims,
        await get_embeddings_by_ids(session, [c.id for c in claims]),
        candidate_embeddings,
        floor=cfg.restatement.floor,
        spoken_against=spoken_against,
    )
    ladder = still_stated_ladder(frozenset(cfg.still_stated.admitted))
    shadow_rows: dict[RungStamp, dict[tuple[str, str], str]] = {}
    for claim in asked:
        outcome.asked += 1
        reask = carried_before(claim.properties, _newest_snapshot(claim, entry.entry_id))
        outcome.reasked += int(reask)
        settled = settle(ladder, StatedInput(claim.content, text))
        report_settled(QuestionKind.STATED, settled)
        for stamp, verdict in settled.shadow:
            if verdict is StatedVerdict.STATED:
                outcome.shadow += 1
                key = (content_hash(claim.content), snapshot.content_hash)
                shadow_rows.setdefault(stamp, {})[key] = verdict.value
        if settled.verdict is StatedVerdict.STATED and settled.decided_by is not None:
            decided_by = str(settled.decided_by)
            await append_provenance_ref(
                session,
                claim.id,
                reobservation_ref(claim, entry.entry_id, snapshot.snapshot_id),
            )
            await set_particle_property(
                session,
                claim.id,
                STILL_STATED_KEY,
                dict(still_stated_annotation(snapshot.snapshot_id, decided_by)),
            )
            outcome.carried.append(claim.id)
            outcome.decided_by = decided_by
            if reask:
                outcome.reasked_carried.append(claim.id)
        elif not any(v is StatedVerdict.STATED for _, v in settled.shadow):
            # The rung abstained. Whether it had anything to look for needs no
            # second scan of the text.
            if enough_anchors(anchors(claim.content)):
                outcome.not_found += 1
            else:
                outcome.no_anchor += 1
    for stamp, decided in shadow_rows.items():
        await record_rung_verdicts(session, stamp, decided, shadow=True)
    if outcome.carried and outcome.decided_by is not None:
        await record_claims_carried(
            session,
            actor=actor,
            route="still_stated",
            carried_ids=outcome.carried,
            reasked_ids=outcome.reasked_carried,
            decided_by=outcome.decided_by,
            reason="the new text still states the claim",
            entry_id=entry.entry_id,
            snapshot_id=snapshot.snapshot_id,
        )
        log.info(
            "Entry %s: kept %d claim(s) the new text still states (snapshot %s)",
            entry.entry_id[:8],
            len(outcome.carried),
            snapshot.snapshot_id[:8],
        )
    return outcome


def still_stated_notes(outcome: StillStatedOutcome) -> list[str]:
    """The pass's quality notes: claims kept, and claims that would have been."""
    notes: list[str] = []
    if outcome.carried:
        notes.append(
            f"{STILL_STATED}: {len(outcome.carried)} claim(s) kept because the new text "
            "still states them"
        )
    if outcome.shadow:
        notes.append(
            f"{STILL_STATED_SHADOW}: {outcome.shadow} claim(s) the new text still states "
            "would have been kept"
        )
    return notes
