# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""LLM-assisted contradiction detector (L-SEM-01).

Generate candidate pairs across **all** ACTIVE truth-apt particles store-wide
(across corpus entries) by embedding cosine similarity, and ask the
LLM whether each above-threshold pair contradicts. The similarity gate
(``lint.contradiction_candidate_threshold``) is what bounds the candidate set:
only the cheap cosine comparison is O(n²); the expensive LLM probe runs only on
near-neighbour pairs (review F4.3).

This is the contradiction pole of the candidate-pair machinery the
corroboration check ``suggest_co_evidential`` (``L-IDX-01``) already
uses. Unlike co-evidence — which is inherently within a single Subject — a
contradiction can straddle two Subjects the resolver split apart, so this pass
is store-wide, not subject-scoped.

Pairs already linked CO_EVIDENTIAL (§6.10) are skipped — those
particles have been judged paraphrases of the same claim, not contradictions,
so running the LLM check on them would produce a false positive.

The probe is the store's single largest LLM consumer by call count (the nightly
cycle caps it at ``audit.max_contradiction_probes``, currently 1000), and every
probe is independent of every other. A caller that sets
``ContradictionProbeControl.latency_tolerant`` therefore gets the whole planned
prefix submitted as one asynchronous batch at half the token price;
an interactive caller keeps the sequential loop. Same prompt, same parser, same
verdicts either way.

Every answer the probe and its second reading give is recorded in the
probe-verdict ledger, keyed by both claims' content hashes and the
prompt's version. A pair the ledger already cleared is not asked again while
both claims and the prompt are unchanged; it is counted in
``ContradictionProbeControl.previously_cleared`` and never takes a probe from
the cap.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.contradiction_disclosure import (
    READING_OBSERVED,
    READING_STANDING,
    ConfirmedPair,
)
from particles.core.duplicate_key import content_hash
from particles.core.equivalence import co_evidential_components
from particles.core.ladders import ClaimPair, NormalizedForms, contradiction_ladder
from particles.core.observer_scope import (
    UNATTRIBUTED_SCOPE,
    BeliefScope,
    PairPrecondition,
    pair_precondition,
)
from particles.core.probe_verdict import (
    ProbeKind,
    VerdictKey,
    prompt_hash,
    verdict_key,
)
from particles.core.rung_ladder import (
    ContradictionVerdict,
    CostClass,
    Ladder,
    QuestionKind,
    Rung,
    RungStamp,
)
from particles.core.schema import (
    LintFinding,
    Particle,
    RelationCreatedBy,
    RelationType,
)
from particles.core.status import Status
from particles.extraction.polarity import is_non_asserted
from particles.extraction.scope import is_excluded_document_meta
from particles.ingest.ladder_shell import report

# The second reading moved to ``ingest`` so extraction can call it;
# its names are re-exported here for the census and for callers that import
# them from this module.
from particles.ingest.second_reading import (
    _PROBE_RESPONSE_SCHEMA,
    _VERIFY_INSTRUCTION,
    _VERIFY_OBSERVED_INSTRUCTION,
    _VERIFY_PASSAGE_CHARS,
    ClaimContext,
    ProbeVerdict,
    SourceKind,
    _claim_context_for,
    _claim_kind,
    _claim_source,
    _ClaimSource,
    _llm_verify_contradiction,
    _parse_probe_verdict,
    _verify_request,
    claim_context,
    one_line,
    read_pairs,
    reading_for,
    second_reading_prompt_hash,
    source_kind,
)
from particles.llm import purpose_allowed, would_batch
from particles.llm.breaker import PROBE_MAX_TOKENS
from particles.llm.usage import SamplingObservation, observe_sampling
from particles.operations._llm import (
    _llm_call,
    _llm_call_many,
    llm_circuit_open,
    record_unusable_reply,
)
from particles.operations.candidate_pairs import (
    CandidatePair,
    PairTable,
    enumerate_pair_table,
)
from particles.operations.probe_ledger import (
    RecordedReading,
    model_label,
    recall_all,
    recall_readings,
    remember,
    remember_rungs,
)
from particles.store.candidate_cache import load_active_candidates
from particles.store.observer_scope_join import lens_may_engage, load_scopes
from particles.store.particle_store import (
    get_particles_by_ids,
)

if TYPE_CHECKING:
    from particles.llm import CompletionRequest

__all__ = [
    "READING_OBSERVED",
    "READING_STANDING",
    "_PROBE_RESPONSE_SCHEMA",
    "_VERIFY_INSTRUCTION",
    "_VERIFY_OBSERVED_INSTRUCTION",
    "_VERIFY_PASSAGE_CHARS",
    "CensusLadder",
    "ClaimContext",
    "ContradictionProbeControl",
    "Disagreements",
    "UNANSWERED",
    "ProbeAnswer",
    "ProbeVerdict",
    "RereadOutcome",
    "SourceKind",
    "_ClaimSource",
    "_claim_context_for",
    "_claim_kind",
    "_claim_source",
    "_llm_verify_contradiction",
    "_parse_probe_verdict",
    "_verify_request",
    "claim_context",
    "contradiction_partner",
    "census_ladder",
    "count_disagreements",
    "one_line",
    "probe_prompt_hash",
    "reading_for",
    "reread_stale_pairs",
    "source_kind",
]

log = logging.getLogger(__name__)

_KIND = QuestionKind.CONTRADICTION


class CensusLadder(BaseModel):
    """What the contradiction ladder did in one census (§ 7.4).

    Rides the run record beside the probe counts, so the claim that the
    deterministic rungs carry the load is read from the record, not asserted.
    """

    #: Candidate pairs the deterministic rungs were asked about.
    pairs_evaluated: int = 0
    #: Pairs each deterministic rung answered (``name@version`` → count); none
    #: of them reached the probe.
    decided: dict[str, int] = Field(default_factory=dict)
    #: Pairs dropped because an earlier pair in probe order asks about the same
    #: two texts: the cap buys distinct pairs.
    repeated_pairs: int = 0
    #: Pairs probed, all distinct by their two texts.
    probed_distinct: int = 0
    #: Probed pairs whose two texts are one normalised sentence. The duplicate
    #: key in front of the probe holds this at zero (bar: below 5 %).
    probed_identical: int = 0
    #: The cap was split by the observer precondition (the ruling).
    observer_ordered: bool = False
    #: Probes the cap reserved for cross-scope pairs.
    cross_scope_reserved: int = 0
    #: Probes sent to pairs some single reader sees, and to cross-scope pairs.
    in_scope_probed: int = 0
    cross_scope_probed: int = 0

    def payload(self) -> dict[str, object]:
        """The run record's block."""
        return self.model_dump(mode="json")


def census_ladder(forms: NormalizedForms | None = None) -> Ladder[ClaimPair, ContradictionVerdict]:
    """The census's contradiction ladder at the current prompt versions.

    ``forms`` is the run's memo of normalised texts: the duplicate-key rung is
    asked of every candidate pair, so one census normalises each text once
    through it rather than twice per pair.
    """
    return contradiction_ladder(probe_prompt_hash(), second_reading_prompt_hash(), forms=forms)


class _PairRungs:
    """The ladder's deterministic rungs, asked of every candidate pair before the probe.

    Called by the pair enumeration in place of its last rule. A pair a rung
    answers ``NO`` is dropped there and never costs a probe; a shadow rung's
    verdict is kept and the pair goes on. No deterministic rung of the census
    answers ``YES`` yet; one that did would hand its pair on as flagged.

    Only a shadow rung's decisions become ledger rows: those
    are the rows its admission bar accumulates against the probe's answers.
    An admitted rung's load is on the run tally and nothing reads a row of
    its own; on the owner's store the generic guard decides some 128,000
    pairs a census, which is that many rows per rung version for no reader.
    A row is keyed on the two texts, so a shadow rung whose verdict reads
    more than the texts (``Rung.content_keyed`` false) is counted on the tally
    and writes none: two records of one text need not share its verdict.
    """

    def __init__(self, ladder: Ladder[ClaimPair, ContradictionVerdict]) -> None:
        self.rungs: list[Rung[ClaimPair, ContradictionVerdict]] = [
            r for r in ladder.rungs if r.cost < CostClass.MODEL and not r.confirming
        ]
        self.evaluated = 0
        self.ran: Counter[RungStamp] = Counter()
        self.counts: dict[RungStamp, Counter[str]] = {r.stamp: Counter() for r in self.rungs}
        self.rows: dict[RungStamp, dict[VerdictKey, str]] = {}
        self.flagged: list[tuple[CandidatePair, str]] = []
        self.flagged_by: dict[tuple[str, str], RungStamp] = {}

    def __call__(self, a: Particle, b: Particle) -> bool:
        self.evaluated += 1
        pair = (a, b)
        for rung in self.rungs:
            if not rung.applies(pair):
                continue
            assert rung.decide is not None  # a census pair rung is declared with its decide
            self.ran[rung.stamp] += 1
            verdict = rung.decide(pair)
            if verdict is ContradictionVerdict.ABSTAIN:
                continue
            self.counts[rung.stamp][verdict.value] += 1
            if rung.shadow:
                if rung.content_keyed:
                    key = verdict_key(ProbeKind.CONTRADICTION, a.content, b.content)
                    self.rows.setdefault(rung.stamp, {})[key] = verdict.value
                continue
            if verdict is ContradictionVerdict.YES:
                self.flagged_by[(a.id, b.id)] = rung.stamp
            return verdict is ContradictionVerdict.NO
        return False

    @property
    def shadow(self) -> frozenset[RungStamp]:
        return frozenset(r.stamp for r in self.rungs if r.shadow)

    def tally(self, out: CensusLadder) -> None:
        """Report every rung's verdicts and abstentions to the run tally."""
        out.pairs_evaluated = self.evaluated
        for rung in self.rungs:
            counts = self.counts[rung.stamp]
            section = "shadow" if rung.shadow else "rungs"
            for verdict, n in counts.items():
                report(_KIND, section, rung.stamp, verdict, n)
                if not rung.shadow:
                    report(_KIND, "settled", rung.stamp, verdict, n)
            report(
                _KIND,
                section,
                rung.stamp,
                ContradictionVerdict.ABSTAIN.value,
                self.ran[rung.stamp] - sum(counts.values()),
            )
            if not rung.shadow and counts:
                out.decided[str(rung.stamp)] = sum(counts.values())


@dataclass
class ContradictionProbeControl:
    """Caller-supplied bounding for the LLM probe, plus the probe census.

    The candidate-set seam for the store-wide probe: a
    caller that must bound the probe's LLM cost — the audit's §4 cost
    envelope — passes one of these down
    ``run_memory_audit → collect_cards → run_lint → _check_contradictions``.
    The *in* fields cap, scope, and observe the probe loop; the *out* fields
    are filled by the detector so the caller can disclose "probed X of Y
    candidate pairs" (honesty stance) without any return-shape
    change along the chain. ``particles lint`` itself passes nothing and stays
    uncapped, store-wide.
    """

    #: Probe at most this many candidate pairs (highest similarity first).
    #: ``None`` = unbounded (the ``particles lint`` behaviour).
    max_probes: int | None = None
    #: When set, a candidate pair is kept only if at least one side's particle
    #: id is in this set (the audit's ``--scope harvested`` mode). ``None`` =
    #: store-wide. An empty set keeps no pairs. Surviving pairs are probed in
    #: two tiers: pairs with **both** sides in scope first, mixed
    #: pairs second — so a binding ``max_probes`` never starves the
    #: intra-harvest pairs behind higher-similarity coincidental cross-pairs.
    scope_particle_ids: frozenset[str] | None = None
    #: Called after each LLM probe with ``(done, total_planned)`` where
    #: ``total_planned = min(candidate_pairs, max_probes)``.
    on_progress: Callable[[int, int], None] | None = None
    #: The caller asserts nobody is waiting on this probe, so the planned pairs
    #: may be submitted as one asynchronous half-price batch instead of N
    #: sequential calls. Set by the nightly consolidation cycle;
    #: left ``False`` by ``particles lint`` and the interactive memory audit,
    #: which must not trade an answer-in-seconds for an answer-in-hours. Under
    #: a batch the probes are all in flight at once, so ``on_progress`` reports
    #: the whole planned prefix when the batch lands rather than pair by pair.
    latency_tolerant: bool = False
    #: Read each pair the probe flagged a second time before it becomes a
    #: finding: on ``llm.verification``, with each claim's source
    #: passage, note name and note date. Only confirmed pairs are reported as
    #: ``CONTRADICTION``. Set by the memory audit, the nightly census, card
    #: collection and ``particles lint`` while
    #: ``audit.verify_contradictions`` is on.
    verify: bool = False
    #: Under ``verify``, report each flag the second reading did not confirm as
    #: a ``CONTRADICTION_UNCONFIRMED`` finding at ``WARNING`` instead of dropping
    #: it, and each pair an earlier second reading rejected from the ledger,
    #: without a call (§2). Set by ``particles lint`` alone: the
    #: audit, the census and card collection count confirmed pairs only.
    report_unconfirmed: bool = False
    #: Called once before the second readings are sent with ``(planned, usd)``:
    #: how many will be read and their list-price estimate (``None`` when the
    #: model is unpriced), so an interactive caller can say what they cost
    #: before it pays.
    on_verify_plan: Callable[[int, float | None], None] | None = None
    #: Second readings at most, spent in probe order. ``None`` = every flag.
    #: A flag past the cap, or one whose second reading failed, is counted in
    #: ``unverified`` and is not reported.
    max_verifications: int | None = None
    #: Called after each second reading with ``(done, total_planned)``, so the
    #: phase is never silent. ``total_planned`` is the flag count,
    #: bounded by ``max_verifications``.
    on_verify_progress: Callable[[int, int], None] | None = None
    #: Pairs never probed, as unordered id pairs: the pairs a census record
    #: already discloses. ``None`` = none. ``particles lint``
    #: passes nothing and stays exhaustive.
    exclude_pairs: frozenset[frozenset[str]] | None = None
    #: Claims a session reached inside ``curation.reach.window_days``, shown,
    #: served or used. ``None`` = not read: no reached tier, and
    #: the order is the one before. Under a scope, a pair of two
    #: reached claims is a candidate even when neither is in the scope (§2).
    reached_particle_ids: frozenset[str] | None = None
    #: Under ``max_probes``, the share of the cap spent on pairs with a
    #: reached side, after the cross-scope reservation.
    reached_share: float = 0.0

    #: Out: pairs that survived every gate (similarity, scope, co-evidential,
    #: stance) — the pairs an unbounded probe would have checked.
    candidate_pairs: int = 0
    #: Out: the intra-scope subset of ``candidate_pairs`` — pairs with **both**
    #: sides in ``scope_particle_ids`` (0 when no scope is set). The audit
    #: renders the tier split from this.
    intra_scope_pairs: int = 0
    #: Out: pairs that passed every gate but were not probed because the
    #: probe-verdict ledger already holds a NO for them under the current
    #: prompt (or, under ``verify``, a NO from the second reading): the claims
    #: are unchanged since they were cleared. Not counted in
    #: ``candidate_pairs``, so they never consume ``max_probes``.
    previously_cleared: int = 0
    #: Out: of ``candidate_pairs``, the pairs with a reached side, tier R,
    #: counted after the ledger.
    reached_pairs: int = 0
    #: Out: of ``probes_run``, the pairs with a reached side.
    reached_probed: int = 0
    #: Out: pairs actually sent to the LLM probe.
    probes_run: int = 0
    #: Out: pairs the probe answered YES for, with the pairs a
    #: deterministic rung flagged without a probe.
    flagged: int = 0
    #: Out: of ``flagged``, the pairs a deterministic rung flagged unprobed.
    rung_flagged: int = 0
    #: Out, under ``verify``: second readings actually sent (for call accounting).
    verifications_run: int = 0
    #: Out, under ``verify``: flagged pairs the second reading confirmed.
    confirmed: int = 0
    #: Out, under ``verify``: flagged pairs never read a second time (past
    #: ``max_verifications``, or the call failed). Reported only under
    #: ``report_unconfirmed``.
    unverified: int = 0
    #: Out, under ``verify``: flagged pairs a second reading in this run rejected.
    rejected: int = 0
    #: Out, under ``verify``: those pairs as ``(a, b)`` particles, in probe
    #: order: tonight's census changes, put to the update question.
    rejected_pairs: list[tuple[Particle, Particle]] = field(default_factory=list)
    #: Out, under ``report_unconfirmed``: pairs a recorded second reading had
    #: rejected, reported from the ledger without a probe or a call. Counted
    #: apart from ``previously_cleared``, which they are not part of.
    rejected_earlier: int = 0
    #: Out, under ``verify``: the commonest reason flags went unread, when any
    #: did: ``"egress"`` (the verification endpoint is refused),
    #: ``"llm_unavailable"`` (a failed call or the breaker), ``"cap"`` (past
    #: ``max_verifications``).
    unread_reason: str | None = None
    #: Out, under ``verify``: unread flags by cause, the keys of ``unread_reason``.
    unread_reasons: dict[str, int] = field(default_factory=dict)
    #: Out, under ``verify``: second readings planned, and their list-price
    #: estimate in US$ (``None`` when the model is unpriced).
    planned_readings: int = 0
    readings_estimate_usd: float | None = None
    #: Out: reported pairs whose two claims came from one note, so
    #: a caller can say how many of its findings cross notes.
    same_source_findings: int = 0
    #: Out: every reported pair as ``(particle_a, particle_b, same_source)``,
    #: in report order, for :meth:`disagreements`.
    finding_pairs: list[tuple[str, str, bool]] = field(default_factory=list)
    #: Out, under ``verify``: every confirmed pair with the second reading's
    #: reason, in probe order. What the nightly disclosure pass reads.
    confirmed_pairs: list[ConfirmedPair] = field(default_factory=list)
    #: Out: what the contradiction ladder did.
    ladder: CensusLadder = field(default_factory=CensusLadder)

    @property
    def capped(self) -> bool:
        """True when ``max_probes`` left candidate pairs unprobed."""
        return self.probes_run < self.candidate_pairs

    def disagreements(self) -> Disagreements:
        """The reported pairs grouped into disagreements."""
        return count_disagreements(self.finding_pairs)


@dataclass(frozen=True)
class Disagreements:
    """Reported contradiction pairs grouped by the claims they share."""

    #: Groups of pairs connected through a shared claim; each counts once.
    groups: int
    #: Groups whose every pair came from one note.
    within_one_note: int
    #: Pairs grouped.
    pairs: int


def count_disagreements(pairs: Sequence[tuple[str, str, bool]]) -> Disagreements:
    """Count disagreements: pairs connected through a shared claim count once.

    Two notes often disagree through more than one claim pair (one claim
    against two phrasings of the other), and one claim can disagree with
    claims in two other notes; either way the reader has one thing to resolve.
    Pure: ``pairs`` are ``(particle_a, particle_b, same_source)``. A group is
    within one note when every pair in it is.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in pairs:
        parent[find(a)] = find(b)
    cross_note_roots = {find(a) for a, _, same in pairs if not same}
    roots = {find(a) for a, _, _ in pairs}
    return Disagreements(
        groups=len(roots),
        within_one_note=len(roots - cross_note_roots),
        pairs=len(pairs),
    )


#: The partner claim named in a CONTRADICTION finding's detail. Both the probe's
#: and the recorded-edge finding's details name it this way.
_PARTNER_RE = re.compile(r"contradiction with particle ([0-9A-Za-z-]+)")


def contradiction_partner(detail: str) -> str | None:
    """The second claim of a CONTRADICTION finding (or card), read from its detail.

    A finding carries one ``particle_id``; the pair's other claim is named in
    the detail. The nightly disclosure uses this to find the card of a pair it
    has disclosed.
    """
    match = _PARTNER_RE.search(detail)
    return match.group(1) if match else None


async def _check_recorded_contradictions(session: AsyncSession) -> list[LintFinding]:
    """Report every recorded ``CONTRADICTS`` edge between two ACTIVE particles — no probe.

    The write path records a contradiction it confirmed but declined to settle,
    because another project observes the existing claim. The
    verdict was already paid for, so this is a structural read, available
    without the semantic pass and outside any probe cap. A pair either side of
    which has since been retired is no longer a live disagreement and is not
    reported.
    """
    from particles.store.relation_store import get_all_relations

    edges = await get_all_relations(session, RelationType.CONTRADICTS)
    if not edges:
        return []
    ids = list({e.particle_a for e in edges} | {e.particle_b for e in edges})
    particles = await get_particles_by_ids(session, ids)
    findings: list[LintFinding] = []
    for edge in edges:
        a, b = particles.get(edge.particle_a), particles.get(edge.particle_b)
        if a is None or b is None or a.status is not Status.ACTIVE or b.status is not Status.ACTIVE:
            continue
        why = (
            "two projects state different values and each keeps its own"
            if edge.created_by is RelationCreatedBy.OBSERVER_DIVERGENCE
            else f"recorded by {edge.created_by.value}"
        )
        findings.append(
            LintFinding(
                particle_id=a.id,
                particle_content=a.content,
                finding_type="CONTRADICTION",
                severity="ERROR",
                detail=f"Recorded contradiction with particle {b.id} ({why}); no probe run",
                recommended_action=(
                    f"Widen, retract or reconcile {a.id} ↔ {b.id} "
                    "(`particles memory widen`, `particles particle retract`)"
                ),
            )
        )
    return findings


async def _recorded_pairs(session: AsyncSession) -> set[frozenset[str]]:
    from particles.store.relation_store import get_all_relations

    return {
        frozenset((e.particle_a, e.particle_b))
        for e in await get_all_relations(session, RelationType.CONTRADICTS)
    }


#: Fresh verdicts are committed to the ledger after this many sequential probes.
_RECORD_EVERY = 50


def _pair_key(c: CandidatePair) -> VerdictKey:
    """The ledger key of one candidate pair. Both census questions are symmetric."""
    return verdict_key(ProbeKind.CONTRADICTION, c.a.content, c.b.content)


@dataclass(frozen=True)
class _PairKeys:
    """Each table row's ledger key as one integer, so millions compare as an array.

    A ledger key is the two claims' content hashes, in hash order
    (:func:`~particles.core.probe_verdict.verdict_key`). Here each hash is its
    rank among the candidates' hashes and a row's key is the two ranks packed
    into one number: equal exactly when the ledger keys are equal.
    """

    rows: np.ndarray[Any, np.dtype[np.uint64]]
    rank: dict[str, int]

    @classmethod
    def of(cls, table: PairTable) -> _PairKeys:
        hashes = [content_hash(p.content) for p, _ in table.candidates]
        rank = {h: k for k, h in enumerate(sorted(set(hashes)))}
        ranks = np.asarray([rank[h] for h in hashes], dtype=np.uint64)
        a, b = ranks[table.i], ranks[table.j]
        return cls(np.minimum(a, b) * np.uint64(len(rank) + 1) + np.maximum(a, b), rank)

    def encode(self, keys: Iterable[VerdictKey]) -> np.ndarray[Any, np.dtype[np.uint64]]:
        """The integer keys of ``keys``; one naming a text no candidate holds is left out."""
        base = len(self.rank) + 1
        out: list[int] = []
        for hash_a, hash_b in keys:
            a, b = self.rank.get(hash_a), self.rank.get(hash_b)
            if a is not None and b is not None:
                out.append(min(a, b) * base + max(a, b))
        return np.asarray(out, dtype=np.uint64)


@dataclass(frozen=True)
class _Cleared:
    """The ledger's split of the candidate pairs."""

    table: PairTable
    #: The kept rows' keys, as :attr:`_PairKeys.rows`.
    keys: np.ndarray[Any, np.dtype[np.uint64]]
    #: Pairs dropped because the ledger already cleared them.
    cleared: int
    #: Under ``report_unconfirmed``: the pairs a recorded second reading
    #: rejected, one per two texts, with that reading. Kept off ``cleared``.
    rejected: list[tuple[CandidatePair, RecordedReading]]


async def _drop_cleared(
    session: AsyncSession,
    table: PairTable,
    keys: _PairKeys,
    *,
    verify: bool,
    report_unconfirmed: bool = False,
) -> _Cleared:
    """Split off the pairs the ledger already cleared; order is kept.

    A pair is cleared by a recorded NO from the probe under its current prompt.
    Under ``verify`` a recorded NO from the second reading clears it too: a
    flag is reported only once a second reading confirms it, so that NO
    settles the pair whatever the first probe says now. Under
    ``report_unconfirmed`` such a pair is not dropped but returned apart, with
    the reading, for lint to report without a call; a pair the
    probe cleared is dropped either way.

    The ledger is read once, whole, and matched against the rows' keys: the
    candidate pairs can outnumber its answers a thousand to one.
    """
    if not len(table):
        return _Cleared(table, keys.rows, 0, [])
    probed = await recall_all(session, ProbeKind.CONTRADICTION, probe_prompt_hash())
    probe_no = np.isin(keys.rows, keys.encode(k for k, said in probed.items() if said is False))
    reading_no = np.zeros(len(table), dtype=np.bool_)
    if verify:
        read = await recall_all(session, ProbeKind.SECOND_READING, second_reading_prompt_hash())
        reading_no = np.isin(keys.rows, keys.encode(k for k, said in read.items() if said is False))
    # Settled by the second reading alone: shown, not dropped. One finding per
    # two texts, as the probe asks once per two texts.
    shown = reading_no & ~probe_no if report_unconfirmed else np.zeros(len(table), dtype=np.bool_)
    rejected: list[tuple[CandidatePair, RecordedReading]] = []
    if shown.any():
        rows = np.flatnonzero(shown)
        _, first = np.unique(keys.rows[rows], return_index=True)
        pairs = [table[int(k)] for k in rows[np.sort(first)]]
        readings = await recall_readings(
            session,
            ProbeKind.SECOND_READING,
            second_reading_prompt_hash(),
            [_pair_key(c) for c in pairs],
        )
        rejected = [(c, readings[_pair_key(c)]) for c in pairs]
    # ``core.probe_verdict.remembered_clear``, over the rows: a recorded NO from
    # either stage clears the pair.
    kept = ~(probe_no | reading_no)
    cleared = len(table) - int(np.count_nonzero(kept)) - int(np.count_nonzero(shown))
    return _Cleared(table.take(kept), keys.rows[kept], cleared, rejected)


def _distinct(
    table: PairTable, keys: np.ndarray[Any, np.dtype[np.uint64]]
) -> tuple[PairTable, int]:
    """The first pair in probe order for each two texts, and how many repeats were dropped.

    Two pairs that ask about the same two sentences (one sentence held by two
    particles) are one question, and the ledger keys its answer on the texts
    already; probing both would spend the cap twice on it.
    """
    _, first = np.unique(keys, return_index=True)
    return table.take(np.sort(first)), len(table) - len(first)


def _asserted_at(p: Particle) -> datetime:
    at = p.asserted_at
    return at if at.tzinfo else at.replace(tzinfo=UTC)


#: Pairs classified per scope read when ordering the cap by observer.
_ORDER_CHUNK = 2000

#: The observer ordering classifies at most this many pairs per probe of the
#: cap before it stops looking for the rarer kind. On a rescoped store where
#: one kind is rare (every claim in one project, say) the scan would otherwise
#: classify every candidate pair, some 2.47 million on the owner's store in
#: chunks of two store reads each, to fill a 200-probe cap. Past the bound the
#: unfilled share goes to the other side, as it does when the list runs out.
_ORDER_SCAN_FACTOR = 50


def is_reached_pair(c: CandidatePair, reached: AbstractSet[str]) -> bool:
    """True when either side of ``c`` is a reached claim: tier R."""
    return c.a.id in reached or c.b.id in reached


@dataclass(frozen=True)
class ProbePlan:
    """The pairs a capped census probes, in probe order."""

    #: The planned pairs.
    pairs: list[CandidatePair]
    #: For each planned pair, whether it is cross-scope.
    cross: list[bool]


def plan_probes(
    pairs: Sequence[CandidatePair],
    *,
    reached: AbstractSet[str],
    cap: int,
    reached_share: float,
    cross_share: float,
    cross: Mapping[int, bool] | None = None,
) -> ProbePlan:
    """Plan a capped census over ``pairs``, given in the census's own order (pure).

    ``cross`` maps a pair's index to whether the observer precondition
    declines it, for the pairs classified; ``None`` is a
    store whose observer lens cannot engage, which reserves nothing. In order:

    1. ``round(cap x cross_share)`` cross-scope pairs, tier R first, each part
       in its own order (the reservation keeps its full size).
    2. Up to ``round(cap x reached_share)`` pairs with a reached side, highest
       similarity first (§3.3).
    3. The rest of the cap in the census's order: in-scope pairs, then the
       cross-scope pairs left (§3.4).

    A share one step cannot fill goes to the next. Under ``cross``, a pair
    that was not classified is planned only by step 2, as an unscanned pair
    was never planned before. The plan's order is step 2, then the in-scope
    pairs of step 3, then the cross-scope pairs, so the second readings,
    spent in probe order, read a reached pair's flag first. With an empty
    ``reached`` set or a zero share the plan is the order before.
    """
    n = len(pairs)
    similarity, in_r = _plan_columns(pairs, reached)
    tier_r = _reached_first(similarity, in_r)
    # -1 not classified, 0 in scope, 1 cross-scope.
    state = np.full(n, -1, dtype=np.int8)
    if cross:
        state[np.fromiter(cross.keys(), dtype=np.intp, count=len(cross))] = np.fromiter(
            cross.values(), dtype=np.int8, count=len(cross)
        )
    picked = np.zeros(n, dtype=np.bool_)

    reserved = np.empty(0, dtype=np.intp)
    if cross is not None:
        scan = np.concatenate((tier_r, np.flatnonzero(~in_r)))
        reserved = scan[state[scan] == 1][: round(cap * cross_share)]
        picked[reserved] = True
    room = cap - len(reserved)

    from_r = tier_r[~picked[tier_r]][: min(round(cap * reached_share), room)]
    picked[from_r] = True
    room -= len(from_r)

    if cross is None:
        inside = np.flatnonzero(~picked)[:room]
        spill = np.empty(0, dtype=np.intp)
    else:
        inside = np.flatnonzero(~picked & (state == 0))[:room]
        spill = np.flatnonzero(~picked & (state == 1))[: room - len(inside)]
    order = np.concatenate((from_r, inside, reserved, spill)).tolist()
    return ProbePlan([pairs[i] for i in order], [bool(state[i] == 1) for i in order])


def _plan_columns(
    pairs: Sequence[CandidatePair], reached: AbstractSet[str]
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.bool_]]]:
    """Each pair's similarity and whether it has a reached side, as arrays.

    A :class:`PairTable` answers from its columns, with no pair built.
    """
    if isinstance(pairs, PairTable):
        return pairs.similarity, pairs.side_in(reached)
    n = len(pairs)
    return (
        np.fromiter((c.similarity for c in pairs), dtype=np.float64, count=n),
        np.fromiter((is_reached_pair(c, reached) for c in pairs), dtype=np.bool_, count=n),
    )


def _reached_first(
    similarity: np.ndarray[Any, np.dtype[np.float64]], in_r: np.ndarray[Any, np.dtype[np.bool_]]
) -> np.ndarray[Any, np.dtype[np.intp]]:
    """Tier R's row numbers, highest similarity first, the census's order within a tie."""
    rows = np.flatnonzero(in_r)
    return rows[np.argsort(-similarity[rows], kind="stable")]


async def _observer_ordered(
    session: AsyncSession,
    pairs: Sequence[CandidatePair],
    cap: int,
    share: float,
    out: CensusLadder,
    *,
    reached: AbstractSet[str] = frozenset(),
    reached_share: float = 0.0,
) -> tuple[list[CandidatePair], list[bool]]:
    """The capped probe list.

    The ruling, order, do not drop: the observer precondition
    is read with the newer claim as the candidate, as the write
    path reads it. A pair it reconciles or sends to review is in scope; a pair
    it declines joins two projects' claims and is cross-scope. ``share`` of the
    cap is reserved for cross-scope pairs, so a contradiction between two
    projects is still discovered and, on the write path, recorded as
    ``OBSERVER_DIVERGENCE``. ``reached_share`` of it goes to pairs with a
    reached side; :func:`plan_probes` makes the plan. Scope is read only,
    never written, and only as far down the list as filling the cap needs,
    bounded at ``_ORDER_SCAN_FACTOR`` pairs per probe of the cap: when one
    kind is too rare to fill its share within the bound, the scan stops there
    and the other kind takes the rest. Two scans share one read of each
    claim's scope: one in the reservation's order (tier R first) looking for
    cross-scope pairs, one in the census's own order for the rest. On a store
    that was never rescoped the gate is open and nothing is reserved.

    A particle the scope join returns no row for is read as unattributed, the
    fail-closed direction (``core/observer_scope.UNATTRIBUTED_SCOPE``: a
    stamping gap never widens a belief to every reader). The join returns
    every particle it is given today, so the default is a guard, not a path.

    Returns the planned pairs and, for each, whether it is cross-scope.
    """
    if not await lens_may_engage(session):
        plan = plan_probes(
            pairs, reached=reached, cap=cap, reached_share=reached_share, cross_share=share
        )
        return plan.pairs, plan.cross
    reserved = round(cap * share)
    out.observer_ordered = True
    out.cross_scope_reserved = reserved
    scopes: dict[str, BeliefScope] = {}
    cross: dict[int, bool] = {}
    similarity, reached_side = _plan_columns(pairs, reached)
    in_r = reached_side if reached_share > 0 else None
    # Running counts, so the stop test is constant time: cross-scope pairs,
    # and in-scope pairs outside tier R (what step 3 of the plan draws on).
    found = {"cross": 0, "inside_rest": 0}
    scan_limit = min(len(pairs), cap * _ORDER_SCAN_FACTOR)

    async def classify(
        order: np.ndarray[Any, np.dtype[np.intp]], enough: Callable[[], bool]
    ) -> None:
        for start in range(0, scan_limit, _ORDER_CHUNK):
            if enough():
                return
            chunk = order[start : min(start + _ORDER_CHUNK, scan_limit)].tolist()
            todo = [i for i in chunk if i not in cross]
            missing = list(
                {
                    p.id: p for i in todo for p in (pairs[i].a, pairs[i].b) if p.id not in scopes
                }.values()
            )
            if missing:
                loaded = await load_scopes(session, missing)
                for p in missing:
                    scopes[p.id] = loaded.get(p.id, UNATTRIBUTED_SCOPE)
            for i in todo:
                c = pairs[i]
                newer, older = (c.a, c.b) if _asserted_at(c.a) >= _asserted_at(c.b) else (c.b, c.a)
                verdict = pair_precondition(scopes[newer.id], scopes[older.id])
                cross[i] = verdict is PairPrecondition.DECLINE
                if cross[i]:
                    found["cross"] += 1
                elif in_r is None or not in_r[i]:
                    found["inside_rest"] += 1

    own = np.arange(len(pairs), dtype=np.intp)
    if in_r is not None and in_r.any():
        await classify(
            np.concatenate((_reached_first(similarity, in_r), np.flatnonzero(~in_r))),
            lambda: found["cross"] >= reserved,
        )
    await classify(
        own, lambda: found["inside_rest"] >= cap - reserved and found["cross"] >= reserved
    )
    plan = plan_probes(
        pairs,
        reached=reached,
        cap=cap,
        reached_share=reached_share,
        cross_share=share,
        cross=cross,
    )
    return plan.pairs, plan.cross


async def _record_answers(
    session: AsyncSession,
    pairs: Sequence[CandidatePair],
    answers: Sequence[ProbeAnswer],
    sampling: SamplingObservation,
) -> None:
    """Record each answered probe in the ledger, YES and NO alike.

    ``sampling`` observed the calls that answered, so each row says what they
    sent.
    """
    fresh = {
        _pair_key(c): isinstance(answer, str)
        for c, answer in zip(pairs, answers, strict=True)
        if answer is not UNANSWERED
    }
    await remember(
        session,
        ProbeKind.CONTRADICTION,
        probe_prompt_hash(),
        fresh,
        purpose="semantic_lint",
        rung=_probe_stamp(),
        temperature=sampling.value(),
    )


def _probe_stamp() -> RungStamp:
    return RungStamp("contradiction_probe", probe_prompt_hash())


def _reading_stamp() -> RungStamp:
    return RungStamp("second_reading", second_reading_prompt_hash())


def _answer_verdict(answer: ProbeAnswer) -> ContradictionVerdict:
    if answer is UNANSWERED:
        return ContradictionVerdict.ABSTAIN
    return ContradictionVerdict.YES if isinstance(answer, str) else ContradictionVerdict.NO


async def _check_contradictions(
    session: AsyncSession,
    fix: bool,
    control: ContradictionProbeControl | None = None,
) -> list[LintFinding]:
    """Detect semantic contradictions among ACTIVE particles using LLM (L-SEM-01).

    Candidate pairs are generated store-wide (across corpus entries)
    by embedding cosine similarity at or above
    ``lint.contradiction_candidate_threshold``; only those survivors reach the
    LLM probe. DOCUMENT_META particles and non-truth-apt particles
    never participate — the former are claims about a document's own
    apparatus, the latter (opinions / feelings / constitutive rules) have no
    shared truth to contradict. Pairs already linked CO_EVIDENTIAL (§6.10)
    are skipped — paraphrases, not contradictions. A stance pairs for
    contradiction only with a *same-holder* stance.

    ``control`` caps / scopes the probe loop and receives
    the candidate-pair census; surviving pairs are probed **highest similarity
    first**, so a cap spends its budget on the closest — most
    contradiction-likely — pairs. ``None`` keeps the unbounded store-wide
    behaviour. Under a harvested scope the similarity order applies **within
    two tiers**: pairs with both sides in scope are probed before
    mixed pairs, so a binding cap goes to the intra-harvest pairs a memory
    audit is about instead of coincidental cross-store neighbours.
    """
    from particles.store.relation_store import get_all_relations

    if control is None:
        control = ContradictionProbeControl()
    threshold = get_config().lint.contradiction_candidate_threshold

    # Gather. ACTIVE particles carrying a current-model embedding (the
    # similarity gate needs a vector), minus DOCUMENT_META,
    # non-asserted, and non-truth-apt particles. A rejected /
    # deferred / counterfactual claim must not manufacture an INCONSISTENCY
    # against the chosen decision.
    # Truth-aptness is not read here: it is the ladder's adjudicability rung,
    # asked of each pair below, so its load is counted.
    candidates = [
        (p, emb)
        for p, emb in await load_active_candidates(session)
        if not is_excluded_document_meta(p.properties) and not is_non_asserted(p.properties)
    ]
    if len(candidates) < 2:
        return []
    # Pairs linked CO_EVIDENTIAL are paraphrases, not contradictions: the
    # components are read once, not walked per particle.
    linked = co_evidential_components(
        await get_all_relations(session, RelationType.CO_EVIDENTIAL), 0.0
    )
    # A recorded contradiction is reported by _check_recorded_contradictions
    # without a probe; probing it again would pay twice and
    # report it twice.
    recorded = await _recorded_pairs(session)
    # The contradiction ladder: its deterministic rungs run on every
    # candidate pair inside the enumeration, before any probe. Each text is
    # normalised once for the whole run, not once per pair it appears in.
    forms = NormalizedForms()
    pair_rungs = _PairRungs(census_ladder(forms))

    # Decide — enumerate the candidate-pair set (no LLM). Knowing the full set
    # before the first probe is what makes the cap, the "probed X of Y"
    # disclosure, and per-pair done/total progress possible.
    # Intra-scope pairs come first, then mixed; highest similarity
    # first within each tier. Under a cap the LLM budget goes to the harvest's
    # own pairs before coincidental cross-pairs; with no scope every tier is 0
    # and this is the pure similarity order.
    # The pairs stay a table of rows: on a large store they run to
    # millions under a cap of thousands, and only the planned ones are built.
    table = enumerate_pair_table(
        candidates,
        threshold=threshold,
        linked=linked,
        exclude=recorded | (control.exclude_pairs or frozenset()),
        scope=control.scope_particle_ids,
        # Disagreement between sources is the lens: two claims cut
        # from one note are mostly siblings of one sentence or entries of one
        # series, so under a cap they wait behind cross-note pairs.
        cross_source_first=True,
        decline=pair_rungs,
        reached=control.reached_particle_ids or frozenset(),
    )
    pair_rungs.tally(control.ladder)
    await remember_rungs(session, pair_rungs.rows, shadow=pair_rungs.shadow)
    # A pair a deterministic rung answered YES is flagged without a probe. The
    # cheaper rung's verdict stands, so these pairs leave the
    # probe's list here, before the ledger and the distinct-pair rule read it:
    # an older probe NO on the same two texts, or an earlier pair that shares
    # them, is the probe's business and never pre-empts a rung's YES. They
    # cost no probe, so the cap never sees them either.
    rung_flagged: list[CandidatePair] = []
    if pair_rungs.flagged_by:
        ids = [p.id for p, _ in table.candidates]
        by_rung = np.fromiter(
            (
                (ids[i], ids[j]) in pair_rungs.flagged_by
                for i, j in zip(table.i.tolist(), table.j.tolist(), strict=True)
            ),
            dtype=np.bool_,
            count=len(table),
        )
        rung_flagged = [table[int(k)] for k in np.flatnonzero(by_rung)]
        table = table.take(~by_rung)
    # A pair the ledger already cleared under the current prompt is not asked
    # again. It is dropped before the cap is applied, so a cleared
    # pair never takes a probe from one that has not been asked: a capped
    # census reaches further down the similarity order on every run.
    split = await _drop_cleared(
        session,
        table,
        _PairKeys.of(table),
        verify=control.verify,
        report_unconfirmed=control.verify and control.report_unconfirmed,
    )
    table, control.previously_cleared = split.table, split.cleared
    control.rejected_earlier = len(split.rejected)
    if control.previously_cleared:
        log.info(
            "contradiction probe: %d pair(s) skipped as previously cleared",
            control.previously_cleared,
        )
    # The cap buys distinct pairs.
    table, control.ladder.repeated_pairs = _distinct(table, split.keys)
    control.candidate_pairs = len(table)
    if control.scope_particle_ids is not None:
        control.intra_scope_pairs = int(np.count_nonzero(table.tier == 0))
    reached = control.reached_particle_ids or frozenset()
    control.reached_pairs = int(np.count_nonzero(table.side_in(reached)))
    cross_flags: list[bool]
    if control.max_probes is not None and len(table) > control.max_probes:
        # Under a cap the observer precondition orders the plan (
        # § 7.4), and the reached tier takes its share.
        planned_pairs, cross_flags = await _observer_ordered(
            session,
            table,
            control.max_probes,
            get_config().audit.cross_scope_probe_share,
            control.ladder,
            reached=reached,
            reached_share=control.reached_share,
        )
    elif reached and control.reached_share > 0:
        # Every pair is probed; tier R goes first all the same, so the second
        # readings, spent in probe order, read a reached pair's flag first.
        plan = plan_probes(
            table, reached=reached, cap=len(table), reached_share=1.0, cross_share=0.0
        )
        planned_pairs, cross_flags = plan.pairs, plan.cross
    else:
        planned_pairs, cross_flags = list(table), [False] * len(table)
    planned = len(planned_pairs)

    # Phase 2 — probe the planned prefix. Two shapes, one verdict list: N
    # sequential calls when someone is waiting, or one asynchronous half-price
    # batch when the caller has declared itself latency-tolerant.
    # The probes are independent by construction — each asks about one pair and
    # nothing carries between them — which is exactly what makes the set
    # batchable without changing a single verdict.
    probe_pairs = planned_pairs
    verdicts: list[ProbeAnswer] = []
    sampling = SamplingObservation()
    if control.latency_tolerant:
        with observe_sampling(sampling):
            verdicts = await _batch_check_contradictions(
                [(c.a.content, c.b.content) for c in probe_pairs]
            )
        control.probes_run = len(probe_pairs)
        if control.on_progress is not None and probe_pairs:
            # One report for the whole batch: under batching there is no
            # per-pair completion moment to report.
            control.on_progress(len(probe_pairs), planned)
        await _record_answers(session, probe_pairs, verdicts, sampling)
    else:
        recorded_through = 0
        for done, c in enumerate(probe_pairs, start=1):
            if llm_circuit_open():
                # Account-level failure: every remaining probe would
                # return None without touching the API, so stop rather than
                # walk the rest as instant no-ops. ``probes_run`` stays at the
                # probes that were actually sent.
                log.info(
                    "contradiction probe stopped after %d of %d pairs: LLM unavailable",
                    done - 1,
                    planned,
                )
                break
            with observe_sampling(sampling):
                verdicts.append(await _llm_check_contradiction(c.a.content, c.b.content))
            control.probes_run = done
            if control.on_progress is not None:
                control.on_progress(done, planned)
            if done - recorded_through >= _RECORD_EVERY:
                # Recorded as the loop goes, so a run that stops part-way keeps
                # what it paid for.
                await _record_answers(
                    session,
                    probe_pairs[recorded_through:done],
                    verdicts[recorded_through:done],
                    sampling,
                )
                recorded_through = done
        await _record_answers(
            session,
            probe_pairs[recorded_through : len(verdicts)],
            verdicts[recorded_through:],
            sampling,
        )

    _tally_probes(probe_pairs, verdicts, cross_flags, control, forms)
    control.reached_probed = sum(
        1 for c in probe_pairs[: len(verdicts)] if is_reached_pair(c, reached)
    )
    flagged = [
        (c, why)
        for c, why in zip(probe_pairs[: len(verdicts)], verdicts, strict=True)
        if isinstance(why, str)
    ]
    flagged += [(c, f"decided by {pair_rungs.flagged_by[(c.a.id, c.b.id)]}") for c in rung_flagged]
    control.flagged = len(flagged)
    control.rung_flagged = len(rung_flagged)
    readings = _Readings()
    if control.verify:
        readings = await _verify_flagged(session, flagged, control)
        flagged = readings.confirmed
    else:
        for c, _ in flagged:
            report(_KIND, "settled", _decider(c, pair_rungs), ContradictionVerdict.YES.value)
    decided_by = str(_reading_stamp())

    findings: list[LintFinding] = []
    for c, contradiction in flagged:
        p_a, p_b = c.a, c.b
        control.same_source_findings += c.same_source
        control.finding_pairs.append((p_a.id, p_b.id, c.same_source))
        findings.append(
            LintFinding(
                particle_id=p_a.id,
                particle_content=p_a.content,
                finding_type="CONTRADICTION",
                severity="ERROR",
                detail=f"Semantic contradiction with particle {p_b.id}: {contradiction}",
                recommended_action=(
                    f"Create INCONSISTENCY particle or run Review for {p_a.id} ↔ {p_b.id}"
                ),
                decided_by=decided_by if control.verify else str(_decider(c, pair_rungs)),
            )
        )
    if control.verify and control.report_unconfirmed:
        findings += _unconfirmed_findings(readings, split.rejected, pair_rungs)
    return findings


#: What an operator does with a flag the second reading did not confirm.
_UNCONFIRMED_ACTION = (
    "Read both claims; if they do disagree, record it with `particles review` or retract one"
)

#: Why a flag went unread, as its finding says it.
_UNREAD_WHY: Final[dict[str, str]] = {
    "egress": "network.egress does not allow the verification endpoint",
    "llm_unavailable": "the LLM became unavailable (circuit breaker open)",
    "failed": "the reading failed (the call failed, or its reply carried no usable verdict)",
    "cap": "it was past the second-reading cap",
}


def _unconfirmed_findings(
    readings: _Readings,
    earlier: Sequence[tuple[CandidatePair, RecordedReading]],
    pair_rungs: _PairRungs,
) -> list[LintFinding]:
    """``CONTRADICTION_UNCONFIRMED`` findings for every flag not confirmed."""
    stamp = str(_reading_stamp())
    model = model_label("verification")
    out: list[LintFinding] = []

    def finding(
        c: CandidatePair, detail: str, state: Literal["rejected", "unread"], by: str
    ) -> LintFinding:
        return LintFinding(
            particle_id=c.a.id,
            particle_content=c.a.content,
            finding_type="CONTRADICTION_UNCONFIRMED",
            severity="WARNING",
            detail=detail,
            recommended_action=_UNCONFIRMED_ACTION,
            decided_by=by,
            second_reading=state,
        )

    for c, first, second in readings.rejected:
        out.append(
            finding(
                c,
                f"First pass flagged a contradiction with particle {c.b.id}: {first}. "
                f"A second reading ({model}) rejected it: {second}",
                "rejected",
                stamp,
            )
        )
    for c, reading in earlier:
        reason = reading.answer or "no reason was recorded"
        out.append(
            finding(
                c,
                f"An earlier second reading ({reading.model}, "
                f"{reading.recorded_at.date().isoformat()}) rejected a contradiction "
                f"with particle {c.b.id}: {reason}",
                "rejected",
                stamp,
            )
        )
    for c, first, why in readings.unread:
        out.append(
            finding(
                c,
                f"First pass flagged a contradiction with particle {c.b.id}: {first}. "
                f"It was not read a second time: {_UNREAD_WHY[why]}",
                "unread",
                str(_decider(c, pair_rungs)),
            )
        )
    return out


def _decider(c: CandidatePair, pair_rungs: _PairRungs) -> RungStamp:
    """The rung a flag rests on before any second reading."""
    return pair_rungs.flagged_by.get((c.a.id, c.b.id)) or _probe_stamp()


def _tally_probes(
    probe_pairs: Sequence[CandidatePair],
    verdicts: Sequence[ProbeAnswer],
    cross_flags: Sequence[bool],
    control: ContradictionProbeControl,
    forms: NormalizedForms,
) -> None:
    """Count the probe's verdicts and what the cap bought (§ 8.2).

    ``forms`` is the run's memo of normalised texts, already filled by the
    duplicate-key rung for every pair that reached the probe.
    """
    sent = probe_pairs[: len(verdicts)]
    for answer in verdicts:
        verdict = _answer_verdict(answer)
        report(_KIND, "rungs", _probe_stamp(), verdict.value)
        if verdict is not ContradictionVerdict.YES:
            # A NO stands on the probe; an abstention leaves no rung deciding.
            decider = _probe_stamp() if verdict is ContradictionVerdict.NO else None
            report(_KIND, "settled", decider, verdict.value)
    ladder = control.ladder
    ladder.probed_distinct = len({_pair_key(c) for c in sent})
    ladder.probed_identical = sum(1 for c in sent if forms.of(c.a) == forms.of(c.b))
    if ladder.observer_ordered:
        crossed = sum(1 for flag in cross_flags[: len(sent)] if flag)
        ladder.cross_scope_probed = crossed
        ladder.in_scope_probed = len(sent) - crossed


@dataclass
class _Readings:
    """What the second readings made of the flags."""

    #: Confirmed flags with the second reading's reason, in probe order.
    confirmed: list[tuple[CandidatePair, str]] = field(default_factory=list)
    #: Flags a second reading rejected: the pair, the first pass's reason and
    #: the second reading's.
    rejected: list[tuple[CandidatePair, str, str]] = field(default_factory=list)
    #: Flags no second reading ran on: the pair, the first pass's reason, and
    #: why (a key of :data:`_UNREAD_WHY`).
    unread: list[tuple[CandidatePair, str, str]] = field(default_factory=list)


def _readings_estimate(planned: int) -> float | None:
    """The planned second readings at list price."""
    # defer: cycle break — spend_estimate imports audit, which imports lint.
    from particles.operations.spend_estimate import context_call_estimate

    return context_call_estimate("verification", planned).usd


async def _verify_flagged(
    session: AsyncSession,
    flagged: list[tuple[CandidatePair, str]],
    control: ContradictionProbeControl,
) -> _Readings:
    """Read every flagged pair a second time, with its context.

    Gather each claim's note name, note date and source passage (a store and
    blob read), then ask ``llm.verification`` about each pair, in probe order,
    up to ``control.max_verifications``. The confirmed pairs come back with the
    second reading's reason; the rejected and unread ones come back too, for a
    caller that reports them (``report_unconfirmed``), and are
    counted either way.

    Under ``control.latency_tolerant`` every planned context is gathered first
    and the readings go as one set, a half-price batch where the provider
    allows it; otherwise they run one at a time with per-pair
    progress. Same requests, same parser, same retry, same order either way.
    """
    out = _Readings()
    budget = len(flagged) if control.max_verifications is None else control.max_verifications
    planned = flagged[:budget]
    past_cap = flagged[budget:]
    # A refused endpoint reads nothing, so nothing is planned or
    # announced; the flags stay unread.
    refused = bool(planned) and not purpose_allowed("verification")
    if planned and not refused:
        control.planned_readings = len(planned)
        control.readings_estimate_usd = _readings_estimate(len(planned))
        if control.on_verify_plan is not None:
            control.on_verify_plan(len(planned), control.readings_estimate_usd)
    sources: dict[str, _ClaimSource] = {}
    readings: dict[VerdictKey, bool] = {}
    reasons: dict[VerdictKey, str] = {}
    sampling = SamplingObservation()
    read = 0

    async def contexts(c: CandidatePair) -> tuple[ClaimContext, ClaimContext]:
        # Each note is read once; the passage window is chosen per pair.
        for p in (c.a, c.b):
            if p.id not in sources:
                sources[p.id] = await _claim_source(session, p)
        return _claim_context_for(c.a, sources[c.a.id], c.b), _claim_context_for(
            c.b, sources[c.b.id], c.a
        )

    def settle(
        c: CandidatePair,
        first_reason: str,
        ctx: tuple[ClaimContext, ClaimContext],
        verdict: ProbeVerdict | None,
    ) -> None:
        if verdict is not None:
            readings[_pair_key(c)] = verdict.contradicts
            reasons[_pair_key(c)] = verdict.description
        settled = (
            ContradictionVerdict.ABSTAIN
            if verdict is None
            else ContradictionVerdict.YES
            if verdict.contradicts
            else ContradictionVerdict.NO
        )
        report(_KIND, "rungs", _reading_stamp(), settled.value)
        report(_KIND, "settled", _reading_stamp(), settled.value)
        if verdict is None:
            control.unverified += 1
            out.unread.append((c, first_reason, "failed"))
        elif verdict.contradicts:
            control.confirmed += 1
            out.confirmed.append((c, verdict.description))
            control.confirmed_pairs.append(
                ConfirmedPair(
                    a=c.a.id,
                    b=c.b.id,
                    same_source=c.same_source,
                    reason=verdict.description,
                    reading=reading_for(*ctx),
                )
            )
        else:
            control.rejected += 1
            control.rejected_pairs.append((c.a, c.b))
            out.rejected.append((c, first_reason, verdict.description))

    left: list[tuple[CandidatePair, str]] = []
    why_left = "llm_unavailable"
    if refused:
        left, why_left = list(planned), "egress"
    elif control.latency_tolerant and would_batch("verification", len(planned)):
        gathered = [await contexts(c) for c, _ in planned]
        with observe_sampling(sampling):
            verdicts = await read_pairs(gathered, latency_tolerant=True)
        read = len(planned)
        control.verifications_run = read
        if control.on_verify_progress is not None and planned:
            # One report for the whole set: under a batch there is no per-pair
            # completion moment.
            control.on_verify_progress(read, len(planned))
        for (c, first_reason), ctx, verdict in zip(planned, gathered, verdicts, strict=True):
            settle(c, first_reason, ctx, verdict)
    else:
        for index, (c, first_reason) in enumerate(planned):
            if llm_circuit_open():
                left = planned[index:]
                break
            ctx = await contexts(c)
            with observe_sampling(sampling):
                verdict = await _llm_verify_contradiction(*ctx)
            read += 1
            control.verifications_run = read
            if control.on_verify_progress is not None:
                control.on_verify_progress(read, len(planned))
            settle(c, first_reason, ctx, verdict)
    # Flags past the cap, or left when the breaker opened or the endpoint was
    # refused, were never read: the confirmation rung could not run, and its
    # abstention stands.
    never_read = len(left) + len(past_cap)
    control.unverified += never_read
    out.unread += [(c, first_reason, why_left) for c, first_reason in left]
    out.unread += [(c, first_reason, "cap") for c, first_reason in past_cap]
    for _c, _first, why in out.unread:
        key = "llm_unavailable" if why == "failed" else why
        control.unread_reasons[key] = control.unread_reasons.get(key, 0) + 1
    if control.unread_reasons:
        # The commonest cause, for a caller that names one.
        control.unread_reason = max(control.unread_reasons, key=control.unread_reasons.__getitem__)
    report(_KIND, "settled", _reading_stamp(), ContradictionVerdict.ABSTAIN.value, never_read)
    # The census's own readings are recorded; a NO clears the pair
    # for every later verifying run while both claims are unchanged. The
    # reason rides the row, for lint to quote.
    await remember(
        session,
        ProbeKind.SECOND_READING,
        second_reading_prompt_hash(),
        readings,
        purpose="verification",
        rung=_reading_stamp(),
        temperature=sampling.value(),
        answers=reasons,
    )
    return out


#: The probe's output budget. The reply is a one-sentence reason and a verdict
#: line (~60 tokens); 100 cut replies from claude-haiku-4-5 mid-sentence more
#: than 40 times in one audit because the model wrote paragraphs, and a model
#: that thinks by default spends its thinking from the same budget
#: (:data:`particles.llm.breaker.PROBE_MAX_TOKENS`). The verdict comes last, so
#: a reply cut at this budget has none and is never counted.
_PROBE_MAX_TOKENS = PROBE_MAX_TOKENS

#: The probe samples at temperature 0 so one store gives one verdict set: at
#: the provider default the same 200 pairs flagged 13 to 18 contradictions
#: across four runs of one store. A model that rejects the
#: parameter is retried without it by the adapter.
_PROBE_TEMPERATURE = 0.0


class _Unanswered(Enum):
    TOKEN = "unanswered"


#: A probe that produced no verdict: the call failed, the breaker was open, or
#: the reply carried no usable verdict line. Never a contradiction, and never
#: recorded in the probe-verdict ledger.
UNANSWERED: Final = _Unanswered.TOKEN

#: One probe's answer: the contradiction's description (YES), ``None`` (NO), or
#: :data:`UNANSWERED`.
ProbeAnswer = str | None | Literal[_Unanswered.TOKEN]


def _parse_probe_reply(response: str) -> ProbeAnswer:
    """Contradiction description from a probe reply, ``None`` for no contradiction.

    A reply with no usable verdict (cut at the budget, ambiguous, off
    protocol) is counted as a failed probe and returns :data:`UNANSWERED`:
    never a contradiction, and never remembered as a NO.
    """
    verdict = _parse_probe_verdict(response)
    if not verdict.usable:
        record_unusable_reply("contradiction probe", response)
        return UNANSWERED
    return verdict.description if verdict.contradicts else None


def probe_prompt_hash() -> str:
    """The census probe's prompt version, rendered by :func:`_probe_request`.

    The nonce and both claims are fixed placeholders, so the hash changes
    exactly when the trusted instruction or the user-turn template does.
    """
    request = _probe_request("{claim_a}", "{claim_b}", nonce="{nonce}")
    return prompt_hash(request.system or "", request.prompt)


def _probe_request(
    content_a: str, content_b: str, *, nonce: str | None = None
) -> CompletionRequest:
    """Build one contradiction probe as a self-contained completion request.

    F3 hardening: the trusted YES/NO instruction goes in the ``system`` turn and
    the two particle contents (LLM-extracted from untrusted sources) go in the
    user turn behind a per-call nonce fence, so a crafted claim cannot coerce a
    verdict. The nonce is minted **per request**, which is why
    :class:`~particles.llm.CompletionRequest` carries its own ``system`` rather
    than sharing one across a batch — a claim that learned the nonce
    from its own probe must not be able to close the fence in a sibling's.
    """
    from particles.llm import CompletionRequest, data_fence_instruction, fence, make_nonce

    # ``nonce`` is fixed only by :func:`probe_prompt_hash`; a real probe mints its own.
    nonce = nonce or make_nonce()
    system = (
        "Decide whether the two claims in the user message contradict each other: "
        "whether both cannot be true at once. Claims that differ in wording or "
        "detail but can both hold (one narrower, one a restatement or summary of "
        "the other) do not contradict, and neither do claims about different "
        "things.\n\n"
        "Reply with exactly two lines and nothing else:\n"
        "REASON: <one sentence of at most 25 words naming the conflicting detail, "
        "or why there is none>\n"
        "VERDICT: YES or VERDICT: NO\n\n" + data_fence_instruction(nonce)
    )
    user = (
        f"Claim A:\n{fence(content_a, nonce, label='claim_a')}\n\n"
        f"Claim B:\n{fence(content_b, nonce, label='claim_b')}"
    )
    return CompletionRequest(prompt=user, system=system)


async def _llm_check_contradiction(content_a: str, content_b: str) -> ProbeAnswer:
    """A description of the contradiction, ``None`` for none, or :data:`UNANSWERED`."""
    request = _probe_request(content_a, content_b)
    response = await _llm_call(
        request.prompt,
        max_tokens=_PROBE_MAX_TOKENS,
        system=request.system,
        response_schema=_PROBE_RESPONSE_SCHEMA,
        temperature=_PROBE_TEMPERATURE,
    )
    if response is None:
        return UNANSWERED
    return _parse_probe_reply(response)


async def _batch_check_contradictions(pairs: Sequence[tuple[str, str]]) -> list[ProbeAnswer]:
    """Probe every pair as one batch; verdicts align positionally with ``pairs``.

    The batched twin of :func:`_llm_check_contradiction` — same
    prompt, same parser, same :data:`UNANSWERED`-means-unavailable contract,
    one job instead of N calls at half the token price.
    """
    replies = await _llm_call_many(
        [_probe_request(content_a, content_b) for content_a, content_b in pairs],
        max_tokens=_PROBE_MAX_TOKENS,
        response_schema=_PROBE_RESPONSE_SCHEMA,
        latency_tolerant=True,
        temperature=_PROBE_TEMPERATURE,
    )
    return [UNANSWERED if reply is None else _parse_probe_reply(reply) for reply in replies]


# ---------------------------------------------------------------------------
# Re-reading a confirmed pair after its instruction changed
# ---------------------------------------------------------------------------


@dataclass
class RereadOutcome:
    """What re-reading the stale pairs of open census records found."""

    #: By pair key: the pair as the new reading confirmed it, or ``None`` when
    #: the new reading rejected it. A pair not read (current, failed, deferred)
    #: is absent.
    verdicts: dict[frozenset[str], ConfirmedPair | None] = field(default_factory=dict)
    #: The new reading's reason for each withdrawn pair.
    withdrawn_reasons: dict[frozenset[str], str] = field(default_factory=dict)
    read: int = 0
    confirmed: int = 0
    withdrawn: int = 0
    #: Readings sent that returned no usable verdict; re-read on a later night.
    failed: int = 0
    #: Stale pairs past the cap, or left when the breaker opened.
    deferred: int = 0

    def payload(self) -> dict[str, int]:
        return {
            "read": self.read,
            "confirmed": self.confirmed,
            "withdrawn": self.withdrawn,
            "failed": self.failed,
            "deferred": self.deferred,
        }


async def reread_stale_pairs(
    session: AsyncSession,
    pairs: Sequence[ConfirmedPair],
    particles: Mapping[str, Particle],
    *,
    budget: int,
    latency_tolerant: bool = False,
) -> RereadOutcome:
    """Read again each pair confirmed under an instruction it would not get now.

    A pair records the instruction its confirming reading ran under
    (:attr:`ConfirmedPair.reading`). When the instruction a pair would get
    today differs, because the instruction changed or because the pair was
    confirmed before the source kind was read, it is read again on
    ``llm.verification``, in the order given, at most ``budget`` times. A pair
    with a member missing from ``particles`` is skipped: the lapse sweep owns
    it. Read-only: the caller decides what the verdicts do to the records.

    Under ``latency_tolerant`` (a consolidation run) the stale pairs within
    the budget are gathered first and read as one set, a half-price batch
    where the provider allows it; otherwise one at a time.
    """
    out = RereadOutcome()
    kinds: dict[str, SourceKind] = {}
    sources: dict[str, _ClaimSource] = {}
    planned: list[tuple[ConfirmedPair, ClaimContext, ClaimContext]] = []
    for pair in pairs:
        pa, pb = particles.get(pair.a), particles.get(pair.b)
        if pa is None or pb is None or pair.is_update:
            # A change the update question settled was rejected by this
            # reading by design; it is not the second reading's to withdraw.
            continue
        for p in (pa, pb):
            if p.id not in kinds:
                kinds[p.id] = await _claim_kind(session, p)
        observed = SourceKind.RECORD in (kinds[pa.id], kinds[pb.id])
        if (READING_OBSERVED if observed else READING_STANDING) == pair.reading:
            continue
        if len(planned) >= budget:
            out.deferred += 1
            continue
        for p in (pa, pb):
            if p.id not in sources:
                sources[p.id] = await _claim_source(session, p)
        planned.append(
            (
                pair,
                _claim_context_for(pa, sources[pa.id], pb),
                _claim_context_for(pb, sources[pb.id], pa),
            )
        )

    def settle(
        pair: ConfirmedPair, ctx_a: ClaimContext, ctx_b: ClaimContext, verdict: ProbeVerdict | None
    ) -> None:
        out.read += 1
        if verdict is None:
            out.failed += 1
        elif verdict.contradicts:
            out.confirmed += 1
            out.verdicts[pair.key] = replace(
                pair, reason=verdict.description, reading=reading_for(ctx_a, ctx_b)
            )
        else:
            out.withdrawn += 1
            out.verdicts[pair.key] = None
            out.withdrawn_reasons[pair.key] = verdict.description

    if latency_tolerant and planned and would_batch("verification", len(planned)):
        if llm_circuit_open():
            out.deferred += len(planned)
            return out
        verdicts = await read_pairs([(a, b) for _, a, b in planned], latency_tolerant=True)
        for (pair, ctx_a, ctx_b), verdict in zip(planned, verdicts, strict=True):
            settle(pair, ctx_a, ctx_b, verdict)
        return out
    for index, (pair, ctx_a, ctx_b) in enumerate(planned):
        if llm_circuit_open():
            out.deferred += len(planned) - index
            break
        settle(pair, ctx_a, ctx_b, await _llm_verify_contradiction(ctx_a, ctx_b))
    return out
