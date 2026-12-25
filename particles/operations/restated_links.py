# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Link a claim another source restates, where the judge is admitted.

A pair of ACTIVE claims from two different sources that the duplicate cards
would carry is put to the equivalence judge, and a ``SAME`` verdict
links the pair ``CO_EVIDENTIAL``. Both claims stay ACTIVE, the link is logged
as a verdict link, and a query adds no corroboration across it (§5).

The pairs (§1): the cards' candidate predicate (same subject, cosine at or
above ``links_suggest.candidate_threshold``, not already linked, same stance
holder, not a generic beside an instance), then identifier rung,
then two different first sources, a cosine in an admitted band, no recorded
conflict, contradiction, split or dismiss ruling, no operator removal of a
link between them, and equal observer scopes on a rescoped store.

Groups (§2): a claim makes at most one link a run, and a claim joining a
linked group must also be the same claim as the group's representative, the
member the duplicate-group election picks. A pair whose sides
sit in two different groups is never linked: that would join two groups
nobody compared.

Gather / decide / apply: :func:`plan_links` is the pure decision
over plain values; the judge is asked before the writer lock and the links
are written under it. Runs after each snapshot's extraction (scoped to the
snapshot's new claims, capped by ``max_per_snapshot``) and as a consolidation
pass (store-wide, capped by ``max_per_run``).
"""

from __future__ import annotations

import logging
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.equivalence import co_evidential_components
from particles.core.observer_scope import BeliefScope
from particles.core.probe_verdict import ProbeKind, VerdictKey, verdict_key
from particles.core.rung_ladder import DuplicateVerdict
from particles.core.schema import JudgeVerdictKind, Particle, RelationCreatedBy, RelationType
from particles.core.status import Status
from particles.db import write_transaction
from particles.ingest.duplicate_judge import duplicate_judge_stamp
from particles.llm.breaker import llm_circuit_open
from particles.operations.candidate_pairs import (
    enumerate_candidate_pairs,
    is_pair_eligible,
)
from particles.operations.probe_ledger import recall, remember

log = logging.getLogger(__name__)

__all__ = [
    "ADMITTED_BANDS",
    "BANDS",
    "LinkPlan",
    "PairFacts",
    "RestatedLinksReport",
    "Skip",
    "band_of",
    "link_restated_claims",
    "plan_links",
    "same_view",
]

#: The cosine bands of the measurement, highest first: a pair falls
#: in the first whose floor it reaches.
BANDS: tuple[tuple[str, float], ...] = (("high", 0.97), ("mid", 0.95), ("low", 0.0))

#: The bands each ``links_suggest.cross_source.admitted`` value admits.
ADMITTED_BANDS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "high": frozenset({"high"}),
    "all": frozenset(name for name, _ in BANDS),
}


def band_of(similarity: float) -> str:
    """The band a pair's cosine similarity falls in."""
    return next(name for name, floor in BANDS if similarity >= floor)


def same_view(a: BeliefScope, b: BeliefScope) -> bool:
    """Whether two beliefs are in view for the same readers.

    Global (or widened by an operator) on both sides, or the same project
    keys on both. A belief in view for no project (unattributed or lapsed)
    matches nothing, so a stamping gap fails closed.
    """

    def view(s: BeliefScope) -> tuple[str, frozenset[str]] | None:
        if s.is_global or s.widened:
            return ("global", frozenset())
        return ("keys", s.keys) if s.keys else None

    va = view(a)
    return va is not None and va == view(b)


# ---------------------------------------------------------------------------
# Decide: which judged pairs become links (pure)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairFacts:
    """One in-scope pair, its claims ordered by id."""

    a: str
    b: str
    similarity: float


class Skip(StrEnum):
    """Why a judged pair is not linked."""

    LINKED = "already_linked"
    NOT_SAME = "not_same"
    UNANSWERED = "unanswered"
    TWO_GROUPS = "two_groups"
    REPRESENTATIVE = "representative_not_same"
    ONE_LINK = "one_link_a_run"


@dataclass
class LinkPlan:
    """The links to write, and why each other pair was not linked."""

    links: list[PairFacts] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)


def plan_links(
    pairs: Sequence[PairFacts],
    *,
    components: Mapping[str, frozenset[str]],
    representative: Mapping[frozenset[str], str],
    same: Callable[[str, str], bool | None],
) -> LinkPlan:
    """The links ``pairs`` earn, in the order given.

    ``components`` maps a linked claim to its whole linked group (an absent
    id is a singleton); ``representative`` maps each group of two or more to
    its elected member; ``same(x, y)`` is the judge's answer for two claims,
    ``None`` when it has none. A pair is linked when its own answer is
    ``SAME``, it does not join two groups, each grouped side's representative
    is ``SAME`` with the other side, and neither side has already joined a
    group this run. Groups formed by this run's links count as linked for the
    pairs after them.
    """
    parent: dict[str, str] = {}
    group_of: dict[str, frozenset[str]] = {}
    for members in components.values():
        if len(members) > 1:
            for m in members:
                group_of[m] = members

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for members in {g for g in group_of.values()}:
        root = min(members)
        for m in members:
            parent[m] = root

    joined: set[str] = set()
    plan = LinkPlan()
    for pair in pairs:
        a, b = pair.a, pair.b
        if find(a) == find(b):
            plan.skipped[Skip.LINKED] += 1
            continue
        if a in joined or b in joined:
            plan.skipped[Skip.ONE_LINK] += 1
            continue
        answer = same(a, b)
        if answer is None:
            plan.skipped[Skip.UNANSWERED] += 1
            continue
        if not answer:
            plan.skipped[Skip.NOT_SAME] += 1
            continue
        group_a, group_b = group_of.get(a), group_of.get(b)
        if group_a is not None and group_b is not None:
            plan.skipped[Skip.TWO_GROUPS] += 1
            continue
        refused: Skip | None = None
        for grouped, other in ((group_a, b), (group_b, a)):
            if grouped is None:
                continue
            rep = representative.get(grouped)
            if rep == other:
                continue
            # No elected member means nothing to compare with: fail closed.
            verdict = None if rep is None else same(other, rep)
            if verdict is None:
                refused = Skip.UNANSWERED
            elif not verdict:
                refused = Skip.REPRESENTATIVE
        if refused is not None:
            plan.skipped[refused] += 1
            continue
        plan.links.append(pair)
        # The singleton side has joined a group: it makes no second link this run.
        for side, grouped in ((a, group_a), (b, group_b)):
            if grouped is None:
                joined.add(side)
        parent[find(b)] = find(a)
        merged = (group_a or frozenset({a})) | (group_b or frozenset({b}))
        for m in merged:
            group_of[m] = merged
        if group_a is not None:
            representative = {**representative, merged: representative.get(group_a, a)}
        elif group_b is not None:
            representative = {**representative, merged: representative.get(group_b, b)}
    return plan


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


class RestatedLinksReport(BaseModel):
    """What one run asked, linked and left."""

    skipped_reason: str | None = None
    #: Pairs that met every §1 rule before the judge.
    candidates: int = 0
    #: Pairs a §1 rule left out, by rule.
    withheld: dict[str, int] = Field(default_factory=dict)
    #: Judge questions answered from the probe ledger.
    recalled: int = 0
    #: Judge questions put to the model.
    asked: int = 0
    #: Questions the cap left for a later run.
    waiting: int = 0
    llm_calls: int = 0
    #: Pairs linked, ``[a, b]`` each.
    linked: list[list[str]] = Field(default_factory=list)
    #: Judged pairs not linked, by reason.
    skipped: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    def payload(self) -> dict[str, object]:
        """The ``CONSOLIDATION_RUN`` payload: counts, not the linked ids."""
        return {
            "skipped_reason": self.skipped_reason,
            "candidates": self.candidates,
            "withheld": self.withheld,
            "recalled": self.recalled,
            "asked": self.asked,
            "waiting": self.waiting,
            "llm_calls": self.llm_calls,
            "linked": len(self.linked),
            "skipped": self.skipped,
        }


# ---------------------------------------------------------------------------
# Gather
# ---------------------------------------------------------------------------


@dataclass
class _Gathered:
    pairs: list[PairFacts]
    particles: dict[str, Particle]
    components: dict[str, frozenset[str]]
    withheld: Counter[str]


async def _candidate_pairs(
    session: AsyncSession, scope_ids: frozenset[str] | None
) -> tuple[list[tuple[Particle, Particle, float, bool]], dict[str, frozenset[str]]]:
    """The cards' candidate pairs, scoped to ``scope_ids`` when given."""
    from particles.store.candidate_cache import load_active_candidates
    from particles.store.relation_store import get_all_relations
    from particles.store.subject_store import list_particle_subject_pairs

    threshold = get_config().links_suggest.candidate_threshold
    components = co_evidential_components(
        await get_all_relations(session, RelationType.CO_EVIDENTIAL), 0.0
    )
    by_subject: dict[str, list[tuple[Particle, Any]]] = {}
    if scope_ids is not None:
        from particles.store.particle_store import get_particles_by_ids

        scoped = await get_particles_by_ids(session, sorted(scope_ids))
        wanted = {sid for p in scoped.values() for sid in p.subject_ids}
        for sid in sorted(wanted):
            by_subject[sid] = [
                (p, e)
                for p, e in await load_active_candidates(session, subject_id=sid)
                if is_pair_eligible(p)
            ]
    else:
        eligible = {
            p.id: (p, e) for p, e in await load_active_candidates(session) if is_pair_eligible(p)
        }
        for pid, sid in await list_particle_subject_pairs(session):
            if (entry := eligible.get(pid)) is not None:
                by_subject.setdefault(sid, []).append(entry)

    out: list[tuple[Particle, Particle, float, bool]] = []
    seen: set[frozenset[str]] = set()
    for sid in sorted(by_subject):
        cands = by_subject[sid]
        if len(cands) < 2:
            continue
        for c in enumerate_candidate_pairs(
            cands,
            threshold=threshold,
            linked=components,
            scope=scope_ids,
        ):
            key = frozenset((c.a.id, c.b.id))
            if key in seen:
                continue
            seen.add(key)
            out.append((c.a, c.b, c.similarity, c.same_source))
    return out, components


async def _removed_pairs(session: AsyncSession) -> set[frozenset[str]]:
    """Pairs whose co-evidential link an operator event removed (§1)."""
    from particles.store.event_store import (
        EventRefKind,
        OperatorEventType,
        list_events_in_range,
    )

    out: set[frozenset[str]] = set()
    for event in await list_events_in_range(session, event_type=OperatorEventType.RELATION_REMOVED):
        if (event.payload or {}).get("relation_type") != RelationType.CO_EVIDENTIAL.value:
            continue
        ids = [r.ref_id for r in event.refs if r.ref_kind == EventRefKind.PARTICLE]
        if len(ids) == 2:
            out.add(frozenset(ids))
    return out


async def _conflicted_pairs(session: AsyncSession) -> set[frozenset[str]]:
    """Pairs an open INCONSISTENCY names or a ``CONTRADICTS`` relation joins (§1)."""
    from particles.operations.lint.open_inconsistency import open_inconsistency_findings
    from particles.store.relation_store import get_all_relations

    out: set[frozenset[str]] = set()
    for rel in await get_all_relations(session, RelationType.CONTRADICTS):
        out.add(frozenset((rel.particle_a, rel.particle_b)))
    for finding in await open_inconsistency_findings(session):
        claims = sorted({pid for side in finding.conflict_sides or [] for pid in side})
        for i, x in enumerate(claims):
            for y in claims[i + 1 :]:
                out.add(frozenset((x, y)))
    return out


async def _gather(
    session: AsyncSession, *, scope_ids: frozenset[str] | None, bands: frozenset[str]
) -> _Gathered:
    """The in-scope pairs of §1, highest cosine first, and why the rest were left out."""
    from particles.core.ladders import IDENTIFIER_CROSS
    from particles.operations.curation.duplicate_groups import pair_withheld
    from particles.operations.curation.suppression import group_rulings, suppressed_keys
    from particles.store.observer_scope_join import lens_may_engage, load_scopes

    raw, components = await _candidate_pairs(session, scope_ids)
    withheld: Counter[str] = Counter()
    if not raw:
        return _Gathered([], {}, components, withheld)
    ruled = pair_withheld(await suppressed_keys(session), await group_rulings(session))
    conflicted = await _conflicted_pairs(session)
    removed = await _removed_pairs(session)
    decide = IDENTIFIER_CROSS.decide
    kept: list[tuple[Particle, Particle, float]] = []
    for a, b, similarity, same_source in raw:
        key = frozenset((a.id, b.id))
        if decide is not None and (decide((a.content, b.content)) is DuplicateVerdict.DIFFERENT):
            withheld["identifier_cross"] += 1
        elif same_source:
            withheld["one_source"] += 1
        elif band_of(similarity) not in bands:
            withheld["band_not_admitted"] += 1
        elif key in conflicted:
            withheld["conflict"] += 1
        elif ruled(a.id, b.id):
            withheld["ruling"] += 1
        elif key in removed:
            withheld["link_removed"] += 1
        else:
            kept.append((a, b, similarity))

    if kept and await lens_may_engage(session):
        involved = {p.id: p for a, b, _ in kept for p in (a, b)}
        scopes = await load_scopes(session, list(involved.values()))
        in_view: list[tuple[Particle, Particle, float]] = []
        for a, b, similarity in kept:
            if same_view(scopes[a.id], scopes[b.id]):
                in_view.append((a, b, similarity))
            else:
                withheld["observer_scope"] += 1
        kept = in_view

    kept.sort(key=lambda t: (-t[2], min(t[0].id, t[1].id), max(t[0].id, t[1].id)))
    particles = {p.id: p for a, b, _ in kept for p in (a, b)}
    pairs = [PairFacts(min(a.id, b.id), max(a.id, b.id), similarity) for a, b, similarity in kept]
    return _Gathered(pairs, particles, components, withheld)


async def _representatives(
    session: AsyncSession, groups: Iterable[frozenset[str]]
) -> tuple[dict[frozenset[str], str], dict[str, Particle]]:
    """Each group's elected member among its ACTIVE claims."""
    from particles.operations.curation.collect import election_ranks
    from particles.operations.curation.duplicate_groups import sort_key
    from particles.store.particle_store import get_particles_by_ids

    groups = list(groups)
    ids = sorted({m for g in groups for m in g})
    if not ids:
        return {}, {}
    loaded = await get_particles_by_ids(session, ids)
    active = {pid: p for pid, p in loaded.items() if p.status is Status.ACTIVE}
    ranks = await election_ranks(session, sorted(active))
    reps: dict[frozenset[str], str] = {}
    for g in groups:
        members = [m for m in g if m in active]
        if members:
            reps[g] = min(members, key=lambda m: sort_key(m, ranks))
    return reps, active


# ---------------------------------------------------------------------------
# Ask the judge (before the lock)
# ---------------------------------------------------------------------------


async def _judge_pairs(pairs: Sequence[tuple[str, str]]) -> list[JudgeVerdictKind | None]:
    """The judge over one batch. The test seam."""
    # Deferred import: a test seam. Tests patch
    # ``particles.operations.restated_links._judge_pairs``; tests/AGENTS.md
    # § Mocking strategy.
    from particles.operations.links_suggest import _judge_pairs as judge

    return await judge(pairs)


async def _answer(
    session: AsyncSession,
    questions: Sequence[tuple[str, str]],
    texts: Mapping[str, str],
    answers: dict[VerdictKey, bool],
    report: RestatedLinksReport,
    *,
    budget: int,
) -> int:
    """Answer ``questions`` from the ledger, then the judge, within ``budget`` asks.

    Each answer lands in ``answers`` under the pair's ledger key. Returns the
    questions asked. A failed or refused call answers nothing and writes no
    ledger row, so the question is asked again later (§3).
    """
    from particles.egress import EgressRefused

    stamp = duplicate_judge_stamp()
    keyed = {verdict_key(ProbeKind.DUPLICATE, texts[x], texts[y]): (x, y) for x, y in questions}
    missing = [k for k in keyed if k not in answers]
    remembered = await recall(session, ProbeKind.DUPLICATE, stamp.version, missing)
    answers.update(remembered)
    report.recalled += len(remembered)
    unasked = [k for k in missing if k not in remembered]
    ask, rest = unasked[:budget], unasked[budget:]
    report.waiting += len(rest)
    batch = get_config().links_suggest.reread.judge_batch
    asked = 0
    for start in range(0, len(ask), batch):
        if llm_circuit_open():
            report.waiting += len(ask) - start
            report.warnings.append("The LLM breaker is open; the judge was not asked.")
            break
        chunk = ask[start : start + batch]
        report.llm_calls += 1
        try:
            replies = await _judge_pairs([(texts[keyed[k][0]], texts[keyed[k][1]]) for k in chunk])
        except EgressRefused:
            report.waiting += len(ask) - start
            report.warnings.append("network.egress refuses the judge's endpoint; nothing asked.")
            break
        except Exception as exc:  # a judge failure never fails the caller (§3)
            report.waiting += len(ask) - start
            report.warnings.append(f"The judge call failed ({type(exc).__name__}).")
            log.warning("restated links: judge call failed: %s", type(exc).__name__)
            break
        asked += len(chunk)
        fresh: dict[VerdictKey, bool] = {}
        for k, reply in zip(chunk, replies, strict=False):
            if reply is JudgeVerdictKind.PARAPHRASE:
                fresh[k] = True
            elif reply is JudgeVerdictKind.DISTINCT:
                fresh[k] = False
        answers.update(fresh)
        await remember(
            session, ProbeKind.DUPLICATE, stamp.version, fresh, purpose="semantic_lint", rung=stamp
        )
    report.asked += asked
    return asked


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _skip_reason() -> tuple[str | None, frozenset[str]]:
    """Why nothing may be linked now, or ``None`` and the admitted bands."""
    cfg = get_config().links_suggest.cross_source
    bands = ADMITTED_BANDS[cfg.admitted]
    if not bands:
        return "links_suggest.cross_source.admitted is none", bands
    stamp = str(duplicate_judge_stamp())
    if cfg.admitted_stamp != stamp:
        return (
            f"the judge is now {stamp}; the admission was measured on {cfg.admitted_stamp}",
            bands,
        )
    return None, bands


async def link_restated_claims(
    session: AsyncSession,
    *,
    scope_ids: frozenset[str] | None = None,
    max_questions: int | None = None,
    actor: str = "restated-links",
) -> RestatedLinksReport:
    """Ask the judge about the in-scope pairs and link the ones §2 allows.

    ``scope_ids`` limits the run to pairs that touch those claims (one
    snapshot's new claims); ``None`` is the store-wide consolidation pass.
    ``max_questions`` caps the judge questions, defaulting to
    ``max_per_snapshot`` for a scoped run and ``max_per_run`` otherwise.
    Writes probe-ledger rows as each batch lands and the links under the
    writer lock at the end.
    """
    report = RestatedLinksReport()
    reason, bands = _skip_reason()
    if reason is not None:
        report.skipped_reason = reason
        return report
    cfg = get_config().links_suggest.cross_source
    if max_questions is None:
        max_questions = cfg.max_per_snapshot if scope_ids is not None else cfg.max_per_run
    if scope_ids is not None and not scope_ids:
        return report

    gathered = await _gather(session, scope_ids=scope_ids, bands=bands)
    report.candidates = len(gathered.pairs)
    report.withheld = dict(gathered.withheld)
    if not gathered.pairs:
        return report

    groups = {
        gathered.components[pid]
        for pair in gathered.pairs
        for pid in (pair.a, pair.b)
        if len(gathered.components.get(pid, frozenset())) > 1
    }
    reps, members = await _representatives(session, groups)
    texts = {pid: p.content for pid, p in {**members, **gathered.particles}.items()}
    answers: dict[VerdictKey, bool] = {}

    # Round 1: each pair's own question, highest cosine first.
    budget = max_questions
    budget -= await _answer(
        session,
        [(p.a, p.b) for p in gathered.pairs],
        texts,
        answers,
        report,
        budget=budget,
    )

    def same(x: str, y: str) -> bool | None:
        if x not in texts or y not in texts:
            return None
        return answers.get(verdict_key(ProbeKind.DUPLICATE, texts[x], texts[y]))

    # Round 2: the representative questions a SAME pair joining a group needs.
    rep_questions: list[tuple[str, str]] = []
    for p in gathered.pairs:
        if same(p.a, p.b) is not True:
            continue
        for side, other in ((p.a, p.b), (p.b, p.a)):
            group = gathered.components.get(side)
            if group is not None and len(group) > 1:
                rep = reps.get(group)
                if rep is not None and rep != other and rep in texts:
                    rep_questions.append((other, rep))
    if rep_questions:
        await _answer(session, rep_questions, texts, answers, report, budget=max(budget, 0))

    plan = plan_links(
        gathered.pairs,
        components=gathered.components,
        representative=reps,
        same=same,
    )
    report.skipped = {str(k): v for k, v in plan.skipped.items()}
    if not plan.links:
        return report

    from particles.store.particle_store import get_particles_by_ids
    from particles.store.relation_store import create_relation, get_relation

    stamp = str(duplicate_judge_stamp())
    run_id = str(uuid.uuid4())
    async with write_transaction(session):
        ids = sorted({pid for link in plan.links for pid in (link.a, link.b)})
        now = await get_particles_by_ids(session, ids)
        for link in plan.links:
            a, b = now.get(link.a), now.get(link.b)
            if any(p is None or p.status is not Status.ACTIVE for p in (a, b)):
                # Retired between the judge and the lock: nothing to link.
                report.skipped["retired_since"] = report.skipped.get("retired_since", 0) + 1
                continue
            if await get_relation(session, link.a, link.b, RelationType.CO_EVIDENTIAL) is not None:
                continue
            await create_relation(
                session,
                link.a,
                link.b,
                RelationType.CO_EVIDENTIAL,
                RelationCreatedBy.LLM_JUDGE,
                confidence=link.similarity,
                actor=actor,
                decided_by=stamp,
                run_id=run_id,
            )
            report.linked.append([link.a, link.b])
    return report


def render_restated_line(report: RestatedLinksReport) -> str:
    """The consolidation report's line for the pass."""
    label = "  restated links   "
    if report.skipped_reason is not None:
        return f"{label}skipped ({report.skipped_reason})"
    parts = [f"{len(report.linked)} linked", f"{report.candidates} pair(s) in scope"]
    if report.asked or report.recalled:
        parts.append(f"{report.asked} asked, {report.recalled} from the ledger")
    if report.waiting:
        parts.append(f"{report.waiting} waiting (links_suggest.cross_source.max_per_run)")
    return label + ", ".join(parts)
