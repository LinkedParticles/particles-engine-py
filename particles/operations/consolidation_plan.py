# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""``memory consolidate --dry-run``: each pass's gather, priced, nothing sent.

:func:`plan_consolidation` runs the gather half of every pass in the cycle's
order and stops before the first LLM call: the snapshots pass 1
would extract, the candidate pairs passes 2 and 2b would probe, the paraphrase
candidates pass 2b' would ask about, the triggers pass 2c would examine, the
held claims pass 2d would re-check and the pairs it would check them against,
the candidate pairs the census would probe, and the matcher groups the utility
pass would judge. Each LLM-priced pass is priced at list price over estimated
tokens (:mod:`particles.operations.spend_estimate`).
It writes nothing, takes no cycle lock and makes no LLM call; the shape copies
``particles structure --dry-run``, whose dry run doubles as the coverage probe.

Where a dry gather cannot see what the run would see, the plan says so rather
than guess: the run computes the delta scope after pass 1 and the embed pass,
so the plan's scope omits the beliefs pass 1 would mint and the beliefs the
embed pass would give a vector, and pass 1's listing is taken before the
run's stale-claim reset and superseded-generation collapse.

``consolidation.budget_usd`` is simulated with the run's own decision
(:func:`~particles.core.spend_budget.decide_spend`): spend so far is the sum of
the estimates of the passes before, so the plan names the passes the budget
would skip at these estimates.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, computed_field
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.consolidation_cadence import decide_census
from particles.core.schema import SuggestMode
from particles.core.spend_budget import admit_round, decide_spend
from particles.corpus.store import PendingSnapshot
from particles.llm.usage import format_usd
from particles.operations.consolidation import (
    PASS_ORDER,
    _abstraction_cap_estimate,
    _delta_scope_ids,
    _event_started_at,
    _extract_selection,
    _plan_utility,
    _reanchor_estimate,
    _round_heads,
    _semantic_availability,
    _utcnow,
    catchup_listing,
    extraction_plan_estimate,
    latest_census_event,
    latest_run_event,
    paraphrase_estimate,
    release_estimate,
)
from particles.operations.contradiction_disclosure import covered_pair_set
from particles.operations.curation.collect import collect_cards
from particles.operations.curation.reach import census_reached_ids
from particles.operations.extract_budget import (
    extraction_route_priced,
    pass_one_limit,
    price_candidates,
)
from particles.operations.extraction_reads import ReadSummary
from particles.operations.graph_titles import plan_cycle_pass
from particles.operations.graph_titles import unavailable_reason as group_titles_unavailable
from particles.operations.held_release import run_release
from particles.operations.lint import ContradictionProbeControl
from particles.operations.paraphrases import run_paraphrases
from particles.operations.pass_one_order import (
    QUEUE_CLASSES,
    OrderPolicy,
    order_pass_one,
    queue_class,
    round_window,
    transcript_hold,
)
from particles.operations.reanchor import prior_cursor, run_reanchor
from particles.operations.reconcile import count_supersession_candidates, count_update_candidates
from particles.operations.spend_estimate import (
    PassEstimate,
    context_call_estimate,
    probe_estimate,
)
from particles.operations.utility_mining import estimate_judge_calls
from particles.operations.validity import regenerate_validity
from particles.store.particle_store import count_active_particles_without_embedding

#: The line a metered run prints afterwards, named so the two can be compared.
MEASURED_LINE = "LLM usage: … ≈ $X at list price."


class PlannedPass(BaseModel):
    """One pass of the cycle as the dry run found it."""

    name: str
    position: int
    action: Literal["run", "skip"]
    #: What the gather found, or why the pass would be skipped.
    detail: str
    #: True for a pass that pays for LLM calls when it runs.
    llm_priced: bool = False
    calls: int = 0
    #: List price over estimated tokens in US$; ``None`` when a model is unpriced.
    estimate_usd: float | None = 0.0
    #: Config keys the per-call token figures came from.
    basis: str = ""
    #: Set when ``consolidation.budget_usd`` would skip the pass at these estimates.
    budget_skip: str | None = None


class ConsolidationPlan(BaseModel):
    """The output of :func:`plan_consolidation`."""

    store: str = "default"
    scope: Literal["delta", "store"] = "delta"
    effective_scope: Literal["delta", "store"] = "delta"
    watermark: datetime | None = None
    scope_particle_count: int | None = None
    #: Why the LLM passes would be skipped (``--structural-only``, no key, …).
    semantic_degraded_reason: str | None = None
    budget_usd: float | None = None
    passes: list[PlannedPass] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_calls(self) -> int:
        """LLM calls across the passes that would run."""
        return sum(p.calls for p in self._spending())

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_usd(self) -> float | None:
        """US$ across the passes that would run; ``None`` when any is unpriced."""
        total = 0.0
        for p in self._spending():
            if p.estimate_usd is None:
                return None
            total += p.estimate_usd
        return total

    def _spending(self) -> list[PlannedPass]:
        return [p for p in self.passes if p.action == "run" and p.budget_skip is None]


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _planned(
    name: str,
    detail: str,
    estimate: PassEstimate | None = None,
    *,
    action: Literal["run", "skip"] = "run",
) -> PlannedPass:
    return PlannedPass(
        name=name,
        position=PASS_ORDER.index(name) + 1,
        action=action,
        detail=detail,
        llm_priced=estimate is not None,
        calls=estimate.calls if estimate is not None else 0,
        estimate_usd=estimate.usd if estimate is not None else 0.0,
        basis=estimate.basis if estimate is not None else "",
    )


def _skipped(name: str, reason: str) -> PlannedPass:
    return _planned(name, reason, action="skip")


async def _plan_budgeted_extract(
    session: AsyncSession, pending: list[PendingSnapshot], limit: float
) -> PlannedPass:
    """Pass 1 under ``consolidation.extract_budget_usd``: its first round exactly.

    Round 1 is sized by worst cases, which need no measurement, so the plan
    shows it as the run will take it. Later rounds depend on tonight's measured
    spend; the plan projects them from the last run's recorded factors and says so.
    """
    cfg = get_config().consolidation
    policy = OrderPolicy.from_config()
    heads = _round_heads(order_pass_one(pending, policy), set())
    window = round_window(heads, max(20, 2 * cfg.max_pending_entries), policy)
    candidates = await price_candidates(session, window, {}, batched=cfg.extract_batching)
    # round 1 under the same backlog floor the run applies.
    hold = transcript_hold(
        candidates,
        limit_usd=limit,
        remaining_usd=limit,
        share=policy.backlog_share,
        ceiling=cfg.max_pending_entries,
        slots_left=cfg.max_pending_entries,
        last_round=cfg.extract_batching and cfg.extract_max_rounds <= 1,
    )
    first = admit_round(
        candidates,
        remaining_usd=limit,
        limit_usd=limit,
        rates={},
        slots=cfg.max_pending_entries if cfg.extract_batching else 1,
        holds={"transcripts": hold} if hold is not None else None,
    )
    detail = (
        f"budgeted (consolidation.extract_budget_usd, limit US{format_usd(limit)}): "
        f"round 1 would read {_plural(len(first.admitted), 'snapshot')}"
        + (f" of class {first.klass}" if first.klass else "")
        + (f" in the {first.queue_class} queue class" if first.queue_class else "")
        + f" at a worst case of US{format_usd(first.worst_case_usd)}; "
        f"{_plural(len(pending), 'pending snapshot')}, "
        f"ceiling consolidation.max_pending_entries = {cfg.max_pending_entries}"
    )
    if first.too_large:
        detail += f"; {_plural(len(first.too_large), 'snapshot')} too large for the limit"
    prior = await latest_run_event(session)
    factors = (prior.payload or {}).get("extract_budget", {}).get("factor") if prior else None
    estimates = [c.estimate_usd for c in candidates if c.estimate_usd]
    if isinstance(factors, dict) and factors and estimates:
        mean = sum(estimates) / len(estimates)
        k = min(float(v) for v in factors.values())
        projected = min(cfg.max_pending_entries, int(limit / (k * mean))) if k * mean > 0 else 0
        detail += (
            f"; projected night about {projected} snapshots at the last run's factor "
            f"×{k:.2f} (a projection: later rounds use tonight's measured spend)"
        )
    else:
        detail += "; later rounds use tonight's measured spend, so the night is not projected"
    return _planned(
        "extract",
        detail,
        PassEstimate(
            calls=len(first.admitted), usd=limit, basis="consolidation.extract_budget_usd"
        ),
    )


def _describe_reads(reads: ReadSummary) -> str:
    """What pass 1 would read: the tails, the carried chunks, the capped ones."""
    text = f"would read {reads.read_chars:,} of {reads.whole_chars:,} characters"
    notes: list[str] = []
    if reads.delta:
        notes.append(f"{_plural(reads.delta, 'append-only tail')}")
    if reads.carried:
        notes.append(f"{_plural(reads.carried, 'chunk')} carried forward")
    if reads.capped:
        notes.append(f"{_plural(reads.capped, 'chunk')} past extraction.max_llm_calls_per_source")
    return text + (f" ({', '.join(notes)})" if notes else "")


async def plan_consolidation(  # noqa: PLR0915 — one linear walk of the pass list
    session: AsyncSession,
    *,
    store: str = "default",
    scope: Literal["delta", "store"] = "delta",
    structural_only: bool = False,
    actor: str = "memory-consolidate",
    projection_skip_reason: str | None = None,
) -> ConsolidationPlan:
    """Each pass's gather and estimate; no write, no LLM call, no lock.

    ``projection_skip_reason`` is the Surface's verdict on pass 6, as
    :func:`~particles.operations.consolidation.run_consolidation` receives it.
    """
    from particles.corpus.store import list_refreshable_local_entries

    config = get_config()
    cfg = config.consolidation
    plan = ConsolidationPlan(
        store=store, scope=scope, effective_scope=scope, budget_usd=cfg.budget_usd
    )
    semantic_ok, degrade_reason = _semantic_availability(structural_only)
    plan.semantic_degraded_reason = None if semantic_ok else degrade_reason
    passes = plan.passes

    # pass 0.5 — local refresh (zero-LLM)
    if not config.local_refresh.enabled:
        passes.append(_skipped("refresh", "local_refresh.enabled is false"))
    else:
        entries = await list_refreshable_local_entries(session)
        checked = min(len(entries), config.local_refresh.max_entries)
        passes.append(
            _planned("refresh", f"would check {_plural(checked, 'local source')}; no LLM call")
        )

    # pass 1 — extract catch-up
    pending, _ = await catchup_listing(session)
    if not cfg.extract_pending:
        passes.append(_skipped("extract", "consolidation.extract_pending is false"))
    elif not semantic_ok:
        passes.append(
            _skipped(
                "extract",
                f"extraction is LLM-priced ({degrade_reason}); "
                f"{_plural(len(pending), 'snapshot')} pending",
            )
        )
    elif (limit := pass_one_limit(cfg.budget_usd)) is not None and extraction_route_priced():
        passes.append(await _plan_budgeted_extract(session, pending, limit))
    else:
        chosen = _extract_selection(pending, batching=cfg.extract_batching)
        estimate, reads = await extraction_plan_estimate(
            session, chosen, batching=cfg.extract_batching
        )
        # say how many of the chosen came from the priority class.
        priority = set(cfg.priority_tags)
        tagged = {item.snapshot_id for item in pending if item.tags & priority}
        first = sum(1 for _, snapshot_id in chosen if snapshot_id in tagged)
        priority_note = f", {first} from consolidation.priority_tags" if priority else ""
        # the queue classes the chosen set comes from.
        policy = OrderPolicy.from_config()
        by_id = {item.snapshot_id: item for item in pending}
        split = Counter(queue_class(by_id[sid], policy) for _, sid in chosen)
        if len(split) > 1:
            priority_note += ", by class: " + ", ".join(
                f"{k} {split[k]}" for k in QUEUE_CLASSES if split[k]
            )
        passes.append(
            _planned(
                "extract",
                f"would extract {len(chosen)} of {_plural(len(pending), 'pending snapshot')} "
                f"(consolidation.max_pending_entries = {cfg.max_pending_entries}"
                f"{priority_note}), {_describe_reads(reads)}; listed before the run's "
                "stale-claim reset and superseded-generation collapse",
                estimate,
            )
        )

    # pass 1b — embed (zero-LLM, so not gated on semantic_ok)
    embed_cap = cfg.embed.max_per_run
    if embed_cap == 0:
        passes.append(_skipped("embed", "consolidation.embed.max_per_run is 0"))
    else:
        missing = await count_active_particles_without_embedding(session)
        passes.append(
            _planned(
                "embed",
                f"would embed {min(missing, embed_cap)} of "
                f"{_plural(missing, 'belief')} stored without a vector "
                f"(consolidation.embed.max_per_run = {embed_cap}); no LLM call; "
                "skipped by the run if no embedding encoder loads",
            )
        )

    # pass 1c — validity (zero-LLM, so not gated on semantic_ok).
    # The plan reads the store as it is now; the run also dates what pass 1
    # extracts.
    if not get_config().validity_backfill.consolidate:
        passes.append(_skipped("validity", "validity_backfill.consolidate is false"))
    else:
        planned_validity = await regenerate_validity(session, dry_run=True)
        passes.append(
            _planned(
                "validity",
                f"would date {planned_validity.set} of "
                f"{_plural(planned_validity.scope, 'undated or stale claim')} from the "
                "absolute dates in their prose, plus any claim this run extracts; "
                "no LLM call",
            )
        )

    # §4 delta scope. The run computes it after pass 1; the plan cannot.
    scope_ids: frozenset[str] | None = None
    watermark: datetime | None = None
    if scope == "delta":
        prior = await latest_run_event(
            session, actor=actor, successful_only=True, exclude_degraded=True
        )
        if prior is None:
            plan.effective_scope = "store"
        else:
            watermark = _event_started_at(prior)
            plan.watermark = watermark
            scope_ids = await _delta_scope_ids(session, watermark)
            plan.scope_particle_count = len(scope_ids)

    # pass 2 — reconcile sweep
    if not semantic_ok:
        passes.append(
            _skipped("reconcile", f"replacement-signal probes are LLM-priced ({degrade_reason})")
        )
    else:
        pairs = await count_supersession_candidates(session)
        probes = min(pairs, cfg.max_reconcile_probes)
        passes.append(
            _planned(
                "reconcile",
                f"{_plural(pairs, 'candidate pair')}, would probe {probes} "
                f"(consolidation.max_reconcile_probes = {cfg.max_reconcile_probes})",
                probe_estimate(probes),
            )
        )

    # pass 2b — update supersession
    if not semantic_ok:
        passes.append(
            _skipped(
                "reconcile_updates", f"update-supersession probes are LLM-priced ({degrade_reason})"
            )
        )
    elif not config.reconciliation.update_supersession.enabled:
        passes.append(
            _skipped("reconcile_updates", "reconciliation.update_supersession.enabled is false")
        )
    else:
        pairs = await count_update_candidates(session, scope_ids)
        probes = min(pairs, cfg.max_update_probes)
        passes.append(
            _planned(
                "reconcile_updates",
                f"{_plural(pairs, 'qualifying pair')}, would probe {probes} "
                f"(consolidation.max_update_probes = {cfg.max_update_probes}); "
                "up to a second probe each",
                probe_estimate(2 * probes),
            )
        )

    # pass 2b' — paraphrases (its own dry run: no call, no write)
    update_cfg = config.reconciliation.update_supersession
    if not semantic_ok:
        passes.append(_skipped("paraphrases", f"update probes are LLM-priced ({degrade_reason})"))
    elif not update_cfg.enabled:
        passes.append(
            _skipped("paraphrases", "reconciliation.update_supersession.enabled is false")
        )
    elif update_cfg.max_paraphrases == 0:
        passes.append(
            _skipped("paraphrases", "reconciliation.update_supersession.max_paraphrases is 0")
        )
    else:
        cursor = await prior_cursor(session, actor, "paraphrases")
        para = await run_paraphrases(session, cursor=cursor, dry_run=True)
        passes.append(
            _planned(
                "paraphrases",
                f"{_plural(para.triggers, 'update retirement')} past the cursor examined, "
                f"{_plural(para.above_floor, 'claim')} above "
                f"reconciliation.update_supersession.paraphrase_floor = "
                f"{update_cfg.paraphrase_floor}, would probe {para.probes} "
                f"(consolidation.max_paraphrase_probes = {cfg.max_paraphrase_probes}"
                f"{', capped' if para.capped else ''}); up to a second reading each, plus "
                "the phrasings of any claim the run itself retires",
                paraphrase_estimate(para),
            )
        )

    # pass 2c — re-anchor (its own dry run: no call, no write)
    if not semantic_ok:
        passes.append(_skipped("reanchor", f"re-anchor probes are LLM-priced ({degrade_reason})"))
    elif not cfg.reanchor.enabled:
        passes.append(_skipped("reanchor", "consolidation.reanchor.enabled is false"))
    else:
        cursor = await prior_cursor(session, actor)
        reanchor = await run_reanchor(session, cursor=cursor, actor=actor, dry_run=True)
        detail = (
            reanchor.skipped_reason
            if reanchor.skipped_reason
            else (
                f"{_plural(reanchor.triggers, 'update retirement')}, "
                f"{_plural(reanchor.candidates, 'candidate claim')}; "
                "up to a second reading each"
            )
        )
        passes.append(_planned("reanchor", detail, _reanchor_estimate(reanchor)))

    # pass 2d — held-claim release (its own dry run: no call, no write)
    if not semantic_ok:
        passes.append(
            _skipped("release", f"contradiction probes are LLM-priced ({degrade_reason})")
        )
    elif not cfg.release.enabled:
        passes.append(_skipped("release", "consolidation.release.enabled is false"))
    else:
        release = await run_release(session, dry_run=True)
        detail = (
            release.skipped_reason
            if release.skipped_reason
            else (
                f"{_plural(release.qualifying, 'held claim')} behind a retired claim, "
                f"would examine {release.examined} "
                f"(consolidation.release.max_records = {cfg.release.max_records}) against "
                f"{_plural(release.pairs, 'pair')}; up to a second reading each"
            )
        )
        passes.append(_planned("release", detail, release_estimate(release)))

    # pass 3 — census: its own cadence first, then the probe's
    # candidate pairs, gathered with a cap of 0, over changes since the last
    # census (store-wide when none is on record or on --scope store).
    census_event = await latest_census_event(session, actor=actor)
    census = decide_census(
        enabled=cfg.census.enabled,
        interval_hours=cfg.census.interval_hours,
        last_ran=_event_started_at(census_event) if census_event is not None else None,
        now=_utcnow(),
        store_wide=scope == "store",
    )
    census_scope_ids: frozenset[str] | None = None
    if census.run and scope == "delta" and census.last_ran is not None:
        census_scope_ids = await _delta_scope_ids(session, census.last_ran)
    if not census.run:
        passes.append(_skipped("census", census.reason or "census skipped"))
    elif not semantic_ok:
        passes.append(
            _planned(
                "census",
                f"structural finders only; contradiction probe not run ({degrade_reason})",
            )
        )
    else:
        audit = config.audit
        control = ContradictionProbeControl(
            max_probes=0,
            scope_particle_ids=census_scope_ids,
            exclude_pairs=await covered_pair_set(session),
            # the run admits reached pairs, so the plan counts them.
            reached_particle_ids=await census_reached_ids(session),
        )
        await collect_cards(
            session,
            semantic=True,
            duplicate_mode=SuggestMode.REPORT,
            contradiction_probe=control,
            duplicate_scope_ids=census_scope_ids,
        )
        probes = min(control.candidate_pairs, audit.max_contradiction_probes)
        readings = (
            min(probes, audit.max_contradiction_verifications) if audit.verify_contradictions else 0
        )
        passes.append(
            _planned(
                "census",
                f"{_plural(control.candidate_pairs, 'candidate pair')}, would probe {probes} "
                f"(audit.max_contradiction_probes = {audit.max_contradiction_probes})"
                + (
                    f" and read up to {readings} flag(s) a second time "
                    f"(audit.max_contradiction_verifications)"
                    if readings
                    else ""
                ),
                probe_estimate(probes)
                + context_call_estimate("verification", readings, batched=True),
            )
        )

    # passes 3b, 3c and 4 — zero-LLM
    passes.append(_planned("disclose", "opens, closes and regroups census records; no LLM call"))
    if not config.consolidation.stitch.enabled:
        passes.append(_skipped("stitch", "consolidation.stitch.enabled is false"))
    else:
        passes.append(_planned("stitch", "measures the subject graph store-wide; no LLM call"))
    passes.append(_planned("curation", "persists the card collection; no LLM call"))

    # pass 5 — utility mining: the plan IS the pass's gather
    if not config.utility.mining.enabled:
        passes.append(_skipped("utility", "utility.mining.enabled is false"))
    else:
        mines = await _plan_utility(
            session, watermark=watermark if scope_ids is not None else None, behavioural=semantic_ok
        )
        groups = sum(len(mine.groups) for mine in mines)
        shown = sum(mine.candidates for mine in mines)
        nominated = sum(len(mine.nominated) for mine in mines)
        passes.append(
            _planned(
                "utility",
                f"{_plural(len(mines), 'session')} to mine, {shown} shown belief(s), "
                f"{nominated} literal nomination(s); "
                f"would make {_plural(groups, 'judge call')} "
                f"(utility.mining.max_behavioural_calls = "
                f"{config.utility.mining.max_behavioural_calls})",
                estimate_judge_calls(mines, batched=True),
            )
        )

    # pass 5b — abstraction, at its cap (its gather is the promotion itself)
    if not cfg.abstraction.enabled:
        passes.append(_skipped("abstraction", "consolidation.abstraction.enabled is false"))
    elif not semantic_ok:
        passes.append(
            _skipped("abstraction", f"synthesis + judges are LLM-priced ({degrade_reason})")
        )
    else:
        passes.append(
            _planned(
                "abstraction",
                f"up to {cfg.abstraction.max_promotions_per_run} promotion(s) "
                "(consolidation.abstraction.max_promotions_per_run), three calls each, at the cap",
                _abstraction_cap_estimate(),
            )
        )

    # pass 6 — projection (Surface-injected; deposits and renders, no LLM call)
    if projection_skip_reason is not None:
        passes.append(_skipped("projection", projection_skip_reason))
    else:
        passes.append(
            _planned(
                "projection",
                "harvests memory files and re-renders the projection; no LLM call "
                "(a later run's pass 1 extracts what it deposits)",
            )
        )

    # pass 6a — the rank-lift monitor: reads only, never priced
    if not get_config().utility.monitor.enabled:
        passes.append(_skipped("rank_lift", "utility.monitor.enabled is false"))
    elif not get_config().utility.enabled:
        passes.append(_skipped("rank_lift", "utility.enabled is false (no rank-lift to judge)"))
    else:
        passes.append(
            _planned(
                "rank_lift",
                "checks whether the configured rank-lift puts the beliefs used outside the "
                "head into it, in every view a session reads; no LLM call",
            )
        )

    # pass 6b — the closure measure: reads only, never priced
    passes.append(
        _planned(
            "measure",
            "counts contested beliefs store-wide and the lifecycle transitions since the "
            "previous run; no LLM call",
        )
    )

    # pass 6c — written group titles: one request per subject that
    # has a shown group with no title, priced from the real briefs
    titles_off = group_titles_unavailable()
    if titles_off is not None:
        passes.append(_skipped("group_titles", titles_off))
    elif not semantic_ok:
        passes.append(_skipped("group_titles", f"titles are LLM-priced ({degrade_reason})"))
    else:
        titles = await plan_cycle_pass(session)
        detail = (
            f"{titles.groups} group(s) without a title on {titles.subjects} subject(s) whose "
            f"neighbourhood is shown as an overview (graph.max_titled_anchors = "
            f"{config.graph.max_titled_anchors})"
        )
        if titles.inner_parts:
            detail += (
                f"; {titles.inner_groups} group(s) without a title inside their "
                f"{titles.inner_parts} crowded group(s)"
            )
        passes.append(_planned("group_titles", detail, titles.estimate))

    _simulate_budget(plan)
    return plan


def _simulate_budget(plan: ConsolidationPlan) -> None:
    """Mark the passes ``consolidation.budget_usd`` would skip at these estimates."""
    if plan.budget_usd is None:
        return
    spent = 0.0
    for planned in plan.passes:
        if planned.action != "run" or not planned.llm_priced or planned.calls == 0:
            continue
        verdict = decide_spend(
            spent_usd=spent, budget_usd=plan.budget_usd, estimate_usd=planned.estimate_usd
        )
        if verdict == "skip":
            estimate = (
                "unpriced" if planned.estimate_usd is None else format_usd(planned.estimate_usd)
            )
            planned.budget_skip = (
                f"would be skipped, US{format_usd(spent)} of US{format_usd(plan.budget_usd)} "
                f"spent before it and US{estimate} more"
                if planned.estimate_usd is not None
                else f"would be skipped, US{format_usd(spent)} of "
                f"US{format_usd(plan.budget_usd)} spent before it"
            )
            continue
        spent += planned.estimate_usd or 0.0


def _usd(value: float | None) -> str:
    return "unpriced" if value is None else f"≈ {format_usd(value)}"


def render_consolidation_plan(plan: ConsolidationPlan) -> str:
    """The human dry-run report: one line per pass, the total, and how to read it."""
    lines = [
        f"Consolidation dry run for store '{plan.store}': nothing written, no LLM call made.",
    ]
    if plan.effective_scope == "delta" and plan.watermark is not None:
        lines.append(
            f"Semantic scope: delta since {plan.watermark:%Y-%m-%d %H:%M} UTC "
            f"({plan.scope_particle_count or 0} beliefs, before pass 1 adds its extractions)."
        )
    else:
        lines.append("Semantic scope: the whole store.")
    if plan.semantic_degraded_reason:
        lines.append(f"LLM passes would be skipped: {plan.semantic_degraded_reason}.")
    lines.append("")
    for planned in plan.passes:
        head = f"  {planned.position:>2} {planned.name:<18}"
        if planned.action == "skip":
            lines.append(f"{head}skipped: {planned.detail}")
            continue
        line = f"{head}{planned.detail}"
        if planned.llm_priced:
            line += f"; ~{_plural(planned.calls, 'LLM call')}, {_usd(planned.estimate_usd)}"
        if planned.budget_skip:
            line += f" [budget: {planned.budget_skip}]"
        lines.append(line)
    lines.append("")
    lines.append(
        f"Estimated total: ~{_plural(plan.total_calls, 'LLM call')}, "
        f"{_usd(plan.total_usd)} at list price."
    )
    if plan.budget_usd is not None:
        skipped = [p.name for p in plan.passes if p.budget_skip]
        lines.append(
            f"Budget: consolidation.budget_usd = US{format_usd(plan.budget_usd)}"
            + (
                f"; at these estimates the run would skip {', '.join(skipped)}."
                if skipped
                else "; every pass fits at these estimates."
            )
        )
    bases: list[str] = []
    for planned in plan.passes:
        if planned.action != "run":
            continue
        for key in planned.basis.replace("; ", ", ").split(", "):
            if key and key not in bases:
                bases.append(key)
    lines.append(
        "These are list-price estimates over estimated tokens (llm.price_per_mtok and the "
        "per-call figures "
        + (", ".join(bases) if bases else "audit.estimate_*")
        + "). Batch and prompt-cache pricing apply only where the run would use them, "
        "and the output figures lean high. A metered run prints its measured "
        f'cost afterwards as the "{MEASURED_LINE}" line and records it on the '
        "CONSOLIDATION_RUN event; compare the two."
    )
    return "\n".join(lines) + "\n"
