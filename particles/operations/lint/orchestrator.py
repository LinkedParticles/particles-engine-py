# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""§9.4 Lint operation — orchestrator.

Gathers ACTIVE particles, runs each structural and (optionally) semantic
detector in turn, and assembles a ``LintReport``.

Structural checks (no LLM):
  - Staleness, retraction propagation, corpus-link integrity, confidence
    decay (``.staleness``).
  - Orphans, no-subject claims, phantom/low-coverage subjects, extraction-quality report,
    pending extractions, empty-COMPLETE-snapshot audit, schema-version audit,
    structured-claim subject mismatch, bare ``properties`` keys (``.coverage``).
  - Stale modality classifier stamps and the modality lens queue
    (``.modality``).
  - Granularity length pre-check (``.granularity``).
  - Undated-retirement census (``.retirement``) — once-believed retired
    particles with no stored retirement instant.
  - Wikidata link confidence (``.wikidata_links``).
  - Contestedness distribution (``.contestedness``) — store-level lens-divergence
    histogram under the store's own adopted policy set (absent when
    fewer than two policies are configured).
  - Open conflicts (``.open_inconsistency``) — one ``OPEN_INCONSISTENCY``
    WARNING per open INCONSISTENCY record, whatever its members' statuses.
  - Retracted restatements (``.retracted_restatement``) — an ACTIVE belief
    whose embedding is near a claim the operator retracted.

Semantic checks (LLM-assisted, when ``semantic=True``):
  - Contradictions (``.contradictions``).
  - Granularity violations (``.granularity``).

Co-evidential candidate proposal moved out of lint into the
``particles links suggest`` curation operation; lint no longer
emits ``CO_EVIDENTIAL_CANDIDATE`` findings.

Output: ``LintReport`` with JSON-LD-serialisable findings + Markdown Bridge
rendering.
"""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import (
    FIX_CAPABLE_CATEGORIES,
    ContradictionCheck,
    LintFinding,
    LintReport,
)
from particles.llm import purpose_allowed
from particles.observability import traced
from particles.operations._llm import llm_circuit_open
from particles.operations.probe_ledger import model_label
from particles.store.particle_store import get_inconsistency_particles

from .assertion_quality import _check_compound_assertions
from .citation_signal import _check_undeposited_cited_sources
from .contestedness import _check_contested
from .contradictions import (
    ContradictionProbeControl,
    _check_contradictions,
    _check_recorded_contradictions,
)
from .coverage import (
    _check_bare_properties_keys,
    _check_no_subject_claims,
    _check_orphans,
    _check_phantom_subjects,
    _check_structured_claim_subjects,
    _report_empty_complete_snapshots,
    _report_extraction_quality,
    _report_pending_extractions,
    _report_schema_versions,
    _report_unrecognised_members,
)
from .granularity import (
    _check_granularity_length,
    _check_granularity_violations,
)
from .lineage import _check_lineage_gaps
from .modality import (
    _check_modality_lens_divergence,
    _report_modality_classifiers,
    _report_pending_modality_grants,
)
from .open_inconsistency import open_inconsistency_findings
from .retirement import _check_undated_retirements
from .retracted_restatement import check_retracted_restatements
from .staleness import (
    _check_confidence_decay,
    _check_corpus_link_integrity,
    _check_recency_staleness,
    _check_retraction_propagation,
    _check_staleness,
)
from .wikidata_links import _check_wikidata_link_confidence


@traced("lint")
async def run_lint(
    session: AsyncSession,
    fix: bool = False,
    semantic: bool = True,
    low_coverage_threshold: int = 3,
    *,
    contradiction_probe: ContradictionProbeControl | None = None,
    granularity_probe: bool = True,
    actor: str = "lint",
    verify: bool = True,
    on_verify_plan: Callable[[int, float | None], None] | None = None,
) -> LintReport:
    """Run all lint checks and return a LintReport.

    Args:
        fix: if True, apply status changes immediately (staleness → PROVENANCE_STALE etc.).
            Defaults to False: lint is read-only unless the caller opts in.
        semantic: if True, run LLM-assisted contradiction and granularity checks
        low_coverage_threshold: subjects with fewer than this many ACTIVE CLAIM particles
            are flagged as PHANTOM_SUBJECT (0) or LOW_COVERAGE_SUBJECT (< threshold).
        contradiction_probe: optional cap/scope/progress control for the
            contradiction probe; also carries back the
            candidate-pair census. ``None`` keeps the probe unbounded.
        granularity_probe: set False to skip the per-particle LLM granularity
            check within the semantic pass. ``collect_cards`` does:
            ``GRANULARITY_VIOLATION`` has no card kind, so for the curation
            queue and the audit those LLM calls would be pure discard.
        actor: the verb a fix's ``CLAIMS_RETIRED`` events name (``reindex``
            passes its own); every claim a fix retires is named in the event
            log (security review 2026-10-28-1, O36).
        verify: with no ``contradiction_probe`` given, read each contradiction
            flag a second time while ``audit.verify_contradictions`` is on,
            and report an unconfirmed flag as ``CONTRADICTION_UNCONFIRMED``
            at ``WARNING``. ``False`` (``--no-verify``) keeps
            every flag a ``CONTRADICTION`` at ``ERROR``, as before. A caller
            that passes its own control decides this on the control.
        on_verify_plan: called once before the second readings are sent with
            their count and list-price estimate, so the CLI can say what they
            cost before it pays.
    """
    findings: list[LintFinding] = []

    # --- Structural checks ---
    findings += await _check_staleness(session, fix, actor=actor)
    findings += await _check_retraction_propagation(session, fix, actor=actor)
    findings += await _check_corpus_link_integrity(session, fix, actor=actor)
    findings += await _check_confidence_decay(session)
    findings += await _check_recency_staleness(session)
    findings += await _check_orphans(session)
    findings += await _check_no_subject_claims(session)
    findings += await _check_phantom_subjects(session, low_coverage_threshold)
    findings += await _report_extraction_quality(session)
    findings += await _report_pending_extractions(session)
    findings += await _report_empty_complete_snapshots(session)
    findings += await _report_schema_versions(session)
    findings += await _report_unrecognised_members(session)
    findings += await _report_modality_classifiers(session)
    findings += await _report_pending_modality_grants(session)
    findings += await _check_modality_lens_divergence(session)
    findings += await _check_structured_claim_subjects(session)
    findings += await _check_bare_properties_keys(session)
    findings += await _check_granularity_length(session)
    findings += await _check_compound_assertions(session)
    findings += await _check_undated_retirements(session)
    findings += await _check_lineage_gaps(session)

    findings += await _check_wikidata_link_confidence(session)
    findings += await _check_undeposited_cited_sources(session)
    # One INCONSISTENCY status scan feeds both the contested badges and the
    # per-record OPEN_INCONSISTENCY findings.
    open_records = await get_inconsistency_particles(session)
    findings += await _check_contested(session, open_records)
    findings += await open_inconsistency_findings(session, open_records)
    findings += await _check_recorded_contradictions(session)
    restated, restatement_check = await check_retracted_restatements(session)
    findings += restated

    # --- Semantic checks (LLM-assisted) ---
    # A refused semantic_lint endpoint skips the pass with its own
    # reason; it never reaches the breaker, whose reason stays distinct.
    semantic_refused = semantic and not purpose_allowed("semantic_lint")
    check: ContradictionCheck | None = None
    if semantic and not semantic_refused:
        control = contradiction_probe
        if control is None:
            # ``particles lint`` and ``POST /lint``: uncapped, and every flag
            # the second reading does not confirm is shown, not dropped.
            reads = verify and get_config().audit.verify_contradictions
            control = ContradictionProbeControl(verify=reads, report_unconfirmed=reads)
            control.on_verify_plan = on_verify_plan
        findings += await _check_contradictions(session, fix, control=control)
        check = _contradiction_check(control)
        if granularity_probe:
            findings += await _check_granularity_violations(session)

    summary: dict[str, int] = {}
    for f in findings:
        summary[f.finding_type] = summary.get(f.finding_type, 0) + 1

    fixed_counts: dict[str, int] = {}
    if fix:
        # Every finding in a fix-capable category was paired with a status
        # transition by its detector (1:1). Reflect that here.
        for category in FIX_CAPABLE_CATEGORIES:
            fixed_counts[category] = summary.get(category, 0)
        await session.commit()

    return LintReport(
        findings=findings,
        summary=summary,
        fixed_counts=fixed_counts,
        # Account-level LLM failure during the semantic pass tripped the breaker,
        # or the posture refused the endpoint: report that
        # semantic checks were skipped, not clean, and say which.
        semantic_skipped=semantic_refused or (semantic and llm_circuit_open()),
        semantic_skipped_reason=(
            "egress"
            if semantic_refused
            else ("llm_unavailable" if semantic and llm_circuit_open() else None)
        ),
        contradiction_check=check,
        retracted_restatement_check=restatement_check,
    )


def _contradiction_check(control: ContradictionProbeControl) -> ContradictionCheck:
    """The report's account of the contradiction check."""
    return ContradictionCheck(
        probed=control.probes_run,
        flagged=control.flagged,
        rung_flagged=control.rung_flagged,
        verify=control.verify,
        verify_model=model_label("verification") if control.verify else None,
        confirmed=control.confirmed if control.verify else 0,
        rejected=control.rejected,
        rejected_earlier=control.rejected_earlier,
        unread=control.unverified,
        unread_reason=control.unread_reason,
        unread_reasons=dict(control.unread_reasons),
        planned_readings=control.planned_readings,
        readings_estimate_usd=control.readings_estimate_usd,
    )
