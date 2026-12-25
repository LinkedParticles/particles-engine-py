# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Extraction quality dashboard (Appendix B §8).

Aggregate queries delegated to the store layer; no LLM calls, no
mutations. Returns a QualityReport with particle calibration distribution,
corpus snapshot status counts, subject coverage metrics, the store's
recorded LLM spend, the curation queue's precision over the default window, and
the open curation cards by kind and reach.

For full structural and semantic diagnostics use the Lint operation.
"""

from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import CalibrationBucket, CurationQueueCounts, QualityReport
from particles.core.status import Status
from particles.corpus.store import count_entries, count_snapshots_by_extraction_status
from particles.ingest.refusal_hold import held_snapshots
from particles.observability import traced
from particles.operations.llm_spend import store_llm_spend
from particles.store.curation_snapshot_store import latest_snapshot
from particles.store.particle_store import (
    count_active_particles_by_calibration_source,
    count_active_particles_without_embedding,
    count_particles_by_status,
    count_structured_claim_coverage,
)
from particles.store.subject_store import (
    count_subjects,
    count_subjects_without_active_particles,
)

log = logging.getLogger(__name__)


@traced("quality")
async def get_quality_report(session: AsyncSession) -> QualityReport:
    """Compute and return the extraction quality dashboard metrics."""

    status_counts = await count_particles_by_status(session)
    active_particles = status_counts.get(Status.ACTIVE.value, 0)
    inconsistency_particles = status_counts.get(Status.INCONSISTENCY.value, 0)

    cal_counts = await count_active_particles_by_calibration_source(session)
    total_active = active_particles or 1  # avoid division by zero
    calibration = [
        CalibrationBucket(
            source=src,
            count=cnt,
            fraction=round(cnt / total_active, 4),
        )
        for src, cnt in sorted(cal_counts.items(), key=lambda x: -x[1])
    ]
    # Extractor-only by design: this fraction tracks raw extractor output for the
    # metadata-theater alert (Risk #11). Uncalibrated agent self-reports
    # (AGENT_ASSERTED) appear as their own `calibration` bucket above and
    # are surfaced by the COMPOUND_ASSERTION lint — not folded in here, since
    # recalibration benchmarks apply to extractors, not self-reports.
    direct_count = cal_counts.get("EXTRACTOR_DIRECT", 0)
    extractor_direct_fraction = round(direct_count / total_active, 4) if active_particles else 0.0

    snap_counts = await count_snapshots_by_extraction_status(session)
    total_entries = await count_entries(session)
    total_subjects = await count_subjects(session)
    subjects_without_particles = await count_subjects_without_active_particles(session)
    # exporters and reports surface structured-claim coverage;
    # nothing generates the annotation outside extraction and `particles structure`.
    coverage = await count_structured_claim_coverage(session)
    # summed from the recorded run events, never a stored counter.
    llm_spend = await store_llm_spend(session)
    # queue precision over the default window, read from the gesture
    # log and the retained collections; ``None`` when there is nothing to measure.
    # defer: cycle — the curation package's ``collect`` imports this module, so
    # a module-top import fails whenever this module is imported first.
    from particles.operations.curation.precision import curation_precision

    precision = await curation_precision(session)
    # PENDING snapshots a current refusal holds.
    held = await held_snapshots(session)
    # beliefs semantic query cannot reach, because they carry no vector.
    unembedded = await count_active_particles_without_embedding(session)
    queue = await _queue_counts(session)

    return QualityReport(
        active_particles=active_particles,
        inconsistency_particles=inconsistency_particles,
        particles_by_status=dict(sorted(status_counts.items())),
        active_without_embedding=unembedded,
        calibration=calibration,
        extractor_direct_fraction=extractor_direct_fraction,
        total_entries=total_entries,
        snapshots_pending=snap_counts.get("PENDING", 0),
        snapshots_in_progress=snap_counts.get("IN_PROGRESS", 0),
        snapshots_complete=snap_counts.get("COMPLETE", 0),
        snapshots_failed=snap_counts.get("FAILED", 0),
        snapshots_held_refused=len(held),
        total_subjects=total_subjects,
        subjects_without_particles=subjects_without_particles,
        structured_claims=int(coverage["annotated"]),
        structured_claims_by_structurizer=dict(coverage["by_structurizer"]),
        llm_spend=llm_spend,
        curation_precision=precision,
        curation_queue=queue,
    )


async def _queue_counts(session: AsyncSession) -> CurationQueueCounts | None:
    """The open cards of the newest stored collection, by kind and reach.

    Read through the queue itself, so the live filters (suppression, the
    on-request kinds, reach) are the ones ``particles curate`` applies. ``None``
    when the store keeps no collection: the queue would then collect live,
    which runs every finder and is far too slow for a report.
    """
    if not get_config().curation.snapshot_enabled or await latest_snapshot(session) is None:
        return None
    # defer: cycle — the curation package imports this module (see above).
    from particles.operations.curation import build_curation_queue

    result = await build_curation_queue(session, limit=1)
    reach = result.reach
    return CurationQueueCounts(
        built_at=result.built_at,
        reach_applied=reach.applied,
        reach_window_days=reach.window_days,
        awake=dict(reach.awake_by_kind),
        dormant=dict(reach.dormant_by_kind),
        on_request=dict(result.on_request),
        session_bound=result.session_bound,
    )
