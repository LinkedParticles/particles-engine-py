# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""``RETRACTED_RESTATEMENT``: an ACTIVE belief near a claim the operator retracted.

When the operator retracts a belief, nothing stops the same claim being
extracted ACTIVE again from another source, or staying ACTIVE in a copy the
operator did not retract. This structural finder reports each ACTIVE,
truth-apt belief whose embedding is at ``lint.retracted_restatement_threshold``
or more from a belief retracted with ``EXPLICIT_RETRACTION``, against its
closest retracted belief that is not withheld (``core/retracted_restatement``
decides each pair). It makes no model call and writes nothing: the finding and
its curation card put the pair in front of the operator, who decides.

**Cost**. One pass: the anchors (at most
``lint.max_retraction_anchors``, the most recently retracted first) against
the ACTIVE vectors from the candidate cache, in blocks of 4,096 rows. Time is
proportional to ACTIVE × anchors, memory to one block plus the anchors.

**Stamps**. Vectors are read under the current embedding
model only; a belief or an anchor under another model is skipped and counted
in the report's :class:`RetractedRestatementCheck`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.retracted_restatement import PairOutcome, decide_pair, names_a_record
from particles.core.schema import (
    LintFinding,
    Particle,
    RetractedRestatementCheck,
    WithheldRestatement,
    is_truth_apt,
)
from particles.extraction.polarity import is_non_asserted
from particles.extraction.scope import is_excluded_document_meta
from particles.store.candidate_cache import load_candidate_matrix
from particles.store.event_store import latest_retractions
from particles.store.particle_store import count_active_other_model, get_retraction_anchors

FINDING_TYPE = "RETRACTED_RESTATEMENT"

#: Rows multiplied against the anchors at once.
_BLOCK = 4096


@dataclass(frozen=True, slots=True)
class _Anchor:
    particle: Particle
    retracted_at: datetime | None
    reason: str | None


def _as_utc(when: datetime) -> datetime:
    return when if when.tzinfo is not None else when.replace(tzinfo=UTC)


def _candidate(p: Particle) -> bool:
    """An ACTIVE belief the finder compares: truth-apt, asserted, not document apparatus."""
    return (
        is_truth_apt(p)
        and not is_excluded_document_meta(p.properties)
        and not is_non_asserted(p.properties)
    )


def restatement_detail(
    p: Particle, anchor_content: str, when: datetime | None, reason: str | None
) -> str:
    """The finding's ``detail``: the retracted claim, when, and which side of it ``p`` is."""
    on = f" on {_as_utc(when).date().isoformat()}" if when is not None else ""
    text = f"Restates a claim the operator retracted{on}: “{anchor_content}”"
    if when is not None:
        after = _as_utc(p.asserted_at) > _as_utc(when)
        text += (
            " (stated after the retraction)"
            if after
            else " (stated before it, and not retracted with it)"
        )
    if reason:
        text += f". Retracted because: {reason}"
    return text


def _gated_hits(
    vectors: np.ndarray[Any, np.dtype[np.floating[Any]]],
    norms: np.ndarray[Any, np.dtype[np.floating[Any]]],
    rows: Sequence[int],
    anchors: np.ndarray[Any, np.dtype[np.floating[Any]]],
    threshold: float,
) -> dict[int, list[tuple[float, int]]]:
    """Each candidate row's anchors at or above ``threshold``, closest first.

    ``anchors`` are unit rows. A row with a zero norm compares with nothing.
    """
    hits: dict[int, list[tuple[float, int]]] = {}
    for start in range(0, len(rows), _BLOCK):
        idx = np.asarray(rows[start : start + _BLOCK], dtype=np.intp)
        block_norms = norms[idx]
        safe = np.where(block_norms > 0, block_norms, 1.0)
        sims = (vectors[idx] @ anchors.T) / safe[:, None]
        sims[block_norms <= 0] = 0.0
        for r, a in zip(*np.nonzero(sims >= threshold), strict=True):
            hits.setdefault(int(idx[r]), []).append((float(sims[r, a]), int(a)))
    for found in hits.values():
        found.sort(key=lambda t: (-t[0], t[1]))
    return hits


async def check_retracted_restatements(
    session: AsyncSession,
) -> tuple[list[LintFinding], RetractedRestatementCheck]:
    """Every ``RETRACTED_RESTATEMENT`` finding, and the report of what the pass did."""
    cfg = get_config().lint
    threshold = cfg.retracted_restatement_threshold
    held = await get_retraction_anchors(session, cfg.max_retraction_anchors)
    check = RetractedRestatementCheck(
        threshold=threshold,
        anchors=len(held.anchors),
        anchors_left_out=held.left_out,
        anchors_other_model=held.other_model,
        anchors_without_vector=held.without_vector,
    )
    if not held.anchors:
        return [], check

    events = await latest_retractions(session, [p.id for p, _, _ in held.anchors])
    anchors: list[_Anchor] = []
    for p, _, retired_at in held.anchors:
        when, reason = events.get(p.id, (retired_at, None))
        anchors.append(_Anchor(particle=p, retracted_at=when, reason=reason))
    if held.left_out:
        dates = [_as_utc(a.retracted_at) for a in anchors if a.retracted_at is not None]
        check.oldest_anchor_retracted_at = min(dates) if dates else None

    check.active_other_model = await count_active_other_model(session)
    matrix = await load_candidate_matrix(session)
    rows = [i for i, p in enumerate(matrix.particles) if _candidate(p)]
    stacked = np.stack([v for _, v, _ in held.anchors]).astype(np.float32)
    anchor_norms = np.linalg.norm(stacked, axis=1)
    unit = (stacked / np.where(anchor_norms > 0, anchor_norms, 1.0)[:, None]).astype(np.float32)
    hits = _gated_hits(matrix.vectors, matrix.norms, rows, unit, threshold)

    findings: list[LintFinding] = []
    withheld: list[WithheldRestatement] = []
    for row, found in hits.items():
        p = matrix.particles[row]
        if names_a_record(p.content):
            sim, a = found[0]
            withheld.append(_withheld(p, anchors[a].particle, sim, "names_a_record"))
            continue
        for sim, a in found:
            anchor = anchors[a]
            decision = decide_pair(p.content, anchor.particle.content)
            if decision.outcome is PairOutcome.WITHHELD_IDENTIFIER_CROSS:
                withheld.append(_withheld(p, anchor.particle, sim, "identifier_cross"))
                continue
            findings.append(_finding(p, anchor, sim, decision.decided_by))
            break

    findings.sort(key=lambda f: (-(f.similarity or 0.0), f.particle_id or ""))
    withheld.sort(key=lambda w: (-w.similarity, w.particle_id, w.retracted_id))
    check.flagged = len(findings)
    check.withheld = withheld
    counts: dict[str, int] = {}
    for w in withheld:
        counts[w.withhold] = counts.get(w.withhold, 0) + 1
    check.withheld_counts = counts
    return findings, check


def _withheld(
    p: Particle,
    anchor: Particle,
    sim: float,
    withhold: Literal["identifier_cross", "names_a_record"],
) -> WithheldRestatement:
    return WithheldRestatement(
        particle_id=p.id,
        particle_content=p.content,
        retracted_id=anchor.id,
        retracted_content=anchor.content,
        similarity=round(sim, 3),
        withhold=withhold,
    )


def _finding(p: Particle, anchor: _Anchor, sim: float, decided_by: str | None) -> LintFinding:
    return LintFinding(
        particle_id=p.id,
        particle_content=p.content,
        finding_type=FINDING_TYPE,
        severity="WARNING",
        detail=restatement_detail(p, anchor.particle.content, anchor.retracted_at, anchor.reason),
        recommended_action=(
            f"`particles particle retract {p.id}` if it is the same claim; "
            "dismiss its curation card if it is not"
        ),
        retracted_id=anchor.particle.id,
        similarity=round(sim, 3),
        decided_by=decided_by,
    )
