# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Semantic ranking, effective-confidence math, and co-evidential collapse.

Helpers used by ``main.query``:

  - ``_embed`` — encode the question to a single embedding vector (or ``None``
    when no embedding model is loaded; the caller falls back to confidence
    ranking).
  - ``_collapse_co_evidential_top_k`` — within the top-k retrieval result,
    group CO_EVIDENTIAL particles (§6.10), keep only the
    highest-scored representative per cluster, and replace its
    effective_confidence with the noisy-OR merge (§6.9).
  - ``_first_source_key`` — corpus_entry_id of a particle's first SOURCE
    provenance ref; used as the ``source_independence`` key for noisy-OR.

The combined-score weighting (``config.query.similarity_weight`` × cosine_sim
+ ``config.query.confidence_weight`` × effective_confidence) and the
truncation-warning heuristic live inline in ``main.query`` because they only
fire once per request.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.schema import Particle
from particles.core.scoring.source_key import co_evidential_source_key, merge_group_confidence

log = logging.getLogger(__name__)

#: The disclosure for a query that ran with no embedding model.
#:
#: Without a query vector ``main._gather_scored`` aliases similarity to
#: effective confidence, so the top-k is the store's most-confident beliefs
#: rather than the ones about the question — and ``_relevance_note`` returns
#: ``None``, which switches off the very floor that exists to catch
#: "the nearest belief is not about this question". Both halves are named here
#: because the second is the reason the first cannot be caught downstream.
RANKING_DEGRADED_NO_ENCODER = (
    "Semantic ranking unavailable: no embedding model could be loaded. These "
    "beliefs are the store's most confident ones, NOT necessarily ones about "
    "your question, and the relevance floor that would normally refuse an "
    "off-topic answer is inactive. Install the embedding model "
    "(sentence-transformers) and re-run to get a real answer."
)


def _embed(text: str) -> np.ndarray[Any, np.dtype[np.float32]] | None:
    """Encode the question, or ``None`` when no encoder is available.

    ``None`` is not a neutral outcome — see :data:`RANKING_DEGRADED_NO_ENCODER`
    for what the caller silently becomes without it — so it is logged at
    WARNING rather than left to the one-time load-failure line in
    ``particles.embeddings``, which a long-running process emits once and never
    repeats.
    """
    from particles.embeddings import get_embedding_model

    model = get_embedding_model()
    if model is None:
        log.warning(
            "Query ran without an embedding model: ranking falls back to effective "
            "confidence and the relevance floor is inactive."
        )
        return None
    result = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    arr: np.ndarray[Any, np.dtype[np.float32]] = result[0]
    return arr


async def _collapse_co_evidential_top_k(
    session: AsyncSession,
    top: list[tuple[Particle, float, float]],
) -> list[tuple[Particle, float, float]]:
    """Collapse CO_EVIDENTIAL groups within the top-k retrieval result.

    Within each CO_EVIDENTIAL cluster, the highest-scored particle (first in
    rank order, since ``top`` arrives sorted) is the representative. Other
    members of the cluster are dropped from the rendered result. The
    representative's effective_confidence is replaced with the noisy-OR
    merge (§6.9) over the top-k cluster members, using the corpus_entry_id
    of the first SOURCE provenance ref as the source_independence key so
    multiple particles from the same corpus entry are discounted. The merge
    runs within each part of the cluster that a link no model verdict made
    holds together, and the highest part is shown, so a judge-made link adds
    no corroboration, and one agent's beliefs count as one
    witness (:func:`merge_group_confidence`).

    Particles with no co-evidential links pass through unchanged.

    Implementation note: only top-k members of a cluster participate in the
    merge. A full-group merge (including members outside top-k) is the
    wiki exporter's job where the cost of loading non-retrieved
    particles is amortised across a per-Subject article render.
    """
    from particles.config import get_config
    from particles.store.relation_store import get_co_evidential_parts

    if not top:
        return top

    # gate collapse on effective_equivalence >= threshold (default 0.0
    # reproduces pre-0106 behaviour). Read at call time per the config rule.
    min_equivalence = get_config().query.equivalence_threshold

    top_id_to_index = {p.id: i for i, (p, _, _) in enumerate(top)}
    cluster_for: dict[str, frozenset[str]] = {}
    clusters_seen: set[frozenset[str]] = set()
    collapsed: list[tuple[Particle, float, float]] = []

    for particle, sim, eff_conf in top:
        if particle.id in cluster_for:
            # This particle is already represented by an earlier cluster's representative.
            continue

        # Compute the CO_EVIDENTIAL closure for this particle and intersect with top-k.
        parts = await get_co_evidential_parts(session, particle.id, min_confidence=min_equivalence)
        full_group = set().union(*parts)
        in_top_k = frozenset(full_group & set(top_id_to_index))

        if len(in_top_k) <= 1:
            # No collapse needed — either singleton group or only this particle is in top-k.
            collapsed.append((particle, sim, eff_conf))
            for pid in in_top_k:
                cluster_for[pid] = in_top_k
            continue

        # Multiple top-k members: this particle (the highest-ranked, since we iterate
        # top in sort order) is the representative. Mark all members as represented.
        for pid in in_top_k:
            cluster_for[pid] = in_top_k

        if in_top_k in clusters_seen:
            continue
        clusters_seen.add(in_top_k)

        # Build noisy-OR merge inputs from every top-k member of the cluster,
        # iterating in rank order (frozenset iteration order varies across
        # processes; the merge itself is order-independent — see
        # merge_co_evidential_confidence — but a deterministic input keeps the
        # whole path reproducible).
        # merge within each part a non-verdict link holds
        # together, and show the highest part; a group no model verdict
        # joined is one part and merges as before.
        part_entries: list[list[tuple[Particle, float, str]]] = []
        for part in parts:
            entries: list[tuple[Particle, float, str]] = []
            for pid in sorted(part & in_top_k, key=lambda i: top_id_to_index[i]):
                member_p, _member_sim, member_ec = top[top_id_to_index[pid]]
                entries.append((member_p, member_ec, _first_source_key(member_p)))
            part_entries.append(entries)

        merged_conf = merge_group_confidence(part_entries)
        collapsed.append((particle, sim, merged_conf))

    return collapsed


def _first_source_key(p: Particle) -> str:
    """The co-evidential merge's source key.

    Kept under this name for its importers; the key itself is
    :func:`~particles.core.scoring.source_key.co_evidential_source_key`: a told
    claim's teller, else the first SOURCE ref's corpus entry, else the id, so
    multiple particles from one source are discounted by 1/k.
    """
    return co_evidential_source_key(p)
