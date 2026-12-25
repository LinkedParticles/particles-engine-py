# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Leverage scoring — finite and high-value first.

The score is a weighted sum of four normalized (0–1) signals, all read from data
the store already holds: dependency count (a reverse walk of the provenance DAG),
contestedness, staleness age, and projection-blocking. All four are live —
``projection_blocking`` went live when the manifest hook was wired, and
contributes nothing while no manifest is configured. Weights live in
``curation.leverage_weights`` (config).

The contestedness signal reads the **composed** badge (all three
bases) since, not the inconsistency basis alone; it is supplied by the
caller off the card collection rather than re-queried.

Since the weighted sum is the card's *urgency*, and leverage is
``stakes · (base + urgency)``: stakes is how much the card's beliefs are relied
on, the larger of their use (the reinforcement score) and their
dependents. A conflict between beliefs no session uses is worth little however
contested it is; the same conflict between heavily used beliefs is worth a lot.
Config lives in ``curation.stakes``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Mapping
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import CurationConfig, get_config, resolve_config_relative_path
from particles.core.schema import JudgeVerdictKind
from particles.operations.utility_exposure import exposure_recorders
from particles.store.particle_store import (
    count_active_dependents,
    get_asserted_at,
)
from particles.store.session_exposure_store import exposure_counts_since
from particles.store.utility_store import get_reinforcement_scores

from .cards import CardKind, CurationCard
from .duplicate_groups import all_distinct

log = logging.getLogger(__name__)

# Projection-blocking hook. Inert until a documentation
# projection manifest registers one — default returns 0.0 so the signal ships
# now and goes live when the hook is wired. No forward dependency in this track.
_PROJECTION_HOOK: Callable[[CurationCard], float] | None = None


def register_projection_hook(hook: Callable[[CurationCard], float] | None) -> None:
    """Wire the projection-blocking signal.

    ``hook(card)`` returns a 0–1 score for whether the card blocks a clean
    documentation-projection section. Passing ``None`` clears it (back to inert).
    """
    global _PROJECTION_HOOK
    _PROJECTION_HOOK = hook


def _projection_blocking(card: CurationCard) -> float:
    if _PROJECTION_HOOK is None:
        return 0.0
    return max(0.0, min(1.0, _PROJECTION_HOOK(card)))


def _as_utc(dt: datetime) -> datetime:
    """Treat a tz-naive timestamp (SQLite round-trips DateTime without tz) as UTC."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def stakes_of(
    particle_ids: list[str],
    reinforcement: dict[str, float],
    dependents: dict[str, int],
    cfg: CurationConfig,
    exposure: Mapping[str, int] | None = None,
) -> float:
    """How much a card's beliefs are relied on, in ``[floor, 1]``.

    The max over the card's beliefs of the largest of normalized use,
    normalized dependents and normalized exposure, lifted by
    ``floor``. ``exposure`` maps a belief to the distinct sessions shown or
    served it inside the window; absent, or with exposure switched off, the
    score is unchanged. A card naming no belief takes ``floor``:
    nothing is relied on through it, and it keeps its last place.
    """
    stakes = cfg.stakes
    use_cap = math.log1p(stakes.use_norm_cap)
    seen = exposure or {}
    reliance = max(
        (
            max(
                min(1.0, math.log1p(reinforcement.get(pid, 0.0)) / use_cap),
                _dep_norm(dependents.get(pid, 0), cfg),
                exposure_norm(seen.get(pid, 0), cfg),
            )
            for pid in particle_ids
        ),
        default=0.0,
    )
    return stakes.floor + (1.0 - stakes.floor) * reliance


def exposure_norm(sessions: int, cfg: CurationConfig) -> float:
    """Exposure as reliance, in ``[0, 1]``.

    0 below ``min_exposures``; above it ``ln(1+n) / ln(1+exposure_norm_cap)``,
    capped at 1, the curve use takes.
    """
    exp = cfg.stakes.exposure
    if not exp.enabled or sessions < exp.min_exposures:
        return 0.0
    return min(1.0, math.log1p(sessions) / math.log1p(exp.exposure_norm_cap))


def _dep_norm(count: int, cfg: CurationConfig) -> float:
    """The dependency normalization: ``log1p(n) / log1p(cap)``, capped at 1."""
    cap = math.log1p(cfg.dependency_norm_cap)
    return min(1.0, math.log1p(count) / cap) if cap > 0 else 0.0


def contested_ids_from(cards: list[CurationCard]) -> set[str]:
    """The beliefs the composed badge fired on, read off the card list.

    A belief badged on an observer-signal basis has a ``CONTESTED`` card,
    and a belief in an open conflict is a member of that
    record's ``INCONSISTENCY`` card, so the finder's verdict is
    already in the collection and needs no second query. Derive this
    from the **unfiltered** collection: the signal applies to cards of every
    kind, so narrowing by ``--kind`` or dropping snoozed cards first would
    silently strip the boost from a stale/duplicate card on a contested belief.
    """
    kinds = (CardKind.CONTESTED, CardKind.INCONSISTENCY)
    return {pid for c in cards if c.kind in kinds for pid in c.particle_ids}


async def score_cards(
    session: AsyncSession,
    cards: list[CurationCard],
    *,
    contested_ids: set[str] | None = None,
) -> None:
    """Fill each card's ``leverage`` in place.

    Loads the signals once for the whole batch (one dependents aggregation, one
    ACTIVE-particle scan for ages, one utility-event read for use) then scores
    each card from those — the cost shape (batch-load + in-process
    math), acceptable at memory-store scale (is the scaling lever).

    ``contested_ids`` is the composed-badge set: the signal
    widened from "referenced by an open INCONSISTENCY" to all three of the
    bases, so "contested" means one thing inside this module rather than two.
    Callers holding the full collection pass :func:`contested_ids_from`, which
    makes the signal free — before this was a second
    ``get_inconsistency_backrefs`` scan on top of the one the finder already
    ran. ``None`` falls back to deriving it from ``cards`` (correct whenever
    ``cards`` is the unfiltered collection).
    """
    cfg = get_config().curation
    w = cfg.leverage_weights

    # wire the projection-blocking signal from the configured
    # manifests before scoring (shipped the hook seam inert for
    # exactly this). A belief that feeds a projected doc gets projection-blocking
    # leverage — closing the projection <-> curation loop.
    #
    # Wired here rather than by the caller since: scoring now happens on
    # two paths (a live build and a persisted collection), and a hook registered
    # on only one of them silently drops the signal from the other — which is
    # exactly the regression the move fixes.
    await register_projection_manifests(session, cfg)

    all_ids = {pid for c in cards for pid in _scored_ids(c)}
    dependents = await count_active_dependents(session, all_ids)
    contested = contested_ids_from(cards) if contested_ids is None else contested_ids
    # Two columns for the scored ids, never every ACTIVE claim as a model:
    # that load held 1.5 GB on a 113,000-claim store, twice a census night.
    asserted_at = await get_asserted_at(session, all_ids, active_only=True)
    # A conflict card's members may be demoted; its signals take
    # the max over every member, so their ages are read too. Their use and
    # dependents need no extra read: ``all_ids`` already covers them.
    # A demotion card's retired claim is never ACTIVE either.
    conflict_ids = {
        pid
        for c in cards
        if c.kind in (CardKind.INCONSISTENCY, CardKind.DEMOTION)
        for pid in c.particle_ids
    }
    retired = sorted(conflict_ids - asserted_at.keys())
    if retired:
        asserted_at.update(await get_asserted_at(session, retired))
    # use is read under the local store's base utility rule. The
    # queue is the store owner's own work list, so no adopted lens overlays it.
    reinforcement = (
        await get_reinforcement_scores(
            session, sorted(all_ids), get_config().utility.default.half_life_uses_days
        )
        if cfg.stakes.enabled
        else {}
    )
    # exposure is read once for the card set, beside use, from the
    # trusted session-start rows and the served-belief index.
    exposure = (
        await exposure_sessions(session, all_ids, cfg)
        if cfg.stakes.enabled and cfg.stakes.exposure.enabled
        else {}
    )

    now = datetime.now(UTC)
    for card in cards:
        ids = _scored_ids(card)
        dep = max((dependents.get(pid, 0) for pid in ids), default=0)
        dep_norm = _dep_norm(dep, cfg)

        is_contested = 1.0 if any(pid in contested for pid in ids) else 0.0

        ages = [
            (now - _as_utc(asserted_at[pid])).total_seconds() / 86400.0
            for pid in ids
            if pid in asserted_at
        ]
        age_days = max(ages) if ages else 0.0
        age_norm = min(1.0, max(0.0, age_days) / cfg.staleness_norm_days)

        score = (
            w.dependency_count * dep_norm
            + w.contestedness * is_contested
            + w.staleness_age * age_norm
            + w.projection_blocking * _projection_blocking(card)
        )
        base = cfg.stakes.base
        if card.kind is CardKind.STRANDED_REGION and card.region is not None:
            # a stitch card's base reads its region's size, a
            # fact about its own beliefs, normalised as dependents are.
            base += _dep_norm(card.region.beliefs, cfg)
        # the sum above is the card's urgency; scale it, plus a base,
        # by how much the card's beliefs are relied on.
        # A conflict card whose members are all demoted is no exception: their
        # utility events and dependents stay readable, so it takes the
        # reliance they recorded.
        if cfg.stakes.enabled:
            stakes = stakes_of(ids, reinforcement, dependents, cfg, exposure)
            score = stakes * (base + score)

        # demote a DUPLICATE_PAIR card the LLM judge cleared as DISTINCT
        # (not the same claim) so it sinks toward the bottom — informed by the
        # model's read, not raw cosine. PARAPHRASE / UNSURE / absent verdicts keep
        # the score unchanged. Demote, don't hide: recall is preserved against a
        # wrong LLM clear (hard-suppression is deferred).
        if (
            card.kind is CardKind.DUPLICATE_PAIR
            and card.verdict is not None
            and card.verdict.verdict is JudgeVerdictKind.DISTINCT
        ) or (card.kind is CardKind.DUPLICATE_GROUP and all_distinct(card)):
            # a group sinks only when every one of its pairs is cleared.
            score *= cfg.duplicate_distinct_demotion

        card.leverage = round(score, 6)
        # the reach rule reads this beside the two live reads.
        card.built_on = dep > 0


async def exposure_sessions(
    session: AsyncSession, particle_ids: Collection[str], cfg: CurationConfig
) -> dict[str, int]:
    """Distinct exposing sessions per belief inside the reach window."""
    cutoff = datetime.now(UTC) - timedelta(days=cfg.reach.window_days)
    found = await exposure_counts_since(
        session, cutoff, recorders=exposure_recorders(), particle_ids=particle_ids
    )
    return {pid: e.sessions for pid, e in found.items()}


def _scored_ids(card: CurationCard) -> list[str]:
    """The beliefs a card's leverage reads.

    A ``retracted_restatement`` card is ranked as a single-belief card, by
    its ACTIVE copy: the retracted claim it restates is the
    evidence, not the belief at stake.
    """
    if card.kind is CardKind.RETRACTED_RESTATEMENT:
        return card.particle_ids[:1]
    return card.particle_ids


async def register_projection_manifests(session: AsyncSession, cfg: CurationConfig) -> None:
    """Wire the projection-blocking leverage signal from the config.

    Loads each manifest in ``curation.projection_manifests``, unions the ACTIVE
    particle ids its derived sections currently select, and registers a hook that
    scores a card 1.0 when its belief feeds a projected doc. With no manifests
    configured the hook is cleared (the inert default), so the
    projection-blocking weight contributes nothing — a store that does not project
    docs behaves exactly as before.
    """
    if not cfg.projection_manifests:
        register_projection_hook(None)
        return

    # Deferred import: projection pulls the article-synthesis stack; load it only
    # when manifests are actually configured (AGENTS.md deferred-import case 2).
    from particles.operations.projection import load_manifest, required_particle_ids

    required: set[str] = set()
    for raw_path in cfg.projection_manifests:
        path = resolve_config_relative_path(raw_path)
        if not path.exists():
            log.warning("curation: projection manifest %s not found; skipping", path)
            continue
        try:
            manifest = load_manifest(path, max_bytes=get_config().graph.manifest_max_bytes)
            required |= await required_particle_ids(session, manifest)
        except Exception as exc:  # noqa: BLE001 — a bad manifest must not break curation
            log.warning("curation: could not load projection manifest %s: %s", path, exc)

    if not required:
        register_projection_hook(None)
        return

    def hook(card: CurationCard) -> float:
        return 1.0 if any(pid in required for pid in card.particle_ids) else 0.0

    register_projection_hook(hook)
