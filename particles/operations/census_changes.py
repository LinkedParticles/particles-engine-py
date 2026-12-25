# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Census changes: a pair the second reading rejected, put to the update question.

The census probe flags a pair and its second reading rejects it, often
because one claim records a value the other replaced: a change, which the
second reading reads as no contradiction by design. This pass puts
those pairs to the update ladder, earlier claim first, each with
its passage. A change, or a fixed slot given two values, that one reader sees
both sides of is handed to pass 3b as a pair to disclose, marked as a change
(``ConfirmedPair.basis``), and the owner rules on it from an INCONSISTENCY
card. Nothing on this route retires a claim.

Gather (the candidates, their dates and scopes), decide (the pure
:func:`~particles.core.contradiction_disclosure.route_census_change`), and
ask the ladder in between; the only write is the update ledger row every
route keeps.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.contradiction_disclosure import (
    BASIS_UPDATE,
    ChangeRoute,
    ConfirmedPair,
    route_census_change,
)
from particles.core.duplicate_key import content_hash
from particles.core.observer_scope import PairPrecondition, share_an_observer
from particles.core.probe_verdict import ProbeKind, VerdictKey, verdict_key
from particles.core.schema import CorpusEntry, Particle
from particles.core.status import Status
from particles.ingest.observer_gate import ObserverGate
from particles.ingest.pipeline import update_prompt_hash
from particles.ingest.second_reading import second_reading_prompt_hash
from particles.ingest.update_supersession import SourceInterval, latest_source_interval
from particles.llm.breaker import llm_circuit_open
from particles.operations.candidate_pairs import source_entry_ids
from particles.operations.probe_ledger import recall
from particles.operations.reconcile import _pair_update_order, _store_mode, ask_update_slot
from particles.store.candidate_cache import load_active_candidates
from particles.store.particle_store import get_particles_by_ids
from particles.store.probe_verdict_store import keys_newest_answered

log = logging.getLogger(__name__)

__all__ = ["CensusChangeReport", "CensusChanges", "order_by_observation", "put_census_changes"]


class CensusChangeReport(BaseModel):
    """What the pass did, for the census block of ``CONSOLIDATION_RUN``."""

    #: The pass ran (``audit.census_changes_to_update`` on and the census verified).
    enabled: bool = False
    #: Census changes put to the update question this run.
    census_changes: int = 0
    #: Of the disclosed, the pairs rung 2.5's gates would have admitted.
    census_changes_admitted: int = 0
    #: Handed to pass 3b to disclose (it mints or holds them waiting).
    census_changes_disclosed: int = 0
    #: Asked and kept: a different slot, an abstention, or not in view together.
    census_changes_kept: int = 0
    #: Not asked: the two claims' observations overlap, so neither is earlier.
    change_unordered: int = 0
    #: Not asked: both claims come from one source, which pass 3b never discloses.
    change_same_source: int = 0
    #: Recorded rejections still to ask, past this run's cap.
    census_changes_backlog: int = 0
    #: Answers by update verdict (``changes``, ``fixed``, ``different``, ``abstain``).
    verdicts: dict[str, int] = Field(default_factory=dict)


@dataclass
class CensusChanges:
    """The pairs to disclose, in the order they were asked, and the report."""

    pairs: list[ConfirmedPair]
    report: CensusChangeReport


def order_by_observation(
    a: Particle, a_at: SourceInterval | None, b: Particle, b_at: SourceInterval | None
) -> tuple[Particle, Particle] | None:
    """The pair as ``(earlier, later)``, or ``None`` when neither is strictly earlier.

    one claim is earlier only when its observation ends before
    the other's begins; an overlap, or a claim with no dated source, fixes no
    order (pure).
    """
    if a_at is None or b_at is None:
        return None
    if a_at.ends < b_at.begins:
        return a, b
    if b_at.ends < a_at.begins:
        return b, a
    return None


async def _backlog(session: AsyncSession) -> list[tuple[Particle, Particle]]:
    """The recorded rejections whose claims are both ACTIVE, newest first."""
    keys = await keys_newest_answered(
        session, ProbeKind.SECOND_READING, second_reading_prompt_hash(), False
    )
    if not keys:
        return []
    by_hash: dict[str, Particle] = {}
    for p, _ in await load_active_candidates(session):
        by_hash.setdefault(content_hash(p.content), p)
    out: list[tuple[Particle, Particle]] = []
    for (hash_a, hash_b), _ in keys:
        a, b = by_hash.get(hash_a), by_hash.get(hash_b)
        if a is not None and b is not None and a.id != b.id:
            out.append((a, b))
    return out


def _slot_key(earlier: Particle, later: Particle) -> VerdictKey:
    return verdict_key(ProbeKind.UPDATE_SLOT, earlier.content, later.content)


async def put_census_changes(
    session: AsyncSession, rejected: Sequence[tuple[Particle, Particle]]
) -> CensusChanges:
    """Ask the update question of tonight's census changes, then the backlog.

    ``rejected`` is tonight's second-reading rejections in probe order. Each
    pair is asked at most once per pair of prompts: a pair the update ledger
    already answered under the current update prompt is passed over. At most
    ``audit.max_census_change_readings`` pairs are asked; the rest of the
    backlog is counted. Returns the pairs to disclose and the report.
    """
    cfg = get_config().audit
    report = CensusChangeReport(enabled=cfg.census_changes_to_update)
    if not cfg.census_changes_to_update:
        return CensusChanges([], report)

    # Gather: tonight's rejections first, then the ledger's, each pair once.
    seen: set[frozenset[str]] = set()
    pairs: list[tuple[Particle, Particle]] = []
    for a, b in [*rejected, *await _backlog(session)]:
        ids = frozenset((a.id, b.id))
        if ids not in seen:
            seen.add(ids)
            pairs.append((a, b))
    if not pairs:
        return CensusChanges([], report)
    current = await get_particles_by_ids(session, sorted({p.id for pair in pairs for p in pair}))
    entries: dict[str, CorpusEntry | None] = {}
    ordered: list[tuple[Particle, Particle]] = []
    for first, second in pairs:
        now_a, now_b = current.get(first.id), current.get(second.id)
        if now_a is None or now_b is None:
            continue
        a, b = now_a, now_b
        if a.status is not Status.ACTIVE or b.status is not Status.ACTIVE:
            continue
        if not source_entry_ids(a).isdisjoint(source_entry_ids(b)):
            # Pass 3b never discloses a pair from one source;
            # asking would only pay for an answer nothing reads.
            report.change_same_source += 1
            continue
        found = order_by_observation(
            a,
            await latest_source_interval(session, a, entries),
            b,
            await latest_source_interval(session, b, entries),
        )
        if found is None:
            report.change_unordered += 1
            continue
        ordered.append(found)
    answered = await recall(
        session, ProbeKind.UPDATE_SLOT, update_prompt_hash(), [_slot_key(*pair) for pair in ordered]
    )
    # One question per pair of texts: two copies of a claim with the same
    # wording are one question, asked and disclosed once.
    todo: list[tuple[Particle, Particle]] = []
    asked_keys: set[VerdictKey] = set()
    for pair in ordered:
        slot = _slot_key(*pair)
        if slot not in answered and slot not in asked_keys:
            asked_keys.add(slot)
            todo.append(pair)
    asking, report.census_changes_backlog = (
        todo[: cfg.max_census_change_readings],
        max(0, len(todo) - cfg.max_census_change_readings),
    )

    gate = await ObserverGate.open(session)
    require_attribution = _store_mode(session) != "single"
    out: list[ConfirmedPair] = []
    for earlier, later in asking:
        if llm_circuit_open():
            # Every remaining reading would fail without a call; they stay in
            # the backlog for a later night.
            report.census_changes_backlog += len(asking) - report.census_changes
            break
        # Ask: the ladder reads the two claims and their passages alone; the
        # census verdict is not passed in.
        reading = await ask_update_slot(session, earlier, later)
        report.census_changes += 1
        verdict = reading.verdict
        name = verdict.value if verdict is not None else "abstain"
        report.verdicts[name] = report.verdicts.get(name, 0) + 1
        in_view = not gate.engaged or share_an_observer(
            await gate.scope_of(session, earlier), await gate.scope_of(session, later)
        )
        if route_census_change(verdict, in_view) is ChangeRoute.KEEP:
            report.census_changes_kept += 1
            continue
        # Rung 2.5's gates are read only to mark the card.
        order = await _pair_update_order(
            session, entries, later, earlier, require_attribution=require_attribution
        )
        admitted = False
        if order is not None:
            newer, older = (later, earlier) if order > 0 else (earlier, later)
            admitted = not gate.engaged or (
                await gate.verdict(session, await gate.scope_of(session, newer), older)
                is PairPrecondition.RECONCILE
            )
        report.census_changes_disclosed += 1
        report.census_changes_admitted += admitted
        out.append(
            ConfirmedPair(
                a=earlier.id,
                b=later.id,
                same_source=False,
                reason=f"the update question read a {name} slot ({reading.decided_by})",
                basis=BASIS_UPDATE,
                decided_by=str(reading.decided_by) if reading.decided_by is not None else None,
                admitted=admitted,
            )
        )
    if report.census_changes:
        log.info(
            "census changes: asked %d, %d to disclose (%d admitted), %d kept, %d unordered, "
            "%d in the backlog",
            report.census_changes,
            report.census_changes_disclosed,
            report.census_changes_admitted,
            report.census_changes_kept,
            report.change_unordered,
            report.census_changes_backlog,
        )
    return CensusChanges(out, report)
