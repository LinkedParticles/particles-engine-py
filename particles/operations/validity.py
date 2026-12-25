# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The world-time record on a claim: the prose default and the operator verdict.

Three writers keep ``valid_from`` and ``valid_kind``: extraction (at insert,
basis ``stated``), the deterministic prose-date pass here
(:func:`regenerate_validity`, the ``particles validity`` verb; bases
``prose``, ``as-of``, ``coarse``) and the operator verdict here
(:func:`date_particle`, ``particles particle date``; basis ``operator``). The
last two share one writer, ``set_validity_record``, which never overwrites a
``stated`` or ``operator`` value from the regeneration pass.

The pass is the pattern without the model: it reads the absolute
dates the prose rules already wrote into claim text, so it
costs nothing and runs in one sitting. What makes a prose default stale is
the cue rule, never the prose, so each value carries the rule digest and the
pass regenerates a row whose digest differs from the current one.

Nothing here reaches reconciliation, ranking or confidence: the record is
read-time material for the window route.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import Snapshot, ValidKind
from particles.core.status import Status
from particles.core.validity import (
    REGENERABLE_BASES,
    VALID_FROM_BASIS_KEY,
    VALID_FROM_CONFIDENCE_KEY,
    VALID_FROM_CUE_KEY,
    ProseAnchor,
    ProseSkip,
    ValidFromBasis,
    anchor_from_prose,
    prose_rule_digest,
)
from particles.corpus.harvest_marks import harness_session_source, is_owner_harvest
from particles.corpus.store import get_entry, list_entry_tag_rows, set_snapshots_published_at
from particles.db import write_transaction
from particles.store.event_store import EventRefKind, OperatorEventType, record_event
from particles.store.particle_store import (
    ValidityRecordRow,
    get_particles_for_entry,
    get_validity_records,
    set_validity_record,
)

log = logging.getLogger(__name__)

#: The bases the regeneration pass leaves alone.
PRESERVED_BASES: tuple[str, ...] = (
    ValidFromBasis.STATED.value,
    ValidFromBasis.SESSION.value,
    ValidFromBasis.OPERATOR.value,
)


@dataclass
class ValidityCensus:
    """How the store's ACTIVE claims stand on the world-time axis."""

    total: int = 0
    dated: int = 0
    by_basis: dict[str, int] = field(default_factory=dict)
    by_kind: dict[str, int] = field(default_factory=dict)
    stale: int = 0
    """Prose defaults whose rule digest is not the current one."""
    rule: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "total": self.total,
            "dated": self.dated,
            "undated": self.total - self.dated,
            "coverage": round(self.dated / self.total, 4) if self.total else 0.0,
            "by_basis": dict(sorted(self.by_basis.items())),
            "by_kind": dict(sorted(self.by_kind.items())),
            "stale": self.stale,
            "rule": self.rule,
        }


def _census(rows: list[ValidityRecordRow], rule: str) -> ValidityCensus:
    by_basis: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    census = ValidityCensus(total=len(rows), rule=rule)
    for row in rows:
        if row.valid_from is None:
            continue
        census.dated += 1
        by_basis[row.basis or "unrecorded"] += 1
        by_kind[row.valid_kind or "unkinded"] += 1
        if row.basis in REGENERABLE_BASES and row.rule != rule:
            census.stale += 1
    census.by_basis = dict(by_basis)
    census.by_kind = dict(by_kind)
    return census


def _in_scope(row: ValidityRecordRow, rule: str) -> bool:
    """Undated, or a prose default from another rule."""
    if row.valid_from is None:
        return row.basis not in PRESERVED_BASES
    return row.basis in REGENERABLE_BASES and row.rule != rule


@dataclass
class RegenerateSummary:
    """What one regeneration run did, or (dry run) would do."""

    dry_run: bool
    scope: int = 0
    set: int = 0
    cleared: int = 0
    """Stale prose defaults whose prose now yields no anchor."""
    skipped: dict[str, int] = field(default_factory=dict)
    by_basis: dict[str, int] = field(default_factory=dict)
    by_kind: dict[str, int] = field(default_factory=dict)
    failed: int = 0
    failed_ids: list[str] = field(default_factory=list)
    rule: str = ""
    census: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        """A JSON-ready form for the verb's report."""
        return {
            "dry_run": self.dry_run,
            "scope": self.scope,
            "set": self.set,
            "cleared": self.cleared,
            "skipped": dict(sorted(self.skipped.items())),
            "by_basis": dict(sorted(self.by_basis.items())),
            "by_kind": dict(sorted(self.by_kind.items())),
            "failed": self.failed,
            "failed_ids": list(self.failed_ids),
            "rule": self.rule,
            "census": self.census,
        }


async def _apply_anchor(
    session: AsyncSession,
    row: ValidityRecordRow,
    anchor: ProseAnchor | ProseSkip,
    rule: str,
    summary: RegenerateSummary,
    skipped: Counter[str],
    by_basis: Counter[str],
    by_kind: Counter[str],
) -> None:
    """Write one claim's prose default, or clear a stale one, and count it."""
    try:
        if isinstance(anchor, ProseAnchor):
            if anchor.valid_kind is ValidKind.EVENT and row.valid_until is not None:
                # A moment has one end: an EVENT cue on a claim that carries a
                # boundary reads as the span's start.
                kind = ValidKind.STATE
            else:
                kind = anchor.valid_kind
            written = await set_validity_record(
                session,
                row.particle_id,
                valid_from=anchor.valid_from,
                valid_kind=kind,
                basis=anchor.basis.value,
                cue=anchor.cue,
                granularity=anchor.granularity,
                rule=rule,
                preserve=PRESERVED_BASES,
            )
            if written:
                summary.set += 1
                by_basis[anchor.basis.value] += 1
                by_kind[kind.value] += 1
            else:
                skipped["preserved"] += 1
        elif row.valid_from is not None:
            # A stale default whose prose no longer anchors: cleared, so the
            # claim reads as undated rather than as placed by a rule that no
            # longer exists.
            written = await set_validity_record(
                session,
                row.particle_id,
                valid_from=None,
                valid_kind=None,
                basis="",
                preserve=PRESERVED_BASES,
            )
            if written:
                summary.cleared += 1
            else:
                skipped["preserved"] += 1
        else:
            skipped[anchor.reason] += 1
    except ValueError as exc:
        summary.failed += 1
        summary.failed_ids.append(row.particle_id)
        log.warning("validity: %s", exc)


async def regenerate_validity(
    session: AsyncSession,
    *,
    limit: int | None = None,
    dry_run: bool = False,
    progress: Callable[[str], None] | None = None,
) -> RegenerateSummary:
    """Set the prose default on every ACTIVE claim in scope.

    Scope is every ACTIVE claim with no ``valid_from`` whose basis is not
    ``stated`` or ``operator``, plus every prose default stamped with a rule
    digest other than the current one. Each is read with
    :func:`anchor_from_prose`; an anchor is written through
    ``set_validity_record`` (which re-reads the row and preserves a stated or
    operator value recorded since), a skip is counted by reason, and a stale
    default whose prose no longer yields an anchor is cleared. Commits every
    ``validity_backfill.commit_interval`` rows, each chunk in its own write
    transaction under the writer lock, so an interrupt costs
    seconds and the caller's session need not hold the lock. A dry run
    reports the scope and the census and writes nothing.
    """
    rule = prose_rule_digest()
    rows = await get_validity_records(session)
    summary = RegenerateSummary(dry_run=dry_run, rule=rule)
    scope = [row for row in rows if _in_scope(row, rule)]
    summary.scope = len(scope)
    skipped: Counter[str] = Counter()
    by_basis: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    if dry_run:
        for row in scope:
            anchor = anchor_from_prose(row.content)
            if isinstance(anchor, ProseAnchor):
                summary.set += 1
                by_basis[anchor.basis.value] += 1
                by_kind[anchor.valid_kind.value] += 1
            else:
                skipped[anchor.reason] += 1
        summary.skipped, summary.by_basis, summary.by_kind = (
            dict(skipped),
            dict(by_basis),
            dict(by_kind),
        )
        summary.census = _census(rows, rule).as_dict()
        return summary

    interval = get_config().validity_backfill.commit_interval
    cap = len(scope) if not limit else min(limit, len(scope))
    pending: list[tuple[ValidityRecordRow, ProseAnchor | ProseSkip]] = []

    async def _flush() -> None:
        # One write transaction per chunk, under the writer lock: a
        # concurrent writer waits for at most one chunk, and an interrupt
        # loses one.
        async with write_transaction(session):
            for row, anchor in pending:
                await _apply_anchor(session, row, anchor, rule, summary, skipped, by_basis, by_kind)
        pending.clear()

    for done, row in enumerate(scope[:cap], start=1):
        # Decided outside the lock: the cue rules are pure. An undated claim
        # whose prose names no anchor writes nothing, so it takes no lock.
        anchor = anchor_from_prose(row.content)
        if isinstance(anchor, ProseSkip) and row.valid_from is None:
            skipped[anchor.reason] += 1
        else:
            pending.append((row, anchor))
            if len(pending) >= interval:
                await _flush()
        if progress is not None:
            progress(f"{done}/{cap} {row.particle_id[:8]}")
    if pending:
        await _flush()
    summary.skipped, summary.by_basis, summary.by_kind = (
        dict(skipped),
        dict(by_basis),
        dict(by_kind),
    )
    summary.census = _census(await get_validity_records(session), rule).as_dict()
    return summary


@dataclass(frozen=True)
class DateResult:
    particle_id: str
    valid_from: datetime | None
    valid_kind: ValidKind | None


#: Event actor for the CLI operator verdict.
DATE_ACTOR = "cli:particle-date"


async def date_particle(
    session: AsyncSession,
    particle_id: str,
    *,
    valid_from: datetime | None,
    valid_kind: ValidKind | None,
    reason: str,
    actor: str = DATE_ACTOR,
) -> DateResult:
    """Set one claim's world-time record by operator verdict.

    Basis ``operator``, which ``particles validity`` never overwrites. A
    ``None`` start clears the record. Records a ``PARTICLE_DATED`` event with
    the reason and the values. Flushes; the caller commits.
    """
    await set_validity_record(
        session,
        particle_id,
        valid_from=valid_from,
        valid_kind=valid_kind,
        basis=ValidFromBasis.OPERATOR.value if valid_from is not None else "",
    )
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.PARTICLE_DATED,
        reason=reason,
        refs=[(EventRefKind.PARTICLE, particle_id)],
        payload={
            "valid_from": valid_from.isoformat() if valid_from else None,
            "valid_kind": valid_kind.value if valid_kind else None,
        },
    )
    return DateResult(particle_id=particle_id, valid_from=valid_from, valid_kind=valid_kind)


# ---------------------------------------------------------------------------
# Session redating: the reference date a harvest should have carried
# ---------------------------------------------------------------------------

#: ``(entry_id, uri_r, tags) -> the session's start, or None``. The harness
#: adapter supplies it (``_claude_code.session_started_at``): how a session URI
#: maps to a transcript on disk is its convention, never the Engine's.
SessionStartResolver = Callable[[str, str | None, list[str]], datetime | None]

#: ``(entry_id, uri_r, tags) -> the UTC days the session's turns fall on``, the
#: first day first; empty when the transcript is gone. The harness
#: adapter supplies it (``_claude_code.session_turn_days``).
SessionDaysResolver = Callable[[str, str | None, list[str]], Sequence[date]]

#: Event actor for the CLI repair verb.
REDATE_ACTOR = "cli:memory-redate"


@dataclass(frozen=True)
class MultiDaySession:
    """A harvested session whose turns fall on more than one day."""

    entry_id: str
    days: int
    """The distinct days its turns fall on."""
    span_days: int
    """Days from its first turn's day to its last's."""
    first_day_claims: int
    """Its ``session`` claims on the first day: an upper bound on the misdated ones."""


@dataclass
class RedateReport:
    """What :func:`redate_sessions` examined and changed."""

    dry_run: bool
    examined: int = 0
    resolved: int = 0
    unresolved: list[str] = field(default_factory=list)
    snapshots_dated: int = 0
    claims_examined: int = 0
    claims_redated: int = 0
    claims_unchanged: int = 0
    claims_failed: list[str] = field(default_factory=list)
    multi_day: list[MultiDaySession] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "dry_run": self.dry_run,
            "examined": self.examined,
            "resolved": self.resolved,
            "unresolved": len(self.unresolved),
            "snapshots_dated": self.snapshots_dated,
            "claims_examined": self.claims_examined,
            "claims_redated": self.claims_redated,
            "claims_unchanged": self.claims_unchanged,
            "claims_failed": len(self.claims_failed),
            "multi_day_sessions": len(self.multi_day),
        }


def session_anchor(started_at: datetime) -> datetime:
    """The ``valid_from`` a ``session`` anchor carries: the session's day, at midnight UTC.

    The extractor resolves the reference date to a calendar date before the
    model sees it (``anchor.date().isoformat()``), so a repaired value must be
    the same day boundary, or a repaired claim and a freshly extracted one
    from the same session would differ by the hour.
    """
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=UTC)
    return datetime.combine(started_at.astimezone(UTC).date(), time.min, tzinfo=UTC)


def _no_later_than_capture(started: datetime, snapshots: Sequence[Snapshot]) -> datetime:
    """``started``, or the entry's first capture when that is earlier (R30)."""
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    for snap in snapshots:
        captured = snap.captured_at
        if captured.tzinfo is None:
            captured = captured.replace(tzinfo=UTC)
        started = min(started, captured)
    return started


async def redate_sessions(
    session: AsyncSession,
    *,
    started_at_for: SessionStartResolver,
    turn_days_for: SessionDaysResolver | None = None,
    dry_run: bool = False,
    actor: str = REDATE_ACTOR,
) -> RedateReport:
    """Give each harvested session its own start as the reference date.

    Two writes per session the resolver can date, both deterministic and
    without a model call: every snapshot of the entry that carries no
    ``content_published_at`` gets the session's start, so a later extraction
    resolves relative time against the right day; and every ACTIVE claim of
    the entry whose ``valid_from`` basis is ``session`` is re-anchored to that
    day, keeping its kind, cue and confidence. A ``session`` anchor *means*
    "performed in this session, on its day"; a claim extracted before the
    harvest passed that date (1.190.1) carries the extraction wall-clock
    instead, which is what this repairs. Every other basis is untouched, and a
    session the resolver cannot date (its transcript is gone) is listed, not
    guessed. Records one ``SESSION_DATES_REPAIRED`` event. Does not commit;
    the caller owns the transaction.

    Only the harvester's own session deposits are repaired: a deposit route
    accepts its caller's tags and URI, so the entry's depositor must be one of
    the owner's harvesters (:func:`~particles.corpus.harvest_marks.is_owner_harvest`).
    The date written is never later than the entry's first capture, the bound
    a deposit's own ``content_published_at`` already keeps (security review
    2026-10-25-2, R30).

    With ``turn_days_for``, a claim already on any day the
    session's turns fall on is left alone, since an act after the first day is
    dated by its own turn; only a day the session never saw is moved to the
    start. Each session whose turns span more than one day is listed in
    ``multi_day``, the sessions ``memory redate --reread`` re-reads.
    """
    report = RedateReport(dry_run=dry_run)
    session_basis = ValidFromBasis.SESSION.value
    for entry_id, uri_r, tags in await list_entry_tag_rows(session):
        source = harness_session_source(uri_r)
        if source is None or source.tag not in tags:
            continue
        entry = await get_entry(session, entry_id)
        if entry is None or not is_owner_harvest(entry):
            continue
        report.examined += 1
        started = started_at_for(entry_id, uri_r, tags)
        if started is None:
            report.unresolved.append(entry_id)
            continue
        report.resolved += 1
        anchor = session_anchor(_no_later_than_capture(started, entry.snapshots))
        turn_days = set(turn_days_for(entry_id, uri_r, tags)) if turn_days_for else set()
        kept_days = turn_days | {anchor.date()}
        first_day_claims = 0
        if dry_run:
            # The rows the real run's write would reach: those with no date yet.
            report.snapshots_dated += sum(
                1 for snap in entry.snapshots if snap.content_published_at is None
            )
        else:
            report.snapshots_dated += await set_snapshots_published_at(session, entry_id, anchor)
        for particle in await get_particles_for_entry(session, entry_id):
            props = particle.properties or {}
            if (
                particle.status is not Status.ACTIVE
                or props.get(VALID_FROM_BASIS_KEY) != session_basis
            ):
                continue
            report.claims_examined += 1
            if particle.valid_from is not None and particle.valid_from.date() == anchor.date():
                first_day_claims += 1
            if particle.valid_from is not None and particle.valid_from.date() in kept_days:
                report.claims_unchanged += 1
                continue
            report.claims_redated += 1
            if dry_run:
                continue
            cue = props.get(VALID_FROM_CUE_KEY)
            conf = props.get(VALID_FROM_CONFIDENCE_KEY)
            try:
                await set_validity_record(
                    session,
                    particle.id,
                    valid_from=anchor,
                    valid_kind=particle.valid_kind,
                    basis=session_basis,
                    cue=str(cue) if isinstance(cue, str) else None,
                    confidence=float(conf) if isinstance(conf, (int, float)) else None,
                )
            except ValueError as exc:
                log.warning("redate: %s", exc)
                report.claims_failed.append(particle.id)
                report.claims_redated -= 1
        if len(turn_days) > 1:
            report.multi_day.append(
                MultiDaySession(
                    entry_id=entry_id,
                    days=len(turn_days),
                    span_days=(max(turn_days) - min(turn_days)).days,
                    first_day_claims=first_day_claims,
                )
            )
    if not dry_run:
        await record_event(
            session,
            actor=actor,
            event_type=OperatorEventType.SESSION_DATES_REPAIRED,
            payload=report.as_dict(),
        )
    return report
