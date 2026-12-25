# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Collapse superseded, unextracted snapshots.

Extraction is deferred by default, so a file edited in N sessions between two
extraction passes holds N pending snapshots, and every bulk path used to
extract all N. For a ``MUTABLE`` entry that is wasted work — the generation
cascade retires whatever the older extractions wrote as soon as the newest one
lands — and, out of order, harmful: the cascade keys on "a snapshot other than
the one just extracted", so an older generation extracted after a newer one
retires the *current* beliefs.

The rule: a ``PENDING`` or ``FAILED`` RESPONSE snapshot *S* of a ``MUTABLE``
entry is superseded when the entry has a RESPONSE snapshot *S′* that sorts
after it, whose status is ``PENDING``, ``IN_PROGRESS`` or ``COMPLETE``, which
is not itself collapsed, and whose blob is on disk. *S* is then marked
``COMPLETE`` ("no extraction work is owed") and ``superseded_by_snapshot_id``
records *S′* — the column, not the status, is what says "collapsed".

An ``ABSENT`` record is a generation on the same terms: a
pending absence collapses the older pending or failed RESPONSE snapshots of its
entry (an edit made and then deleted before the next extraction is never
extracted), and a newer RESPONSE collapses a pending absence (a note deleted
and restored before the next extraction retires nothing). An absence has no
blob by definition, so the blob-on-disk rule does not apply to it. Nothing
here ever collapses a ``COMPLETE`` snapshot: retiring what a completed
generation stated is what processing the absence does, through the cascade.

``APPEND_ONLY`` content is additive, so extracting an older snapshot is never
wrong there, only redundant, and a pending one is never collapsed. One
append-only case is: a ``FAILED`` RESPONSE snapshot whose blob is
gone and which holds no read (no whole-read marker, no partial read) collapses
into the entry's newest later ``COMPLETE``, uncollapsed RESPONSE whose blob is
on disk. ``FAILED`` means the blob is missing, so no retry can read
it, and under the append-only promise the later read already holds its text.
An ``ABSENT`` record never supersedes there. ``STABLE`` entries hold versions
the operator deposited on purpose; ``EPHEMERAL`` entries have no blob.

The four bulk paths call :func:`collapse_superseded_pending` before they list
what to extract, and pass ``skip_if_superseded=True`` to the pipeline so a
runner holding a pending list taken *before* a collapse still skips the rows it
marked. An explicit ``extract <entry> --snapshot-id`` does neither: naming a
snapshot is an operator instruction, and it un-collapses that generation.
"""

from __future__ import annotations

import logging
from collections.abc import Collection
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from particles import db
from particles.config import get_config
from particles.core.schema import ExtractionStatus
from particles.corpus.deposit import blob_path
from particles.corpus.store import (
    GenerationRow,
    list_generations_with_unextracted_snapshots,
    mark_snapshot_superseded,
)
from particles.db import store_of

log = logging.getLogger(__name__)

#: Statuses an older snapshot must hold to be collapsible: work is still owed.
_UNEXTRACTED = frozenset({ExtractionStatus.PENDING, ExtractionStatus.FAILED})
#: Statuses a newer snapshot must hold to supersede: it is, or can become, the
#: entry's current generation. ``FAILED`` is absent on purpose — collapsing in
#: favour of a snapshot that cannot be extracted leaves the entry with nothing.
_CAN_SUPERSEDE = frozenset(
    {ExtractionStatus.PENDING, ExtractionStatus.IN_PROGRESS, ExtractionStatus.COMPLETE}
)


@dataclass
class CollapseReport:
    """What one :func:`collapse_superseded_pending` call marked."""

    #: ``(entry_id, snapshot_id, superseded_by)`` for each snapshot collapsed.
    collapsed: list[tuple[str, str, str]] = field(default_factory=list)
    #: The collapsed snapshots of ``APPEND_ONLY`` entries, a subset
    #: of ``collapsed`` by snapshot id.
    unreadable: set[str] = field(default_factory=set)

    @property
    def snapshots(self) -> int:
        return len(self.collapsed)

    @property
    def entries(self) -> int:
        return len({entry_id for entry_id, _, _ in self.collapsed})

    def summary(self) -> str | None:
        """The disclosure, or None when nothing was collapsed.

        One sentence per class: the ``MUTABLE`` generations a newer one
        replaces, and the ``APPEND_ONLY`` snapshots whose blob is
        gone, counted apart.
        """
        if not self.collapsed:
            return None
        parts: list[str] = []
        mutable = [row for row in self.collapsed if row[1] not in self.unreadable]
        if mutable:
            count = len({entry_id for entry_id, _, _ in mutable})
            noun = "entry" if count == 1 else "entries"
            parts.append(
                f"Skipped {len(mutable)} superseded snapshot(s) across {count} "
                f"MUTABLE {noun}: a newer snapshot of the same source replaces them."
            )
        unreadable = [row for row in self.collapsed if row[1] in self.unreadable]
        if unreadable:
            count = len({entry_id for entry_id, _, _ in unreadable})
            noun = "entry" if count == 1 else "entries"
            parts.append(
                f"Collapsed {len(unreadable)} failed snapshot(s) across {count} "
                f"APPEND_ONLY {noun}: their stored text is gone, and a later read of "
                "the same source holds it."
            )
        return " ".join(parts)


def plan_collapse(
    generations: list[GenerationRow], present_blobs: AbstractSet[str]
) -> list[tuple[str, str]]:
    """``(snapshot_id, superseded_by)`` for one entry's RESPONSE snapshots, oldest first.

    Pure (D2): ``present_blobs`` is the set of content hashes whose
    blob the caller found on disk, so the decision reads no filesystem. The
    superseding snapshot is the entry's **newest** eligible generation whose
    blob is present, so every collapsed row names the snapshot that will
    actually be extracted rather than an intermediate one that is itself about
    to be collapsed. An ``APPEND_ONLY`` entry's generations go to
    :func:`plan_unreadable_collapse` instead.
    """
    if generations and generations[0].append_only:
        return plan_unreadable_collapse(generations, present_blobs)
    superseder: GenerationRow | None = None
    for row in reversed(generations):
        # An ABSENT record has no blob, so it is exempt from the presence rule.
        if _is_eligible_superseder(row) and (row.absent or row.content_hash in present_blobs):
            superseder = row
            break
    if superseder is None:
        return []
    cut = generations.index(superseder)
    return [
        (row.snapshot_id, superseder.snapshot_id)
        for row in generations[:cut]
        if row.extraction_status in _UNEXTRACTED and not row.collapsed
    ]


def _is_eligible_superseder(row: GenerationRow) -> bool:
    """Whether ``row`` may supersede older snapshots, blob presence aside."""
    return row.extraction_status in _CAN_SUPERSEDE and not row.collapsed


def plan_unreadable_collapse(
    generations: list[GenerationRow], present_blobs: AbstractSet[str]
) -> list[tuple[str, str]]:
    """``(snapshot_id, superseded_by)`` for one ``APPEND_ONLY`` entry.

    A snapshot *S* collapses when it is ``FAILED``, not collapsed, holds no
    read, and its blob is not in ``present_blobs``, and a later RESPONSE *T*
    is ``COMPLETE``, not collapsed, and has its blob present. Every such *S*
    names the newest such *T*. Pure, like :func:`plan_collapse`.
    """
    superseder: GenerationRow | None = None
    for row in reversed(generations):
        if _is_read_superseder(row) and row.content_hash in present_blobs:
            superseder = row
            break
    if superseder is None:
        return []
    cut = generations.index(superseder)
    return [
        (row.snapshot_id, superseder.snapshot_id)
        for row in generations[:cut]
        if _is_unreadable(row) and row.content_hash not in present_blobs
    ]


def _is_read_superseder(row: GenerationRow) -> bool:
    """Whether an append-only ``row`` is a read that may hold older text, blob aside."""
    return row.extraction_status is ExtractionStatus.COMPLETE and not (row.collapsed or row.absent)


def _is_unreadable(row: GenerationRow) -> bool:
    """Whether an append-only ``row`` may be collapsed, blob presence aside."""
    return row.extraction_status is ExtractionStatus.FAILED and not (
        row.collapsed or row.absent or row.holds_read
    )


def _needs_stat(row: GenerationRow) -> bool:
    """Whether the decision reads ``row``'s blob presence, so the gather stats it."""
    if row.absent:
        return False
    if row.append_only:
        return _is_read_superseder(row) or _is_unreadable(row)
    return _is_eligible_superseder(row)


async def collapse_superseded_pending(
    session: AsyncSession,
    *,
    entry_ids: Collection[str] | None = None,
    dry_run: bool = False,
) -> CollapseReport:
    """Mark every superseded, unextracted snapshot collapsed.

    A no-op returning an empty report when
    ``extraction.collapse_superseded_pending`` is off or nothing qualifies.
    ``entry_ids`` scopes the pass (the audit's harvested entries). ``dry_run``
    reports what would be collapsed and writes nothing, for callers that
    promise zero writes (``reindex --dry-run``).

    **Commits**, unlike most helpers here, and deliberately: the marks are
    written under the store's writer lock, and that lock guards a
    write *transaction* — releasing it before the commit would guard nothing.
    Call it before starting other work on ``session``.
    """
    report = CollapseReport()
    if not get_config().extraction.collapse_superseded_pending:
        return report
    if entry_ids is not None and not entry_ids:
        return report

    grouped = await list_generations_with_unextracted_snapshots(session, entry_ids=entry_ids)
    # Gather: stat only the rows whose blob the decision reads.
    present_blobs = {
        row.content_hash
        for generations in grouped.values()
        for row in generations
        if _needs_stat(row) and blob_path(row.content_hash).exists()
    }
    planned = [
        (entry_id, snapshot_id, superseded_by)
        for entry_id, generations in grouped.items()
        for snapshot_id, superseded_by in plan_collapse(generations, present_blobs)
    ]
    append_only = {entry_id for entry_id, gens in grouped.items() if gens and gens[0].append_only}
    if not planned:
        return report
    if dry_run:
        report.collapsed.extend(planned)
        report.unreadable.update(sid for eid, sid, _ in planned if eid in append_only)
        return report

    async with db.write_lock(store_of(session)):
        for entry_id, snapshot_id, superseded_by in planned:
            if await mark_snapshot_superseded(session, snapshot_id, superseded_by=superseded_by):
                report.collapsed.append((entry_id, snapshot_id, superseded_by))
                if entry_id in append_only:
                    report.unreadable.add(snapshot_id)
        await session.commit()

    per_entry: dict[str, int] = {}
    for entry_id, snapshot_id, superseded_by in report.collapsed:
        if snapshot_id in report.unreadable:
            # Named one by one: the record of which snapshots lost their
            # FAILED status.
            log.info(
                "Entry %s: collapsed failed snapshot %s into %s (APPEND_ONLY; its blob "
                "is gone, a later read of the same source holds its text)",
                entry_id[:8],
                snapshot_id,
                superseded_by,
            )
            continue
        per_entry[entry_id] = per_entry.get(entry_id, 0) + 1
    for entry_id, count in per_entry.items():
        log.info(
            "Entry %s: collapsed %d superseded snapshot(s) (MUTABLE; a newer generation "
            "replaces them)",
            entry_id[:8],
            count,
        )
    return report
