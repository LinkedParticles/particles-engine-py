# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The order consolidation pass 1 reads in, and the floor it keeps for the backlog.

Pass 1 sorts each pending snapshot into one of four queue classes, by its
entry: the ``consolidation.priority_tags`` class; **stale**, a
``MUTABLE`` entry the store has read, whose pending generation is where the
store states what the source no longer says; **transcripts**, read newest
session first; and the **backlog**, everything else. The classes
are read in that order, each in its own order inside.

While the backlog has an eligible candidate, the transcript class is admitted
against a smaller night (the backlog floor): it may not take a share of the
slots and of the budget, nor the last round the pass can start.

Everything here is a pure decision over plain values (D2), except the
two thin readers of ``consolidation`` settings; the shell is
:mod:`particles.operations.consolidation`.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from particles.config import get_config
from particles.core.spend_budget import RoundCandidate, RoundHold

if TYPE_CHECKING:
    from particles.corpus.store import PendingSnapshot

QueueClass = Literal["priority", "stale", "transcripts", "backlog"]
#: The queue classes in the order pass 1 reads them.
QUEUE_CLASSES: tuple[QueueClass, ...] = ("priority", "stale", "transcripts", "backlog")

#: ``SourceType.CONVERSATION``'s stored value: a harvested transcript.
CONVERSATION = "CONVERSATION"
#: ``Mutability.MUTABLE``'s stored value.
MUTABLE = "MUTABLE"

#: Rounding slack on dollar comparisons, as in ``core.spend_budget``.
_EPSILON = 1e-9


@dataclass(frozen=True)
class OrderPolicy:
    """The settings the order reads, as plain values."""

    priority_tags: frozenset[str] = frozenset()
    stale_first: bool = True
    transcripts_newest_first: bool = True
    backlog_share: float = 0.0

    @classmethod
    def from_config(cls) -> OrderPolicy:
        """The policy ``consolidation`` sets now."""
        cfg = get_config().consolidation
        return cls(
            priority_tags=frozenset(cfg.priority_tags),
            stale_first=cfg.stale_first,
            transcripts_newest_first=cfg.transcripts_newest_first,
            backlog_share=cfg.backlog_share,
        )


def queue_class(item: PendingSnapshot, policy: OrderPolicy) -> QueueClass:
    """The queue class of ``item``'s entry. Pure.

    Decided by entry fields only, so every snapshot of one entry lands in one
    class and keeps its ascending order. An ``ABSENT`` record takes its
    entry's class like any other snapshot.
    """
    if policy.priority_tags and item.tags & policy.priority_tags:
        return "priority"
    if policy.stale_first and item.mutability == MUTABLE and item.read_before:
        return "stale"
    if policy.transcripts_newest_first and item.source_type == CONVERSATION:
        return "transcripts"
    return "backlog"


def order_pass_one(
    pending: Sequence[PendingSnapshot], policy: OrderPolicy | None = None
) -> list[PendingSnapshot]:
    """The catch-up listing in pass 1's reading order. Pure given ``policy``.

    ``pending`` arrives in the listing's order: least-tried, then owed-since,
    then capture time. The priority, stale and backlog classes
    keep it; the transcripts are reordered newest session first
    (:func:`newest_entries_first`). The listing keeps its global order, so the
    backlog count and ``oldest waiting since`` still describe the whole queue.
    """
    policy = policy if policy is not None else OrderPolicy.from_config()
    by_class: dict[QueueClass, list[PendingSnapshot]] = {k: [] for k in QUEUE_CLASSES}
    for item in pending:
        by_class[queue_class(item, policy)].append(item)
    by_class["transcripts"] = newest_entries_first(by_class["transcripts"])
    return [item for klass in QUEUE_CLASSES for item in by_class[klass]]


def newest_entries_first(items: Sequence[PendingSnapshot]) -> list[PendingSnapshot]:
    """Transcripts by entry: least-tried, then newest pending capture first.

    An entry's attempts are those of its oldest pending snapshot, and its
    snapshots stay together, oldest first, as delta reads and
    rule 4 require.
    """
    by_entry: dict[str, list[PendingSnapshot]] = {}
    for item in items:
        by_entry.setdefault(item.entry_id, []).append(item)
    groups = [
        sorted(snapshots, key=lambda p: (p.captured_at, p.snapshot_id))
        for snapshots in by_entry.values()
    ]
    groups.sort(key=lambda g: (g[0].attempts, -max(p.captured_at for p in g).timestamp()))
    return [item for group in groups for item in group]


def held_slots(ceiling: int, share: float, backlog_candidates: int) -> int:
    """Slots the transcript class leaves for the backlog. Pure.

    ``⌈share × ceiling⌉``, at least one, never more than the backlog has
    candidates; none when the floor is off or the backlog is empty.
    """
    if share <= 0 or backlog_candidates <= 0:
        return 0
    return min(max(1, math.ceil(share * ceiling)), backlog_candidates)


def transcript_hold(
    candidates: Sequence[RoundCandidate],
    *,
    limit_usd: float,
    remaining_usd: float,
    share: float,
    ceiling: int,
    slots_left: int,
    last_round: bool,
) -> RoundHold | None:
    """What the transcript class may not take of a budgeted round. Pure.

    ``None`` when no floor applies: the share is 0, no transcript or no
    eligible backlog candidate is in the round's window, or the backlog's first
    eligible candidate cannot fit what is left tonight (holding for it would
    only end the night early). An eligible candidate is one whose worst case
    fits what is left, so one large backlog note does not switch the floor
    off for the smaller ones behind it. Otherwise the hold is ``H =
    min(max(share × L, w4), L / 2)`` dollars, where ``w4`` is the first
    eligible candidate's worst case (never calibrated, whatever its rate
    class), the ceiling's remaining slots less
    :func:`held_slots`, and, when this is the last round the pass can start,
    the whole round.
    """
    if share <= 0 or not any(c.queue_class == "transcripts" for c in candidates):
        return None
    ceiling_usd = min(limit_usd, remaining_usd) + _EPSILON
    backlog = [
        c
        for c in candidates
        if c.queue_class == "backlog"
        and c.worst_case_usd is not None
        and c.worst_case_usd <= ceiling_usd
    ]
    if not backlog:
        return None
    w4 = backlog[0].worst_case_usd or 0.0
    return RoundHold(
        usd=min(max(share * limit_usd, w4), limit_usd / 2),
        max_slots=max(0, slots_left - held_slots(ceiling, share, len(backlog))),
        excluded=last_round,
    )


def round_window(
    heads: Sequence[PendingSnapshot], size: int, policy: OrderPolicy
) -> list[PendingSnapshot]:
    """The heads one budgeted round prices: the first ``size``, plus the backlog's.

    The backlog is last in the order, so on a long transcript queue its heads
    fall outside the first ``size``; the floor needs its first eligible head
    priced, and the reserved round needs its candidates. They are appended in
    queue order, so the window keeps the queue's order.
    """
    window = list(heads[:size])
    if policy.backlog_share <= 0:
        return window
    seen = {h.snapshot_id for h in window}
    extra = [h for h in heads if queue_class(h, policy) == "backlog" and h.snapshot_id not in seen]
    return window + extra[:size]


class ClassCounts(BaseModel):
    """One queue class's line in the ``extract_classes`` block."""

    pending_snapshots: int = 0
    pending_entries: int = 0
    admitted: int = 0
    extracted: int = 0
    remaining: int = 0
    oldest_waiting_since: datetime | None = None


class BacklogFloor(BaseModel):
    """What the backlog floor held back from the transcript class tonight."""

    share: float = 0.0
    held_usd: float = 0.0
    held_slots: int = 0
    round_reserved: bool = False
    applied: bool = False


class ExtractClassesSummary(BaseModel):
    """The ``extract_classes`` block of a ``CONSOLIDATION_RUN``."""

    classes: dict[str, ClassCounts] = Field(
        default_factory=lambda: {str(k): ClassCounts() for k in QUEUE_CLASSES}
    )
    backlog_floor: BacklogFloor = Field(default_factory=BacklogFloor)

    def payload(self) -> dict[str, object]:
        """The run-record block: one key per class, then the floor."""
        return {
            **{k: v.model_dump(mode="json") for k, v in self.classes.items()},
            "backlog_floor": self.backlog_floor.model_dump(mode="json"),
        }

    def render(self) -> str | None:
        """The report line's clause, or ``None`` when at most one class had work."""
        busy = [k for k, v in self.classes.items() if v.pending_snapshots]
        if len(busy) < 2:  # noqa: PLR2004 — a split of one class says nothing
            return None
        return "by class: " + ", ".join(f"{k} {self.classes[k].extracted}" for k in QUEUE_CLASSES)


def summarise_classes(
    start: Sequence[PendingSnapshot],
    admitted: Collection[str],
    end: Sequence[PendingSnapshot],
    policy: OrderPolicy,
    floor: BacklogFloor,
) -> ExtractClassesSummary:
    """Fold a pass's listings into the ``extract_classes`` block. Pure.

    ``start`` is the listing pass 1 read from, ``admitted`` the snapshot ids it
    admitted, ``end`` the listing after the pass. A snapshot admitted and no
    longer listed is counted extracted (it left the queue).
    """
    summary = ExtractClassesSummary(backlog_floor=floor)
    classes = {item.snapshot_id: queue_class(item, policy) for item in start}
    entries: dict[str, set[str]] = {k: set() for k in QUEUE_CLASSES}
    for item in start:
        counts = summary.classes[classes[item.snapshot_id]]
        counts.pending_snapshots += 1
        entries[classes[item.snapshot_id]].add(item.entry_id)
    for klass, ids in entries.items():
        summary.classes[klass].pending_entries = len(ids)
    still = {item.snapshot_id for item in end}
    for sid in admitted:
        found = classes.get(sid)
        if found is None:
            continue
        summary.classes[found].admitted += 1
        if sid not in still:
            summary.classes[found].extracted += 1
    for item in end:
        counts = summary.classes[queue_class(item, policy)]
        counts.remaining += 1
        since = item.waiting_since
        if counts.oldest_waiting_since is None or since < counts.oldest_waiting_since:
            counts.oldest_waiting_since = since
    return summary
