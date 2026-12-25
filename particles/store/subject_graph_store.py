# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The subject graph's nightly snapshot and each subject's first placement.

Two tables with different standing:

- ``subject_graph_snapshots`` is **derived** (D1): one row per run of
  the ``stitch`` pass, the structural measurement of that night's graph.
  Dropping it and running the pass again restores tonight's. The pass keeps the
  latest two (``KEEP_SNAPSHOTS``), which is what ``left_main_body`` compares.
- ``subject_first_placements`` is a **primary record**: whether each subject
  was in the main body or on an island in the first snapshot after it was
  created, written once and never changed, because no re-run can recover what
  the graph looked like on a past night. No rebuild or consolidation pass
  clears it, and ``db init --force`` keeps it (``PRESERVED_TABLES``), as it
  keeps the session-exposure record. The one way a row leaves is
  an operator delete of its subject, which removes it in the same transaction
  and names it in the delete's event (:func:`pop_first_placement`); undoing
  that delete puts it back (:func:`restore_first_placement`).

The functions flush and never commit: the caller owns the transaction.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import DateTime, String, Text, delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.db import Base

__all__ = [
    "KEEP_SNAPSHOTS",
    "PRESERVED_TABLES",
    "FirstPlacement",
    "Placement",
    "StoredSnapshot",
    "SubjectFirstPlacementRow",
    "SubjectGraphSnapshotRow",
    "add_first_placements",
    "existing_placements",
    "first_placements_since",
    "latest_snapshots",
    "placed_subject_ids",
    "pop_first_placement",
    "restore_first_placement",
    "write_snapshot",
]

#: The snapshots the pass keeps: tonight's and the one ``left_main_body``
#: compares it with.
KEEP_SNAPSHOTS = 2

#: The primary table ``db init --force`` keeps.
PRESERVED_TABLES: frozenset[str] = frozenset({"subject_first_placements"})

Placement = Literal["main_body", "island"]
_PLACEMENTS: frozenset[str] = frozenset({"main_body", "island"})


class SubjectGraphSnapshotRow(Base):
    """One night's structural measurement of the subject graph. Derived."""

    __tablename__ = "subject_graph_snapshots"

    run_id: Mapped[str] = mapped_column(String, primary_key=True)
    taken_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)


class SubjectFirstPlacementRow(Base):
    """Where one subject was in the first snapshot after it was created. Primary."""

    __tablename__ = "subject_first_placements"

    subject_id: Mapped[str] = mapped_column(String, primary_key=True)
    run_id: Mapped[str] = mapped_column(String, nullable=False)
    placed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    placement: Mapped[str] = mapped_column(String(16), nullable=False)


def _utc(value: datetime) -> datetime:
    # SQLite drops the offset; every row is written in UTC.
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


@dataclass(frozen=True)
class StoredSnapshot:
    """One stored snapshot, decoded."""

    run_id: str
    taken_at: datetime
    payload: dict[str, Any]


@dataclass(frozen=True)
class FirstPlacement:
    """One first-placement row."""

    subject_id: str
    run_id: str
    placed_at: datetime
    placement: Placement

    def payload(self) -> dict[str, str]:
        """The row as a delete's event names it."""
        return {
            "subject_id": self.subject_id,
            "run_id": self.run_id,
            "placed_at": self.placed_at.isoformat(),
            "placement": self.placement,
        }

    @classmethod
    def from_payload(cls, raw: Mapping[str, Any]) -> FirstPlacement | None:
        """The row an event names, or ``None`` when the payload is not one."""
        try:
            placement = str(raw["placement"])
            if placement not in _PLACEMENTS:
                return None
            return cls(
                subject_id=str(raw["subject_id"]),
                run_id=str(raw["run_id"]),
                placed_at=_utc(datetime.fromisoformat(str(raw["placed_at"]))),
                placement="island" if placement == "island" else "main_body",
            )
        except (KeyError, TypeError, ValueError):
            return None


def _placement(row: SubjectFirstPlacementRow) -> FirstPlacement:
    return FirstPlacement(
        subject_id=row.subject_id,
        run_id=row.run_id,
        placed_at=_utc(row.placed_at),
        placement="island" if row.placement == "island" else "main_body",
    )


async def write_snapshot(
    session: AsyncSession,
    *,
    run_id: str,
    taken_at: datetime,
    payload: Mapping[str, Any],
    keep: int = KEEP_SNAPSHOTS,
) -> None:
    """Store one run's snapshot, replacing a row of the same run, and keep the latest ``keep``."""
    existing = await session.get(SubjectGraphSnapshotRow, run_id)
    if existing is not None:
        await session.delete(existing)
        await session.flush()
    session.add(
        SubjectGraphSnapshotRow(
            run_id=run_id, taken_at=taken_at, payload_json=json.dumps(payload, sort_keys=True)
        )
    )
    await session.flush()
    stale = (
        (
            await session.execute(
                select(SubjectGraphSnapshotRow.run_id)
                .order_by(SubjectGraphSnapshotRow.taken_at.desc())
                .offset(keep)
            )
        )
        .scalars()
        .all()
    )
    if stale:
        await session.execute(
            delete(SubjectGraphSnapshotRow).where(SubjectGraphSnapshotRow.run_id.in_(stale))
        )
        await session.flush()


async def latest_snapshots(
    session: AsyncSession, limit: int = KEEP_SNAPSHOTS
) -> list[StoredSnapshot]:
    """The stored snapshots, newest first."""
    rows = (
        (
            await session.execute(
                select(SubjectGraphSnapshotRow)
                .order_by(SubjectGraphSnapshotRow.taken_at.desc())
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return [StoredSnapshot(r.run_id, _utc(r.taken_at), json.loads(r.payload_json)) for r in rows]


async def placed_subject_ids(session: AsyncSession) -> set[str]:
    """Every subject that has a first-placement row."""
    return set((await session.execute(select(SubjectFirstPlacementRow.subject_id))).scalars())


async def add_first_placements(session: AsyncSession, placements: Iterable[FirstPlacement]) -> int:
    """Write first placements for subjects that have none. Returns the rows written."""
    rows = list(placements)
    if not rows:
        return 0
    have = await existing_placements(session, [p.subject_id for p in rows])
    written = 0
    for p in rows:
        if p.subject_id in have:
            continue
        have.add(p.subject_id)
        session.add(
            SubjectFirstPlacementRow(
                subject_id=p.subject_id,
                run_id=p.run_id,
                placed_at=p.placed_at,
                placement=p.placement,
            )
        )
        written += 1
    await session.flush()
    return written


async def first_placements_since(session: AsyncSession, since: datetime) -> list[FirstPlacement]:
    """The rows placed at or after ``since``."""
    rows = (
        (
            await session.execute(
                select(SubjectFirstPlacementRow).where(SubjectFirstPlacementRow.placed_at >= since)
            )
        )
        .scalars()
        .all()
    )
    return [_placement(r) for r in rows]


async def existing_placements(session: AsyncSession, subject_ids: Collection[str]) -> set[str]:
    """Which of ``subject_ids`` have a row."""
    ids = list(subject_ids)
    out: set[str] = set()
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        out.update(
            (
                await session.execute(
                    select(SubjectFirstPlacementRow.subject_id).where(
                        SubjectFirstPlacementRow.subject_id.in_(chunk)
                    )
                )
            ).scalars()
        )
    return out


async def pop_first_placement(session: AsyncSession, subject_id: str) -> FirstPlacement | None:
    """Remove a deleted subject's row and return it, for the delete's event to name."""
    row = await session.get(SubjectFirstPlacementRow, subject_id)
    if row is None:
        return None
    placement = _placement(row)
    await session.delete(row)
    await session.flush()
    return placement


async def restore_first_placement(session: AsyncSession, placement: FirstPlacement) -> bool:
    """Put back the row an undone delete removed. ``False`` when the subject has one already."""
    if await session.get(SubjectFirstPlacementRow, placement.subject_id) is not None:
        return False
    session.add(
        SubjectFirstPlacementRow(
            subject_id=placement.subject_id,
            run_id=placement.run_id,
            placed_at=placement.placed_at,
            placement=placement.placement,
        )
    )
    await session.flush()
    return True
