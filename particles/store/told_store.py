# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""What a session was told, and the told ladder's verdicts.

Two tables:

- ``session_context_manifests``: one row per manifest a harvest sends, the
  documents a session loaded (path and SHA-256, never their text) and its
  environment item. A **primary record**: nothing re-derives it once the raw
  transcript is gone, so a store rebuild keeps it (``PRESERVED_TABLES``), as it
  keeps the exposure records. Append-only; the newest row of a
  session is the one read, since a resumed session's manifest holds the
  earlier one's items too.
- ``told_verdicts``: each verdict a told rung gave on one (candidate, told
  sentence) pair, with both texts, the teller and whether the rung ran in
  shadow. It is what the owner's labelling sheet is drawn from
  (``labels sheet --question told``) and what the extraction run counts by
  teller. Derived: a rebuild re-extracts and writes it again.

The manifest never holds ``session_context`` (the user's email),
``credential_org``, tool listings or the system prompt: its item model has no
field for them, and the route refuses an unknown field.
"""

from __future__ import annotations

import json
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Boolean, DateTime, Index, Integer, String, Text, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.db import Base

__all__ = [
    "MAX_MANIFEST_ITEMS",
    "PRESERVED_TABLES",
    "ContextManifest",
    "ContextManifestItem",
    "ContextManifestRow",
    "ToldVerdictRecord",
    "ToldVerdictRow",
    "newest_context_manifest",
    "record_context_manifest",
    "record_told_verdicts",
    "sample_told_verdicts",
]

#: Tables a store rebuild keeps (``db init --force``).
PRESERVED_TABLES: frozenset[str] = frozenset({"session_context_manifests"})

#: The most items one manifest may name.
MAX_MANIFEST_ITEMS = 500

#: ``recorded_by`` on a row the in-process writer appended (as on exposures).
IN_PROCESS_RECORDER = ""


class ContextManifestItem(BaseModel):
    """One passage a session was told, as the Surface adapter read it.

    A ``document`` item names a file by path and the SHA-256 of its content as
    the deposit would shape it, never its text. The ``environment`` item names
    the session's paths.
    """

    model_config = ConfigDict(extra="forbid")

    teller_class: Literal["document", "environment"]
    label: str = Field(
        default="",
        max_length=64,
        description="The harness's own kind for the item, recorded and never branched on.",
    )
    path: str | None = Field(default=None, max_length=4096)
    sha256: str | None = Field(default=None, min_length=64, max_length=64)
    paths: list[str] = Field(
        default_factory=list,
        max_length=32,
        description="The environment item's paths: working directory, repository root, others.",
    )
    is_worktree: bool | None = None


class ContextManifest(BaseModel):
    """What one session was told by the files it loaded and its environment."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=128)
    recorded_at: datetime
    items: list[ContextManifestItem] = Field(default_factory=list, max_length=MAX_MANIFEST_ITEMS)


class ContextManifestRow(Base):
    """One manifest a harvest sent. Append-only."""

    __tablename__ = "session_context_manifests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    #: The items, as a JSON array of :class:`ContextManifestItem`.
    items: Mapped[str] = mapped_column(Text, nullable=False)
    #: The engine key principal of an HTTP write; ``""`` for an in-process one.
    recorded_by: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (Index("ix_session_context_manifests_session", "session_id", "recorded_at"),)


async def record_context_manifest(
    session: AsyncSession, manifest: ContextManifest, *, recorded_by: str | None = None
) -> int:
    """Append one manifest; returns the row id. Flushes; the caller commits."""
    row = ContextManifestRow(
        session_id=manifest.session_id,
        recorded_at=manifest.recorded_at,
        items=json.dumps([i.model_dump(mode="json") for i in manifest.items]),
        recorded_by=IN_PROCESS_RECORDER if recorded_by is None else recorded_by,
    )
    session.add(row)
    await session.flush()
    return row.id


async def newest_context_manifest(
    session: AsyncSession, session_id: str, *, recorders: Collection[str] | None = None
) -> ContextManifest | None:
    """The newest manifest recorded for ``session_id``, or ``None``.

    With ``recorders``, only rows an in-process writer or one of those
    principals recorded count, as for exposures.
    """
    query = select(ContextManifestRow).where(ContextManifestRow.session_id == session_id)
    if recorders is not None:
        query = query.where(
            ContextManifestRow.recorded_by.in_([IN_PROCESS_RECORDER, *sorted(recorders)])
        )
    row = (
        (
            await session.execute(
                query.order_by(ContextManifestRow.recorded_at.desc(), ContextManifestRow.id.desc())
            )
        )
        .scalars()
        .first()
    )
    if row is None:
        return None
    recorded_at = row.recorded_at
    if recorded_at.tzinfo is None:
        recorded_at = recorded_at.replace(tzinfo=UTC)
    return ContextManifest(
        session_id=row.session_id,
        recorded_at=recorded_at,
        items=[ContextManifestItem.model_validate(i) for i in json.loads(row.items)],
    )


@dataclass(frozen=True)
class ToldVerdictRecord:
    """One told rung's verdict on one pair, as written and as the sheet reads it."""

    snapshot_id: str
    rung: str
    verdict: str
    shadow: bool
    teller_class: str
    teller_label: str
    told_by: str
    candidate_text: str
    told_text: str


class ToldVerdictRow(Base):
    """One told rung's verdict on one (candidate, told sentence) pair."""

    __tablename__ = "told_verdicts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_id: Mapped[str] = mapped_column(String, nullable=False)
    rung: Mapped[str] = mapped_column(String(96), nullable=False)
    verdict: Mapped[str] = mapped_column(String(16), nullable=False)
    shadow: Mapped[bool] = mapped_column(Boolean, nullable=False)
    teller_class: Mapped[str] = mapped_column(String(16), nullable=False)
    teller_label: Mapped[str] = mapped_column(String(64), nullable=False)
    told_by: Mapped[str] = mapped_column(String, nullable=False)
    candidate_text: Mapped[str] = mapped_column(Text, nullable=False)
    told_text: Mapped[str] = mapped_column(Text, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (Index("ix_told_verdicts_rung", "rung", "shadow"),)


async def record_told_verdicts(
    session: AsyncSession, records: Sequence[ToldVerdictRecord], *, now: datetime | None = None
) -> int:
    """Append the told verdicts of one pass; returns the rows written. Flushes."""
    if not records:
        return 0
    at = now or datetime.now(UTC)
    session.add_all(
        ToldVerdictRow(
            snapshot_id=r.snapshot_id,
            rung=r.rung,
            verdict=r.verdict,
            shadow=r.shadow,
            teller_class=r.teller_class,
            teller_label=r.teller_label[:64],
            told_by=r.told_by,
            candidate_text=r.candidate_text,
            told_text=r.told_text,
            recorded_at=at,
        )
        for r in records
    )
    await session.flush()
    return len(records)


async def sample_told_verdicts(
    session: AsyncSession, rung: str, size: int, *, seed: int | None = None
) -> list[ToldVerdictRecord]:
    """A random sample of ``rung``'s distinct shadow pairs, for the owner's sheet.

    A pair recorded more than once (two passes over one transcript) is one row
    of the population. ``seed`` makes the draw repeatable.
    """
    rows = (
        await session.execute(
            select(ToldVerdictRow)
            .where(ToldVerdictRow.rung == rung, ToldVerdictRow.shadow.is_(True))
            .order_by(ToldVerdictRow.id)
        )
    ).scalars()
    distinct: dict[tuple[str, str], ToldVerdictRecord] = {}
    for row in rows:
        distinct.setdefault(
            (row.candidate_text, row.told_text),
            ToldVerdictRecord(
                snapshot_id=row.snapshot_id,
                rung=row.rung,
                verdict=row.verdict,
                shadow=row.shadow,
                teller_class=row.teller_class,
                teller_label=row.teller_label,
                told_by=row.told_by,
                candidate_text=row.candidate_text,
                told_text=row.told_text,
            ),
        )
    population = list(distinct.values())
    random.Random(seed).shuffle(population)
    return population[:size]
