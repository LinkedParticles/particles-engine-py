# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Written titles of the groups of a neighbourhood overview.

``graph_group_titles`` holds one row per title a model wrote for one group of
one subject's neighbourhood, as that group stood when the title was written.
A row has a level: 1 for a group of the neighbourhood, 2 for a group inside
one of those. A title is matched only against groups of its own
level, so every reader of this table names the level it wants.
It is a cache of derived text, with the standing of a synthesised article:
deleting every row loses the spend and nothing else.

It is not the shared synthesis cache, whose key is exact. A title is found by
overlap (:func:`particles.core.group_titles.title_matches`), so a row stores
the member ids of the group it was written for and the members its brief
listed. It does not store the grouping: a group is still computed at read time
and feeds no rank, no confidence and no cut. A row with a null
title records that the model was asked and gave none, so the group is not
asked again until it has changed.

The table declares no foreign key, like the other index tables; the corpus
hard-delete sweeps it explicitly (:func:`delete_titles_touching`).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import DateTime, Integer, String, Text, delete, select
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.db import Base


class GraphGroupTitleRow(Base):
    """One written title, or one recorded "no title", for a group of an anchor."""

    __tablename__ = "graph_group_titles"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    anchor_subject_id: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # Null when the model declined or its answer failed the check.
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    # JSON lists of ids: every member of the titled group, the members the
    # brief listed (most linked first), and the claims the brief quoted.
    member_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    listed_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    basis_particle_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    provider_model: Mapped[str] = mapped_column(String, nullable=False)
    prompt_version: Mapped[str] = mapped_column(String, nullable=False)
    written_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # 1 for a group of the neighbourhood, 2 for a group inside one.
    level: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1", default=1)


#: The level of a group of the neighbourhood, and of a group inside one.
FIRST_LEVEL = 1
SECOND_LEVEL = 2


@dataclass(frozen=True)
class StoredTitle:
    """One row, decoded."""

    id: str
    anchor_subject_id: str
    title: str | None
    member_ids: tuple[str, ...]
    listed_ids: tuple[str, ...]
    basis_particle_ids: tuple[str, ...]
    provider_model: str
    prompt_version: str
    written_at: datetime
    level: int = FIRST_LEVEL


def _decode(row: GraphGroupTitleRow) -> StoredTitle:
    written_at = row.written_at
    if written_at.tzinfo is None:  # SQLite hands back a naive datetime
        written_at = written_at.replace(tzinfo=UTC)
    return StoredTitle(
        id=row.id,
        anchor_subject_id=row.anchor_subject_id,
        title=row.title,
        member_ids=tuple(json.loads(row.member_ids_json)),
        listed_ids=tuple(json.loads(row.listed_ids_json)),
        basis_particle_ids=tuple(json.loads(row.basis_particle_ids_json)),
        provider_model=row.provider_model,
        prompt_version=row.prompt_version,
        written_at=written_at,
        level=row.level,
    )


async def list_titles(
    session: AsyncSession, anchor_subject_id: str, *, level: int | None = None
) -> list[StoredTitle]:
    """The stored titles of one anchor, oldest first, ties by id.

    ``level`` keeps the rows of one level. A caller that matches titles to
    groups always passes it, since a title of one level is never the title of
    a group of the other. ``None`` is every row, for a caller
    that counts or deletes them.
    """
    query = select(GraphGroupTitleRow).where(
        GraphGroupTitleRow.anchor_subject_id == anchor_subject_id
    )
    if level is not None:
        query = query.where(GraphGroupTitleRow.level == level)
    rows = (
        await session.execute(query.order_by(GraphGroupTitleRow.written_at, GraphGroupTitleRow.id))
    ).scalars()
    return [_decode(row) for row in rows]


async def add_title(
    session: AsyncSession,
    *,
    anchor_subject_id: str,
    title: str | None,
    member_ids: Iterable[str],
    listed_ids: Iterable[str],
    basis_particle_ids: Iterable[str],
    provider_model: str,
    prompt_version: str,
    written_at: datetime | None = None,
    level: int = FIRST_LEVEL,
) -> StoredTitle:
    """Store one title (or one recorded "no title") and return it decoded."""
    row = GraphGroupTitleRow(
        id=str(uuid.uuid4()),
        anchor_subject_id=anchor_subject_id,
        title=title,
        member_ids_json=json.dumps(list(member_ids)),
        listed_ids_json=json.dumps(list(listed_ids)),
        basis_particle_ids_json=json.dumps(list(basis_particle_ids)),
        provider_model=provider_model,
        prompt_version=prompt_version,
        written_at=written_at or datetime.now(UTC),
        level=level,
    )
    session.add(row)
    await session.flush()
    return _decode(row)


async def delete_titles(session: AsyncSession, ids: Collection[str]) -> int:
    """Delete the rows with these ids; returns how many went."""
    if not ids:
        return 0
    result: CursorResult[None] = await session.execute(  # type: ignore[assignment]
        delete(GraphGroupTitleRow).where(GraphGroupTitleRow.id.in_(list(ids)))
    )
    return result.rowcount or 0


async def delete_titles_of_anchor(session: AsyncSession, anchor_subject_id: str) -> int:
    """Delete every stored title of one anchor; returns how many went."""
    result: CursorResult[None] = await session.execute(  # type: ignore[assignment]
        delete(GraphGroupTitleRow).where(GraphGroupTitleRow.anchor_subject_id == anchor_subject_id)
    )
    return result.rowcount or 0


async def delete_titles_touching(
    session: AsyncSession,
    *,
    particle_ids: Collection[str] = (),
    subject_ids: Collection[str] = (),
) -> int:
    """Delete every title that quotes one of the claims or names one of the subjects.

    The corpus hard-delete calls this in its own transaction: a
    title written from a deleted claim, or for or about a deleted subject,
    goes with it. The table is small (the titled anchors times the groups of a
    division), so the ids are compared in Python over one read.
    """
    if not particle_ids and not subject_ids:
        return 0
    gone_particles = set(particle_ids)
    gone_subjects = set(subject_ids)
    doomed: list[str] = []
    rows = (await session.execute(select(GraphGroupTitleRow))).scalars()
    for row in rows:
        quotes_gone = bool(gone_particles) and not gone_particles.isdisjoint(
            json.loads(row.basis_particle_ids_json)
        )
        names_gone = row.anchor_subject_id in gone_subjects or (
            bool(gone_subjects) and not gone_subjects.isdisjoint(json.loads(row.member_ids_json))
        )
        if quotes_gone or names_gone:
            doomed.append(row.id)
    return await delete_titles(session, doomed)


async def list_titled_anchors(session: AsyncSession) -> list[str]:
    """The subjects that hold at least one stored row, in id order."""
    rows = await session.execute(
        select(GraphGroupTitleRow.anchor_subject_id)
        .distinct()
        .order_by(GraphGroupTitleRow.anchor_subject_id)
    )
    return list(rows.scalars())
