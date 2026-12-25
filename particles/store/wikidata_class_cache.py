# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""The Wikidata class cache: each linked item's instance-of values.

One row per Wikidata item: its truthy ``P31`` values in Wikidata's statement
order, its revision id, whether the item still stands, and when it was
fetched. A cache of an external source's facts keyed by the source's own id,
like ``wikidata_label_cache``: it holds no Particles judgement and
can be dropped and refilled. A subject's class is read from it at read time
and never written to the subject.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime

from sqlalchemy import DateTime, Integer, String, Text, select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.core.subject_class import CacheState, ClassCacheEntry
from particles.db import Base

_BATCH = 500


class WikidataClassRow(Base):
    __tablename__ = "wikidata_class_cache"

    qid: Mapped[str] = mapped_column(String, primary_key=True)  # "Q64"
    classes_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    revision_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    state: Mapped[str] = mapped_column(String, nullable=False, default=CacheState.OK.value)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    def to_model(self) -> ClassCacheEntry:
        fetched = self.fetched_at
        if fetched.tzinfo is None:
            fetched = fetched.replace(tzinfo=UTC)
        try:
            state = CacheState(self.state)
        except ValueError:
            state = CacheState.GONE
        return ClassCacheEntry(
            qid=self.qid,
            classes=tuple(json.loads(self.classes_json or "[]")),
            revision_id=self.revision_id,
            state=state,
            fetched_at=fetched,
        )


async def get_class_entries(
    session: AsyncSession, qids: Iterable[str] | None = None
) -> dict[str, ClassCacheEntry]:
    """The cache rows for ``qids``, or every row when ``qids`` is ``None``."""
    if qids is None:
        rows = (await session.execute(select(WikidataClassRow))).scalars().all()
        return {row.qid: row.to_model() for row in rows}
    wanted = sorted(set(qids))
    found: dict[str, ClassCacheEntry] = {}
    for start in range(0, len(wanted), _BATCH):
        chunk = wanted[start : start + _BATCH]
        stmt = select(WikidataClassRow).where(WikidataClassRow.qid.in_(chunk))
        for row in (await session.execute(stmt)).scalars().all():
            found[row.qid] = row.to_model()
    return found


async def put_class_entry(session: AsyncSession, entry: ClassCacheEntry) -> None:
    """Write one item's row, replacing what was there.

    An upsert, so two sessions that write the same item (a resolution and the
    nightly fill) replace each other's row rather than fail on the key.
    """
    values = {
        "qid": entry.qid,
        "classes_json": json.dumps(list(entry.classes)),
        "revision_id": entry.revision_id,
        "state": entry.state.value,
        "fetched_at": entry.fetched_at,
    }
    dialect = session.get_bind().dialect.name
    insert = postgres_insert if dialect == "postgresql" else sqlite_insert
    stmt = insert(WikidataClassRow).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=[WikidataClassRow.qid],
        set_={k: v for k, v in values.items() if k != "qid"},
    )
    await session.execute(stmt)
    # The upsert bypasses the identity map; a row already loaded is refreshed.
    row = session.identity_map.get(session.identity_key(WikidataClassRow, entry.qid))
    if row is not None:
        await session.refresh(row)


async def touch_class_entry(session: AsyncSession, qid: str, fetched_at: datetime) -> None:
    """Move a row's fetch time after a refetch that found the same revision."""
    row = await session.get(WikidataClassRow, qid)
    if row is not None:
        row.fetched_at = fetched_at
        await session.flush()
