# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The records a reader of the history log needs beside it (§6).

The history log holds ids, never text. A reader that rebuilds
the store's pages from the log, as the git remote helper does, also needs
three kinds of record the log only names:

- each belief's claim text, its first wording, which is never edited
  (D1);
- each corpus entry's URI, which a commit message names;
- each operator event's type and time, and the payload keys the lineage
  routes read (ids only; ``core/lineage.py``). Never the event's free-text
  reason, to any caller: no commit carries one (§5), and
  ``GET /events`` serves it behind the operator gate.

:func:`read_history_records` returns them for one page of a range of the log
(``after < seq <= through``): the texts of the beliefs those rows assert, the
URIs of the sources they name, and the events they record. A page is capped in
rows, and a reader asks page by page over the rows its fetch read. A record the
store no longer holds, after a hard delete, is left out, which is how a reader
learns its content is gone (D1). It reads no observer scope, like the
feed it serves.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Any, TypeVar

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.lineage import LINEAGE_ROUTES
from particles.corpus.store import CorpusEntryRow
from particles.store.event_store import OperatorEventRow
from particles.store.history_log import HistoryLogRow
from particles.store.particle_store import ParticleRow

__all__ = [
    "LINEAGE_PAYLOAD_KEYS",
    "HistoryEventRecord",
    "HistoryRecords",
    "read_history_records",
]

#: For each event type a lineage route reads, the payload keys it reads. Only
#: these keys are served, so a reader without the operator gate learns the ids
#: a successor lookup needs and nothing else of the payload.
LINEAGE_PAYLOAD_KEYS: dict[str, frozenset[str]] = {}
for _route in LINEAGE_ROUTES.values():
    for _event in _route.events:
        LINEAGE_PAYLOAD_KEYS[_event.event_type] = LINEAGE_PAYLOAD_KEYS.get(
            _event.event_type, frozenset()
        ) | frozenset({_event.retired_key, *_event.successor_keys, *_event.when})

#: SQLite's bound-parameter ceiling is far above this; a chunk keeps each
#: ``IN`` list small whatever the build.
_CHUNK = 500

_T = TypeVar("_T")


class HistoryEventRecord(BaseModel):
    """What a reader of the log may know of one operator event."""

    event_type: str
    occurred_at: datetime
    #: The payload keys the lineage routes read, for a lineage event type; else empty.
    lineage: dict[str, Any] = Field(default_factory=dict)


class HistoryRecords(BaseModel):
    """The records found, keyed by id. A missing id is a record the store no longer holds."""

    particles: dict[str, str] = Field(default_factory=dict)
    entries: dict[str, str | None] = Field(default_factory=dict)
    events: dict[str, HistoryEventRecord] = Field(default_factory=dict)
    #: The ``seq`` to pass as ``after`` for the next page of the same range, or
    #: ``None`` when this page reached its end.
    next: int | None = None


def _chunks(ids: Iterable[_T]) -> Iterator[list[_T]]:
    unique = list(dict.fromkeys(ids))
    for start in range(0, len(unique), _CHUNK):
        yield unique[start : start + _CHUNK]


def _lineage(event_type: str, payload: dict[str, Any] | None) -> dict[str, Any]:
    keys = LINEAGE_PAYLOAD_KEYS.get(event_type)
    if not keys or not payload:
        return {}
    return {key: payload[key] for key in sorted(keys) if key in payload}


async def read_history_records(
    session: AsyncSession, *, after: int, through: int | None, limit: int
) -> HistoryRecords:
    """The claim texts, entry URIs and event records one page of a log range names.

    The range is ``after < seq <= through``, or every row after ``after``
    when ``through`` is ``None``. A page covers at most ``limit`` of the rows
    that name a record (assertions and operator events), oldest first;
    ``next`` says where the following page starts.
    """
    query = (
        select(
            HistoryLogRow.seq,
            HistoryLogRow.kind,
            HistoryLogRow.particle_id,
            HistoryLogRow.event_id,
            HistoryLogRow.value_json,
        )
        .where(HistoryLogRow.seq > after, HistoryLogRow.kind.in_(("asserted", "operator_event")))
        .order_by(HistoryLogRow.seq)
        .limit(limit + 1)
    )
    if through is not None:
        query = query.where(HistoryLogRow.seq <= through)
    page = list(await session.execute(query))
    next_after = page[limit - 1][0] if len(page) > limit else None
    particle_ids: list[str] = []
    entry_ids: list[str] = []
    event_ids: list[str] = []
    for _seq, kind, particle_id, event_id, value_json in page[:limit]:
        if kind == "operator_event":
            if event_id:
                event_ids.append(event_id)
            continue
        if particle_id:
            particle_ids.append(particle_id)
        source = json.loads(value_json).get("source_entry_id") if value_json else None
        if source:
            entry_ids.append(str(source))
    records = HistoryRecords(next=next_after)
    for chunk in _chunks(particle_ids):
        for pid, content in await session.execute(
            select(ParticleRow.id, ParticleRow.content).where(ParticleRow.id.in_(chunk))
        ):
            records.particles[pid] = content
    for chunk in _chunks(entry_ids):
        for entry_id, uri in await session.execute(
            select(CorpusEntryRow.entry_id, CorpusEntryRow.uri_r).where(
                CorpusEntryRow.entry_id.in_(chunk)
            )
        ):
            records.entries[entry_id] = uri
    for chunk in _chunks(event_ids):
        rows = (
            await session.execute(
                select(OperatorEventRow).where(OperatorEventRow.event_id.in_(chunk))
            )
        ).scalars()
        for row in rows:
            occurred = row.occurred_at
            if occurred.tzinfo is None:
                occurred = occurred.replace(tzinfo=UTC)
            records.events[row.event_id] = HistoryEventRecord(
                event_type=row.event_type,
                occurred_at=occurred,
                lineage=_lineage(row.event_type, row.payload),
            )
    return records
