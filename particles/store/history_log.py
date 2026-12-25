# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The history log: in what order the store learned each change.

``history_log`` holds one append-only row per change a reader needs to follow
beliefs, subjects and operator decisions. On SQLite, triggers on
``particles``, ``particle_subjects``, ``subjects`` and ``operator_events``
write it, so every writing process is seen whatever code path wrote the row:

========================================  ===================  =============================
Change                                    ``kind``             ``value_json``
========================================  ===================  =============================
INSERT on ``particles``                   ``asserted``         ``asserted_by``,
                                                               ``asserted_at``,
                                                               ``supersedes``,
                                                               ``born_retired``,
                                                               ``source_entry_id``
INSERT of a non-ACTIVE row, or UPDATE of  ``status_changed``   ``status``, ``reason``,
``status`` / ``retired_at``                                    ``retired_at``
UPDATE of ``supersedes``                  ``pointer_set``      ``supersedes``
DELETE on ``particles``                   ``deleted``          none
INSERT / DELETE on ``particle_subjects``  ``linked`` /         none
                                          ``unlinked``
INSERT on ``subjects``                    ``subject_created``  ``name``
UPDATE of ``canonical_name``              ``renamed``          ``old``, ``new``
DELETE on ``subjects``                    ``subject_deleted``  none
INSERT on ``operator_events``             ``operator_event``   ``type``
========================================  ===================  =============================

An operator event's refs are written after its row, in their own table, so a
trigger on ``operator_events`` cannot see them. They are immutable ids, and the
feed reads them beside the row (:func:`read_history`); the log never copies an
event's payload, which can hold text.

``recorded_at`` is ``max(now, the previous row's recorded_at)``: an ordering
time that never decreases, not an audit time. A fact's own time is in the
row's value or in the record it names.

Nothing deletes or edits a row, with one exception: an operator purge of
orphan Subjects (``particles corpus delete``, ``particles corpus
prune-orphans``) nulls the names in the ``subject_created`` and ``renamed``
rows of each Subject it removes (:func:`redact_subject_names`).
Nothing reads the log to decide anything about a belief.

The triggers exist on SQLite only. On another backend the table is created and
stays empty, and :func:`history_installed` reports ``False``. Migration 069
carries its own frozen copy of :data:`HISTORY_DDL` and the one-time backfill;
a test checks the two DDL copies agree.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel
from sqlalchemy import DateTime, Integer, String, Text, bindparam, event, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.db import Base
from particles.store.event_store import OperatorEventRefRow, OperatorEventRow

__all__ = [
    "HISTORY_DDL",
    "HISTORY_TRIGGERS",
    "PRESERVED_TABLES",
    "HistoryChange",
    "HistoryLogRow",
    "history_installed",
    "install_history",
    "read_history",
    "redact_subject_names",
]

#: Kept by ``db init --force``: the log is a primary record, and its triggers
#: record the rebuild's deletions as rows of their own.
PRESERVED_TABLES = frozenset({"history_log"})

#: The trigger names, which :func:`history_installed` checks for.
HISTORY_TRIGGERS = (
    "trg_history_particles_insert",
    "trg_history_particles_status",
    "trg_history_particles_pointer",
    "trg_history_particles_delete",
    "trg_history_particle_subjects_insert",
    "trg_history_particle_subjects_update",
    "trg_history_particle_subjects_delete",
    "trg_history_subjects_insert",
    "trg_history_subjects_rename",
    "trg_history_subjects_delete",
    "trg_history_operator_events_insert",
)

#: ``recorded_at`` for a new row: now, in the store's datetime text format
#: (microseconds, UTC), or the previous row's time if that is later.
_RECORDED_AT = (
    "max(strftime('%Y-%m-%d %H:%M:%f', 'now') || '000', "
    "coalesce((SELECT recorded_at FROM history_log ORDER BY seq DESC LIMIT 1), ''))"
)

_INSERT = (
    "INSERT INTO history_log (recorded_at, kind, particle_id, subject_id, event_id, value_json)"
)

_STATUS_VALUE = (
    "json_object('status', NEW.status, 'reason', NEW.status_reason, 'retired_at', NEW.retired_at)"
)

#: The DDL that installs the log's triggers on SQLite, in order. Idempotent
#: (``IF NOT EXISTS``). Migration 069 carries its own frozen copy.
HISTORY_DDL = (
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_insert "
    "AFTER INSERT ON particles BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'asserted', NEW.id, NULL, NULL, "
    "json_object('asserted_by', NEW.asserted_by, 'asserted_at', NEW.asserted_at, "
    "'supersedes', NEW.supersedes, "
    "'born_retired', json(CASE WHEN NEW.born_retired THEN 'true' ELSE 'false' END), "
    "'source_entry_id', CASE WHEN json_extract(NEW.provenance_json, '$[0].type') = 'SOURCE' "
    "THEN json_extract(NEW.provenance_json, '$[0].corpus_entry_id') END)); "
    f"{_INSERT} SELECT {_RECORDED_AT}, 'status_changed', NEW.id, NULL, NULL, {_STATUS_VALUE} "
    "WHERE NEW.status IS NOT 'ACTIVE'; "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_status "
    "AFTER UPDATE OF status, retired_at ON particles "
    "WHEN OLD.status IS NOT NEW.status OR OLD.retired_at IS NOT NEW.retired_at BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'status_changed', NEW.id, NULL, NULL, {_STATUS_VALUE}); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_pointer "
    "AFTER UPDATE OF supersedes ON particles "
    "WHEN OLD.supersedes IS NOT NEW.supersedes BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'pointer_set', NEW.id, NULL, NULL, "
    "json_object('supersedes', NEW.supersedes)); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_delete "
    "AFTER DELETE ON particles BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'deleted', OLD.id, NULL, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particle_subjects_insert "
    "AFTER INSERT ON particle_subjects BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'linked', NEW.particle_id, NEW.subject_id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particle_subjects_update "
    "AFTER UPDATE ON particle_subjects "
    "WHEN OLD.particle_id IS NOT NEW.particle_id OR OLD.subject_id IS NOT NEW.subject_id BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'unlinked', OLD.particle_id, OLD.subject_id, NULL, NULL); "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'linked', NEW.particle_id, NEW.subject_id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particle_subjects_delete "
    "AFTER DELETE ON particle_subjects BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'unlinked', OLD.particle_id, OLD.subject_id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_subjects_insert "
    "AFTER INSERT ON subjects BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'subject_created', NULL, NEW.id, NULL, "
    "json_object('name', NEW.canonical_name)); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_subjects_rename "
    "AFTER UPDATE OF canonical_name ON subjects "
    "WHEN OLD.canonical_name IS NOT NEW.canonical_name BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'renamed', NULL, NEW.id, NULL, "
    "json_object('old', OLD.canonical_name, 'new', NEW.canonical_name)); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_subjects_delete "
    "AFTER DELETE ON subjects BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'subject_deleted', NULL, OLD.id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_operator_events_insert "
    "AFTER INSERT ON operator_events BEGIN "
    f"{_INSERT} VALUES ({_RECORDED_AT}, 'operator_event', NULL, NULL, NEW.event_id, "
    "json_object('type', NEW.event_type)); "
    "END",
)


class HistoryLogRow(Base):
    """One change the store recorded (see the module docstring). Append-only.

    ``seq`` is an ``INTEGER PRIMARY KEY AUTOINCREMENT``: SQLite never reuses a
    value, even one whose row was deleted, so a cursor stays valid by the
    table's own definition. ``recorded_at`` is UTC.
    """

    __tablename__ = "history_log"
    __table_args__ = {"sqlite_autoincrement": True}

    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    particle_id: Mapped[str | None] = mapped_column(String, nullable=True)
    subject_id: Mapped[str | None] = mapped_column(String, nullable=True)
    event_id: Mapped[str | None] = mapped_column(String, nullable=True)
    value_json: Mapped[str | None] = mapped_column(Text, nullable=True)


def install_history(sync_connection: Any) -> None:
    """Install the log's triggers on a SQLite connection. Idempotent.

    Expects ``history_log`` and the four watched tables to exist. Enters no
    existing state: the one-time backfill is migration 069's.
    """
    for statement in HISTORY_DDL:
        sync_connection.exec_driver_sql(statement)


_WATCHED = frozenset(
    {"history_log", "particles", "particle_subjects", "subjects", "operator_events"}
)


def _install_after_create(target: Any, connection: Any, **kw: Any) -> None:
    # ``create_all`` (the unit suite, ``db init`` before Alembic stamps) gets
    # the same triggers a migrated store has.
    if connection.dialect.name != "sqlite":
        return
    names = {t.name for t in kw.get("tables") or target.sorted_tables}
    if names >= _WATCHED:
        install_history(connection)


event.listen(Base.metadata, "after_create", _install_after_create)


async def history_installed(session: AsyncSession) -> bool:
    """True when this store is SQLite and every history trigger exists."""
    if session.get_bind().dialect.name != "sqlite":
        return False
    query = text(
        "SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN :names"
    ).bindparams(bindparam("names", expanding=True))
    installed: int = (await session.execute(query, {"names": list(HISTORY_TRIGGERS)})).scalar_one()
    return installed == len(HISTORY_TRIGGERS)


class HistoryChange(BaseModel):
    """One row of the feed."""

    seq: int
    recorded_at: datetime
    kind: str
    principal: str | None = None
    particle_id: str | None = None
    subject_id: str | None = None
    event_id: str | None = None
    value: dict[str, Any] | None = None


_REF_COLUMNS = (
    OperatorEventRefRow.event_id,
    OperatorEventRefRow.ref_kind,
    OperatorEventRefRow.ref_id,
)


async def read_history(session: AsyncSession, *, after: int, limit: int) -> list[HistoryChange]:
    """The rows with ``seq > after``, oldest first, at most ``limit``.

    ``principal`` is who made the change where the store records one: an
    ``asserted`` row's ``asserted_by`` and an ``operator_event`` row's actor.
    An ``operator_event`` row's value gains the event's refs, as
    ``[{"kind": ..., "id": ...}]``, read from ``operator_event_refs``.
    """
    rows = (
        await session.execute(
            select(HistoryLogRow)
            .where(HistoryLogRow.seq > after)
            .order_by(HistoryLogRow.seq)
            .limit(limit)
        )
    ).scalars()
    rows_list = list(rows)
    event_ids = [r.event_id for r in rows_list if r.event_id is not None]
    actors: dict[str, str] = {}
    refs: dict[str, list[dict[str, str]]] = {}
    if event_ids:
        for event_id, actor in await session.execute(
            select(OperatorEventRow.event_id, OperatorEventRow.actor).where(
                OperatorEventRow.event_id.in_(event_ids)
            )
        ):
            actors[event_id] = actor
        for event_id, ref_kind, ref_id in await session.execute(
            select(
                OperatorEventRefRow.event_id,
                OperatorEventRefRow.ref_kind,
                OperatorEventRefRow.ref_id,
            )
            .where(OperatorEventRefRow.event_id.in_(event_ids))
            .order_by(
                OperatorEventRefRow.event_id,
                OperatorEventRefRow.ref_kind,
                OperatorEventRefRow.ref_id,
            )
        ):
            refs.setdefault(event_id, []).append({"kind": ref_kind, "id": ref_id})
    changes: list[HistoryChange] = []
    for row in rows_list:
        value: dict[str, Any] | None = json.loads(row.value_json) if row.value_json else None
        principal: str | None = None
        if row.kind == "asserted" and value is not None:
            principal = value.get("asserted_by")
        elif row.kind == "operator_event" and row.event_id is not None:
            principal = actors.get(row.event_id)
            value = {**(value or {}), "refs": refs.get(row.event_id, [])}
        recorded_at = row.recorded_at
        if recorded_at.tzinfo is None:
            recorded_at = recorded_at.replace(tzinfo=UTC)
        changes.append(
            HistoryChange(
                seq=row.seq,
                recorded_at=recorded_at,
                kind=row.kind,
                principal=principal,
                particle_id=row.particle_id,
                subject_id=row.subject_id,
                event_id=row.event_id,
                value=value,
            )
        )
    return changes


async def redact_subject_names(session: AsyncSession, subject_ids: Iterable[str]) -> None:
    """Null the names in the log rows of Subjects an orphan purge removed.

    The one write to an existing log row. The only caller is
    ``operations/corpus_delete.purge_orphan_subjects``, which both operator
    purges run (``corpus delete`` and ``corpus prune-orphans``), in the purge's
    own transaction. Only the name fields of ``subject_created`` and ``renamed``
    rows change; every other field of every row stays. Does not commit.
    """
    ids = sorted(set(subject_ids))
    if not ids or session.get_bind().dialect.name != "sqlite":
        return
    statement = text(
        "UPDATE history_log SET value_json = CASE kind "
        "WHEN 'subject_created' THEN json_set(value_json, '$.name', NULL) "
        "ELSE json_set(value_json, '$.old', NULL, '$.new', NULL) END "
        "WHERE kind IN ('subject_created', 'renamed') AND subject_id IN :ids"
    ).bindparams(bindparam("ids", expanding=True))
    await session.execute(statement, {"ids": ids})
