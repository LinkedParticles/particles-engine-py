# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The history log: in what order the store learned each change.

One new table, ``history_log``, with one append-only row per change to
beliefs, subject links, subjects and operator events, written by SQLite
triggers so every writing process is seen. ``particles.store.history_log``
documents the kinds and their values.

**The one-time backfill** enters the store's existing state once, in the same
transaction and before the triggers exist, merged into one sequence by each
fact's own time:

- assertions by ``asserted_at``;
- every current Subject as ``subject_created`` with its current name, at its
  ``created_at``;
- current subject links at the later of the subject's ``created_at`` and the
  belief's ``asserted_at``;
- every non-ACTIVE belief as ``status_changed`` at its ``retired_at``;
- operator events by ``occurred_at``.

Ties go by kind (assertion, subject, link, retirement, event) and then id. A
fact dated after the migration's start is clamped to that start and placed at
the end. Non-ACTIVE beliefs with no ``retired_at`` are placed at the end too,
at the latest backfilled time, so two copies of one store with no fact dated
after either migration backfill identical logs. A row's value carries the
fact's own stored time, exactly as the live triggers write it.

The backfill cannot replay what the store never kept: links and names enter as
they stand now.

The trigger DDL is frozen here. ``particles.store.history_log.HISTORY_DDL`` is
the copy ``create_all`` uses; ``tests/test_history_log.py`` checks the two
agree. On a backend other than SQLite the table is created and stays empty.

``downgrade()`` drops the triggers and the table.

Revision ID: 069
Revises: 068
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa

from alembic import op

revision = "069"
down_revision = "068"
branch_labels = None
depends_on = None

_TRIGGERS = (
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

_RT = (
    "max(strftime('%Y-%m-%d %H:%M:%f', 'now') || '000', "
    "coalesce((SELECT recorded_at FROM history_log ORDER BY seq DESC LIMIT 1), ''))"
)
_INS = "INSERT INTO history_log (recorded_at, kind, particle_id, subject_id, event_id, value_json)"
_STATUS = (
    "json_object('status', NEW.status, 'reason', NEW.status_reason, 'retired_at', NEW.retired_at)"
)
_ASSERTED = (
    "json_object('asserted_by', NEW.asserted_by, 'asserted_at', NEW.asserted_at, "
    "'supersedes', NEW.supersedes, "
    "'born_retired', json(CASE WHEN NEW.born_retired THEN 'true' ELSE 'false' END), "
    "'source_entry_id', CASE WHEN json_extract(NEW.provenance_json, '$[0].type') = 'SOURCE' "
    "THEN json_extract(NEW.provenance_json, '$[0].corpus_entry_id') END)"
)

_HISTORY_DDL = (
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_insert "
    "AFTER INSERT ON particles BEGIN "
    f"{_INS} VALUES ({_RT}, 'asserted', NEW.id, NULL, NULL, {_ASSERTED}); "
    f"{_INS} SELECT {_RT}, 'status_changed', NEW.id, NULL, NULL, {_STATUS} "
    "WHERE NEW.status IS NOT 'ACTIVE'; "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_status "
    "AFTER UPDATE OF status, retired_at ON particles "
    "WHEN OLD.status IS NOT NEW.status OR OLD.retired_at IS NOT NEW.retired_at BEGIN "
    f"{_INS} VALUES ({_RT}, 'status_changed', NEW.id, NULL, NULL, {_STATUS}); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_pointer "
    "AFTER UPDATE OF supersedes ON particles "
    "WHEN OLD.supersedes IS NOT NEW.supersedes BEGIN "
    f"{_INS} VALUES ({_RT}, 'pointer_set', NEW.id, NULL, NULL, "
    "json_object('supersedes', NEW.supersedes)); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particles_delete "
    "AFTER DELETE ON particles BEGIN "
    f"{_INS} VALUES ({_RT}, 'deleted', OLD.id, NULL, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particle_subjects_insert "
    "AFTER INSERT ON particle_subjects BEGIN "
    f"{_INS} VALUES ({_RT}, 'linked', NEW.particle_id, NEW.subject_id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particle_subjects_update "
    "AFTER UPDATE ON particle_subjects "
    "WHEN OLD.particle_id IS NOT NEW.particle_id OR OLD.subject_id IS NOT NEW.subject_id BEGIN "
    f"{_INS} VALUES ({_RT}, 'unlinked', OLD.particle_id, OLD.subject_id, NULL, NULL); "
    f"{_INS} VALUES ({_RT}, 'linked', NEW.particle_id, NEW.subject_id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_particle_subjects_delete "
    "AFTER DELETE ON particle_subjects BEGIN "
    f"{_INS} VALUES ({_RT}, 'unlinked', OLD.particle_id, OLD.subject_id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_subjects_insert "
    "AFTER INSERT ON subjects BEGIN "
    f"{_INS} VALUES ({_RT}, 'subject_created', NULL, NEW.id, NULL, "
    "json_object('name', NEW.canonical_name)); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_subjects_rename "
    "AFTER UPDATE OF canonical_name ON subjects "
    "WHEN OLD.canonical_name IS NOT NEW.canonical_name BEGIN "
    f"{_INS} VALUES ({_RT}, 'renamed', NULL, NEW.id, NULL, "
    "json_object('old', OLD.canonical_name, 'new', NEW.canonical_name)); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_subjects_delete "
    "AFTER DELETE ON subjects BEGIN "
    f"{_INS} VALUES ({_RT}, 'subject_deleted', NULL, OLD.id, NULL, NULL); "
    "END",
    "CREATE TRIGGER IF NOT EXISTS trg_history_operator_events_insert "
    "AFTER INSERT ON operator_events BEGIN "
    f"{_INS} VALUES ({_RT}, 'operator_event', NULL, NULL, NEW.event_id, "
    "json_object('type', NEW.event_type)); "
    "END",
)

# The backfill's value expressions are the triggers', with NEW. replaced by the
# table alias, so a backfilled row's value is what a live write would record.
_BACKFILL_ASSERTED = _ASSERTED.replace("NEW.", "p.")
_BACKFILL_STATUS = _STATUS.replace("NEW.", "p.")

# Tie order within one time: assertion, subject, link, retirement, event.
_RANK = {
    "asserted": 0,
    "subject_created": 1,
    "linked": 2,
    "status_changed": 3,
    "operator_event": 4,
}

_FORMAT = "%Y-%m-%d %H:%M:%S.%f"


def _normal(value: Any) -> str | None:
    """A stored datetime as the store's UTC text form, or ``None`` if absent or unparsable."""
    if value is None:
        return None
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except ValueError:
        # A time the store holds in a form that will not parse is entered as
        # undated, at the end, rather than failing the migration.
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed.strftime(_FORMAT)


def _backfill(bind: Any, start: str) -> int:
    """Enter the store's existing state once, in fact-time order. Returns the row count.

    ``start`` is the migration's start in the store's text form. Each fact is
    ``(time, kind, particle_id, subject_id, event_id, value_json, tie_id)``;
    ``time`` is ``None`` for an undated retirement.
    """
    facts: list[tuple[str | None, str, str | None, str | None, str | None, str | None, str]] = []
    for pid, asserted_at, value in bind.exec_driver_sql(
        f"SELECT p.id, p.asserted_at, {_BACKFILL_ASSERTED} FROM particles p"
    ):
        facts.append((_normal(asserted_at), "asserted", pid, None, None, value, pid))
    for sid, created_at, name in bind.exec_driver_sql(
        "SELECT id, created_at, json_object('name', canonical_name) FROM subjects"
    ):
        facts.append((_normal(created_at), "subject_created", None, sid, None, name, sid))
    for pid, sid, s_created, p_asserted in bind.exec_driver_sql(
        "SELECT ps.particle_id, ps.subject_id, s.created_at, p.asserted_at "
        "FROM particle_subjects ps "
        "LEFT JOIN subjects s ON s.id = ps.subject_id "
        "LEFT JOIN particles p ON p.id = ps.particle_id"
    ):
        times = [t for t in (_normal(s_created), _normal(p_asserted)) if t is not None]
        facts.append(
            (max(times) if times else None, "linked", pid, sid, None, None, f"{pid}\x00{sid}")
        )
    for pid, retired_at, value in bind.exec_driver_sql(
        f"SELECT p.id, p.retired_at, {_BACKFILL_STATUS} FROM particles p "
        "WHERE p.status IS NOT 'ACTIVE'"
    ):
        facts.append((_normal(retired_at), "status_changed", pid, None, None, value, pid))
    for eid, occurred_at, value in bind.exec_driver_sql(
        "SELECT event_id, occurred_at, json_object('type', event_type) FROM operator_events"
    ):
        facts.append((_normal(occurred_at), "operator_event", None, None, eid, value, eid))

    # Dated facts in their own order; facts dated past the start, then undated
    # retirements, at the end. Undated rows take the latest backfilled time, a
    # function of the stored rows, so copies of one store agree.
    in_order = [f for f in facts if f[0] is not None and f[0] <= start]
    at_end = [f for f in facts if f[0] is None or f[0] > start]
    latest = max((f[0] for f in in_order if f[0] is not None), default=start)

    def key(fact: Any) -> tuple[str, int, str]:
        return (fact[0], _RANK[fact[1]], fact[6])

    rows: list[tuple[Any, ...]] = [(f[0], *f[1:6]) for f in sorted(in_order, key=key)]
    future = sorted((f for f in at_end if f[0] is not None), key=lambda f: (_RANK[f[1]], f[6]))
    undated = sorted((f for f in at_end if f[0] is None), key=lambda f: (_RANK[f[1]], f[6]))
    rows.extend((latest, *f[1:6]) for f in undated)
    rows.extend((start, *f[1:6]) for f in future)
    if rows:
        bind.exec_driver_sql(
            "INSERT INTO history_log "
            "(recorded_at, kind, particle_id, subject_id, event_id, value_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
    return len(rows)


def upgrade() -> None:
    start = datetime.now(UTC).replace(tzinfo=None).strftime(_FORMAT)
    op.create_table(
        "history_log",
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("particle_id", sa.String(), nullable=True),
        sa.Column("subject_id", sa.String(), nullable=True),
        sa.Column("event_id", sa.String(), nullable=True),
        sa.Column("value_json", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("seq"),
        # AUTOINCREMENT: SQLite never hands out a seq it has used, even if the
        # top row were deleted, so a reader's cursor stays valid.
        sqlite_autoincrement=True,
    )
    bind = op.get_bind()
    if bind.dialect.name != "sqlite":
        return
    _backfill(bind, start)
    for statement in _HISTORY_DDL:
        op.execute(statement)


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        for name in _TRIGGERS:
            op.execute(f"DROP TRIGGER IF EXISTS {name}")
    op.drop_table("history_log")
