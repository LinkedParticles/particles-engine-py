# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Alembic 069: the history log's one-time backfill (acceptance 5).

Drives the real migration against populated file stores: the backfill is in
fact-time order, two copies of one store backfill identical logs, a fact dated
past the migration is clamped to its start and placed at the end without
pushing the live clock ahead, and the migration round-trips.
"""

from __future__ import annotations

import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic.config import Config

from alembic import command
from particles.db import alembic_paths

_COLUMNS = "seq, recorded_at, kind, particle_id, subject_id, event_id, value_json"


def _alembic(db: Path) -> Config:
    ini_path, script_location = alembic_paths()
    cfg = Config(str(ini_path))
    cfg.set_main_option("script_location", str(script_location))
    cfg.attributes["store_url"] = f"sqlite+aiosqlite:///{db}"
    return cfg


def _particle(conn: sqlite3.Connection, pid: str, asserted_at: str, **columns: object) -> None:
    values = {
        "id": pid,
        "content": f"claim {pid}",
        "confidence_value": 0.8,
        "confidence_calibration_source": "EXTRACTOR_DIRECT",
        "uncertainty_nature": "EPISTEMIC",
        "asserted_by": "test",
        "asserted_at": asserted_at,
        "status": "ACTIVE",
        "schema_version": "1.0.0",
        "particle_type": "CLAIM",
        "born_retired": 0,
        "provenance_json": f'[{{"type": "SOURCE", "corpus_entry_id": "entry-{pid}"}}]',
        **columns,
    }
    # Fill every other NOT NULL column with an empty value.
    for name, notnull, default in conn.execute(
        "SELECT name, \"notnull\", dflt_value FROM pragma_table_info('particles')"
    ).fetchall():
        if notnull and name not in values and default is None:
            values[name] = "[]" if name.endswith("_json") else ""
    names = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    conn.execute(f"INSERT INTO particles ({names}) VALUES ({marks})", list(values.values()))


def _seed(db: Path, *, future: bool = False) -> None:
    with sqlite3.connect(db) as conn:
        _particle(conn, "p2", "2026-03-01 00:00:00.000000")
        _particle(conn, "p1", "2026-01-01 00:00:00.000000")
        _particle(
            conn,
            "p3",
            "2026-02-01 00:00:00.000000",
            status="SUPERSEDED",
            retired_at="2026-04-01 00:00:00.000000",
        )
        _particle(conn, "p4", "2026-02-15 00:00:00.000000", status="RETRACTED")
        if future:
            _particle(conn, "p9", "2099-01-01 00:00:00.000000")
        conn.execute(
            "INSERT INTO subjects (id, canonical_name, aliases_json, external_ids_json, "
            "created_at, asserted_by, contributors_json) "
            "VALUES ('s1', 'A subject', '[]', '[]', '2026-02-10 00:00:00.000000', 'test', '[]')"
        )
        conn.execute("INSERT INTO particle_subjects VALUES ('p1', 's1'), ('p2', 's1')")
        conn.execute(
            "INSERT INTO operator_events (event_id, occurred_at, actor, event_type, payload) "
            "VALUES ('e1', '2026-02-20 00:00:00.000000', 'op', 'PARTICLE_RETRACTED', "
            '\'{"note": "never copied"}\')'
        )


def _log(db: Path) -> list[tuple[object, ...]]:
    with sqlite3.connect(db) as conn:
        return conn.execute(f"SELECT {_COLUMNS} FROM history_log ORDER BY seq").fetchall()


@pytest.fixture
def store(tmp_path: Path) -> Path:
    db = tmp_path / "store.db"
    command.upgrade(_alembic(db), "068")
    return db


def test_backfill_is_in_fact_time_order(store: Path) -> None:
    _seed(store)
    command.upgrade(_alembic(store), "069")
    rows = [(r[1], r[2], r[3] or r[4] or r[5]) for r in _log(store)]
    assert rows == [
        ("2026-01-01 00:00:00.000000", "asserted", "p1"),
        ("2026-02-01 00:00:00.000000", "asserted", "p3"),
        ("2026-02-10 00:00:00.000000", "subject_created", "s1"),
        # The link sorts at the later of the subject's and the belief's time.
        ("2026-02-10 00:00:00.000000", "linked", "p1"),
        ("2026-02-15 00:00:00.000000", "asserted", "p4"),
        ("2026-02-20 00:00:00.000000", "operator_event", "e1"),
        ("2026-03-01 00:00:00.000000", "asserted", "p2"),
        ("2026-03-01 00:00:00.000000", "linked", "p2"),
        ("2026-04-01 00:00:00.000000", "status_changed", "p3"),
        # The undated retirement comes last, at the latest backfilled time.
        ("2026-04-01 00:00:00.000000", "status_changed", "p4"),
    ]
    values = {r[2] + ":" + str(r[3] or r[4] or r[5]): r[6] for r in _log(store)}
    assert values["operator_event:e1"] == '{"type":"PARTICLE_RETRACTED"}'
    assert '"source_entry_id":"entry-p1"' in str(values["asserted:p1"])


def test_two_copies_backfill_identical_logs(store: Path, tmp_path: Path) -> None:
    _seed(store)
    copy = tmp_path / "copy.db"
    shutil.copy(store, copy)
    command.upgrade(_alembic(store), "069")
    command.upgrade(_alembic(copy), "069")
    assert _log(store) == _log(copy)
    assert len(_log(store)) == 10


def test_a_fact_dated_ahead_is_clamped_to_the_migration_start(store: Path) -> None:
    _seed(store, future=True)
    before = datetime.now(UTC).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S.%f")
    command.upgrade(_alembic(store), "069")
    after = datetime.now(UTC).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S.%f")
    rows = _log(store)
    last = rows[-1]
    assert (last[2], last[3]) == ("asserted", "p9")
    assert before <= str(last[1]) <= after
    # The fact's own time stays in its value.
    assert '"asserted_at":"2099-01-01 00:00:00.000000"' in str(last[6])

    # A live write after the migration is dated now, not in 2099.
    with sqlite3.connect(store) as conn:
        conn.execute(
            "INSERT INTO subjects (id, canonical_name, aliases_json, external_ids_json, "
            "created_at, asserted_by, contributors_json) "
            "VALUES ('s2', 'Live', '[]', '[]', '2026-12-01 00:00:00.000000', 'test', '[]')"
        )
    live = _log(store)[-1]
    assert live[2] == "subject_created"
    assert str(last[1]) <= str(live[1]) < "2099"


def test_a_deleted_top_seq_is_never_handed_out_again(store: Path) -> None:
    # AUTOINCREMENT makes the cursor guarantee structural: even if the top row
    # were deleted (nothing in the SDK does), its seq is not reused.
    _seed(store)
    command.upgrade(_alembic(store), "069")
    with sqlite3.connect(store) as conn:
        ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'history_log'"
        ).fetchone()[0]
        top = conn.execute("SELECT max(seq) FROM history_log").fetchone()[0]
        conn.execute("DELETE FROM history_log WHERE seq = ?", (top,))
        conn.execute(
            "INSERT INTO history_log (recorded_at, kind) VALUES ('2026-05-01 00:00:00.000000', 'x')"
        )
        after = conn.execute("SELECT max(seq) FROM history_log").fetchone()[0]
    assert "AUTOINCREMENT" in ddl
    assert after == top + 1


def test_round_trip(store: Path) -> None:
    _seed(store)
    command.upgrade(_alembic(store), "069")
    command.downgrade(_alembic(store), "068")
    with sqlite3.connect(store) as conn:
        left = conn.execute(
            "SELECT name FROM sqlite_master WHERE name = 'history_log' OR name LIKE 'trg_history%'"
        ).fetchall()
        particles = conn.execute("SELECT count(*) FROM particles").fetchone()
    assert left == []
    assert particles == (4,)
    command.upgrade(_alembic(store), "069")
    assert len(_log(store)) == 10


def test_an_unparsable_time_is_entered_undated_at_the_end(store: Path) -> None:
    _seed(store)
    with sqlite3.connect(store) as conn:
        _particle(conn, "p5", "not a time")
    command.upgrade(_alembic(store), "069")
    # Undated rows close the backfill, by kind then id, at the latest time.
    tail = [(r[1], r[2], r[3]) for r in _log(store)[-2:]]
    assert tail == [
        ("2026-04-01 00:00:00.000000", "asserted", "p5"),
        ("2026-04-01 00:00:00.000000", "status_changed", "p4"),
    ]
