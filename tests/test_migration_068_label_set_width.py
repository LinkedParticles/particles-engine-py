# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Alembic 068: the probe ledger's version column widens to hold a label set's tag.

The unit suite builds stores with ``create_all``. This drives the real
migration against a populated file store: the rows and the key index survive
the table's recreation in both directions, and the downgrade refuses a store
that holds a version the narrower column was not declared for.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from alembic.config import Config

from alembic import command
from particles.db import alembic_paths

_ROW = (
    "INSERT INTO probe_verdicts "
    "(probe_kind, prompt_hash, hash_a, hash_b, verdict, answer, model, recorded_at, "
    "rung, rung_verdict, shadow, temperature) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_OLD = (
    "contradiction",
    "h" * 16,
    "a" * 64,
    "b" * 64,
    1,
    None,
    "anthropic:m",
    "2026-12-01T10:00:00",
)
_LONG_TAG = "prompt.episode@b6b4f58649a6~anthropic:claude-sonnet-5-5/session_bound/withhold@1"


def _alembic(db: Path) -> Config:
    ini_path, script_location = alembic_paths()
    cfg = Config(str(ini_path))
    cfg.set_main_option("script_location", str(script_location))
    cfg.attributes["store_url"] = f"sqlite+aiosqlite:///{db}"
    return cfg


def _state(db: Path) -> tuple[list[dict[str, object]], list[str]]:
    """Every row by column name (the recreate may reorder columns) and the indexes."""
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM probe_verdicts ORDER BY id")]
        indexes = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'index' AND tbl_name = 'probe_verdicts' AND sql IS NOT NULL"
            )
        ]
    return rows, indexes


def _width(db: Path) -> str:
    with sqlite3.connect(db) as conn:
        columns = conn.execute("PRAGMA table_info(probe_verdicts)").fetchall()
    return next(str(c[2]) for c in columns if c[1] == "prompt_hash")


@pytest.fixture
def store(tmp_path: Path) -> Path:
    db = tmp_path / "store.db"
    command.upgrade(_alembic(db), "067")
    with sqlite3.connect(db) as conn:
        conn.execute(_ROW, (*_OLD, None, None, 0, None))
        conn.execute(_ROW, (*_OLD[:1], "v1", *_OLD[2:], "shape@1", "session_bound", 1, "none"))
    return db


def test_the_rows_and_the_index_survive_both_directions(store: Path) -> None:
    before = _state(store)
    assert len(before[0]) == 2 and before[1] == ["ix_probe_verdicts_key"]
    assert _width(store) == "VARCHAR(64)"

    command.upgrade(_alembic(store), "068")
    assert _state(store) == before and _width(store) == "VARCHAR(128)"

    command.downgrade(_alembic(store), "067")
    assert _state(store) == before and _width(store) == "VARCHAR(64)"


def test_the_downgrade_refuses_a_version_the_narrow_column_was_not_declared_for(
    store: Path,
) -> None:
    command.upgrade(_alembic(store), "068")
    with sqlite3.connect(store) as conn:
        conn.execute(
            _ROW,
            ("owner:episode", _LONG_TAG, "c" * 64, "", 1, None, "operator@1", "2026-12-12T10:00:00")
            + ("operator@1", "session_bound", 0, "none"),
        )
    held = _state(store)
    with pytest.raises(RuntimeError, match="longer than 64 characters"):
        command.downgrade(_alembic(store), "067")
    assert _state(store) == held and _width(store) == "VARCHAR(128)"
