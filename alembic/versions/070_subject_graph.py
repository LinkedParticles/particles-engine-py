# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The subject graph's snapshot and first-placement tables.

Two new tables, both additive:

- ``subject_graph_snapshots``: the ``stitch`` pass's nightly structural
  measurement, one row per run, the latest two kept. Derived; dropping it loses
  nothing a later run does not restore.
- ``subject_first_placements``: whether each subject was in the main body or
  on an island in the first snapshot after it was created. A primary record,
  written once and kept by ``db init --force``.

No backfill: a subject created before the pass first ran has no first
placement, so the tables start empty.

Revision ID: 070
Revises: 069
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "070"
down_revision = "069"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "subject_graph_snapshots",
        sa.Column("run_id", sa.String(), nullable=False),
        sa.Column("taken_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index("ix_subject_graph_snapshots_taken_at", "subject_graph_snapshots", ["taken_at"])
    op.create_table(
        "subject_first_placements",
        sa.Column("subject_id", sa.String(), nullable=False),
        sa.Column("run_id", sa.String(), nullable=False),
        sa.Column("placed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("placement", sa.String(length=16), nullable=False),
        sa.PrimaryKeyConstraint("subject_id"),
    )
    op.create_index(
        "ix_subject_first_placements_placed_at", "subject_first_placements", ["placed_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_subject_first_placements_placed_at", table_name="subject_first_placements")
    op.drop_table("subject_first_placements")
    op.drop_index("ix_subject_graph_snapshots_taken_at", table_name="subject_graph_snapshots")
    op.drop_table("subject_graph_snapshots")
