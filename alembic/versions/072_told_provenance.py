# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""What a session was told, and the told ladder's verdicts.

Two new tables, both additive:

- ``session_context_manifests``: the documents a session loaded (path and
  SHA-256) and its environment item, one row per harvest. A primary record,
  kept by ``db init --force``.
- ``told_verdicts``: each told rung's verdict on one (candidate, told sentence)
  pair, with both texts. Derived; a re-extraction writes it again.

No backfill: past sessions have no manifest.

Revision ID: 072
Revises: 071
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "072"
down_revision = "071"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "session_context_manifests",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("items", sa.Text(), nullable=False),
        sa.Column("recorded_by", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_session_context_manifests_session",
        "session_context_manifests",
        ["session_id", "recorded_at"],
    )
    op.create_table(
        "told_verdicts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("snapshot_id", sa.String(), nullable=False),
        sa.Column("rung", sa.String(length=96), nullable=False),
        sa.Column("verdict", sa.String(length=16), nullable=False),
        sa.Column("shadow", sa.Boolean(), nullable=False),
        sa.Column("teller_class", sa.String(length=16), nullable=False),
        sa.Column("teller_label", sa.String(length=64), nullable=False),
        sa.Column("told_by", sa.String(), nullable=False),
        sa.Column("candidate_text", sa.Text(), nullable=False),
        sa.Column("told_text", sa.Text(), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_told_verdicts_rung", "told_verdicts", ["rung", "shadow"])


def downgrade() -> None:
    op.drop_index("ix_told_verdicts_rung", table_name="told_verdicts")
    op.drop_table("told_verdicts")
    op.drop_index("ix_session_context_manifests_session", table_name="session_context_manifests")
    op.drop_table("session_context_manifests")
