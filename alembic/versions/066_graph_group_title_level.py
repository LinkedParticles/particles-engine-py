# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A level on a written group title.

Adds ``graph_group_titles.level``: 1 for a title of a group of a subject's
neighbourhood, 2 for a title of a group inside one of those. Every existing
row is a title of the first level, which the server default gives it. The
column is additive: an older SDK's insert names no level and stores 1.

The downgrade deletes the second-level rows before it drops the column. Left
in place they would be matched against first-level groups, which is the
mismatch the level exists to prevent. Deleting them loses their spend and
nothing else.

Revision ID: 066
Revises: 065
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "066"
down_revision = "065"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "graph_group_titles",
        sa.Column("level", sa.Integer(), nullable=False, server_default="1"),
    )


def downgrade() -> None:
    op.execute("DELETE FROM graph_group_titles WHERE level <> 1")
    with op.batch_alter_table("graph_group_titles") as batch_op:
        batch_op.drop_column("level")
