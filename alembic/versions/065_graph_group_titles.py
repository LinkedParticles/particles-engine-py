# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Written titles of overview groups.

Creates ``graph_group_titles``: one row per title a model wrote for one group
of one subject's neighbourhood. It writes no rows. An upgraded store shows
captions as before until the consolidation cycle or ``particles graph titles``
writes a title.

Revision ID: 065
Revises: 064
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "065"
down_revision = "064"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "graph_group_titles",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("anchor_subject_id", sa.String(), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("member_ids_json", sa.Text(), nullable=False),
        sa.Column("listed_ids_json", sa.Text(), nullable=False),
        sa.Column("basis_particle_ids_json", sa.Text(), nullable=False),
        sa.Column("provider_model", sa.String(), nullable=False),
        sa.Column("prompt_version", sa.String(), nullable=False),
        sa.Column("written_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_graph_group_titles_anchor_subject_id", "graph_group_titles", ["anchor_subject_id"]
    )


def downgrade() -> None:
    op.drop_index("ix_graph_group_titles_anchor_subject_id", table_name="graph_group_titles")
    op.drop_table("graph_group_titles")
