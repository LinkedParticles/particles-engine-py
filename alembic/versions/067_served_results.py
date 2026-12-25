# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Record what a query or an MCP read served.

Four new tables. ``served_results`` holds one append-only row per query result
or opened belief that a surface handed to a reader. ``served_beliefs`` holds
that result's beliefs, one row each, indexed by time and belief so that a
reader can ask which beliefs were served inside a window without opening a
result. ``served_questions`` holds the question text where the operator keeps
it, apart from the row so that removing it edits no served row.
``ranking_configs`` holds each distinct ranking configuration once, under its
digest. All four are primary records, and no rebuild path clears them. No
backfill: no past read can be reconstructed.

Revision ID: 067
Revises: 066
"""

import sqlalchemy as sa

from alembic import op

revision = "067"
down_revision = "066"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "served_results",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("served_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("surface", sa.String(length=32), nullable=False),
        sa.Column("session_id", sa.String(), nullable=True),
        sa.Column("project_key", sa.String(), nullable=False),
        sa.Column("observer_scope_applied", sa.Boolean(), nullable=False),
        sa.Column("retrieved", sa.Integer(), nullable=False),
        sa.Column("refused", sa.Boolean(), nullable=False),
        sa.Column("max_similarity", sa.Float(), nullable=True),
        sa.Column("result_chars", sa.Integer(), nullable=False),
        sa.Column("question_chars", sa.Integer(), nullable=True),
        sa.Column("ranking_digest", sa.String(), nullable=True),
        sa.Column("recorded_by", sa.String(), nullable=True),
    )
    op.create_index("ix_served_results_session", "served_results", ["session_id", "served_at"])
    op.create_index("ix_served_results_time", "served_results", ["served_at"])
    op.create_table(
        "served_beliefs",
        sa.Column("result_id", sa.Integer(), primary_key=True),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column("particle_id", sa.String(), nullable=False),
        sa.Column("served_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("shown_as", sa.String(length=8), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=True),
        sa.Column("effective_confidence", sa.Float(), nullable=True),
        sa.Column("contested_bases", sa.Text(), nullable=False, server_default="[]"),
    )
    op.create_index("ix_served_beliefs_time_belief", "served_beliefs", ["served_at", "particle_id"])
    op.create_table(
        "served_questions",
        sa.Column("result_id", sa.Integer(), primary_key=True),
        sa.Column("served_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("filters", sa.Text(), nullable=False, server_default="{}"),
    )
    op.create_index("ix_served_questions_time", "served_questions", ["served_at"])
    op.create_table(
        "ranking_configs",
        sa.Column("digest", sa.String(), primary_key=True),
        sa.Column("settings", sa.Text(), nullable=False),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("ranking_configs")
    op.drop_index("ix_served_questions_time", table_name="served_questions")
    op.drop_table("served_questions")
    op.drop_index("ix_served_beliefs_time_belief", table_name="served_beliefs")
    op.drop_table("served_beliefs")
    op.drop_index("ix_served_results_time", table_name="served_results")
    op.drop_index("ix_served_results_session", table_name="served_results")
    op.drop_table("served_results")
