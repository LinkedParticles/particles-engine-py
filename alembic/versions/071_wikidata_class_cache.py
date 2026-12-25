# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The Wikidata class cache.

Creates ``wikidata_class_cache``: one row per Wikidata item, holding its
truthy instance-of values, its revision id, whether it still stands, and when
it was fetched. It writes no rows. An upgraded store shows no Wikidata class
until the fill (``particles subjects fill-classes`` or the consolidation
pass) runs.

Revision ID: 071
Revises: 070
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "071"
down_revision = "070"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "wikidata_class_cache",
        sa.Column("qid", sa.String(), primary_key=True),
        sa.Column("classes_json", sa.Text(), nullable=False),
        sa.Column("revision_id", sa.Integer(), nullable=True),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("wikidata_class_cache")
