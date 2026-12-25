# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Room for a model reading's stamp in an owner label set's tag.

An owner label's row carries its label set as the row's version, in
``probe_verdicts.prompt_hash``: ``subject/audits/bar``. For the per-claim
episode question the subject is a stored reading's stamp, which names the
prompt and the model that served it
(``prompt.episode@<digest>~<provider>:<model>``), and with the verdict and the
bar that is longer than the 64 characters the column was declared with. The
column widens to 128; no value changes.

Revision ID: 068
Revises: 067
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "068"
down_revision = "067"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("probe_verdicts") as batch:
        batch.alter_column(
            "prompt_hash",
            existing_type=sa.String(length=64),
            type_=sa.String(length=128),
            existing_nullable=False,
        )


def downgrade() -> None:
    longer = op.get_bind().execute(
        sa.text("SELECT COUNT(*) FROM probe_verdicts WHERE LENGTH(prompt_hash) > 64")
    )
    count = longer.scalar_one()
    if count:
        raise RuntimeError(
            f"{count} probe_verdicts row(s) carry a version longer than 64 characters "
            "(owner label sets recorded since revision 068); a downgrade would not hold them"
        )
    with op.batch_alter_table("probe_verdicts") as batch:
        batch.alter_column(
            "prompt_hash",
            existing_type=sa.String(length=128),
            type_=sa.String(length=64),
            existing_nullable=False,
        )
