# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the embedding-model marker + cosine mismatch guard.

Stored vectors carry the id of the model that produced them; the cosine query
path refuses to compare vectors across embedding spaces (a vector embedded
under model A is meaningless against a query embedded under model B). NULL is a
legacy row, grandfathered as the historical default. This mirrors the
schema_version guard.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles import embeddings as ep
from particles.core.schema import Confidence, Particle, UncertaintyNature
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.store.particle_store import (
    LEGACY_EMBEDDING_MODEL_ID,
    ParticleRow,
    count_active_particles_with_other_embedding_model,
    get_active_particles_with_embeddings,
    insert_particle,
)


def _make_particle() -> Particle:
    return Particle(
        id=str(uuid.uuid4()),
        content="A test claim about a thing.",
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
    )


class TestEmbeddingMarkerStamp:
    def test_from_model_stamps_current_id_when_embedding_present(self) -> None:
        row = ParticleRow.from_model(_make_particle(), embedding=[0.1, 0.2, 0.3])
        assert row.embedding_model_id == ep.get_embedding_model_id()

    def test_from_model_leaves_id_none_without_embedding(self) -> None:
        row = ParticleRow.from_model(_make_particle(), embedding=None)
        assert row.embedding_model_id is None


class TestCosineGuard:
    @pytest.mark.asyncio
    async def test_current_and_legacy_null_are_returned(self, db_session: AsyncSession) -> None:
        # Current-id row (stamped on write) + a legacy NULL row.
        await insert_particle(db_session, _make_particle(), embedding=[1.0, 0.0])
        legacy = _make_particle()
        await insert_particle(db_session, legacy, embedding=[0.0, 1.0])
        # Simulate a pre-marker row: NULL embedding_model_id.
        row = await db_session.get(ParticleRow, legacy.id)
        assert row is not None
        row.embedding_model_id = None
        await db_session.flush()

        out = await get_active_particles_with_embeddings(db_session)
        # Both returned: current id matches, NULL is grandfathered to the default.
        assert len(out) == 2

    @pytest.mark.asyncio
    async def test_mismatched_model_id_is_skipped(self, db_session: AsyncSession) -> None:
        good = _make_particle()
        await insert_particle(db_session, good, embedding=[1.0, 0.0])
        stale = _make_particle()
        await insert_particle(db_session, stale, embedding=[0.0, 1.0])
        row = await db_session.get(ParticleRow, stale.id)
        assert row is not None
        row.embedding_model_id = "some-other-embedding-model"
        await db_session.flush()

        out = await get_active_particles_with_embeddings(db_session)
        ids = {p.id for p, _ in out}
        assert good.id in ids
        assert stale.id not in ids  # skipped — different embedding space

    @pytest.mark.asyncio
    async def test_stale_finder_reports_mismatches(self, db_session: AsyncSession) -> None:
        current = ep.get_embedding_model_id()
        matching = _make_particle()
        await insert_particle(db_session, matching, embedding=[1.0, 0.0])
        stale = _make_particle()
        await insert_particle(db_session, stale, embedding=[0.0, 1.0])
        row = await db_session.get(ParticleRow, stale.id)
        assert row is not None
        row.embedding_model_id = "old-model"
        await db_session.flush()

        assert await count_active_particles_with_other_embedding_model(db_session, current) == 1

    @pytest.mark.asyncio
    async def test_legacy_null_is_stale_after_swap(self, db_session: AsyncSession) -> None:
        # A NULL row is grandfathered to LEGACY_EMBEDDING_MODEL_ID, so it counts
        # as stale once the current model differs from that default — the swap
        # case the guard exists to catch.
        legacy = _make_particle()
        await insert_particle(db_session, legacy, embedding=[1.0, 0.0])
        row = await db_session.get(ParticleRow, legacy.id)
        assert row is not None
        row.embedding_model_id = None
        await db_session.flush()

        count = count_active_particles_with_other_embedding_model
        assert await count(db_session, "a-new-embedding-model") == 1
        # ...but not stale against the legacy default itself.
        assert await count(db_session, LEGACY_EMBEDDING_MODEL_ID) == 0
