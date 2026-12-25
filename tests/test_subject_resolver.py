# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Subject resolution refuses a particle or corpus-entry id as a subject name.

A belief that mentions another belief by id ("p-26e4eca9 entered the top 15")
named a record, and the resolver minted a bare local Subject for it. The list
resolvers now skip such a name and keep the belief; a deliberately named
subject (assignment, change, split) is refused with ``RecordIdSubjectError``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from particles.core.schema import Subject
from particles.ingest.subject_resolver import (
    RecordIdSubjectError,
    prefetch_subjects,
    resolve_subject,
    resolve_subjects,
    split_subject_resolving,
)
from particles.store.subject_store import find_by_name, insert_subject


async def test_resolve_subjects_skips_record_ids_and_keeps_the_rest(db_session: Any) -> None:
    ids = await resolve_subjects(
        db_session,
        ["p-26e4eca9", "Lincoln cent", "26e4eca9-1234-4abc-8def-0123456789ab", "4a1ad1db"],
    )
    assert len(ids) == 1
    assert await find_by_name(db_session, "p-26e4eca9") is None
    assert await find_by_name(db_session, "4a1ad1db") is None
    found = await find_by_name(db_session, "Lincoln cent")
    assert found is not None and ids == [found.id]


async def test_an_existing_fake_subject_is_not_linked_again(db_session: Any) -> None:
    # The store already holds a Subject minted before the guard: new beliefs
    # must not keep accreting onto it.
    await insert_subject(db_session, Subject(canonical_name="p-26e4eca9", asserted_by="old"))
    await db_session.flush()
    assert await resolve_subjects(db_session, ["p-26e4eca9"]) == []


async def test_resolve_subject_refuses_a_named_record_id(db_session: Any) -> None:
    with pytest.raises(RecordIdSubjectError, match="not a subject name"):
        await resolve_subject(db_session, " p-26e4eca9 ")
    assert issubclass(RecordIdSubjectError, ValueError)


async def test_prefetch_skips_record_ids(db_session: Any) -> None:
    gathered = await prefetch_subjects(db_session, ["p-26e4eca9"])
    assert gathered.known_ids == []
    assert not gathered.answers.ledger


async def test_split_refuses_a_record_id_new_name(db_session: Any) -> None:
    source = Subject(canonical_name="Lincoln cent", asserted_by="t")
    await insert_subject(db_session, source)
    await db_session.flush()
    with pytest.raises(RecordIdSubjectError):
        await split_subject_resolving(
            db_session,
            source_id=source.id,
            particle_ids=["x"],
            new_name="p-26e4eca9",
            new_external_id=None,
            asserted_by="operator",
        )


@pytest.fixture
def gate_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn the subject gate off. Requested before ``db_session``, because
    ``reset_config()`` disposes the store a session was opened on."""
    from particles.config import reset_config

    cfg = tmp_path / "config.yaml"
    cfg.write_text("subject_gate:\n  enabled: false\n")
    monkeypatch.setenv("PARTICLES_CONFIG", str(cfg))
    reset_config()


async def test_extraction_drops_record_id_subjects_with_the_gate_off(
    gate_off: None, db_session: Any
) -> None:
    """The pipeline backstop: no gate configuration lets a record id through."""
    from particles import embeddings as ep
    from particles.config import get_config
    from particles.core.schema import Mutability
    from particles.corpus.deposit import deposit_text_versioned
    from particles.ingest.pipeline import extract_snapshot
    from particles.llm import set_client
    from tests._client_fixtures import stream_via_create

    assert not get_config().subject_gate.enabled

    reply = json.dumps(
        [
            {
                "content": "On 2026-07-18, p-8995a1a9 and p-c324f95f entered the top 15.",
                "subjects": ["p-8995a1a9", "Baseline top-15", "c324f95f"],
                "confidence_value": 0.9,
                "uncertainty_nature": "EPISTEMIC",
            }
        ]
    )

    class _Client:
        def __init__(self) -> None:
            self.messages = MagicMock()
            self.messages.create = MagicMock(side_effect=self._create)
            stream_via_create(self)

        def _create(self, *_a: Any, **_kw: Any) -> Any:
            content = MagicMock()
            content.text = reply
            resp = MagicMock()
            resp.content = [content]
            return resp

    model = MagicMock()
    model.encode = MagicMock(return_value=[[0.1, 0.2, 0.3, 0.4]])
    original = ep._embedding_model
    ep.set_embedding_model(model)
    set_client(_Client())
    try:
        entry_id, snapshot_id, _same = await deposit_text_versioned(
            db_session,
            text="The baseline top-15 changed on 2026-07-18.",
            uri_r="file:///tmp/top15.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.APPEND_ONLY,
        )
        await db_session.commit()
        [particle] = await extract_snapshot(db_session, entry_id, snapshot_id)
        await db_session.commit()
    finally:
        ep.set_embedding_model(original)
        set_client(None)

    kept = await find_by_name(db_session, "Baseline top-15")
    assert kept is not None
    assert particle.subject_ids == [kept.id]
    assert await find_by_name(db_session, "p-8995a1a9") is None
    assert await find_by_name(db_session, "c324f95f") is None
