# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""A deposited file cannot change a policy the operator adopted (security review 2026-12-24-1, RE6).

The file declares its own type and name, so the name alone never moves what is in force.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from particles.api.app import _POLICY_SOURCE_TYPES
from particles.core.schema import SourceType
from particles.core.vocabulary import new_document
from particles.core.vocabulary_jsonld import dumps
from particles.corpus.deposit import deposit_file
from particles.corpus.store import get_entry
from particles.ingest.pipeline import extract_snapshot
from particles.operations.vocabulary import VocabularyError, adopt, import_document, unadopt
from particles.store.lens_store import adopt_lens, get_adopted_lenses, get_lens, unadopt_lens
from particles.store.vocabulary_store import get_adopted_documents


def _file(kind: SourceType, version: int, publisher: str) -> str:
    if kind == SourceType.TRUST_LENS_DEFINITION:
        return json.dumps(
            {
                "kind": "TrustLensDefinition",
                "name": "acme",
                "version": version,
                "publisher": publisher,
                "extractor_weights": {"general": version / 10},
            }
        )
    doc = new_document(
        name="acme", prefix="acme", namespace="https://acme.test/v#", publisher=publisher
    )
    return dumps(doc.model_copy(update={"version": version}))


async def _deposit(session: Any, path: Path, text: str, kind: SourceType) -> str:
    path.write_text(text, encoding="utf-8")
    entry_id, snapshot_id = await deposit_file(session, path, deposited_by="operator")
    entry = await get_entry(session, entry_id)
    assert entry is not None and entry.source_type == kind, "control: typed from its own bytes"
    await extract_snapshot(session, entry_id, snapshot_id)
    return entry_id


async def _adopt(session: Any, kind: SourceType) -> None:
    if kind == SourceType.TRUST_LENS_DEFINITION:
        await adopt_lens(session, "acme")
    else:
        await adopt(session, "acme")


async def _in_force(session: Any, kind: SourceType) -> tuple[int, str | None]:
    lens = kind == SourceType.TRUST_LENS_DEFINITION
    (one,) = await (get_adopted_lenses(session) if lens else get_adopted_documents(session))
    return one.version, one.publisher


#: A taxonomy has no adoption, so nothing is in force to replace: each is its own row.
ADOPTABLE = sorted(_POLICY_SOURCE_TYPES - {SourceType.TAXONOMY_DEFINITION})


@pytest.mark.parametrize("kind", ADOPTABLE)
@pytest.mark.parametrize("publisher", ["Acme", "someone else"])
async def test_a_file_from_another_source_leaves_the_adopted_policy(
    db_session: Any, tmp_path: Path, kind: SourceType, publisher: str
) -> None:
    await _deposit(db_session, tmp_path / "mine.json", _file(kind, 1, "Acme"), kind)
    await _adopt(db_session, kind)
    await _deposit(db_session, tmp_path / "data.json", _file(kind, 2, publisher), kind)
    assert await _in_force(db_session, kind) == (1, "Acme")


async def test_a_lens_is_updated_from_its_own_source_and_after_an_unadopt(
    db_session: Any, tmp_path: Path
) -> None:
    kind = SourceType.TRUST_LENS_DEFINITION
    await _deposit(db_session, tmp_path / "mine.json", _file(kind, 1, "Acme"), kind)
    await adopt_lens(db_session, "acme")
    await _deposit(db_session, tmp_path / "mine.json", _file(kind, 2, "Acme"), kind)
    assert await _in_force(db_session, kind) == (2, "Acme")

    await unadopt_lens(db_session, "acme")
    other = await _deposit(db_session, tmp_path / "new.json", _file(kind, 3, "New"), kind)
    adopted = await adopt_lens(db_session, "acme")
    assert (adopted.version, adopted.publisher, adopted.corpus_entry_id) == (3, "New", other)


async def test_the_refusal_names_a_command_that_takes_the_new_lens(
    db_session: Any, tmp_path: Path
) -> None:
    from particles.operations.reindex import reindex

    kind = SourceType.TRUST_LENS_DEFINITION
    await _deposit(db_session, tmp_path / "mine.json", _file(kind, 1, "Acme"), kind)
    await adopt_lens(db_session, "acme")
    other = await _deposit(db_session, tmp_path / "new.json", _file(kind, 2, "New"), kind)
    await unadopt_lens(db_session, "acme")
    await reindex(db_session, entry_ids=[other])
    lens = await get_lens(db_session, "acme")
    assert lens is not None and lens.version == 2


async def test_an_adopted_vocabulary_takes_rulings_and_no_import(
    db_session: Any, tmp_path: Path
) -> None:
    kind = SourceType.VOCABULARY_DOCUMENT
    await import_document(db_session, _file(kind, 1, "Acme"))
    await adopt(db_session, "acme")
    with pytest.raises(VocabularyError, match="adopts that name"):
        await import_document(db_session, _file(kind, 2, "Acme"))
    assert await _in_force(db_session, kind) == (1, "Acme")
    await unadopt(db_session, "acme")
    await import_document(db_session, _file(kind, 2, "New"))
    await adopt(db_session, "acme")
    assert await _in_force(db_session, kind) == (2, "New")
