# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""No id in an untrusted unit's provenance resolves to this store's records (RD6).

The import checked a ref's ``corpus_entry_id`` alone, while the readers of a
claim's evidence load the snapshot by its own id. A bundle that paired one of
this store's snapshot ids with an unknown entry id had that snapshot's text
shown, and judged, as the source of its claim.
"""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from particles.core.schema import ProvenanceRef, ProvenanceRefType
from particles.interchange.store import _REF_ID_FIELDS, ORIGIN_REF_PREFIX
from tests.test_interchange_untrusted_marks import (  # noqa: F401
    _active,
    _keyed_entry,
    _unit,
    stub_encoder,
)

#: The fields of a ref that name no record: its kind, a place in the text, and
#: a digest compared with chunks of the ref's own snapshot.
_NOT_AN_ID = {"type", "location", "chunk_hash"}
_CONTENT = "The release is frozen."


def test_every_field_of_a_ref_is_classified() -> None:
    assert set(ProvenanceRef.model_fields) == set(_REF_ID_FIELDS) | _NOT_AN_ID


async def _load(session: Any, route: str, unit: dict[str, Any]) -> None:
    from particles.interchange.store import import_units, restore_store_bundle

    if route == "import":
        await import_units(session, [unit])
    else:
        unit["sourceParticleId"] = "11111111-1111-4111-8111-111111111111"
        await restore_store_bundle(session, {"particles.jsonl": json.dumps(unit) + "\n"})
    await session.commit()


@pytest.mark.parametrize("route", ["import", "restore"])
@pytest.mark.parametrize("record", ["entry", "snapshot"])
@pytest.mark.parametrize("field", _REF_ID_FIELDS)
async def test_a_ref_naming_a_local_record_in_any_field_is_prefixed_whole(
    db_session: Any,
    stub_encoder: None,  # noqa: F811
    route: str,
    record: str,
    field: str,
) -> None:
    entry_id, snapshot_id = await _keyed_entry(db_session, "aaaa", "proj-a")
    await db_session.commit()
    ids = dict.fromkeys(_REF_ID_FIELDS, "unknown-here")
    ids[field] = entry_id if record == "entry" else snapshot_id
    await _load(db_session, route, _unit(_CONTENT, ids["corpus_entry_id"], ids["snapshot_id"]))
    (ref,) = (await _active(db_session, _CONTENT)).provenance
    for name in _REF_ID_FIELDS:
        assert getattr(ref, name) == f"{ORIGIN_REF_PREFIX}{ids[name]}"


async def test_a_ref_naming_nothing_here_is_kept_as_written(
    db_session: Any,
    stub_encoder: None,  # noqa: F811
) -> None:
    await _load(db_session, "import", _unit(_CONTENT, "their-entry", "their-snapshot"))
    (ref,) = (await _active(db_session, _CONTENT)).provenance
    assert (ref.corpus_entry_id, ref.snapshot_id) == ("their-entry", "their-snapshot")


async def test_the_readers_borrow_no_snapshot_of_another_entry(db_session: Any) -> None:
    """The second layer, for a row an earlier version already imported."""
    from particles.api.cli.review import _author_for_particle
    from particles.corpus.store import SnapshotRow, get_ref_snapshot
    from particles.ingest.second_reading import claim_context
    from particles.ingest.source_passage import hydrate_source_passage
    from particles.operations.contradiction_disclosure import _origins
    from particles.operations.query.source_info import load_source_rows
    from particles.store.particle_store import insert_particle
    from tests.test_interchange_untrusted_marks import _particle

    entry_id, snapshot_id = await _keyed_entry(db_session, "aaaa", "proj-a")
    stored = _particle(_CONTENT, "unknown-here", snapshot_id)
    await insert_particle(db_session, stored)
    await db_session.commit()

    passage = await hydrate_source_passage(db_session, stored.id)
    assert passage is not None and not passage.text
    context = await claim_context(db_session, stored)
    assert (context.passage, context.date) == ("", "unknown")
    assert (await _origins(db_session, [stored]))[stored.id].when is None
    assert await _author_for_particle(db_session, stored) == (None, None)

    row = await db_session.get(SnapshotRow, snapshot_id)
    row.author_id, row.content_published_at = "site:trusted", datetime(2026, 1, 1, tzinfo=UTC)
    await db_session.commit()
    honest = _particle(_CONTENT, entry_id, snapshot_id)
    rows = await load_source_rows(db_session, [stored, honest])
    assert (rows[stored.id][0], rows[stored.id][4]) == (None, None)
    assert rows[honest.id][4] == "site:trusted", "control"

    own = ProvenanceRef(
        type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id=snapshot_id
    )
    assert await get_ref_snapshot(db_session, own) is not None, "control"


def test_no_reader_loads_a_refs_snapshot_by_its_id_alone() -> None:
    """``get_ref_snapshot`` is the one way from a ref to its snapshot."""
    import particles

    #: Lint asks whether the id exists at all, and shows nothing from it.
    allowed = {("operations/lint/staleness.py", "_check_corpus_link_integrity")}
    root = Path(particles.__file__).parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        for func in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(func, ast.AsyncFunctionDef):
                continue
            for call in ast.walk(func):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "get_snapshot"
                    and any(
                        isinstance(a, ast.Attribute)
                        and a.attr == "snapshot_id"
                        and isinstance(a.value, ast.Name)
                        and a.value.id in {"ref", "src", "pref", "source_ref"}
                        for a in call.args
                    )
                ):
                    found.add((path.relative_to(root).as_posix(), func.name))
    assert found == allowed
