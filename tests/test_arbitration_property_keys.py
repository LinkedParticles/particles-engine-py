# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""No property a pairing rule reads is left for a bundle to choose (security review RC10).

``ARBITRATION_PROPERTY_KEYS`` lists the properties that decide whether, or
against what, a claim is arbitrated. The static half walks the code of the
pairing rules and fails on a property key that is not listed; the other half
drives an import and an untrusted restore over every listed key.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Iterator
from types import CodeType, FunctionType, ModuleType
from typing import Any

import pytest

from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.ingest.routing import ARBITRATION_PROPERTY_KEYS
from tests.test_interchange_untrusted_marks import stub_encoder  # noqa: F401 (fixture)

#: The router, the duplicate and retraction keys, the update rung's candidate
#: test, the restatement check and the pair enumerator.
PAIRING_MODULES = (
    "particles.ingest.routing",
    "particles.ingest.duplicate_suppression",
    "particles.ingest.update_supersession",
    "particles.ingest.restatement",
    "particles.operations.candidate_pairs",
)

#: Keys these modules name without letting them exempt a claim, with the reason.
HARMLESS: dict[str, str] = {
    "extraction:scope_action": "read only beside extraction:scope, which an import renames",
    "consolidation:reanchor": "the re-anchor pass's actor name, not a property",
}

_PROPERTY_KEY = re.compile(r"^[a-z_]+:[a-z_]+$")


def _codes(code: CodeType) -> Iterator[CodeType]:
    yield code
    for const in code.co_consts:
        if isinstance(const, CodeType):
            yield from _codes(const)


def _keys_read(module: ModuleType) -> set[str]:
    """Property keys named by ``module``'s functions and the particles helpers they call."""
    found: set[str] = set()
    seen: set[FunctionType] = set()
    todo = [v for v in vars(module).values() if isinstance(v, FunctionType)]
    for cls in (v for v in vars(module).values() if isinstance(v, type)):
        todo += [v for v in vars(cls).values() if isinstance(v, FunctionType)]
    while todo:
        fn = todo.pop()
        if fn in seen or not fn.__module__.startswith("particles."):
            continue
        seen.add(fn)
        for code in _codes(fn.__code__):
            values = [fn.__globals__.get(n) for n in code.co_names] + list(code.co_consts)
            found |= {v for v in values if isinstance(v, str) and _PROPERTY_KEY.match(v)}
            # Follow the small predicates, not the whole engine.
            todo += [
                v
                for v in values
                if isinstance(v, FunctionType)
                and v.__module__.startswith(("particles.core.", "particles.extraction."))
            ]
    return found


def test_every_property_a_pairing_rule_reads_is_listed() -> None:
    read = {key for name in PAIRING_MODULES for key in _keys_read(importlib.import_module(name))}
    assert {"stance:holder", "extraction:scope", "extraction:polarity"} <= read, "control"
    assert read - set(ARBITRATION_PROPERTY_KEYS) - HARMLESS.keys() == set()


_CONTENT = "The bridge is closed."


def _unit(key: str) -> dict[str, Any]:
    from particles.interchange.codec import to_unit

    value = {"extraction:scope": "DOCUMENT_META", "extraction:polarity": "DECLINED"}.get(key, "x")
    unit = to_unit(
        Particle(
            content=_CONTENT,
            confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            provenance=[
                ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="e", snapshot_id="s")
            ],
            asserted_by="bundle-author",
            properties={key: value},
        ),
        {},
    )
    unit["sourceParticleId"] = "11111111-1111-4111-8111-111111111111"
    return unit


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["import", "restore"])
@pytest.mark.parametrize("key", ARBITRATION_PROPERTY_KEYS)
async def test_a_bundle_sets_no_arbitration_property(
    db_session: Any,
    stub_encoder: None,  # noqa: F811
    route: str,
    key: str,
) -> None:
    from particles.interchange.store import (
        CLAIMED_TAG_PREFIX,
        import_units,
        restore_store_bundle,
    )
    from particles.store.particle_store import get_active_particles

    if route == "import":
        await import_units(db_session, [_unit(key)])
    else:
        await restore_store_bundle(db_session, {"particles.jsonl": json.dumps(_unit(key)) + "\n"})
    (stored,) = await get_active_particles(db_session)
    properties = stored.properties or {}
    assert not set(properties) & set(ARBITRATION_PROPERTY_KEYS)
    assert f"{CLAIMED_TAG_PREFIX}{key}" in properties


@pytest.mark.asyncio
async def test_a_declared_holder_does_not_outrun_a_retraction(
    db_session: Any,
    stub_encoder: None,  # noqa: F811
) -> None:
    """A retracted text re-imported under a holder is held, as the plain text is."""
    from particles.core.status import Status, StatusReason
    from particles.interchange.store import import_units
    from particles.store.particle_store import get_active_particles, update_particle_status

    await import_units(db_session, [_unit("extraction:told_by")])
    (first,) = await get_active_particles(db_session)
    await update_particle_status(
        db_session, first.id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
    )
    await db_session.commit()
    await import_units(db_session, [_unit("stance:holder")])
    assert await get_active_particles(db_session) == []
