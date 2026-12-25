# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""One agent's linked beliefs never merge above its highest belief (RD10)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from particles.config import get_config
from particles.core.schema import (
    CalibrationSource,
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.source_key import merge_group_confidence
from particles.db import DEFAULT_STORE, session_scope


def _belief(
    n: int, asserter: str, calibration: CalibrationSource = CalibrationSource.AGENT_ASSERTED
) -> Particle:
    return Particle(
        content=f"claim {n}",
        confidence=Confidence(value=0.7, calibration_source=calibration),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=f"entry-{n}")],
        asserted_by=asserter,
    )


def test_one_agent_is_one_witness() -> None:
    group = [(_belief(n, "mcp:a"), c, f"entry-{n}") for n, c in enumerate((0.5, 0.7, 0.6))]
    assert merge_group_confidence([group]) == pytest.approx(0.7)
    assert merge_group_confidence([list(reversed(group))]) == pytest.approx(0.7)


def test_other_witnesses_still_corroborate() -> None:
    two_agents = [(_belief(1, "mcp:a"), 0.5, "entry-1"), (_belief(2, "mcp:b"), 0.5, "entry-2")]
    assert merge_group_confidence([two_agents]) == pytest.approx(0.75)
    read = CalibrationSource.EXTRACTOR_DIRECT
    documents = [(_belief(n, "general", read), 0.5, f"entry-{n}") for n in (1, 2)]
    assert merge_group_confidence([documents]) == pytest.approx(0.75)


def test_a_source_this_sdk_cannot_read_corroborates_nothing() -> None:
    newer = CalibrationSource("SOME_NEWER_SOURCE")
    group = [(_belief(n, "someone", newer), 0.5, f"entry-{n}") for n in (1, 2)]
    assert merge_group_confidence([group]) == pytest.approx(0.5)


def test_every_reader_merges_through_the_one_function() -> None:
    import particles

    root = Path(particles.__file__).parent
    raw = {"merge_co_evidential_parts", "merge_co_evidential_confidence"}
    callers = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id in raw)
            or (isinstance(node.func, ast.Attribute) and node.func.attr in raw)
        )
    }
    # The conformance runner checks the formula itself against its vectors.
    assert callers == {
        "conformance/runner.py",
        "core/scoring/confidence.py",
        "core/scoring/source_key.py",
    }


async def test_links_do_not_lift_an_agents_claims_past_its_ceiling(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import particles.ingest.pipeline as pipeline
    from particles.operations.agent_write import assert_belief, link_beliefs
    from particles.operations.query.effective_confidence import score_effective_confidence
    from particles.operations.query.rank import _collapse_co_evidential_top_k
    from particles.store.particle_store import get_particle

    monkeypatch.setattr(pipeline, "_has_contradiction_signal", AsyncMock(return_value=False))
    monkeypatch.setattr(pipeline, "_has_update_signal", AsyncMock(return_value=None))
    write = get_config().mcp.write
    write.enabled_stores = [DEFAULT_STORE]
    claims = ("The deploy key rotates monthly.", "Each month the deploy key is rotated.")
    async with session_scope(DEFAULT_STORE) as s:
        ids = []
        for i, text in enumerate(claims):
            result = await assert_belief(
                s,
                store=DEFAULT_STORE,
                content=text,
                subject_names=[],
                confidence=1.0,
                source_excerpt=f"excerpt {i}",
                commit_under_lock=True,
            )
            ids.append(str(result.asserted_particle_id))
        await link_beliefs(s, *ids)
        await s.commit()
        beliefs = [p for i in ids if (p := await get_particle(s, i)) is not None]
        alone = await score_effective_confidence(s, beliefs)
        shown = await _collapse_co_evidential_top_k(s, [(p, 0.9, alone[p.id]) for p in beliefs])
    assert len(shown) == 1, "control: the link groups the two"
    assert shown[0][2] == pytest.approx(max(alone.values()))
    assert shown[0][2] <= write.max_asserted_confidence
