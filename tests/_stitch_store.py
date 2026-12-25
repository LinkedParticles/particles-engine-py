# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A small store with one stranded region, for the stitch tests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from particles.core.ladders import ALIAS_COLLISION, EXTERNAL_REF_CONFLICT, VERBATIM_IDENTIFIER
from particles.core.schema import Confidence, Particle, Subject, UncertaintyNature
from particles.core.scoring.confidence import CalibrationSource
from particles.operations import stitch as stitch_ops
from particles.operations.subject_graph import run_structural
from particles.store.subject_store import insert_subject


@dataclass
class StitchStore:
    """The ids of the scenario: a main body and an island ``curation_core``."""

    main: str
    a: str
    web: str
    stranded: str
    other: str
    mention_belief: str
    plain_belief: str


async def subject(session: Any, name: str, aliases: list[str] | None = None) -> str:
    s = Subject(canonical_name=name, aliases=aliases or [], asserted_by="operator")
    await insert_subject(session, s)
    return s.id


async def belief(session: Any, subject_ids: list[str], content: str = "A claim.") -> str:
    from particles.store.particle_store import insert_particle

    p = Particle(
        content=content,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="general-extractor",
        subject_ids=subject_ids,
    )
    await insert_particle(session, p)
    await session.flush()
    return p.id


async def build(session: Any) -> StitchStore:
    """Main body ``Curation Core`` (alias ``curation_core``), ``A`` and ``web_ui`` in a
    cycle; an island of ``curation_core`` and ``pane bundle`` beside it.

    The island's subject shares the spelling ``curation_core`` with the main
    body's (an identity candidate), and one of its beliefs names ``web_ui``
    (a mention candidate).
    """
    main = await subject(session, "Curation Core", ["curation_core"])
    a = await subject(session, "Alpha store")
    web = await subject(session, "web_ui")
    await belief(session, [main, a], "Curation Core reads the Alpha store.")
    await belief(session, [a, web], "Alpha store feeds web_ui.")
    await belief(session, [web, main], "web_ui renders Curation Core cards.")
    stranded = await subject(session, "curation_core")
    other = await subject(session, "pane bundle")
    mention = await belief(session, [stranded], "The pane renders the cards web_ui renders.")
    plain = await belief(session, [stranded, other], "The pane bundle is rebuilt in CI.")
    return StitchStore(main, a, web, stranded, other, mention, plain)


def admit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admit the cheap rungs, as the owner's code edit would."""
    monkeypatch.setattr(
        stitch_ops,
        "IDENTITY_RUNGS",
        (replace(EXTERNAL_REF_CONFLICT, shadow=False), replace(ALIAS_COLLISION, shadow=False)),
    )
    monkeypatch.setattr(stitch_ops, "MENTION_RUNGS", (replace(VERBATIM_IDENTIFIER, shadow=False),))


async def run_pass(session: Any, at: datetime | None = None, **kw: Any) -> str:
    """One stitch pass with the rungs asked; returns its run id."""
    when = at or datetime.now(UTC) + timedelta(minutes=1)
    run_id = when.isoformat()
    await run_structural(session, run_id=run_id, started_at=when, now=when, ask_rungs=True, **kw)
    await session.flush()
    return run_id
