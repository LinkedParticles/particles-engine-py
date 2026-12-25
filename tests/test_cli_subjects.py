# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``particles subjects`` verbs that look a Subject up by ID.

``subjects delete``, ``set-class``, ``confirm``, ``unlink`` and ``split`` take
an ID or ID prefix. A prefix several Subjects share is refused with the
backend's message and exit 1, never a traceback out of ``run()``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from typer.testing import CliRunner

from particles.api.cli import app
from particles.core.schema import Subject

runner = CliRunner()

_A = "abcd0000-0000-4000-8000-000000000001"
_B = "abcd0000-0000-4000-8000-000000000002"


async def _seed(*pairs: tuple[str, str]) -> None:
    from particles.db import session_scope
    from particles.store.subject_store import insert_subject

    async with session_scope() as session:
        for sid, name in pairs:
            await insert_subject(session, Subject(id=sid, canonical_name=name, asserted_by="test"))
        await session.commit()


@pytest.mark.parametrize(
    "args",
    [
        ["subjects", "delete", "abcd"],
        ["subjects", "set-class", "abcd", "nmo:Material"],
        ["subjects", "confirm", "abcd", "wikidata:Q1"],
        ["subjects", "unlink", "abcd", "wikidata:Q1"],
        ["subjects", "split", "abcd", "--particle", "p-1", "--new-name", "Other"],
    ],
)
def test_a_shared_prefix_is_refused_without_a_traceback(cli_db: Path, args: list[str]) -> None:
    asyncio.run(_seed((_A, "Ort"), (_B, "Rappen")))
    result = runner.invoke(app, args)
    assert result.exit_code == 1, result.output
    assert "Ambiguous subject prefix 'abcd'" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_fill_classes_reports_coverage_and_show_prints_both_classes(
    cli_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``subjects fill-classes`` fills the cache and prints the coverage;
    ``subjects show`` then prints the stored and the Wikidata class."""
    from datetime import UTC, datetime

    from particles.core.schema import ExternalRef
    from particles.core.subject_class import CacheState, ClassCacheEntry
    from particles.operations import subject_classes

    async def seed() -> None:
        from particles.db import session_scope
        from particles.store.subject_store import insert_subject

        async with session_scope() as session:
            await insert_subject(
                session,
                Subject(
                    id=_A,
                    canonical_name="Douglas Adams",
                    asserted_by="test",
                    subject_class="schema:Person",
                    external_ids=[ExternalRef(namespace="wikidata", id="Q42")],
                ),
            )
            await session.commit()

    async def classes(qids: list[str]) -> dict[str, ClassCacheEntry]:
        return {
            q: ClassCacheEntry(
                qid=q,
                classes=("Q5",),
                revision_id=1,
                state=CacheState.OK,
                fetched_at=datetime.now(UTC),
            )
            for q in qids
        }

    async def labels(qids: list[str]) -> dict[str, str]:
        return {q: "human" for q in qids}

    monkeypatch.setattr(subject_classes.authority, "fetch_item_classes", classes)
    monkeypatch.setattr(subject_classes.authority, "fetch_item_labels", labels)
    asyncio.run(seed())
    dry = runner.invoke(app, ["subjects", "fill-classes", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "subject classes: fetched" not in dry.output
    result = runner.invoke(app, ["subjects", "fill-classes"])
    assert result.exit_code == 0, result.output
    assert "subject classes: fetched 1" in result.output
    runner.invoke(app, ["subjects", "fill-classes"])  # the second run fetches the label
    shown = runner.invoke(app, ["subjects", "show", _A])
    assert shown.exit_code == 0, shown.output
    assert "schema:Person  (stored)" in shown.output
    assert "wd:Q5 human  (Wikidata, link 1.00" in shown.output
