# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``particles particle change-subject`` and ``undo-subject``.

The operation is tested in ``tests/test_subject_change.py``; these pin what the
verbs decide: ``--from`` matched against the belief's own links only (an
ambiguous name refused with both ids), exactly one of ``--to`` and
``--remove``, the CLI actor on the event, and how ``events list`` / ``show``
render the before and the after.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from particles.api.cli import app
from particles.api.cli.particle import CHANGE_SUBJECT_ACTOR, UNDO_SUBJECT_ACTOR
from particles.core.schema import Confidence, Particle, Subject, UncertaintyNature
from particles.core.scoring.confidence import CalibrationSource


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


async def _subject(name: str, aliases: list[str] | None = None, *, sid: str | None = None) -> str:
    from particles.db import session_scope
    from particles.store.subject_store import insert_subject

    subject = Subject(canonical_name=name, asserted_by="operator", aliases=aliases or [])
    if sid is not None:
        subject = subject.model_copy(update={"id": sid})
    async with session_scope() as session:
        await insert_subject(session, subject)
        await session.commit()
    return subject.id


async def _belief(subject_ids: list[str]) -> str:
    from particles.db import session_scope
    from particles.store.particle_store import insert_particle

    p = Particle(
        id=str(uuid.uuid4()),
        content="A claim linked to the wrong subject.",
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="general-extractor",
        asserted_at=datetime.now(UTC),
        subject_ids=subject_ids,
    )
    async with session_scope() as session:
        await insert_particle(session, p)
        await session.commit()
    return p.id


async def _links(particle_id: str) -> list[str]:
    from particles.db import session_scope
    from particles.store.particle_store import get_particle

    async with session_scope() as session:
        p = await get_particle(session, particle_id)
    assert p is not None
    return list(p.subject_ids)


async def _changes() -> list[Any]:
    from particles.db import session_scope
    from particles.store.event_store import OperatorEventType, list_events

    async with session_scope() as session:
        return await list_events(session, event_type=OperatorEventType.PARTICLE_SUBJECT_CHANGED)


class TestChangeSubject:
    def test_swap_by_name_then_undo(self, cli_db: Path, runner: CliRunner) -> None:
        wrong = asyncio.run(_subject("Wrong Subject"))
        right = asyncio.run(_subject("Right Subject"))
        pid = asyncio.run(_belief([wrong]))

        result = runner.invoke(
            app, ["particle", "change-subject", pid[:8], "--from", "wrong subject", "--to", right]
        )
        assert result.exit_code == 0, result.output
        assert "Right Subject" in result.output
        assert asyncio.run(_links(pid)) == [right]
        [event] = asyncio.run(_changes())
        assert event.actor == CHANGE_SUBJECT_ACTOR

        undo = runner.invoke(app, ["particle", "undo-subject", pid[:8], event.event_id])
        assert undo.exit_code == 0, undo.output
        assert asyncio.run(_links(pid)) == [wrong]
        assert {e.actor for e in asyncio.run(_changes())} == {
            CHANGE_SUBJECT_ACTOR,
            UNDO_SUBJECT_ACTOR,
        }

    def test_remove_the_last_subject(self, cli_db: Path, runner: CliRunner) -> None:
        only = asyncio.run(_subject("Only Subject"))
        pid = asyncio.run(_belief([only]))
        result = runner.invoke(
            app, ["particle", "change-subject", pid, "--from", only[:8], "--remove"]
        )
        assert result.exit_code == 0, result.output
        assert "subjectless queue" in result.output
        assert asyncio.run(_links(pid)) == []

    @pytest.mark.parametrize("flags", [[], ["--to", "X", "--remove"]])
    def test_exactly_one_of_to_and_remove(
        self, cli_db: Path, runner: CliRunner, flags: list[str]
    ) -> None:
        result = runner.invoke(app, ["particle", "change-subject", "p", "--from", "s", *flags])
        assert result.exit_code == 1
        assert "exactly one of --to or --remove" in result.output

    def test_from_matches_only_the_beliefs_own_subjects(
        self, cli_db: Path, runner: CliRunner
    ) -> None:
        mine = asyncio.run(_subject("Mine"))
        asyncio.run(_subject("Elsewhere"))
        pid = asyncio.run(_belief([mine]))
        result = runner.invoke(
            app, ["particle", "change-subject", pid, "--from", "Elsewhere", "--remove"]
        )
        assert result.exit_code == 1
        assert "no subject matching" in result.output
        assert asyncio.run(_links(pid)) == [mine]

    def test_an_ambiguous_from_lists_both_ids(self, cli_db: Path, runner: CliRunner) -> None:
        one = asyncio.run(_subject("Twin"))
        two = asyncio.run(_subject("Other", aliases=["twin"]))
        pid = asyncio.run(_belief([one, two]))
        result = runner.invoke(
            app, ["particle", "change-subject", pid, "--from", "twin", "--remove"]
        )
        assert result.exit_code == 1
        assert one in result.output and two in result.output
        assert not asyncio.run(_changes())

    def test_a_short_to_is_never_an_id_prefix(self, cli_db: Path, runner: CliRunner) -> None:
        """``--to`` is an id only as a full UUID; a prefix of one is not resolved to
        that Subject, and as a record id it is no subject name either: refused."""
        wrong = asyncio.run(_subject("Wrong"))
        unrelated = asyncio.run(_subject("Unrelated", sid="0c0c3e5a-1234-4abc-8def-0123456789ab"))
        pid = asyncio.run(_belief([wrong]))
        result = runner.invoke(
            app, ["particle", "change-subject", pid, "--from", wrong, "--to", unrelated[:8]]
        )
        assert result.exit_code == 1
        assert "not a subject name" in result.output
        assert asyncio.run(_links(pid)) == [wrong]

    def test_undo_takes_the_event_prefix_events_list_prints(
        self, cli_db: Path, runner: CliRunner
    ) -> None:
        wrong, right = asyncio.run(_subject("Wrong")), asyncio.run(_subject("Right"))
        pid = asyncio.run(_belief([wrong]))
        runner.invoke(app, ["particle", "change-subject", pid, "--from", wrong, "--to", right])
        [event] = asyncio.run(_changes())
        result = runner.invoke(app, ["particle", "undo-subject", pid, event.event_id[:8]])
        assert result.exit_code == 0, result.output
        assert asyncio.run(_links(pid)) == [wrong]

    def test_a_refused_undo_exits_1(self, cli_db: Path, runner: CliRunner) -> None:
        pid = asyncio.run(_belief([asyncio.run(_subject("S"))]))
        result = runner.invoke(app, ["particle", "undo-subject", pid, "no-such-event"])
        assert result.exit_code == 1
        assert "No subject write on this belief matches" in result.output


class TestEventRendering:
    def test_list_and_show_render_the_before_and_after(
        self, cli_db: Path, runner: CliRunner
    ) -> None:
        wrong = asyncio.run(_subject("Wrong\x1b[31m Subject"))
        right = asyncio.run(_subject("Right Subject"))
        pid = asyncio.run(_belief([wrong]))
        runner.invoke(app, ["particle", "change-subject", pid, "--from", wrong, "--to", right])
        [event] = asyncio.run(_changes())

        listed = runner.invoke(app, ["events", "list", "--type", "PARTICLE_SUBJECT_CHANGED"])
        assert listed.exit_code == 0, listed.output
        assert "change: Wrong" in listed.output and "→ Right Subject" in listed.output
        # A recorded name is stored text: no control character reaches the terminal live.
        assert "\x1b" not in listed.output

        shown = runner.invoke(app, ["events", "show", event.event_id])
        assert shown.exit_code == 0, shown.output
        assert "Before:" in shown.output and "After:" in shown.output
        assert f"- {right}  Right Subject" in shown.output
        assert "\x1b" not in shown.output
