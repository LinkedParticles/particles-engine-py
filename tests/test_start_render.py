# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F811 (the hook fixtures are imported, then named as parameters)

"""a session start that finds its region stale hands a re-render off.

The SessionStart side (when it hands off, the debounce, the spool file, which
worker it starts) and the worker side (a render-only entry harvests the memory
files and not the live transcript, then renders), through the real hook verbs
over the ``cli_db`` file store.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from particles.api.cli import app
from particles.config import get_config
from particles.core.status import Status, StatusReason
from tests.test_memory_projection import _last_log, _seed
from tests.test_session_exposure import (  # noqa: F401 — fixtures
    _rendered,
    _start,
    hook_home,
    projection_state,
    runner,
)


def _retract(particle_id: str) -> None:
    async def _run() -> None:
        from particles.db import session_scope
        from particles.store.particle_store import update_particle_status

        async with session_scope() as session:
            await update_particle_status(
                session, particle_id, Status.PROVENANCE_STALE, StatusReason.RETRACTED_DEPENDENCY
            )
            await session.commit()

    asyncio.run(_run())


def _spool(home: Path) -> Path:
    return home / ".particles" / "claude-code" / "session-end"


def _spooled(home: Path) -> list[dict[str, Any]]:
    spool = _spool(home)
    if not spool.is_dir():
        return []
    return [json.loads(p.read_text())["payload"] for p in sorted(spool.glob("*.json"))]


def _install_hand_off(home: Path, cli_db: Path) -> None:
    """A SessionEnd command that hands off to the worker, as ``init claude-code`` installs."""
    command = (
        f"env DATABASE_URL=sqlite+aiosqlite:///{cli_db} python3 -I -S /x/_claude_launcher.py"
        " --spool /s --log /l -- /pin/.venv/bin/particles hook session-end-worker --store default"
    )
    settings = {"hooks": {"SessionEnd": [{"hooks": [{"type": "command", "command": command}]}]}}
    (home / ".claude" / "settings.json").write_text(json.dumps(settings))


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record the worker argv a hand-off would start, instead of starting it."""
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "particles.api.cli._claude_launcher.start_worker",
        lambda argv, cwd: calls.append(list(argv)),
    )
    return calls


def _memory_md(home: Path, name: str) -> str:
    return (home / ".claude" / "projects" / name / "memory" / "MEMORY.md").read_text()


class TestHandOff:
    def test_a_retired_line_hands_off_a_render_only_entry(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        a, _b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-handoff")
        _retract(a)
        _install_hand_off(tmp_path, cli_db)

        _start(runner, transcript)

        (payload,) = _spooled(tmp_path)
        assert payload["render_only"] is True
        assert payload["source"] == "start-render"
        assert payload["transcript_path"] == str(transcript)
        assert started == [
            ["/pin/.venv/bin/particles", "hook", "session-end-worker", "--store", "default"]
        ]
        assert _last_log(tmp_path)["render_handoff"] == "queued"

    def test_with_no_hand_off_installed_the_file_waits_for_the_next_worker(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        a, _b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-nohandoff")
        _retract(a)

        _start(runner, transcript)

        assert len(_spooled(tmp_path)) == 1
        assert started == []
        assert _last_log(tmp_path)["render_handoff"] == "spooled"

    def test_a_retirement_hands_off_again_once_the_region_was_rendered(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        a, b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-twice")
        _retract(a)
        _start(runner, transcript, session_id="one")
        # The worker renders the region (dropping a); then b is retired too.
        runner.invoke(app, ["hook", "session-end-worker", "--store", "default"])
        _retract(b)

        _start(runner, transcript, session_id="two")

        assert _last_log(tmp_path)["render_handoff"] == "spooled"

    def test_a_retirement_no_render_cleared_waits_for_the_interval(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        a, _b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-stuck")
        _retract(a)

        _start(runner, transcript, session_id="one")
        _start(runner, transcript, session_id="two")

        assert [p["session_id"] for p in _spooled(tmp_path)] == ["one"]
        assert _last_log(tmp_path)["render_handoff"] == "debounced"

    def test_added_lines_alone_are_debounced(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        _seed(("DCO is enforced.", 0.9))
        transcript = _rendered(runner, tmp_path, "-added")
        _seed(("A brand new belief learned elsewhere.", 0.7))

        _start(runner, transcript, session_id="one")
        assert _last_log(tmp_path)["render_handoff"] == "spooled"
        _start(runner, transcript, session_id="two")
        assert _last_log(tmp_path)["render_handoff"] == "debounced"

        assert [p["session_id"] for p in _spooled(tmp_path)] == ["one"]

    def test_added_lines_hand_off_again_after_the_interval(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        _seed(("DCO is enforced.", 0.9))
        transcript = _rendered(runner, tmp_path, "-interval")
        _seed(("A brand new belief learned elsewhere.", 0.7))
        get_config().claude_code.start_render_min_interval_minutes = 0

        _start(runner, transcript, session_id="one")
        _start(runner, transcript, session_id="two")

        assert len(_spooled(tmp_path)) == 2

    def test_a_current_region_hands_nothing_off(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        _seed(("DCO is enforced.", 0.9))
        transcript = _rendered(runner, tmp_path, "-fresh")

        _start(runner, transcript)

        assert _spooled(tmp_path) == []
        assert "render_handoff" not in _last_log(tmp_path)

    def test_a_running_worker_takes_the_file(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        a, _b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-running")
        _retract(a)
        _install_hand_off(tmp_path, cli_db)
        monkeypatch.setattr("particles.api.cli._claude_launcher.worker_running", lambda _s: True)

        _start(runner, transcript)

        assert len(_spooled(tmp_path)) == 1
        assert started == []
        assert _last_log(tmp_path)["render_handoff"] == "worker-running"


class TestWorker:
    def test_the_worker_re_renders_without_the_retired_line(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        started: list[list[str]],
    ) -> None:
        a, b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-worker")
        assert f"p-{a[:8]}" in _memory_md(tmp_path, "-worker")
        _retract(a)
        # The session keeps talking after its start: the live transcript grows.
        with transcript.open("a") as stream:
            stream.write(json.dumps({"type": "user", "message": {"role": "user", "content": "x"}}))
            stream.write("\n")
        conversations_before = _conversation_snapshots()
        _start(runner, transcript)

        result = runner.invoke(app, ["hook", "session-end-worker", "--store", "default"])

        assert result.exit_code == 0
        text = _memory_md(tmp_path, "-worker")
        assert f"p-{a[:8]}" not in text
        assert f"p-{b[:8]}" in text
        record = _last_log(tmp_path)
        assert record["event"] == "session-end"
        assert record["mode"] == "worker"
        assert record["source"] == "start-render"
        assert record["render_only"] is True
        assert record["outcome"] == "ok"
        # The running session's transcript is left for its own SessionEnd.
        assert _conversation_snapshots() == conversations_before
        assert _spooled(tmp_path) == []


def _conversation_snapshots() -> int:
    async def _run() -> int:
        from sqlalchemy import func, select

        from particles.corpus.store import CorpusEntryRow, SnapshotRow
        from particles.db import session_scope

        async with session_scope() as session:
            return int(
                (
                    await session.execute(
                        select(func.count())
                        .select_from(SnapshotRow)
                        .join(CorpusEntryRow, SnapshotRow.entry_id == CorpusEntryRow.entry_id)
                        .where(CorpusEntryRow.source_type == "CONVERSATION")
                    )
                ).scalar_one()
            )

    return asyncio.run(_run())


def test_the_doctor_counts_start_renders_apart_from_harvests(hook_home: Path) -> None:
    from particles.api.cli.hook import _check_session_end_hand_off

    log = hook_home / ".particles" / "claude-code" / "hooks.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"event": "session-end", "mode": "worker", "outcome": "ok", "source": "other"},
        {"event": "session-end", "mode": "worker", "outcome": "ok", "source": "start-render"},
        {"event": "session-end", "mode": "worker", "outcome": "ok", "source": "start-render"},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))

    lines = _check_session_end_hand_off()

    assert any("1 harvest(s) and 2 start render(s)" in line for line in lines)
    # The last-run line reports the newest harvest, not a start render.
    rows.append({"event": "session-end", "mode": "worker", "outcome": "error", "error": "boom"})
    rows.append(
        {"event": "session-end", "mode": "worker", "outcome": "ok", "source": "start-render"}
    )
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert any("last run error" in line for line in _check_session_end_hand_off())
