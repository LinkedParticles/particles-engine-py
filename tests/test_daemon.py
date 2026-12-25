# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Resident daemon mode — the in-process task runner."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from particles.api import daemon as daemon_mod
from particles.api.daemon import (
    DaemonTaskStatus,
    _poll_loop,
    consolidation_tick,
    daemon_status,
    set_projection_runner_factory,
    start_daemon,
    stop_daemon,
)
from particles.config import get_config, reset_config

#: An mtime comfortably ahead of anything the test tree already carries, so a
#: rewrite is unambiguously "changed" even on a coarse-grained filesystem.
_FUTURE = time.time() + 3600


@pytest.fixture(autouse=True)
def _clean_daemon_runtime() -> Any:
    """Every test starts and ends with an unstarted daemon and no injected factory."""
    daemon_mod._runtime.reset()
    set_projection_runner_factory(None)
    yield
    daemon_mod._runtime.reset()
    set_projection_runner_factory(None)


# ---------------------------------------------------------------------------
# Opt-in: off by default (plain `engine serve` is unchanged)
# ---------------------------------------------------------------------------


def test_start_daemon_is_a_noop_when_disabled() -> None:
    assert start_daemon() is False
    status = daemon_status()
    assert status.enabled is False
    assert status.tasks == []


@pytest.mark.asyncio
async def test_start_daemon_registers_the_consolidation_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PARTICLES_DAEMON_ENABLED", "true")
    reset_config()
    monkeypatch.setattr(daemon_mod, "consolidation_tick", _never)
    try:
        assert start_daemon() is True
        status = daemon_status()
        assert status.enabled is True
        assert [task.name for task in status.tasks] == ["consolidation"]
        assert status.tasks[0].interval_seconds == 3600.0
    finally:
        await stop_daemon()


@pytest.mark.asyncio
async def test_store_metrics_run_only_with_observability_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gauges go nowhere without a meter provider, so the read is skipped."""
    monkeypatch.setenv("PARTICLES_DAEMON_ENABLED", "true")
    monkeypatch.setenv("PARTICLES_OBSERVABILITY_ENABLED", "true")
    monkeypatch.setenv("PARTICLES_OBSERVABILITY_EXPORTER", "none")
    reset_config()
    monkeypatch.setattr(daemon_mod, "consolidation_tick", _never)
    monkeypatch.setattr(daemon_mod, "store_metrics_tick", _never)
    try:
        assert start_daemon() is True
        tasks = {task.name: task for task in daemon_status().tasks}
        assert set(tasks) == {"consolidation", "store-metrics"}
        assert tasks["store-metrics"].interval_seconds == 900.0
    finally:
        await stop_daemon()


@pytest.mark.asyncio
async def test_store_metrics_tick_reports_what_it_set(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _set(_session: object, store: str) -> int:
        assert store == "default"
        return 139

    monkeypatch.setattr("particles.operations.store_metrics.record_store_metrics", _set)
    assert await daemon_mod.store_metrics_tick() == "set 139 gauge values"


# ---------------------------------------------------------------------------
# Intake watchers on the shared seam
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_watchers_activate_from_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Activation is derived from config, not from extra on/off switches."""
    inbox = tmp_path / "inbox.txt"
    inbox.write_text("")
    captures = tmp_path / "clippings"
    captures.mkdir()
    monkeypatch.setenv("PARTICLES_DAEMON_ENABLED", "true")
    monkeypatch.setenv("INBOX_FILE_PATH", str(inbox))
    monkeypatch.setenv("PARTICLES_DAEMON_WEB_CLIPPER_DIR", str(captures))
    reset_config()
    monkeypatch.setattr(daemon_mod, "consolidation_tick", _never)
    monkeypatch.setattr(daemon_mod, "_make_inbox_tick", lambda _path: _never)
    monkeypatch.setattr(daemon_mod, "_make_web_clipper_tick", lambda _dir: _never)
    try:
        assert start_daemon() is True
        tasks = {task.name: task for task in daemon_status().tasks}
        assert set(tasks) == {"consolidation", "inbox", "web-clipper"}
        # The inbox watcher reuses inbox.poll_interval_seconds, not a new knob.
        assert tasks["inbox"].interval_seconds == 30.0
        assert tasks["web-clipper"].interval_seconds == 300.0
    finally:
        await stop_daemon()


@pytest.mark.asyncio
async def test_watchers_stay_inactive_without_their_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PARTICLES_DAEMON_ENABLED", "true")
    monkeypatch.delenv("INBOX_FILE_PATH", raising=False)
    reset_config()
    monkeypatch.setattr(daemon_mod, "consolidation_tick", _never)
    try:
        assert start_daemon() is True
        assert [task.name for task in daemon_status().tasks] == ["consolidation"]
    finally:
        await stop_daemon()


@pytest.mark.asyncio
async def test_inbox_tick_skips_the_read_until_the_mtime_moves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """mtime-poll: the expensive half only runs when the file actually changed."""
    inbox = tmp_path / "inbox.txt"
    inbox.write_text("https://example.com/one\n")
    calls: list[Path] = []

    async def _fake_process_inbox(_session: Any, path: Path, **_kw: Any) -> dict[str, list[str]]:
        calls.append(path)
        # Marks every line, as the real pass does, so none is left pending.
        path.write_text("".join(f"# done {line}\n" for line in path.read_text().splitlines()))
        return {"processed": ["https://example.com/one"], "failed": [], "refused": []}

    monkeypatch.setattr("particles.operations.inbox.process_inbox", _fake_process_inbox)
    monkeypatch.setattr("particles.db.session_scope", _fake_session_scope)

    tick = daemon_mod._make_inbox_tick(inbox)
    assert await tick() == "processed 1, failed 0, refused 0"
    # Nothing changed since the last pass → no second read.
    assert await tick() == "unchanged"
    assert len(calls) == 1

    # A phone append moves the mtime; the next tick picks it up.
    inbox.write_text("https://example.com/one\nhttps://example.com/two\n")
    os.utime(inbox, (_FUTURE, _FUTURE))
    assert await tick() == "processed 1, failed 0, refused 0"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_inbox_tick_reports_unchanged_when_the_file_is_absent(tmp_path: Path) -> None:
    tick = daemon_mod._make_inbox_tick(tmp_path / "never-created.txt")
    assert await tick() == "unchanged"


@pytest.mark.asyncio
async def test_web_clipper_tick_rescans_only_on_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captures = tmp_path / "clippings"
    captures.mkdir()
    (captures / "a.md").write_text("---\nsource: https://example.com/a\n---\nbody\n")
    calls: list[Path] = []

    async def _fake_scan(_session: Any, captures_dir: Path, **_kw: Any) -> list[tuple[str, str]]:
        calls.append(captures_dir)
        return [("entry-1", "snap-1")]

    monkeypatch.setattr("particles.operations.deposit.deposit_web_clipper", _fake_scan)
    monkeypatch.setattr("particles.db.session_scope", _fake_session_scope)
    monkeypatch.setattr("particles.db.write_transaction", _fake_write_transaction)

    tick = daemon_mod._make_web_clipper_tick(captures)
    assert await tick() == "deposited 1"
    assert await tick() == "unchanged"
    assert len(calls) == 1

    (captures / "b.md").write_text("---\nsource: https://example.com/b\n---\nbody\n")
    os.utime(captures / "b.md", (_FUTURE, _FUTURE))
    assert await tick() == "deposited 1"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_web_clipper_tick_tolerates_a_missing_directory(tmp_path: Path) -> None:
    """A not-yet-created captures dir is a disclosed no-op, not a crash loop."""
    tick = daemon_mod._make_web_clipper_tick(tmp_path / "absent")
    assert await tick() == "captures directory absent"


@pytest.mark.asyncio
async def test_start_daemon_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARTICLES_DAEMON_ENABLED", "true")
    reset_config()
    monkeypatch.setattr(daemon_mod, "consolidation_tick", _never)
    try:
        assert start_daemon() is True
        assert start_daemon() is True
        assert len(daemon_status().tasks) == 1
    finally:
        await stop_daemon()


# ---------------------------------------------------------------------------
# The tick honours the --if-due due-guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consolidation_tick_passes_if_due(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tick is a scheduler over the due-guard, never a bypass of it."""
    captured: dict[str, Any] = {}

    async def _fake_run_consolidation(_session: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return _Report(outcome="skipped", skip_reason="not due: last successful run …")

    monkeypatch.setattr(
        "particles.operations.consolidation.run_consolidation", _fake_run_consolidation
    )
    monkeypatch.setattr("particles.db.session_scope", _fake_session_scope)

    outcome = await consolidation_tick()

    assert captured["if_due"] is True
    assert captured["store"] == "default"
    assert outcome.startswith("skipped: not due")


@pytest.mark.asyncio
async def test_a_lock_skip_names_no_holder_on_health(monkeypatch: pytest.MonkeyPatch) -> None:
    """Security review 2026-10-24-2, N8: /health is open, the lock holder's pid is not."""

    async def _fake_run_consolidation(_session: Any, **_kwargs: Any) -> Any:
        return _Report(outcome="skipped", skip_reason="held by pid 4242 on host-a since 09:00")

    monkeypatch.setattr(
        "particles.operations.consolidation.run_consolidation", _fake_run_consolidation
    )
    monkeypatch.setattr("particles.db.session_scope", _fake_session_scope)

    outcome = await consolidation_tick()

    assert outcome == "skipped: another run holds the cycle lock (details in the engine log)"
    assert "4242" not in outcome and "host-a" not in outcome


@pytest.mark.asyncio
async def test_consolidation_tick_reports_failed_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake_run_consolidation(_session: Any, **_kwargs: Any) -> Any:
        return _Report(outcome="completed", failed=["census"])

    monkeypatch.setattr(
        "particles.operations.consolidation.run_consolidation", _fake_run_consolidation
    )
    monkeypatch.setattr("particles.db.session_scope", _fake_session_scope)

    assert await consolidation_tick() == "completed, failed pass(es): census"


@pytest.mark.asyncio
async def test_consolidation_tick_injects_the_projection_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a registered factory, pass 6 is a *disclosed* skip, not a silent one."""
    captured: dict[str, Any] = {}

    async def _fake_run_consolidation(_session: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return _Report(outcome="completed")

    monkeypatch.setattr(
        "particles.operations.consolidation.run_consolidation", _fake_run_consolidation
    )
    monkeypatch.setattr("particles.db.session_scope", _fake_session_scope)

    await consolidation_tick()
    assert captured["projection_runner"] is None
    assert captured["projection_skip_reason"] == "no projection runner registered (daemon mode)"

    def _factory(store: str) -> tuple[Any, str | None]:
        return (lambda: None), None

    set_projection_runner_factory(_factory)
    await consolidation_tick()
    assert captured["projection_runner"] is not None
    assert captured["projection_skip_reason"] is None


# ---------------------------------------------------------------------------
# A crashed task is disclosed, never silently dead (Consequences)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failing_iteration_is_logged_recorded_and_survived(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One raising iteration must not kill the task — it keeps its cadence."""
    calls: list[int] = []

    async def _flaky() -> str:
        calls.append(len(calls))
        if len(calls) == 1:
            raise RuntimeError("boom")
        return "ok"

    status = DaemonTaskStatus(name="flaky", interval_seconds=0.0)
    with caplog.at_level(logging.ERROR, logger="particles.api.daemon"):
        task = asyncio.create_task(_poll_loop(status, lambda: 0.0, _flaky))
        while status.runs < 2:
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert status.failures == 1
    assert status.runs >= 2
    # The failure is in the log …
    assert "boom" in caplog.text
    assert status.failures == 1
    # … and the task recovered on the next iteration.
    assert status.last_outcome == "ok"
    assert status.last_error is None


@pytest.mark.asyncio
async def test_a_dead_task_is_marked_crashed_and_makes_the_daemon_unhealthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task that dies past the ``except Exception`` net still surfaces in /health."""
    monkeypatch.setenv("PARTICLES_DAEMON_ENABLED", "true")
    reset_config()

    async def _die() -> str:
        raise _Fatal("out of file descriptors")

    monkeypatch.setattr(daemon_mod, "consolidation_tick", _die)
    assert start_daemon() is True
    # Let the task run and die; the done-callback records the crash.
    await asyncio.wait(daemon_mod._runtime.tasks)
    await asyncio.sleep(0)

    status = daemon_status()
    assert status.healthy is False
    assert status.tasks[0].state == "crashed"
    # /health is unauthenticated, so it names the type and keeps the message in
    # the log (security review 2026-10-24, N8).
    assert status.tasks[0].last_error == "_Fatal (message in the engine log)"
    assert "file descriptors" not in status.model_dump_json()


@pytest.mark.asyncio
async def test_stop_daemon_cancels_and_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARTICLES_DAEMON_ENABLED", "true")
    reset_config()
    monkeypatch.setattr(daemon_mod, "consolidation_tick", _never)
    assert start_daemon() is True
    await stop_daemon()
    assert daemon_status().enabled is False
    assert daemon_status().tasks == []


# ---------------------------------------------------------------------------
# /health disclosure (/health serves liveness and readiness)
# ---------------------------------------------------------------------------


def test_health_omits_the_daemon_block_when_off() -> None:
    from particles.api.app import app

    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["daemon"] is None


def test_health_reports_degraded_when_a_task_crashed() -> None:
    from particles.api.app import app

    daemon_mod._runtime.enabled = True
    daemon_mod._runtime.statuses["consolidation"] = DaemonTaskStatus(
        name="consolidation",
        interval_seconds=3600.0,
        state="crashed",
        last_error="RuntimeError: boom",
    )
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as client:
        body = client.get("/health").json()
    # Still a 200 — the API must not take itself down because a tick died — but
    # the disclosure is machine-readable.
    assert body["status"] == "degraded"
    assert body["daemon"]["healthy"] is False
    assert body["daemon"]["tasks"][0]["last_error"] == "RuntimeError: boom"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class _Fatal(BaseException):
    """A failure below ``Exception`` — the class ``_poll_loop`` deliberately lets through."""


async def _never() -> str:
    """A tick that blocks forever — registers the task without doing any work."""
    await asyncio.Event().wait()
    return "unreachable"  # pragma: no cover


class _Report:
    """Minimal stand-in for ``ConsolidationReport``."""

    def __init__(
        self, *, outcome: str, skip_reason: str | None = None, failed: list[str] | None = None
    ) -> None:
        self.outcome = outcome
        self.skip_reason = skip_reason
        self.lock_warning: str | None = None
        self._failed = failed or []

    def failed_passes(self) -> list[str]:
        return self._failed


class _FakeSessionScope:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _fake_session_scope(_store: str = "default") -> _FakeSessionScope:
    return _FakeSessionScope()


def _fake_write_transaction(_session: Any, _store: str = "default") -> _FakeSessionScope:
    return _FakeSessionScope()


@pytest.mark.asyncio
async def test_a_failing_tick_reports_its_type_but_not_its_message() -> None:
    """A tick's exception text can carry SQL parameters and URLs; /health is open (N8)."""

    async def _leaky() -> str:
        raise RuntimeError("UPDATE particles SET content='secret belief'")

    status = DaemonTaskStatus(name="leaky", interval_seconds=0.0)
    task = asyncio.create_task(_poll_loop(status, lambda: 3600.0, _leaky))
    while status.failures < 1:
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert status.last_error == "RuntimeError (message in the engine log)"
    assert "secret belief" not in status.model_dump_json()


def test_the_captures_tick_commits_what_it_deposits(
    cli_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture the watcher reports as deposited is in the store after the tick
    (security review 2026-10-26-1, W11, W24)."""
    from particles.config import get_config
    from particles.corpus.store import list_entries
    from particles.db import get_engine, session_scope

    captures = tmp_path / "captures"
    captures.mkdir()
    (captures / "note.md").write_text(
        "---\nsource: https://example.org/page\ntitle: A page\n---\n\nThe page body text.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(get_config().network, "egress", "none")

    async def _count() -> int:
        try:
            async with session_scope() as s:
                return len(list(await list_entries(s)))
        finally:
            await get_engine().dispose()

    before = asyncio.run(_count())
    tick = daemon_mod._make_web_clipper_tick(captures)

    async def _run() -> str:
        try:
            return await tick()
        finally:
            await get_engine().dispose()

    assert asyncio.run(_run()) == "deposited 1"
    assert asyncio.run(_count()) == before + 1


def test_one_unbuildable_capture_does_not_stop_the_tick_committing_the_rest(
    cli_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture whose header cannot be built is skipped, and the tick commits the rest (G17)."""
    from particles.config import get_config
    from particles.corpus.store import list_entries
    from particles.db import get_engine, session_scope

    captures = tmp_path / "captures"
    captures.mkdir()
    (captures / "a.md").write_text(
        "---\nsource: https://example.org/page\ntitle: A page\n---\n\nThe page body text.\n",
        encoding="utf-8",
    )
    (captures / "b.md").write_text(
        "---\nk: " + "[" * 3000 + "]" * 3000 + "\n---\nBody.\n", encoding="utf-8"
    )
    monkeypatch.setattr(get_config().network, "egress", "none")

    async def _count() -> int:
        try:
            async with session_scope() as s:
                return len(list(await list_entries(s)))
        finally:
            await get_engine().dispose()

    before = asyncio.run(_count())
    tick = daemon_mod._make_web_clipper_tick(captures)

    async def _run() -> str:
        try:
            return await tick()
        finally:
            await get_engine().dispose()

    assert asyncio.run(_run()) == "deposited 2"
    assert asyncio.run(_count()) == before + 2


class TestConsolidationInterval:
    """The consolidation tick lands at the set time when one is configured."""

    def test_an_unreadable_schedule_falls_back_to_the_tick(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations import consolidation as consolidation_mod

        def broken() -> None:
            raise RuntimeError("tz data unavailable")

        get_config().daemon.consolidation_tick_minutes = 60
        monkeypatch.setattr(consolidation_mod, "consolidation_schedule", broken)
        assert daemon_mod.consolidation_interval() == 3600.0

    def test_without_run_at_the_tick_is_the_interval(self) -> None:
        get_config().daemon.consolidation_tick_minutes = 60
        assert daemon_mod.consolidation_interval() == 3600.0

    def test_with_run_at_the_tick_is_cut_short_at_the_set_time(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        get_config().daemon.consolidation_tick_minutes = 60
        get_config().consolidation.run_at = "03:30"
        monkeypatch.setattr(
            daemon_mod, "_utcnow", lambda: datetime(2026, 11, 26, 3, 10, tzinfo=UTC)
        )
        assert daemon_mod.consolidation_interval() == 20 * 60 + 1

    def test_with_run_at_the_tick_never_exceeds_the_interval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        get_config().daemon.consolidation_tick_minutes = 60
        get_config().consolidation.run_at = "03:30"
        monkeypatch.setattr(daemon_mod, "_utcnow", lambda: datetime(2026, 11, 26, 9, 0, tzinfo=UTC))
        assert daemon_mod.consolidation_interval() == 3600.0
