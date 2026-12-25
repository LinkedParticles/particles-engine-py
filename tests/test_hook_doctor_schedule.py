# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""What ``hook doctor`` and ``config validate`` say about ``consolidation.run_at``."""

from __future__ import annotations

import plistlib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from particles.api.cli import _codex_schedule
from particles.api.cli import hook as hook_mod
from particles.api.cli._codex_schedule import Schedule
from particles.config import get_config, reset_config

DSN = "sqlite+aiosqlite:////tmp/particles-schedule-test.db"


def _job(identity: str, path: Path | None, *, enabled: bool = True) -> Schedule:
    return Schedule(identity, "sqlite:/tmp/particles-schedule-test.db", enabled, True, path, {})


def _plist(tmp_path: Path, **keys: object) -> Path:
    path = tmp_path / "dev.particles.consolidate.plist"
    path.write_bytes(plistlib.dumps({"Label": "dev.particles.consolidate", **keys}))
    return path


@pytest.fixture
def on_macos_with_run_at(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hook_mod.sys, "platform", "darwin")
    get_config().consolidation.run_at = "03:30"


def _discover_returns(monkeypatch: pytest.MonkeyPatch, jobs: list[Schedule]) -> None:
    monkeypatch.setattr(_codex_schedule, "discover", lambda *_a, **_k: jobs)


def test_silent_without_run_at(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> list[Schedule]:
        raise AssertionError("discover must not run without run_at")

    monkeypatch.setattr(hook_mod.sys, "platform", "darwin")
    monkeypatch.setattr(_codex_schedule, "discover", boom)
    assert hook_mod._check_schedule_against_run_at(DSN) == []


def test_a_calendar_launch_agent_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_macos_with_run_at: None
) -> None:
    path = _plist(tmp_path, StartCalendarInterval={"Hour": 3, "Minute": 30})
    _discover_returns(monkeypatch, [_job("dev.particles.consolidate", path)])
    (line,) = hook_mod._check_schedule_against_run_at(DSN)
    assert line.startswith("schedule: ⚠ dev.particles.consolidate fires at a fixed time")


def test_an_interval_launch_agent_is_not_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_macos_with_run_at: None
) -> None:
    # An hourly retry is what run_at is for.
    path = _plist(tmp_path, StartInterval=3600)
    _discover_returns(monkeypatch, [_job("dev.particles.consolidate", path)])
    assert hook_mod._check_schedule_against_run_at(DSN) == []


def test_a_disabled_job_is_not_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_macos_with_run_at: None
) -> None:
    path = _plist(tmp_path, StartCalendarInterval={"Hour": 3})
    _discover_returns(monkeypatch, [_job("dev.particles.consolidate", path, enabled=False)])
    assert hook_mod._check_schedule_against_run_at(DSN) == []


def test_a_crontab_line_is_flagged_conditionally(
    monkeypatch: pytest.MonkeyPatch, on_macos_with_run_at: None
) -> None:
    _discover_returns(monkeypatch, [_job("crontab:3", None)])
    (line,) = hook_mod._check_schedule_against_run_at(DSN)
    assert "if the line fires at a fixed hour with this config" in line


def test_a_relative_store_path_is_named(
    monkeypatch: pytest.MonkeyPatch, on_macos_with_run_at: None
) -> None:
    def boom(*_a: object, **_k: object) -> list[Schedule]:
        raise AssertionError("discover must not run for an unmatchable store")

    monkeypatch.setattr(_codex_schedule, "discover", boom)
    (line,) = hook_mod._check_schedule_against_run_at("sqlite+aiosqlite:///./particles.db")
    assert "the store's path is not absolute" in line
    assert "Codex" not in line


def test_an_inventory_failure_is_a_note(
    monkeypatch: pytest.MonkeyPatch, on_macos_with_run_at: None
) -> None:
    def refuse(*_a: object, **_k: object) -> list[Schedule]:
        raise ValueError("cannot inventory user crontab")

    monkeypatch.setattr(_codex_schedule, "discover", refuse)
    (line,) = hook_mod._check_schedule_against_run_at(DSN)
    assert line == (
        "schedule: could not inventory consolidation jobs for this store "
        "(cannot inventory user crontab)"
    )


def test_config_validate_warns_that_the_interval_has_no_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.api.cli import app

    pinned = tmp_path / "operator.yaml"
    pinned.write_text(
        "consolidation:\n  run_at: '03:30'\n  time_zone: America/Los_Angeles\n"
        "  min_interval_hours: 8\n"
    )
    monkeypatch.setenv("PARTICLES_CONFIG", str(pinned))
    reset_config()
    result = CliRunner().invoke(app, ["config", "validate"])
    assert "consolidation.min_interval_hours (8) has no effect" in result.stderr


def test_config_validate_rejects_an_unknown_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.api.cli import app

    pinned = tmp_path / "operator.yaml"
    pinned.write_text("consolidation:\n  run_at: '03:30'\n  time_zone: Pacific/Nowhere\n")
    monkeypatch.setenv("PARTICLES_CONFIG", str(pinned))
    reset_config()
    result = CliRunner().invoke(app, ["config", "validate"])
    assert result.exit_code != 0
    assert "unknown IANA time zone 'Pacific/Nowhere'" in result.output + result.stderr
