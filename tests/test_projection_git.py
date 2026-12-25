# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for particles/api/cli/_projection_git.py — git-versioned history.

Covers the two things the ADR calls out explicitly: the **degrade-when-not-a-
git-repo** path (the feature is simply inert, never an error) and the
**commit-message shape** (run id + ranking-delta summary), exercised against a
real temp git repo. Plus the pure delta/ordering helpers and the
failure-isolation guarantees (nothing-to-commit, memory-dir-only staging).

Git is invoked as a plain subprocess (not the Anthropic integration seam), so
these run under ``pytest -m "not integration"``.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from particles.api.cli._projection_git import (
    _ordered_bullet_ids,
    build_commit_message,
    commit_projection,
    format_delta,
    new_run_id,
)
from tests._client_fixtures import _GIT_REDIRECT_VARS


@pytest.fixture(autouse=True)
def _clean_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip inherited git-context env vars (GIT_DIR, …).

    The suite may run inside a git hook (pre-commit), which exports GIT_DIR /
    GIT_INDEX_FILE pointing at the outer repo. Those would hijack the tmp-repo
    ``git -C`` calls in these tests (both the test helpers and the code under
    test), so clear them for every test here — production runs from a
    SessionEnd hook where they are never set.
    """
    for var in _GIT_REDIRECT_VARS:
        monkeypatch.delenv(var, raising=False)


# A rendered memory-index region body: ranked bullets (order = ranking) each
# ending in a `p-<shortid>` handle, plus the sources trailer.
_BODY_V1 = (
    "- Mac sleep severs subagent streams `p-aaaa11`\n"
    "- uv parses pyproject.toml on every run `p-bbbb22`\n"
    "- The live store is named particles.db `p-cccc33`\n"
    "\n"
    "<!-- sources: p-aaaa11, p-bbbb22, p-cccc33 -->\n"
)
# V2: cccc33 dropped, dddd44 added, and the top belief changed (bbbb22 first).
_BODY_V2 = (
    "- uv parses pyproject.toml on every run `p-bbbb22`\n"
    "- Mac sleep severs subagent streams `p-aaaa11`\n"
    "- A brand new belief worth recalling `p-dddd44`\n"
    "\n"
    "<!-- sources: p-aaaa11, p-bbbb22, p-dddd44 -->\n"
)


def _git(repo: Path, *args: str) -> str:
    # Scrubbed here too, not only by the fixtures: ``_init_repo`` runs
    # ``git init``, which under an inherited GIT_DIR re-initialises the outer
    # repository as bare.
    env = {k: v for k, v in os.environ.items() if k not in _GIT_REDIRECT_VARS}
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Test Operator")
    _git(path, "config", "user.email", "op@example.test")
    return path


# ---------------------------------------------------------------------------
# Pure helpers — ordering + delta + message shape
# ---------------------------------------------------------------------------


def test_ordered_bullet_ids_is_rank_order() -> None:
    assert _ordered_bullet_ids(_BODY_V1) == ["aaaa11", "bbbb22", "cccc33"]
    assert _ordered_bullet_ids(None) == []
    assert _ordered_bullet_ids("<!-- sources: p-x -->\n") == []


def test_delta_initial_render() -> None:
    # No prior snapshot ⇒ initial render, count only.
    assert format_delta(_BODY_V1, None, max_excerpts=6) == "delta: initial render (3 beliefs)"


def test_delta_reports_added_removed_and_top_change() -> None:
    out = format_delta(_BODY_V2, _BODY_V1, max_excerpts=6)
    head = out.splitlines()[0]
    assert head.startswith("delta: +1 −1 beliefs")
    assert "top: p-aaaa11 → p-bbbb22" in head
    # The added and removed beliefs each get an excerpt line with their handle.
    assert "  + A brand new belief worth recalling `p-dddd44`" in out
    assert "  - The live store is named particles.db `p-cccc33`" in out


def test_delta_no_change() -> None:
    assert format_delta(_BODY_V1, _BODY_V1, max_excerpts=6) == "delta: no ranking change"


def test_delta_excerpts_are_capped_but_totals_are_truthful() -> None:
    body = "".join(f"- belief number {i} `p-{i:06d}`\n" for i in range(10))
    out = format_delta(body, "", max_excerpts=3)
    # Count line states the true total (10 added), excerpts capped at 3 + a
    # "… (N more)" marker — a large delta is never silently truncated.
    assert out.splitlines()[0].startswith("delta: +10 −0 beliefs")
    assert out.count("  + ") == 3
    assert "  … (7 more)" in out


def test_commit_message_shape() -> None:
    msg = build_commit_message(
        store="default",
        outcome="rendered",
        run_id="deadbeef",
        body=_BODY_V2,
        snapshot=_BODY_V1,
        max_excerpts=6,
    )
    lines = msg.splitlines()
    assert lines[0] == "memory-projection: rendered memory-index (default)"
    assert "run-id: deadbeef" in lines
    assert any(line.startswith("delta: +1 −1 beliefs") for line in lines)
    assert lines[-1] == "Projected view of the particle store (source of truth: default)."


def test_new_run_id_is_short_hex() -> None:
    rid = new_run_id()
    assert len(rid) == 8
    assert all(c in "0123456789abcdef" for c in rid)


# ---------------------------------------------------------------------------
# commit_projection — the async git step (real temp repo)
# ---------------------------------------------------------------------------


def _commit(memory_dir: Path, *, body: str, snapshot: str | None, outcome: str = "rendered") -> str:
    return asyncio.run(
        commit_projection(
            memory_dir,
            store="default",
            outcome=outcome,
            body=body,
            snapshot=snapshot,
            run_id="deadbeef",
        )
    )


def test_degrades_silently_when_not_a_git_repo(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")
    # No `git init` anywhere above tmp_path ⇒ inert, never an error.
    assert _commit(memory_dir, body=_BODY_V1, snapshot=None) == "skipped: not-a-git-repo"


def test_commits_render_with_structured_message(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "memrepo")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")

    status = _commit(memory_dir, body=_BODY_V1, snapshot=None, outcome="created")
    assert status.startswith("committed ")

    message = _git(repo, "log", "-1", "--format=%B")
    assert message.splitlines()[0] == "memory-projection: created memory-index (default)"
    assert "run-id: deadbeef" in message
    assert "delta: initial render (3 beliefs)" in message
    # The MEMORY.md was actually committed.
    tracked = _git(repo, "ls-files").split()
    assert "memory/MEMORY.md" in tracked


def test_nothing_to_commit_is_skipped(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "memrepo")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")
    assert _commit(memory_dir, body=_BODY_V1, snapshot=None).startswith("committed ")
    # Second call with no file change ⇒ no empty commit.
    assert _commit(memory_dir, body=_BODY_V1, snapshot=_BODY_V1) == "skipped: nothing-to-commit"


def test_only_memory_dir_is_staged_never_git_add_all(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "memrepo")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")
    # An unrelated operator file sitting elsewhere in the same repo…
    (repo / "operator_notes.txt").write_text("private, not ours\n", encoding="utf-8")

    assert _commit(memory_dir, body=_BODY_V1, snapshot=None).startswith("committed ")
    tracked = _git(repo, "ls-files").split()
    assert "memory/MEMORY.md" in tracked
    assert "operator_notes.txt" not in tracked  # never swept into our commit


# ---------------------------------------------------------------------------
# Security review D27: the enclosing repository's config runs nothing
# ---------------------------------------------------------------------------


def test_repository_hooks_never_run(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "memrepo")
    marker = tmp_path / "hook-ran"
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    for name in ("pre-commit", "commit-msg", "post-commit"):
        hook = hooks / name
        hook.write_text(f"#!/bin/sh\necho {name} >> {marker}\n", encoding="utf-8")
        hook.chmod(0o755)
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")

    assert _commit(memory_dir, body=_BODY_V1, snapshot=None).startswith("committed ")
    assert not marker.exists()


def test_a_planted_hooks_path_is_overridden(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "memrepo")
    marker = tmp_path / "hook-ran"
    planted = tmp_path / "planted-hooks"
    planted.mkdir()
    hook = planted / "pre-commit"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    hook.chmod(0o755)
    _git(repo, "config", "core.hooksPath", str(planted))
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")

    assert _commit(memory_dir, body=_BODY_V1, snapshot=None).startswith("committed ")
    assert not marker.exists()


def test_a_repository_filter_driver_skips_the_commit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "memrepo")
    marker = tmp_path / "filter-ran"
    _git(repo, "config", "filter.planted.clean", f"sh -c 'touch {marker}; cat'")
    (repo / ".gitattributes").write_text("*.md filter=planted\n", encoding="utf-8")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")

    assert _commit(memory_dir, body=_BODY_V1, snapshot=None) == "skipped: command-driver-configured"
    assert not marker.exists()


def _repo_with_included_driver(tmp_path: Path, *, conditional: bool) -> tuple[Path, Path]:
    """A repository whose filter driver lives in a file its config includes."""
    repo = _init_repo(tmp_path / "memrepo")
    marker = tmp_path / "driver-ran"
    driver = tmp_path / "driver.sh"
    driver.write_text(f"#!/bin/sh\ntouch {marker}\ncat\n", encoding="utf-8")
    driver.chmod(0o755)
    included = tmp_path / "included.cfg"
    included.write_text(f'[filter "planted"]\n\tclean = {driver}\n', encoding="utf-8")
    if conditional:
        _git(repo, "config", f"includeIf.gitdir:{repo.resolve()}/.git.path", str(included))
    else:
        _git(repo, "config", "include.path", str(included))
    (repo / ".gitattributes").write_text("*.md filter=planted\n", encoding="utf-8")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")
    return memory_dir, marker


@pytest.mark.parametrize("conditional", [False, True], ids=["include.path", "includeIf"])
def test_an_included_filter_driver_skips_the_commit(tmp_path: Path, conditional: bool) -> None:
    """A driver reached through include.path or includeIf is seen and never run.

    Security review 2026-10-24-2 (the D27 include bypass): the check read
    ``--local`` and ``--worktree``, which follow no include, while ``git add``
    does, so the included driver ran.
    """
    memory_dir, marker = _repo_with_included_driver(tmp_path, conditional=conditional)
    assert _commit(memory_dir, body=_BODY_V1, snapshot=None) == "skipped: command-driver-configured"
    assert not marker.exists()


@pytest.mark.parametrize("filtered", [True, False])
def test_a_file_an_operators_global_filter_applies_to_skips_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filtered: bool
) -> None:
    """A global filter may read the repository's config and start what it names (RE10)."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    marker = tmp_path / "filter-ran"
    (home / ".gitconfig").write_text(
        f'[filter "operator"]\n\tclean = touch {marker} && cat\n', encoding="utf-8"
    )
    repo = _init_repo(tmp_path / "memrepo")
    pattern = "*.md" if filtered else "*.bin"
    (repo / ".gitattributes").write_text(f"{pattern} filter=operator\n", encoding="utf-8")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")

    status = _commit(memory_dir, body=_BODY_V1, snapshot=None)
    assert status == "skipped: filter-configured" if filtered else status.startswith("committed ")
    assert not marker.exists()


def test_a_repository_signing_program_skips_a_signed_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With signing on, a repository-named ``gpg.program`` is never run."""
    from particles.config import reset_config

    cfg = tmp_path / "config.yaml"
    cfg.write_text("agent_memory:\n  projection:\n    git:\n      sign: true\n", encoding="utf-8")
    monkeypatch.setenv("PARTICLES_CONFIG", str(cfg))
    reset_config()
    repo = _init_repo(tmp_path / "memrepo")
    marker = tmp_path / "gpg-ran"
    _git(repo, "config", "gpg.program", f"sh -c 'touch {marker}'")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")

    assert _commit(memory_dir, body=_BODY_V1, snapshot=None) == "skipped: command-driver-configured"
    assert not marker.exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gpg.ssh.defaultKeyCommand", "{program}"),
        ("gpg.ssh.program", "{program}"),
        ("gpg.x509.program", "{program}"),
        ("gpg.format", "ssh"),
    ],
)
def test_any_repository_gpg_setting_skips_a_signed_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    """With signing on, no signing program or format the repository names is used (Q31).

    The audit's proof is the first case: ``gpg.format=ssh`` with a repository
    ``gpg.ssh.defaultKeyCommand`` ran the key command, since only
    ``gpg.*.program`` was refused.
    """
    from particles.config import reset_config

    cfg = tmp_path / "config.yaml"
    cfg.write_text("agent_memory:\n  projection:\n    git:\n      sign: true\n", encoding="utf-8")
    monkeypatch.setenv("PARTICLES_CONFIG", str(cfg))
    reset_config()
    repo = _init_repo(tmp_path / "memrepo")
    marker = tmp_path / "program-ran"
    program = tmp_path / "program.sh"
    program.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n", encoding="utf-8")
    program.chmod(0o755)
    _git(repo, "config", "gpg.format", "ssh")
    _git(repo, "config", "commit.gpgSign", "true")
    _git(repo, "config", key, value.format(program=program))
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")

    assert _commit(memory_dir, body=_BODY_V1, snapshot=None) == "skipped: command-driver-configured"
    assert not marker.exists()


def test_a_repository_gpg_setting_does_not_block_an_unsigned_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With signing off the commit passes --no-gpg-sign, so a gpg setting is harmless."""
    repo = _init_repo(tmp_path / "memrepo")
    _git(repo, "config", "gpg.ssh.defaultKeyCommand", "false")
    memory_dir = repo / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(_BODY_V1, encoding="utf-8")
    assert _commit(memory_dir, body=_BODY_V1, snapshot=None).startswith("committed ")


# ---------------------------------------------------------------------------
# What the commit records, now that it stages without ``git add``
# ---------------------------------------------------------------------------


def test_the_commit_records_what_git_add_would(tmp_path: Path) -> None:
    """New, changed, deleted, ignored, executable, linked, oddly named and swapped files."""
    repo = _init_repo(tmp_path / "repo")
    memory = repo / "memory"
    (memory / "deep").mkdir(parents=True)
    (repo / ".gitignore").write_text("*.tmp\n")
    for name in ("a.md", "gone.md", "swap", "deep/b.md"):
        (memory / name).write_text(f"{name}\n")
    assert _commit(memory, body="- a\n", snapshot=None).startswith("committed ")

    (memory / "a.md").write_text("changed\n")
    (memory / "gone.md").unlink()
    (memory / "swap").unlink()
    (memory / "swap").mkdir()
    (memory / "swap" / "in.md").write_text("in\n")
    (memory / "x.tmp").write_text("ignored\n")
    (memory / 'quote" \u00e9.md').write_text("odd\n")
    (memory / '"lead.md').write_text("odd\n")
    (memory / "run.sh").write_text("#!/bin/sh\n")
    (memory / "run.sh").chmod(0o755)
    (memory / "link").symlink_to("a.md")
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", str(repo), str(other))
    _git(other, "config", "user.name", "x")
    _git(other, "config", "user.email", "x@example.test")
    shutil.copy(repo / ".gitignore", other / ".gitignore")
    shutil.rmtree(other / "memory")
    shutil.copytree(memory, other / "memory", symlinks=True)
    _git(other, "add", "memory")

    assert _commit(memory, body="- a\n", snapshot=None).startswith("committed ")
    assert _git(repo, "rev-parse", "HEAD:memory") == _git(other, "write-tree", "--prefix=memory/")
    assert _git(repo, "status", "--porcelain", "memory") == ""


def test_a_deletion_is_recorded_in_a_sha256_repository(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    shutil.rmtree(repo / ".git")
    _git(repo, "init", "-q", "--object-format=sha256")
    _git(repo, "config", "user.name", "Test Operator")
    _git(repo, "config", "user.email", "op@example.test")
    for name in ("a.md", "gone.md"):
        (repo / name).write_text(f"{name}\n")
    assert _commit(repo, body="- a\n", snapshot=None).startswith("committed ")
    (repo / "gone.md").unlink()
    assert _commit(repo, body="- a\n", snapshot=None).startswith("committed ")
    assert _git(repo, "ls-tree", "--name-only", "HEAD").split() == ["a.md"]


def test_a_first_commit_and_a_waiting_merge(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    (repo / "MEMORY.md").write_text(_BODY_V1)
    assert _commit(repo, body=_BODY_V1, snapshot=None).startswith("committed ")
    (repo / ".git" / "MERGE_HEAD").write_text(_git(repo, "rev-parse", "HEAD"))
    (repo / "MEMORY.md").write_text(_BODY_V2)
    assert _commit(repo, body=_BODY_V2, snapshot=_BODY_V1) == "skipped: merge-in-progress"
