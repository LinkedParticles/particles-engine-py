# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A git command over a local checkout starts no program the checkout's config names (RC3).

A repository's own ``.git/config`` can declare a partial-clone remote. Reading
an object the repository lacks then fetches it, through the program
``core.sshCommand`` or the remote's ``uploadpack`` names, so ``git tag -l`` over
an unpacked archive ran a program the archive chose. ``GIT_LOCAL_ARGS`` turned
off ``core.fsmonitor`` alone, and the guard over it checked only that a file
mentioned the name.

The invariant below reads each spawn instead: every git child in ``particles/``
gets its environment from :func:`particles.url_safety.local_git_env` (a local
checkout) or :func:`particles.url_safety.isolated_git_env` (a fetched one).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import os
import subprocess
from pathlib import Path

import pytest

from particles.url_safety import GIT_LOCAL_ARGS, local_git_env
from tests.test_trusted_program_lookup import (
    PKG,
    _dotted,
    _enclosing_functions,
    _env_calls,
    _Function,
    _head,
    _spawn_kind,
)

_GIT_ENVS = frozenset({"local_git_env", "isolated_git_env"})


# ---------------------------------------------------------------------------
# The invariant
# ---------------------------------------------------------------------------


def _names_git(node: ast.AST) -> bool:
    return any(isinstance(sub, ast.Constant) and sub.value == "git" for sub in ast.walk(node))


def _git_spawns(tree: ast.Module) -> list[tuple[str, ast.Call, ast.AST]]:
    """Every spawn that runs git, or may: a program not read statically, in a file naming git."""
    owner: dict[int, tuple[str, ast.AST]] = {}
    for name, func in _enclosing_functions(tree):
        for sub in ast.walk(func):
            if isinstance(sub, ast.Call):
                owner[id(sub)] = (name, func)
    found: list[tuple[str, ast.Call, ast.AST]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kind = _spawn_kind(node)
        if kind is None:
            continue
        name, func = owner.get(id(node), ("<module>", tree))
        head = _head(node, kind, _Function(func))
        if isinstance(head, ast.Constant):
            if head.value == "git":
                found.append((name, node, func))
        elif head is not None and _dotted(head) == "sys.executable":
            continue
        elif _names_git(tree):
            found.append((name, node, func))
    return found


def test_every_git_spawn_takes_an_environment_that_starts_no_transport() -> None:
    seen: set[tuple[str, str]] = set()
    bad: list[str] = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        for name, call, func in _git_spawns(ast.parse(path.read_text(encoding="utf-8"))):
            seen.add((rel, name))
            if not _env_calls(call, _GIT_ENVS, func):
                bad.append(f"{rel}:{call.lineno} ({name})")
    assert not bad, (
        "a git spawn whose env= is not built by url_safety.local_git_env (a checkout "
        "already on this machine) or isolated_git_env (a fetched one): " + ", ".join(bad)
    )
    # The scan still sees the call sites it exists for.
    assert {
        ("api/cli/subjects.py", "_checkout_files"),
        ("api/cli/subjects.py", "_git_lines"),
        ("api/cli/_projection_git.py", "_git_raw"),
        ("api/cli/hook.py", "_git"),
        ("benchmark/query_latency/cell.py", "_cmd"),
        ("ingest/importers/github.py", "_clone_gist_files"),
    } <= seen


def test_the_scan_catches_the_shape_that_shipped() -> None:
    source = (
        "import os, subprocess\n"
        "def q(repo):\n"
        "    env = dict(os.environ)\n"
        "    subprocess.run(['git', *GIT_LOCAL_ARGS, '-C', repo, 'tag'], env=env)\n"
    )
    spawns = _git_spawns(ast.parse(source))
    assert len(spawns) == 1
    assert not _env_calls(spawns[0][1], _GIT_ENVS, spawns[0][2])


def test_local_git_env_drops_what_redirects_or_configures_git() -> None:
    env = local_git_env(
        {
            "PATH": f".{os.pathsep}/usr/bin",
            "HOME": "/home/x",
            "GIT_DIR": "/elsewhere/.git",
            "GIT_CONFIG_GLOBAL": "/elsewhere/config",
            "GIT_CONFIG_KEY_0": "core.sshCommand",
            "GIT_SSH_COMMAND": "/elsewhere/program",
            "GIT_ALLOW_PROTOCOL": "ssh",
            "GIT_NO_LAZY_FETCH": "0",
            "GIT_AUTHOR_NAME": "A",
        }
    )
    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/home/x",
        "GIT_AUTHOR_NAME": "A",
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_NO_LAZY_FETCH": "1",
    }


# ---------------------------------------------------------------------------
# Behaviour, over a repository whose config names a program
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


def _drop_object(repo: Path, name: str) -> None:
    oid = _git(repo, "rev-parse", name)
    (repo / ".git" / "objects" / oid[:2] / oid[2:]).unlink()


def _recorder(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "program-ran"
    program = tmp_path / "recorder.sh"
    program.write_text(f"#!/bin/sh\n: > '{marker}'\nexit 1\n")
    program.chmod(0o755)
    return program, marker


def _name_transport(repo: Path, program: Path, how: str) -> None:
    url, key = {
        "ssh": ("ssh://invalid.test/repo", "core.sshCommand"),
        "uploadpack": (str(repo), "remote.origin.uploadpack"),
    }[how]
    for name, value in (
        ("core.repositoryformatversion", "1"),
        ("extensions.partialClone", "origin"),
        ("remote.origin.promisor", "true"),
        ("remote.origin.url", url),
        (key, str(program)),
    ):
        _git(repo, "config", name, value)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    for name in ("in", "out", "memory"):
        (path / name).mkdir(parents=True)
        (path / name / "a.md").write_text(name)
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "t")
    _git(path, "config", "user.email", "t@example.org")
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "one", "--no-gpg-sign")
    return path


def _work_refs(repo: Path) -> None:
    from particles.api.cli.subjects import _checkout_work_refs

    _git(repo, "tag", "-a", "-m", "x", "v1", "--no-sign")
    _drop_object(repo, "v1")
    _checkout_work_refs(repo)


def _files(repo: Path) -> None:
    from particles.api.cli.subjects import _checkout_files

    _git(repo, "sparse-checkout", "set", "--cone", "--sparse-index", "in")
    _drop_object(repo, "HEAD:out")
    _checkout_files(repo)


def _commit(repo: Path) -> str:
    from particles.api.cli._projection_git import commit_projection

    (repo / "memory" / "a.md").write_text("two\n")
    return asyncio.run(
        commit_projection(
            repo / "memory",
            store="default",
            outcome="written",
            body="- a\n",
            snapshot=None,
            run_id="00000000",
        )
    )


def _history(repo: Path) -> None:
    _drop_object(repo, "HEAD:memory")
    _commit(repo)


@pytest.mark.parametrize("how", ["ssh", "uploadpack"])
@pytest.mark.parametrize("read", [_work_refs, _files, _history])
def test_a_missing_object_starts_no_program_the_config_names(
    repo: Path, tmp_path: Path, read: object, how: str
) -> None:
    program, marker = _recorder(tmp_path)
    _name_transport(repo, program, how)
    with contextlib.suppress(BaseException):  # it may fail on the missing object
        read(repo)  # type: ignore[operator]
    assert not marker.exists(), "a program named by the checkout's own config ran"


@pytest.mark.parametrize("how", ["ssh", "uploadpack"])
def test_an_older_git_is_covered_by_the_transport_refusal_alone(
    repo: Path, tmp_path: Path, how: str
) -> None:
    """``GIT_NO_LAZY_FETCH`` is recent; an empty ``GIT_ALLOW_PROTOCOL`` holds without it."""
    program, marker = _recorder(tmp_path)
    _git(repo, "tag", "-a", "-m", "x", "v1", "--no-sign")
    _drop_object(repo, "v1")
    _name_transport(repo, program, how)
    argv = ["git", *GIT_LOCAL_ARGS, "-C", str(repo), "rev-list", "--all"]
    env = local_git_env(os.environ)
    del env["GIT_NO_LAZY_FETCH"]
    subprocess.run(argv, env=env, capture_output=True, check=False)
    assert not marker.exists()
    # Control: with transports allowed, the same command does run the program.
    del env["GIT_ALLOW_PROTOCOL"]
    subprocess.run(argv, env=env, capture_output=True, check=False)
    assert marker.exists(), "the repository no longer sets up the case under test"


def test_the_history_step_skips_a_repository_whose_config_defines_a_hook(
    repo: Path, tmp_path: Path
) -> None:
    """``core.hooksPath`` does not cover a hook defined in config (git 2.54)."""
    program, marker = _recorder(tmp_path)
    _git(repo, "config", "hook.x.command", str(program))
    _git(repo, "config", "hook.x.event", "post-index-change")
    marker.unlink(missing_ok=True)
    assert _commit(repo) == "skipped: command-driver-configured"
    assert not marker.exists()


def test_the_history_step_skips_a_repository_naming_a_gc_program(repo: Path) -> None:
    _git(repo, "config", "gc.recentObjectsHook", "/nonexistent/program")
    assert _commit(repo) == "skipped: command-driver-configured"


@pytest.mark.parametrize("subsection", ["m", "m\udcff", "m.n", "M"])
@pytest.mark.parametrize(
    "key",
    [
        "filter.{}.clean",
        "filter.{}.smudge",
        "filter.{}.process",
        "diff.{}.textconv",
        "diff.{}.command",
        "merge.{}.driver",
        "hook.{}.command",
    ],
)
def test_a_program_setting_is_refused_whatever_bytes_name_it(
    repo: Path, monkeypatch: pytest.MonkeyPatch, key: str, subsection: str
) -> None:
    """A pattern matched under a UTF-8 locale skips a name that is not UTF-8 (RE4)."""
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    section, last = key.split(".{}.")
    line = f'[{section} "{subsection}"]\n\t{last} = /nonexistent/program\n'
    with (repo / ".git" / "config").open("ab") as config:
        config.write(line.encode("utf-8", "surrogateescape"))
    assert _commit(repo) == "skipped: command-driver-configured"


def _nest(repo: Path, program: Path, how: str) -> Path:
    """A repository under ``memory/`` with a changed file and a program in its own config."""
    nested = repo / "memory" / "sub dir" / "nested"
    nested.mkdir(parents=True)
    _git(nested, "init", "-q")
    (nested / ".gitattributes").write_text("* filter=m diff=m\n")
    (nested / "a.md").write_text("one\n")
    _git(nested, "add", ".")
    _git(nested, "commit", "-qm", "x", "--no-gpg-sign")
    if how != "untracked":
        _git(repo, "add", "memory")
        _git(repo, "commit", "-qm", "gitlink", "--no-gpg-sign")
    if how == "forced":
        # The checkout's own word on the submodule outranks diff.ignoreSubmodules.
        (repo / ".gitmodules").write_text(
            '[submodule "n"]\n\tpath = memory/sub dir/nested\n\turl = ./n\n\tignore = none\n'
        )
        _git(repo, "config", "submodule.n.ignore", "none")
    for key in (
        "filter.m.clean",
        "filter.m.process",
        "diff.m.textconv",
        "diff.external",
        "core.fsmonitor",
        "core.sshCommand",
        "core.editor",
    ):
        _git(nested, "config", key, str(program))
    (nested / "a.md").write_text("two\n")
    return nested


@pytest.mark.parametrize("listable", [True, False])
@pytest.mark.parametrize("how", ["untracked", "gitlink", "forced"])
def test_a_repository_nested_in_the_checkout_starts_no_program(
    repo: Path, tmp_path: Path, how: str, listable: bool
) -> None:
    """Its own config names the program; the outer repository's names none (RD4, RD8)."""
    from particles.api.cli.subjects import _checkout_files, _checkout_work_refs

    program, marker = _recorder(tmp_path)
    nested = _nest(repo, program, how)
    marker.unlink(missing_ok=True)
    if not listable:  # it can be entered, so git still finds the repository (RE5)
        nested.chmod(0o300)
    try:
        for turn in ("two\n", "three\n"):  # one cycle may record it, the next visits it
            (repo / "memory" / "b.md").write_text(turn)
            assert _commit(repo).startswith("committed ")
        _checkout_files(repo)
        _checkout_work_refs(repo)
    finally:
        nested.chmod(0o700)
    assert not marker.exists(), "a program the nested repository's config names ran"
    # Control: staging the nested checkout does run it, for the case it was tracked.
    if how != "untracked":
        with contextlib.suppress(subprocess.CalledProcessError):
            _git(repo, "add", "memory")
        assert marker.exists(), "the repository no longer sets up the case under test"
    assert nested.exists()


def test_the_history_step_still_commits_in_an_ordinary_repository(repo: Path) -> None:
    assert _commit(repo).startswith("committed ")


def test_the_checkout_reads_still_answer(repo: Path) -> None:
    from particles.api.cli.subjects import _checkout_files, _checkout_work_refs

    _git(repo, "tag", "v1")
    _git(repo, "config", "remote.origin.url", "https://github.com/Owner/repo.git")
    assert _checkout_files(repo)[1] == ["in/a.md", "memory/a.md", "out/a.md"]
    _key, origin, tags, commits = _checkout_work_refs(repo)
    assert (origin, tags, len(commits)) == ("Owner/repo", ["v1"], 1)
