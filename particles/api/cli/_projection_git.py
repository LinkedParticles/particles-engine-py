# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Optional git-versioned history of the projected ``MEMORY.md`` view.

The terminal, best-effort step of ``run_projection_cycle``: when
``agent_memory.projection.git.enabled`` **and** the memory directory is inside a
git repo, commit the render with a structured message (run id + ranking-delta
summary), giving operators a diffable, rollback-able history of the *view* while
the store stays truth. The store is the source of truth; this history
is a bonus.

Every git failure degrades **silently** — not a repo, detached HEAD, nothing to
commit, missing identity, unsigned, permission denied — logged at ``debug`` and
returned as a telemetry string; :func:`commit_projection` never raises. The
SDK repo's GPG-signing requirement is never imposed on the operator's repo:
signing defaults off so an unattended SessionEnd-hook commit can
never block on a signing agent.

Surface-tier (imports config only). Git is invoked via ``asyncio`` subprocess so
the async cycle never blocks on a child process.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path

from particles.config import get_config
from particles.url_safety import GIT_LOCAL_ARGS, local_git_env

log = logging.getLogger(__name__)

#: Settings passed on every invocation so the repository's own configuration
#: cannot make this unattended step run a program: no hooks, no fsmonitor
#: daemon, no pager. The memory directory may sit inside a repository the owner
#: did not create (security review D27).
_HARDENING_CONFIG = (
    ("core.hooksPath", os.devnull),
    ("core.fsmonitor", "false"),
    ("core.pager", "cat"),
)

#: Settings, by section and last name, that name a program git runs while it
#: stages, compares or commits. One in the repository's own config skips the
#: commit: the history is a bonus, never worth running a stranger's command. A
#: hook defined in config (``hook.<name>.command``, git 2.54) is not covered by
#: ``core.hooksPath`` (RC3).
_COMMAND_CONFIG = {
    b"filter": frozenset({b"clean", b"smudge", b"process"}),
    b"diff": frozenset({b"textconv", b"command"}),
    b"merge": frozenset({b"driver"}),
    b"hook": frozenset({b"command"}),
    b"gc": frozenset({b"recentobjectshook"}),
}

#: Checked only when ``agent_memory.projection.git.sign`` lets the commit sign
#: (the completeness critic's note on D27): any ``gpg.*`` setting in the
#: repository's own config skips the commit. Several of them name a program
#: (``gpg.program``, ``gpg.<format>.program``, ``gpg.ssh.defaultKeyCommand``)
#: and ``gpg.format`` picks which one runs, so signing follows the operator's
#: global choice or does not happen (security review 2026-10-25-1, Q31). The
#: repository's ``user.signingKey`` (which key signs) and ``commit.gpgSign`` /
#: ``tag.gpgSign`` count too: git reports names lower-cased (W70).
_SIGNING_KEYS = frozenset({b"user.signingkey", b"commit.gpgsign", b"tag.gpgsign"})

#: The config scopes a repository controls. A file the repository's config
#: pulls in through ``include.path`` or ``includeIf`` reports the scope of the
#: file that included it, so it lands here too (security review 2026-10-24-2,
#: the D27 include bypass). The ``command`` scope is what the environment and
#: ``-c`` set; the environment's share is dropped before git starts, and this
#: module's own ``-c`` settings name no program (2026-10-28-2, AA60).
_REPOSITORY_SCOPES = frozenset({b"local", b"worktree", b"command"})

#: The mode git records a submodule under.
_GITLINK = b"160000"

#: The trailing ``p-<shortid>`` handle on a rendered memory-index bullet
#: (§4 / ``render.markdown.format_memory_bullet``). The last such
#: token on a ``- `` line is the bullet's particle handle.
_BULLET_HANDLE_RE = re.compile(r"`p-([0-9a-fA-F]+)`")


def new_run_id() -> str:
    """Mint a short (8-hex) identifier for one projection cycle.

    Also returned in the cycle's telemetry, so a commit in the operator's
    history correlates with the hook-log entry for that run. A single seam so
    tests can pin the run id and assert the commit-message shape.
    """
    return uuid.uuid4().hex[:8]


def _ordered_bullet_ids(text: str | None) -> list[str]:
    """The ranked ``p-<shortid>`` handles of a rendered region body, in order.

    One entry per ``- `` bullet line (the ranking is line order); the handle is
    the last backticked ``p-<hex>`` token on the line. Non-bullet lines (the
    sources trailer, blanks) are ignored. ``None`` / empty ⇒ ``[]``.
    """
    if not text:
        return []
    ids: list[str] = []
    for line in text.splitlines():
        if not line.lstrip().startswith("- "):
            continue
        handles = _BULLET_HANDLE_RE.findall(line)
        if handles:
            ids.append(handles[-1].lower())
    return ids


def _excerpt_for(text: str, short_id: str, *, limit: int = 80) -> str:
    """A trimmed one-line content excerpt for the bullet carrying ``short_id``."""
    for line in text.splitlines():
        handles = _BULLET_HANDLE_RE.findall(line)
        if handles and handles[-1].lower() == short_id:
            body = _BULLET_HANDLE_RE.sub("", line).lstrip("- ").strip()
            return body[:limit].rstrip() + ("…" if len(body) > limit else "")
    return ""


def format_delta(body: str, snapshot: str | None, *, max_excerpts: int) -> str:
    """The ranking-delta block for the commit message.

    Compares the ordered bullet-handle lists of the new render (``body``) against
    the previous snapshot: a count line (added / removed, plus a top-of-ranking
    change when the first belief moved) followed by up to ``max_excerpts``
    added/removed excerpt lines. The count line always states the true totals,
    so a large delta is never silently truncated. First render (no snapshot)
    reads ``initial render (N beliefs)``.
    """
    new_ids = _ordered_bullet_ids(body)
    old_ids = _ordered_bullet_ids(snapshot)
    if snapshot is None:
        return f"delta: initial render ({len(new_ids)} belief{'s' if len(new_ids) != 1 else ''})"

    old_set, new_set = set(old_ids), set(new_ids)
    added = [i for i in new_ids if i not in old_set]
    removed = [i for i in old_ids if i not in new_set]

    parts = [f"+{len(added)} −{len(removed)} beliefs"]
    old_top = old_ids[0] if old_ids else None
    new_top = new_ids[0] if new_ids else None
    if old_top != new_top:
        parts.append(f"top: p-{old_top or '∅'} → p-{new_top or '∅'}")
    if not added and not removed and old_top == new_top:
        parts = ["no ranking change"]

    lines = [f"delta: {'; '.join(parts)}"]
    excerpts: list[str] = []
    for i in added:
        excerpts.append(f"  + {_excerpt_for(body, i)} `p-{i}`")
    for i in removed:
        excerpts.append(f"  - {_excerpt_for(snapshot, i)} `p-{i}`")
    if len(excerpts) > max_excerpts:
        excerpts = excerpts[:max_excerpts]
        excerpts.append(f"  … ({len(added) + len(removed) - max_excerpts} more)")
    return "\n".join(lines + excerpts)


def build_commit_message(
    *, store: str, outcome: str, run_id: str, body: str, snapshot: str | None, max_excerpts: int
) -> str:
    """The structured projection-commit message.

    Deterministic given ``(store, outcome, run_id, body, snapshot)`` — so the
    shape is unit-testable against a tmp git repo.
    """
    delta = format_delta(body, snapshot, max_excerpts=max_excerpts)
    return (
        f"memory-projection: {outcome} memory-index ({store})\n"
        f"\n"
        f"run-id: {run_id}\n"
        f"{delta}\n"
        f"\n"
        f"Projected view of the particle store (source of truth: {store}).\n"
    )


async def _git_raw(
    memory_dir: Path,
    *args: str,
    config: list[tuple[str, str]] | None = None,
    stdin: bytes = b"",
) -> tuple[int, bytes, str]:
    """Run ``git -C <memory_dir> [-c k=v …] <args>`` async; return (rc, stdout, stderr).

    The hardening settings (:data:`_HARDENING_CONFIG`) ride every call, ahead of
    the caller's own. :func:`~particles.url_safety.local_git_env` drops the
    inherited variables that pick a repository, add configuration or name a
    program (security reviews 2026-10-28-2, AA60, and 2026-10-30-1), so the
    global and system config git reads is the operator's own.

    Output is bytes: a path, a setting's name or its value need not be UTF-8.
    """
    cmd = ["git", *GIT_LOCAL_ARGS, "-C", str(memory_dir)]
    for key, value in (*_HARDENING_CONFIG, *(config or [])):
        cmd += ["-c", f"{key}={value}"]
    cmd += list(args)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=local_git_env(os.environ),
    )
    out, err = await proc.communicate(stdin)
    return proc.returncode or 0, out, err.decode("utf-8", "replace").strip()


async def _git(
    memory_dir: Path, *args: str, config: list[tuple[str, str]] | None = None
) -> tuple[int, str, str]:
    """:func:`_git_raw`, with its output as stripped text."""
    rc, out, err = await _git_raw(memory_dir, *args, config=config)
    return rc, out.decode("utf-8", "replace").strip(), err


class _Skip(Exception):
    """A reason to leave this cycle out of the history; its text is the telemetry."""


@dataclass(frozen=True)
class _Setting:
    """One git setting: its scope, and its name split where git splits it."""

    scope: bytes
    name: bytes

    @property
    def section(self) -> bytes:
        return self.name.split(b".", 1)[0]

    @property
    def last(self) -> bytes:
        return self.name.rsplit(b".", 1)[-1]

    @property
    def subsection(self) -> bytes:
        return self.name[len(self.section) + 1 : -len(self.last) - 1]

    @property
    def names_a_program(self) -> bool:
        return self.last in _COMMAND_CONFIG.get(self.section, frozenset())

    @property
    def picks_a_signer(self) -> bool:
        return self.section == b"gpg" or self.name in _SIGNING_KEYS


async def _settings(memory_dir: Path) -> list[_Setting]:
    """Every setting git reads here, whatever bytes its name holds, includes followed.

    The whole list is read and judged in Python. A pattern given to ``git
    config --get-regexp`` is matched under the process's locale, where a
    subsection that is not valid UTF-8 matches no ``.*`` (security review
    2026-12-24-1, RE4).
    """
    rc, out, _err = await _git_raw(memory_dir, "config", "--null", "--show-scope", "--list")
    if rc != 0:
        raise _Skip("config-unreadable")
    # ``scope NUL name [LF value] NUL``, repeated. No scope, name or value holds a NUL.
    fields = out.split(b"\0")
    if len(fields) % 2 != 1 or fields[-1]:
        raise _Skip("config-unreadable")
    return [
        _Setting(scope, entry.split(b"\n", 1)[0])
        for scope, entry in zip(fields[0:-1:2], fields[1:-1:2], strict=True)
    ]


def _refuse_repository_programs(settings: list[_Setting], *, sign: bool) -> None:
    """Skip when the repository's own config names a program, or, signing, a signer."""
    for setting in settings:
        if setting.scope in _REPOSITORY_SCOPES and (
            setting.names_a_program or (sign and setting.picks_a_signer)
        ):
            raise _Skip("command-driver-configured")


async def _refuse_filtered(top: Path, paths: list[bytes], settings: list[_Setting]) -> None:
    """Skip when a file to be recorded goes through a filter program, whoever set it.

    A filter from the operator's global config may read the repository's: Git
    LFS starts the extension programs ``lfs.extension.<name>.clean`` names
    there (security review 2026-12-24-1, RE10). No list of such settings is
    complete, so no filter is started at all.
    """
    drivers = {s.subsection for s in settings if s.section == b"filter" and s.names_a_program}
    if not drivers or not paths:
        return
    rc, out, _err = await _git_raw(
        top, "check-attr", "-z", "--stdin", "filter", stdin=b"\0".join(paths) + b"\0"
    )
    if rc != 0:
        raise _Skip("attributes-unreadable")
    if drivers & set(out.split(b"\0")[2::3]):
        raise _Skip("filter-configured")


@dataclass(frozen=True)
class _Checkout:
    """A repository's top directory, and the memory directory's path below it."""

    top: Path
    prefix: bytes  # ``b""``, or a path ending in ``/``


async def _checkout(memory_dir: Path) -> _Checkout | None:
    rc, top, _err = await _git_raw(memory_dir, "rev-parse", "--show-toplevel")
    if rc != 0:
        return None
    rc, prefix, _err = await _git_raw(memory_dir, "rev-parse", "--show-prefix")
    if rc != 0:
        return None
    return _Checkout(Path(os.fsdecode(top.removesuffix(b"\n"))), prefix.removesuffix(b"\n"))


def _in_nested_repository(checkout: _Checkout, path: bytes) -> bool:
    """Whether a directory between the memory directory and ``path`` is a repository, or a link.

    Asked of each directory by name, never by listing it: one that may be
    entered but not listed still holds a repository (security review
    2026-12-24-1, RE5).
    """
    base = os.path.join(os.fsencode(checkout.top), checkout.prefix)
    parts = path.removeprefix(checkout.prefix).split(b"/")
    for depth in range(1, len(parts)):
        here = os.path.join(base, *parts[:depth])
        if os.path.islink(here):
            return True
        with contextlib.suppress(FileNotFoundError, NotADirectoryError):
            os.lstat(os.path.join(here, b".git"))
            return True
    return False


async def _recorded(memory_dir: Path) -> tuple[dict[bytes, bytes], list[bytes]]:
    """The files below ``memory_dir`` in the index, with their object ids, and the new ones.

    Paths are from the repository's top.
    """
    rc, out, err = await _git_raw(
        memory_dir, "ls-files", "--full-name", "-z", "-v", "-s", "--", "."
    )
    if rc != 0:
        log.debug("projection git ls-files failed: %s", err)
        raise _Skip("add-failed")
    tracked: dict[bytes, bytes] = {}
    for entry in out.split(b"\0")[:-1]:
        head, path = entry.split(b"\t", 1)
        flag, mode, oid, stage = head.split(b" ")
        if stage != b"0":
            raise _Skip("merge-in-progress")
        # A submodule is another repository's history. A lower-case flag and
        # ``S`` mark an entry whose file git was told not to look at.
        if mode != _GITLINK and flag == b"H":
            tracked[path] = oid
    rc, out, err = await _git_raw(
        memory_dir, "ls-files", "--full-name", "-z", "--others", "--exclude-standard", "--", "."
    )
    if rc != 0:
        log.debug("projection git ls-files failed: %s", err)
        raise _Skip("add-failed")
    # git lists a repository below the directory as one entry ending in ``/``.
    return tracked, [path for path in out.split(b"\0")[:-1] if not path.endswith(b"/")]


async def _stage(memory_dir: Path, checkout: _Checkout, settings: list[_Setting]) -> None:
    """Record what ``memory_dir`` holds in the index, without ``git add``.

    ``git add`` and ``git commit`` look at every file and nested repository
    their index names, and start the programs those select. This names each
    file itself, hashes it once no filter applies to it, and writes the index
    entries, so git visits nothing else (RE5, RE10).
    """
    top, root = checkout.top, os.fsencode(checkout.top)
    tracked, new = await _recorded(memory_dir)
    removed: list[bytes] = []
    links: list[bytes] = []
    files: dict[bytes, bytes] = {}
    for path in (*sorted(tracked), *new):
        if _in_nested_repository(checkout, path):
            continue
        try:
            mode = os.lstat(os.path.join(root, path)).st_mode
        except (FileNotFoundError, NotADirectoryError):
            removed.append(path)
            continue
        if stat.S_ISLNK(mode):
            links.append(path)
        elif stat.S_ISREG(mode):
            files[path] = b"100755" if mode & stat.S_IXUSR else b"100644"
        else:
            removed.append(path)
    if any(b"\n" in path for path in files):
        raise _Skip("add-failed")
    await _refuse_filtered(top, list(files), settings)

    # An all-zero id is as long as the repository's own (SHA-1 or SHA-256).
    lines = [
        b"0 " + b"0" * len(tracked[path]) + b"\t" + path for path in removed if path in tracked
    ]
    if files:
        # Names go one a line; git reads one that opens with a quote as quoted.
        names = b"".join(b"./" + path + b"\n" for path in files)
        rc, out, err = await _git_raw(top, "hash-object", "-w", "--stdin-paths", stdin=names)
        oids = out.split()
        if rc != 0 or len(oids) != len(files):
            log.debug("projection git hash-object failed: %s", err)
            raise _Skip("add-failed")
        lines += [
            mode + b" " + oid + b"\t" + path
            for (path, mode), oid in zip(files.items(), oids, strict=True)
        ]
    for path in links:
        rc, out, err = await _git_raw(
            top,
            "hash-object",
            "-w",
            "--no-filters",
            "--stdin",
            stdin=os.readlink(os.path.join(root, path)),
        )
        if rc != 0:
            log.debug("projection git hash-object failed: %s", err)
            raise _Skip("add-failed")
        lines.append(b"120000 " + out.strip() + b"\t" + path)
    if lines:
        rc, _out, err = await _git_raw(
            top, "update-index", "-z", "--index-info", stdin=b"\0".join(lines) + b"\0"
        )
        if rc != 0:
            log.debug("projection git update-index failed: %s", err)
            raise _Skip("add-failed")


async def _commit_index(
    memory_dir: Path, message: str, *, config: list[tuple[str, str]], sign: bool
) -> str:
    """Commit the index as it stands, without the worktree visit ``git commit`` makes."""
    rc, tree, err = await _git(memory_dir, "write-tree")
    if rc != 0:
        log.debug("projection git write-tree failed: %s", err)
        raise _Skip("add-failed")
    has_parent, parent, _err = await _git(memory_dir, "rev-parse", "-q", "--verify", "HEAD")
    parents: list[str] = []
    if has_parent == 0:
        _rc, old_tree, _err = await _git(memory_dir, "rev-parse", "-q", "--verify", "HEAD^{tree}")
        if old_tree == tree:
            raise _Skip("nothing-to-commit")
        parents = ["-p", parent]
    # ``commit-tree`` reads no ``commit.gpgSign``, so the operator's choice is read here.
    signing = "--no-gpg-sign"
    if sign:
        _rc, wanted, _err = await _git(memory_dir, "config", "--type=bool", "commit.gpgSign")
        signing = "-S" if wanted == "true" else signing
    rc, out, err = await _git_raw(
        memory_dir,
        "commit-tree",
        *parents,
        signing,
        "-F",
        "-",
        tree,
        config=config or None,
        stdin=message.encode("utf-8", "replace"),
    )
    sha = out.decode("ascii", "replace").strip()
    if rc != 0 or not sha:
        log.debug("projection git commit-tree failed: %s", err)
        raise _Skip("commit-failed")
    subject = message.split("\n", 1)[0]
    rc, _out, err = await _git(
        memory_dir,
        "update-ref",
        "-m",
        f"commit: {subject}",
        "HEAD",
        sha,
        parent if parents else "0" * len(sha),
        config=config or None,
    )
    if rc != 0:
        log.debug("projection git update-ref failed: %s", err)
        raise _Skip("commit-failed")
    return sha


async def _refuse_mid_operation(memory_dir: Path) -> None:
    """Skip while a merge, cherry-pick or revert waits for the operator to finish it."""
    for ref in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD"):
        rc, _out, _err = await _git(memory_dir, "rev-parse", "-q", "--verify", ref)
        if rc == 0:
            raise _Skip("merge-in-progress")


async def commit_projection(
    memory_dir: Path,
    *,
    store: str,
    outcome: str,
    body: str,
    snapshot: str | None,
    run_id: str,
) -> str:
    """Commit a memory-directory render to git — best-effort, never raises.

    Called as the terminal step of :func:`run_projection_cycle` after the
    projection has already written its files. Returns a short telemetry string
    (``committed <sha>`` / ``skipped: <reason>``); every git failure degrades
    silently, so the projection outcome is never altered by this step.

    Stages only the ``memory_dir`` pathspec — never ``git add -A`` — so a
    Particles-authored commit can never sweep in an operator's unrelated
    changes. The state-dir backup/snapshot/archive live outside ``memory_dir``
    and are never committed.
    """
    try:
        git_cfg = get_config().agent_memory.projection.git

        # Not a git repo ⇒ the feature is simply inert (headline case).
        checkout = await _checkout(memory_dir)
        if checkout is None:
            return "skipped: not-a-git-repo"

        # A filter, textconv, merge driver or hook the repository configures
        # is a program git may run; skip rather than run it (security review
        # D27). The effective config is read, includes followed.
        settings = await _settings(memory_dir)
        _refuse_repository_programs(settings, sign=git_cfg.sign)
        await _refuse_mid_operation(memory_dir)

        # Only what is under memory_dir, and nothing of a repository nested
        # below it: its files are its own history.
        await _stage(memory_dir, checkout, settings)

        message = build_commit_message(
            store=store,
            outcome=outcome,
            run_id=run_id,
            body=body,
            snapshot=snapshot,
            max_excerpts=git_cfg.max_delta_excerpts,
        )
        commit_cfg: list[tuple[str, str]] = []
        if git_cfg.author_name:
            commit_cfg.append(("user.name", git_cfg.author_name))
        if git_cfg.author_email:
            commit_cfg.append(("user.email", git_cfg.author_email))
        # Signing defaults off: this SDK's requirement is never imposed, and an
        # unattended hook commit cannot block on a signing agent.
        sha = await _commit_index(memory_dir, message, config=commit_cfg, sign=git_cfg.sign)
        rc, short, _err = await _git(memory_dir, "rev-parse", "--short", sha)
        return f"committed {short if rc == 0 and short else sha}"
    except _Skip as skip:
        return f"skipped: {skip}"
    except Exception as exc:  # noqa: BLE001 — best-effort bonus, never a failure surface
        log.debug("projection git step failed: %s", exc, exc_info=True)
        return f"skipped: {type(exc).__name__}"
