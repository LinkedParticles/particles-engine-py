# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Everything Particles keeps beside a store is its owner's alone (RC4).

The database, its WAL and the blobs hold the store's contents, and whoever can
open a lock file can hold its lock and stop every writer. All of them used to
be created under the process umask, so on a shared host another account could
read them. Every test here runs under the common umask 022.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

import particles
from particles import db
from particles.corpus import blob_io
from particles.corpus.blob_io import read_blob, write_blob
from tests import _source_tree
from tests.test_writer_lock_guard import Recorder, _seed
from tests.test_writer_lock_guard import recorder as recorder  # noqa: F401


@pytest.fixture(autouse=True)
def _common_umask() -> Iterator[None]:
    old = os.umask(0o022)
    yield
    os.umask(old)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _open_to_others(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): oct(_mode(p)) for p in root.rglob("*") if _mode(p) & 0o077}


def test_nothing_a_store_run_creates_is_open_to_others(
    recorder: Recorder,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A deposit, its extraction, a rate-capped write and the cycle lock, then every path made."""
    from particles.mcp.limits import admit
    from particles.operations.consolidation import (
        CycleLock,
        acquire_cycle_lock,
        release_cycle_lock,
    )

    # The fixture made these, its config file among them, before the test ran.
    before = {p for p in tmp_path.rglob("*") if not p.name.startswith("guard.db")}
    _seed("The guard widget ships in blue.")
    admit("particle_assert")
    held = acquire_cycle_lock(tmp_path / "consolidate.lock", timeout_minutes=5)
    assert isinstance(held, CycleLock)
    release_cycle_lock(held)

    made = [p for p in tmp_path.rglob("*") if p not in before]
    names = {p.name for p in made}
    assert {"guard.db", "guard.db.writelock", "consolidate.lock"} <= names
    assert any(len(name) == 64 for name in names), "no blob was written"
    assert [p.name for p in made if _mode(p) & 0o077] == []


def test_a_new_store_and_the_directories_made_for_it_are_private(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir(mode=0o755)
    file = home / "a" / "b" / "particles.db"
    db._ensure_sqlite_parent_dir(f"sqlite+aiosqlite:///{file}")
    db.private_sqlite_file(str(file))
    write_blob(home / "c" / "blobs", hashlib.sha256(b"x").hexdigest(), b"x")
    assert _open_to_others(home) == {}
    # A directory that was already there may hold more than the store.
    assert _mode(home) == 0o755


def test_a_store_an_older_version_made_is_closed_when_it_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.config import reset_config

    file = tmp_path / "old.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    reset_config()
    beside = [Path(f"{file}{suffix}") for suffix in ("", "-wal", "-shm", ".writelock")]
    for path in (beside[0], beside[3]):
        path.touch()
        path.chmod(0o644)

    async def _open() -> None:
        db.reset_engine()
        try:
            async with db.write_lock(), db.get_engine().connect() as conn:
                await conn.exec_driver_sql("CREATE TABLE t (x)")
                await conn.commit()
                assert [p.name for p in beside if p.exists() and _mode(p) & 0o077] == []
                assert beside[1].exists(), "no WAL was written"
        finally:
            await db.get_engine().dispose()
            db.reset_engine()

    asyncio.run(_open())
    assert _open_to_others(tmp_path) == {}


@pytest.mark.parametrize("access", ["read", "write"])
def test_old_blobs_are_closed_on_the_first_access(tmp_path: Path, access: str) -> None:
    """Closing the shard closes the blobs in it, so none is rewritten."""
    root = tmp_path / "blobs"
    data = b"a document"
    name = hashlib.sha256(data).hexdigest()
    write_blob(root, name, data)
    other = root / ("00" if name[:2] != "00" else "01")
    other.mkdir()
    unrelated = root / "notes"
    unrelated.mkdir()
    for path in (root, root / name[:2], other):
        path.chmod(0o755)
    blob_io._closed_roots.clear()

    if access == "read":
        assert read_blob(root, name) == data
    else:
        write_blob(root, hashlib.sha256(b"new").hexdigest(), b"new")
    assert _mode(root / name[:2]) == _mode(other) == 0o700
    # Not a blob directory, and a root an operator may use for more than blobs.
    assert _mode(unrelated) == _mode(root) == 0o755


def test_a_file_another_account_owns_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / "theirs.db"
    file.touch()
    file.chmod(0o644)
    uid = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: uid + 1)
    db.close_to_others(file)
    assert _mode(file) == 0o644
    db.close_to_others(tmp_path / "missing")


@pytest.mark.parametrize("suffix", ["", "-wal"])
@pytest.mark.parametrize("target", ["file", "directory"])
def test_a_link_at_a_store_file_never_changes_its_target(
    tmp_path: Path, suffix: str, target: str
) -> None:
    """A cloned repository can ship a link at the default store's name."""
    theirs = tmp_path / "theirs"
    theirs.mkdir() if target == "directory" else theirs.touch()
    theirs.chmod(0o755)
    (tmp_path / f"particles.db{suffix}").symlink_to(theirs)
    db.private_sqlite_file(str(tmp_path / "particles.db"))
    assert _mode(theirs) == 0o755


@pytest.mark.parametrize("chmod_refuses_links", [True, False])
def test_a_link_swapped_in_after_the_check_never_changes_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chmod_refuses_links: bool
) -> None:
    """The name can be replaced between the check and the change of mode."""
    if chmod_refuses_links and os.chmod not in os.supports_follow_symlinks:
        pytest.skip("this platform's chmod always follows a link")
    if not chmod_refuses_links:
        monkeypatch.setattr(os, "supports_follow_symlinks", set())
    theirs = tmp_path / "theirs"
    theirs.touch()
    theirs.chmod(0o644)
    file = tmp_path / "particles.db"
    file.touch()
    file.chmod(0o644)
    real = os.lstat

    def lstat_then_swap(path: str | Path) -> os.stat_result:
        judged = real(path)
        file.unlink()
        file.symlink_to(theirs)
        return judged

    monkeypatch.setattr(os, "lstat", lstat_then_swap)
    db.close_to_others(file)
    assert _mode(theirs) == 0o644


def test_the_cycle_locks_new_directory_is_owner_only(tmp_path: Path) -> None:
    from particles.operations.consolidation import (
        CycleLock,
        acquire_cycle_lock,
        release_cycle_lock,
    )

    before = os.umask(0o022)
    try:
        lock = acquire_cycle_lock(tmp_path / "state" / "deep" / "c.lock", timeout_minutes=1)
    finally:
        os.umask(before)
    assert isinstance(lock, CycleLock)
    release_cycle_lock(lock)
    assert _mode(tmp_path / "state") == _mode(tmp_path / "state" / "deep") == 0o700


def test_every_file_lock_is_created_owner_only() -> None:
    pkg = Path(particles.__file__).resolve().parent
    seen, bare = 0, []
    for path in sorted(pkg.rglob("*.py")):
        for node in ast.walk(_source_tree.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("FileLock"):
                seen += 1
                modes = [k.value for k in node.keywords if k.arg == "mode"]
                if not (modes and ast.literal_eval(modes[0]) == 0o600):
                    bare.append(f"{path.relative_to(pkg)}:{node.lineno}")
    assert seen and bare == [], "pass mode=0o600, and close_to_others() the path first"
