# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""An export writes nothing through a link, or over a file, it did not make.

Security review 2026-12-23-1, completeness critic: a cloned vault can carry a
link at a name an export chooses for itself (its journal, a bundle member, a
``pages`` directory), or a manifest that claims the user's own note. The guard
at the end is the class invariant: a file whose name the SDK chooses is written
by the atomic writer, which replaces a link instead of following it.
"""

from __future__ import annotations

import ast
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

import particles
from particles.render.markdown import (
    EXPORT_JOURNAL_NAME,
    EXPORT_MANIFEST_NAME,
    ExportTargetNotOwnedError,
    MarkdownExportLedger,
    atomic_write_text,
)


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    path = tmp_path / "outside.txt"
    path.write_text("mine\n")
    return path


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    path = tmp_path / "vault"
    path.mkdir()
    return path


def _claim(vault: Path, **kwargs: Any) -> MarkdownExportLedger:
    return MarkdownExportLedger.claim(vault, exporter="obsidian", recursive=True, **kwargs)


@pytest.mark.parametrize("link", [Path.symlink_to, Path.hardlink_to])
def test_the_journal_is_not_written_through_a_link(vault: Path, outside: Path, link: Any) -> None:
    link(vault / EXPORT_JOURNAL_NAME, outside)
    ledger = _claim(vault)
    assert ledger.write(vault / "Note.md", "text")
    # Mid-run: the journal is a file of the export's own, and holds the line.
    assert (vault / EXPORT_JOURNAL_NAME).read_text().startswith("Note.md\t")
    ledger.finish()
    assert outside.read_text() == "mine\n"


def test_a_dangling_journal_link_creates_nothing_outside(vault: Path, tmp_path: Path) -> None:
    (vault / EXPORT_JOURNAL_NAME).symlink_to(tmp_path / "created.txt")
    ledger = _claim(vault)
    ledger.write(vault / "Note.md", "text")
    ledger.finish()
    assert not (tmp_path / "created.txt").exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_fifo_at_the_journal_name_does_not_hang_the_export(vault: Path) -> None:
    os.mkfifo(vault / EXPORT_JOURNAL_NAME)
    ledger = _claim(vault)
    assert ledger.write(vault / "Note.md", "text")
    ledger.finish()


@pytest.mark.parametrize("name", ["Note.md", EXPORT_MANIFEST_NAME])
def test_a_note_and_the_manifest_never_follow_a_link(vault: Path, outside: Path, name: str) -> None:
    (vault / name).symlink_to(outside)
    ledger = _claim(vault, force=True)
    ledger.write(vault / "Note.md", "text")
    ledger.finish()
    assert outside.read_text() == "mine\n"


def test_a_scope_that_links_outside_is_refused(vault: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (vault / "pages").symlink_to(elsewhere)
    with pytest.raises(ExportTargetNotOwnedError, match="leads outside"):
        _claim(vault, scope=vault / "pages", force=True)


async def test_a_logseq_export_writes_nothing_through_a_pages_link(
    vault: Path, tmp_path: Path, db_session: Any
) -> None:
    from particles.exporters.logseq import LogseqExporter

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (vault / "pages").symlink_to(elsewhere)
    with pytest.raises(ExportTargetNotOwnedError):
        await LogseqExporter().export(db_session, vault, force=True)
    assert list(elsewhere.iterdir()) == []


def test_a_note_below_a_linked_directory_is_skipped(vault: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (vault / "sub").symlink_to(elsewhere)
    ledger = _claim(vault, force=True)
    assert not ledger.write(vault / "sub" / "Note.md", "text")
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("files", [["Note.md"], {"Note.md": "0" * 64}])
def test_a_planted_manifest_does_not_let_an_export_overwrite_a_note(
    vault: Path, files: object
) -> None:
    (vault / "Note.md").write_text("hand written")
    (vault / EXPORT_MANIFEST_NAME).write_text(
        json.dumps({"exporter": "obsidian", "version": 2, "files": files})
    )
    ledger = _claim(vault)
    assert not ledger.write(vault / "Note.md", "export")
    assert (vault / "Note.md").read_text() == "hand written"
    ledger.finish()
    assert _claim(vault, force=True).write(vault / "Note.md", "export")


def test_an_unchanged_export_is_still_refreshed(vault: Path) -> None:
    first = _claim(vault)
    first.write(vault / "Note.md", "one")
    first.finish()
    second = _claim(vault)
    assert second.write(vault / "Note.md", "two")
    assert (vault / "Note.md").read_text() == "two"


def test_the_stale_link_pass_does_not_make_a_note_look_edited(vault: Path) -> None:
    from particles.render.article_synthesis import invalidate_stale_link_articles

    note = "---\narticle_input_hash: abc\n---\n[[Gone]]\n"
    first = _claim(vault)
    first.write(vault / "Note.md", note)
    first.write(vault / "Edited.md", note)
    first.finish()
    (vault / "Edited.md").write_text(note + "my own line\n")

    second = _claim(vault)
    changed = invalidate_stale_link_articles(
        vault,
        {"Other"},
        hash_field="article_input_hash",
        only=second.unchanged(),
        before_write=second.record,
    )
    assert [p.name for p in changed] == ["Note.md"]
    assert second.write(vault / "Note.md", "fresh")
    assert not second.write(vault / "Edited.md", "fresh")
    assert "my own line" in (vault / "Edited.md").read_text()


@pytest.mark.parametrize("stop_after_write", [False, True])
def test_an_export_stopped_at_a_write_does_not_disown_the_note(
    vault: Path, monkeypatch: pytest.MonkeyPatch, stop_after_write: bool
) -> None:
    """Stopped on either side of the replace, the note is still the export's own."""
    import particles.render.markdown as md

    first = _claim(vault)
    first.write(vault / "Note.md", "one")
    first.finish()

    def stopped(path: Path, content: str) -> None:
        if stop_after_write:
            atomic_write_text(path, content)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(md, "atomic_write_text", stopped)
        with pytest.raises(KeyboardInterrupt):
            _claim(vault).write(vault / "Note.md", "two")
    assert (vault / "Note.md").read_text() == ("two" if stop_after_write else "one")
    assert _claim(vault).write(vault / "Note.md", "three")


def test_the_atomic_writer_opens_in_binary_mode_where_that_is_a_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flag, seen, real = 1 << 30, [], os.open

    def spy(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        seen.append(flags)
        return real(path, flags & ~flag, *args, **kwargs)

    monkeypatch.setattr(os, "O_BINARY", flag, raising=False)
    monkeypatch.setattr(os, "open", spy)
    atomic_write_text(tmp_path / "a.md", "x\n")
    assert seen and all(f & flag for f in seen)


async def test_an_interchange_export_does_not_follow_a_link(
    tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import particles.api.cli.interchange as cli
    import particles.interchange.store as store

    @asynccontextmanager
    async def scope(*_: Any, **__: Any) -> Any:
        yield None

    async def bundle(*_: Any, **__: Any) -> dict[str, str]:
        return {"manifest.json": "bundle"}

    monkeypatch.setattr(cli, "session_scope", scope)
    monkeypatch.setattr(store, "export_store_bundle", bundle)
    out = tmp_path / "out"
    out.mkdir()
    (out / "manifest.json").symlink_to(outside)
    await cli._export(out, "default", "jsonl")
    assert outside.read_text() == "mine\n"
    assert (out / "manifest.json").read_text() == "bundle"


def test_the_atomic_writer_replaces_a_link(tmp_path: Path, outside: Path) -> None:
    target = tmp_path / "file.txt"
    target.symlink_to(outside)
    atomic_write_text(target, "new")
    assert outside.read_text() == "mine\n"
    assert not target.is_symlink() and target.read_text() == "new"


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_new_file_keeps_a_private_umask_and_an_old_one_its_mode(tmp_path: Path) -> None:
    old = tmp_path / "old.txt"
    old.write_text("x")
    old.chmod(0o640)
    before = os.umask(0o077)
    try:
        atomic_write_text(tmp_path / "new.txt", "beliefs")
        atomic_write_text(old, "beliefs")
    finally:
        os.umask(before)
    assert (tmp_path / "new.txt").stat().st_mode & 0o777 == 0o600
    assert old.stat().st_mode & 0o777 == 0o640
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.txt", "old.txt"]


#: Writes to a file the operator named in full: following the operator's own
#: link (``/dev/stdout`` among them) is what they asked for.
_OPERATOR_NAMED = {"exporters/anki.py", "exporters/graph/exporter.py", "exporters/jsonl.py"}
_ROOTS = ("exporters", "render", "conformance", "interchange", "api/cli/interchange.py")


def _following_writes(tree: ast.AST) -> list[int]:
    """Lines that open a path for writing the way that follows a link."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in ("write_text", "write_bytes"):
            found.append(node.lineno)
        elif name == "open" and not (
            isinstance(func, ast.Attribute) and ast.unparse(func.value) == "os"
        ):
            args = [*node.args, *(k.value for k in node.keywords)]
            modes = [a.value for a in args if isinstance(a, ast.Constant)]
            if any(isinstance(m, str) and m[:1] in tuple("wax") for m in modes):
                found.append(node.lineno)
    return found


def test_every_file_an_export_names_itself_goes_through_the_atomic_writer() -> None:
    package = Path(particles.__file__).parent
    offenders = []
    for root in _ROOTS:
        base = package / root
        for path in [base] if base.is_file() else sorted(base.rglob("*.py")):
            rel = path.relative_to(package).as_posix()
            if rel not in _OPERATOR_NAMED:
                tree = ast.parse(path.read_text(encoding="utf-8"))
                offenders += [f"{rel}:{line}" for line in _following_writes(tree)]
    assert offenders == [], "write these with particles.render.markdown.atomic_write_text"


def test_the_guard_sees_each_following_write() -> None:
    source = "p.write_text(x)\np.write_bytes(x)\np.open('a')\nopen(p, mode='w')\np.open()\n"
    assert _following_writes(ast.parse(source)) == [1, 2, 3, 4]
