# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""No command prints a store's password, and a clone's sources record is read contained."""

from __future__ import annotations

import ast
import json
import os
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from particles.api.cli import app
from particles.api.cli._schema import migrate_command
from particles.config import reset_config
from particles.db import DEFAULT_STORE
from particles.operations.projection.manifest import DocManifest
from particles.operations.projection.source_freshness import advisory_lines

_CLI = Path(__file__).resolve().parent.parent / "particles" / "api" / "cli"

#: Where a store address is written as it is: lines of a config file, and the
#: migrate command, which hides everything but a SQLite path itself.
_WRITTEN_WHOLE = {"_claude_code.py": 4, "_schema.py": 1}


def _names_a_dsn(node: ast.AST) -> bool:
    name = {ast.Name: "id", ast.Attribute: "attr"}.get(type(node))
    if name is not None:
        return str(getattr(node, name)).lower().endswith(("dsn", "database_url"))
    return isinstance(node, ast.Subscript) and "DATABASE_URL" in ast.dump(node.slice)


def test_every_printed_store_address_is_shown_without_its_secrets() -> None:
    found: Counter[str] = Counter()
    for path in _CLI.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FormattedValue):
                continue
            value = node.value
            if isinstance(value, ast.IfExp):
                value = value.body
            if _names_a_dsn(value):
                found[path.name] += 1
    assert dict(found) == _WRITTEN_WHOLE


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql+asyncpg://user:placeholderpw@127.0.0.1:1/db",
        "postgresql+asyncpg://127.0.0.1:1/db?user=u&password=placeholderpw",
    ],
)
def test_no_diagnostic_prints_a_store_password(
    dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", dsn)
    reset_config()
    for command in (["hook", "doctor"], ["config", "validate"]):
        output = CliRunner().invoke(app, command).output
        assert output
        assert "placeholderpw" not in output, command
    assert "placeholderpw" not in migrate_command(DEFAULT_STORE)


_MANIFEST = DocManifest.model_validate({"name": "doc", "sections": [{"block": "frag.md"}]})


def _advice(repo: Path) -> list[str]:
    return advisory_lines(_MANIFEST, base_dir=repo, repo_root=repo)


def test_the_sources_record_is_read_only_as_a_file_of_the_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "doc.corpus.jsonl").write_text("")
    record = {"particle": "abcdef0123", "path": "NAMED.md", "sha256": "0"}
    text = json.dumps({"format": 1, "sources": [record]})
    sidecar = repo / "doc.sources.json"

    assert "no doc.sources.json" in _advice(repo)[0]
    sidecar.write_text(text)
    assert "NAMED.md" in "\n".join(_advice(repo))

    outside = tmp_path / "outside.json"
    outside.write_text(text)
    for link in (os.symlink, os.link):
        sidecar.unlink()
        link(outside, sidecar)
        (line,) = _advice(repo)
        assert "not readable" in line
    sidecar.unlink()
    sidecar.write_bytes(b"\xff\xfe")
    (line,) = _advice(repo)
    assert "not readable" in line
