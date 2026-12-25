# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""What a printed address hides, where the encoder comes from, and which audit is the latest.

Security review 2026-12-24-1, RE20, RE22 and claims B27, B29, B73 and B77.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from particles import embeddings, network_posture
from particles.api.cli import app
from particles.api.cli.hook import _resolved_store_location
from particles.config import describe_default_store, reset_config, sqlite_file_path
from tests._upstream import upstream_only

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = "placeholderpw"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "dsn",
    [
        f"sqlite+aiosqlite:///{{home}}/s.db?password={PLACEHOLDER}",
        f"sqlite+aiosqlite:///./s.db?password={PLACEHOLDER}",
        f"sqlite+aiosqlite:///~/s.db?password={PLACEHOLDER}",
        f"postgresql+asyncpg://user:{PLACEHOLDER}@127.0.0.1:1/db",
        f"postgresql+asyncpg://127.0.0.1:1/db?password={PLACEHOLDER}",
    ],
)
def test_no_store_line_shows_the_addresss_credential(
    home: Path, monkeypatch: pytest.MonkeyPatch, dsn: str
) -> None:
    monkeypatch.setenv("DATABASE_URL", dsn.format(home=home))
    reset_config()
    assert PLACEHOLDER not in describe_default_store()
    assert PLACEHOLDER not in _resolved_store_location("default")
    for command in (["config", "validate"], ["hook", "doctor"]):
        output = CliRunner().invoke(app, command).output
        assert output and PLACEHOLDER not in output, command


def test_a_query_is_no_part_of_the_file_and_survives_home_expansion(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.config import get_config

    assert sqlite_file_path("sqlite+aiosqlite:////a/s.db?timeout=30") == "/a/s.db"
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///~/s.db?timeout=30")
    reset_config()
    expected = f"sqlite+aiosqlite:///{home}/s.db?timeout=30"
    assert get_config().storage.database_url == expected


def test_only_the_whole_mask_is_called() -> None:
    """``url_without_userinfo`` keeps a query, so nothing outside its module calls it."""
    callers = []
    for path in (ROOT / "particles").rglob("*.py"):
        if path.name == "url_safety.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = getattr(node, "id", None) or getattr(node, "attr", None)
            if isinstance(node, ast.ImportFrom):
                name = next((a.name for a in node.names if a.name == "url_without_userinfo"), None)
            if name == "url_without_userinfo":
                callers.append(str(path.relative_to(ROOT)))
    assert callers == []


@pytest.mark.parametrize("cache", ["cache", "./cache", "../cache", ""])
def test_a_relative_encoder_cache_is_refused(monkeypatch: pytest.MonkeyPatch, cache: str) -> None:
    import huggingface_hub

    def never(*_: object, **__: object) -> str:
        raise AssertionError("the cache was read")

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", cache)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", never)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", never)
    for offline in (True, False):
        with pytest.raises(OSError, match="relative path"):
            embeddings._encoder_snapshot(offline=offline)
    assert network_posture.encoder_cached() is False


_COUNT_WORDS = """
zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen
fifteen sixteen seventeen eighteen nineteen twenty
"""
_WORDS = {word: n for n, word in enumerate(_COUNT_WORDS.split())}


@upstream_only
def test_the_public_pages_agree_on_the_audits() -> None:
    """The README's count, verdicts and last row match its table and the audit history."""
    page = (ROOT / "docs/security.md").read_text(encoding="utf-8")
    readme = (ROOT / "publish/overlays/particles-engine-py/README.md").read_text(encoding="utf-8")
    history = page.split("## Audit history", 1)[1]
    # The 2026-06-11 review issued no verdict, so the README does not count it.
    rows = [row for row in history.splitlines() if re.search(r"\*\*(GO-WITH-FIXES|NO-GO)\*\*", row)]
    dates = [row[2:12] for row in rows]
    table = readme.split("| Audit | Code audited |", 1)[1].split("\n\n", 1)[0].splitlines()[2:]
    no_go = sum("| NO-GO" in row for row in table)

    counted = re.search(
        r"\*\*(\S+) adversarial audits have covered this code\. (\S+) returned\s+"
        r"GO-WITH-FIXES, and (\S+) returned NO-GO",
        readme,
    )
    assert counted is not None

    def number(word: str) -> int:
        return int(word) if word.isdigit() else _WORDS[word.lower()]

    assert [number(w) for w in counted.groups()] == [len(table), len(table) - no_go, no_go]
    assert max(dates) in table[-1]
    assert len(dates) == len(table)
    stamp = re.search(r"\*\*As of (\d{4}-\d\d-\d\d) ", page)
    assert stamp is not None and stamp.group(1) >= max(dates)
