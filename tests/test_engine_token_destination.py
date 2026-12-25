# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The engine token goes only to the engine this installation is set up for (RC1).

The git remote helper once put the token on a request to whatever ``https`` host
a ``particles::`` URL named, so cloning an address somebody else supplied
handed them the key. The chokepoint is :func:`particles.http.engine_token_for`,
which returns the token for the configured engine's address and nothing for any
other.

Two layers, as in ``tests/test_service_credential_chokepoint.py``: an AST walk
that fails on a new reader of the token, and the behaviour at the helper and
the thin client.
"""

from __future__ import annotations

import ast
from pathlib import Path

import httpx
import pytest

import particles
from particles.config import reset_config
from particles.http import engine_token_for
from tests import _source_tree

PKG = Path(particles.__file__).resolve().parent
TOKEN = "scratch-token-value"

#: Every function that reads the engine token other than through
#: ``engine_token_for``, and why the value reaches no address a caller names.
#: Editing this table is the moment a reviewer classifies a new reader.
_READERS: dict[tuple[str, str], str] = {
    ("http.py", "engine_token_for"): "the chokepoint itself",
    ("api/cli/_rule_push.py", "_key_fingerprint"): "keeps the key's id; sends nothing",
    ("api/cli/config.py", "_client_token_lines"): "prints the key's role; sends nothing",
    ("api/cli/hook.py", "_token_file_refusal"): "checks the token file is usable",
    ("api/cli/hook.py", "_engine_line"): "judges the key's role by its prefix",
    ("api/cli/hook.py", "_probe_token"): "the doctor's probes of the configured engine",
    ("api/cli/mcp.py", "_check_codex_mcp_pin"): "sent to the engine the Codex installer recorded",
    ("api/cli/mcp.py", "_refuse_an_unusable_token_file"): "checks the token file is usable",
    ("mcp/server.py", "_warn_on_an_operator_token"): "judges the key's role by its prefix",
}


def _readers() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel == "secrets.py":
            continue

        def visit(node: ast.AST, name: str, rel: str = rel) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
            # A reference, called or passed on; an import alone reads nothing.
            if (isinstance(node, ast.Name) and node.id == "get_engine_token_optional") or (
                isinstance(node, ast.Attribute) and node.attr == "get_engine_token_optional"
            ):
                found.add((rel, name))
            for child in ast.iter_child_nodes(node):
                visit(child, name)

        visit(_source_tree.parse(path.read_text(encoding="utf-8")), "<module>")
    return found


def test_every_reader_of_the_engine_token_is_classified() -> None:
    # A published tree holds one half of the package, so only its own files count.
    expected = {key for key in _READERS if (PKG / key[0]).is_file()}
    assert expected and _readers() == expected, (
        "a client that sends the engine token takes it from "
        "particles.http.engine_token_for(<destination>); classify any other reader here"
    )


def test_no_import_renames_the_getter() -> None:
    for path in sorted(PKG.rglob("*.py")):
        for node in ast.walk(_source_tree.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert not [
                    a for a in node.names if a.name == "get_engine_token_optional" and a.asname
                ], path


@pytest.fixture
def configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("PARTICLES_ENGINE_BASE_URL", raising=False)
    monkeypatch.delenv("PARTICLES_ENGINE_TOKEN_FILE", raising=False)
    monkeypatch.setenv("PARTICLES_ENGINE_TOKEN", TOKEN)

    def _set(base_url: str | None) -> None:
        cfg = tmp_path / "config.yaml"
        cfg.write_text(f'engine:\n  base_url: "{base_url}"\n' if base_url else "{}\n")
        monkeypatch.setenv("PARTICLES_CONFIG", str(cfg))
        reset_config()

    return _set


@pytest.mark.parametrize(
    ("configured", "url", "sent"),
    [
        ("https://engine.example", "https://engine.example", True),
        ("https://engine.example/", "https://ENGINE.example:443", True),
        ("https://engine.example/one", "https://engine.example/one/", True),
        ("https://engine.example", "https://other.example", False),
        ("https://engine.example", "https://engine.example.other.example", False),
        ("https://engine.example", "https://engine.example:8443", False),
        ("https://engine.example", "http://engine.example", False),
        ("https://engine.example/one", "https://engine.example/two", False),
        ("https://engine.example/one", "https://engine.example/one/../two", False),
        ("https://engine.example/one", "https://engine.example/one%2F", False),
        ("https://engine.example", "http://127.0.0.1:8100", False),
        ("http://127.0.0.1:8100", "http://localhost:8100", False),
        ("http://127.0.0.1:8100", "http://127.0.0.1:9999", False),
        (None, "https://other.example", False),
        (None, "http://127.0.0.1:8100", True),
        (None, "http://localhost:8100", True),
        (None, "http://[::1]:8100", True),
        (None, "https://127.0.0.1.other.example", False),
        (None, "https://[", False),
    ],
)
def test_the_token_goes_only_to_the_configured_engine(
    configure, configured: str | None, url: str, sent: bool
) -> None:
    configure(configured)
    assert engine_token_for(url) == (TOKEN if sent else None)


def test_the_token_file_is_not_read_for_another_address(
    configure, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure("https://engine.example")

    def _never() -> str:
        raise AssertionError("the token was read")

    monkeypatch.setattr("particles.secrets.get_engine_token_optional", _never)
    assert engine_token_for("https://other.example") is None


@pytest.mark.parametrize("configured", ["https://engine.example", None])
async def test_the_git_remote_helper_sends_no_token_to_another_host(
    configure, configured: str | None
) -> None:
    from particles.git_remote.helper import _client, parse_remote_url

    configure(configured)
    async with _client(parse_remote_url("https://other.example/")) as client:
        assert "authorization" not in client.headers


async def test_the_git_remote_helper_sends_the_token_to_the_configured_engine(configure) -> None:
    from particles.git_remote.helper import _client, parse_remote_url

    configure("https://engine.example")
    async with _client(parse_remote_url("https://engine.example/?store=x")) as client:
        assert client.headers["authorization"] == f"Bearer {TOKEN}"


@pytest.mark.parametrize(
    ("url", "says"),
    [
        ("https://other.example", "PARTICLES_ENGINE_BASE_URL"),
        ("https://engine.example", "the engine answered 401"),
    ],
)
async def test_a_refused_clone_says_where_the_token_goes(configure, url: str, says: str) -> None:
    from particles.git_remote.helper import HelperError, _Engine, parse_remote_url

    configure("https://engine.example")
    async with httpx.AsyncClient() as client:
        with pytest.raises(HelperError, match=says):
            _Engine(client, parse_remote_url(url))._check(httpx.Response(401, json={"detail": "x"}))
