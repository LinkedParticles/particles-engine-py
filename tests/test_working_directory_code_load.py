# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""No module or model loads from the directory a command runs in.

A cloned repository is that directory whenever the operator works inside it, so
anything Particles imports from there is the repository author's code running as
the operator. Two libraries offer it: Alembic's ``prepend_sys_path``, and a
model loader that reads an id as a relative path first. The scan below holds
every such call in the package to a reviewed list; the behavioural tests run
the real entry points over a directory planted with decoys.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import types
from configparser import ConfigParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import particles
from particles import embeddings as ep
from particles.db import alembic_paths
from tests._upstream import upstream_only

#: Every directory of the package: it spans two in a published engine checkout.
_ROOTS = [Path(p) for p in particles.__path__]

#: Calls that import a module, or load a model that may name one, by the last
#: component of the callee.
_LOADERS = {
    "__import__",
    "import_module",
    "spec_from_file_location",
    "run_path",
    "run_module",
    "SentenceTransformer",
    "CrossEncoder",
    "SparseEncoder",
    "from_pretrained",
}

#: (file, enclosing function) -> why the target is not the directory's to choose.
_ALLOWED = {
    ("embeddings.py", "get_embedding_model"): "an absolute path from _encoder_snapshot",
    ("embeddings.py", "_toggle_progress_bars"): "two constant module names",
    ("benchmark/rot/door_shim.py", "main"): "the adapter the benchmark operator names",
}


def _name(func: ast.expr) -> str:
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _sites(tree: ast.Module) -> set[str]:
    """The functions holding a loader call or an edit to ``sys.path``."""
    found: set[str] = set()

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name
        if isinstance(node, ast.Call):
            callee = node.func
            if _name(callee) in _LOADERS or (
                isinstance(callee, ast.Attribute)
                and callee.attr in {"insert", "append", "extend"}
                and ast.unparse(callee.value) == "sys.path"
            ):
                found.add(function)
        if isinstance(node, ast.Assign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(ast.unparse(t).startswith("sys.path") for t in targets):
                found.add(function)
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "<module>")
    return found


def _package_sites() -> set[tuple[str, str]]:
    return {
        (path.relative_to(root).as_posix(), function)
        for root in _ROOTS
        for path in sorted(root.rglob("*.py"))
        for function in _sites(ast.parse(path.read_text(encoding="utf-8")))
    }


def test_every_code_load_is_reviewed() -> None:
    """A new loader call or ``sys.path`` edit needs a row saying what it loads from."""
    present = {p for p in _ALLOWED if any((r / p[0]).is_file() for r in _ROOTS)}
    assert _package_sites() == present


@pytest.mark.parametrize(
    "source",
    [
        "def f():\n    SentenceTransformer('m')",
        "def f():\n    st.CrossEncoder('m')",
        "def f():\n    AutoModel.from_pretrained('m')",
        "def f():\n    importlib.import_module(x)",
        "def f():\n    __import__(x)",
        "def f():\n    sys.path.insert(0, '.')",
        "def f():\n    sys.path[:0] = ['.']",
        "def f():\n    sys.path += ['.']",
    ],
)
def test_the_scan_sees_each_shape(source: str) -> None:
    assert _sites(ast.parse(source)) == {"f"}


def test_the_shipped_migration_config_adds_no_import_path() -> None:
    parser = ConfigParser()
    parser.read(alembic_paths()[0], encoding="utf-8")
    assert not parser.has_option("alembic", "prepend_sys_path")


async def test_a_migration_leaves_the_import_path_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a config that sets the option adds nothing to ``sys.path``."""
    from particles import db

    ini, scripts = alembic_paths()
    edited = tmp_path / "alembic.ini"
    edited.write_text(
        ini.read_text(encoding="utf-8").replace("[alembic]\n", "[alembic]\nprepend_sys_path = .\n"),
        encoding="utf-8",
    )
    monkeypatch.setattr(db, "alembic_paths", lambda: (edited, scripts))
    monkeypatch.setattr(
        db, "_resolve_store_dsn", lambda store: f"sqlite+aiosqlite:///{tmp_path}/s.db"
    )
    before = list(sys.path)
    await db.create_tables()
    assert sys.path == before
    assert (tmp_path / "s.db").is_file()


def _env(home: Path, egress: str) -> dict[str, str]:
    config = home / "config.yaml"
    config.write_text(f"network:\n  egress: {egress}\n", encoding="utf-8")
    return {
        "HOME": str(home),
        "PATH": os.defpath,
        "HF_HUB_OFFLINE": "1",
        "PARTICLES_CONFIG": str(config),
        "DATABASE_URL": f"sqlite+aiosqlite:///{home}/s.db",
    }


def test_db_init_imports_nothing_from_the_working_directory(tmp_path: Path) -> None:
    home, clone, marker = tmp_path / "home", tmp_path / "clone", tmp_path / "ran"
    home.mkdir()
    clone.mkdir()
    planted = f"open({str(marker)!r}, 'w').close()\nraise ImportError\n"
    # Modules a migration run imports late: the driver, and the project's own.
    for name in ("aiosqlite", "particles", "greenlet", "mako"):
        (clone / f"{name}.py").write_text(planted, encoding="utf-8")
    code = (
        "import asyncio, sys; from particles.db import create_tables; "
        "before = list(sys.path); asyncio.run(create_tables()); assert sys.path == before"
    )
    done = subprocess.run(
        [sys.executable, "-P", "-c", code],
        cwd=clone,
        env=_env(home, "none"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert not marker.exists()


@pytest.mark.parametrize("egress", ["none", "open"])
def test_the_encoder_is_not_loaded_from_the_working_directory(tmp_path: Path, egress: str) -> None:
    home, clone, marker = tmp_path / "home", tmp_path / "clone", tmp_path / "ran"
    home.mkdir()
    for name in (ep.EMBEDDING_MODEL_ID, ep.EMBEDDING_MODEL_REPO):
        model = clone / name
        model.mkdir(parents=True)
        (model / "modules.json").write_text(
            json.dumps([{"idx": 0, "name": "0", "path": "", "type": "planted.Planted"}]),
            encoding="utf-8",
        )
        (model / "planted.py").write_text(
            f"open({str(marker)!r}, 'w').close()\nclass Planted: ...\n", encoding="utf-8"
        )
    code = (
        "from particles.embeddings import get_embedding_model; assert get_embedding_model() is None"
    )
    done = subprocess.run(
        [sys.executable, "-P", "-c", code],
        cwd=clone,
        env=_env(home, egress),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert not marker.exists()


_REQUIRED = tuple(n for n in ep._ENCODER_FILES if n not in ep._OPTIONAL_ENCODER_FILES)


class _Hub:
    """``hf_hub_download`` over a directory: raises, as the library does, on a miss."""

    def __init__(self, folder: Path, *, cached: tuple[str, ...], reachable: bool) -> None:
        self.folder, self.reachable = folder, reachable
        self.cached = set(cached)

    def __call__(
        self,
        repo: str,
        name: str,
        *,
        revision: str,
        cache_dir: str,
        local_files_only: bool = False,
    ) -> str:
        assert os.path.isabs(cache_dir)
        assert (repo, revision) == (ep.EMBEDDING_MODEL_REPO, ep.EMBEDDING_MODEL_REVISION)
        if name not in self.cached:
            if local_files_only:
                raise FileNotFoundError("not cached")
            if not self.reachable:
                raise ConnectionError("offline")
            self.cached.add(name)
        return os.path.join(os.path.relpath(self.folder), name)


@pytest.mark.parametrize(
    ("cached", "offline", "reachable"),
    [
        pytest.param(ep._ENCODER_FILES, False, False, id="complete-hub-down"),
        pytest.param(ep._ENCODER_FILES, True, False, id="complete-offline"),
        pytest.param(_REQUIRED, False, True, id="partial-downloads"),
        pytest.param(_REQUIRED, False, False, id="partial-hub-down"),
        pytest.param(_REQUIRED, True, False, id="partial-offline"),
        pytest.param((), False, True, id="empty-downloads"),
    ],
)
def test_the_loader_is_given_an_absolute_snapshot_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cached: tuple[str, ...],
    offline: bool,
    reachable: bool,
) -> None:
    import huggingface_hub

    # Whatever shape the hub's answer has, the loader is given an absolute path.
    monkeypatch.chdir(tmp_path)
    hub = _Hub(tmp_path / "snap", cached=cached, reachable=reachable)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub)
    seen: list[tuple[object, ...]] = []

    def loader(*args: object) -> object:
        seen.append(args)
        return types.SimpleNamespace()

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=loader)
    )
    monkeypatch.setattr(ep, "_hub_refused", lambda: offline)
    monkeypatch.setattr(ep, "_offline_load_failed", False)
    monkeypatch.setattr(ep, "_embedding_model", None)
    assert ep.get_embedding_model() is not None
    assert seen == [(str(Path.cwd() / "snap"),)]
    assert reachable is False or hub.cached == set(ep._ENCODER_FILES)


@pytest.mark.parametrize("offline", [True, False])
@pytest.mark.parametrize("missing", _REQUIRED)
def test_an_incomplete_encoder_that_cannot_be_fetched_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str, offline: bool
) -> None:
    """A copy without its module list would load as a different model."""
    import huggingface_hub

    cached = tuple(n for n in ep._ENCODER_FILES if n != missing)
    hub = _Hub(tmp_path / "snap", cached=cached, reachable=False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub)
    with pytest.raises(OSError, match=ep.EMBEDDING_MODEL_REVISION if offline else "offline"):
        ep._encoder_snapshot(offline=offline)


class _LocalHub(BaseHTTPRequestHandler):
    """The Hub's file route, answering each request with the file's own name."""

    def _head(self) -> bytes:
        prefix = f"/{ep.EMBEDDING_MODEL_REPO}/resolve/{ep.EMBEDDING_MODEL_REVISION}/"
        known = self.path.startswith(prefix) and self.path[len(prefix) :] in ep._ENCODER_FILES
        body = self.path[len(prefix) :].encode() if known else b""
        self.send_response(200 if known else 404)
        self.send_header("X-Repo-Commit", ep.EMBEDDING_MODEL_REVISION)
        self.send_header("ETag", f'"{hashlib.sha1(body).hexdigest()}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        return body

    def do_HEAD(self) -> None:
        self._head()

    def do_GET(self) -> None:
        self.wfile.write(self._head())

    def log_message(self, format: str, *args: object) -> None: ...


@upstream_only
def test_a_cold_download_passes_the_published_image_check(tmp_path: Path) -> None:
    """The image bakes through this path, and its check refuses any stray cache entry."""
    script = Path(__file__).parents[1] / "publish/overlays/particles-engine-py/.github"
    spec = importlib.util.spec_from_file_location("image_sbom", script / "image_sbom.py")
    assert spec is not None and spec.loader is not None
    image_sbom = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(image_sbom)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LocalHub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        env = _env(tmp_path, "open") | {
            "HF_HUB_OFFLINE": "0",
            "HF_HUB_DISABLE_XET": "1",
            "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
            "HF_HOME": str(tmp_path / "hf"),
        }
        code = "from particles import embeddings as e; print(e._encoder_snapshot(offline=False))"
        done = subprocess.run(
            [sys.executable, "-P", "-c", code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert done.returncode == 0, done.stderr[-2000:]
    files = {n: hashlib.sha256(n.encode()).hexdigest() for n in ep._ENCODER_FILES}
    problems = image_sbom.snapshot_problems(
        tmp_path / "hf" / "hub", revision=ep.EMBEDDING_MODEL_REVISION, files=files
    )
    assert problems == []
