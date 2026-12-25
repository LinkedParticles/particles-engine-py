# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The image's version-free closure key (`deploy/closure_key.py`).

The engine image's closure and encoder layers are cached on this script's
output, so a release that changes only the version and the code must give the
same output, and any change to the closure or the encoder pin must not.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "deploy" / "closure_key.py"


def _load():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("closure_key", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ck = _load()

PYPROJECT = """[build-system]
requires = ["hatchling"]

[project]
name = "linkedparticles"
version = "1.268.0"
dependencies = ["httpx>=0.27"]

[tool.other]
version = "9.9.9"
"""

LOCK = """version = 1

[[package]]
name = "httpx"
version = "0.28.1"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "linkedparticles"
version = "1.268.0"
source = { editable = "." }
dependencies = [
    { name = "httpx" },
]
"""


def _bump(text: str, version: str) -> str:
    return text.replace('version = "1.268.0"', f'version = "{version}"')


def test_a_version_bump_leaves_the_key_unchanged() -> None:
    a = (ck.strip_pyproject(PYPROJECT), ck.strip_lock(LOCK, "linkedparticles"))
    b = (
        ck.strip_pyproject(_bump(PYPROJECT, "1.269.0")),
        ck.strip_lock(_bump(LOCK, "1.269.0"), "linkedparticles"),
    )
    assert a == b
    assert 'version = "0"' in a[0] and 'version = "9.9.9"' in a[0]
    assert 'name = "httpx"\nversion = "0.28.1"' in a[1]


def test_a_closure_change_changes_the_key() -> None:
    moved = LOCK.replace('version = "0.28.1"', 'version = "0.28.2"')
    assert ck.strip_lock(moved, "linkedparticles") != ck.strip_lock(LOCK, "linkedparticles")


DYNAMIC = PYPROJECT.replace('version = "1.268.0"', 'dynamic = ["version"]')
DYNAMIC_LOCK = LOCK.replace(
    'name = "linkedparticles"\nversion = "1.268.0"\n', 'name = "linkedparticles"\n'
)


def test_a_tag_derived_version_passes_through() -> None:
    assert ck.strip_pyproject(DYNAMIC) == DYNAMIC
    assert ck.strip_lock(DYNAMIC_LOCK, "linkedparticles") == DYNAMIC_LOCK


def test_an_unexpected_layout_fails_loudly() -> None:
    with pytest.raises(ValueError, match="no version line and no dynamic version"):
        ck.strip_pyproject("[project]\nname = 'x'\n")
    with pytest.raises(ValueError, match="0 editable entries"):
        ck.strip_lock(LOCK, "someone-else")
    with pytest.raises(ValueError, match="EMBEDDING_MODEL_REVISION"):
        ck.encoder_pin('EMBEDDING_MODEL_ID = "m"\n')


@pytest.mark.skipif(
    not (_ROOT / "uv.lock").is_file(),
    reason="the published engine tree carries no uv.lock (the export cuts none for it)",
)
def test_the_real_tree_reads_and_keys(tmp_path: Path) -> None:
    out = tmp_path / "key"
    argv = [str(_ROOT / f) for f in ("pyproject.toml", "uv.lock", "particles/embeddings.py")]
    assert ck.main([*argv, str(out)]) == 0
    from particles.embeddings import EMBEDDING_MODEL_ID, EMBEDDING_MODEL_REVISION

    assert (out / "encoder.txt").read_text().split() == [
        EMBEDDING_MODEL_ID,
        EMBEDDING_MODEL_REVISION,
    ]
    # The real project's version is read from the release tag, so its
    # manifest and lockfile carry none and pass through unchanged.
    assert (out / "pyproject.toml").read_text() == (_ROOT / "pyproject.toml").read_text()
    assert (out / "uv.lock").read_text() == (_ROOT / "uv.lock").read_text()
    assert ck.project_name((_ROOT / "pyproject.toml").read_text()) == "linkedparticles"
