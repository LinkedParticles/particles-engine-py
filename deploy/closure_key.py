# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Write the inputs of the image's dependency and encoder layers, with the release version removed.

``deploy/Dockerfile`` installs the locked dependency closure and bakes the
embedding encoder before it copies the package in, so that both layers come
from the build cache when only the code changed. Every release changes the
project's own version in ``pyproject.toml`` and in the root package entry of
``uv.lock``, and either change alone would rebuild both layers: about two and a
half minutes of downloads per release. This script copies the two files with
that one version replaced by ``0``, and writes the encoder's pinned model id and
revision to ``encoder.txt``, so the layers' cache keys change only when the
closure or the encoder does.

Nothing else is changed: a dependency added, removed or moved still changes the
copied ``uv.lock`` and rebuilds the closure. The version-free files install only
the closure (``uv sync --no-install-project``); the real files install the
project afterwards. Standard library only, run with the base image's Python.

A project whose version is read from the release tag has no
version in either file, so both are already version-free and pass through
unchanged; the version the build installs is given separately, as
``SETUPTOOLS_SCM_PRETEND_VERSION``.

Usage (inside the build)::

    python closure_key.py <pyproject.toml> <uv.lock> <embeddings.py> <out-dir>
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

#: The placeholder that stands in for the release version.
PLACEHOLDER = "0"


def project_name(pyproject: str) -> str:
    """The ``[project]`` table's ``name``."""
    table = re.search(r"^\[project\]\n(.*?)(?=^\[|\Z)", pyproject, re.M | re.S)
    found = re.search(r'^name = "([^"]+)"$', table.group(1), re.M) if table else None
    if found is None:
        raise ValueError("pyproject.toml has no [project] name")
    return found.group(1)


def _dynamic_version(table: str) -> bool:
    """Whether a ``[project]`` table declares its version dynamic (read from the tag)."""
    found = re.search(r"^dynamic = \[(.*?)\]", table, re.M | re.S)
    return found is not None and '"version"' in found.group(1)


def strip_pyproject(pyproject: str) -> str:
    """``pyproject.toml`` with the ``[project]`` table's ``version`` replaced.

    A project whose version is dynamic (read from the release tag) has no
    version line to replace, and its manifest is returned as it is.
    """
    table = re.search(r"^\[project\]\n(.*?)(?=^\[|\Z)", pyproject, re.M | re.S)
    if table is None:
        raise ValueError("pyproject.toml has no [project] table")
    body, n = re.subn(
        r'^version = "[^"]*"$', f'version = "{PLACEHOLDER}"', table.group(1), count=1, flags=re.M
    )
    if n != 1:
        if _dynamic_version(table.group(1)):
            return pyproject
        raise ValueError("the [project] table has no version line and no dynamic version")
    return pyproject[: table.start(1)] + body + pyproject[table.end(1) :]


def strip_lock(lock: str, name: str) -> str:
    """``uv.lock`` with the version of the project's own (editable) entry replaced.

    A project whose version is dynamic has an entry with no version line, and
    the lockfile is returned as it is.
    """
    dynamic = re.compile(
        r'^\[\[package\]\]\nname = "' + re.escape(name) + r'"\nsource = \{ editable = "\." \}',
        re.M,
    )
    if len(dynamic.findall(lock)) == 1:
        return lock
    pattern = (
        r'(^\[\[package\]\]\nname = "' + re.escape(name) + r'"\nversion = )"[^"]*"'
        r'(\nsource = \{ editable = "\." \})'
    )
    out, n = re.subn(pattern, rf'\g<1>"{PLACEHOLDER}"\g<2>', lock, flags=re.M)
    if n != 1:
        raise ValueError(f"uv.lock has {n} editable entries for {name!r}, expected one")
    return out


def encoder_pin(source: str) -> tuple[str, str]:
    """``EMBEDDING_MODEL_ID`` and ``EMBEDDING_MODEL_REVISION`` from ``particles/embeddings.py``."""
    found: dict[str, str] = {}
    for node in ast.parse(source).body:
        target = node.target if isinstance(node, ast.AnnAssign) else None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        value = node.value if isinstance(node, ast.Assign | ast.AnnAssign) else None
        if (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            found[target.id] = value.value
    try:
        return found["EMBEDDING_MODEL_ID"], found["EMBEDDING_MODEL_REVISION"]
    except KeyError as exc:
        raise ValueError(f"particles/embeddings.py assigns no string constant {exc}") from exc


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    pyproject, lock, embeddings, out = (Path(a) for a in argv)
    text = pyproject.read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pyproject.toml").write_text(strip_pyproject(text), encoding="utf-8")
    (out / "uv.lock").write_text(
        strip_lock(lock.read_text(encoding="utf-8"), project_name(text)), encoding="utf-8"
    )
    model, revision = encoder_pin(embeddings.read_text(encoding="utf-8"))
    (out / "encoder.txt").write_text(f"{model}\n{revision}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
