# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Read what a Claude Code session was told from its raw transcript.

Claude Code writes the context it injects as ``attachment`` records, which the
distiller drops: the ``CLAUDE.md`` / ``AGENTS.md`` chain and ``MEMORY.md``
(``instructions``), nested rule files (``nested_memory``), files the person
named (``file``), and the ``environment`` block. This module turns them into a
context manifest the engine can match a session's claims against:

* a **document** item per file, by path and the SHA-256 of its content as the
  deposit would shape it (a memory file through
  :func:`~particles.api.cli._claude_code.filter_memory_file_for_deposit`, any
  other file through the rule-file filter), never its text;
* one **environment** item: the working directory, the repository it belongs
  to when it is a worktree, and the additional working directories.

The harness's record kinds stay here, in the Surface adapter: the engine reads
the teller class and records the label as an opaque string. Nothing here reads
``session_context`` (the user's email), ``credential_org``, the tool listings,
the skill bodies (skills are not tellers, by the owner's ruling) or
the system prompt.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from particles.api.cli._project_identity import repository_root
from particles.store.told_store import MAX_MANIFEST_ITEMS, ContextManifest, ContextManifestItem

__all__ = ["DocumentShaper", "context_manifest", "manifest_items"]

#: Shapes a loaded file's text as the deposit would: ``(path, text) -> text``.
DocumentShaper = Callable[[Path, str], str]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _documents(attachment: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``(label, path, text)`` for each file one attachment record carries."""
    kind = attachment.get("type")
    out: list[tuple[str, str, str]] = []
    if kind == "instructions":
        for entry in attachment.get("files") or []:
            if (
                isinstance(entry, dict)
                and entry.get("path")
                and isinstance(entry.get("content"), str)
            ):
                label = f"instructions:{str(entry.get('type') or '').lower()}".rstrip(":")
                out.append((label, str(entry["path"]), entry["content"]))
    elif kind == "nested_memory":
        content = attachment.get("content")
        if isinstance(content, dict) and isinstance(content.get("content"), str):
            path = content.get("path") or attachment.get("path")
            if path:
                out.append(("nested_memory", str(path), content["content"]))
    elif kind == "file":
        content = attachment.get("content")
        inner = content.get("file") if isinstance(content, dict) else None
        if isinstance(inner, dict) and isinstance(inner.get("content"), str):
            path = inner.get("filePath") or attachment.get("filename")
            if path:
                out.append(("file", str(path), inner["content"]))
    return out


def _environment(attachment: dict[str, Any]) -> ContextManifestItem | None:
    snapshot = attachment.get("snapshot")
    if not isinstance(snapshot, dict):
        return None
    cwd = snapshot.get("workingDirectory")
    paths: list[str] = []
    if isinstance(cwd, str) and cwd:
        paths.append(cwd)
        if snapshot.get("isWorktree"):
            root = str(repository_root(Path(cwd)))
            if root not in paths:
                paths.append(root)
    for extra in snapshot.get("additionalWorkingDirectories") or []:
        if isinstance(extra, str) and extra and extra not in paths:
            paths.append(extra)
    if not paths:
        return None
    worktree = snapshot.get("isWorktree")
    return ContextManifestItem(
        teller_class="environment",
        label="environment",
        paths=paths[:32],
        is_worktree=worktree if isinstance(worktree, bool) else None,
    )


def manifest_items(jsonl_text: str, shape: DocumentShaper) -> list[ContextManifestItem]:
    """The manifest items of one raw transcript, each file and environment once.

    A file loaded twice with one content is one item; loaded with two contents
    (edited mid-session), it is two. The newest environment block wins.
    """
    documents: dict[tuple[str, str], ContextManifestItem] = {}
    environment: ContextManifestItem | None = None
    for raw_line in jsonl_text.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            record = json.loads(raw_line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(record, dict) or record.get("type") != "attachment":
            continue
        attachment = record.get("attachment")
        if not isinstance(attachment, dict):
            continue
        if attachment.get("type") == "environment":
            environment = _environment(attachment) or environment
            continue
        for label, path, text in _documents(attachment):
            try:
                shaped = shape(Path(path), text)
            except Exception:  # noqa: BLE001 - a shaping failure costs the item's hash only
                shaped = text
            digest = _sha(shaped)
            documents.setdefault(
                (path, digest),
                ContextManifestItem(teller_class="document", label=label, path=path, sha256=digest),
            )
    items = list(documents.values())
    if environment is not None:
        items.insert(0, environment)
    return items[:MAX_MANIFEST_ITEMS]


def context_manifest(
    jsonl_text: str, session_id: str, shape: DocumentShaper, *, now: datetime | None = None
) -> ContextManifest | None:
    """The manifest to send for one session, or ``None`` when it was told nothing."""
    items = manifest_items(jsonl_text, shape)
    if not items:
        return None
    return ContextManifest(session_id=session_id, recorded_at=now or datetime.now(UTC), items=items)
