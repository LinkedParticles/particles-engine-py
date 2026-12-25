# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The namespace key that scopes a qualified subject name.

A qualified name (a filename, a record code, an identifier the non-entity gate
kept) is scoped by the project its source came from. Only a Surface adapter
knows how its own ``project:`` tags fold: an entry deposited before worktree
folding keeps a per-worktree tag beside the canonical one, because entry tags
are additive. So the Engine exposes one registration point and
treats whatever key it returns as an opaque string.

The default, with nothing registered, is the entry's project key when it has
exactly one, and ``None`` otherwise. ``None`` means the gate suppresses the
name, which is behaviour (the fail-closed rule).

A second registration point maps an absolute path to its path from the
repository root. The Engine cannot turn a project key back into
a directory, so only the Surface can say that
``/…/worktrees/x/particles/config.py`` is ``particles/config.py``. With
nothing registered, every path is kept as spelled.

A third maps a namespace key to the repository its bare pull-request and
release names belong to. The default reads the operator's
``subject_gate.work_ids.repositories``; a Surface that can see a checkout may
register one that also knows its tags and commits.

A fourth gives a namespace key its display form: the name a
curation surface prints for the project. A key is an opaque string to the
Engine, so only the Surface can say that ``-Users-me-src-app`` is ``app``.
With nothing registered, the display form is the repository's name when the
operator configured one for the key, and the key itself otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from particles.config import get_config
from particles.core.observer_scope import project_keys
from particles.core.work_fold import WorkRepository
from particles.ingest.authorities.registry import RecognizeContext

if TYPE_CHECKING:
    from particles.extraction.general import CandidateParticle

#: ``(entry_tags, entry_uri) -> namespace key | None``.
NamespaceHook = Callable[[Sequence[str], str | None], str | None]

#: ``(namespace_key, absolute_path) -> root-relative path | None``.
RelativePathHook = Callable[[str, str], str | None]

#: ``(namespace_key) -> the namespace's repository | None``.
WorkRepositoryHook = Callable[[str], WorkRepository | None]

#: ``(namespace_key) -> display name | None``.
NamespaceDisplayHook = Callable[[str, Sequence[str]], str | None]

_HOOK: NamespaceHook | None = None
_DISPLAY_HOOK: NamespaceDisplayHook | None = None
_RELATIVE_HOOK: RelativePathHook | None = None
_WORK_HOOK: WorkRepositoryHook | None = None


def register_artifact_namespace(hook: NamespaceHook | None) -> None:
    """Install the Surface adapter's key rule; ``None`` restores the default."""
    global _HOOK
    _HOOK = hook


def register_artifact_relative_path(hook: RelativePathHook | None) -> None:
    """Install the Surface adapter's root rule; ``None`` restores the default."""
    global _RELATIVE_HOOK
    _RELATIVE_HOOK = hook


def register_work_repository(hook: WorkRepositoryHook | None) -> None:
    """Install a Surface's repository rule; ``None`` restores the default."""
    global _WORK_HOOK
    _WORK_HOOK = hook


def register_namespace_display(hook: NamespaceDisplayHook | None) -> None:
    """Install a Surface's display rule; ``None`` restores the default."""
    global _DISPLAY_HOOK
    _DISPLAY_HOOK = hook


def namespace_display(namespace_key: str, uris: Sequence[str] = ()) -> str:
    """The name a surface prints for the project ``namespace_key`` scopes.

    Display only: nothing resolves a Subject by it. The Surface's rule first,
    then the name of the repository the operator configured for the key, then
    the key as it stands. ``uris`` are addresses of sources the store holds
    for the project, which the Surface's rule may read the name from; the
    Engine reads nothing from them.
    """
    if _DISPLAY_HOOK is not None:
        shown = _DISPLAY_HOOK(namespace_key, uris)
        if shown:
            return shown
    repository = default_work_repository(namespace_key)
    if repository is not None and repository.slug:
        return repository.slug.rsplit("/", 1)[-1]
    return namespace_key


def default_work_repository(namespace_key: str | None) -> WorkRepository | None:
    """The repository the operator configured for this namespace, with no checkout."""
    if not namespace_key:
        return None
    cfg = get_config().subject_gate.work_ids
    slug = cfg.repositories.get(namespace_key)
    if not slug:
        return None
    return WorkRepository(slug=slug, products=frozenset(p.lower() for p in cfg.products))


def work_repository_for(namespace_key: str | None) -> WorkRepository | None:
    """The repository a bare work identifier in this namespace belongs to, or ``None``."""
    if _WORK_HOOK is not None and namespace_key:
        found = _WORK_HOOK(namespace_key)
        if found is not None:
            return found
    return default_work_repository(namespace_key)


def artifact_relative_path(namespace_key: str, path: str) -> str | None:
    """The root-relative form of an absolute ``path`` in this project, or ``None``.

    ``None`` keeps the path as spelled: nothing is registered, or the Surface
    found no directory of this project the path lies under.
    """
    if _RELATIVE_HOOK is None:
        return None
    return _RELATIVE_HOOK(namespace_key, path)


def default_namespace_key(tags: Sequence[str], uri: str | None = None) -> str | None:
    """The entry's single project key, or ``None`` with none or several."""
    keys = project_keys(tags)
    return next(iter(keys)) if len(keys) == 1 else None


def artifact_namespace_for(tags: Sequence[str], uri: str | None = None) -> str | None:
    """The key a qualified name from this entry is scoped by, or ``None``."""
    if _HOOK is not None:
        return _HOOK(tags, uri)
    return default_namespace_key(tags, uri)


def qualified_contexts(
    candidate: CandidateParticle,
    tags: Sequence[str],
    uri: str | None,
    source_type: str | None,
) -> dict[str, RecognizeContext]:
    """The resolver contexts for a candidate's qualified names.

    Empty when the gate qualified nothing. The key is recomputed rather than
    carried on the candidate, so a Client dataclass never holds an Engine
    decision about scope.
    """
    if not candidate.qualified_subjects:
        return {}
    key = artifact_namespace_for(tags, uri)
    contexts: dict[str, RecognizeContext] = {}
    for name, cls in candidate.qualified_subjects.items():
        placement = candidate.work_refs.get(name)
        if placement is not None:
            # a placed change or release carries its own identity, so
            # it resolves even where the entry has no project key.
            contexts[name] = RecognizeContext(
                token_class=cls,
                namespace_key=key or "",
                source_type=source_type,
                work_ref=placement,
            )
        elif key is not None:
            contexts[name] = RecognizeContext(
                token_class=cls, namespace_key=key, source_type=source_type
            )
    return contexts
