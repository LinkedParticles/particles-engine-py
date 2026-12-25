# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Which lines of a loaded ``MEMORY.md`` region the store no longer holds.

The SessionStart hook reads the ids in the sources trailer of the projected
region the session loaded, and asks the store for the status of each. Every
line whose belief is no longer ``ACTIVE``, whatever retired it, is named at
the top of the session's context with what happened to it.

Two halves. :func:`gather_loaded_statuses` is the store read, one batched
read by id (addressing, so no observer filter applies), which the
engine serves over HTTP for a thin client. :func:`render_loaded_retired` is
pure: it decides which entries to name and words each one from the table
below, keyed on the status reason.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.db import session_scope
from particles.operations.lineage import successor_particles
from particles.render.markdown import quoted_claim
from particles.store.particle_store import ParticleRow

#: Length of a full particle id (a UUID string). Anything shorter is a display
#: prefix (``p-<shortid>``).
_FULL_ID_LEN = 36

#: The shortest prefix read: the display length. A shorter one would make the
#: read a prefix search rather than addressing by id.
_MIN_PREFIX_LEN = 8

#: Reasons that retire a claim as replaced by a newer one. Kept as strings: the
#: wire carries the reason as text, and an engine newer than this client may
#: send one it does not know, which then reads through the fallback row.
_SUPERSEDED = frozenset(
    {
        "SUPERSEDED_BY_UPDATE",
        "DOCUMENT_SUPERSEDED",
        "SUPERSEDED_BY_REANCHOR",
        "SUPERSEDED_BY_REINDEX",
        "EXPLICIT_SUPERSESSION",
    }
)
_SET_ASIDE = frozenset({"CONFLICT_RESOLVED", "LOWER_TRUST_SOURCE", "TRUST_DEMOTED"})
_RETRACTED = {
    "EXPLICIT_RETRACTION": "by the operator",
    "SOURCE_RETRACTED": "with its source",
}

#: The demotions ``particles particle restore`` reverses; the
#: same set as ``particle_store.REPLACEMENT_DEMOTIONS``.
_RESTORABLE = frozenset({"SUPERSEDED_BY_UPDATE", "DOCUMENT_SUPERSEDED", "SUPERSEDED_BY_REANCHOR"})

#: The statuses the section names. ``INCONSISTENCY`` belongs to a conflict
#: record, which no projection selects, and is left out.
_RETIRED_STATUSES = frozenset({"SUPERSEDED", "RETRACTED", "PROVENANCE_STALE"})


class LoadedStatus(BaseModel):
    """The store's status of one loaded trailer id that is not ``ACTIVE``."""

    id: str = Field(description="The id as asked: a display prefix or a full id, without `p-`.")
    particle_id: str | None = Field(
        default=None, description="The full id it names; null when the store holds no such id."
    )
    status: str | None = Field(
        default=None, description="The particle's status; null when the store holds no such id."
    )
    status_reason: str | None = None
    retired_at: datetime | None = Field(
        default=None, description="When it left ACTIVE (the write-once retirement stamp)."
    )
    content: str | None = None
    replacement_id: str | None = Field(
        default=None, description="The claim recorded as replacing it, when there is one."
    )
    replacement_content: str | None = None


def _bare(raw: str) -> str:
    return raw.strip().removeprefix("p-")


async def gather_loaded_statuses(session: AsyncSession, ids: Sequence[str]) -> list[LoadedStatus]:
    """The status of every id in ``ids`` that is not ``ACTIVE``, in the order asked.

    Sparse: an ``ACTIVE`` id is left out, and so is a display prefix that names
    more than one particle, since it cannot be read, or one shorter than the
    display length, which would make this a search. A prefix or id that names
    nothing is returned with no status: the store no longer holds it.
    """
    asked = list(dict.fromkeys(b for raw in ids if len(b := _bare(raw)) >= _MIN_PREFIX_LEN))
    if not asked:
        return []
    by_len: dict[int, set[str]] = defaultdict(set)
    for raw in asked:
        by_len[min(len(raw), _FULL_ID_LEN)].add(raw)
    matches: dict[str, list[ParticleRow]] = defaultdict(list)
    for length, keys in by_len.items():
        column = (
            ParticleRow.id if length == _FULL_ID_LEN else func.substr(ParticleRow.id, 1, length)
        )
        rows = (await session.execute(select(ParticleRow).where(column.in_(keys)))).scalars()
        for row in rows:
            matches[row.id[:length]].append(row)

    retired_ids = [
        hits[0].id
        for raw in asked
        if len(hits := matches.get(raw[:_FULL_ID_LEN], [])) == 1 and hits[0].status != "ACTIVE"
    ]
    # One lineage lookup for every retired claim the session loaded.
    replacements = await successor_particles(session, retired_ids)
    out: list[LoadedStatus] = []
    for raw in asked:
        hits = matches.get(raw[:_FULL_ID_LEN], [])
        if not hits:
            out.append(LoadedStatus(id=raw))
            continue
        if len(hits) > 1:
            continue
        row = hits[0]
        if row.status == "ACTIVE":
            continue
        replacement = replacements.get(row.id)
        retired_at = row.retired_at
        if retired_at is not None and retired_at.tzinfo is None:
            retired_at = retired_at.replace(tzinfo=UTC)
        out.append(
            LoadedStatus(
                id=raw,
                particle_id=row.id,
                status=row.status,
                status_reason=row.status_reason,
                retired_at=retired_at,
                content=row.content,
                replacement_id=replacement.id if replacement is not None else None,
                replacement_content=replacement.content if replacement is not None else None,
            )
        )
    return out


async def build_loaded_statuses(store: str, ids: Sequence[str]) -> list[LoadedStatus]:
    """:func:`gather_loaded_statuses` against the store named ``store``."""
    async with session_scope(store) as session:
        return await gather_loaded_statuses(session, ids)


# ---------------------------------------------------------------------------
# The section (pure)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedRetiredSection:
    """The rendered section and the ids it named, in order."""

    text: str
    named: list[str]


def names(entry: LoadedStatus) -> bool:
    """Whether the section names ``entry`` (scope)."""
    if entry.status is None:
        return True
    if entry.status not in _RETIRED_STATUSES:
        return False
    # A merged duplicate's content still holds, stated by the survivor.
    return not (entry.status == "SUPERSEDED" and entry.status_reason == "DUPLICATE_MERGED")


def _short(full_id: str) -> str:
    return f"p-{full_id[:8]}"


def _replacement(entry: LoadedStatus) -> str:
    if entry.replacement_id is None:
        return ""
    return f"`{_short(entry.replacement_id)}` {quoted_claim(entry.replacement_content or '', 160)}"


def what_happened(entry: LoadedStatus) -> str:
    """The clause that says what happened to the line, not that it is false."""
    if entry.status is None:
        return "deleted from the store"
    # A retirement older than the write-once stamp has no date.
    on = f" {entry.retired_at.date().isoformat()}" if entry.retired_at is not None else ""
    reason = entry.status_reason or ""
    replacement = _replacement(entry)
    if reason in _SUPERSEDED:
        return f"superseded{on} by {replacement}" if replacement else f"superseded{on}"
    if reason in _SET_ASIDE:
        favour = f" in favour of {replacement}" if replacement else ""
        return f"set aside{on}{favour} (a conflict was resolved against it)"
    if reason == "CONFLICT_PENDING":
        against = f" against {replacement}" if replacement else ""
        return f"held for review{on}{against}; not yet ruled"
    if reason == "RETRACTED_DEPENDENCY":
        return f"retired{on}: a claim it rested on was retracted"
    if reason in _RETRACTED:
        return f"retracted{on} ({_RETRACTED[reason]})"
    if reason == "VALIDITY_EXPIRED":
        return f"its stated validity ended{on}" if on else "its stated validity ended"
    if entry.status == "PROVENANCE_STALE" and reason in {"CORPUS_ENTRY_MISSING", ""}:
        return f"retired{on}: its source no longer states it"
    return f"retired{on} ({reason or entry.status})"


def _carried_by_notice(entry: LoadedStatus, notice_text: str) -> bool:
    """Whether the notice in the same context names this claim's restore."""
    if entry.particle_id is None:
        return False
    return f"particles particle restore {entry.particle_id[:8]} " in notice_text


def render_loaded_retired(
    entries: Iterable[LoadedStatus],
    *,
    rendered_at: datetime | None,
    notice_text: str,
    max_lines: int,
) -> LoadedRetiredSection:
    """The section naming every loaded line the store no longer holds as current.

    ``notice_text`` is the retirement notice delivered in the same context:
    a restorable claim it already carries points there, and one it does not
    carries its own restore command, so the command is never lost. Empty when
    nothing is named.
    """
    named = [e for e in entries if names(e)]
    if not named:
        return LoadedRetiredSection("", [])
    when = f" (its render: {rendered_at.astimezone(UTC):%Y-%m-%d %H:%M} UTC)" if rendered_at else ""
    lines = [f"_Lines in the loaded MEMORY.md the store no longer holds as current{when}:_"]
    shown = named[: max(0, max_lines)]
    for entry in shown:
        label = _short(entry.particle_id) if entry.particle_id else f"p-{entry.id[:8]}"
        text = f" {quoted_claim(entry.content, 160)}" if entry.content is not None else ""
        line = f"- `{label}`{text} {what_happened(entry)}"
        if entry.particle_id is not None and entry.status_reason in _RESTORABLE:
            if _carried_by_notice(entry, notice_text):
                line += " (restore: see the retirement notice below)"
            else:
                line += (
                    f" · restore: particles particle restore {entry.particle_id[:8]}"
                    " --replacement wrong|holds"
                )
        lines.append(line)
    rest = len(named) - len(shown)
    if rest > 0:
        lines.append(f"- … and {rest} more; `particles particle show <id>` for each.")
    return LoadedRetiredSection("\n".join(lines) + "\n", [e.particle_id or e.id for e in shown])
