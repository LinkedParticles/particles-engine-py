# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""What each session was shown at session start, and what each read served.

One row per SessionStart that delivered context: the session id and time, the
SessionStart source (``startup`` / ``clear`` / ``compact``), the hook's action
(``full`` / ``diff`` / ``skip``), the session's resolved project key, whether
the digest was read through observer scope, and the beliefs the session
received, in the order shown. The hook writes the row after it has cut the
injected text to its byte budget, so a row holds what the session received and
never what the engine rendered.

Each row is a **primary record** (D1): it cannot be re-derived,
because the ranking behind a projection or a digest depends on config, lens and
utility state at that moment. It therefore lives in its own module, outside the
utility store, and no clear, rebuild, re-mine or consolidation pass touches it.
``db init --force`` keeps it (``PRESERVED_TABLES``). Rows are
only appended.

No read surface exposes the rows: :func:`session_exposures_for`
is the accessor for the readers that follow. Retention is uncapped for now.

The served-results record is the sibling: one row per query result
or opened belief that a surface handed to a reader, written by that surface
after its own cut. A served row has the same standing as a session-start row.
Its beliefs are rows of their own in ``served_beliefs``, indexed by time and
belief, so that a reader can ask which beliefs were served inside a window
without opening any result (:func:`served_belief_ids_since`). Question text,
where the operator keeps it, lives in ``served_questions``, so that removing it
never edits a served row (:func:`purge_served_questions`). The ranking
configuration in force is stored once per distinct digest in
``ranking_configs``.

The functions flush and never commit: the caller owns the transaction.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field
from sqlalchemy import (
    Boolean,
    ColumnElement,
    DateTime,
    Float,
    Index,
    Integer,
    Select,
    String,
    Text,
    delete,
    func,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from particles.core.observer_scope import canonical_project_key
from particles.db import Base

__all__ = [
    "MAX_SERVED_BELIEFS",
    "PRESERVED_TABLES",
    "RankingConfigRow",
    "ServedBelief",
    "ServedBeliefRow",
    "ServedQuestionRow",
    "ServedResult",
    "ServedResultRow",
    "SessionExposure",
    "SessionExposureRow",
    "ShownBelief",
    "StoredServedResult",
    "count_served_questions",
    "purge_served_questions",
    "record_served_result",
    "record_session_exposure",
    "served_belief_ids_since",
    "served_results_between",
    "served_results_for",
    "session_exposures_for",
    "shown_belief_ids_since",
]

#: Tables a store rebuild keeps (``db init --force``): these records cannot be
#: re-derived from the corpus.
PRESERVED_TABLES: frozenset[str] = frozenset(
    {
        "session_exposures",
        "served_results",
        "served_beliefs",
        "served_questions",
        "ranking_configs",
    }
)

#: The most beliefs one served result names: as many as one query may retrieve
#: (``QueryRequest.top_k``).
MAX_SERVED_BELIEFS = 200

#: Surfaces that copy the store rather than hand a reader chosen beliefs: the
#: history feed's pages. Their served rows stay
#: recorded and are not exposure, so reach, the census's reached set, curation
#: stakes and unexamined reliance leave them out. A new surface
#: that copies the store joins this set in the change that adds it.
HISTORY_SURFACE = "http:history"
HISTORY_RECORDS_SURFACE = "http:history-records"
REPLICATION_SURFACES: frozenset[str] = frozenset({HISTORY_SURFACE, HISTORY_RECORDS_SURFACE})

#: Length of a full particle id (a UUID string). Anything shorter is a display
#: prefix (``p-<shortid>``) and is resolved at write time.
_FULL_ID_LEN = 36


class ShownBelief(BaseModel):
    """One belief a session was shown, in the order it was shown."""

    particle_id: str = Field(
        description="The belief's id. A short id that matches no stored particle is kept as given."
    )
    shown_as: Literal["projection", "digest", "retired"] = Field(
        description=(
            "How it was shown: a projected MEMORY.md line, a digest line, or a loaded"
            " line named at session start as no longer held."
        )
    )
    contested_bases: list[str] = Field(
        default_factory=list,
        description="The contested bases the shown line displayed; empty when none.",
    )


class SessionExposure(BaseModel):
    """One SessionStart's delivered context."""

    session_id: str
    recorded_at: datetime
    source: str = Field(description="The SessionStart source: startup, clear or compact.")
    action: Literal["full", "diff", "skip"]
    project_key: str = Field(description="The session's resolved project key.")
    observer_scope_applied: bool = Field(
        description="Whether the session read the store through its project observer."
    )
    beliefs: list[ShownBelief] = Field(default_factory=list)


#: ``recorded_by`` on a row the in-process writer (the hook writing its own
#: store) appended. No key principal is blank (``keys create`` and the record
#: rule refuse one), so an HTTP write never records it.
IN_PROCESS_RECORDER = ""


class SessionExposureRow(Base):
    """One SessionStart that delivered context. Append-only."""

    __tablename__ = "session_exposures"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String, nullable=False)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    action: Mapped[str] = mapped_column(String(8), nullable=False)
    project_key: Mapped[str] = mapped_column(String, nullable=False)
    observer_scope_applied: Mapped[bool] = mapped_column(Boolean, nullable=False)
    #: The shown beliefs in order, as a JSON array of :class:`ShownBelief`.
    beliefs: Mapped[str] = mapped_column(Text, nullable=False)
    #: The engine key principal that wrote the row over HTTP;
    #: :data:`IN_PROCESS_RECORDER` for an in-process write. ``None`` on a row
    #: whose writer was never recorded (one older than the column, or carried
    #: through a downgrade of it), which no reader trusts.
    recorded_by: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (Index("ix_session_exposures_session", "session_id", "recorded_at"),)

    def to_model(self) -> SessionExposure:
        recorded_at = self.recorded_at
        if recorded_at.tzinfo is None:
            # SQLite drops the offset; every row is written in UTC.
            recorded_at = recorded_at.replace(tzinfo=UTC)
        return SessionExposure(
            session_id=self.session_id,
            recorded_at=recorded_at,
            source=self.source,
            action=self.action,  # type: ignore[arg-type]
            project_key=self.project_key,
            observer_scope_applied=self.observer_scope_applied,
            beliefs=[ShownBelief.model_validate(b) for b in json.loads(self.beliefs)],
        )


async def _resolve_ids(session: AsyncSession, ids: set[str]) -> dict[str, str]:
    """Map each display prefix in ``ids`` to the one stored particle id it names.

    A prefix that matches no particle, or more than one, is left out, and the
    caller keeps it as given. Every status is searched: a belief retracted
    since it was rendered was still shown.
    """
    from particles.store.particle_store import ParticleRow

    by_len: dict[int, set[str]] = defaultdict(set)
    for raw in ids:
        if len(raw) < _FULL_ID_LEN:
            by_len[len(raw)].add(raw)
    resolved: dict[str, str] = {}
    for length, prefixes in by_len.items():
        rows = await session.execute(
            select(ParticleRow.id).where(func.substr(ParticleRow.id, 1, length).in_(prefixes))
        )
        matches: dict[str, list[str]] = defaultdict(list)
        for (full,) in rows:
            matches[full[:length]].append(full)
        resolved.update({p: hits[0] for p, hits in matches.items() if len(hits) == 1})
    return resolved


async def record_session_exposure(
    session: AsyncSession, exposure: SessionExposure, *, recorded_by: str | None = None
) -> int:
    """Append one session-start row, resolving ``p-`` short ids to full ids.

    ``recorded_by`` is the engine key principal of an HTTP write; an in-process
    write (none given) records :data:`IN_PROCESS_RECORDER`. Returns the new
    row's id. Earlier rows, including ones for the same session, are never
    changed.
    """
    stripped = [
        b.model_copy(update={"particle_id": b.particle_id.removeprefix("p-")})
        for b in exposure.beliefs
    ]
    resolved = await _resolve_ids(session, {b.particle_id for b in stripped})
    beliefs = [
        b.model_copy(update={"particle_id": resolved.get(b.particle_id, b.particle_id)})
        for b in stripped
    ]
    row = SessionExposureRow(
        session_id=exposure.session_id,
        recorded_at=exposure.recorded_at,
        source=exposure.source,
        action=exposure.action,
        # Stored as reads compare it, so one project is one key whatever form
        # the writer passed (security review 2026-10-30-1, AB69).
        project_key=(
            canonical_project_key(exposure.project_key)
            if exposure.project_key
            else exposure.project_key
        ),
        observer_scope_applied=exposure.observer_scope_applied,
        beliefs=json.dumps([b.model_dump() for b in beliefs]),
        recorded_by=IN_PROCESS_RECORDER if recorded_by is None else recorded_by,
    )
    session.add(row)
    await session.flush()
    return row.id


def recorded_by_one_of(recorders: Collection[str]) -> ColumnElement[bool]:
    """The rows an in-process writer recorded or one of ``recorders`` did.

    A row with no ``recorded_by`` is not among them. Its writer was never
    recorded: before migration 060 an agent key's HTTP row looked exactly like
    the hook's own, and a downgrade of 060 forgets every writer (security
    review 2026-10-28-2, AA44).
    """
    return SessionExposureRow.recorded_by.in_([IN_PROCESS_RECORDER, *sorted(recorders)])


async def session_exposures_for(
    session: AsyncSession, session_id: str, *, recorders: Collection[str] | None = None
) -> list[SessionExposure]:
    """Every session-start row recorded for ``session_id``, oldest first.

    With ``recorders``, only the rows an in-process writer recorded or one of
    those principals did (:func:`recorded_by_one_of`).
    """
    query = select(SessionExposureRow).where(SessionExposureRow.session_id == session_id)
    if recorders is not None:
        query = query.where(recorded_by_one_of(recorders))
    rows = await session.execute(
        query.order_by(SessionExposureRow.recorded_at, SessionExposureRow.id)
    )
    return [row.to_model() for row in rows.scalars()]


async def shown_belief_ids_since(
    session: AsyncSession, cutoff: datetime, *, recorders: Collection[str]
) -> tuple[set[str], int]:
    """The beliefs some session start named at or after ``cutoff``, and the rows read.

    A yes or no per belief: no session id, project or shown list
    leaves this function. Only the rows an in-process writer recorded or one of
    ``recorders`` did are read (:func:`recorded_by_one_of`). The second value
    is how many such rows the window holds, a row that delivered no belief
    included, so a caller can tell a store whose sessions are recorded from one
    with no record.
    """
    rows = await session.execute(
        select(SessionExposureRow.beliefs).where(
            SessionExposureRow.recorded_at >= _utc(cutoff), recorded_by_one_of(recorders)
        )
    )
    shown: set[str] = set()
    count = 0
    for (raw,) in rows:
        count += 1
        try:
            beliefs = json.loads(raw)
        except (TypeError, ValueError):
            continue
        for belief in beliefs if isinstance(beliefs, list) else ():
            particle_id = belief.get("particle_id") if isinstance(belief, dict) else None
            if isinstance(particle_id, str) and particle_id:
                shown.add(particle_id)
    return shown, count


# ---------------------------------------------------------------------------
# What a query or an MCP read served
# ---------------------------------------------------------------------------


class ServedBelief(BaseModel):
    """One belief a surface handed to a reader, in the order handed over."""

    particle_id: str = Field(max_length=64, description="The belief's full id.")
    shown_as: Literal["listed", "opened"] = Field(
        description="How it was shown: a hit a result listed, or one belief opened by id."
    )
    rank: int | None = Field(
        default=None,
        ge=0,
        description="Its position among the retrieved hits, from 0. None for an opened belief.",
    )
    effective_confidence: float | None = Field(
        default=None, description="The effective confidence the result showed, when it showed one."
    )
    contested_bases: list[Annotated[str, Field(max_length=64)]] = Field(
        default_factory=list,
        max_length=16,
        description="The contested bases the result showed; empty when none.",
    )


class ServedResult(BaseModel):
    """What one surface handed to a reader, as the surface reports it.

    The engine adds the receipt time, the writer and the ranking configuration.
    ``question`` and ``filters`` are kept only where the store's operator turned
    that on (``served_results.questions``); otherwise only the question's length
    is kept.
    """

    surface: str = Field(
        min_length=1,
        max_length=32,
        description="The surface that served: mcp:query, mcp:particle_show, cli:query, "
        "cli:particle-show.",
    )
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="The harness session the read was made in, when the harness supplies one.",
    )
    project_key: str = Field(default="", max_length=1024, description="The reader's project key.")
    observer_scope_applied: bool = Field(
        default=False, description="Whether the read ran through the reader's project observer."
    )
    beliefs: list[ServedBelief] = Field(default_factory=list)
    retrieved: int = Field(default=0, ge=0, description="How many hits the answer read.")
    refused: bool = Field(default=False, description="Whether the answer refused.")
    max_similarity: float | None = Field(
        default=None, description="The highest similarity the response reported."
    )
    result_chars: int = Field(
        default=0, ge=0, description="The size of the result handed over, in characters."
    )
    question: str | None = Field(default=None, max_length=20_000)
    filters: dict[str, object] = Field(default_factory=dict)


class StoredServedResult(BaseModel):
    """One served row as stored."""

    id: int
    served_at: datetime
    surface: str
    session_id: str | None
    project_key: str
    observer_scope_applied: bool
    beliefs: list[ServedBelief]
    retrieved: int
    refused: bool
    max_similarity: float | None
    result_chars: int
    question_chars: int | None
    ranking_digest: str | None
    question: str | None = None
    filters: dict[str, object] = Field(default_factory=dict)


class ServedResultRow(Base):
    """One query result or opened belief a surface handed to a reader. Append-only."""

    __tablename__ = "served_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    served_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    surface: Mapped[str] = mapped_column(String(32), nullable=False)
    session_id: Mapped[str | None] = mapped_column(String, nullable=True)
    project_key: Mapped[str] = mapped_column(String, nullable=False)
    observer_scope_applied: Mapped[bool] = mapped_column(Boolean, nullable=False)
    retrieved: Mapped[int] = mapped_column(Integer, nullable=False)
    refused: Mapped[bool] = mapped_column(Boolean, nullable=False)
    max_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    result_chars: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The question's length; the text is in ``served_questions`` when kept.
    question_chars: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ranking_digest: Mapped[str | None] = mapped_column(String, nullable=True)
    #: As on :class:`SessionExposureRow`.
    recorded_by: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (
        Index("ix_served_results_session", "session_id", "served_at"),
        Index("ix_served_results_time", "served_at"),
    )


class ServedBeliefRow(Base):
    """One belief of one served result. Append-only, written with its result."""

    __tablename__ = "served_beliefs"

    result_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    particle_id: Mapped[str] = mapped_column(String, nullable=False)
    #: The result's time, repeated here so the per-belief read needs no join.
    served_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    shown_as: Mapped[str] = mapped_column(String(8), nullable=False)
    rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    effective_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    contested_bases: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    __table_args__ = (Index("ix_served_beliefs_time_belief", "served_at", "particle_id"),)


class ServedQuestionRow(Base):
    """The question behind one served result, where the operator keeps questions.

    Its own table, so that removing question text never edits a served row.
    """

    __tablename__ = "served_questions"

    result_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    served_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    filters: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    __table_args__ = (Index("ix_served_questions_time", "served_at"),)


class RankingConfigRow(Base):
    """One distinct ranking configuration, stored once under its digest."""

    __tablename__ = "ranking_configs"

    digest: Mapped[str] = mapped_column(String, primary_key=True)
    settings: Mapped[str] = mapped_column(Text, nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


def _utc(value: datetime) -> datetime:
    """``value`` as an aware UTC instant.

    SQLite keeps a datetime's wall-clock fields and drops its offset, so every
    value written or compared is converted to UTC first, and a value read back
    with no offset is UTC.
    """
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


async def record_served_result(
    session: AsyncSession,
    served: ServedResult,
    *,
    served_at: datetime,
    recorded_by: str | None = None,
    kept_question: str | None = None,
    ranking_digest: str | None = None,
    ranking_settings: dict[str, object] | None = None,
) -> int:
    """Append one served result with its beliefs. Returns the row's id.

    The length of ``served.question`` is always stored. Its text is stored only
    as ``kept_question``, which the caller has already masked and cut, and the
    request's filters are stored with it. ``recorded_by`` is as for
    :func:`record_session_exposure`. A ranking configuration is stored the
    first time its digest is seen.

    Raises:
        ValueError: When the result names more than :data:`MAX_SERVED_BELIEFS`.
    """
    if len(served.beliefs) > MAX_SERVED_BELIEFS:
        raise ValueError(
            f"A served result names at most {MAX_SERVED_BELIEFS} beliefs; "
            f"this one names {len(served.beliefs)}."
        )
    served_at = _utc(served_at)
    if ranking_digest is not None and ranking_settings is not None:
        known = await session.get(RankingConfigRow, ranking_digest)
        if known is None:
            session.add(
                RankingConfigRow(
                    digest=ranking_digest,
                    settings=json.dumps(ranking_settings, sort_keys=True),
                    first_seen_at=served_at,
                )
            )
    row = ServedResultRow(
        served_at=served_at,
        surface=served.surface,
        session_id=served.session_id or None,
        project_key=(
            canonical_project_key(served.project_key) if served.project_key else served.project_key
        ),
        observer_scope_applied=served.observer_scope_applied,
        retrieved=served.retrieved,
        refused=served.refused,
        max_similarity=served.max_similarity,
        result_chars=served.result_chars,
        question_chars=len(served.question) if served.question is not None else None,
        ranking_digest=ranking_digest,
        recorded_by=IN_PROCESS_RECORDER if recorded_by is None else recorded_by,
    )
    session.add(row)
    await session.flush()
    session.add_all(
        ServedBeliefRow(
            result_id=row.id,
            position=position,
            particle_id=belief.particle_id.removeprefix("p-"),
            served_at=served_at,
            shown_as=belief.shown_as,
            rank=belief.rank,
            effective_confidence=belief.effective_confidence,
            contested_bases=json.dumps(belief.contested_bases),
        )
        for position, belief in enumerate(served.beliefs)
    )
    if kept_question:
        session.add(
            ServedQuestionRow(
                result_id=row.id,
                served_at=served_at,
                question=kept_question,
                filters=json.dumps(served.filters, sort_keys=True, default=str),
            )
        )
    await session.flush()
    return row.id


async def _stored(session: AsyncSession, rows: list[ServedResultRow]) -> list[StoredServedResult]:
    ids = [row.id for row in rows]
    beliefs: dict[int, list[ServedBelief]] = defaultdict(list)
    questions: dict[int, ServedQuestionRow] = {}
    # Chunked: a window can hold more rows than SQLite takes bound parameters.
    for start in range(0, len(ids), 500):
        chunk = ids[start : start + 500]
        belief_rows = await session.execute(
            select(ServedBeliefRow)
            .where(ServedBeliefRow.result_id.in_(chunk))
            .order_by(ServedBeliefRow.result_id, ServedBeliefRow.position)
        )
        for b in belief_rows.scalars():
            beliefs[b.result_id].append(
                ServedBelief(
                    particle_id=b.particle_id,
                    shown_as=b.shown_as,  # type: ignore[arg-type]
                    rank=b.rank,
                    effective_confidence=b.effective_confidence,
                    contested_bases=json.loads(b.contested_bases),
                )
            )
        question_rows = await session.execute(
            select(ServedQuestionRow).where(ServedQuestionRow.result_id.in_(chunk))
        )
        questions.update({q.result_id: q for q in question_rows.scalars()})
    out: list[StoredServedResult] = []
    for row in rows:
        kept = questions.get(row.id)
        out.append(
            StoredServedResult(
                id=row.id,
                served_at=_utc(row.served_at),
                surface=row.surface,
                session_id=row.session_id,
                project_key=row.project_key,
                observer_scope_applied=row.observer_scope_applied,
                beliefs=beliefs.get(row.id, []),
                retrieved=row.retrieved,
                refused=row.refused,
                max_similarity=row.max_similarity,
                result_chars=row.result_chars,
                question_chars=row.question_chars,
                ranking_digest=row.ranking_digest,
                question=kept.question if kept is not None else None,
                filters=json.loads(kept.filters) if kept is not None else {},
            )
        )
    return out


async def served_results_for(
    session: AsyncSession, session_id: str, *, recorders: Collection[str] | None = None
) -> list[StoredServedResult]:
    """Every served result recorded under ``session_id``, oldest first.

    With ``recorders``, only the rows an in-process writer recorded or one of
    those principals did. The session id is the surface's claim: an MCP server
    can carry a stale one.
    """
    query = select(ServedResultRow).where(ServedResultRow.session_id == session_id)
    if recorders is not None:
        query = query.where(
            ServedResultRow.recorded_by.in_([IN_PROCESS_RECORDER, *sorted(recorders)])
        )
    rows = await session.execute(query.order_by(ServedResultRow.served_at, ServedResultRow.id))
    return await _stored(session, list(rows.scalars()))


async def served_results_between(
    session: AsyncSession, start: datetime, end: datetime
) -> list[StoredServedResult]:
    """Every served result received from ``start`` up to, not including, ``end``, oldest first."""
    rows = await session.execute(
        select(ServedResultRow)
        .where(ServedResultRow.served_at >= _utc(start), ServedResultRow.served_at < _utc(end))
        .order_by(ServedResultRow.served_at, ServedResultRow.id)
    )
    return await _stored(session, list(rows.scalars()))


async def served_belief_ids_since(session: AsyncSession, cutoff: datetime) -> set[str]:
    """The beliefs a reader was served at or after ``cutoff``.

    A result from a replication surface is left out: a clone of the store hands
    over every belief and says nothing about which one anyone read. The read
    takes the window's results from the time index, keeps those from other
    surfaces, and looks up each kept result's beliefs by its key, so a clone in
    the window costs the skipping of its result rows and none of its beliefs.
    It parses no list.
    """
    return set((await session.execute(served_belief_ids_query(cutoff))).scalars())


def served_belief_ids_query(cutoff: datetime) -> Select[str]:
    """The statement :func:`served_belief_ids_since` runs, for its query-plan test."""
    kept = select(ServedResultRow.id).where(
        ServedResultRow.served_at >= _utc(cutoff),
        ServedResultRow.surface.not_in(sorted(REPLICATION_SURFACES)),
    )
    return select(ServedBeliefRow.particle_id).where(ServedBeliefRow.result_id.in_(kept)).distinct()


@dataclass(frozen=True)
class BeliefExposure:
    """How many distinct sessions were shown or served one belief, and when last."""

    sessions: int
    last_at: datetime


async def exposure_counts_since(
    session: AsyncSession,
    cutoff: datetime,
    *,
    recorders: Collection[str],
    particle_ids: Collection[str] | None = None,
) -> dict[str, BeliefExposure]:
    """Each belief's distinct exposing sessions at or after ``cutoff``.

    A session counts once per belief whether its start context named the belief,
    a query or MCP read served it, or both, and however
    many times. A served result recorded with no session counts once on its
    own. Session-start rows are read only from an in-process writer or one of
    ``recorders`` (:func:`recorded_by_one_of`); served rows are read as the
    reach rule reads them, so a replication surface's rows are left out.
    ``particle_ids``, when given, limits the answer to
    those beliefs; a belief with no exposure is absent.
    """
    cutoff = _utc(cutoff)
    wanted = None if particle_ids is None else set(particle_ids)
    readers: dict[str, set[tuple[str, str]]] = defaultdict(set)
    last: dict[str, datetime] = {}

    def note(pid: str, reader: tuple[str, str], at: datetime) -> None:
        if wanted is not None and pid not in wanted:
            return
        readers[pid].add(reader)
        at = _utc(at)
        if pid not in last or at > last[pid]:
            last[pid] = at

    rows = await session.execute(
        select(
            SessionExposureRow.session_id,
            SessionExposureRow.beliefs,
            SessionExposureRow.recorded_at,
        ).where(SessionExposureRow.recorded_at >= cutoff, recorded_by_one_of(recorders))
    )
    for session_id, raw, recorded_at in rows:
        try:
            beliefs = json.loads(raw)
        except (TypeError, ValueError):
            continue
        for belief in beliefs if isinstance(beliefs, list) else ():
            particle_id = belief.get("particle_id") if isinstance(belief, dict) else None
            if isinstance(particle_id, str) and particle_id:
                note(particle_id, ("session", session_id), recorded_at)

    served = await session.execute(
        select(
            ServedBeliefRow.particle_id,
            ServedBeliefRow.served_at,
            ServedResultRow.id,
            ServedResultRow.session_id,
        )
        .join(ServedResultRow, ServedResultRow.id == ServedBeliefRow.result_id)
        .where(
            ServedBeliefRow.served_at >= cutoff,
            ServedResultRow.surface.not_in(sorted(REPLICATION_SURFACES)),
        )
    )
    for particle_id, served_at, result_id, served_session in served:
        reader = ("session", served_session) if served_session else ("result", str(result_id))
        note(particle_id, reader, served_at)

    return {
        pid: BeliefExposure(sessions=len(found), last_at=last[pid])
        for pid, found in readers.items()
    }


async def count_served_questions(session: AsyncSession, before: datetime) -> int:
    """How many kept questions belong to results served before ``before``."""
    count = await session.execute(
        select(func.count())
        .select_from(ServedQuestionRow)
        .where(ServedQuestionRow.served_at < _utc(before))
    )
    return int(count.scalar_one())


async def purge_served_questions(session: AsyncSession, before: datetime) -> int:
    """Delete the question text of results served before ``before``.

    Returns how many questions were removed. The served rows and their beliefs
    are untouched. The caller records the event.
    """
    before = _utc(before)
    count = await session.execute(
        select(func.count())
        .select_from(ServedQuestionRow)
        .where(ServedQuestionRow.served_at < before)
    )
    removed = int(count.scalar_one())
    if removed:
        await session.execute(delete(ServedQuestionRow).where(ServedQuestionRow.served_at < before))
        await session.flush()
    return removed
