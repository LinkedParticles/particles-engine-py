# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The told question on the extraction write path.

A session transcript's candidate claim may only repeat what the session was
told. This module is the Engine shell around the pure rules in
:mod:`particles.core.told` and the ladder in :mod:`particles.core.ladders`:

* :func:`gather_told`, before the writer lock: the told sentences of one
  session, by teller, in precedence order. The store's own output (the
  beliefs its session start showed, the beliefs a read served), the documents
  its context manifest names, resolved to their snapshots by hash and then by
  path, its environment item, and the harness notices in its user turns;
* :func:`read_candidate`: the told ladder over a candidate's likely pairs, the
  first pair a rung reads as ``TOLD`` being the one attributed;
* :func:`record_readings`, under the writer lock: the shadow verdicts in the
  probe ledger and the told-verdict table, and the run tally;
* :func:`told_notes`: the quality notes, one per teller class.

The write itself (the properties, the skipped fold and the link to a verbatim
twin) stays in :mod:`particles.ingest.pipeline`, where each route is written.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.duplicate_key import normalize_content
from particles.core.ladders import told_ladder
from particles.core.observer_scope import EntryScope, classify_entry, project_keys
from particles.core.probe_verdict import owner_key
from particles.core.rung_ladder import (
    Ladder,
    QuestionKind,
    RungStamp,
    Settled,
    ToldVerdict,
    settle,
)
from particles.core.schema import CorpusEntry, Snapshot
from particles.core.scoring.source_key import co_evidential_source_key
from particles.core.told import (
    PRECEDENCE,
    TellerClass,
    ToldInput,
    ToldSentence,
    content_tokens,
    harness_notices,
    identifiers,
    split_sentences,
)
from particles.corpus.deposit import load_blob
from particles.corpus.harvest_marks import HARVEST_DEPOSITORS
from particles.corpus.store import CorpusEntryRow, SnapshotRow
from particles.ingest.ladder_shell import report_settled
from particles.store.particle_store import get_particles_by_ids
from particles.store.probe_verdict_store import record_rung_verdicts
from particles.store.session_exposure_store import served_results_for, session_exposures_for
from particles.store.told_store import (
    ToldVerdictRecord,
    newest_context_manifest,
    record_told_verdicts,
)

__all__ = [
    "ToldContext",
    "ToldReading",
    "gather_told",
    "read_candidate",
    "record_readings",
    "told_notes",
]

log = logging.getLogger(__name__)

#: The tag a harvested transcript carries naming its session.
_SESSION_TAG = "session:"


@dataclass
class ToldContext:
    """What one session was told, indexed for the candidates of one pass."""

    sentences: list[ToldSentence]
    environment_paths: tuple[str, ...]
    ladder: Ladder[ToldInput, ToldVerdict]
    containment: float
    #: Resolution and gather counts, e.g. ``document:hash``, ``document:path``,
    #: ``document:unresolved``, ``store``, ``harness``, ``capped``.
    counts: Counter[str] = field(default_factory=Counter)
    _exact: dict[str, int] = field(default_factory=dict)
    _by_token: dict[str, list[int]] = field(default_factory=dict)
    _environment: int | None = None

    def index(self) -> None:
        """Build the lookups :func:`read_candidate` uses."""
        by_token: defaultdict[str, list[int]] = defaultdict(list)
        for n, sentence in enumerate(self.sentences):
            if sentence.teller_class is TellerClass.ENVIRONMENT:
                self._environment = n
                continue
            self._exact.setdefault(normalize_content(sentence.text), n)
            for token in content_tokens(sentence.text):
                by_token[token].append(n)
        self._by_token = dict(by_token)

    def pairs_for(self, candidate: str) -> list[int]:
        """The told sentences worth asking about ``candidate``, in precedence order.

        The exact twin, every sentence holding enough of its content tokens to
        meet the containment floor, and the environment item when the
        candidate names an identifier. Nothing else can be read as ``TOLD``.
        """
        picked: set[int] = set()
        exact = self._exact.get(normalize_content(candidate))
        if exact is not None:
            picked.add(exact)
        tokens = content_tokens(candidate)
        if tokens:
            need = math.ceil(self.containment * len(tokens))
            shared: Counter[int] = Counter()
            for token in tokens:
                shared.update(self._by_token.get(token, ()))
            picked.update(n for n, count in shared.items() if count >= need)
        if self._environment is not None and identifiers(candidate):
            picked.add(self._environment)
        rank = {cls: i for i, cls in enumerate(PRECEDENCE)}
        return sorted(picked, key=lambda n: (rank[self.sentences[n].teller_class], n))


@dataclass(frozen=True)
class ToldReading:
    """The told ladder's reading of one candidate against its attributed sentence."""

    candidate: str
    sentence: ToldSentence
    settled: Settled[ToldVerdict]

    @property
    def admitted(self) -> bool:
        """Whether an admitted rung read the pair ``TOLD``: the claim is marked."""
        return self.settled.verdict is ToldVerdict.TOLD and self.settled.decided_by is not None

    @property
    def rule(self) -> str:
        """The deciding rung's stamp, as ``extraction:told_rule`` records it."""
        return str(self.settled.decided_by) if self.settled.decided_by else ""


def _session_id(entry: CorpusEntry) -> str | None:
    for tag in entry.tags:
        if tag.startswith(_SESSION_TAG) and len(tag) > len(_SESSION_TAG):
            return tag[len(_SESSION_TAG) :]
    return None


def _recorders() -> frozenset[str]:
    # The principals whose exposure and manifest rows count: the harvesters
    # and the operator, as ``operations.utility_exposure.exposure_recorders``
    # reads them (repeated here: ingest may not import that module).
    return HARVEST_DEPOSITORS | {get_config().curation.operator_identity}


async def _store_sentences(
    session: AsyncSession, session_id: str, recorders: frozenset[str]
) -> list[ToldSentence]:
    """The beliefs the store showed this session: its starts and its reads."""
    shown: dict[str, str] = {}
    for exposure in await session_exposures_for(session, session_id, recorders=recorders):
        for belief in exposure.beliefs:
            # A line named as no longer held told the session the opposite.
            if belief.shown_as == "retired":
                continue
            shown.setdefault(belief.particle_id, "exposure")
    for served in await served_results_for(session, session_id, recorders=recorders):
        for served_belief in served.beliefs:
            shown.setdefault(served_belief.particle_id, "served")
    if not shown:
        return []
    found = await get_particles_by_ids(session, list(shown))
    return [
        ToldSentence(
            text=particle.content,
            teller_class=TellerClass.STORE,
            told_by=co_evidential_source_key(particle),
            label=shown[pid],
        )
        for pid, particle in found.items()
    ]


def _in_view(tags_json: str | None, projects: frozenset[str]) -> bool:
    """Whether an entry with these tags is in view for a session in ``projects``.

    A global or reference entry is in view for every session, a keyed one for a
    session in one of its projects, and an unattributed one for none, as the
    read path decides. A loaded file is resolved only to an entry the
    session's project may read, so one project's text never reaches another's
    told ledger (security review of PR 1776, S2).
    """
    tags = json.loads(tags_json or "[]")
    scope = classify_entry(tags, get_config().observer_scope.harness_tags)
    if scope.everywhere:
        return True
    return scope is EntryScope.KEYED and bool(project_keys(tags) & projects)


async def _resolve_document(
    session: AsyncSession,
    path: str | None,
    sha256: str | None,
    started_at: datetime | None,
    projects: frozenset[str] = frozenset(),
) -> tuple[str, SnapshotRow] | tuple[str, None]:
    """The snapshot a loaded file names: by hash, then by path.

    Only an entry in view for the session's ``projects`` resolves (:func:`_in_view`).
    """
    uri = Path(path).as_uri() if path and Path(path).is_absolute() else None
    if sha256:
        rows = [
            (row, entry_uri)
            for row, entry_uri, tags_json in (
                await session.execute(
                    select(SnapshotRow, CorpusEntryRow.uri_r, CorpusEntryRow.tags_json)
                    .join(CorpusEntryRow, CorpusEntryRow.entry_id == SnapshotRow.entry_id)
                    .where(SnapshotRow.content_hash == sha256)
                    .order_by(SnapshotRow.captured_at)
                )
            ).all()
            if _in_view(tags_json, projects)
        ]
        if rows:
            # The same path first: a worktree's file and its main checkout's
            # copy share a hash, and either is the same text.
            same = [row for row, entry_uri in rows if uri is not None and entry_uri == uri]
            return "hash", (same or [rows[0][0]])[0]
    if uri is None:
        return "unresolved", None
    query = (
        select(SnapshotRow, CorpusEntryRow.tags_json)
        .join(CorpusEntryRow, CorpusEntryRow.entry_id == SnapshotRow.entry_id)
        .where(CorpusEntryRow.uri_r == uri)
    )
    if started_at is not None:
        query = query.where(SnapshotRow.captured_at <= started_at)
    for row, tags_json in (
        await session.execute(query.order_by(SnapshotRow.captured_at.desc()))
    ).all():
        if _in_view(tags_json, projects):
            return "path", row
        break
    return "unresolved", None


def _text(content_hash: str) -> str | None:
    try:
        return load_blob(content_hash).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None


async def gather_told(
    session: AsyncSession,
    entry: CorpusEntry,
    snapshot: Snapshot,
    transcript: bytes | str | None,
) -> ToldContext | None:
    """What the session whose transcript ``entry`` holds was told, or ``None``.

    ``None`` when the told question is off, the entry is no session transcript,
    or the session was told nothing the store can read. Reads only: run it
    before the writer lock.
    """
    cfg = get_config().extraction.told
    session_types = get_config().extraction.session_state_source_types
    if not cfg.enabled or str(entry.source_type) not in session_types:
        return None
    session_id = _session_id(entry)
    if session_id is None:
        return None
    recorders = _recorders()
    ctx = ToldContext(
        sentences=[],
        environment_paths=(),
        ladder=told_ladder(cfg.containment, frozenset(cfg.admitted)),
        containment=cfg.containment,
    )
    by_class: dict[TellerClass, list[ToldSentence]] = defaultdict(list)
    by_class[TellerClass.STORE] = await _store_sentences(session, session_id, recorders)
    ctx.counts["store"] = len(by_class[TellerClass.STORE])

    manifest = await newest_context_manifest(session, session_id, recorders=recorders)
    started_at = snapshot.content_published_at
    for item in manifest.items if manifest is not None else []:
        if item.teller_class == "environment":
            ctx.environment_paths = tuple(dict.fromkeys(ctx.environment_paths + tuple(item.paths)))
            continue
        tier, resolved = await _resolve_document(
            session, item.path, item.sha256, started_at, project_keys(entry.tags)
        )
        ctx.counts[f"document:{tier}"] += 1
        if resolved is None:
            continue
        text = _text(resolved.content_hash)
        if text is None:
            ctx.counts["document:unreadable"] += 1
            continue
        by_class[TellerClass.DOCUMENT].extend(
            ToldSentence(
                text=s,
                teller_class=TellerClass.DOCUMENT,
                told_by=resolved.entry_id,
                label=item.label,
            )
            for s in split_sentences(text)
        )
    if ctx.environment_paths:
        by_class[TellerClass.ENVIRONMENT].append(
            ToldSentence(
                text=" ".join(ctx.environment_paths),
                teller_class=TellerClass.ENVIRONMENT,
                told_by="harness:environment",
                label="environment",
            )
        )

    if isinstance(transcript, bytes):
        transcript = transcript.decode("utf-8", errors="replace")
    for notice in harness_notices(transcript or ""):
        by_class[TellerClass.HARNESS].extend(
            ToldSentence(
                text=s,
                teller_class=TellerClass.HARNESS,
                told_by="harness:harness_notice",
                label="harness_notice",
            )
            for s in split_sentences(notice)
        )
    ctx.counts["harness"] = len(by_class[TellerClass.HARNESS])

    for cls in PRECEDENCE:
        ctx.sentences.extend(by_class[cls])
    if len(ctx.sentences) > cfg.max_sentences:
        ctx.counts["capped"] = len(ctx.sentences) - cfg.max_sentences
        ctx.sentences = ctx.sentences[: cfg.max_sentences]
    if not ctx.sentences:
        return None
    ctx.index()
    return ctx


def read_candidate(ctx: ToldContext, candidate: str) -> ToldReading | None:
    """The told ladder's reading of ``candidate``, or ``None`` when no rung reads it told.

    The pairs are asked in precedence order. The first pair an admitted rung
    reads ``TOLD`` is the one attributed; with none, the first a shadow rung
    reads ``TOLD`` is recorded. A shadow-only pair never hides an admitted one
    further down the order.
    """
    first_shadow: ToldReading | None = None
    for n in ctx.pairs_for(candidate):
        sentence = ctx.sentences[n]
        item = ToldInput(
            candidate=candidate,
            sentence=sentence,
            environment_paths=ctx.environment_paths,
            containment=ctx.containment,
        )
        settled = settle(ctx.ladder, item)
        reading = ToldReading(candidate=candidate, sentence=sentence, settled=settled)
        if reading.admitted:
            return reading
        said = [v for _, v in settled.trail + settled.shadow]
        if first_shadow is None and ToldVerdict.TOLD in said:
            first_shadow = reading
    return first_shadow


async def record_readings(
    session: AsyncSession, snapshot_id: str, readings: Sequence[ToldReading]
) -> int:
    """Record a pass's told readings under the writer lock; returns the rows written.

    Every non-abstaining rung's verdict goes to the told-verdict table with
    both texts (the owner's sheet is drawn from it); a shadow rung's also goes
    to the probe ledger under the directional owner key, where the bar reads
    it. Each reading is counted on the run tally. Flushes only.
    """
    records: list[ToldVerdictRecord] = []
    shadow_rows: dict[RungStamp, dict[tuple[str, str], str]] = defaultdict(dict)
    for reading in readings:
        report_settled(QuestionKind.TOLD, reading.settled)
        key = owner_key(QuestionKind.TOLD, reading.candidate, reading.sentence.text)
        for in_shadow, ran in ((False, reading.settled.trail), (True, reading.settled.shadow)):
            for stamp, verdict in ran:
                if verdict is ToldVerdict.ABSTAIN:
                    continue
                if in_shadow:
                    shadow_rows[stamp][key] = verdict.value
                records.append(
                    ToldVerdictRecord(
                        snapshot_id=snapshot_id,
                        rung=str(stamp),
                        verdict=verdict.value,
                        shadow=in_shadow,
                        teller_class=reading.sentence.teller_class.value,
                        teller_label=reading.sentence.label,
                        told_by=reading.sentence.told_by,
                        candidate_text=reading.candidate,
                        told_text=reading.sentence.text,
                    )
                )
    written = await record_told_verdicts(session, records)
    for stamp, decided in shadow_rows.items():
        written += await record_rung_verdicts(session, stamp, decided, shadow=True)
    return written


#: The quality note each teller class discloses its marked claims under.
_NOTE_CODES: dict[TellerClass, str] = {
    TellerClass.STORE: "TOLD_BY_STORE",
    TellerClass.DOCUMENT: "TOLD_BY_DOCUMENT",
    TellerClass.ENVIRONMENT: "TOLD_BY_HARNESS",
    TellerClass.HARNESS: "TOLD_BY_HARNESS",
}


def told_notes(
    marked: Sequence[ToldReading],
    linked: int,
    shadow: int,
    counts: Mapping[str, int] | None = None,
) -> list[str]:
    """The pass's told disclosures: one note per teller class, the shadow count, the gather.

    ``counts`` is the gather's tally (:attr:`ToldContext.counts`): how many
    loaded files resolved by hash, by path and not at all, how many store
    beliefs and harness sentences were read, and how many sentences the cap
    dropped. It is what the shadow run reports the resolve rate from.
    """
    notes: list[str] = []
    by_code: Counter[str] = Counter(_NOTE_CODES[r.sentence.teller_class] for r in marked)
    for code, count in sorted(by_code.items()):
        notes.append(
            f"{code}: {count} candidate(s) add nothing to what the session was told; "
            "marked told and keyed by the teller, not folded into a twin"
        )
    if linked:
        notes.append(f"TOLD_LINKED: {linked} told claim(s) linked to a verbatim twin")
    if shadow:
        notes.append(
            f"TOLD_SHADOW: {shadow} candidate(s) a shadow told rung reads as told; "
            "recorded for the owner's labels, nothing changed"
        )
    if counts:
        parts = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()) if v)
        if parts:
            notes.append(f"TOLD_CONTEXT: {parts}")
    return notes
