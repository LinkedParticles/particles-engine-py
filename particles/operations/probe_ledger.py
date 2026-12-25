# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Consult and extend the probe-verdict ledger from a probing pass.

The two pairwise probing passes, the contradiction census
(:mod:`particles.operations.lint.contradictions`) and the update sweep
(:func:`particles.operations.reconcile.reconcile_updates`), share three steps
around their LLM calls: read what is already answered, record what was just
answered, and name the model that answered. This module is those three steps
over :mod:`particles.store.probe_verdict_store`; the decision of what a
remembered answer means stays with each pass.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator, Mapping
from contextvars import ContextVar

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.probe_verdict import ProbeKind, VerdictKey
from particles.core.rung_ladder import RungStamp
from particles.db import write_transaction
from particles.store.probe_verdict_store import (
    RecordedReading,
    all_verdicts,
    lookup_readings,
    lookup_verdicts,
    record_rung_verdicts,
    record_verdicts,
)

__all__ = [
    "RecordedReading",
    "model_label",
    "recall",
    "recall_all",
    "recall_readings",
    "recording_suspended",
    "remember",
    "remember_rungs",
]

#: False inside :func:`recording_suspended`: the ledger is read, never written.
_RECORDING: ContextVar[bool] = ContextVar("particles_probe_ledger_recording", default=True)


@contextlib.contextmanager
def recording_suspended() -> Iterator[None]:
    """Read the ledger but record nothing, and take no writer lock, inside the block.

    For a caller that may not write the store: the HTTP engine opens it for a
    request that carries no write credential, so a semantic report served to
    such a request (``POST /lint``, ``GET /curation``) stays a read (security
    review 2026-10-25-2, R5). Remembered verdicts are still consulted; fresh
    ones are simply not kept.
    """
    token = _RECORDING.set(False)
    try:
        yield
    finally:
        _RECORDING.reset(token)


def model_label(purpose: str) -> str:
    """``provider/model`` for the LLM purpose a probe runs on, as recorded on a verdict."""
    selection = get_config().llm.for_purpose(purpose)
    return f"{selection.provider}/{selection.model}"


async def recall(
    session: AsyncSession, kind: ProbeKind, prompt_hash: str, keys: Iterable[VerdictKey]
) -> dict[VerdictKey, bool]:
    """The verdicts already recorded for ``keys`` under ``prompt_hash``."""
    return await lookup_verdicts(session, kind, prompt_hash, keys)


async def recall_all(
    session: AsyncSession, kind: ProbeKind, prompt_hash: str
) -> dict[VerdictKey, bool]:
    """Every verdict recorded under ``prompt_hash``: :func:`recall` without the key list."""
    return await all_verdicts(session, kind, prompt_hash)


async def recall_readings(
    session: AsyncSession, kind: ProbeKind, prompt_hash: str, keys: Iterable[VerdictKey]
) -> dict[VerdictKey, RecordedReading]:
    """:func:`recall` with each verdict's recorded reason, model and time."""
    return await lookup_readings(session, kind, prompt_hash, keys)


async def remember(
    session: AsyncSession,
    kind: ProbeKind,
    prompt_hash: str,
    verdicts: Mapping[VerdictKey, bool],
    *,
    purpose: str,
    rung: RungStamp | None = None,
    temperature: str | None = None,
    answers: Mapping[VerdictKey, str] | None = None,
) -> int:
    """Record fresh verdicts and commit them under the writer lock.

    ``rung`` stamps the rows with the ladder rung that asked.
    ``temperature`` is what the answering calls sent, as the caller's
    :func:`particles.llm.observe_sampling` block saw it.
    ``answers`` is each verdict's reason, kept in the row.

    Committed at once, so a pass that stops part-way (the breaker opened, the
    process died) keeps what it paid for. Anything the session holds
    uncommitted is committed with it, as with every ``write_transaction``.
    Writes nothing inside :func:`recording_suspended`.
    """
    if not verdicts or not _RECORDING.get():
        return 0
    async with write_transaction(session):
        return await record_verdicts(
            session,
            kind,
            prompt_hash,
            verdicts,
            model=model_label(purpose),
            rung=rung,
            temperature=temperature,
            answers=answers,
        )


async def remember_rungs(
    session: AsyncSession,
    verdicts: Mapping[RungStamp, Mapping[VerdictKey, str]],
    *,
    shadow: frozenset[RungStamp] = frozenset(),
) -> int:
    """Record deterministic rungs' decisions, committed under the writer lock.

    ``verdicts`` maps each rung to the inputs it decided and its verdict on
    each; a rung in ``shadow`` is recorded with the shadow flag. The census
    passes only its shadow rungs' decisions: an admitted rung's
    load is on the run tally and no reader wants a row per pair it decided.
    Returns the rows written.
    """
    if not any(verdicts.values()) or not _RECORDING.get():
        return 0
    written = 0
    async with write_transaction(session):
        for stamp, decided in verdicts.items():
            written += await record_rung_verdicts(session, stamp, decided, shadow=stamp in shadow)
    return written
