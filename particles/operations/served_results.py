# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Recording what a query or an MCP read served.

The surface that hands a query result or an opened belief to a reader reports
what it handed over. This module is the engine's half: it decides what of the
report the store keeps (``served_results`` config), stamps the ranking
configuration in force, and appends the row. The store functions it calls are
in :mod:`particles.store.session_exposure_store`.

Gather / decide / apply: :func:`kept_question` and
:func:`ranking_configuration` are pure over the config; :func:`record_served`
and :func:`purge_questions` do the writes and never commit.

Nothing here reads the rows back for a caller. Use credit does not read them
yet.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import ParticlesConfig, get_config
from particles.config_tuning import leaf_digest, tuning_leaves
from particles.corpus.redaction import redact_secrets
from particles.store.event_store import OperatorEventType, record_event
from particles.store.session_exposure_store import (
    ServedResult,
    purge_served_questions,
    record_served_result,
)

__all__ = [
    "MAX_FILTER_CHARS",
    "kept_filters",
    "kept_question",
    "purge_questions",
    "ranking_configuration",
    "record_served",
]

#: Config sections whose every setting bears on how a question's hits are
#: chosen and ordered: the rank weights, the relevance floor and ``top_k``
#: (``query``) and the encoder (``embeddings``).
_RANKING_SECTIONS = frozenset({"query", "embeddings"})

#: The rank-lift addends that live in other sections (``λ`` and ``ω``).
_RANKING_LEAF_NAMES = frozenset({"rank_lift"})


def ranking_configuration(cfg: ParticlesConfig) -> tuple[str, dict[str, Any]]:
    """The ranking settings in force and their digest.

    The settings are the matched leaves the tuning comparison already computes,
    narrowed to the ones that choose and order a question's hits.
    """
    settings = {
        path: value
        for path, value in tuning_leaves(cfg).items()
        if path.split(".", 1)[0] in _RANKING_SECTIONS
        or path.rsplit(".", 1)[-1] in _RANKING_LEAF_NAMES
    }
    return leaf_digest(settings), settings


#: The most characters of serialized request filters kept beside one question.
#: A real request's filters are a few hundred; this bounds what a caller can
#: make the store keep.
MAX_FILTER_CHARS = 4000


def _masked(value: object) -> object:
    """``value`` with every string in it passed through the secret mask."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {redact_secrets(str(key)): _masked(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_masked(item) for item in value]
    return value


def kept_filters(served: ServedResult) -> dict[str, object]:
    """The request filters the store keeps beside a kept question.

    Every string in them goes through the mask the question goes through, so
    no text reaches ``served_questions`` unmasked. Filters whose serialized
    form is over :data:`MAX_FILTER_CHARS` are not kept; a marker says so.
    """
    masked = {redact_secrets(key): _masked(item) for key, item in served.filters.items()}
    serialized = json.dumps(masked, sort_keys=True, default=str)
    return masked if len(serialized) <= MAX_FILTER_CHARS else {"omitted": "too large"}


def kept_question(served: ServedResult, cfg: ParticlesConfig) -> str | None:
    """The question text the store keeps for ``served``, or ``None``.

    Kept only under ``served_results.questions: text``: credentials masked by
    the mask the harvest applies, then cut at ``max_question_chars``. The mask
    does not remove names of people or clients.
    """
    settings = cfg.served_results
    if settings.questions != "text" or not served.question:
        return None
    return redact_secrets(served.question)[: settings.max_question_chars]


async def record_served(
    session: AsyncSession, served: ServedResult, *, recorded_by: str | None = None
) -> int | None:
    """Append one served result, as the engine's config allows (§5).

    Returns the new row's id, or ``None`` when ``served_results.enabled`` is
    off and nothing was written. The receipt time is the engine's own. Does not
    commit.

    Raises:
        ValueError: When the result names more beliefs than one query retrieves.
    """
    cfg = get_config()
    if not cfg.served_results.enabled:
        return None
    digest, settings = ranking_configuration(cfg)
    question = kept_question(served, cfg)
    if question is not None:
        served = served.model_copy(update={"filters": kept_filters(served)})
    return await record_served_result(
        session,
        served,
        served_at=datetime.now(UTC),
        recorded_by=recorded_by,
        kept_question=question,
        ranking_digest=digest,
        ranking_settings=settings,
    )


async def purge_questions(session: AsyncSession, *, before: datetime, actor: str) -> int:
    """Remove the question text of results served before ``before``.

    The operator's hard delete: the served rows and their beliefs stay whole,
    and one ``SERVED_QUESTIONS_PURGED`` event records the date and the count.
    Returns the count. Does not commit.
    """
    removed = await purge_served_questions(session, before)
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.SERVED_QUESTIONS_PURGED,
        payload={"before": before.isoformat(), "removed": removed},
    )
    return removed
