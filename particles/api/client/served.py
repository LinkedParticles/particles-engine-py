# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The surface's half of the served-results record.

A surface that hands a query result or an opened belief to a reader reports
what it handed over, after its own cut, through the client backend. The report
never changes what the reader gets: building it and writing it are both
fail-open, the write is bounded by a short deadline, and a report that cannot
be built, is refused, or cannot take the writer lock in time is logged and
dropped. A missing row means the exposure is unknown, never that nothing was
shown.

The MCP tools hand their result back first and write afterwards
(:func:`report_later`). The CLI writes before it exits (:func:`report`). Each
passes a function that builds the report, so that a failure while building it
is contained here too.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from particles.store.session_exposure_store import ServedResult

__all__ = ["WRITE_DEADLINE_SECONDS", "drain", "record_served", "report", "report_later"]

log = logging.getLogger(__name__)

#: How long one served-result write may take before it is abandoned. A write
#: blocked on the store's writer lock gives up here, so a long extraction never
#: holds a reader's result or a CLI's exit.
WRITE_DEADLINE_SECONDS = 2.0

#: Writes the MCP tools started and have not finished. The loop keeps only a
#: weak reference to a task, so they are held here until done.
_pending: set[asyncio.Task[None]] = set()

#: Whether a dropped report has been logged at WARNING in this process. Later
#: ones are DEBUG: an engine that refuses the write refuses every one.
_warned = False


def _dropped(exc: BaseException) -> None:
    global _warned
    level = logging.DEBUG if _warned else logging.WARNING
    _warned = True
    log.log(
        level,
        "served-result write failed (%s: %s); what this read served is not recorded",
        type(exc).__name__,
        exc,
    )


async def record_served(store: str, served: ServedResult) -> None:
    """Record one served result, bounded and fail-open."""
    from particles.api.client import get_backend

    try:
        await asyncio.wait_for(
            get_backend().record_served_result(store, served), WRITE_DEADLINE_SECONDS
        )
    except Exception as exc:  # noqa: BLE001 — fail-open: exposure unknown, result delivered
        _dropped(exc)


def _built(build: Callable[[], ServedResult | None]) -> ServedResult | None:
    try:
        return build()
    except Exception as exc:  # noqa: BLE001 — fail-open: the reader's result is untouched
        _dropped(exc)
        return None


async def report(store: str, build: Callable[[], ServedResult | None]) -> None:
    """Build one report and record it before returning (the CLI's form).

    ``build`` returns ``None`` when the read served nothing worth a row.
    """
    served = _built(build)
    if served is not None:
        await record_served(store, served)


def report_later(store: str, build: Callable[[], ServedResult | None]) -> None:
    """Build one report and start its write, returning at once (the MCP tools' form)."""
    served = _built(build)
    if served is None:
        return
    try:
        task = asyncio.get_running_loop().create_task(record_served(store, served))
    except RuntimeError as exc:  # no running loop to write on
        _dropped(exc)
        return
    _pending.add(task)
    task.add_done_callback(_pending.discard)


async def drain() -> None:
    """Wait for every write started by :func:`report_later` (the test seam)."""
    while _pending:
        await asyncio.gather(*list(_pending), return_exceptions=True)
