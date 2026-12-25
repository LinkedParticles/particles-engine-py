# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""Give a test session the capture time a real harvest gives it.

A harness session's claims are dated by the span from the session's start
(``content_published_at``) to the capture of the snapshot that holds them.
A test that deposits a session with a past start gets a capture
time of now, so every such session would span the whole history and no two
could be ordered. :func:`harvested_after_start` moves the capture to shortly
after the start, as a SessionEnd harvest would have recorded it.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from particles.corpus.store import SnapshotRow

#: How long after its start a test session is harvested, unless a test says otherwise.
SESSION_LENGTH = timedelta(hours=1)


async def harvested_after_start(
    session: Any, snapshot_id: str, *, after: timedelta = SESSION_LENGTH
) -> None:
    """Set the snapshot's ``captured_at`` to its content date plus ``after``.

    A snapshot with no content date is left alone. The caller commits.
    """
    row = await session.get(SnapshotRow, snapshot_id)
    if row is not None and row.content_published_at is not None:
        row.captured_at = row.content_published_at + after
