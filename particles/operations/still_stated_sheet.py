# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The labelling sheet of the ``still_stated`` rung.

The rung records each shadow ``STATED`` in the probe ledger under the claim's
content hash and the snapshot's. This module turns those rows back into what
the owner labels: the claim, and the passage of the snapshot's text the rule
matched, whole, with the headings above it. Nothing but the two hashes was
stored, so the passage is read again from the snapshot's bytes with the same
rule; a row whose claim, snapshot or match can no longer be read is counted
and left off the sheet.

The sheet's ``text_a`` / ``text_b`` columns are the generic pair
:func:`particles.operations.owner_labels.read_sheet` reads, so the labelled
sheet is recorded with ``particles labels record --question stated``.

The sheet holds text from the store it reads: keep it out of a repository.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from particles.core.rung_ladder import RungStamp, StatedVerdict
from particles.core.still_stated import read_statement
from particles.corpus.deposit import load_blob
from particles.corpus.store import get_entry_by_content_hash
from particles.ingest.second_reading import snapshot_text
from particles.store.particle_store import get_contents_by_content_hashes
from particles.store.probe_verdict_store import rung_verdict_keys

__all__ = ["SHEET_COLUMNS", "StatedSheet", "StatedSheetRow", "draw_sheet", "headings_above"]

#: The sheet's columns. ``text_a`` is the claim and ``text_b`` the passage:
#: the question is directional.
SHEET_COLUMNS = ("text_a", "text_b", "headings", "source", "source_type", "label")

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


@dataclass(frozen=True)
class StatedSheetRow:
    """One shadow ``STATED`` as the owner reads it."""

    claim: str
    passage: str
    """The whole window the rule matched in."""
    headings: str
    """The Markdown headings above the match, outermost first."""
    source: str
    """The corpus entry the snapshot belongs to: its URI, else its id."""
    source_type: str

    def cells(self) -> list[str]:
        return [self.claim, self.passage, self.headings, self.source, self.source_type, ""]


@dataclass
class StatedSheet:
    """A drawn sheet and what it was drawn from."""

    rows: list[StatedSheetRow] = field(default_factory=list)
    pool: int = 0
    """Readable shadow ``STATED`` rows the draw was taken from."""
    unreadable: int = 0
    """Ledger rows whose claim, snapshot or match could not be read again."""
    by_source: Counter[str] = field(default_factory=Counter)
    """The pool's rows per corpus entry."""
    by_source_type: Counter[str] = field(default_factory=Counter)
    """The pool's rows per source type."""


def headings_above(text: str, offset: int) -> str:
    """The Markdown heading path at ``offset``: the last heading of each level above it."""
    path: dict[int, str] = {}
    for match in _HEADING.finditer(text):
        if match.start() >= offset:
            break
        level = len(match.group(1))
        path = {k: v for k, v in path.items() if k < level}
        path[level] = match.group(2)
    return " > ".join(path[level] for level in sorted(path))


async def draw_sheet(
    session: AsyncSession, stamp: RungStamp, size: int, *, seed: int | None = None
) -> StatedSheet:
    """A random sample of ``stamp``'s shadow ``STATED`` verdicts, each with its passage.

    Each (claim, snapshot) the rung found stated is one row of the population.
    ``seed`` makes the draw repeatable. Read-only. The ledger row holds the
    snapshot's content hash and no entry, so when two entries hold the same
    bytes the row names the first of them.
    """
    sheet = StatedSheet()
    keys = await rung_verdict_keys(session, stamp, StatedVerdict.STATED.value, shadow=True)
    claims = await get_contents_by_content_hashes(session, [a for a, _ in keys])
    texts: dict[str, tuple[str, str, str] | None] = {}
    pool: list[StatedSheetRow] = []
    for claim_hash, snapshot_hash in keys:
        if snapshot_hash not in texts:
            texts[snapshot_hash] = None
            entry = await get_entry_by_content_hash(session, snapshot_hash)
            if entry is not None:
                try:
                    content = load_blob(snapshot_hash)
                except (FileNotFoundError, ValueError):
                    content = None
                if content is not None:
                    texts[snapshot_hash] = (
                        snapshot_text(content, entry.source_type),
                        entry.uri_r or entry.entry_id,
                        entry.source_type or "",
                    )
        source = texts[snapshot_hash]
        claim = claims.get(claim_hash)
        match = read_statement(claim, source[0]).match if claim and source else None
        if claim is None or source is None or match is None:
            sheet.unreadable += 1
            continue
        text, name, source_type = source
        anchor = match.start + (match.end - match.start) // 2
        pool.append(
            StatedSheetRow(
                claim=claim,
                passage=text[match.start : match.end],
                headings=headings_above(text, anchor),
                source=name,
                source_type=source_type,
            )
        )
        sheet.by_source[name] += 1
        sheet.by_source_type[source_type] += 1
    sheet.pool = len(pool)
    random.Random(seed).shuffle(pool)
    sheet.rows = pool[:size]
    return sheet
