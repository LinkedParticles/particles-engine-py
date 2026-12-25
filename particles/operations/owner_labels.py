# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The owner's labels and the admission bars they are read on.

A rung, or a model verdict held at the write by a config switch, is admitted
when the owner's labels of a random sample of its verdicts meet its bar
(:class:`~particles.core.rung_ladder.Bar`). This module is the Engine half:

* :func:`read_sheet` reads a labelling sheet in its drawn order and stops at
  the first unlabelled row, since a bar's labels are a sample only when they
  are taken from the top without skipping;
* :func:`bar_lines` renders each standing as the report prints it: the bar's
  outcome, never a running precision.

Nothing here admits anything. An ``admit`` reading is the owner's prompt to
record the admission where the rung's docstring or config switch says.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from particles.core.ladders import (
    ALIAS_COLLISION,
    EXTERNAL_REF_CONFLICT,
    IDENTIFIER_CROSS,
    SESSION_ANCHOR,
    SHAPE,
    STILL_STATED,
    TOLD_CONTAINED,
    TOLD_ENVIRONMENT,
    TOLD_EXACT,
    VERBATIM_IDENTIFIER,
)
from particles.core.probe_verdict import (
    VerdictKey,
    is_claim_question,
    owner_claim_key,
    owner_key,
    owner_verdict,
)
from particles.core.rung_ladder import WRITE_BAR, Bar, BarOutcome, QuestionKind, read_bar
from particles.render.escape import csv_cell_text
from particles.store.probe_verdict_store import (
    OwnerStanding,
    ShadowStanding,
)

__all__ = [
    "SheetLabels",
    "bar_lines",
    "declared_bar",
    "read_sheet",
]

#: The column pairs a sheet may carry its two claims under, first match wins:
#: the generic pair, then the re-read and cross-source sheets' own names.
_TEXT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("text_a", "text_b"),
    ("survivor_text", "copy_text"),
)

#: The column a one-claim sheet carries its claim under (the episode question).
_CLAIM_COLUMN = "text"

#: Rungs that declare their bar, by name: the report reads a shadow rung on its
#: own bar when no label set names one.
_DECLARED_BARS: dict[str, Bar] = {
    rung.name: rung.bar
    for rung in (
        IDENTIFIER_CROSS,
        SESSION_ANCHOR,
        SHAPE,
        EXTERNAL_REF_CONFLICT,
        ALIAS_COLLISION,
        VERBATIM_IDENTIFIER,
        TOLD_EXACT,
        TOLD_CONTAINED,
        TOLD_ENVIRONMENT,
        STILL_STATED,
    )
    if rung.bar is not None
}


def declared_bar(rung_stamp: str) -> Bar:
    """The bar a rung is read on when no label set names one: its own, else ``write@1``.

    ``write@1`` is the stricter of the two, so a rung whose declaration this
    build does not know is never read on a looser bar than it may need.
    """
    name = rung_stamp.rpartition("@")[0] or rung_stamp
    return _DECLARED_BARS.get(name, WRITE_BAR)


@dataclass(frozen=True)
class SheetLabels:
    """The labels a sheet carries, in drawn order, up to its first gap."""

    labels: dict[VerdictKey, str]
    """Each pair's (or claim's) key and the owner's verdict, in sheet order."""
    rows_read: int
    """Rows of the stratum read, labelled or not."""
    stopped_at: int | None
    """The 1-based sheet row of the first unlabelled row of the stratum, or ``None``."""


def read_sheet(path: Path, question: QuestionKind, stratum: str | None = None) -> SheetLabels:
    """The owner's labels in a CSV labelling sheet, in order, up to the first gap.

    The sheet carries the two claims (``text_a`` / ``text_b``, or a re-read
    sheet's ``survivor_text`` / ``copy_text``) and a ``label`` column. A sheet
    for the per-claim episode question carries one claim, under ``text``.
    With
    ``stratum``, only rows whose ``stratum`` column matches are read. The read
    stops at the first row of the stratum with an empty label: a label below a
    gap was not taken from the top, and counts toward no bar. A
    one-claim sheet that holds more than one stratum is refused without
    ``stratum``, since each stratum is another stamp's sample.

    A pair or claim listed twice counts once; listed twice with different
    labels, it raises. Raises ``ValueError`` naming the row for a missing column or a
    label that is not a verdict of ``question``; nothing is read in that case.
    """
    # utf-8-sig: a sheet saved by a spreadsheet app may open with a byte-order mark.
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        columns: tuple[str, ...] | None
        if is_claim_question(question):
            columns = (_CLAIM_COLUMN,) if _CLAIM_COLUMN in fields else None
            wanted = f"a {_CLAIM_COLUMN} column"
        else:
            columns = next(((a, b) for a, b in _TEXT_COLUMNS if a in fields and b in fields), None)
            wanted = "one of " + ", ".join(f"{a}/{b}" for a, b in _TEXT_COLUMNS)
        if columns is None or "label" not in fields:
            raise ValueError(f"{path}: the sheet needs a label column and {wanted}")
        if stratum is not None and "stratum" not in fields:
            raise ValueError(f"{path}: --stratum needs a stratum column")
        rows = list(enumerate(reader, start=2))
        if stratum is None and is_claim_question(question) and "stratum" in fields:
            # A one-claim sheet holds one sample per stamp; read
            # whole, it would count one stamp's rows toward another's bar.
            strata = sorted({(row.get("stratum") or "").strip() for _, row in rows})
            if len(strata) > 1:
                raise ValueError(
                    f"{path}: the sheet holds {len(strata)} strata "
                    f"({', '.join(strata)}); name one with --stratum"
                )
        labels: dict[VerdictKey, str] = {}
        first_row: dict[VerdictKey, int] = {}
        rows_read = 0
        stopped_at: int | None = None
        # Row 1 is the header, so the first data row is row 2.
        for number, row in rows:
            if stratum is not None and (row.get("stratum") or "").strip() != stratum:
                continue
            rows_read += 1
            raw = (row.get("label") or "").strip()
            if not raw:
                stopped_at = number
                break
            try:
                verdict = owner_verdict(question, raw)
            except ValueError as exc:
                raise ValueError(f"{path} row {number}: {exc}") from None
            # A sheet writer guards a cell a spreadsheet would read as a formula;
            # the key is over the claim as stored.
            texts = [csv_cell_text(row.get(column) or "") for column in columns]
            if not all(texts):
                raise ValueError(f"{path} row {number}: a claim text is empty")
            key = (
                owner_claim_key(question, texts[0])
                if len(texts) == 1
                else owner_key(question, texts[0], texts[1])
            )
            if key in labels and labels[key] != verdict:
                raise ValueError(
                    f"{path} rows {first_row[key]} and {number}: one "
                    f"{'claim' if len(texts) == 1 else 'pair'} labelled "
                    f"{labels[key]} and {verdict}"
                )
            first_row.setdefault(key, number)
            labels[key] = verdict
    return SheetLabels(labels=labels, rows_read=rows_read, stopped_at=stopped_at)


def _stricter(recorded: Bar, declared: Bar) -> Bar:
    """The bar a rung's labels are read on: never looser than the bar it declares."""
    return declared if declared.floor > recorded.floor else recorded


def _state(outcome: BarOutcome, labelled: int) -> str:
    if outcome is BarOutcome.REJECT:
        return f"rejected at {labelled}"
    return outcome.value


def _tail(outcome: BarOutcome, to_admit: int | None) -> str:
    if outcome is BarOutcome.ADMIT:
        return "the owner may record the admission"
    if outcome is BarOutcome.REJECT:
        return "only the owner reopens it, on a fresh sample"
    if to_admit is None:
        return "the cap comes first, so it cannot admit"
    return f"{to_admit} more correct admit"


def _owner_part(bar: Bar, correct: int, labelled: int) -> str:
    reading = read_bar(bar, correct, labelled)
    return (
        f"{_state(reading.outcome, labelled)}, {correct:,} of {labelled:,} owner labels; "
        f"{_tail(reading.outcome, reading.to_admit)}"
    )


def bar_lines(shadows: Sequence[ShadowStanding], owners: Iterable[OwnerStanding]) -> list[str]:
    """The report's admission lines: each standing read on its bar.

    One line per shadow rung verdict, read on the owner's labels of the label
    set whose subject is the rung's stamp and whose audited verdict is the
    line's, on the stricter of the set's bar and the rung's own, with the
    probe's agreement after it; then one line per other label
    set (a held admission, or a rung that no longer runs in shadow). A raw
    precision is never the headline: it is the number optional stopping reads.
    """
    by_subject: dict[tuple[str, str], list[OwnerStanding]] = {}
    for owner in owners:
        key = (owner.label_set.subject, owner.label_set.audits)
        by_subject.setdefault(key, []).append(owner)
    lines: list[str] = []
    for shadow in shadows:
        agreement = shadow.agreement
        probe = (
            "No probe answer yet."
            if agreement is None
            else f"Probe agreement {agreement:.2f} over {shadow.probe_labelled:,}."
        )
        declared = declared_bar(shadow.rung)
        matched = by_subject.pop((shadow.rung, shadow.verdict), [])
        sets = [
            (_stricter(o.label_set.bar_value, declared), o.correct, o.labelled) for o in matched
        ] or [(declared, 0, 0)]
        for bar, correct, labelled in sets:
            lines.append(
                f"  shadow {shadow.rung} '{shadow.verdict}' ({bar.name}): "
                f"{_owner_part(bar, correct, labelled)}. {probe}"
            )
    for (subject, audits), standings in sorted(by_subject.items()):
        for owner in standings:
            bar = owner.label_set.bar_value
            lines.append(
                f"  labels {subject} '{audits}' ({bar.name}, {owner.question}): "
                f"{_owner_part(bar, owner.correct, owner.labelled)}."
            )
    return lines
