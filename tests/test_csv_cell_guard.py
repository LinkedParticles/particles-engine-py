# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""A labelling sheet's cells are inert in a spreadsheet, and every writer guards them.

A sheet carries claim text and source passages, which a source's author
chooses. A cell that opens with a formula character is read as a formula when
the owner opens the sheet to label it, so every row a module under
``particles/`` writes with the ``csv`` module passes through
``particles.render.escape.csv_row``.
"""

from __future__ import annotations

import ast
import csv
import io
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from particles.core.probe_verdict import owner_claim_key, owner_key
from particles.core.rung_ladder import QuestionKind
from particles.operations.owner_labels import read_sheet
from particles.render.escape import csv_cell, csv_cell_text, csv_row

_PACKAGE = Path(__file__).resolve().parent.parent / "particles"
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


@pytest.mark.parametrize(
    "text",
    ["=1+1", "+1", "-2", "@SUM(A1)", "\tx", "\rx", '=HYPERLINK("http://x")', "'=1", "''-1"],
)
def test_a_formula_cell_is_written_as_text(text: str) -> None:
    cell = csv_cell(text)
    assert not cell.startswith(_FORMULA_START)
    assert csv_cell_text(cell) == text


@pytest.mark.parametrize("text", ["", "plain", "'quoted' text", "a=b", "12", "it's", "'"])
def test_an_ordinary_cell_is_unchanged(text: str) -> None:
    assert csv_cell(text) == text
    assert csv_cell_text(text) == text


def test_a_non_string_cell_is_written_as_its_text() -> None:
    assert csv_row([1, -2, None, "x"]) == ["1", "'-2", "None", "x"]


@given(st.text())
def test_the_guard_round_trips_any_text(text: str) -> None:
    cell = csv_cell(text)
    assert not cell.startswith(_FORMULA_START)
    assert csv_cell_text(cell) == text


@given(st.text(alphabet=st.characters(exclude_characters="\x00"), min_size=1))
def test_a_cell_survives_the_csv_writer_and_reader(text: str) -> None:
    out = io.StringIO(newline="")
    csv.writer(out).writerow(csv_row([text, "label"]))
    (row,) = list(csv.reader(io.StringIO(out.getvalue(), newline="")))
    assert not row[0].startswith(_FORMULA_START)
    assert csv_cell_text(row[0]) == text


def _write(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(csv_row(header))
        for row in rows:
            writer.writerow(csv_row(row))
    return path


def test_a_label_on_a_guarded_claim_keys_the_stored_claim(tmp_path: Path) -> None:
    claim = "=cmd|' /C calc'!A0 ran at 14:02"
    sheet = _write(tmp_path / "s.csv", ["text", "label"], [[claim, "yes"]])
    assert "'=cmd" in sheet.read_text(encoding="utf-8")
    read = read_sheet(sheet, QuestionKind.EPISODE)
    assert read.labels == {owner_claim_key(QuestionKind.EPISODE, claim): "session_bound"}


def test_a_label_on_a_guarded_pair_keys_the_stored_pair(tmp_path: Path) -> None:
    a, b = "-v prints the version", "+x marks the file executable"
    sheet = _write(tmp_path / "s.csv", ["text_a", "text_b", "label"], [[a, b, "yes"]])
    read = read_sheet(sheet, QuestionKind.DUPLICATE)
    assert list(read.labels) == [owner_key(QuestionKind.DUPLICATE, a, b)]


def test_an_unguarded_sheet_still_reads(tmp_path: Path) -> None:
    """A sheet written before the guard, or resaved without it, keys the same claim."""
    claim = "-v prints the version"
    path = tmp_path / "s.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([["text", "label"], [claim, "yes"]])
    read = read_sheet(path, QuestionKind.EPISODE)
    assert list(read.labels) == [owner_claim_key(QuestionKind.EPISODE, claim)]


def _unguarded_rows(source: str) -> list[int]:
    """Lines where a ``writerow`` / ``writerows`` call does not take ``csv_row(…)``."""
    tree = ast.parse(source)
    if not any(
        isinstance(node, ast.Import | ast.ImportFrom)
        and "csv" in ([a.name for a in node.names] + [getattr(node, "module", None)])
        for node in ast.walk(tree)
    ):
        return []
    bad: list[int] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr == "writerows":
            bad.append(node.lineno)
        elif node.func.attr == "writerow":
            arg = node.args[0] if node.args else None
            guarded = (
                isinstance(arg, ast.Call)
                and isinstance(arg.func, ast.Name | ast.Attribute)
                and (arg.func.id if isinstance(arg.func, ast.Name) else arg.func.attr) == "csv_row"
            )
            if not guarded:
                bad.append(node.lineno)
    return bad


def test_every_sheet_row_is_written_through_the_guard() -> None:
    offenders = {
        str(path.relative_to(_PACKAGE.parent)): lines
        for path in sorted(_PACKAGE.rglob("*.py"))
        if (lines := _unguarded_rows(path.read_text(encoding="utf-8")))
    }
    assert not offenders, (
        "a csv row is written without particles.render.escape.csv_row "
        f"(writerows is refused; write each row through csv_row): {offenders}"
    )


def test_the_guard_flags_a_raw_row() -> None:
    raw = "import csv\ndef f(fh, row):\n    csv.writer(fh).writerow(row)\n"
    many = "import csv\ndef f(fh, rows):\n    csv.writer(fh).writerows(rows)\n"
    ok = "import csv\ndef f(fh, row):\n    csv.writer(fh).writerow(csv_row(row))\n"
    assert _unguarded_rows(raw) == [3]
    assert _unguarded_rows(many) == [3]
    assert _unguarded_rows(ok) == []
