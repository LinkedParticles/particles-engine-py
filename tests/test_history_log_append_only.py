# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The history log is append-only (acceptance 2).

A static scan of every module under ``particles/`` fails on any update or
delete of a ``history_log`` row outside one allowlisted site:
``redact_subject_names``, the name redaction of an orphan purge, called only
by ``operations/corpus_delete.purge_orphan_subjects``, which ``corpus delete``
and ``corpus prune-orphans`` both run (D1).

A "write" is any of:

- a string literal that updates, deletes from, or replaces into
  ``history_log``;
- ``update(HistoryLogRow)`` or ``delete(HistoryLogRow)``;
- an assignment to an attribute named ``value_json`` (a column only this table
  has), or ``session.delete`` of a name containing ``history``.

An assignment to another column of a loaded ``HistoryLogRow`` (``row.kind =
…``) is not seen either: those names are shared with other tables, and the
scan cannot tell whose row an attribute belongs to.

As with the provenance scan (``tests/test_provenance_append_only.py``), raw
SQL assembled at run time, dynamic attribute names and code outside
``particles/`` are not seen.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests import _source_tree

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "particles"

ALLOWLIST = {("store/history_log.py", "redact_subject_names")}

_RAW = re.compile(
    r"\b(UPDATE|DELETE\s+FROM|REPLACE\s+INTO|INSERT\s+OR\s+REPLACE\s+INTO)\s+history_log\b",
    re.I,
)


class _WriteFinder(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scope: list[str] = []
        self.writes: list[tuple[str, int]] = []

    def _record(self, node: ast.AST) -> None:
        self.writes.append((".".join(self.scope) or "<module>", getattr(node, "lineno", 0)))

    def _scoped(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_ClassDef = _scoped
    visit_FunctionDef = _scoped
    visit_AsyncFunctionDef = _scoped

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and _RAW.search(node.value):
            self._record(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if (
            name in {"update", "delete"}
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "HistoryLogRow"
        ):
            self._record(node)
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "delete"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and "history" in node.args[0].id.lower()
        ):
            self._record(node)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Attribute) and target.attr == "value_json":
                self._record(target)
        self.generic_visit(node)


def _writes_in(source: str) -> list[tuple[str, int]]:
    finder = _WriteFinder()
    finder.visit(_source_tree.parse(source))
    return finder.writes


def _package_writes() -> list[tuple[str, str, int]]:
    out = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT).as_posix()
        for qualname, lineno in _writes_in(path.read_text(encoding="utf-8")):
            out.append((rel, qualname, lineno))
    return out


def test_history_log_written_only_by_its_triggers_and_the_redaction() -> None:
    offenders = [
        f"particles/{rel}:{lineno} in {qualname}"
        for rel, qualname, lineno in _package_writes()
        if (rel, qualname) not in ALLOWLIST
    ]
    assert not offenders, (
        "history_log is append-only: only the hard delete's name "
        "redaction may change a row. Offending writes: " + ", ".join(offenders)
    )


def test_allowlist_is_not_stale() -> None:
    present = {(rel, qualname) for rel, qualname, _ in _package_writes()}
    assert present >= ALLOWLIST


def test_redaction_is_called_only_by_the_orphan_purge() -> None:
    # Both operator purges (corpus delete, corpus prune-orphans) remove
    # Subjects through purge_orphan_subjects, so a purge cannot skip the
    # redaction (security review of the history log, S1).
    callers = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT).as_posix()
        if rel == "store/history_log.py":
            continue
        tree = _source_tree.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    func = node.func
                    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                    if name == "redact_subject_names":
                        callers.append((rel, fn.name))
    assert callers == [("operations/corpus_delete.py", "purge_orphan_subjects")]


def test_scan_is_not_vacuous() -> None:
    source = """
def a(session):
    session.execute(text("UPDATE history_log SET kind = 'x'"))

def b(session):
    session.execute(text("delete from history_log where seq = 1"))

def c(session):
    session.execute(update(HistoryLogRow).values(kind="x"))

def d(session):
    session.execute(sa.delete(HistoryLogRow))

def e(row):
    row.value_json = "{}"

async def f(session, history_row):
    await session.delete(history_row)

def ok(session):
    session.execute(text("INSERT INTO history_log (kind) VALUES ('x')"))
    session.execute(select(HistoryLogRow))
"""
    assert {q for q, _ in _writes_in(source)} == {"a", "b", "c", "d", "e", "f"}
