# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Every reader of an open record field is registered with its side.

An open enum's unknown member must land, at each place the code reads the
field, on the side that takes no action against the row and grants it no
credit. That is only checkable if every reader is known, so this walks
``particles/`` and fails on a reader that ``READER_SITES`` does not register,
and on a registration whose reader is gone.

A *reader* is any of these over an open field (the attribute or column that
holds it, or a member of its enum):

- a comparison or membership test (``==``, ``is``, ``in`` and their negations),
  except one against ``None`` alone;
- a SQL condition built from the column (``.in_``, ``.notin_``, ``.is_``, …);
- a ``match`` whose subject or a case value names the field or a member;
- a subscript keyed by the field (``LABELS[p.status_reason]``);
- a decode of a raw value into the enum (``StatusReason(raw)``).

Forms it cannot see, and which the registration therefore does not cover: an
alias (``r = p.status_reason`` then ``r in X``) and a value passed into a
helper that tests it. A reader written that way is found only when its helper
is itself a registered site.
"""

from __future__ import annotations

import ast
import importlib.util
from collections.abc import Iterator
from pathlib import Path

from particles.core.open_enum import OPEN_FIELDS, READER_SITES, SIDES

_ROOT = Path(__file__).resolve().parent.parent / "particles"

#: Attribute or column names that hold an open field. ``created_by`` names
#: other things too (subjects, events, widenings), so it counts only in a
#: module that imports a relation symbol.
_FIELD_ATTRS: dict[str, str] = {
    "status_reason": "status_reason",
    "particle_type": "particle_type",
    "assertion_modality": "assertion_modality",
    "calibration_source": "calibration_source",
    "confidence_calibration_source": "calibration_source",
    "relation_type": "relation_type",
    "created_by": "created_by",
}
_CONDITIONAL_ATTRS = {
    "created_by": {"RelationCreatedBy", "ParticleRelationRow", "ParticleRelation"}
}

#: The open enums, by class name.
_ENUMS: dict[str, str] = {
    "StatusReason": "status_reason",
    "ParticleType": "particle_type",
    "AssertionModality": "assertion_modality",
    "CalibrationSource": "calibration_source",
    "TermKind": "term_kind",
    "RelationType": "relation_type",
    "RelationCreatedBy": "created_by",
}

#: Modules that define the enums or this convention, whose own references are
#: definitions, not reads.
_DEFINING = {
    "particles.core.open_enum",
}

_SQL_TESTS = {"in_", "notin_", "not_in", "is_", "isnot", "is_not", "like", "contains"}


def _module_name(path: Path) -> str:
    rel = path.relative_to(_ROOT.parent).with_suffix("")
    return ".".join(rel.parts)


def _imported_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
    return names


class _Walker(ast.NodeVisitor):
    def __init__(self, module: str, imported: set[str]) -> None:
        self.module = module
        self.imported = imported
        self.stack: list[str] = []
        self.found: set[tuple[str, str]] = set()

    # -- scope ---------------------------------------------------------------

    def _visit_scoped(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = _visit_scoped
    visit_AsyncFunctionDef = _visit_scoped
    visit_ClassDef = _visit_scoped

    def _site(self) -> str:
        return f"{self.module}:{'.'.join(self.stack) or '<module>'}"

    def _add(self, fields: set[str]) -> None:
        for field in fields:
            self.found.add((self._site(), field))

    # -- what names a field --------------------------------------------------

    def _fields_in(self, node: ast.AST) -> set[str]:
        fields: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute):
                if isinstance(sub.value, ast.Name) and sub.value.id in _ENUMS:
                    fields.add(_ENUMS[sub.value.id])
                field = _FIELD_ATTRS.get(sub.attr)
                if field is not None:
                    needs = _CONDITIONAL_ATTRS.get(sub.attr)
                    if needs is None or needs & self.imported:
                        fields.add(field)
        return fields

    # -- the reader forms ----------------------------------------------------

    def visit_Compare(self, node: ast.Compare) -> None:
        if not all(isinstance(c, ast.Constant) and c.value is None for c in node.comparators):
            self._add(self._fields_in(node))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _SQL_TESTS:
            self._add(self._fields_in(func.value))
        if isinstance(func, ast.Name) and func.id in _ENUMS and node.args:
            self.found.add((self._site(), _ENUMS[func.id]))
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        fields = self._fields_in(node.subject)
        for case in node.cases:
            for sub in ast.walk(case.pattern):
                if isinstance(sub, ast.MatchValue):
                    fields |= self._fields_in(sub.value)
        self._add(fields)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            self._add({f for f in self._fields_in(node.slice) if f in _FIELD_ATTRS.values()})
        self.generic_visit(node)


def _scan(module: str, path: Path) -> set[tuple[str, str]]:
    """The ``(site, field)`` readers of an open field in one module's source."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    walker = _Walker(module, _imported_names(tree))
    walker.visit(tree)
    return walker.found


def find_reader_sites() -> set[tuple[str, str]]:
    """Every ``(site, field)`` reader of an open field under ``particles/``."""
    found: set[tuple[str, str]] = set()
    for path in sorted(_ROOT.rglob("*.py")):
        module = _module_name(path)
        if module in _DEFINING:
            continue
        found |= _scan(module, path)
    return found


def _registered() -> Iterator[tuple[str, str, str]]:
    for site, fields in READER_SITES.items():
        for field, side in fields.items():
            yield site, field, side


def test_every_reader_of_an_open_field_is_registered() -> None:
    found = find_reader_sites()
    registered = {(site, field) for site, field, _ in _registered()}
    missing = sorted(found - registered)
    assert not missing, (
        "These read an open record field but are not registered in "
        "particles.core.open_enum.READER_SITES. Decide which side an unknown "
        "member falls on at each one and register it:\n  "
        + "\n  ".join(f"{site} [{field}]" for site, field in missing)
    )


def _installed_reader_sites(found: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The readers of registered modules that live outside ``_ROOT``.

    The published engine tree carries only the Engine half of ``particles/``;
    the Client modules arrive from the core distribution, installed elsewhere,
    so their readers are read from wherever the import system finds them. A
    registered module found nowhere contributes no readers, so the test still
    reports every one of its registrations as stale.
    """
    scanned = {site.split(":", 1)[0] for site, _ in found}
    extra: set[tuple[str, str]] = set()
    for module in sorted({site.split(":", 1)[0] for site, _, _ in _registered()} - scanned):
        try:
            spec = importlib.util.find_spec(module)
        except ModuleNotFoundError:
            continue
        if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
            continue
        path = Path(spec.origin)
        if not path.is_relative_to(_ROOT):
            extra |= _scan(module, path)
    return extra


def test_no_registration_outlives_its_reader() -> None:
    found = find_reader_sites()
    found |= _installed_reader_sites(found)
    stale = sorted({(s, f) for s, f, _ in _registered()} - found)
    assert not stale, "Registered readers that no longer read the field:\n  " + "\n  ".join(
        f"{site} [{field}]" for site, field in stale
    )


def test_registrations_name_a_known_field_and_side() -> None:
    for site, field, side in _registered():
        assert field in OPEN_FIELDS, (site, field)
        assert side in SIDES, (site, side)


def test_the_walker_sees_every_form() -> None:
    """Non-vacuous: each reader form the docstring lists is found."""
    source = """
from particles.core.status import StatusReason
from particles.core.schema import RelationCreatedBy

def compare(p):
    return p.status_reason == StatusReason.CONFLICT_PENDING

def membership(p, s):
    return p.status_reason in s

def sql(row):
    return row.status_reason.in_(["X"])

def matched(p):
    match p.status_reason:
        case StatusReason.CONFLICT_PENDING:
            return 1
    return 0

def keyed(p, labels):
    return labels[p.status_reason]

def decoded(raw):
    return StatusReason(raw)

def creator(edge):
    return edge.created_by is RelationCreatedBy.AGENT_ASSERTED

def none_only(p):
    return p.status_reason is None
"""
    tree = ast.parse(source)
    walker = _Walker("fixture", _imported_names(tree))
    walker.visit(tree)
    sites = {site.split(":")[1] for site, _ in walker.found}
    assert sites == {
        "compare",
        "membership",
        "sql",
        "matched",
        "keyed",
        "decoded",
        "creator",
    }
