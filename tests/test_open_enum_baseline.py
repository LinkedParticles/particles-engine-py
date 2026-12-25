# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The record enums' members against the baseline.

A closed record enum never gains or loses a member within a major: that is a
major schema change (D1). An open one may gain a member in a minor,
but only in a release after the one that taught SDKs to read an unknown member
(``OPEN_ENUMS_SINCE``), because every SDK before it raises on one.
"""

from __future__ import annotations

import importlib.util
import sys
from enum import StrEnum
from pathlib import Path

import particles.core.schema as schema
import particles.core.scoring.confidence as confidence
import particles.core.status as status
from particles.core.open_enum import OPEN_ENUMS, RECORD_ENUM_BASELINE, OpenStrEnum
from particles.core.schema import OPEN_ENUMS_SINCE
from tests._upstream import upstream_only

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _enum(name: str) -> type[StrEnum]:
    for module in (schema, status, confidence):
        found = getattr(module, name, None)
        if found is not None:
            return found  # type: ignore[no-any-return]
    raise AssertionError(f"record enum {name} not found")


def _release_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _project_version() -> str:
    from packaging.version import Version

    import particles

    return ".".join(str(n) for n in Version(particles.__version__).release)


def test_the_open_enums_are_exactly_the_open_subclasses() -> None:
    for name in RECORD_ENUM_BASELINE:
        assert issubclass(_enum(name), OpenStrEnum) == (name in OPEN_ENUMS), name


def test_a_closed_record_enum_keeps_its_members() -> None:
    for name, baseline in RECORD_ENUM_BASELINE.items():
        if name in OPEN_ENUMS:
            continue
        members = tuple(m.value for m in _enum(name))
        assert members == baseline, (
            f"{name} is a closed record enum: adding, removing or "
            "renaming a member is a major schema change (D1). Make the "
            "change in a record that bumps the major, or declare the enum open."
        )


def test_an_open_enum_never_loses_a_member() -> None:
    for name in OPEN_ENUMS:
        members = {m.value for m in _enum(name)}
        missing = set(RECORD_ENUM_BASELINE[name]) - members
        assert not missing, f"{name} lost {sorted(missing)}: a removal is a major change"


def test_a_new_open_member_waits_for_the_open_decode() -> None:
    added = {
        name: sorted({m.value for m in _enum(name)} - set(RECORD_ENUM_BASELINE[name]))
        for name in OPEN_ENUMS
    }
    added = {k: v for k, v in added.items() if v}
    if not added:
        return
    assert OPEN_ENUMS_SINCE is not None, (
        f"open enums gained {added}; set OPEN_ENUMS_SINCE (core/schema.py) to the "
        "release that first shipped the open decode"
    )
    assert _release_tuple(OPEN_ENUMS_SINCE) < _release_tuple(_project_version()), (
        "a new open-enum member cannot ride the release that ships the open decode"
    )


def _release_publish():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "release_publish_open_enum", _SCRIPTS / "release_publish.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["release_publish_open_enum"] = mod
    spec.loader.exec_module(mod)
    return mod


# `scripts/release_publish.py` is this repository's release tooling and rides
# no published tree.
@upstream_only
def test_the_release_script_reads_the_same_members_without_importing_the_sdk() -> None:
    rp = _release_publish()
    members = rp.enum_members()
    for name in RECORD_ENUM_BASELINE:
        assert members[name] == [m.value for m in _enum(name)], name
    assert rp.open_enum_additions() == {}
    assert rp.open_enums_since() == OPEN_ENUMS_SINCE
    assert rp.open_enums_since('OPEN_ENUMS_SINCE: str | None = "1.300.0"\n') == "1.300.0"
