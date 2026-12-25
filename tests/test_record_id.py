# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the record-id name predicate (``particles.core.record_id``)."""

from __future__ import annotations

import pytest

from particles.core.record_id import is_record_id_name


@pytest.mark.parametrize(
    "name",
    [
        "p-26e4eca9",
        "P-26E4ECA9",
        "p:26e4eca9",
        "  p-26e4eca9 ",
        "`p-26e4eca9`",
        "26e4eca9-1234-4abc-8def-0123456789ab",
        "26E4ECA9-1234-4ABC-8DEF-0123456789AB",
        "p-26e4eca9-1234-4abc-8def-0123456789ab",
        "26e4eca9",
        "4a1ad1db",
    ],
)
def test_matches_record_ids(name: str) -> None:
    assert is_record_id_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "Pluto",
        "p-26e4eca",  # seven hex digits
        "p-26e4eca9x",
        "p-26e4eca9 and p-c324f95f",
        "belief p-26e4eca9",
        "20261213",  # an eight-digit date: no hex letter
        "deadbeef",  # no digit
        "26E4ECA9",  # a bare prefix is printed lowercase
        "26e4eca",  # a seven-hex short commit is the work-id gate's
        "26e4eca9f",
        "ISO-8601",
        "iPhone 15",
    ],
)
def test_spares_everything_else(name: str) -> None:
    assert not is_record_id_name(name)
