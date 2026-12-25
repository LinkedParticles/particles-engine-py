# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Pure tests for :func:`plan_collapse`, the collapse decision.

The decision takes the set of present blob hashes as a plain value (
D2), so these tests need no database and no blob store. The end-to-end
behaviour, including the gather step that stats the blobs, is covered in
``tests/test_pending_collapse.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from particles.core.schema import ExtractionStatus
from particles.corpus.store import GenerationRow
from particles.ingest.pending_collapse import plan_collapse

_T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _gen(
    n: int,
    status: ExtractionStatus = ExtractionStatus.PENDING,
    *,
    collapsed: bool = False,
) -> GenerationRow:
    return GenerationRow(
        entry_id="entry",
        snapshot_id=f"s{n}",
        captured_at=_T0 + timedelta(minutes=n),
        extraction_status=status,
        content_hash=f"h{n}",
        collapsed=collapsed,
    )


def test_newest_eligible_generation_with_present_blob_wins() -> None:
    gens = [_gen(1), _gen(2, ExtractionStatus.FAILED), _gen(3)]
    plan = plan_collapse(gens, {"h1", "h2", "h3"})
    assert plan == [("s1", "s3"), ("s2", "s3")]


def test_missing_blob_falls_back_to_older_generation() -> None:
    gens = [_gen(1), _gen(2), _gen(3)]
    plan = plan_collapse(gens, {"h1", "h2"})
    assert plan == [("s1", "s2")]


def test_nothing_eligible_plans_nothing() -> None:
    # The newest is FAILED (cannot supersede); the older ones have no blob.
    gens = [_gen(1), _gen(2, ExtractionStatus.FAILED)]
    assert plan_collapse(gens, {"h2"}) == []
    assert plan_collapse(gens, set()) == []


def test_single_generation_plans_nothing() -> None:
    assert plan_collapse([_gen(1)], {"h1"}) == []


def test_already_collapsed_rows_neither_supersede_nor_recollapse() -> None:
    gens = [
        _gen(1),
        _gen(2, ExtractionStatus.COMPLETE, collapsed=True),
        _gen(3),
        _gen(4, ExtractionStatus.PENDING, collapsed=True),
    ]
    plan = plan_collapse(gens, {"h1", "h2", "h3", "h4"})
    # s4 is collapsed so cannot supersede; s3 does. s2 is already collapsed and
    # is not planned again.
    assert plan == [("s1", "s3")]


def test_complete_older_generation_is_not_collapsed() -> None:
    gens = [_gen(1, ExtractionStatus.COMPLETE), _gen(2)]
    assert plan_collapse(gens, {"h1", "h2"}) == []


# --- A failed append-only snapshot whose blob is gone -------------


def _ao(
    n: int,
    status: ExtractionStatus = ExtractionStatus.FAILED,
    *,
    collapsed: bool = False,
    absent: bool = False,
    holds_read: bool = False,
) -> GenerationRow:
    return GenerationRow(
        entry_id="transcript",
        snapshot_id=f"s{n}",
        captured_at=_T0 + timedelta(minutes=n),
        extraction_status=status,
        content_hash=f"h{n}",
        collapsed=collapsed,
        absent=absent,
        append_only=True,
        holds_read=holds_read,
    )


_C = ExtractionStatus.COMPLETE
_P = ExtractionStatus.PENDING


def test_append_only_failed_snapshot_collapses_into_a_later_read() -> None:
    gens = [_ao(1), _ao(2, _C)]
    assert plan_collapse(gens, {"h2"}) == [("s1", "s2")]


def test_append_only_several_failed_snapshots_name_the_newest_read() -> None:
    gens = [_ao(1), _ao(2, _C), _ao(3), _ao(4, _C), _ao(5, _P)]
    assert plan_collapse(gens, {"h2", "h4", "h5"}) == [("s1", "s4"), ("s3", "s4")]


def test_append_only_failed_snapshot_with_its_blob_on_disk_stays() -> None:
    """A restored blob is read with the prefix checked; nothing collapses it."""
    gens = [_ao(1), _ao(2, _C)]
    assert plan_collapse(gens, {"h1", "h2"}) == []


def test_append_only_pending_snapshot_never_collapses() -> None:
    gens = [_ao(1, _P), _ao(2, _C)]
    assert plan_collapse(gens, {"h2"}) == []
    assert plan_collapse(gens, {"h1", "h2"}) == []


def test_append_only_snapshot_holding_a_read_stays() -> None:
    """The whole-read marker or a partial read keeps `reindex <entry>` as its remedy."""
    gens = [_ao(1, holds_read=True), _ao(2, _C)]
    assert plan_collapse(gens, {"h2"}) == []


@pytest.mark.parametrize(
    "later",
    [
        _ao(2, _P),
        _ao(2, ExtractionStatus.IN_PROGRESS),
        _ao(2),
        _ao(2, _C, collapsed=True),
        _ao(2, _P, absent=True),
        _ao(2, _C, absent=True),
    ],
    ids=["pending", "in-progress", "failed", "collapsed", "absent-pending", "absent-complete"],
)
def test_append_only_only_a_complete_read_supersedes(later: GenerationRow) -> None:
    assert plan_collapse([_ao(1), later], {"h2"}) == []


def test_append_only_complete_read_without_its_blob_does_not_supersede() -> None:
    gens = [_ao(1), _ao(2, _C)]
    assert plan_collapse(gens, set()) == []


def test_append_only_failed_snapshot_after_the_last_read_stays() -> None:
    gens = [_ao(1, _C), _ao(2)]
    assert plan_collapse(gens, {"h1"}) == []


def test_append_only_already_collapsed_snapshot_is_not_planned_again() -> None:
    gens = [_ao(1, _C, collapsed=True), _ao(2, _C)]
    assert plan_collapse(gens, {"h2"}) == []
