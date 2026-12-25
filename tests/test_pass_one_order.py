# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Pass 1's queue classes, their order and the backlog floor."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from particles.core.spend_budget import RoundCandidate
from particles.corpus.store import PendingSnapshot
from particles.operations.pass_one_order import (
    QUEUE_CLASSES,
    BacklogFloor,
    OrderPolicy,
    held_slots,
    order_pass_one,
    queue_class,
    round_window,
    summarise_classes,
    transcript_hold,
)

T0 = datetime(2026, 11, 1, tzinfo=UTC)
POLICY = OrderPolicy(
    priority_tags=frozenset({"rule-file", "memory-file"}),
    stale_first=True,
    transcripts_newest_first=True,
    backlog_share=0.1,
)


def _snap(
    entry: str,
    sid: str,
    minutes: int = 0,
    *,
    source_type: str = "LOCAL_MARKDOWN",
    mutability: str = "MUTABLE",
    read_before: bool = False,
    tags: frozenset[str] = frozenset(),
    attempts: int = 0,
    absent: bool = False,
) -> PendingSnapshot:
    return PendingSnapshot(
        entry,
        sid,
        T0 + timedelta(minutes=minutes),
        attempts,
        tags=tags,
        source_type=source_type,
        mutability=mutability,
        read_before=read_before,
        absent=absent,
    )


def _chat(entry: str, sid: str, minutes: int = 0, **kw: object) -> PendingSnapshot:
    return _snap(entry, sid, minutes, source_type="CONVERSATION", mutability="APPEND_ONLY", **kw)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# §1 The four classes (acceptance 1)
# ---------------------------------------------------------------------------


class TestQueueClass:
    def test_a_priority_tag_wins_over_every_other_rule(self) -> None:
        item = _snap("r", "r1", read_before=True, tags=frozenset({"rule-file"}))
        assert queue_class(item, POLICY) == "priority"

    def test_a_read_mutable_entry_is_stale(self) -> None:
        assert queue_class(_snap("n", "n1", read_before=True), POLICY) == "stale"

    def test_a_never_read_mutable_entry_is_backlog(self) -> None:
        assert queue_class(_snap("n", "n1"), POLICY) == "backlog"

    @pytest.mark.parametrize("read_before", [True, False])
    def test_a_transcript_is_a_transcript_read_or_not(self, read_before: bool) -> None:
        assert queue_class(_chat("c", "c1", read_before=read_before), POLICY) == "transcripts"

    def test_a_read_append_only_entry_that_is_not_a_transcript_is_backlog(self) -> None:
        item = _snap("a", "a1", mutability="APPEND_ONLY", read_before=True)
        assert queue_class(item, POLICY) == "backlog"

    def test_an_absence_takes_its_entrys_class(self) -> None:
        assert queue_class(_snap("n", "n1", read_before=True, absent=True), POLICY) == "stale"

    def test_stale_first_off_returns_the_class_to_the_backlog(self) -> None:
        policy = replace(POLICY, stale_first=False)
        assert queue_class(_snap("n", "n1", read_before=True), policy) == "backlog"

    def test_transcripts_newest_first_off_returns_transcripts_to_the_backlog(self) -> None:
        policy = replace(POLICY, transcripts_newest_first=False)
        assert queue_class(_chat("c", "c1"), policy) == "backlog"


# ---------------------------------------------------------------------------
# §2 The order (acceptance 2)
# ---------------------------------------------------------------------------


class TestOrder:
    def test_classes_are_read_in_the_ruled_order(self) -> None:
        pending = [
            _snap("unread", "u1", 0),
            _chat("chat", "c1", 1),
            _snap("edited", "e1", 2, read_before=True),
            _snap("rules", "r1", 3, tags=frozenset({"rule-file"})),
        ]
        ordered = order_pass_one(pending, POLICY)
        assert [p.snapshot_id for p in ordered] == ["r1", "e1", "c1", "u1"]

    def test_the_listing_order_holds_inside_the_stale_and_backlog_classes(self) -> None:
        pending = [
            _snap("e2", "e2", 0, read_before=True),
            _snap("u2", "u2", 1),
            _snap("e1", "e1", 2, read_before=True),
            _snap("u1", "u1", 3),
        ]
        ordered = order_pass_one(pending, POLICY)
        assert [p.snapshot_id for p in ordered] == ["e2", "e1", "u2", "u1"]

    def test_transcripts_keep_adr_0373s_order(self) -> None:
        pending = [_chat("old", "o1", 0), _chat("old", "o2", 10), _chat("new", "n1", 20)]
        ordered = order_pass_one(pending, POLICY)
        assert [p.snapshot_id for p in ordered] == ["n1", "o1", "o2"]

    def test_stale_first_off_restores_adr_0373s_order(self) -> None:
        policy = replace(POLICY, stale_first=False)
        pending = [_snap("u", "u1", 0), _snap("e", "e1", 1, read_before=True), _chat("c", "c1", 2)]
        assert [p.snapshot_id for p in order_pass_one(pending, policy)] == ["c1", "u1", "e1"]

    @settings(max_examples=60, deadline=None)
    @given(
        st.lists(
            st.tuples(
                st.integers(0, 5),  # entry
                st.integers(0, 50),  # capture minute
                st.sampled_from(["CONVERSATION", "LOCAL_MARKDOWN", "WEB_PAGE"]),
                st.booleans(),  # read before
            ),
            max_size=25,
        )
    )
    def test_no_entry_is_split_and_every_entry_stays_ascending(
        self, rows: list[tuple[int, int, str, bool]]
    ) -> None:
        # Entry fields are per entry: take the first row's for every snapshot.
        fields: dict[int, tuple[str, bool]] = {}
        pending = []
        for i, (entry, minute, source, read) in enumerate(rows):
            source, read = fields.setdefault(entry, (source, read))
            mut = "APPEND_ONLY" if source == "CONVERSATION" else "MUTABLE"
            pending.append(
                _snap(
                    f"e{entry}",
                    f"s{i}",
                    minute,
                    source_type=source,
                    mutability=mut,
                    read_before=read,
                )
            )
        # The listing sorts on (attempts, owed-since, captured_at); owed-since is per entry.
        owed = {
            p.entry_id: min(q.captured_at for q in pending if q.entry_id == p.entry_id)
            for p in pending
        }
        pending.sort(key=lambda p: (owed[p.entry_id], p.captured_at, p.snapshot_id))

        ordered = order_pass_one(pending, POLICY)

        assert sorted(p.snapshot_id for p in ordered) == sorted(p.snapshot_id for p in pending)
        ranks = [QUEUE_CLASSES.index(queue_class(p, POLICY)) for p in ordered]
        assert ranks == sorted(ranks)
        for entry in {p.entry_id for p in ordered}:
            times = [p.captured_at for p in ordered if p.entry_id == entry]
            assert times == sorted(times)


# ---------------------------------------------------------------------------
# §3 The floor
# ---------------------------------------------------------------------------


class TestHeldSlots:
    @pytest.mark.parametrize(
        ("ceiling", "share", "backlog", "held"),
        [
            (20, 0.1, 5, 2),
            (20, 0.1, 1, 1),
            (20, 0.1, 0, 0),
            (20, 0.0, 5, 0),
            (3, 0.1, 5, 1),
            (200, 0.1, 50, 20),
        ],
    )
    def test_held_slots(self, ceiling: int, share: float, backlog: int, held: int) -> None:
        assert held_slots(ceiling, share, backlog) == held


def _cand(sid: str, qc: str, *, worst: float = 0.5, klass: str | None = None) -> RoundCandidate:
    return RoundCandidate(
        sid, klass or ("CONVERSATION" if qc == "transcripts" else "WEB_PAGE"), 0.1, worst, qc
    )


class TestTranscriptHold:
    def _hold(self, cands: list[RoundCandidate], **kw: object) -> object:
        args: dict[str, object] = dict(
            limit_usd=7.0,
            remaining_usd=7.0,
            share=0.1,
            ceiling=200,
            slots_left=200,
            last_round=False,
        )
        args.update(kw)
        return transcript_hold(cands, **args)  # type: ignore[arg-type]

    def test_no_hold_without_a_backlog_or_without_transcripts(self) -> None:
        assert self._hold([_cand("t", "transcripts")]) is None
        assert self._hold([_cand("b", "backlog")]) is None

    def test_no_hold_when_the_share_is_zero(self) -> None:
        assert self._hold([_cand("t", "transcripts"), _cand("b", "backlog")], share=0.0) is None

    def test_the_hold_is_at_least_the_backlog_heads_worst_case(self) -> None:
        hold = self._hold([_cand("t", "transcripts"), _cand("b", "backlog", worst=1.2)])
        assert hold is not None and hold.usd == pytest.approx(1.2)  # type: ignore[attr-defined]

    def test_the_hold_is_the_share_when_that_is_larger(self) -> None:
        hold = self._hold([_cand("t", "transcripts"), _cand("b", "backlog", worst=0.2)])
        assert hold.usd == pytest.approx(0.7)  # type: ignore[attr-defined]

    def test_the_hold_never_exceeds_half_the_limit(self) -> None:
        hold = self._hold([_cand("t", "transcripts"), _cand("b", "backlog", worst=5.0)])
        assert hold.usd == pytest.approx(3.5)  # type: ignore[attr-defined]

    def test_w4_is_the_first_eligible_backlog_head_whatever_its_rate_class(self) -> None:
        cands = [
            _cand("t", "transcripts"),
            _cand("huge", "backlog", worst=99.0),  # too large for the limit: not eligible
            _cand("reddit", "backlog", worst=1.5, klass="REDDIT_POST"),
            _cand("web", "backlog", worst=0.1),
        ]
        assert self._hold(cands).usd == pytest.approx(1.5)  # type: ignore[attr-defined]

    def test_a_large_backlog_head_does_not_switch_the_floor_off(self) -> None:
        cands = [
            _cand("t", "transcripts"),
            _cand("big", "backlog", worst=5.0),
            _cand("small", "backlog", worst=0.2),
        ]
        hold = self._hold(cands, remaining_usd=3.5)
        assert hold is not None and hold.usd == pytest.approx(0.7)  # type: ignore[attr-defined]

    def test_no_hold_when_the_backlog_head_cannot_fit_what_is_left(self) -> None:
        cands = [_cand("t", "transcripts"), _cand("b", "backlog", worst=2.0)]
        assert self._hold(cands, remaining_usd=1.0) is None

    def test_the_slots_and_the_last_round(self) -> None:
        cands = [_cand("t", "transcripts")] + [_cand(f"b{i}", "backlog") for i in range(30)]
        hold = self._hold(cands, slots_left=150, last_round=True)
        assert hold.max_slots == 130  # type: ignore[attr-defined]
        assert hold.excluded  # type: ignore[attr-defined]


def test_the_window_appends_the_backlog_heads_beyond_its_size() -> None:
    heads = [_chat(f"c{i}", f"c{i}", 100 - i) for i in range(30)] + [_snap("u", "u1")]
    window = round_window(heads, 20, POLICY)
    assert [h.snapshot_id for h in window][-1] == "u1"
    assert len(window) == 21
    assert round_window(heads, 20, replace(POLICY, backlog_share=0.0)) == heads[:20]


# ---------------------------------------------------------------------------
# §5 Disclosure
# ---------------------------------------------------------------------------


class TestSummary:
    def test_counts_per_class(self) -> None:
        start = [
            _snap("e", "e1", 5, read_before=True),
            _chat("c", "c1", 1),
            _chat("c", "c2", 2),
            _snap("u", "u1", 0),
        ]
        end = [_chat("c", "c2", 2), _snap("u", "u1", 0)]
        summary = summarise_classes(start, {"e1", "c1", "c2"}, end, POLICY, BacklogFloor())
        stale, chats, backlog = (summary.classes[k] for k in ("stale", "transcripts", "backlog"))
        assert (stale.pending_snapshots, stale.admitted, stale.extracted, stale.remaining) == (
            1,
            1,
            1,
            0,
        )
        assert (chats.pending_entries, chats.admitted, chats.extracted, chats.remaining) == (
            1,
            2,
            1,
            1,
        )
        assert backlog.oldest_waiting_since == T0
        payload = summary.payload()
        assert set(payload) == {*QUEUE_CLASSES, "backlog_floor"}
        assert summary.render() == "by class: priority 0, stale 1, transcripts 1, backlog 0"

    def test_one_busy_class_renders_nothing(self) -> None:
        start = [_chat("c", "c1")]
        assert summarise_classes(start, set(), start, POLICY, BacklogFloor()).render() is None


# ---------------------------------------------------------------------------
# scenario through pass 1's listing (acceptance 3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_edited_read_note_goes_before_transcripts_and_the_unread_notes(
    db_session: object,
) -> None:
    from particles.config import get_config
    from particles.core.schema import (
        CorpusEntry,
        ExtractionStatus,
        FetchPolicy,
        Mutability,
        Snapshot,
        WarcRecordType,
    )
    from particles.corpus.store import (
        CorpusEntryRow,
        SnapshotRow,
        list_pending_snapshots_for_catchup,
    )
    from particles.operations import consolidation as consolidation_mod

    now = datetime.now(UTC)

    def entry(entry_id: str, source: str, mutability: Mutability) -> None:
        db_session.add(  # type: ignore[attr-defined]
            CorpusEntryRow.from_model(
                CorpusEntry(
                    entry_id=entry_id,
                    uri_r=None,
                    source_type=source,
                    mutability=mutability,
                    fetch_policy=FetchPolicy.NEVER,
                    deposited_by="test",
                    tags=[],
                )
            )
        )

    def snap(
        entry_id: str,
        sid: str,
        days: float,
        status: ExtractionStatus,
        superseded_by: str | None = None,
    ) -> None:
        row = SnapshotRow.from_model(
            Snapshot(
                snapshot_id=sid,
                captured_at=now - timedelta(days=days),
                content_hash="c" * 64,
                archive_path="/x",
                extraction_status=status,
                warc_record_type=WarcRecordType.RESPONSE,
            ),
            entry_id,
        )
        row.superseded_by_snapshot_id = superseded_by
        db_session.add(row)  # type: ignore[attr-defined]

    # A vault imported ten days ago; a budgeted first pass read "read-edited".
    entry("read-edited", "LOCAL_MARKDOWN", Mutability.MUTABLE)
    snap("read-edited", "re-0", 10, ExtractionStatus.COMPLETE)
    snap("read-edited", "re-1", 1, ExtractionStatus.PENDING)
    entry("unread", "LOCAL_MARKDOWN", Mutability.MUTABLE)
    snap("unread", "u-0", 10, ExtractionStatus.PENDING)
    entry("unread-edited", "LOCAL_MARKDOWN", Mutability.MUTABLE)
    snap("unread-edited", "ue-0", 10, ExtractionStatus.COMPLETE, superseded_by="ue-1")
    snap("unread-edited", "ue-1", 1, ExtractionStatus.PENDING)
    entry("chat", "CONVERSATION", Mutability.APPEND_ONLY)
    snap("chat", "c-1", 0.5, ExtractionStatus.PENDING)
    await db_session.commit()  # type: ignore[attr-defined]

    listed = await list_pending_snapshots_for_catchup(db_session)  # type: ignore[arg-type]
    assert {p.entry_id: p.read_before for p in listed} == {
        "read-edited": True,
        "unread": False,
        "unread-edited": False,
        "chat": False,
    }
    assert all(p.mutability for p in listed)

    get_config().consolidation.max_pending_entries = 20
    chosen = consolidation_mod._extract_selection(listed, batching=True)
    assert [sid for _, sid in chosen] == ["re-1", "c-1", "u-0", "ue-1"]


def test_a_stale_snapshot_handed_back_every_night_keeps_its_class() -> None:
    """Least-tried is per class: a failing stale edit still goes ahead of transcripts."""
    pending = [_chat("c", "c1", 0), _snap("e", "e1", 1, read_before=True, attempts=5)]
    pending.sort(key=lambda p: p.attempts)
    assert [p.snapshot_id for p in order_pass_one(pending, POLICY)] == ["e1", "c1"]
