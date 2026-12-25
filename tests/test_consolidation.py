# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the dream-cycle consolidation operation.

Pins the deterministic parts with mocked seams: the §3 pass composition and
ordering, the §4 delta-scope watermark computation, the §6 degradation
disclosure ("not probed this run", never "0"), the §8 lockfile protocol
(the kernel-held lock, the holder message, the
fallbacks and mixed versions) and ``--if-due`` guard, the §7
``CONSOLIDATION_RUN`` payload shape + delta report against a prior event, and
the interactive audit's recording seam. The LLM-priced pass internals are the
composed operations' own tests.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.operations import consolidation as consolidation_mod
from particles.operations.consolidation import (
    ConsolidationReport,
    CycleLock,
    LockHeld,
    acquire_cycle_lock,
    build_run_payload,
    latest_run_event,
    record_audit_run,
    release_cycle_lock,
    render_consolidation_report,
    run_consolidation,
)
from particles.operations.curation.cards import CardKind, CurationCard, gestures_for
from particles.operations.curation.snapshot import CurationQueueResult
from particles.operations.embed_backfill import EmbedBackfillReport
from particles.operations.pass_one_order import order_pass_one
from particles.operations.utility_exposure import Exposure, ExposureReader
from particles.store.event_store import OperatorEventType, list_events, record_event
from particles.store.particle_store import (
    get_particle_ids_changed_since,
    insert_particle,
)
from tests._corpus_rows import local_entry_row

NOW = datetime.now(UTC)


def _card(kind: CardKind, *ids: str, diagnostic: str = "diag") -> CurationCard:
    return CurationCard(
        kind=kind,
        particle_ids=list(ids),
        diagnostic=diagnostic,
        suggested_gestures=gestures_for(kind),
    )


def _particle(content: str, asserted_at: datetime, entry_id: str = "e1") -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id="s1")
        ],
        asserted_by="general-extractor",
        asserted_at=asserted_at,
    )


async def _seed_run_event(
    session: AsyncSession,
    *,
    completed_at: datetime,
    started_at: datetime | None = None,
    actor: str = "memory-consolidate",
    failed: bool = False,
    degraded: bool = False,
    cards: dict[str, int] | None = None,
    duplicates_total: int = 0,
    census_status: str | None = None,
    groups_recorded: bool = True,
    scheduled_slot: datetime | None = None,
) -> None:
    """Write a prior CONSOLIDATION_RUN event in the §7 payload shape.

    ``started_at`` defaults to five minutes before ``completed_at`` — the §4
    delta watermark is the *started_at* (correction v1.74.1), so tests that
    pin the watermark pass it explicitly.
    """
    if started_at is None:
        started_at = completed_at - timedelta(minutes=5)
    payload = {
        "format": 1,
        "store": "default",
        "actor": actor,
        "scope": "store",
        "watermark": None,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "semantic_degraded": degraded,
        "semantic_degraded_reason": "no API key (structural-only run)" if degraded else None,
        "providers": {},
        "passes": [
            {
                "name": "census",
                "status": census_status or ("failed(boom)" if failed else "ran"),
            },
        ],
        "census": {
            "cards": cards or {},
            "duplicate_candidate_pairs_total": duplicates_total,
            # a record written since the duplicate class counts groups.
            **({"duplicate_groups_total": duplicates_total} if groups_recorded else {}),
            **({"skipped": census_status} if census_status else {}),
        },
        **({"scheduled_slot": scheduled_slot.isoformat()} if scheduled_slot else {}),
    }
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.CONSOLIDATION_RUN,
        payload=payload,
    )
    await session.commit()


@pytest.fixture
def cycle_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the cycle lock at tmp and mock every composed pass seam.

    The composed operations have their own tests; here each seam is replaced
    so pass composition, ordering, disclosure, and the run record can be
    asserted hermetically.
    """
    lock_path = tmp_path / "consolidate.lock"
    monkeypatch.setattr(consolidation_mod, "cycle_lock_path", lambda: lock_path)
    # The census runs on every cycle here (0, the pre-cadence
    # behaviour), so the tests below pin the census's internals regardless of
    # the prior runs they seed. TestCensusCadence restores the weekly default.
    get_config().consolidation.census.interval_hours = 0
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setattr(
        consolidation_mod,
        "reconcile_supersession",
        AsyncMock(return_value={"demoted": 2, "probed": 3, "candidate_pairs": 3}),
    )
    monkeypatch.setattr(
        consolidation_mod,
        "collect_cards",
        AsyncMock(
            return_value=[
                _card(CardKind.CONTRADICTION, "p1"),
                _card(CardKind.INCONSISTENCY, "p2"),
                _card(CardKind.DUPLICATE_PAIR, "p1", "p3"),
                _card(CardKind.STALE, "p4"),
            ]
        ),
    )
    monkeypatch.setattr(consolidation_mod, "_suppressed_keys", AsyncMock(return_value=set()))
    # the embed pass has its own tests (tests/test_embed_backfill.py);
    # stubbed so no test here loads the real encoder.
    monkeypatch.setattr(
        consolidation_mod, "run_embed_backfill", AsyncMock(return_value=EmbedBackfillReport())
    )
    monkeypatch.setattr(
        consolidation_mod,
        "build_curation_queue",
        AsyncMock(
            return_value=CurationQueueResult(cards=[_card(CardKind.CONTRADICTION, "p1")], count=1)
        ),
    )
    # pass 4 persists the collection. The fixture store has no
    # snapshot table rows and the finders are mocked out, so stub the write and
    # assert on the report's pointer instead.
    monkeypatch.setattr(
        consolidation_mod,
        "collect_and_persist",
        AsyncMock(side_effect=lambda _s, **kw: (list(kw["cards"]), "snap-1")),
    )
    # No PENDING snapshots / CONVERSATION entries exist in the empty fixture
    # store, so passes 1 and 5 run against genuinely empty inputs.
    return lock_path


# ---------------------------------------------------------------------------
# Lockfile protocol (§8)
# ---------------------------------------------------------------------------


class _SyscallSteps:
    """``os`` for the lock code, reporting each step of a description rewrite.

    Each ``write`` puts down one byte, so every mid-write state a racing
    reader could see is a real state of the file, and ``on_step`` runs after
    every ``open``, ``write``, ``ftruncate`` and ``fsync``. Only the creating
    thread's steps are reported: the proxy replaces the module's ``os`` for
    every thread, and another test's heartbeat may beat meanwhile.
    """

    def __init__(self, on_step: Callable[[str], None]) -> None:
        self._on_step = on_step
        self._owner = threading.get_ident()

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def _step(self, name: str) -> None:
        if threading.get_ident() == self._owner:
            self._on_step(name)

    def open(self, path: Any, flags: int, mode: int = 0o777) -> int:
        fd = os.open(path, flags, mode)
        self._step("open")
        return fd

    def write(self, fd: int, data: Any) -> int:
        written = os.write(fd, bytes(data[:1]))
        self._step("write")
        return written

    def ftruncate(self, fd: int, length: int) -> None:
        os.ftruncate(fd, length)
        self._step("ftruncate")

    def fsync(self, fd: int) -> None:
        os.fsync(fd)
        self._step("fsync")


class _BackOffLands:
    """``time`` for the lock code, whose back-off lets the holder's write land."""

    def __init__(self, probe: Path, landed: bytes) -> None:
        self._probe = probe
        self._landed = landed

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def sleep(self, _seconds: float) -> None:
        self._probe.write_bytes(self._landed)


def _whole(raw: bytes) -> dict[str, Any] | None:
    """``raw`` as a description, or ``None`` when it does not parse."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _read_while_write_lands(
    monkeypatch: pytest.MonkeyPatch, probe: Path, seen: bytes, landed: bytes
) -> dict[str, Any] | None:
    """What a contender reads when its first read sees ``seen``.

    The holder's write lands while the reader backs off between rereads, so
    the reread sees ``landed``. The back-off is replaced, not slept.
    """
    probe.write_bytes(seen)
    with monkeypatch.context() as m:
        m.setattr(consolidation_mod, "time", _BackOffLands(probe, landed))
        return consolidation_mod._read_description(probe)


class TestCycleLock:
    def test_acquire_and_release(self, tmp_path: Path) -> None:
        path = tmp_path / "consolidate.lock"
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        data = json.loads(path.read_text())
        assert data["pid"] == os.getpid()
        assert data["lock"] == "kernel"
        assert data["host"] == socket.gethostname()
        release_cycle_lock(lock)
        # truncated, never unlinked; an empty file is an unheld lock.
        assert path.read_text() == ""
        release_cycle_lock(lock)  # idempotent
        again = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(again, CycleLock)
        release_cycle_lock(again)

    def test_held_in_process_is_not_reclaimed(self, tmp_path: Path) -> None:
        path = tmp_path / "consolidate.lock"
        first = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(first, CycleLock)
        held = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(held, LockHeld)
        assert f"pid {os.getpid()}" in held.reason
        release_cycle_lock(first)

    def test_live_holder_older_than_timeout_is_not_reclaimed(self, tmp_path: Path) -> None:
        # a live cycle three hours old was reclaimed by age.
        path = tmp_path / "consolidate.lock"
        with _holder(path, age_minutes=180, pass_name="extract") as child:
            before = path.read_text()
            held = acquire_cycle_lock(path, timeout_minutes=120)
            assert isinstance(held, LockHeld)
            assert path.read_text() == before  # untouched
            assert f"pid {child.pid}" in held.reason
            assert "pass extract since" in held.reason
            assert "started " in held.reason
            assert held.warning is not None
            assert "held for 3h" in held.warning
            assert f"if it is hung, stop pid {child.pid}" in held.warning

    def test_young_live_holder_has_no_warning(self, tmp_path: Path) -> None:
        path = tmp_path / "consolidate.lock"
        with _holder(path):
            held = acquire_cycle_lock(path, timeout_minutes=120)
            assert isinstance(held, LockHeld)
            assert held.warning is None

    def test_dead_holder_is_reclaimed(self, tmp_path: Path) -> None:
        # The child takes the lock and exits without releasing it.
        path = tmp_path / "consolidate.lock"
        with _holder(path, age_minutes=5) as child:
            child.stdin.close()  # type: ignore[union-attr]
            child.wait(timeout=30)
        assert json.loads(path.read_text())["pid"] == child.pid  # left behind
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        assert json.loads(path.read_text())["pid"] == os.getpid()
        release_cycle_lock(lock)

    @pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL is POSIX")
    def test_killed_holder_is_reclaimed(self, tmp_path: Path) -> None:
        # The "stopped heartbeat" case on one host: the kernel releases the
        # lock when the holder dies, whatever its description says.
        path = tmp_path / "consolidate.lock"
        with _holder(path) as child:
            child.send_signal(signal.SIGKILL)
            child.wait(timeout=30)
            lock = acquire_cycle_lock(path, timeout_minutes=120)
            assert isinstance(lock, CycleLock)
            release_cycle_lock(lock)

    def test_description_follows_passes_and_heartbeat(self, tmp_path: Path) -> None:
        path = tmp_path / "consolidate.lock"
        lock = acquire_cycle_lock(path, timeout_minutes=120, heartbeat_seconds=0.05)
        assert isinstance(lock, CycleLock)
        lock.set_pass("census")
        # Read as a contender does: the heartbeat thread rewrites the file
        # every 50 ms, and a raw read can race it.
        first = consolidation_mod._read_description(path)
        assert first is not None
        assert first["pass"] == "census"
        # The heartbeat comes from a thread, so it advances while the caller
        # blocks synchronously. Poll rather than sleep a fixed
        # 300 ms: under coverage on a loaded CI runner the thread's first beats
        # can arrive later than that, and the assertion is that it beats at all.
        deadline = time.monotonic() + 5.0
        later = consolidation_mod._read_description(path)
        while (
            later is None or later["heartbeat_at"] <= first["heartbeat_at"]
        ) and time.monotonic() < deadline:
            time.sleep(0.05)
            later = consolidation_mod._read_description(path)
        assert later is not None
        assert later["heartbeat_at"] > first["heartbeat_at"]
        assert later["pass"] == "census"
        release_cycle_lock(lock)

    @pytest.mark.parametrize("kernel", [True, False], ids=["kernel", "fallback"])
    def test_rewrite_never_shows_a_reader_a_partial_description(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kernel: bool
    ) -> None:
        # A contender reads the description while the holder rewrites it. An
        # unreadable one is "no holder" after taking the kernel lock and
        # "stale" in the fallback, so either could take a live cycle's lock.
        # The rewrite is stepped one syscall at a time, each write one byte
        # long, and the file is read after every step: a contender racing the
        # holder can see any of these states. No thread or clock picks which,
        # so every state is checked on every run (a reader thread racing 2000
        # rewrites saw a torn state on ~7% of reads and failed only when five
        # rereads in a row were torn, which a loaded machine made likely).
        if not kernel:

            def no_flock(_fd: int, _op: int) -> None:
                raise OSError(errno.ENOSYS, "flock not supported")

            monkeypatch.setattr(consolidation_mod.fcntl, "flock", no_flock)
        path = tmp_path / "consolidate.lock"
        lock = acquire_cycle_lock(path, timeout_minutes=120, heartbeat_seconds=3600)
        assert isinstance(lock, CycleLock)
        assert (lock.fd is not None) is kernel
        probe = tmp_path / "reader.lock"
        steps: list[tuple[str, bytes]] = []
        # The description first grows (it gains a pass), then alternates long
        # and short pass names so the file shrinks as well as grows: a shrink
        # is what leaves a stale tail behind.
        for name in ("census", "x" * 40, "census", "x" * 40):
            old = json.loads(path.read_bytes())
            steps.clear()
            with monkeypatch.context() as m:
                m.setattr(
                    consolidation_mod,
                    "os",
                    _SyscallSteps(lambda step: steps.append((step, path.read_bytes()))),
                )
                lock.set_pass(name)
            new = dict(lock.info)
            whole = path.read_bytes()
            assert json.loads(whole) == new
            last_write = max(i for i, (step, _) in enumerate(steps) if step == "write")
            for i, (step, raw) in enumerate(steps):
                # An empty file is an unheld lock, and is never reread.
                assert raw.strip(), f"empty after {step} rewriting to {name!r}"
                if step != "write" or i == last_write:
                    # Between the holder's syscalls the file is one whole
                    # description, never a cut-off or stale-tailed one.
                    assert _whole(raw) in (old, new), f"after {step}: {raw!r}"
                else:
                    # Mid-write the bytes are a mix of old and new. A reader
                    # rereads a mix, and its reread after the write lands is
                    # whole.
                    seen = _read_while_write_lands(monkeypatch, probe, raw, whole)
                    assert seen is not None, f"mid-write: {raw!r}"
                    assert seen["pid"] == os.getpid()
            assert steps[-1][1] == whole
        assert json.loads(path.read_text())["pass"] == "x" * 40
        release_cycle_lock(lock)

    def test_corrupt_description_is_still_malformed_after_rereads(self, tmp_path: Path) -> None:
        # The torn-read retry must not turn a crashed writer's garbage into a
        # lock nobody can reclaim: malformed is stale.
        path = tmp_path / "consolidate.lock"
        path.write_text('{"pid": 12')
        assert consolidation_mod._read_description(path) is None
        assert consolidation_mod._lock_is_stale(path, timeout_minutes=120)

    def test_descriptions_are_per_lock_path(self, tmp_path: Path) -> None:
        # The benchmark runs concurrent cycles, one lock path each, in one dir.
        a = acquire_cycle_lock(tmp_path / "q1.consolidate.lock", timeout_minutes=120)
        b = acquire_cycle_lock(tmp_path / "q2.consolidate.lock", timeout_minutes=120)
        assert isinstance(a, CycleLock) and isinstance(b, CycleLock)
        a.set_pass("extract")
        b.set_pass("census")
        assert json.loads((tmp_path / "q1.consolidate.lock").read_text())["pass"] == "extract"
        assert json.loads((tmp_path / "q2.consolidate.lock").read_text())["pass"] == "census"
        release_cycle_lock(a)
        release_cycle_lock(b)

    def test_other_host_with_fresh_heartbeat_blocks(self, tmp_path: Path) -> None:
        # a container's kernel lock may not be visible here.
        path = tmp_path / "consolidate.lock"
        path.write_text(json.dumps(_description(host="container-1", beat_minutes_ago=2)))
        held = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(held, LockHeld)
        assert "on container-1" in held.reason
        assert json.loads(path.read_text())["host"] == "container-1"

    def test_other_host_with_stopped_heartbeat_is_reclaimed(self, tmp_path: Path) -> None:
        path = tmp_path / "consolidate.lock"
        path.write_text(json.dumps(_description(host="container-1", beat_minutes_ago=30)))
        lock = acquire_cycle_lock(path, timeout_minutes=120, heartbeat_stale_minutes=10)
        assert isinstance(lock, CycleLock)
        assert json.loads(path.read_text())["host"] == socket.gethostname()
        release_cycle_lock(lock)

    def test_this_host_description_never_blocks(self, tmp_path: Path) -> None:
        # A crash on this host leaves a fresh-looking description; the kernel
        # lock already said nobody holds it.
        path = tmp_path / "consolidate.lock"
        path.write_text(json.dumps(_description(host=socket.gethostname(), beat_minutes_ago=0)))
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        release_cycle_lock(lock)

    def test_pre_change_live_holder_is_honoured(self, tmp_path: Path) -> None:
        # a pre-change binary writes pid + started_at, no "lock".
        path = tmp_path / "consolidate.lock"
        path.write_text(json.dumps({"pid": os.getpid(), "started_at": _ago(5)}))
        held = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(held, LockHeld)
        assert "lock" not in json.loads(path.read_text())

    @pytest.mark.parametrize(
        "data",
        [
            {"pid": 2**30, "started_at": "now"},  # dead pid
            {"pid": os.getpid(), "started_at": "old"},  # older than the timeout
        ],
    )
    def test_pre_change_stale_holder_is_replaced(
        self, tmp_path: Path, data: dict[str, Any]
    ) -> None:
        path = tmp_path / "consolidate.lock"
        started = _ago(5) if data["started_at"] == "now" else _ago(300)
        path.write_text(json.dumps({"pid": data["pid"], "started_at": started}))
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        release_cycle_lock(lock)

    def test_pre_change_contender_honours_a_new_holder(self, tmp_path: Path) -> None:
        # The reverse direction: the pre-change staleness test, run against a
        # new holder's file, sees a live lock; against a released one, stale.
        path = tmp_path / "consolidate.lock"
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        assert not _pre_change_is_stale(path, timeout_minutes=120)
        release_cycle_lock(lock)
        assert _pre_change_is_stale(path, timeout_minutes=120)

    def test_replaced_lock_file_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / "consolidate.lock"
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        path.unlink()  # what a pre-change contender does past its timeout
        path.write_text(json.dumps({"pid": 4242, "started_at": _ago(0)}))
        with caplog.at_level("ERROR", logger=consolidation_mod.log.name):
            lock.beat()
        assert "was replaced" in caplog.text
        assert "4242" in caplog.text
        release_cycle_lock(lock)

    def test_without_flock_falls_back_to_pid_and_age(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_flock(_fd: int, _op: int) -> None:
            raise OSError(errno.ENOSYS, "flock not supported")

        monkeypatch.setattr(consolidation_mod.fcntl, "flock", no_flock)
        path = tmp_path / "consolidate.lock"
        # A live pid older than the timeout is reclaimed, as.
        path.write_text(json.dumps({"pid": os.getpid(), "started_at": _ago(300)}))
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        assert lock.fd is None
        assert json.loads(path.read_text())["lock"] == "fallback"
        # Held and young: skipped.
        assert isinstance(acquire_cycle_lock(path, timeout_minutes=120), LockHeld)
        release_cycle_lock(lock)
        assert not path.exists()
        # A dead pid is reclaimed.
        path.write_text(json.dumps({"pid": 2**30, "started_at": _ago(1)}))
        again = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(again, CycleLock)
        release_cycle_lock(again)

    def test_fallback_reclaim_race_never_deletes_a_fresh_rival_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # TOCTOU (correction v1.74.1), still live in the fallback: both
        # contenders judge the old lock stale; the loser must back off.
        def no_flock(_fd: int, _op: int) -> None:
            raise OSError(errno.ENOSYS, "flock not supported")

        monkeypatch.setattr(consolidation_mod.fcntl, "flock", no_flock)
        path = tmp_path / "consolidate.lock"
        path.write_text(json.dumps({"pid": 2**30, "started_at": _ago(0)}))
        rival = json.dumps({"pid": os.getpid(), "started_at": _ago(0)})

        real_is_stale = consolidation_mod._lock_is_stale

        def racing_is_stale(p: Path, timeout_minutes: int) -> bool:
            verdict = real_is_stale(p, timeout_minutes)
            p.unlink()
            p.write_text(rival)
            return verdict

        monkeypatch.setattr(consolidation_mod, "_lock_is_stale", racing_is_stale)
        assert isinstance(acquire_cycle_lock(path, timeout_minutes=120), LockHeld)
        assert json.loads(path.read_text()) == json.loads(rival)

    @pytest.mark.asyncio
    async def test_held_lock_skips_run(self, db_session: AsyncSession, cycle_env: Path) -> None:
        held = acquire_cycle_lock(cycle_env, timeout_minutes=120)
        assert isinstance(held, CycleLock)
        report = await run_consolidation(db_session)
        assert report.outcome == "skipped"
        assert report.skip_reason is not None
        assert "already running" in report.skip_reason
        assert f"pid {os.getpid()}" in report.skip_reason
        assert report.lock_warning is None
        # No run record was written for a lock skip.
        assert await latest_run_event(db_session) is None
        release_cycle_lock(held)

    @pytest.mark.asyncio
    async def test_long_hold_sets_the_warning(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        held = acquire_cycle_lock(cycle_env, timeout_minutes=120)
        assert isinstance(held, CycleLock)
        held.info["started_at"] = _ago(500)
        held.write_description()
        report = await run_consolidation(db_session)
        assert report.outcome == "skipped"
        assert report.lock_warning is not None
        assert "held for 8h" in report.lock_warning
        release_cycle_lock(held)


def _ago(minutes: float) -> str:
    return (datetime.now(UTC) - timedelta(minutes=minutes)).isoformat()


def _description(*, host: str, beat_minutes_ago: float) -> dict[str, Any]:
    return {
        "pid": 4242,
        "started_at": _ago(beat_minutes_ago + 60),
        "host": host,
        "heartbeat_at": _ago(beat_minutes_ago),
        "lock": "kernel",
    }


def _pre_change_is_stale(path: Path, timeout_minutes: int) -> bool:
    """The staleness test from before the kernel lock, verbatim: an old binary."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    pid = data.get("pid")
    if isinstance(pid, int) and not consolidation_mod._pid_alive(pid):
        return True
    try:
        started = datetime.fromisoformat(str(data.get("started_at")))
    except (TypeError, ValueError):
        return True
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return datetime.now(UTC) - started > timedelta(minutes=timeout_minutes)


#: A holder in a separate process, so the kernel lock is really another
#: process's. It acquires, backdates ``started_at``, prints "ready", then holds
#: until its stdin closes, exiting WITHOUT releasing.
_HOLDER_SCRIPT = """
import json, os, sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from particles.operations.consolidation import CycleLock, acquire_cycle_lock
path, age, pass_name = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
lock = acquire_cycle_lock(path, timeout_minutes=120, heartbeat_seconds=3600)
assert isinstance(lock, CycleLock), lock
lock.info["started_at"] = (datetime.now(UTC) - timedelta(minutes=age)).isoformat()
if pass_name:
    lock.set_pass(pass_name)
lock.write_description()
print("ready", flush=True)
sys.stdin.read()
os._exit(0)
"""


@contextlib.contextmanager
def _holder(
    path: Path, *, age_minutes: float = 1, pass_name: str = ""
) -> Iterator[subprocess.Popen[str]]:
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLDER_SCRIPT, str(path), str(age_minutes), pass_name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        yield child
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=30)


# ---------------------------------------------------------------------------
# --if-due (§2)
# ---------------------------------------------------------------------------


class TestKilledRun:
    """A run killed mid-pass is not retried from the top at the same pass."""

    def test_a_dead_holders_pass_is_carried_on_the_new_lock(self, tmp_path: Path) -> None:
        path = tmp_path / "consolidate.lock"
        dead = _description(host=socket.gethostname(), beat_minutes_ago=0) | {"pass": "census"}
        path.write_text(json.dumps(dead))
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        assert lock.died is not None and lock.died["pass"] == "census"
        assert json.loads(path.read_text())["killed_in"] == ["census"]
        release_cycle_lock(lock)

    def test_consecutive_kills_accumulate_and_a_clean_release_ends_the_list(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "consolidate.lock"
        dead = _description(host=socket.gethostname(), beat_minutes_ago=0) | {
            "pass": "rank_lift",
            "killed_in": ["census"],
        }
        path.write_text(json.dumps(dead))
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        assert json.loads(path.read_text())["killed_in"] == ["census", "rank_lift"]
        release_cycle_lock(lock)
        again = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(again, CycleLock)
        assert again.died is None
        assert "killed_in" not in json.loads(path.read_text())
        release_cycle_lock(again)

    def test_a_death_between_passes_names_no_pass(self, tmp_path: Path) -> None:
        path = tmp_path / "consolidate.lock"
        path.write_text(json.dumps(_description(host=socket.gethostname(), beat_minutes_ago=0)))
        lock = acquire_cycle_lock(path, timeout_minutes=120)
        assert isinstance(lock, CycleLock)
        assert lock.died is not None
        assert "killed_in" not in json.loads(path.read_text())
        release_cycle_lock(lock)

    @pytest.mark.asyncio
    async def test_scheduled_run_defers_the_pass_and_writes_its_record(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        path = consolidation_mod.cycle_lock_path()
        dead = _description(host=socket.gethostname(), beat_minutes_ago=0) | {"pass": "census"}
        path.write_text(json.dumps(dead))
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "ran"
        assert report.event_id is not None
        census = next(p for p in report.passes if p.name == "census")
        assert census.status == "skipped"
        assert census.detail is not None and "killed during this pass" in census.detail
        consolidation_mod.collect_cards.assert_not_awaited()  # type: ignore[attr-defined]
        # The record is written and the lock released, so the next cycle tries it again.
        assert consolidation_mod._read_description(path) is None
        later = await run_consolidation(db_session)
        assert next(p for p in later.passes if p.name == "census").status == "ran"

    @pytest.mark.asyncio
    async def test_run_started_by_hand_tries_every_pass(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        path = consolidation_mod.cycle_lock_path()
        dead = _description(host=socket.gethostname(), beat_minutes_ago=0) | {"pass": "census"}
        path.write_text(json.dumps(dead))
        report = await run_consolidation(db_session)
        assert next(p for p in report.passes if p.name == "census").status == "ran"


class TestIfDue:
    @pytest.mark.asyncio
    async def test_young_successful_run_skips(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=1))
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "skipped"
        assert report.skip_reason is not None
        assert "not due" in report.skip_reason

    @pytest.mark.asyncio
    async def test_old_run_is_due(self, db_session: AsyncSession, cycle_env: Path) -> None:
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=30))
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "ran"

    @pytest.mark.asyncio
    async def test_failed_run_does_not_satisfy_if_due(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # A young FAILED run does not count as "last successful" — still due.
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=1), failed=True)
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "ran"

    @pytest.mark.asyncio
    async def test_first_run_is_always_due(self, db_session: AsyncSession, cycle_env: Path) -> None:
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "ran"

    @pytest.mark.asyncio
    async def test_audit_event_does_not_satisfy_if_due(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # Correction v1.74.1: `particles audit` writes the same event type but
        # runs none of the cross-session passes — it must not satisfy cadence.
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=1), actor="audit")
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "ran"

    @pytest.mark.asyncio
    async def test_degraded_run_still_satisfies_if_due(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # Deliberate (correction v1.74.1): a disclosed structural-only run
        # counts for cadence, so a key-less setup does not hot-loop hourly.
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=1), degraded=True)
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "skipped"
        assert report.skip_reason is not None
        assert "not due" in report.skip_reason


# ---------------------------------------------------------------------------
# --if-due at a set time
# ---------------------------------------------------------------------------

#: A fixed clock ten minutes after a 11:30 UTC set time.
SLOT = datetime(2026, 11, 26, 11, 30, tzinfo=UTC)
SLOT_NOW = SLOT + timedelta(minutes=10)


@pytest.fixture
def at_set_time(cycle_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    get_config().consolidation.run_at = "11:30"
    monkeypatch.setattr(consolidation_mod, "_utcnow", lambda: SLOT_NOW)


class TestIfDueAtSetTime:
    @pytest.mark.asyncio
    async def test_run_inside_the_claim_window_skips(
        self, db_session: AsyncSession, at_set_time: None
    ) -> None:
        # Started 00:30: inside the 23:30-to-11:30 window, so it served this slot.
        started = SLOT - timedelta(hours=11)
        await _seed_run_event(
            db_session, started_at=started, completed_at=started + timedelta(minutes=40)
        )
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "skipped"
        assert report.skip_reason == (
            "not due: next run at 2026-11-27 11:30 UTC (11:30 UTC, consolidation.run_at)"
        )

    @pytest.mark.asyncio
    async def test_run_before_the_window_is_due_and_records_its_slot(
        self, db_session: AsyncSession, at_set_time: None
    ) -> None:
        # Yesterday's run at the set time: 24 h before, outside the window,
        # even though it completed less than min_interval_hours (20) ago.
        started = SLOT - timedelta(hours=24)
        await _seed_run_event(
            db_session, started_at=started, completed_at=SLOT - timedelta(hours=1)
        )
        report = await run_consolidation(db_session, if_due=True)
        assert report.outcome == "ran"
        assert report.scheduled_slot is not None
        assert report.late_by_seconds is not None
        assert report.next_scheduled_slot == report.scheduled_slot + timedelta(days=1)
        event = await latest_run_event(db_session)
        assert event is not None
        payload = event.payload or {}
        assert payload["scheduled_slot"] == report.scheduled_slot.isoformat()
        assert payload["late_by_seconds"] == round(report.late_by_seconds, 3)

    @pytest.mark.asyncio
    async def test_without_run_at_no_slot_is_recorded(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session, if_due=True)
        assert report.scheduled_slot is None
        event = await latest_run_event(db_session)
        assert event is not None
        assert "scheduled_slot" not in (event.payload or {})

    @pytest.mark.asyncio
    async def test_a_late_census_keeps_its_weekday(
        self, db_session: AsyncSession, at_set_time: None
    ) -> None:
        # The last census was carried by a catch-up 4 h 45 m after its slot a
        # week ago. Counted from the slot it is due now; from its start it is not.
        get_config().consolidation.census.interval_hours = 168
        week_ago = SLOT - timedelta(days=7)
        late = week_ago + timedelta(hours=4, minutes=45)
        await _seed_run_event(
            db_session,
            started_at=late,
            completed_at=late + timedelta(minutes=40),
            scheduled_slot=week_ago,
        )
        report = await run_consolidation(db_session)
        assert _census_pass(report).status == "ran"

    @pytest.mark.asyncio
    async def test_an_early_census_reports_its_start_not_a_later_slot(
        self, db_session: AsyncSession, at_set_time: None
    ) -> None:
        # A census carried by a run six hours before its slot counts from the
        # run's start, so the report never names an instant after the run.
        get_config().consolidation.census.interval_hours = 168
        week_ago = SLOT - timedelta(days=7)
        early = week_ago - timedelta(hours=6)
        await _seed_run_event(
            db_session,
            started_at=early,
            completed_at=early + timedelta(minutes=40),
            scheduled_slot=week_ago,
        )
        report = await run_consolidation(db_session)
        assert report.census_last_ran_at == early

    @pytest.mark.asyncio
    async def test_without_run_at_the_census_counts_from_the_start(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(consolidation_mod, "_utcnow", lambda: SLOT_NOW)
        get_config().consolidation.census.interval_hours = 168
        week_ago = SLOT - timedelta(days=7)
        late = week_ago + timedelta(hours=4, minutes=45)
        await _seed_run_event(
            db_session,
            started_at=late,
            completed_at=late + timedelta(minutes=40),
            scheduled_slot=week_ago,
        )
        report = await run_consolidation(db_session)
        assert _census_pass(report).status == "skipped"


# ---------------------------------------------------------------------------
# Pass composition + ordering (§3)
# ---------------------------------------------------------------------------


class TestPassComposition:
    @pytest.mark.asyncio
    async def test_fixed_pass_order(self, db_session: AsyncSession, cycle_env: Path) -> None:
        report = await run_consolidation(db_session)
        assert [p.name for p in report.passes] == [
            # pass 0.5 — ahead of extract, so a rule file edited today
            # is re-snapshotted, extracted, and reconciled in the SAME run.
            "refresh",
            "extract",
            "embed",
            "validity",  # pass 1c: zero-LLM, after extraction
            "reconcile",
            "reconcile_updates",
            "paraphrases",  # after the update sweep, before re-anchoring
            "reanchor",  # pass 2c: after both sweeps, before the census
            "release",  # pass 2d: after every autonomous retirement of the night
            "restated_links",  # pass 2e: after the retirements, before the census
            "subject_classes",  # the class cache fill, before projection
            "census",
            "disclose",  # pass 3b: zero-LLM, runs whatever the census did
            "stitch",  # pass 3c: zero-LLM, store-wide, every night
            "curation",
            "utility",
            "abstraction",  # pass 5b — skipped (default off) but slotted
            "projection",
            "rank_lift",  # pass 6a: zero-LLM, read-only, every night
            "measure",  # pass 6b: zero-LLM, read-only, every night
            "group_titles",  # pass 6c: last, written off the read path
        ]
        assert report.outcome == "ran"
        assert report.completed_at is not None
        assert report.reconcile_demoted == 2
        # Reconcile's replacement-signal probes are its LLM spend.
        assert next(p for p in report.passes if p.name == "reconcile").llm_calls == 3

    @pytest.mark.asyncio
    async def test_census_counts_and_queue_reuse(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session)
        assert report.card_counts == {
            "contradiction": 1,
            "inconsistency": 1,
            "duplicate_pair": 1,
            "stale": 1,
        }
        assert report.headline_contradictions == 2
        assert report.duplicate_candidate_pairs_total == 1
        # Pass 4 ranks the SAME collection pass 3 paid for: collect_cards ran
        # exactly once and build_curation_queue received cards=..., not None.
        assert consolidation_mod.collect_cards.await_count == 1  # type: ignore[attr-defined]
        queue_kwargs = consolidation_mod.build_curation_queue.call_args.kwargs  # type: ignore[attr-defined]
        assert len(queue_kwargs["cards"]) == 4
        assert report.curation_queue_total == 4
        # the run record points at the collection this run persisted.
        assert report.curation_snapshot_id == "snap-1"
        assert len(report.curation_queue) == 1

    @pytest.mark.asyncio
    async def test_the_queue_total_leaves_out_the_cards_listed_on_request(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # a retirement the engine made is collected and stored, and
        # is not one of the cards the run reports as queued.
        monkeypatch.setattr(
            consolidation_mod,
            "collect_cards",
            AsyncMock(
                return_value=[
                    _card(CardKind.STALE, "p4"),
                    _card(CardKind.DEMOTION, "p5", "p6"),
                ]
            ),
        )
        report = await run_consolidation(db_session)
        assert len(consolidation_mod.build_curation_queue.call_args.kwargs["cards"]) == 2  # type: ignore[attr-defined]
        assert report.curation_queue_total == 1

    @pytest.mark.asyncio
    async def test_the_queue_total_leaves_out_a_subjectless_card_with_no_suggestion(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # such a card is listed only on request, so it is not queued.
        from particles.operations.curation.cards import SuggestedSubject

        suggested = _card(CardKind.NO_SUBJECT, "p7")
        suggested.suggested_subjects = {
            "p7": [SuggestedSubject(name="a.py", token_class="filename", project="k")]
        }
        monkeypatch.setattr(
            consolidation_mod,
            "collect_cards",
            AsyncMock(return_value=[_card(CardKind.NO_SUBJECT, "p8"), suggested]),
        )
        report = await run_consolidation(db_session)
        assert report.curation_queue_total == 1

    @pytest.mark.asyncio
    async def test_projection_runner_injected(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        async def runner() -> dict[str, Any]:
            return {"rendered": 1}

        report = await run_consolidation(db_session, projection_runner=runner)
        assert report.projection == {"rendered": 1}
        assert next(p for p in report.passes if p.name == "projection").status == "ran"

    @pytest.mark.asyncio
    async def test_projection_skip_reason_disclosed(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(
            db_session, projection_skip_reason="agent_memory.projection.enabled is false"
        )
        projection = next(p for p in report.passes if p.name == "projection")
        assert projection.status == "skipped"
        assert projection.detail == "agent_memory.projection.enabled is false"

    @pytest.mark.asyncio
    async def test_pass_failure_continues_and_reports(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            consolidation_mod, "collect_cards", AsyncMock(side_effect=RuntimeError("boom"))
        )

        async def runner() -> dict[str, Any]:
            return {"rendered": 1}

        report = await run_consolidation(db_session, projection_runner=runner)
        census = next(p for p in report.passes if p.name == "census")
        assert census.status == "failed"
        assert census.detail is not None and "boom" in census.detail
        # Curation cannot rank a collection that never happened — disclosed.
        curation = next(p for p in report.passes if p.name == "curation")
        assert curation.status == "skipped"
        # The zero-LLM tail still ran and the run record was still written (§8).
        assert report.projection == {"rendered": 1}
        assert report.failed_passes() == ["census"]
        event = await latest_run_event(db_session)
        assert event is not None
        passes = (event.payload or {})["passes"]
        assert any(str(p["status"]).startswith("failed(") for p in passes)

    @pytest.mark.asyncio
    async def test_lock_released_after_run(self, db_session: AsyncSession, cycle_env: Path) -> None:
        await run_consolidation(db_session)
        assert cycle_env.read_text() == ""  # released: truncated, not unlinked
        again = acquire_cycle_lock(cycle_env, timeout_minutes=120)
        assert isinstance(again, CycleLock)
        release_cycle_lock(again)


# ---------------------------------------------------------------------------
# Degradation disclosure (§6)
# ---------------------------------------------------------------------------


class TestDegradation:
    @pytest.mark.asyncio
    async def test_no_key_degrades_and_discloses(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        report = await run_consolidation(db_session)
        assert report.semantic_degraded is True
        assert report.semantic_degraded_reason == "no API key (structural-only run)"
        extract = next(p for p in report.passes if p.name == "extract")
        assert extract.status == "skipped"
        assert extract.detail is not None and "LLM-priced" in extract.detail
        # Census still ran — structural finders only, no probe control.
        kwargs = consolidation_mod.collect_cards.call_args.kwargs  # type: ignore[attr-defined]
        assert kwargs["semantic"] is False
        assert kwargs["contradiction_probe"] is None
        # The run record discloses the degradation.
        event = await latest_run_event(db_session)
        assert event is not None
        assert (event.payload or {})["semantic_degraded"] is True

    @pytest.mark.asyncio
    async def test_every_run_record_carries_the_rung_counts(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        """§ Acceptance item 4: present on every run, structural-only included."""
        report = await run_consolidation(db_session, structural_only=True)
        event = await latest_run_event(db_session)
        assert event is not None
        assert (event.payload or {})["rungs"] == report.rung_counts == {}

    @pytest.mark.asyncio
    async def test_the_run_record_counts_the_withheld_duplicate_pairs(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """the run record and the snapshot it built carry one count."""
        import numpy as np

        from particles.core.schema import Subject
        from particles.operations.curation import collect

        # cycle_env stubs the collection; this test needs the real finder.
        monkeypatch.setattr(consolidation_mod, "collect_cards", collect.collect_cards)
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        subject = Subject(canonical_name="particles-engine-py", asserted_by="test")
        await insert_subject(db_session, subject)
        for text, head in (("PR #284 was opened.", 0.6), ("PR #288 was opened.", 0.61)):
            particle = _particle(text, datetime(2026, 11, 1, tzinfo=UTC))
            particle.subject_ids = [subject.id]
            vec = np.asarray([head, (1 - head * head) ** 0.5] + [0.0] * 382, dtype=np.float32)
            await insert_particle(db_session, particle, embedding=vec.tolist())
        await db_session.commit()

        report = await run_consolidation(db_session, structural_only=True)
        event = await latest_run_event(db_session)
        assert event is not None
        payload = event.payload or {}
        assert payload["census"]["duplicate_withheld"] == {"identifier_cross@1": 1}
        assert payload["rungs"]["duplicate"]["rungs"]["identifier_cross@1"] == {"different": 1}
        assert report.duplicate_withheld == {"identifier_cross@1": 1}
        # Pass 4 hands the same count to the snapshot it persists.
        persist = consolidation_mod.collect_and_persist.call_args.kwargs  # type: ignore[attr-defined]
        assert persist["withheld"] == {"identifier_cross@1": 1}

    @pytest.mark.asyncio
    async def test_structural_only_flag(self, db_session: AsyncSession, cycle_env: Path) -> None:
        report = await run_consolidation(db_session, structural_only=True)
        assert report.semantic_degraded is True
        assert report.semantic_degraded_reason == "--structural-only"

    @pytest.mark.asyncio
    async def test_structural_only_skips_the_release_pass(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        """the release pass is probe-bearing, so a degraded run skips it."""
        report = await run_consolidation(db_session, structural_only=True)
        release = next(p for p in report.passes if p.name == "release")
        assert release.status == "skipped"
        assert release.detail is not None and "LLM-priced" in release.detail
        assert report.release is None

    @pytest.mark.asyncio
    async def test_structural_only_makes_zero_reconcile_probes(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # Correction v1.74.1: pass 2 is probe-bearing (one semantic_lint call
        # per candidate pair). --structural-only must skip it with a
        # disclosure — never run it probe-less behind a clean bill.
        report = await run_consolidation(db_session, structural_only=True)
        reconcile = next(p for p in report.passes if p.name == "reconcile")
        assert reconcile.status == "skipped"
        assert reconcile.detail is not None and "LLM-priced" in reconcile.detail
        assert reconcile.llm_calls == 0
        assert consolidation_mod.reconcile_supersession.await_count == 0  # type: ignore[attr-defined]
        rendered = render_consolidation_report(report)
        assert "pass skipped: reconcile" in rendered

    @pytest.mark.asyncio
    async def test_no_key_makes_zero_reconcile_probes(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        report = await run_consolidation(db_session)
        reconcile = next(p for p in report.passes if p.name == "reconcile")
        assert reconcile.status == "skipped"
        assert reconcile.llm_calls == 0
        assert consolidation_mod.reconcile_supersession.await_count == 0  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_degraded_render_reads_not_probed(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session, structural_only=True)
        rendered = render_consolidation_report(report)
        assert "not probed this run" in rendered
        assert "contradictions   0" not in rendered  # §6: never a silent "0"
        assert "semantic passes skipped: --structural-only" in rendered

    @pytest.mark.asyncio
    async def test_semantic_run_passes_probe_control(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        await run_consolidation(db_session)
        kwargs = consolidation_mod.collect_cards.call_args.kwargs  # type: ignore[attr-defined]
        assert kwargs["semantic"] is True
        control = kwargs["contradiction_probe"]
        assert control is not None
        assert control.max_probes == 50  # audit.max_contradiction_probes default


# ---------------------------------------------------------------------------
# Delta scope (§4)
# ---------------------------------------------------------------------------


class TestDeltaScope:
    @pytest.mark.asyncio
    async def test_changed_since_watermark(self, db_session: AsyncSession) -> None:
        watermark = NOW - timedelta(days=1)
        old = _particle("old", NOW - timedelta(days=5))
        new = _particle("new", NOW - timedelta(hours=2))
        await insert_particle(db_session, old)
        await insert_particle(db_session, new)
        await db_session.commit()
        changed = await get_particle_ids_changed_since(db_session, watermark)
        assert changed == {new.id}

    @pytest.mark.asyncio
    async def test_retired_since_watermark_counts_as_modified(
        self, db_session: AsyncSession
    ) -> None:
        from particles.core.status import Status, StatusReason
        from particles.store.particle_store import update_particle_status

        watermark = NOW - timedelta(days=1)
        old = _particle("old but retracted today", NOW - timedelta(days=5))
        await insert_particle(db_session, old)
        await db_session.commit()
        await update_particle_status(
            db_session, old.id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        await db_session.commit()
        changed = await get_particle_ids_changed_since(db_session, watermark)
        assert old.id in changed

    @pytest.mark.asyncio
    async def test_first_run_is_store_wide(self, db_session: AsyncSession, cycle_env: Path) -> None:
        report = await run_consolidation(db_session, scope="delta")
        assert report.effective_scope == "store"
        assert report.watermark is None
        control = consolidation_mod.collect_cards.call_args.kwargs["contradiction_probe"]  # type: ignore[attr-defined]
        assert control.scope_particle_ids is None

    @pytest.mark.asyncio
    async def test_delta_run_scopes_to_watermark(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # The watermark is the previous eligible run's STARTED_AT (correction
        # v1.74.1) — the instant the scope is computed from.
        completed = NOW - timedelta(hours=25)
        started = completed - timedelta(minutes=5)
        await _seed_run_event(db_session, completed_at=completed, started_at=started)
        old = _particle("before watermark", NOW - timedelta(days=3))
        new = _particle("after watermark", NOW - timedelta(hours=1))
        await insert_particle(db_session, old)
        await insert_particle(db_session, new)
        await db_session.commit()

        report = await run_consolidation(db_session, scope="delta")
        assert report.effective_scope == "delta"
        assert report.watermark == started
        control = consolidation_mod.collect_cards.call_args.kwargs["contradiction_probe"]  # type: ignore[attr-defined]
        assert control.scope_particle_ids == frozenset({new.id})
        assert report.scope_particle_count == 1

    @pytest.mark.asyncio
    async def test_a_belief_the_embed_pass_fills_is_in_that_runs_scope(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # the embed pass runs before the delta scope is computed,
        # so an old belief it gives a vector is paired by the run that fills it.
        import numpy as np

        from particles import embeddings as ep
        from particles.operations.embed_backfill import run_embed_backfill

        monkeypatch.setattr(consolidation_mod, "run_embed_backfill", run_embed_backfill)
        updates = AsyncMock(return_value={})
        monkeypatch.setattr(consolidation_mod, "reconcile_updates", updates)
        model = MagicMock()
        model.encode = MagicMock(
            side_effect=lambda texts, **_: np.ones((len(texts), 4), dtype=np.float32)
        )
        original = ep._embedding_model
        ep.set_embedding_model(model)
        try:
            started = NOW - timedelta(hours=25)
            await _seed_run_event(
                db_session, completed_at=started + timedelta(minutes=5), started_at=started
            )
            outage = _particle("written while the encoder was down", NOW - timedelta(days=80))
            await insert_particle(db_session, outage)
            await db_session.commit()

            report = await run_consolidation(db_session, scope="delta")
        finally:
            ep.set_embedding_model(original)

        assert _pass(report, "embed").status == "ran"
        assert report.embed is not None and report.embed.filled == 1
        control = consolidation_mod.collect_cards.call_args.kwargs["contradiction_probe"]  # type: ignore[attr-defined]
        assert control.scope_particle_ids == frozenset({outage.id})
        # Pass 2b, the delta-scoped rung 2.5 sweep, reaches it too.
        assert outage.id in updates.call_args.kwargs["scope_ids"]
        events = await list_events(db_session, event_type=OperatorEventType.CONSOLIDATION_RUN)
        assert events[0].payload is not None
        assert events[0].payload["census"]["embed"]["filled"] == 1
        assert "embeddings       filled 1 belief stored without a vector" in (
            render_consolidation_report(report)
        )

    @pytest.mark.asyncio
    async def test_embed_pass_is_skipped_with_the_reason_when_no_encoder_loads(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.embed_backfill import NO_ENCODER, EmbedBackfillReport

        monkeypatch.setattr(
            consolidation_mod,
            "run_embed_backfill",
            AsyncMock(return_value=EmbedBackfillReport(still_missing=3, skipped_reason=NO_ENCODER)),
        )
        report = await run_consolidation(db_session)
        embed = _pass(report, "embed")
        assert embed.status == "skipped"
        assert embed.detail == NO_ENCODER
        assert "3 beliefs without a vector, not filled" in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_embed_pass_off_at_zero(self, db_session: AsyncSession, cycle_env: Path) -> None:
        get_config().consolidation.embed.max_per_run = 0
        report = await run_consolidation(db_session)
        embed = _pass(report, "embed")
        assert embed.status == "skipped"
        assert embed.detail == "consolidation.embed.max_per_run is 0"
        consolidation_mod.run_embed_backfill.assert_not_called()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_validity_pass_dates_a_claim_from_its_prose(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # the prose default runs in the cycle, so a
        # claim stored since the last `particles validity` is dated overnight.
        # Structural-only, since the pass makes no model call.
        from particles.core.schema import ValidKind
        from particles.store.particle_store import get_particle

        dated = _particle("The probe refuted the claim on 2026-08-16.", NOW - timedelta(days=3))
        undated = _particle("The user prefers tea.", NOW - timedelta(days=3))
        await insert_particle(db_session, dated)
        await insert_particle(db_session, undated)
        await db_session.commit()

        report = await run_consolidation(db_session, structural_only=True)

        assert _pass(report, "validity").status == "ran"
        assert _pass(report, "validity").llm_calls == 0
        stored = await get_particle(db_session, dated.id)
        assert stored is not None and stored.valid_from is not None
        assert stored.valid_from.date().isoformat() == "2026-08-16"
        assert stored.valid_kind is ValidKind.EVENT
        left = await get_particle(db_session, undated.id)
        assert left is not None and left.valid_from is None
        assert report.validity is not None
        assert (report.validity.scope, report.validity.set) == (2, 1)
        events = await list_events(db_session, event_type=OperatorEventType.CONSOLIDATION_RUN)
        assert events[0].payload is not None
        validity = events[0].payload["census"]["validity"]
        assert validity["set"] == 1 and validity["by_kind"] == {"EVENT": 1}
        assert validity["census"]["dated"] == 1
        assert (
            "world time       dated 1 of 2 undated or stale claims from their prose, "
            "50.0% of active claims dated"
        ) in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_validity_pass_off_by_config(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        from particles.store.particle_store import get_particle

        get_config().validity_backfill.consolidate = False
        claim = _particle("The probe refuted the claim on 2026-08-16.", NOW - timedelta(days=3))
        await insert_particle(db_session, claim)
        await db_session.commit()

        report = await run_consolidation(db_session)

        validity = _pass(report, "validity")
        assert validity.status == "skipped"
        assert validity.detail == "validity_backfill.consolidate is false"
        assert report.validity is None
        stored = await get_particle(db_session, claim.id)
        assert stored is not None and stored.valid_from is None
        events = await list_events(db_session, event_type=OperatorEventType.CONSOLIDATION_RUN)
        assert events[0].payload is not None
        assert "validity" not in events[0].payload["census"]

    @pytest.mark.asyncio
    async def test_delta_window_opens_at_prior_started_at(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # A particle asserted BETWEEN the prior run's started_at and its
        # completed_at (e.g. a SessionEnd harvest landing mid-cycle) must be
        # in the next run's scope — under the old completed_at basis it was
        # in no run's scope, ever (correction v1.74.1).
        completed = NOW - timedelta(hours=25)
        started = completed - timedelta(minutes=50)
        await _seed_run_event(db_session, completed_at=completed, started_at=started)
        mid_cycle = _particle("landed mid-run", completed - timedelta(minutes=20))
        await insert_particle(db_session, mid_cycle)
        await db_session.commit()

        report = await run_consolidation(db_session, scope="delta")
        assert report.effective_scope == "delta"
        assert report.watermark == started
        control = consolidation_mod.collect_cards.call_args.kwargs["contradiction_probe"]  # type: ignore[attr-defined]
        assert control.scope_particle_ids == frozenset({mid_cycle.id})

    @pytest.mark.asyncio
    async def test_pass1_output_lands_in_same_run_scope(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The scope is computed AFTER pass 1 (correction v1.74.1): a particle
        # extraction just minted self-includes via asserted_at > watermark.
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=25))
        minted = _particle("minted by pass 1", NOW)

        async def fake_extract(session: AsyncSession, report: ConsolidationReport) -> int:
            await insert_particle(session, minted)
            await session.commit()
            report.pending_extracted += 1
            return 1

        monkeypatch.setattr(consolidation_mod, "_pass_extract", fake_extract)
        report = await run_consolidation(db_session, scope="delta")
        assert report.effective_scope == "delta"
        assert report.pending_extracted == 1
        control = consolidation_mod.collect_cards.call_args.kwargs["contradiction_probe"]  # type: ignore[attr-defined]
        assert minted.id in control.scope_particle_ids

    @pytest.mark.asyncio
    async def test_degraded_run_is_not_watermark_eligible(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # A structural-only night must not convert its disclosed "not probed
        # this run" into "never probed" — the watermark stays at the last
        # NON-degraded successful run (correction v1.74.1).
        eligible_completed = NOW - timedelta(hours=50)
        eligible_started = eligible_completed - timedelta(minutes=5)
        await _seed_run_event(db_session, completed_at=eligible_completed)
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=25), degraded=True)

        report = await run_consolidation(db_session, scope="delta")
        assert report.effective_scope == "delta"
        assert report.watermark == eligible_started

    @pytest.mark.asyncio
    async def test_only_degraded_prior_runs_store_wide(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=25), degraded=True)
        report = await run_consolidation(db_session, scope="delta")
        assert report.effective_scope == "store"
        assert report.watermark is None

    @pytest.mark.asyncio
    async def test_audit_event_is_not_watermark_eligible(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # An interactive audit's event stays in the log (delta report) but
        # never becomes the delta watermark (correction v1.74.1).
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=1), actor="audit")
        report = await run_consolidation(db_session, scope="delta")
        assert report.effective_scope == "store"
        assert report.watermark is None

    @pytest.mark.asyncio
    async def test_scope_store_overrides_delta(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=25))
        report = await run_consolidation(db_session, scope="store")
        assert report.effective_scope == "store"
        control = consolidation_mod.collect_cards.call_args.kwargs["contradiction_probe"]  # type: ignore[attr-defined]
        assert control.scope_particle_ids is None


# ---------------------------------------------------------------------------
# Census cadence
# ---------------------------------------------------------------------------


def _census_pass(report: ConsolidationReport) -> Any:
    return next(p for p in report.passes if p.name == "census")


class TestCensusCadence:
    """Pass 3 runs every ``consolidation.census.interval_hours``, not every night."""

    @pytest.fixture(autouse=True)
    def weekly(self, cycle_env: Path) -> None:
        # cycle_env pins the every-run census; these tests pin the default.
        get_config().consolidation.census.interval_hours = 168

    @pytest.mark.asyncio
    async def test_second_run_inside_the_interval_makes_no_census_call(
        self, db_session: AsyncSession
    ) -> None:
        first = await run_consolidation(db_session)
        second = await run_consolidation(db_session)

        assert _census_pass(first).status == "ran"
        census = _census_pass(second)
        assert census.status == "skipped"
        assert census.llm_calls == 0
        # The finders ran once, for the first run only.
        assert consolidation_mod.collect_cards.await_count == 1  # type: ignore[attr-defined]
        assert second.census_skipped is not None
        assert second.census_skipped.startswith("census skipped: last ran ")
        assert "next due " in second.census_skipped
        assert second.census_last_ran_at == first.started_at
        assert second.census_next_due_at == first.started_at + timedelta(hours=168)

        rendered = render_consolidation_report(second)
        assert second.census_skipped in rendered
        assert "pass skipped: census" not in rendered  # said once, in the headline
        # The last census's counts are shown as that census's, never tonight's.
        assert "as of that census: 2 contradictions, 1 duplicate group, 1 stale" in rendered
        assert "contradictions   " not in rendered

        event = await latest_run_event(db_session)
        assert event is not None
        payload = event.payload or {}
        assert payload["census"]["skipped"] == second.census_skipped
        census_entry = next(p for p in payload["passes"] if p["name"] == "census")
        assert census_entry["status"] == f"skipped({second.census_skipped})"
        assert census_entry["llm_calls"] == 0

    @pytest.mark.asyncio
    async def test_a_run_after_the_interval_runs_the_census(self, db_session: AsyncSession) -> None:
        await _seed_run_event(db_session, completed_at=NOW - timedelta(days=8))
        report = await run_consolidation(db_session)
        assert _census_pass(report).status == "ran"
        assert report.census_skipped is None
        assert consolidation_mod.collect_cards.await_count == 1  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_first_run_on_a_store_runs_the_census(self, db_session: AsyncSession) -> None:
        # A nightly record exists, but none of its runs ran the census.
        await _seed_run_event(
            db_session,
            completed_at=NOW - timedelta(hours=2),
            census_status="skipped(consolidation.census.enabled is false)",
        )
        report = await run_consolidation(db_session)
        assert _census_pass(report).status == "ran"
        assert report.census_scope == "store"

    @pytest.mark.asyncio
    async def test_census_window_opens_at_the_last_census_not_the_last_run(
        self, db_session: AsyncSession
    ) -> None:
        # Census eight days ago, then a nightly run that skipped it. The census
        # must probe everything since ITS last run, or the skipped nights'
        # beliefs would never be probed by any census.
        census_started = NOW - timedelta(days=8, minutes=5)
        await _seed_run_event(
            db_session, completed_at=NOW - timedelta(days=8), started_at=census_started
        )
        nightly_started = NOW - timedelta(days=1, minutes=5)
        await _seed_run_event(
            db_session,
            completed_at=NOW - timedelta(days=1),
            started_at=nightly_started,
            census_status="skipped(census skipped: not due)",
        )
        skipped_night = _particle("written on a skipped night", NOW - timedelta(days=4))
        tonight = _particle("written today", NOW - timedelta(hours=1))
        before = _particle("before the last census", NOW - timedelta(days=10))
        for particle in (skipped_night, tonight, before):
            await insert_particle(db_session, particle)
        await db_session.commit()

        report = await run_consolidation(db_session, scope="delta")
        assert report.watermark == nightly_started  # the nightly passes' window
        assert report.census_scope == "delta"
        assert report.census_watermark == census_started
        control = consolidation_mod.collect_cards.call_args.kwargs["contradiction_probe"]  # type: ignore[attr-defined]
        assert control.scope_particle_ids == frozenset({skipped_night.id, tonight.id})
        assert report.census_scope_particle_count == 2
        assert "census scope: delta since the last census" in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_a_degraded_census_does_not_satisfy_the_cadence(
        self, db_session: AsyncSession
    ) -> None:
        # A structural-only census probed nothing, so it is not the last census.
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=2), degraded=True)
        report = await run_consolidation(db_session)
        assert _census_pass(report).status == "ran"

    @pytest.mark.asyncio
    async def test_an_audit_census_does_not_satisfy_the_cadence(
        self, db_session: AsyncSession
    ) -> None:
        # `particles audit` records a census too; it is not this verb's census.
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=2), actor="audit")
        report = await run_consolidation(db_session)
        assert _census_pass(report).status == "ran"

    @pytest.mark.asyncio
    async def test_scope_store_runs_the_census_inside_the_interval(
        self, db_session: AsyncSession
    ) -> None:
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=2))
        report = await run_consolidation(db_session, scope="store")
        assert _census_pass(report).status == "ran"
        assert report.census_scope == "store"

    @pytest.mark.asyncio
    async def test_disabled_never_runs_the_census(self, db_session: AsyncSession) -> None:
        get_config().consolidation.census.enabled = False
        report = await run_consolidation(db_session, scope="store")
        census = _census_pass(report)
        assert census.status == "skipped"
        assert census.detail == "consolidation.census.enabled is false"
        assert consolidation_mod.collect_cards.await_count == 0  # type: ignore[attr-defined]
        # No collection is stored in this fixture, so pass 4 says so.
        curation = next(p for p in report.passes if p.name == "curation")
        assert curation.status == "skipped"
        assert curation.detail is not None and "no card collection is stored" in curation.detail

    @pytest.mark.asyncio
    async def test_structural_only_keeps_its_meaning_on_a_due_night(
        self, db_session: AsyncSession
    ) -> None:
        report = await run_consolidation(db_session, structural_only=True)
        assert _census_pass(report).status == "ran"
        kwargs = consolidation_mod.collect_cards.call_args.kwargs  # type: ignore[attr-defined]
        assert kwargs["semantic"] is False
        assert kwargs["contradiction_probe"] is None

    @pytest.mark.asyncio
    async def test_skipped_night_has_no_deltas_and_the_next_census_compares_with_the_last(
        self, db_session: AsyncSession
    ) -> None:
        await _seed_run_event(
            db_session,
            completed_at=NOW - timedelta(days=8),
            cards={"contradiction": 1, "inconsistency": 0, "stale": 3},
            duplicates_total=6,
        )
        await _seed_run_event(
            db_session,
            completed_at=NOW - timedelta(days=1),
            census_status="skipped(census skipped: not due)",
        )
        report = await run_consolidation(db_session)
        assert _census_pass(report).status == "ran"
        # Compared with the census eight days ago, not the empty skipped night.
        assert report.deltas == {"contradictions": 1, "duplicates": -5, "stale": -2}

        get_config().consolidation.census.interval_hours = 168
        skipped = await run_consolidation(db_session)
        assert skipped.census_skipped is not None
        assert skipped.deltas == {}


class TestQueueOnASkippedCensus:
    """Pass 4 serves the last census's stored cards between censuses."""

    @pytest.mark.asyncio
    async def test_the_queue_still_has_cards_on_a_skipped_run(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.curation import session as session_mod
        from particles.operations.curation import snapshot as snapshot_mod

        get_config().consolidation.census.interval_hours = 168
        # The real snapshot write and queue read, over real ACTIVE beliefs.
        monkeypatch.setattr(
            consolidation_mod, "collect_and_persist", snapshot_mod.collect_and_persist
        )
        monkeypatch.setattr(
            consolidation_mod, "build_curation_queue", session_mod.build_curation_queue
        )
        monkeypatch.setattr(consolidation_mod, "_suppressed_keys", session_mod._suppressed_keys)
        first_belief = _particle("the build uses uv", NOW - timedelta(days=40))
        second_belief = _particle("the build uses uv sync", NOW - timedelta(days=39))
        for particle in (first_belief, second_belief):
            await insert_particle(db_session, particle)
        await db_session.commit()
        monkeypatch.setattr(
            consolidation_mod,
            "collect_cards",
            AsyncMock(
                return_value=[
                    _card(CardKind.STALE, first_belief.id),
                    _card(CardKind.DUPLICATE_PAIR, first_belief.id, second_belief.id),
                ]
            ),
        )

        census_night = await run_consolidation(db_session)
        assert census_night.curation_snapshot_id is not None
        assert census_night.curation_queue

        skipped_night = await run_consolidation(db_session)
        assert _census_pass(skipped_night).status == "skipped"
        assert consolidation_mod.collect_cards.await_count == 1  # type: ignore[attr-defined]
        curation = next(p for p in skipped_night.passes if p.name == "curation")
        assert curation.status == "ran"
        # The same stored collection, ranked live: still the morning's worklist.
        assert skipped_night.curation_snapshot_id == census_night.curation_snapshot_id
        assert skipped_night.curation_snapshot_built_at is not None
        assert skipped_night.curation_queue_total == 2
        assert len(skipped_night.curation_queue) == 2
        rendered = render_consolidation_report(skipped_night)
        assert "Curation queue — top 2 of 2 (from the census of " in rendered

    @pytest.mark.asyncio
    async def test_a_skipped_night_never_collects_live(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        get_config().consolidation.census.interval_hours = 168
        get_config().curation.snapshot_enabled = False
        await _seed_run_event(db_session, completed_at=NOW - timedelta(hours=2))
        report = await run_consolidation(db_session)
        curation = next(p for p in report.passes if p.name == "curation")
        assert curation.status == "skipped"
        assert curation.detail is not None and "snapshot_enabled is false" in curation.detail
        assert consolidation_mod.collect_cards.await_count == 0  # type: ignore[attr-defined]
        assert consolidation_mod.build_curation_queue.await_count == 0  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Pass 2 probe cap (correction v1.74.1 — consolidation.max_reconcile_probes)
# ---------------------------------------------------------------------------


class TestReconcileProbeCap:
    @pytest.mark.asyncio
    async def test_cap_truncates_highest_similarity_first(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numpy as np

        import particles.operations.reconcile as reconcile_mod
        from particles.config import get_config
        from particles.operations.reconcile import reconcile_supersession

        get_config().consolidation.max_reconcile_probes = 2
        get_config().extraction.similarity_threshold = 0.5

        monkeypatch.setattr(
            "particles.operations.version_guard.assert_store_schema_current",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            reconcile_mod,
            "iter_supersession_entry_pairs",
            AsyncMock(return_value=[("sup-e", "sub-e")]),
        )
        sup = _particle("the superseding claim", NOW, entry_id="sup-e")
        subs = [_particle(f"old claim {i}", NOW, entry_id="sub-e") for i in range(4)]
        sims = [0.95, 0.90, 0.85, 0.80]
        with_embeddings = [(sup, np.array([1.0], dtype=np.float32))] + [
            (p, np.array([s], dtype=np.float32)) for p, s in zip(subs, sims, strict=True)
        ]
        monkeypatch.setattr(
            reconcile_mod,
            "load_active_candidates",
            AsyncMock(return_value=with_embeddings),
        )
        monkeypatch.setattr(reconcile_mod, "_cosine", lambda a, b: float(a[0] * b[0]))
        probed_contents: list[str] = []

        async def probe(_a: str, b: str) -> bool | None:
            probed_contents.append(b)
            return False  # "keep both" — the re-probed-every-night shape

        monkeypatch.setattr(reconcile_mod, "_has_contradiction_signal", probe)

        summary = await reconcile_supersession(db_session)
        assert summary["candidate_pairs"] == 4
        assert summary["probed"] == 2  # capped
        assert summary["probe_cap"] == 2
        # The budget went highest-similarity-first (0.95, then 0.90).
        assert probed_contents == ["old claim 0", "old claim 1"]

    def test_capped_update_probe_disclosed_in_report(self) -> None:
        """The one line an operator reads when the update sweep hit its cap."""
        report = ConsolidationReport(
            completed_at=NOW,
            update_candidate_pairs=1002,
            update_probes_run=100,
            update_probe_cap=100,
            update_cap_reached=True,
            update_not_reached=902,
            update_tier_not_reached={"0": 802, "1": 0, "2": 100},
        )
        rendered = render_consolidation_report(report)
        # the pairs left, by tier.
        assert "left by tier: tier 0: 802, tier 2: 100" in rendered
        assert "update probe: 100 of 1,002 pairs probed; cap 100 reached" in rendered
        assert "consolidation.max_update_probes" in rendered
        assert "content cosine, highest first" in rendered

    def test_attribution_declines_show_on_the_update_line(self) -> None:
        """a night that probed nothing says what refused its pairs."""
        report = ConsolidationReport(
            completed_at=NOW,
            update_gathered_pairs=200,
            update_order_declined=200,
            update_attribution_declined=200,
        )
        rendered = render_consolidation_report(report)
        assert "retired 0 replaced claim(s)" in rendered
        assert "200 of 200 gathered pair(s) declined by attribution" in rendered

    def test_uncapped_update_probe_is_silent(self) -> None:
        """Fewer probes than pairs is not by itself a cap: demoted members are skipped."""
        report = ConsolidationReport(
            completed_at=NOW,
            update_candidate_pairs=12,
            update_probes_run=10,
            update_probe_cap=100,
            update_cap_reached=False,
        )
        assert "update probe:" not in render_consolidation_report(report)

    def test_capped_reconcile_probe_disclosed_in_report(self) -> None:
        report = ConsolidationReport(
            completed_at=NOW,
            reconcile_candidate_pairs=9,
            reconcile_probes_run=2,
        )
        rendered = render_consolidation_report(report)
        assert "reconcile probe capped: probed 2 of 9 candidate pairs" in rendered
        assert "consolidation.max_reconcile_probes" in rendered

    def test_census_cap_names_the_run_cap_not_todays_config(self) -> None:
        """The census disclosure names the cap the run recorded (surprise sketch 10).

        The 2026-11 census nights stopped at 200 under a config later raised
        to 10000; a disclosure that re-read the config named the wrong bound.
        """
        get_config().audit.max_contradiction_probes = 10000
        report = ConsolidationReport(
            completed_at=NOW,
            contradiction_candidate_pairs=3_499_948,
            contradiction_probes_run=200,
            contradiction_probe_cap=200,
        )
        rendered = render_consolidation_report(report)
        assert (
            "contradiction probe capped: probed 200 of 3,499,948 candidate pairs "
            "(cap reached: audit.max_contradiction_probes = 200)"
        ) in rendered
        assert "10,000" not in rendered
        assert consolidation_mod._census_payload(report)["contradiction_probe_cap"] == 200

    def test_census_stopped_short_of_its_cap_does_not_blame_the_cap(self) -> None:
        report = ConsolidationReport(
            completed_at=NOW,
            contradiction_candidate_pairs=900,
            contradiction_probes_run=40,
            contradiction_probe_cap=500,
        )
        rendered = render_consolidation_report(report)
        assert "contradiction probe stopped short: probed 40 of 900" in rendered
        assert "before its cap (audit.max_contradiction_probes = 500)" in rendered
        assert "cap reached" not in rendered


# ---------------------------------------------------------------------------
# Pass 4 commits its snapshot
# ---------------------------------------------------------------------------


class TestCurationPassCommits:
    """The 2026-09-29 chain: pass 4 inserted, and the next commit came hours later."""

    @pytest.mark.asyncio
    async def test_the_snapshot_is_committed_when_the_pass_returns(
        self, file_db_session: AsyncSession
    ) -> None:
        from particles.store.curation_snapshot_store import CollectionScope, get_snapshot
        from tests._write_probe import store_accepts_a_writer

        report = ConsolidationReport()
        await consolidation_mod._pass_curation(
            file_db_session, report, [], scope=CollectionScope.STORE, semantic=False
        )

        # Pass 5 starts here, and its first batch wait can last an hour. The
        # insert used to be uncommitted at this point, so a harvest or an
        # operator verb in another process could not write until pass 5
        # committed at its end, and failed with ``database is locked``.
        assert store_accepts_a_writer()
        assert report.curation_snapshot_id is not None
        await file_db_session.rollback()  # a later failure cannot undo it
        assert await get_snapshot(file_db_session, report.curation_snapshot_id) is not None

    @pytest.mark.asyncio
    async def test_the_run_records_the_awake_and_dormant_counts(
        self, file_db_session: AsyncSession
    ) -> None:
        """the reach block rides the run record, per kind."""
        from particles.store.curation_snapshot_store import CollectionScope

        report = ConsolidationReport()
        await consolidation_mod._pass_curation(
            file_db_session, report, [], scope=CollectionScope.STORE, semantic=False
        )
        assert report.curation_reach is not None
        assert report.curation_reach["applied"] is False
        assert report.curation_reach["reason"] == "disabled"
        assert {"awake_by_kind", "dormant_by_kind"} <= report.curation_reach.keys()

        stored = ConsolidationReport()
        await consolidation_mod._pass_curation_stored(file_db_session, stored)
        assert stored.curation_reach == report.curation_reach

    @pytest.mark.asyncio
    async def test_the_census_left_out_claims_reach_the_stored_collection(
        self, file_db_session: AsyncSession
    ) -> None:
        """what pass 3 left off the subject cards, pass 4 stores and counts."""
        from particles.store.curation_snapshot_store import CollectionScope

        report = ConsolidationReport(curation_session_bound_ids=["p-1", "p-2"])
        await consolidation_mod._pass_curation(
            file_db_session, report, [], scope=CollectionScope.STORE, semantic=False
        )
        assert report.curation_session_bound == 2
        from particles.operations.curation import build_curation_queue

        queue = await build_curation_queue(file_db_session)
        assert queue.session_bound_ids == ["p-1", "p-2"]
        # The served count is read live: these ids name no subjectless claim.
        assert queue.session_bound == 0
        stored = ConsolidationReport()
        await consolidation_mod._pass_curation_stored(file_db_session, stored)
        assert stored.curation_session_bound == 0

    def test_the_report_heads_the_queue_with_the_reach_blocks_own_open_count(self) -> None:
        """The awake figure and the open figure beside it come from one set."""
        report = ConsolidationReport(
            curation_queue=["a card"],
            curation_queue_total=60,  # the eligible cards, before the live filter
            curation_reach={"applied": True, "awake": 2, "dormant": 40},
        )
        text = consolidation_mod.render_consolidation_report(report)
        assert "top 1 of 2 awake of 42 open cards" in text

        report.curation_reach = {"applied": False, "awake": 60, "dormant": 0}
        assert "top 1 of 60" in consolidation_mod.render_consolidation_report(report)


# ---------------------------------------------------------------------------
# Pass 5 shared behavioural budget (correction v1.74.1)
# ---------------------------------------------------------------------------


class TestUtilityBudget:
    """Pass 5: one behavioural budget per run, one pooled matcher batch."""

    @staticmethod
    def _sessions(monkeypatch: pytest.MonkeyPatch, n: int, beliefs: int = 45) -> list[Particle]:
        """Stage ``n`` harvested sessions and ``beliefs`` soft ACTIVE beliefs.

        Session ``i``'s transcript names ``run-s{i}``, so a fake matcher can
        answer per session from the prompt alone. ``_BEHAVIOURAL_BATCH`` is 15,
        so 45 beliefs make three full matcher groups per session.
        """
        from types import SimpleNamespace

        get_config().utility.mining.behavioural_matching = True
        get_config().utility.mining.behavioural_candidate_limit = 0  # no pre-filter
        entries = [
            SimpleNamespace(
                entry_id=f"e{i}",
                uri_r=f"claude-code://session/s{i}",
                tags=[],
                deposited_by="claude-code-hook",
            )
            for i in range(n)
        ]
        snaps = {
            f"e{i}": [SimpleNamespace(content_hash=f"h{i}", archive_path="a", captured_at=NOW)]
            for i in range(n)
        }

        async def list_snapshots(_session: object, entry_id: str) -> list[object]:
            return snaps[entry_id]

        monkeypatch.setattr("particles.corpus.store.list_entries", AsyncMock(return_value=entries))
        monkeypatch.setattr("particles.corpus.store.list_snapshots_for_entry", list_snapshots)
        monkeypatch.setattr(
            "particles.corpus.deposit.load_blob",
            lambda h: f"[tool: Bash — run-s{h[1:]}]\n".encode(),
        )
        actives = [
            Particle(
                id=f"p-soft-{i}",
                content=f"Prefer general mechanism number {i}",
                confidence=Confidence(
                    value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT
                ),
                uncertainty_nature=UncertaintyNature.EPISTEMIC,
                asserted_by="test",
                status=Status.ACTIVE,
                provenance=[
                    ProvenanceRef(
                        type=ProvenanceRefType.SOURCE, corpus_entry_id="e1", snapshot_id="s1"
                    )
                ],
            )
            for i in range(beliefs)
        ]
        monkeypatch.setattr(
            consolidation_mod, "get_particles_by_status", AsyncMock(return_value=actives)
        )

        # every staged belief was shown to every session. Read at
        # call time, so a belief a test appends to ``actives`` is shown too.
        async def shown_all(*_a: object, **_k: object) -> Exposure:
            return Exposure(recorded=frozenset(p.id for p in actives))

        monkeypatch.setattr(ExposureReader, "exposure", shown_all)
        return actives

    @staticmethod
    def _reply(prompt: str) -> str:
        """A deterministic matcher: session ``s{i}`` follows guideline ``i % 3 + 1``."""
        import re

        m = re.search(r"run-s(\d+)", prompt)
        assert m is not None
        return f"[{int(m.group(1)) % 3 + 1}]"

    @staticmethod
    async def _events(session: AsyncSession, session_id: str) -> set[tuple[str, str]]:
        from sqlalchemy import select

        from particles.store.utility_store import UtilityEventRow

        rows = await session.execute(
            select(UtilityEventRow.particle_id, UtilityEventRow.match_basis).where(
                UtilityEventRow.session_id == session_id
            )
        )
        return {(pid, basis) for pid, basis in rows.all()}

    @pytest.mark.asyncio
    async def test_n_sessions_make_one_complete_many_call(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._sessions(monkeypatch, 5)
        get_config().utility.mining.max_behavioural_calls = 200
        submissions: list[int] = []

        async def fake_complete_many(
            purpose: str, requests: list[Any], **kwargs: object
        ) -> list[str | None]:
            assert kwargs["latency_tolerant"] is True
            submissions.append(len(requests))
            return [self._reply(r.prompt) for r in requests]

        monkeypatch.setattr("particles.llm.complete_many", fake_complete_many)
        report = ConsolidationReport()
        calls = await consolidation_mod._pass_utility(
            db_session, report, watermark=None, behavioural=True
        )
        assert submissions == [15]  # five sessions x three groups, one submission
        assert calls == 15
        assert report.utility_sessions_mined == 5
        assert report.utility_behavioural == 15  # one guideline per group
        assert report.utility_behavioural_exhausted_after is None

    @pytest.mark.asyncio
    async def test_pooled_results_match_the_per_session_path(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.utility_mining import (
            judge_sessions,
            plan_session_mine,
            record_session_mine,
        )

        actives = self._sessions(monkeypatch, 4)
        get_config().utility.mining.max_behavioural_calls = 200

        async def fake_complete_many(
            purpose: str, requests: list[Any], **kwargs: object
        ) -> list[str | None]:
            return [self._reply(r.prompt) for r in requests]

        monkeypatch.setattr("particles.llm.complete_many", fake_complete_many)
        await consolidation_mod._pass_utility(
            db_session, ConsolidationReport(), watermark=None, behavioural=True
        )
        for i in range(4):
            mine = await plan_session_mine(
                db_session, f"solo-{i}", f"[tool: Bash — run-s{i}]\n", actives
            )
            (replies,) = await judge_sessions([mine], latency_tolerant=True)
            await record_session_mine(db_session, mine, replies)
            await db_session.commit()
            pooled = await self._events(db_session, f"s{i}")
            assert pooled  # the matcher credited something
            assert pooled == await self._events(db_session, f"solo-{i}")

    @pytest.mark.asyncio
    async def test_behavioural_budget_accumulates_across_sessions(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # utility.mining.max_behavioural_calls is a per-RUN cap: with cap 4
        # and two sessions each wanting 3 calls, the run submits 4 requests in
        # entry order (all of s0's, the first of s1's) and discloses exhaustion.
        self._sessions(monkeypatch, 2)
        get_config().utility.mining.max_behavioural_calls = 4
        submitted: list[str] = []

        async def fake_complete_many(
            purpose: str, requests: list[Any], **kwargs: object
        ) -> list[str | None]:
            submitted.extend(r.prompt for r in requests)
            return [self._reply(r.prompt) for r in requests]

        monkeypatch.setattr("particles.llm.complete_many", fake_complete_many)
        report = ConsolidationReport()
        calls = await consolidation_mod._pass_utility(
            db_session, report, watermark=None, behavioural=True
        )
        assert [("run-s0" in p, "run-s1" in p) for p in submitted] == [
            (True, False),
            (True, False),
            (True, False),
            (False, True),
        ]
        assert "mechanism number 0\n" in submitted[3]  # s1's FIRST group was kept
        assert calls == 4
        assert report.utility_behavioural_calls == 4
        assert report.utility_sessions_mined == 2
        assert report.utility_behavioural_exhausted_after == 2
        rendered = render_consolidation_report(report)
        assert "use-judge budget exhausted after 2 of 2 sessions" in rendered
        assert "utility.mining.max_behavioural_calls" in rendered

    @pytest.mark.asyncio
    async def test_a_failed_batch_credits_nothing_in_any_session(
        self,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import logging

        actives = self._sessions(monkeypatch, 3)
        # One belief with a literal token each session's transcript carries.
        actives.append(actives[0].model_copy(update={"id": "p-lit", "content": "Use `run-s`"}))
        get_config().utility.mining.max_behavioural_calls = 200

        async def boom(*a: object, **k: object) -> list[str | None]:
            raise RuntimeError("batch job rejected")

        monkeypatch.setattr("particles.llm.complete_many", boom)
        report = ConsolidationReport()
        with caplog.at_level(logging.INFO, logger="particles.operations.utility_mining"):
            calls = await consolidation_mod._pass_utility(
                db_session, report, watermark=None, behavioural=True
            )
        assert calls == 0
        assert report.utility_behavioural == 0
        assert report.utility_sessions_mined == 3
        # a literal nomination with no ruling records nothing.
        assert report.utility_literal == 0
        for i in range(3):
            assert await self._events(db_session, f"s{i}") == set()
        assert "nothing credited this run for 3 session(s)" in caplog.text

    @pytest.mark.asyncio
    async def test_a_spent_budget_skips_the_judge_and_credits_nothing(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """the judge is skipped, never sent; with no ruling nothing is credited."""
        from particles.llm.spend_budget import SpendBudget, spend_budget

        actives = self._sessions(monkeypatch, 3)
        actives.append(actives[0].model_copy(update={"id": "p-lit", "content": "Use `run-s`"}))
        get_config().utility.mining.max_behavioural_calls = 200
        sent = AsyncMock()
        monkeypatch.setattr("particles.llm.complete_many", sent)

        report = ConsolidationReport()
        with spend_budget(SpendBudget(budget_usd=0.0, spent=lambda: 0.0)):
            calls = await consolidation_mod._pass_utility(
                db_session, report, watermark=None, behavioural=True
            )

        sent.assert_not_awaited()
        assert calls == 0
        assert (report.utility_sessions_mined, report.utility_literal) == (3, 0)
        assert report.utility_behavioural_skipped is not None
        assert report.utility_behavioural_skipped.startswith(
            "spent US$0.00 of US$0.00; pass 16's use judge skipped"
        )

    @pytest.mark.asyncio
    async def test_a_partial_batch_degrades_only_the_unanswered_session(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._sessions(monkeypatch, 2)
        get_config().utility.mining.max_behavioural_calls = 200

        async def fake_complete_many(
            purpose: str, requests: list[Any], **kwargs: object
        ) -> list[str | None]:
            return [None if "run-s1" in r.prompt else self._reply(r.prompt) for r in requests]

        monkeypatch.setattr("particles.llm.complete_many", fake_complete_many)
        report = ConsolidationReport()
        calls = await consolidation_mod._pass_utility(
            db_session, report, watermark=None, behavioural=True
        )
        assert calls == 3  # a dead request costs no budget
        assert len(await self._events(db_session, "s0")) == 3
        assert await self._events(db_session, "s1") == set()

    @pytest.mark.asyncio
    async def test_write_lock_is_not_held_across_the_batch(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._sessions(monkeypatch, 2)
        get_config().utility.mining.max_behavioural_calls = 200
        held = {"now": False, "ever": False}

        @contextlib.asynccontextmanager
        async def fake_write_lock(*a: object, **k: object) -> Any:
            held["now"] = held["ever"] = True
            try:
                yield
            finally:
                held["now"] = False

        async def fake_complete_many(
            purpose: str, requests: list[Any], **kwargs: object
        ) -> list[str | None]:
            assert not held["now"], "the matcher batch ran under the write lock"
            return [self._reply(r.prompt) for r in requests]

        monkeypatch.setattr("particles.db.write_lock", fake_write_lock)
        monkeypatch.setattr("particles.llm.complete_many", fake_complete_many)
        await consolidation_mod._pass_utility(
            db_session, ConsolidationReport(), watermark=None, behavioural=True
        )
        assert held["ever"]  # the writes did take the lock


# ---------------------------------------------------------------------------
# The run record + delta report (§7)
# ---------------------------------------------------------------------------


class TestRunRecord:
    @pytest.mark.asyncio
    async def test_payload_shape(self, db_session: AsyncSession, cycle_env: Path) -> None:
        report = await run_consolidation(db_session)
        event = await latest_run_event(db_session)
        assert event is not None
        assert event.event_id == report.event_id
        assert event.actor == "memory-consolidate"
        payload = event.payload or {}
        assert payload["format"] == 1
        assert payload["store"] == "default"
        assert payload["semantic_degraded"] is False
        assert payload["completed_at"] is not None
        assert set(payload["providers"]) == {
            "extraction",
            "semantic_lint",
            "abstraction",
            "use_judge",
            "group_title",
        }
        assert payload["providers"]["extraction"].startswith("anthropic:")
        # Measured usage rides the run record; the cycle's passes are mocked,
        # so nothing was spent.
        assert payload["llm_usage"] == {
            "rows": [],
            "cost_usd": 0.0,
            "unpriced": [],
            "replayed_cost_usd": 0.0,
        }
        assert report.llm_usage is not None
        assert "LLM usage: no LLM calls." in render_consolidation_report(report)
        pass_names = [p["name"] for p in payload["passes"]]
        assert pass_names == [
            "refresh",
            "extract",
            "embed",
            "validity",
            "reconcile",
            "reconcile_updates",
            "paraphrases",
            "reanchor",
            "release",
            "restated_links",
            "subject_classes",
            "census",
            "disclose",
            "stitch",
            "curation",
            "utility",
            "abstraction",
            "projection",
            "rank_lift",
            "measure",
            "group_titles",
        ]
        for p in payload["passes"]:
            assert "duration_seconds" in p
            assert "llm_calls" in p
            assert p["status"] == "ran" or "(" in p["status"]
        census = payload["census"]
        assert census["cards"] == report.card_counts
        for key in (
            "contradiction_candidate_pairs",
            "contradiction_probes_run",
            "duplicate_candidate_pairs_total",
            "pending_backlog",
            "reconcile_candidate_pairs",
            "reconcile_probes_run",
            "utility_literal",
            "utility_behavioural_calls",
            "utility_behavioural_exhausted_after",
            "curation_queue_total",
        ):
            assert key in census

    @pytest.mark.asyncio
    async def test_update_sweep_cap_in_run_record(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The run record states the update sweep's cap and order.

        The counts plus a pointer to the probe-verdict ledger; the probed
        pairs themselves live there and are not copied into the record.
        """
        monkeypatch.setattr(
            consolidation_mod,
            "reconcile_updates",
            AsyncMock(
                return_value={
                    "demoted": 4,
                    "probed": 100,
                    "update_probed": 9,
                    "candidate_pairs": 1002,
                    "observer_declined": 5,
                    "probe_cap": 100,
                    "cap_reached": True,
                    "not_reached": 902,
                    "tier_not_reached": {"0": 802, "1": 0, "2": 100},
                    "fixed_slot": 1,
                    "previously_cleared": 7,
                    "gathered_pairs": 1305,
                    "order_declined": 291,
                    "attribution_declined": 250,
                }
            ),
        )
        report = await run_consolidation(db_session)
        event = await latest_run_event(db_session)
        assert event is not None
        census = (event.payload or {})["census"]
        assert census["update_candidate_pairs"] == 1002
        assert census["update_probes_run"] == 100
        assert census["update_probe_cap"] == 100
        assert census["update_cap_reached"] is True
        assert census["update_not_reached"] == 902
        from particles.operations.reconcile import UPDATE_PROBE_ORDER

        assert census["update_ordering"] == UPDATE_PROBE_ORDER
        # the per-tier split rides the same record.
        assert census["update_tier_not_reached"] == {"0": 802, "1": 0, "2": 100}
        assert census["update_probe_ledger"] == {
            "table": "probe_verdicts",
            "probe_kind": "update_slot",
            "also": "reconcile_contradiction",
            "keyed_by": "content hash of each claim",
        }
        assert census["update_demoted"] == 4
        assert census["update_fixed_slot"] == 1
        assert census["update_previously_cleared"] == 7
        # what the gather refused before any probe.
        assert census["update_gathered_pairs"] == 1305
        assert census["update_order_declined"] == 291
        assert census["update_attribution_declined"] == 250
        # a gathered pair is declined by either check, cleared or kept.
        assert census["update_observer_declined"] == 5
        assert census["update_gathered_pairs"] == (
            census["update_order_declined"]
            + census["update_observer_declined"]
            + census["update_previously_cleared"]
            + census["update_candidate_pairs"]
        )
        # Both probes count as the pass's LLM spend.
        assert next(p for p in report.passes if p.name == "reconcile_updates").llm_calls == 109
        rendered = render_consolidation_report(report)
        assert "update sweep     retired 4 replaced claim(s)" in rendered
        assert "5 of 1305 gathered pair(s) declined by observer scope" in rendered
        assert "update probe: 100 of 1,002 pairs probed; cap 100 reached" in rendered

    @pytest.mark.asyncio
    async def test_a_starved_sweep_is_recorded_logged_and_reported(
        self,
        db_session: AsyncSession,
        cycle_env: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """the third starved day writes the streak and warns."""
        starved_counts = {
            "update_gathered_pairs": 200,
            "update_order_declined": 200,
            "update_attribution_declined": 200,
        }
        first = NOW - timedelta(days=2)
        for at in (first, NOW - timedelta(days=1)):
            await record_event(
                db_session,
                actor="memory-consolidate",
                event_type=OperatorEventType.CONSOLIDATION_RUN,
                payload={
                    "completed_at": at.isoformat(),
                    "passes": [{"name": "reconcile_updates", "status": "ran"}],
                    "census": starved_counts,
                },
            )
        monkeypatch.setattr(
            consolidation_mod,
            "reconcile_updates",
            AsyncMock(
                return_value={
                    "demoted": 0,
                    "probed": 0,
                    "candidate_pairs": 0,
                    "gathered_pairs": 200,
                    "order_declined": 200,
                    "attribution_declined": 200,
                }
            ),
        )
        with caplog.at_level(logging.WARNING, logger=consolidation_mod.__name__):
            report = await run_consolidation(db_session)
        event = await latest_run_event(db_session)
        assert event is not None
        block = (event.payload or {})["update_starved"]
        assert block["days"] == 3
        assert datetime.fromisoformat(block["since"]) == first
        assert report.update_starved is not None and report.update_starved.days == 3
        assert any("3 days running" in r.getMessage() for r in caplog.records)
        rendered = render_consolidation_report(report)
        assert "update starved   attribution refused every pair" in rendered
        assert "200 of 200 refused by attribution" in rendered

    @pytest.mark.asyncio
    async def test_a_fed_sweep_records_no_streak(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        await run_consolidation(db_session)
        event = await latest_run_event(db_session)
        assert event is not None
        assert "update_starved" not in (event.payload or {})

    @pytest.mark.asyncio
    async def test_delta_report_against_prior_event(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        prior_completed = NOW - timedelta(hours=26)
        await _seed_run_event(
            db_session,
            completed_at=prior_completed,
            cards={"contradiction": 1, "inconsistency": 0, "stale": 3},
            duplicates_total=6,
        )
        report = await run_consolidation(db_session, scope="store")
        # Current census (mocked cards): 2 contradictions, 1 duplicate, 1 stale.
        assert report.previous_run_at == prior_completed
        assert report.deltas == {"contradictions": 1, "duplicates": -5, "stale": -2}
        rendered = render_consolidation_report(report)
        assert "(+1 since the last census)" in rendered
        assert "previous run:" in rendered

    @pytest.mark.asyncio
    async def test_no_duplicates_delta_against_a_record_that_counted_pairs(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        """pairs cannot be restated as groups, so that one run has no delta."""
        await _seed_run_event(
            db_session,
            completed_at=NOW - timedelta(days=1),
            cards={"contradiction": 1, "inconsistency": 0, "stale": 3},
            duplicates_total=6,
            groups_recorded=False,
        )
        report = await run_consolidation(db_session, scope="store")
        assert "duplicates" not in report.deltas
        assert "stale" in report.deltas

    @pytest.mark.asyncio
    async def test_no_contradictions_delta_against_a_pre_0280_record(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        """a prior record that counted conflicts by claim is not comparable."""
        await _seed_run_event(
            db_session,
            completed_at=NOW - timedelta(hours=26),
            cards={"contradiction": 1, "contested": 5, "stale": 3},
            duplicates_total=6,
        )
        report = await run_consolidation(db_session, scope="store")
        assert report.deltas == {"duplicates": -5, "stale": -2}
        assert report.card_counts["inconsistency"] >= 0

    @pytest.mark.asyncio
    async def test_first_run_has_no_deltas(self, db_session: AsyncSession, cycle_env: Path) -> None:
        report = await run_consolidation(db_session)
        assert report.previous_run_at is None
        assert report.deltas == {}
        assert "first recorded run" in render_consolidation_report(report)

    def test_build_run_payload_is_versioned(self) -> None:
        payload = build_run_payload(
            store="default",
            actor="memory-consolidate",
            scope="delta",
            watermark=None,
            started_at=NOW,
            completed_at=NOW,
            semantic_degraded=False,
            semantic_degraded_reason=None,
            providers={},
            passes=[],
            census={},
        )
        assert payload["format"] == 1


# ---------------------------------------------------------------------------
# The audit's recording (§7 — actor: audit)
# ---------------------------------------------------------------------------


class TestClosureMeasurePass:
    """Pass 6b: the closure measure rides every run record."""

    @pytest.mark.asyncio
    async def test_the_run_record_carries_the_measure(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session)
        event = await latest_run_event(db_session)
        assert event is not None
        closure = (event.payload or {})["closure"]
        assert closure["window_start"] is None  # the store's first run
        assert {"active", "contested", "contested_fraction", "autonomous_share"} <= set(closure)
        assert next(p for p in report.passes if p.name == "measure").llm_calls == 0
        assert "  contested        " in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_consecutive_windows_tile(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        first = await run_consolidation(db_session, scope="store")
        second = await run_consolidation(db_session, scope="store")
        assert first.closure is not None and second.closure is not None
        assert second.closure.window_start == first.closure.window_end
        assert second.closure_previous is not None

    @pytest.mark.asyncio
    async def test_the_measure_runs_on_a_structural_only_night(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session, structural_only=True)
        assert next(p for p in report.passes if p.name == "measure").status == "ran"
        assert report.closure is not None

    @pytest.mark.asyncio
    async def test_a_failed_measure_still_writes_the_run_record(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            consolidation_mod, "measure_closure", AsyncMock(side_effect=RuntimeError("boom"))
        )
        report = await run_consolidation(db_session)
        assert report.failed_passes() == ["measure"]
        event = await latest_run_event(db_session)
        assert event is not None and "closure" not in (event.payload or {})


class TestAuditRecording:
    @pytest.mark.asyncio
    async def test_record_audit_run_writes_shared_shape(self, db_session: AsyncSession) -> None:
        from particles.operations.audit import AuditBucket, AuditReport

        audit_report = AuditReport(
            store="default",
            files_audited=2,
            extracted_snapshots=3,
            buckets=[AuditBucket(kind=CardKind.CONTRADICTION, count=4)],
            contradiction_probes_run=7,
            contradiction_candidate_pairs=9,
        )
        await record_audit_run(db_session, audit_report, started_at=NOW)
        await db_session.commit()
        events = await list_events(db_session, event_type=OperatorEventType.CONSOLIDATION_RUN)
        assert len(events) == 1
        event = events[0]
        assert event.actor == "audit"
        payload = event.payload or {}
        assert payload["format"] == 1
        assert payload["census"]["cards"] == {"contradiction": 4}
        assert payload["census"]["contradiction_probes_run"] == 7
        names = {p["name"]: p for p in payload["passes"]}
        assert names["extract"]["status"] == "ran"
        assert names["census"]["llm_calls"] == 7

    @pytest.mark.asyncio
    async def test_run_memory_audit_records_measured_usage(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every completion the census pays for lands on the report and the event."""
        from particles.llm import record_usage
        from particles.llm.usage import purpose_scope
        from particles.operations import audit as audit_mod

        async def _paying_census(*args: object, **kwargs: object) -> list[object]:
            with purpose_scope("semantic_lint"):
                for _ in range(2):
                    record_usage(
                        "anthropic:claude-haiku-4-5", input_tokens=500_000, output_tokens=10_000
                    )
            return []

        monkeypatch.setattr(audit_mod, "collect_cards", _paying_census)
        report = await audit_mod.run_memory_audit(db_session, semantic=True)
        await db_session.commit()
        assert report.llm_usage is not None
        # $1/$5 per MTok: 1M in + 20k out.
        assert report.llm_usage.cost_usd == pytest.approx(1.10)
        events = await list_events(db_session, event_type=OperatorEventType.CONSOLIDATION_RUN)
        [row] = (events[0].payload or {})["llm_usage"]["rows"]
        assert (row["purpose"], row["model"], row["calls"]) == (
            "semantic_lint",
            "claude-haiku-4-5",
            2,
        )
        assert (row["input_tokens"], row["output_tokens"]) == (1_000_000, 20_000)

    @pytest.mark.asyncio
    async def test_run_memory_audit_records_event(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The audit operation itself contributes to the delta chain."""
        from particles.operations import audit as audit_mod

        # audit binds collect_cards at module top — patch its namespace.
        monkeypatch.setattr(audit_mod, "collect_cards", AsyncMock(return_value=[]))
        report = await audit_mod.run_memory_audit(db_session, semantic=False)
        await db_session.commit()
        assert report.semantic_skipped is True
        events = await list_events(db_session, event_type=OperatorEventType.CONSOLIDATION_RUN)
        assert len(events) == 1
        assert events[0].actor == "audit"
        assert (events[0].payload or {})["semantic_degraded"] is True


# ---------------------------------------------------------------------------
# Renderer (§7)
# ---------------------------------------------------------------------------


class TestRenderer:
    def test_capped_probe_disclosed(self) -> None:
        report = ConsolidationReport(
            completed_at=NOW,
            contradiction_candidate_pairs=80,
            contradiction_probes_run=50,
        )
        rendered = render_consolidation_report(report)
        assert "probed 50 of 80 candidate pairs" in rendered

    def test_pending_remainder_disclosed(self) -> None:
        report = ConsolidationReport(
            completed_at=NOW,
            pending_total=15,
            pending_extracted=3,
            pending_remaining=12,
        )
        rendered = render_consolidation_report(report)
        assert "12 remain; the next run continues" in rendered

    def test_pending_line_names_how_long_the_backlog_has_waited(self) -> None:
        report = ConsolidationReport(
            completed_at=NOW,
            pending_total=340,
            pending_extracted=0,
            pending_retry=12,
            pending_remaining=340,
            pending_oldest_at=datetime(2026, 7, 19, tzinfo=UTC),
        )
        rendered = render_consolidation_report(report)
        assert (
            "pending          extracted 0, 12 left for retry "
            "(340 remain, oldest waiting since 2026-07-19; the next run continues)"
        ) in rendered
        payload = consolidation_mod._census_payload(report)
        assert payload["pending_oldest_at"] == "2026-07-19T00:00:00+00:00"
        assert payload["pending_retry"] == 12

    def test_queue_footer(self) -> None:
        report = ConsolidationReport(
            completed_at=NOW,
            curation_queue=['[stale] "The sky is green." — expired'],
            curation_queue_total=12,
        )
        rendered = render_consolidation_report(report)
        assert "Curation queue — top 1 of 12:" in rendered
        assert "Run 'particles curate'" in rendered
        assert "session's moment" not in rendered

    def test_queue_footer_says_how_many_were_not_asked(self) -> None:
        """the claims no subject card asks about, beside the queue."""
        report = ConsolidationReport(
            completed_at=NOW,
            curation_queue=['[stale] "The sky is green." — expired'],
            curation_queue_total=12,
            curation_session_bound=1651,
            curation_session_bound_ids=["p1"],
        )
        rendered = render_consolidation_report(report)
        assert (
            "  1,651 claims that report only their session's moment are not asked for a subject."
        ) in rendered
        entry = consolidation_mod.ConsolidationPass(name="curation", status="ran")
        summary = consolidation_mod._pass_summary(
            report, entry, consolidation_mod._RunProgress(lambda _event: None)
        )
        assert "1651 session-moment claims not asked for a subject" in summary
        payload = consolidation_mod._census_payload(report)
        assert payload["curation_session_bound"] == 1651
        assert "curation_session_bound_ids" not in report.model_dump()

    def test_the_count_is_said_on_a_night_with_no_card(self) -> None:
        """an empty batch still says how many were not asked."""
        report = ConsolidationReport(completed_at=NOW, curation_session_bound=3)
        rendered = render_consolidation_report(report)
        assert "3 claims that report only their session's moment" in rendered


class TestAbstractionPass:
    """pass 5b — gating, wiring, run-record counts, render line."""

    @pytest.mark.asyncio
    async def test_disabled_by_default_skipped_with_disclosure(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session)
        entry = next(p for p in report.passes if p.name == "abstraction")
        assert entry.status == "skipped"
        assert "consolidation.abstraction.enabled" in (entry.detail or "")
        rendered = render_consolidation_report(report)
        assert "pass skipped: abstraction" in rendered

    @pytest.mark.asyncio
    async def test_enabled_pass_runs_and_records(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config
        from particles.operations.abstraction import AbstractionReport, RevalidationCounts

        get_config().consolidation.abstraction.enabled = True
        fake = AbstractionReport(
            mode="propose",
            clusters_found=2,
            candidates_synthesized=1,
            proposed_event_ids=["ev-1"],
            revalidation=RevalidationCounts(checked=2, refreshed_entailed=1, deferred_in_review=1),
            llm_calls=3,
        )
        mock_pass = AsyncMock(return_value=fake)
        monkeypatch.setattr(consolidation_mod, "run_abstraction_pass", mock_pass)

        report = await run_consolidation(db_session)
        entry = next(p for p in report.passes if p.name == "abstraction")
        assert entry.status == "ran"
        assert entry.llm_calls == 3
        assert report.abstraction is fake
        # Pass ordering: after utility, before projection.
        names = [p.name for p in report.passes]
        assert names.index("utility") < names.index("abstraction") < names.index("projection")

        event = await latest_run_event(db_session)
        assert event is not None
        census = (event.payload or {})["census"]
        assert census["abstraction_proposed"] == 1
        assert census["abstraction_clusters"] == 2
        assert census["abstraction_revalidated"] == 1
        assert census["abstraction_deferred_in_review"] == 1

        rendered = render_consolidation_report(report)
        assert "abstraction      1 proposed, 1 revalidated, 1 held for review" in rendered

    @pytest.mark.asyncio
    async def test_semantic_degraded_skips_abstraction(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        get_config().consolidation.abstraction.enabled = True
        report = await run_consolidation(db_session, structural_only=True)
        entry = next(p for p in report.passes if p.name == "abstraction")
        assert entry.status == "skipped"
        assert "LLM-priced" in (entry.detail or "")


# ---------------------------------------------------------------------------
# Pass 0.5 — local-source refresh
# ---------------------------------------------------------------------------


class TestRefreshPass:
    @pytest.mark.asyncio
    async def test_runs_before_extract(self, db_session: AsyncSession, cycle_env: Path) -> None:
        """Ordering is the whole point: a file edited today must reach the
        projection tonight, not three nights from now. Refresh writes the
        PENDING snapshot; extract (next) turns it into beliefs; reconcile
        (after that) sweeps cross-entry."""
        report = await run_consolidation(db_session)
        names = [p.name for p in report.passes]
        assert names.index("refresh") < names.index("extract") < names.index("reconcile")

    @pytest.mark.asyncio
    async def test_runs_on_a_degraded_night(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pass is zero-LLM, so unlike every other semantic pass it still
        runs with no key: a structural-only night must still notice that the
        rules changed."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        report = await run_consolidation(db_session, structural_only=True)

        refresh = next(p for p in report.passes if p.name == "refresh")
        assert refresh.status == "ran"
        assert refresh.llm_calls == 0
        # …while the LLM-priced passes disclose their skip.
        assert report.semantic_degraded is True
        assert next(p for p in report.passes if p.name == "reconcile").status == "skipped"

    @pytest.mark.asyncio
    async def test_disabled_by_config_is_disclosed(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        monkeypatch.setattr(get_config().local_refresh, "enabled", False)
        report = await run_consolidation(db_session)

        refresh = next(p for p in report.passes if p.name == "refresh")
        assert refresh.status == "skipped"
        assert refresh.detail == "local_refresh.enabled is false"

    @pytest.mark.asyncio
    async def test_changed_file_becomes_a_pending_snapshot(
        self,
        db_session: AsyncSession,
        cycle_env: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """End to end through the pass: edit on disk → new PENDING snapshot."""
        # Pass 1 (extract) runs right after refresh and would pick the new
        # snapshot up. Unstubbed, it sent a live extraction call under the
        # fixture's fake key, and the snapshot stayed PENDING only because that
        # call failed. Refresh is the pass under test, so extract is a seam here.
        monkeypatch.setattr(consolidation_mod, "_pass_extract", AsyncMock(return_value=0))
        from particles.config import get_config
        from particles.core.schema import (
            CorpusEntry,
            ExtractionStatus,
            FetchPolicy,
            Mutability,
            Snapshot,
            WarcRecordType,
        )
        from particles.corpus.deposit import sha256
        from particles.corpus.store import (
            SnapshotRow,
            list_snapshots_for_entry,
        )

        # The refresh reads only under allowed roots (security review D2).
        monkeypatch.setattr(get_config().local_refresh, "allowed_roots", [str(tmp_path)])
        rules = tmp_path / "AGENTS.md"
        rules.write_text("the old rule")
        entry = CorpusEntry(
            entry_id=str(uuid.uuid4()),
            source_type="LOCAL_MARKDOWN",
            uri_r=rules.resolve().as_uri(),
            fetch_policy=FetchPolicy.LAZY,
            mutability=Mutability.MUTABLE,
            deposited_by="test",
        )
        db_session.add(local_entry_row(entry))
        snap = Snapshot(
            snapshot_id=str(uuid.uuid4()),
            captured_at=datetime.now(UTC) - timedelta(days=1),
            content_hash=sha256(rules.read_bytes()),
            last_modified=datetime.fromtimestamp(rules.stat().st_mtime, tz=UTC),
            warc_record_type=WarcRecordType.RESPONSE,
            extraction_status=ExtractionStatus.COMPLETE,
        )
        db_session.add(SnapshotRow.from_model(snap, entry.entry_id))
        await db_session.commit()

        rules.write_text("the NEW rule — the old one is forbidden")
        report = await run_consolidation(db_session)

        assert report.refresh_checked == 1
        assert report.refresh_updated == 1
        snapshots = await list_snapshots_for_entry(db_session, entry.entry_id)
        assert len(snapshots) == 2
        newest = max(snapshots, key=lambda s: s.captured_at)
        assert newest.extraction_status == ExtractionStatus.PENDING
        assert "local sources    1 checked, 1 changed" in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_never_policy_entries_are_not_swept(
        self, db_session: AsyncSession, cycle_env: Path, tmp_path: Path
    ) -> None:
        """The opt-in gate: a default local deposit is invisible to the sweep."""
        from particles.core.schema import CorpusEntry, FetchPolicy, Mutability
        from particles.corpus.store import CorpusEntryRow

        f = tmp_path / "notes.md"
        f.write_text("x")
        db_session.add(
            CorpusEntryRow.from_model(
                CorpusEntry(
                    entry_id=str(uuid.uuid4()),
                    source_type="LOCAL_MARKDOWN",
                    uri_r=f.resolve().as_uri(),
                    fetch_policy=FetchPolicy.NEVER,
                    mutability=Mutability.MUTABLE,
                    deposited_by="test",
                )
            )
        )
        await db_session.commit()

        report = await run_consolidation(db_session)
        assert report.refresh_checked == 0


class TestPassExtractPooled:
    """The pooled extract pass: dedupe rule, accounting, fallback."""

    @staticmethod
    def _fake_session_scope(monkeypatch: pytest.MonkeyPatch) -> None:
        """Give each task an inert session so no real engine is touched."""
        from contextlib import asynccontextmanager

        import particles.db as db_mod

        @asynccontextmanager
        async def fake_scope(*args: Any, **kwargs: Any) -> Any:
            yield AsyncMock()

        monkeypatch.setattr(db_mod, "session_scope", fake_scope)

    @pytest.mark.asyncio
    async def test_a_named_store_is_extracted_in_that_store(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Security review 2026-10-25-2, R12: the pooled pass opens the run's own store.

        It opened ``session_scope()`` with no store, so ``memory consolidate
        --store NAME`` extracted the named store's pending snapshots in the
        default store. The audit's proof (test_s3_store_routing.py).
        """
        from contextlib import asynccontextmanager

        import particles.db as db_mod
        from particles.operations import extract as extract_mod

        opened: list[str] = []

        @asynccontextmanager
        async def recording_scope(store: str = "default", **kwargs: Any) -> Any:
            opened.append(store)
            yield AsyncMock()

        async def fake_extract(*args: Any, **kwargs: Any) -> list[Any]:
            return []

        monkeypatch.setattr(db_mod, "session_scope", recording_scope)
        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)
        report = ConsolidationReport(store="memory")
        await consolidation_mod._pass_extract_pooled([("entry-1", "snap-1")], report)
        assert opened == ["memory"]

    @pytest.mark.asyncio
    async def test_one_snapshot_per_entry_and_pool_threading(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.llm import CompletionPool
        from particles.operations import extract as extract_mod

        self._fake_session_scope(monkeypatch)
        seen: list[tuple[str, str]] = []

        async def fake_extract(
            session: Any, entry_id: str, snapshot_id: str, **kwargs: Any
        ) -> list[Any]:
            seen.append((entry_id, snapshot_id))
            assert isinstance(kwargs.get("completion_pool"), CompletionPool)
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        report.pending_total = 3
        batch = [("entry-a", "snap-1"), ("entry-a", "snap-2"), ("entry-b", "snap-3")]
        extracted = await consolidation_mod._pass_extract_pooled(batch, report)

        # entry-a's second pending snapshot stays PENDING for the next run
        # (at most one snapshot per corpus entry per pooled pass).
        assert sorted(seen) == [("entry-a", "snap-1"), ("entry-b", "snap-3")]
        assert extracted == 2
        assert report.pending_extracted == 2
        assert report.pending_failed == 0
        assert report.pending_remaining == 1

    @pytest.mark.asyncio
    async def test_account_level_failure_is_disclosed_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.llm.errors import AccountLevelLLMError
        from particles.operations import extract as extract_mod

        self._fake_session_scope(monkeypatch)

        async def fake_extract(*args: Any, **kwargs: Any) -> list[Any]:
            raise AccountLevelLLMError(RuntimeError("credit balance is too low"))

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        report.pending_total = 2
        batch = [("entry-a", "snap-1"), ("entry-b", "snap-2")]
        extracted = await consolidation_mod._pass_extract_pooled(batch, report)

        # Every parked task fails identically; the serial loop's single break
        # is mirrored as ONE disclosed failure, not one per snapshot.
        assert extracted == 0
        assert report.pending_extracted == 0
        assert report.pending_failed == 1
        assert report.pending_remaining == 2

    @pytest.mark.asyncio
    async def test_per_snapshot_failure_does_not_sink_the_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations import extract as extract_mod

        self._fake_session_scope(monkeypatch)

        async def fake_extract(
            session: Any, entry_id: str, snapshot_id: str, **kwargs: Any
        ) -> list[Any]:
            if entry_id == "entry-bad":
                raise ValueError("malformed blob")
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        report.pending_total = 2
        batch = [("entry-bad", "snap-1"), ("entry-good", "snap-2")]
        extracted = await consolidation_mod._pass_extract_pooled(batch, report)

        assert extracted == 1
        assert report.pending_extracted == 1
        assert report.pending_failed == 1

    @pytest.mark.asyncio
    async def test_a_snapshot_handed_back_pending_is_not_counted_extracted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every LLM call failed, so the pipeline left the snapshot PENDING.

        ``extract_snapshot`` returns normally in that case, and the pass used to
        count every normal return as extracted: the owner's store reported
        "extracted 12" on a night that wrote nothing.
        """
        from particles.operations import extract as extract_mod

        self._fake_session_scope(monkeypatch)

        async def fake_extract(
            session: Any, entry_id: str, snapshot_id: str, **kwargs: Any
        ) -> list[Any]:
            if entry_id == "entry-cut":
                kwargs["outcome_out"].failed_calls = 3
            else:
                kwargs["carry_forward_ids_out"].append("p-carried")
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        report.pending_total = 2
        batch = [("entry-cut", "snap-1"), ("entry-ok", "snap-2")]
        extracted = await consolidation_mod._pass_extract_pooled(batch, report)

        assert extracted == 1
        assert report.pending_extracted == 1
        assert report.pending_retry == 1
        assert report.pending_empty == 0  # the carried-forward one wrote nothing new, rightly
        assert report.pending_remaining == 1
        rendered = render_consolidation_report(report)
        assert "extracted 1, 1 left for retry" in rendered
        assert "1 snapshot(s) left PENDING after failed LLM calls" in rendered
        assert "kept the chunks that answered" not in rendered

    @pytest.mark.asyncio
    async def test_a_completion_with_no_beliefs_is_disclosed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations import extract as extract_mod

        self._fake_session_scope(monkeypatch)

        async def fake_extract(*args: Any, **kwargs: Any) -> list[Any]:
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        report.pending_total = 1
        await consolidation_mod._pass_extract_pooled([("entry-a", "snap-1")], report)

        assert report.pending_extracted == 1
        assert report.pending_empty == 1
        payload = consolidation_mod._census_payload(report)
        assert payload["pending_empty"] == 1
        assert "1 snapshot(s) completed with no beliefs" in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_a_snapshot_superseded_after_listing_leaves_the_remainder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations import extract as extract_mod

        self._fake_session_scope(monkeypatch)

        async def fake_extract(*args: Any, **kwargs: Any) -> list[Any]:
            kwargs["outcome_out"].skipped = "superseded"
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        report.pending_total = 1
        await consolidation_mod._pass_extract_pooled([("entry-a", "snap-1")], report)

        assert report.pending_extracted == 0
        assert report.pending_empty == 0
        assert report.pending_superseded_late == 1
        assert report.pending_remaining == 0

    def test_the_pooled_cap_counts_distinct_entries(self) -> None:
        """Twenty slots bought thirteen extractions a night on the owner's store."""
        from particles.corpus.store import PendingSnapshot

        pending = [
            PendingSnapshot(entry, f"snap-{i}", NOW, 0)
            for i, entry in enumerate(["a", "a", "a", "b", "b", "c", "d"])
        ]

        def chosen(cap: int) -> list[tuple[str, str]]:
            admitted, _ = consolidation_mod._within_metered_share(
                consolidation_mod._entry_heads(pending), cap, {}
            )
            return [(item.entry_id, item.snapshot_id) for item in admitted]

        assert chosen(3) == [("a", "snap-0"), ("b", "snap-3"), ("c", "snap-5")]
        assert len(chosen(20)) == 4

    def test_priority_tags_fill_the_cap_first(self) -> None:
        """Acceptance 4: rule and memory files ahead of the transcript queue."""
        from particles.config import get_config
        from particles.corpus.store import PendingSnapshot

        get_config().consolidation.max_pending_entries = 3
        rule = frozenset({"rule-file", "project:x"})
        memory = frozenset({"memory-file"})
        pending = [
            PendingSnapshot("chat-1", "c1", NOW, 0),
            PendingSnapshot("chat-2", "c2", NOW, 0),
            PendingSnapshot("rules", "r1", NOW, 0, tags=rule),
            PendingSnapshot("chat-3", "c3", NOW, 0),
            PendingSnapshot("memory", "m1", NOW, 0, tags=memory),
        ]

        pooled = consolidation_mod._extract_selection(pending, batching=True)
        serial = consolidation_mod._extract_selection(pending, batching=False)

        assert pooled == [("rules", "r1"), ("memory", "m1"), ("chat-1", "c1")]
        assert serial == pooled

    def test_empty_priority_tags_keeps_the_listing_order(self) -> None:
        """Acceptance 4: ``priority_tags: []`` restores plain longest-owed order."""
        from particles.config import get_config
        from particles.corpus.store import PendingSnapshot

        get_config().consolidation.max_pending_entries = 2
        get_config().consolidation.priority_tags = []
        pending = [
            PendingSnapshot("chat-1", "c1", NOW, 0),
            PendingSnapshot("rules", "r1", NOW, 0, tags=frozenset({"rule-file"})),
        ]

        assert consolidation_mod._extract_selection(pending, batching=True) == [
            ("chat-1", "c1"),
            ("rules", "r1"),
        ]
        assert order_pass_one(pending) == pending

    def test_a_metered_principal_takes_at_most_its_share_in_the_pooled_pass(self) -> None:
        """a later snapshot of a chosen entry never uses the share."""
        from particles.corpus.store import PendingSnapshot

        get_config().consolidation.max_pending_entries = 20
        pending = [
            PendingSnapshot(f"p{i}", f"p{i}-a", NOW, 0, metered_principal="agent:a")
            for i in range(7)
        ]
        # A later snapshot of the first chosen entry.
        pending.insert(1, PendingSnapshot("p0", "p0-b", NOW, 0, metered_principal="agent:a"))
        pending += [PendingSnapshot(f"o{i}", f"o{i}", NOW, 0) for i in range(3)]

        chosen, deferred = consolidation_mod._selection_with_share(pending, batching=True)

        assert [c.entry_id for c in chosen] == ["p0", "p1", "p2", "p3", "p4", "o0", "o1", "o2"]
        assert [d.entry_id for d in deferred] == ["p5", "p6"]
        report = ConsolidationReport()
        consolidation_mod._disclose_metered_deferral(report, deferred)
        assert (report.pending_deferred_metered, report.metered_principals_deferred) == (2, 1)
        assert consolidation_mod._census_payload(report)["pending_deferred_metered"] == 2

    def test_the_serial_pass_counts_each_snapshot_against_the_share(self) -> None:
        from particles.corpus.store import PendingSnapshot

        get_config().consolidation.max_pending_entries = 20
        get_config().consolidation.max_pending_per_metered_principal = 2
        pending = [
            PendingSnapshot("p", f"p-{i}", NOW + timedelta(minutes=i), 0, metered_principal="a")
            for i in range(3)
        ]

        chosen, deferred = consolidation_mod._selection_with_share(pending, batching=False)

        assert [c.snapshot_id for c in chosen] == ["p-0", "p-1"]
        assert [d.snapshot_id for d in deferred] == ["p-2"]

    def test_the_share_holds_in_the_priority_class_and_is_not_work_conserving(self) -> None:
        """Unused slots stay unused: the operator's cap never decides what a key extracts."""
        from particles.corpus.store import PendingSnapshot

        get_config().consolidation.max_pending_entries = 20
        rule = frozenset({"rule-file"})
        pending = [
            PendingSnapshot(f"p{i}", f"p{i}", NOW, 0, tags=rule, metered_principal="agent:a")
            for i in range(8)
        ]
        pending += [
            PendingSnapshot(f"q{i}", f"q{i}", NOW, 0, metered_principal="agent:b") for i in range(8)
        ]

        chosen = consolidation_mod._extract_selection(pending, batching=True)

        assert [e for e, _ in chosen] == [
            "p0",
            "p1",
            "p2",
            "p3",
            "p4",
            "q0",
            "q1",
            "q2",
            "q3",
            "q4",
        ]

    def test_a_share_of_zero_admits_none_of_a_metered_principals_snapshots(self) -> None:
        from particles.corpus.store import PendingSnapshot

        get_config().consolidation.max_pending_per_metered_principal = 0
        pending = [
            PendingSnapshot("p", "p", NOW, 0, metered_principal="agent:a"),
            PendingSnapshot("o", "o", NOW, 0),
        ]
        assert consolidation_mod._extract_selection(pending, batching=True) == [("o", "o")]

    @pytest.mark.asyncio
    async def test_pass_extract_resets_a_stranded_claim_and_extracts_it(
        self, monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
    ) -> None:
        """A claim left IN_PROGRESS by a killed run was invisible to every later night."""
        from particles.config import get_config
        from particles.core.schema import (
            CorpusEntry,
            ExtractionStatus,
            FetchPolicy,
            Mutability,
            Snapshot,
            WarcRecordType,
        )
        from particles.corpus.store import SnapshotRow
        from particles.operations import extract as extract_mod

        get_config().consolidation.extract_batching = False
        entry = CorpusEntry(
            entry_id=str(uuid.uuid4()),
            source_type="LOCAL_MARKDOWN",
            uri_r="file:///tmp/memory/note.md",
            mutability=Mutability.MUTABLE,
            fetch_policy=FetchPolicy.NEVER,
            deposited_by="test",
        )
        db_session.add(local_entry_row(entry))
        snap = Snapshot(
            snapshot_id=str(uuid.uuid4()),
            captured_at=NOW - timedelta(days=60),
            content_hash="c" * 64,
            archive_path="/x",
            extraction_status=ExtractionStatus.IN_PROGRESS,
            warc_record_type=WarcRecordType.RESPONSE,
        )
        row = SnapshotRow.from_model(snap, entry.entry_id)
        row.extraction_started_at = NOW - timedelta(days=55)
        db_session.add(row)
        await db_session.commit()

        calls: list[str] = []

        async def fake_extract(
            session: Any, entry_id: str, snapshot_id: str, **kwargs: Any
        ) -> list[Any]:
            calls.append(snapshot_id)
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        await consolidation_mod._pass_extract(db_session, report)

        assert report.pending_reset_stale == 1
        assert calls == [snap.snapshot_id]
        assert "1 snapshot(s) stranded IN_PROGRESS" in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_pass_extract_collapses_before_it_lists(
        self, monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
    ) -> None:
        """three edits of one MUTABLE file are one night's one extraction.

        Without the collapse, oldest-first plus one snapshot per entry per pooled
        run drains such an entry over three nights, each extracting a generation
        the file no longer holds.
        """
        from particles.config import get_config
        from particles.core.schema import (
            CorpusEntry,
            ExtractionStatus,
            FetchPolicy,
            Mutability,
            Snapshot,
            WarcRecordType,
        )
        from particles.corpus.deposit import save_blob, sha256
        from particles.corpus.store import SnapshotRow
        from particles.operations import extract as extract_mod
        from particles.operations.consolidation import _census_payload

        get_config().consolidation.extract_batching = False
        entry = CorpusEntry(
            entry_id=str(uuid.uuid4()),
            source_type="LOCAL_MARKDOWN",
            uri_r="file:///tmp/MEMORY.md",
            mutability=Mutability.MUTABLE,
            fetch_policy=FetchPolicy.NEVER,
            deposited_by="test",
        )
        db_session.add(local_entry_row(entry))
        snapshot_ids: list[str] = []
        for age in (3, 2, 1):
            content = f"edit {age}".encode()
            snap = Snapshot(
                snapshot_id=str(uuid.uuid4()),
                captured_at=datetime.now(UTC) - timedelta(days=age),
                content_hash=sha256(content),
                archive_path=save_blob(content, sha256(content)),
                extraction_status=ExtractionStatus.PENDING,
                warc_record_type=WarcRecordType.RESPONSE,
            )
            db_session.add(SnapshotRow.from_model(snap, entry.entry_id))
            snapshot_ids.append(snap.snapshot_id)
        await db_session.commit()

        calls: list[tuple[str, Any]] = []

        async def fake_extract(
            session: Any, entry_id: str, snapshot_id: str, **kwargs: Any
        ) -> list[Any]:
            calls.append((snapshot_id, kwargs.get("skip_if_superseded")))
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        report = ConsolidationReport()
        extracted = await consolidation_mod._pass_extract(db_session, report)

        assert calls == [(snapshot_ids[-1], True)]
        assert extracted == 1
        assert report.pending_collapsed == 2
        assert report.pending_total == 1  # the collapsed generations were never owed
        assert _census_payload(report)["pending_collapsed"] == 2

    @pytest.mark.asyncio
    async def test_extract_batching_false_restores_the_serial_loop(
        self, monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
    ) -> None:
        from particles.config import get_config
        from particles.operations import extract as extract_mod

        get_config().consolidation.extract_batching = False
        monkeypatch.setattr(
            consolidation_mod,
            "_pass_extract_pooled",
            AsyncMock(side_effect=AssertionError("pooled path must not run")),
        )
        serial_calls: list[tuple[str, str]] = []

        async def fake_extract(
            session: Any, entry_id: str, snapshot_id: str, **kwargs: Any
        ) -> list[Any]:
            serial_calls.append((entry_id, snapshot_id))
            # The serial loop passes no completion pool.
            assert "completion_pool" not in kwargs
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)

        import particles.corpus.store as corpus_store

        async def fake_pending(session: Any) -> list[corpus_store.PendingSnapshot]:
            return [corpus_store.PendingSnapshot("entry-a", "snap-1", NOW, 0)]

        monkeypatch.setattr(corpus_store, "list_pending_snapshots_for_catchup", fake_pending)

        report = ConsolidationReport()
        extracted = await consolidation_mod._pass_extract(db_session, report)

        assert serial_calls == [("entry-a", "snap-1")]
        assert extracted == 1


# ---------------------------------------------------------------------------
# The second reading on the nightly card path
# ---------------------------------------------------------------------------


class TestNightlySecondReading:
    @pytest.mark.asyncio
    async def test_census_verifies_flags_and_records_the_split(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The nightly census counts confirmed flags, as the interactive audit does."""
        seen: dict[str, Any] = {}

        async def fake_collect(*args: object, **kwargs: Any) -> list[CurationCard]:
            control = kwargs["contradiction_probe"]
            seen["control"] = control
            # What the detector would leave behind: 6 flags, 3 read, 1 kept.
            control.probes_run = 50
            control.flagged = 6
            control.verifications_run = 3
            control.confirmed = 1
            control.unverified = 3
            return [_card(CardKind.CONTRADICTION, "p1")]

        monkeypatch.setattr(consolidation_mod, "collect_cards", fake_collect)
        report = await run_consolidation(db_session)

        control = seen["control"]
        assert control.verify is True
        assert control.latency_tolerant is True
        assert control.max_verifications == 25
        assert report.contradiction_verified is True
        assert (report.contradiction_flagged, report.contradiction_confirmed) == (6, 1)
        # Both the batched probes and the second readings are the pass's spend.
        assert next(p for p in report.passes if p.name == "census").llm_calls == 53
        assert "first pass flagged 6 claim pairs, a second reading confirmed 1, 3 not read" in (
            render_consolidation_report(report)
        )

    @pytest.mark.asyncio
    async def test_verify_off_counts_every_flag(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        monkeypatch.setattr(get_config().audit, "verify_contradictions", False)
        seen: dict[str, Any] = {}

        async def fake_collect(*args: object, **kwargs: Any) -> list[CurationCard]:
            seen["control"] = kwargs["contradiction_probe"]
            return []

        monkeypatch.setattr(consolidation_mod, "collect_cards", fake_collect)
        report = await run_consolidation(db_session)
        assert seen["control"].verify is False
        assert report.contradiction_verified is False
        assert "second reading" not in render_consolidation_report(report)


class TestDisagreementHeadline:
    def test_headline_counts_groups(self) -> None:
        report = ConsolidationReport(
            completed_at=NOW,
            card_counts={"contradiction": 4, "inconsistency": 1},
            contradiction_disagreements=2,
            contradiction_grouped_pairs=4,
        )
        assert report.headline_contradictions == 3

    def test_old_run_record_counts_cards(self) -> None:
        payload = {"census": {"cards": {"contradiction": 4, "inconsistency": 1}}}
        headline = consolidation_mod._headline_from_payload(payload)
        assert headline is not None and headline["contradictions"] == 5
        payload["census"]["contradiction_disagreements"] = 2
        payload["census"]["contradiction_grouped_pairs"] = 4
        headline = consolidation_mod._headline_from_payload(payload)
        assert headline is not None and headline["contradictions"] == 3

    def test_a_pre_0280_record_has_no_contradictions_headline(self) -> None:
        payload = {"census": {"cards": {"contradiction": 4, "contested": 1}}}
        headline = consolidation_mod._headline_from_payload(payload)
        assert headline is not None and "contradictions" not in headline


class TestDisclosePass:
    """Pass 3b: the card swap and the headline that does not move."""

    @pytest.mark.asyncio
    async def test_a_disclosed_pair_swaps_its_card_and_keeps_the_headline(
        self, db_session: Any
    ) -> None:
        from particles.core.contradiction_disclosure import ConfirmedPair
        from particles.operations.consolidation import (
            ConsolidationReport,
            _count_cards,
            _pass_disclose,
        )
        from particles.operations.curation.cards import CardKind, CurationCard
        from tests._observer_scope import belief, generation

        n1 = await generation(db_session, "n1.md", "one", [])
        n2 = await generation(db_session, "n2.md", "two", [])
        a = await belief(db_session, "the endpoint exists", n1)
        b = await belief(db_session, "the endpoint returns not found", n2)
        await db_session.commit()

        card = CurationCard(
            kind=CardKind.CONTRADICTION,
            particle_ids=[a.id],
            diagnostic=f"Semantic contradiction with particle {b.id}: exists vs not found",
        )
        report = ConsolidationReport(
            contradiction_verified=True,
            contradiction_flagged=3,
            contradiction_confirmed=1,
            contradiction_disagreements=1,
            contradiction_grouped_pairs=1,
            contradiction_finding_pairs=[(a.id, b.id, False)],
            contradiction_confirmed_pairs=[
                ConfirmedPair(a=a.id, b=b.id, same_source=False, reason="exists vs not found")
            ],
        )
        _count_cards(report, [card], None)
        before = report.headline_contradictions
        assert before == 1

        cards, covered = await _pass_disclose(
            db_session,
            report,
            [card],
            census_ran=True,
            semantic=True,
            degrade_reason=None,
            actor="memory-consolidate",
            scope_ids=None,
        )

        assert frozenset((a.id, b.id)) in covered
        # the record replaces the pair's CONTRADICTION card with
        # its own conflict card, not one CONTESTED card per claim.
        (conflict,) = cards
        assert conflict.kind is CardKind.INCONSISTENCY
        assert set(conflict.particle_ids) == {a.id, b.id}
        assert report.disclosure is not None and report.disclosure.opened_records == 1
        assert report.disclosure.skipped == {"unconfirmed": 2}
        assert (report.disclosure_open_records, report.contested_census_claims) == (1, 0)
        # One disagreement before, one after: now counted through its record.
        assert report.headline_contradictions == before

    @pytest.mark.asyncio
    async def test_no_census_means_no_mint_but_the_line_says_why(self, db_session: Any) -> None:
        from particles.operations.consolidation import (
            ConsolidationReport,
            _pass_disclose,
            render_disclosure_line,
        )

        report = ConsolidationReport()
        cards, _ = await _pass_disclose(
            db_session,
            report,
            [],
            census_ran=False,
            semantic=False,
            degrade_reason="no API key",
            actor="memory-consolidate",
            scope_ids=None,
        )
        assert cards == []
        assert report.disclosure is not None
        assert render_disclosure_line(report.disclosure) == (
            "  contradiction disclosure: opened none (the census did not run this night); 0 waiting"
        )

    def test_report_line_names_what_opened_and_closed(self) -> None:
        from particles.operations.consolidation import render_disclosure_line
        from particles.operations.contradiction_disclosure import DisclosureReport

        line = render_disclosure_line(
            DisclosureReport(
                cap=10,
                opened=[{"record_ids": ["r1"], "members": 3}],
                closed=[{"cause": "lapsed"}],
            )
        )
        assert line == (
            "  contradiction disclosure: opened 1 inconsistency (3 claims) for the agent "
            "(cap 10); closed 1 whose side is no longer stated; 0 waiting"
        )

    def test_report_line_names_the_rereading(self) -> None:
        from particles.operations.consolidation import render_disclosure_line
        from particles.operations.contradiction_disclosure import DisclosureReport

        line = render_disclosure_line(
            DisclosureReport(
                cap=10,
                closed=[{"cause": "withdrawn"}, {"cause": "withdrawn"}, {"cause": "regrouped"}],
                reread={"read": 3, "confirmed": 1, "withdrawn": 2, "failed": 0, "deferred": 4},
            )
        )
        assert line == (
            "  contradiction disclosure: opened none (cap 10); closed 2 that a re-reading "
            "no longer confirms; regrouped 1; 0 waiting; re-read 3 pair(s) confirmed under "
            "an earlier instruction, withdrew 2, 4 left for a later night "
            "(consolidation.contradiction_disclosure.max_rereadings_per_run)"
        )

    def test_headline_counts_a_census_record_once(self) -> None:
        from particles.operations.consolidation import _contradiction_headline

        # Two probe disagreements, one recorded edge card, and two open records
        # (one extract-time, one census): each record counts once.
        assert _contradiction_headline(3, 2, 2, 2) == 2 + 1 + 2
        # A run record written before the grouping counts cards.
        assert _contradiction_headline(3, 2, None, 0) == 3 + 2


_ONE_CLAIM = (
    '[{"content": "The source states one thing.", '
    '"confidence_value": 0.8, "uncertainty_nature": "EPISTEMIC"}]'
)


@pytest.fixture
async def small_pool_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """A file-backed SQLite store whose pool holds two connections, 0.5 s timeout.

    Yields a deposit helper: ``await deposit(n)`` writes ``n`` distinct notes
    and returns their ``(entry_id, snapshot_id)`` pairs. Embeddings are mocked.
    """
    import functools

    import numpy as np

    import particles._orm_modules  # noqa: F401
    import particles.db as db_mod
    from particles import embeddings as ep
    from particles.config import reset_config
    from particles.corpus.deposit import deposit_file

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'store.db'}")
    monkeypatch.setenv("PARTICLES_BLOB_DIR", str(tmp_path / "blobs"))
    reset_config()
    monkeypatch.setattr(
        db_mod,
        "create_async_engine",
        functools.partial(
            db_mod.create_async_engine, pool_size=2, max_overflow=0, pool_timeout=0.5
        ),
    )
    model = MagicMock()
    model.encode = MagicMock(
        side_effect=lambda texts, **_: np.ones((len(texts), 4), dtype=np.float32)
    )
    original_model = ep._embedding_model
    ep.set_embedding_model(model)
    engine = db_mod.get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(db_mod.Base.metadata.create_all)

    async def deposit(n: int) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        async with db_mod.session_scope() as session:
            for i in range(n):
                path = tmp_path / f"note-{i}.md"
                path.write_text(f"# Note {i}\n\nA distinct note number {i}.\n")
                pairs.append(await deposit_file(session, path))
            await session.commit()
        return pairs

    try:
        yield deposit
    finally:
        ep.set_embedding_model(original_model)
        await engine.dispose()


async def _statuses(batch: list[tuple[str, str]]) -> list[str]:
    from particles.corpus.store import get_entry
    from particles.db import session_scope

    out: list[str] = []
    async with session_scope() as session:
        for entry_id, snapshot_id in batch:
            entry = await get_entry(session, entry_id)
            assert entry is not None
            (snap,) = [s for s in entry.snapshots if s.snapshot_id == snapshot_id]
            out.append(snap.extraction_status.value)
    return out


class TestPooledExtractionHoldsNoConnectionAcrossTheBatch:
    """The 2026-09-27 pool exhaustion: many pooled tasks, few connections, a slow batch.

    Each pooled task used to keep its session's read transaction open while it
    waited on the Message Batches job, so the tasks past the SQLAlchemy pool's
    capacity timed out acquiring a connection (``QueuePool limit … reached``)
    and their snapshots were stranded IN_PROGRESS. The store here pools two
    connections with a half-second timeout, and the batch takes twice that.
    """

    @pytest.mark.asyncio
    async def test_more_tasks_than_connections_with_a_slow_batch(
        self, monkeypatch: pytest.MonkeyPatch, small_pool_store: Any
    ) -> None:
        import asyncio

        from particles.config import get_config
        from particles.llm import CompletionRequest
        from particles.llm import pool as pool_mod

        get_config().consolidation.extract_db_concurrency = 1
        dispatches: list[int] = []

        async def slow_batch(
            purpose: str, requests: list[CompletionRequest], **kwargs: Any
        ) -> tuple[list[str | None], str]:
            dispatches.append(len(requests))
            await asyncio.sleep(1.0)  # twice the pool timeout
            return [_ONE_CLAIM] * len(requests), "anthropic:test-model"

        monkeypatch.setattr(pool_mod, "complete_many_with_provider_model", slow_batch)
        batch = await small_pool_store(6)

        report = ConsolidationReport()
        report.pending_total = len(batch)
        extracted = await consolidation_mod._pass_extract_pooled(batch, report)

        # One merged batch for all six, and nothing timed out on the pool.
        assert dispatches == [6]
        assert report.pending_failed == 0
        assert report.pending_retry == 0
        assert extracted == 6
        assert await _statuses(batch) == ["COMPLETE"] * 6

    @pytest.mark.asyncio
    async def test_a_failure_after_the_batch_leaves_the_snapshot_pending(
        self, monkeypatch: pytest.MonkeyPatch, small_pool_store: Any
    ) -> None:
        """A failure in the apply phase used to strand the snapshot IN_PROGRESS.

        The claim release covered only the LLM call, so the six pool timeouts
        of one night were the six stale claims the next night reset.
        """
        from particles.ingest import pipeline as pipeline_mod
        from particles.llm import CompletionRequest
        from particles.llm import pool as pool_mod

        async def batch_reply(
            purpose: str, requests: list[CompletionRequest], **kwargs: Any
        ) -> tuple[list[str | None], str]:
            return [_ONE_CLAIM] * len(requests), "anthropic:test-model"

        monkeypatch.setattr(pool_mod, "complete_many_with_provider_model", batch_reply)
        batch = await small_pool_store(2)
        doomed_entry = batch[0][0]
        real_load = pipeline_mod.get_active_particles_for_entry

        async def failing_load(session: Any, entry_id: str) -> Any:
            if entry_id == doomed_entry:
                raise RuntimeError("the store went away")
            return await real_load(session, entry_id)

        monkeypatch.setattr(pipeline_mod, "get_active_particles_for_entry", failing_load)

        report = ConsolidationReport()
        report.pending_total = len(batch)
        await consolidation_mod._pass_extract_pooled(batch, report)

        assert report.pending_failed == 1
        assert report.pending_extracted == 1
        assert report.pending_remaining == 1
        assert await _statuses(batch) == ["PENDING", "COMPLETE"]


# ---------------------------------------------------------------------------
# The run-level batch-wait budget
# ---------------------------------------------------------------------------


class TestBatchWaitBudget:
    @pytest.mark.asyncio
    async def test_a_spent_budget_is_disclosed_per_pass_and_in_the_run_record(
        self,
        db_session: AsyncSession,
        cycle_env: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An extract batch that eats the budget sends the census set sequential, said twice.

        The census still runs and still computes the same thing; the pass
        reads ``ran`` with a clause, the record carries a ``batch_wait`` object
        naming where the budget ran out, and the night is not degraded.
        """
        from types import SimpleNamespace

        import anthropic

        from particles import llm
        from particles.config import get_config
        from particles.llm import CompletionRequest
        from particles.llm.batch_budget import current_batch_wait_budget

        async def fake_extract(session: AsyncSession, report: ConsolidationReport) -> int:
            budget = current_batch_wait_budget()
            assert budget is not None
            # The pooled extraction batch waited out the whole budget.
            budget.charge(3500, requests=12, cut_short=True)
            # The cut batch ended in its grace with 9 of 12 answered.
            budget.record_cancellation(kept=9, rerun=0, lost=3)
            return 12

        cards = consolidation_mod.collect_cards.return_value  # type: ignore[attr-defined]

        async def census_that_probes(*_a: object, **_kw: object) -> list[CurationCard]:
            probes = [CompletionRequest(prompt=f"pair {i}") for i in range(4)]
            await llm.complete_many("semantic_lint", probes, max_tokens=10, latency_tolerant=True)
            return list(cards)

        client = MagicMock(spec=anthropic.Anthropic)
        client.messages.create.side_effect = [
            SimpleNamespace(content=[SimpleNamespace(text="no")], stop_reason="end_turn")
            for _ in range(4)
        ]
        monkeypatch.setattr(consolidation_mod, "_pass_extract", fake_extract)
        consolidation_mod.collect_cards.side_effect = census_that_probes  # type: ignore[attr-defined]
        get_config().llm.batch.min_requests = 2
        llm.set_client(client)
        try:
            report = await run_consolidation(db_session, scope="store")
        finally:
            llm.set_client(None)

        client.messages.batches.create.assert_not_called()
        assert client.messages.create.call_count == 4
        passes = {p.name: p for p in report.passes}
        assert passes["extract"].batch_wait == (
            "1 batch(es) cut short by the batch-wait budget; "
            "1 batch(es) cancelled (9 kept, 0 re-run, 3 unavailable)"
        )
        assert passes["census"].status == "ran"
        assert passes["census"].batch_wait == (
            "batch-wait budget spent: 1 set(s), 4 request(s) sequential at full price"
        )
        assert report.batch_wait is not None
        assert report.batch_wait.exhausted_in_pass == "extract"
        assert report.batch_wait.sequential_requests == 4
        assert report.semantic_degraded is False
        rendered = render_consolidation_report(report)
        assert "batch-wait budget: waited 3500s of 3600s, spent during extract" in rendered
        assert "1 cancelled (9 request(s) kept, 0 re-run, 3 unavailable)" in rendered

        event = await latest_run_event(db_session)
        assert event is not None and event.payload is not None
        assert event.payload["batch_wait"]["exhausted_in_pass"] == "extract"
        assert event.payload["batch_wait"]["cut_short_requests"] == 12
        assert event.payload["batch_wait"]["cancelled_batches"] == 1
        assert event.payload["batch_wait"]["cancelled_kept"] == 9
        assert event.payload["batch_wait"]["cancelled_lost"] == 3
        recorded = {p["name"]: p for p in event.payload["passes"]}
        assert recorded["census"]["status"] == "ran"
        assert "sequential at full price" in recorded["census"]["batch_wait"]
        assert "batch_wait" not in recorded["curation"]
        assert event.payload["semantic_degraded"] is False

    @pytest.mark.asyncio
    async def test_a_night_inside_the_budget_moves_nothing(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session, scope="store")
        assert report.batch_wait is not None
        assert not report.batch_wait.moved_work
        assert all(p.batch_wait is None for p in report.passes)
        assert "batch-wait budget" not in render_consolidation_report(report)


# ---------------------------------------------------------------------------
# Progress events
# ---------------------------------------------------------------------------


class TestProgressEvents:
    """The cycle reports each pass's start, counter, batch wait and end; it never prints."""

    @pytest.mark.asyncio
    async def test_every_pass_starts_and_ends_in_order(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        from particles.core.progress import ProgressEvent
        from particles.operations.consolidation import PASS_ORDER, PassEnded

        events: list[ProgressEvent] = []
        report = await run_consolidation(db_session, on_progress=events.append)

        ended = [e for e in events if isinstance(e, PassEnded)]
        assert [e.label for e in ended] == [p.name for p in report.passes]
        assert [e.label for e in ended] == [n for n in PASS_ORDER if n in {e.label for e in ended}]
        for e in ended:
            assert e.total == len(PASS_ORDER)
            assert e.done == PASS_ORDER.index(e.label) + 1
        started = [e for e in events if e.phase == "pass"]
        assert [e.label for e in started] == [
            p.name for p in report.passes if p.status != "skipped"
        ]
        census = next(e for e in ended if e.label == "census")
        assert census.outcome == "ok"
        assert "contradiction" in census.summary
        assert "1 duplicate group" in census.summary

    @pytest.mark.asyncio
    async def test_the_report_is_the_same_with_or_without_a_callback(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        # Store scope both times, so the second run is not delta-scoped by the first.
        silent = await run_consolidation(db_session, scope="store")
        watched = await run_consolidation(db_session, scope="store", on_progress=lambda _e: None)

        # The second run's last census is the first run.
        volatile = {
            "started_at",
            "completed_at",
            "event_id",
            "previous_run_at",
            "deltas",
            "census_last_ran_at",
            "census_next_due_at",
        }
        a = silent.model_dump(exclude=volatile)
        b = watched.model_dump(exclude=volatile)
        for passes in (a["passes"], b["passes"]):
            for entry in passes:
                entry.pop("duration_seconds")
        # Each run's measure window opens where the previous one closed.
        for dumped in (a, b):
            dumped["closure"].pop("window_start")
            dumped["closure"].pop("window_end")
            # The second run compares with the first run's monitor reading.
            dumped["rank_lift"].pop("baseline")
            # Each run keys its snapshot by its own start and times itself;
            # the second run compares with the first's snapshot.
            for key in ("run_id", "structural_seconds", "pass_seconds", "candidate_seconds"):
                dumped["stitch"].pop(key)
                dumped["graph"].pop(key, None)
            dumped["graph"].pop("left_main_body")
            if dumped["graph"].get("stitch"):
                dumped["graph"]["stitch"].pop("candidate_seconds")
        assert a == b

    @pytest.mark.asyncio
    async def test_a_raising_callback_never_fails_the_cycle(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        def _boom(_event: object) -> None:
            raise RuntimeError("terminal went away")

        report = await run_consolidation(db_session, on_progress=_boom)
        assert report.outcome == "ran"
        assert report.failed_passes() == []

    @pytest.mark.asyncio
    async def test_the_pooled_extract_counter_advances(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.core.progress import ProgressEvent
        from particles.operations import extract as extract_mod

        TestPassExtractPooled._fake_session_scope(monkeypatch)

        async def fake_extract(*args: Any, **kwargs: Any) -> list[Any]:
            return []

        monkeypatch.setattr(extract_mod, "extract_snapshot", fake_extract)
        events: list[ProgressEvent] = []
        token = consolidation_mod._active_progress.set(
            consolidation_mod._RunProgress(events.append)
        )
        try:
            await consolidation_mod._pass_extract_pooled(
                [("entry-a", "snap-1"), ("entry-b", "snap-2")], ConsolidationReport()
            )
        finally:
            consolidation_mod._active_progress.reset(token)

        counts = [(e.done, e.total, e.label) for e in events if e.phase == "extract"]
        assert counts == [(0, 2, "snapshots"), (1, 2, "snapshots"), (2, 2, "snapshots")]

    @pytest.mark.asyncio
    async def test_a_failed_pass_and_a_degraded_extract_are_marked(self) -> None:
        from particles.core.progress import ProgressEvent
        from particles.operations.consolidation import PassEnded

        events: list[ProgressEvent] = []
        progress = consolidation_mod._RunProgress(events.append)
        token = consolidation_mod._active_progress.set(progress)
        session = AsyncMock()
        report = ConsolidationReport()
        try:

            async def _fails() -> int:
                raise RuntimeError("provider down")

            async def _extract() -> int:
                consolidation_mod._count("extract", 20, 20, "snapshots")
                report.pending_retry = 20
                return 0

            await consolidation_mod._run_pass(session, report, "census", _fails)
            await consolidation_mod._run_pass(session, report, "extract", _extract)
            consolidation_mod._skip(report, "reconcile", "reconciliation is off")
        finally:
            consolidation_mod._active_progress.reset(token)

        ended = [e for e in events if isinstance(e, PassEnded)]
        assert [(e.label, e.outcome) for e in ended] == [
            ("census", "failed"),
            ("extract", "degraded"),
            ("reconcile", "skipped"),
        ]
        assert "provider down" in ended[0].summary
        assert ended[1].summary.startswith("0 of 20 extracted, 20 left for retry")
        assert ended[2].summary == "reconciliation is off"

    def test_a_pending_batch_publishes_its_wait_and_the_budget_left(self) -> None:
        from particles.core.progress import ProgressEvent
        from particles.llm.batch_budget import BatchWaitBudget
        from particles.operations.consolidation import BatchWaiting

        events: list[ProgressEvent] = []
        budget = BatchWaitBudget(budget_seconds=3600, min_remaining_seconds=300)
        budget.pass_name = "extract"
        budget.on_wait = consolidation_mod._batch_wait_publisher(
            consolidation_mod._RunProgress(events.append)
        )
        token = budget.begin_wait(3600)
        budget.end_wait(token)

        waits = [e for e in events if isinstance(e, BatchWaiting)]
        assert waits[0].total == 3600
        assert waits[0].label == "extract"
        assert 3590 < waits[0].budget_left_seconds <= 3600
        assert waits[0].budget_seconds == 3600
        assert waits[-1].total == 0  # closed: nothing pending


# ---------------------------------------------------------------------------
# The dollar budget
# ---------------------------------------------------------------------------


def _pass(report: ConsolidationReport, name: str) -> Any:
    return next(p for p in report.passes if p.name == name)


async def _projection() -> dict[str, Any]:
    return {"rendered": 1}


class TestSpendBudget:
    """``consolidation.budget_usd``: a pass that would pass it is skipped and disclosed."""

    @pytest.fixture
    def haiku_probes(self) -> None:
        # claude-haiku-4-5 lists at $1 / $5 per MTok: one probe at the audit's
        # figures (350 in, 250 out) is US$0.0016.
        from particles.config import ProviderSelection

        llm = get_config().llm
        for purpose in ("semantic_lint", "verification"):
            setattr(llm, purpose, ProviderSelection(provider="anthropic", model="claude-haiku-4-5"))

    @pytest.mark.asyncio
    async def test_unbounded_by_default_and_the_spend_is_still_recorded(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        report = await run_consolidation(db_session)
        assert report.budget is not None
        assert report.budget.budget_usd is None
        assert not report.budget.limited
        assert _pass(report, "reconcile").status == "ran"
        event = await latest_run_event(db_session)
        assert event is not None
        budget = (event.payload or {})["budget"]
        assert budget["budget_usd"] is None
        assert budget["spent_usd"] == 0.0
        assert budget["limited"] is False
        assert "spend budget" not in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_a_spent_budget_skips_the_llm_passes_and_runs_the_rest(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        get_config().consolidation.budget_usd = 0.0
        monkeypatch.setattr(
            consolidation_mod, "count_supersession_candidates", AsyncMock(return_value=5)
        )
        report = await run_consolidation(db_session, projection_runner=_projection)

        reconcile = _pass(report, "reconcile")
        assert reconcile.status == "skipped"
        assert reconcile.detail is not None
        assert reconcile.detail.startswith("spent US$0.00 of US$0.00; pass 5 skipped")
        assert reconcile.detail.endswith("(consolidation.budget_usd)")
        assert consolidation_mod.reconcile_supersession.await_count == 0  # type: ignore[attr-defined]

        # The census still ran, structurally: its probe is the skipped part.
        assert _pass(report, "census").status == "ran"
        kwargs = consolidation_mod.collect_cards.call_args.kwargs  # type: ignore[attr-defined]
        assert kwargs["semantic"] is False
        assert kwargs["contradiction_probe"] is None
        assert report.census_probe_skipped is not None
        assert "pass 12's contradiction probe skipped" in report.census_probe_skipped

        # The zero-LLM passes are never budgeted.
        for name in ("disclose", "curation", "projection"):
            assert _pass(report, name).status == "ran", name

        assert report.budget is not None
        assert report.budget.skipped_passes == ["reconcile", "census (contradiction probe)"]
        assert report.budget.limited
        rendered = render_consolidation_report(report)
        assert (
            "spend budget: spent US$0.00 of US$0.00 (consolidation.budget_usd); "
            "skipped reconcile, census (contradiction probe)"
        ) in rendered
        assert "contradictions   not probed this run (spent US$0.00 of US$0.00" in rendered
        assert "pass skipped: reconcile — spent US$0.00 of US$0.00" in rendered

    @pytest.mark.asyncio
    async def test_the_record_carries_the_budget_and_withholds_the_watermark(
        self, db_session: AsyncSession, cycle_env: Path
    ) -> None:
        """A run that left LLM work undone satisfies cadence, but not the delta watermark."""
        get_config().consolidation.budget_usd = 0.0
        await run_consolidation(db_session)

        event = await latest_run_event(db_session)
        assert event is not None
        budget = (event.payload or {})["budget"]
        assert budget["budget_usd"] == 0.0
        assert budget["limited"] is True
        assert budget["skipped_passes"] == ["census (contradiction probe)"]
        assert await latest_run_event(db_session, successful_only=True) is not None
        assert (
            await latest_run_event(db_session, successful_only=True, exclude_degraded=True) is None
        )

    @pytest.mark.asyncio
    async def test_a_pass_whose_estimate_would_pass_the_budget_is_skipped(
        self,
        db_session: AsyncSession,
        cycle_env: Path,
        monkeypatch: pytest.MonkeyPatch,
        haiku_probes: None,
    ) -> None:
        # 50 candidate pairs at the default cap of 50: US$0.08, over a US$0.05 budget.
        get_config().consolidation.budget_usd = 0.05
        monkeypatch.setattr(
            consolidation_mod, "count_supersession_candidates", AsyncMock(return_value=80)
        )
        report = await run_consolidation(db_session)

        reconcile = _pass(report, "reconcile")
        assert reconcile.status == "skipped"
        assert reconcile.detail == (
            "spent US$0.00 of US$0.05; pass 5 skipped (estimated US$0.08 for 50 LLM calls "
            "at list price) (consolidation.budget_usd)"
        )

    @pytest.mark.asyncio
    async def test_a_budget_that_fits_runs_every_pass_with_the_budget_in_scope(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.llm.spend_budget import current_spend_budget

        get_config().consolidation.budget_usd = 100.0
        monkeypatch.setattr(
            consolidation_mod, "count_supersession_candidates", AsyncMock(return_value=5)
        )
        seen: list[tuple[float, str | None]] = []

        async def reconcile(_session: AsyncSession) -> dict[str, object]:
            budget = current_spend_budget()
            assert budget is not None
            seen.append((budget.budget_usd, budget.pass_name))
            return {"demoted": 0, "probed": 5, "candidate_pairs": 5}

        monkeypatch.setattr(consolidation_mod, "reconcile_supersession", reconcile)
        report = await run_consolidation(db_session)

        # The batch adapter sees the run's budget, labelled with the pass in flight.
        assert seen == [(100.0, "reconcile")]
        assert _pass(report, "reconcile").status == "ran"
        assert consolidation_mod.collect_cards.call_args.kwargs["semantic"] is True  # type: ignore[attr-defined]
        assert report.budget is not None and not report.budget.limited
        assert "spend budget: spent US$0.00 of US$100" in render_consolidation_report(report)


class TestBudgetAndCensusCadence:
    """A census counts toward its cadence only when its own probe ran in full."""

    @staticmethod
    async def _run(session: AsyncSession, budget: dict[str, Any] | None) -> None:
        payload: dict[str, Any] = {
            "format": 1,
            "actor": "memory-consolidate",
            "started_at": (NOW - timedelta(hours=1)).isoformat(),
            "completed_at": NOW.isoformat(),
            "semantic_degraded": False,
            "passes": [{"name": "census", "status": "ran"}],
            "census": {"cards": {}},
        }
        if budget is not None:
            payload["budget"] = budget
        await record_event(
            session,
            actor="memory-consolidate",
            event_type=OperatorEventType.CONSOLIDATION_RUN,
            payload=payload,
        )
        await session.commit()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("budget", "counts"),
        [
            (None, True),
            ({"limited": True, "skipped_passes": ["reconcile"], "skipped_requests": 0}, True),
            (
                {
                    "limited": True,
                    "skipped_passes": ["census (contradiction probe)"],
                    "skipped_requests": 0,
                },
                False,
            ),
            ({"limited": True, "skipped_passes": [], "skipped_requests": 4}, False),
        ],
    )
    async def test_which_budgeted_runs_satisfy_the_cadence(
        self, db_session: AsyncSession, budget: dict[str, Any] | None, counts: bool
    ) -> None:
        from particles.operations.consolidation import latest_census_event

        await self._run(db_session, budget)
        found = await latest_census_event(db_session, actor="memory-consolidate")
        assert (found is not None) is counts


class TestPartialReadCounts:
    """A kept partial read and a waiting snapshot are counted and named."""

    def test_a_kept_partial_read_counts_as_retry_and_partial(self) -> None:
        from particles.ingest.pipeline import SnapshotOutcome

        report = ConsolidationReport()
        outcome = SnapshotOutcome(failed_calls=1, kept_calls=3, rebilled_calls=1)
        consolidation_mod._record_extraction(
            report, "entry-1", "snap-1", [], consolidation_mod._SnapshotRun(outcome=outcome)
        )
        assert (report.pending_retry, report.pending_partial, report.pending_extracted) == (
            1,
            1,
            0,
        )
        rendered = render_consolidation_report(report)
        assert "1 kept part of their read" in rendered
        assert "1 of them kept the chunks that answered" in rendered

    def test_a_waiting_snapshot_is_counted_and_not_retried(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from particles.ingest.pipeline import SnapshotOutcome

        report = ConsolidationReport()
        outcome = SnapshotOutcome(skipped="waiting", waiting_on="held-snap", waiting_on_failed=True)
        with caplog.at_level("WARNING"):
            consolidation_mod._record_extraction(
                report, "entry-1", "snap-2", [], consolidation_mod._SnapshotRun(outcome=outcome)
            )
        assert (report.pending_waiting, report.pending_retry) == (1, 0)
        assert "FAILED snapshot holding a partial whole read" in caplog.text
        assert "restore the blob" in caplog.text
        assert "1 snapshot(s) wait on an earlier snapshot" in render_consolidation_report(report)


class TestRevisionSettledCount:
    """A revision pair settled by the generation is counted per run."""

    def test_the_run_record_counts_settled_pairs(self) -> None:
        from particles.ingest.pipeline import SnapshotOutcome

        report = ConsolidationReport()
        for settled in (2, 0, 1):
            consolidation_mod._record_extraction(
                report,
                "entry-1",
                "snap-1",
                [object()],
                consolidation_mod._SnapshotRun(outcome=SnapshotOutcome(revision_settled=settled)),
            )
        assert report.pending_revision_settled == 3
        assert consolidation_mod._census_payload(report)["pending_revision_settled"] == 3
        assert "3 revision pair(s) settled" in render_consolidation_report(report)


def _declared_counters() -> list[Any]:
    """Every ``_Counter`` the module declares, alone or in a table."""
    counters: list[Any] = []
    for value in vars(consolidation_mod).values():
        if isinstance(value, consolidation_mod._Counter):
            counters.append(value)
        elif isinstance(value, tuple) and value:
            counters.extend(v for v in value if isinstance(v, consolidation_mod._Counter))
    return counters


class TestCounterPhrasing:
    """Each report counter is phrased once, and every renderer reads that phrase."""

    #: The run record's names for counters it renames (a stored format).
    PAYLOAD_RENAMES = {"pending_remaining": "pending_backlog"}

    #: The three renderers that print counters.
    RENDERERS = ("_pass_summary", "_pending_line", "render_consolidation_report")

    #: Counters a renderer may still print by hand, each in a sentence about
    #: something else. The local-refresh cap disclosure says how many entries
    #: were checked before the cap stopped it.
    ALLOWED = {("render_consolidation_report", "refresh_checked")}

    def test_each_counter_is_declared_once_and_recorded(self) -> None:
        counters = _declared_counters()
        names = [c.field_name for c in counters]
        assert len(names) == len(set(names)), "a counter is declared twice"
        payload = consolidation_mod._census_payload(ConsolidationReport())
        for name in names:
            assert name in ConsolidationReport.model_fields
            assert self.PAYLOAD_RENAMES.get(name, name) in payload

    def test_no_renderer_spells_out_a_declared_counter(self) -> None:
        import ast
        import inspect
        import textwrap

        declared = {c.field_name for c in _declared_counters()}
        found: set[tuple[str, str]] = set()
        for name in self.RENDERERS:
            source = textwrap.dedent(inspect.getsource(getattr(consolidation_mod, name)))
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, ast.FormattedValue):
                    continue
                for inner in ast.walk(node.value):
                    if (
                        isinstance(inner, ast.Attribute)
                        and isinstance(inner.value, ast.Name)
                        and inner.value.id == "report"
                        and inner.attr in declared
                    ):
                        found.add((name, inner.attr))
        assert found <= self.ALLOWED, (
            f"phrase these counters in their _Counter, not in the renderer: "
            f"{sorted(found - self.ALLOWED)}"
        )

    def test_the_pass_end_line_and_the_report_share_a_phrase(self) -> None:
        """The waiting count once read differently in the two (the drift this fixed)."""
        report = ConsolidationReport(
            completed_at=NOW, pending_waiting=2, pending_failed=1, pending_remaining=3
        )
        entry = consolidation_mod.ConsolidationPass(name="extract", status="ran")
        summary = consolidation_mod._pass_summary(
            report, entry, consolidation_mod._RunProgress(lambda _event: None)
        )
        pending = consolidation_mod._pending_line(report)
        for clause in ("1 failed", "2 waiting on a partial whole read"):
            assert clause in summary
            assert clause in pending
        assert "3 remain" in summary and "(3 remain; the next run continues)" in pending


class TestRungLines:
    """the report says which reasoners decided how much."""

    def test_the_report_names_the_deciding_rungs_and_a_shadow_rungs_standing(self) -> None:
        from particles.operations.consolidation import ConsolidationReport, render_rung_lines
        from particles.operations.lint.contradictions import CensusLadder
        from particles.store.probe_verdict_store import ShadowStanding

        report = ConsolidationReport(
            store="default",
            rung_counts={
                "contradiction": {
                    "settled": {
                        "duplicate_key@1": {"no": 170},
                        "contradiction_probe@ab": {"no": 30},
                    }
                }
            },
            contradiction_ladder=CensusLadder(
                probed_distinct=200, probed_identical=0, repeated_pairs=12
            ),
            shadow_standings=[
                ShadowStanding(
                    rung="polarity@1", verdict="yes", recorded=9, probe_labelled=8, probe_agreed=8
                )
            ],
        )
        lines = "\n".join(render_rung_lines(report))
        assert "reasoners, contradiction: duplicate_key@1 (no 170)" in lines
        assert (
            "census cap bought 200 distinct pairs; 0 probed pair(s) were one sentence twice (0.0%)"
            in lines
        )
        # the bar's outcome on owner labels, agreement apart, no precision.
        assert (
            "shadow polarity@1 'yes' (write@1): keep watching, 0 of 0 owner labels; "
            "87 more correct admit. Probe agreement 1.00 over 8." in lines
        )
        assert "precision" not in lines


class TestGroupTitlesPass:
    """Pass 6c: the cycle writes group titles last, and accounts for them."""

    @pytest.mark.asyncio
    async def test_the_run_record_carries_the_pass_account(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import GroupTitlesRun

        done = GroupTitlesRun(subjects=1, requests=1, written=2, kept=3, reworded=1)
        monkeypatch.setattr(consolidation_mod, "run_cycle_pass", AsyncMock(return_value=done))
        report = await run_consolidation(db_session)
        entry = next(p for p in report.passes if p.name == "group_titles")
        assert (entry.status, entry.llm_calls) == ("ran", 1)
        event = await latest_run_event(db_session)
        assert event is not None and event.payload is not None
        block = event.payload["group_titles"]
        assert (block["written"], block["kept"], block["reworded"]) == (2, 3, 1)
        from particles.operations.consolidation import render_consolidation_report

        assert "group titles: 2 written, 3 kept" in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_the_account_counts_the_requests_of_both_levels(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.consolidation import render_consolidation_report
        from particles.operations.graph_titles import GroupTitlesRun, InnerTitlesRun

        done = GroupTitlesRun(
            subjects=1, requests=1, written=2, inner=InnerTitlesRun(parts=1, requests=2, written=5)
        )
        monkeypatch.setattr(consolidation_mod, "run_cycle_pass", AsyncMock(return_value=done))
        report = await run_consolidation(db_session)
        entry = next(p for p in report.passes if p.name == "group_titles")
        assert (entry.status, entry.llm_calls) == ("ran", 3)
        event = await latest_run_event(db_session)
        assert event is not None and event.payload is not None
        assert event.payload["group_titles"]["inner"]["written"] == 5
        assert "inside 1 crowded group(s): 5 written" in render_consolidation_report(report)

    @pytest.mark.asyncio
    async def test_a_budget_that_stops_inside_a_subject_does_not_skip_the_pass(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import GroupTitlesRun, InnerTitlesRun

        # The subject's own groups all held a title, so nothing was sent before
        # the budget refused the first request for the groups inside one.
        stopped = GroupTitlesRun(
            subjects=1,
            kept=2,
            budget_reason="spent US$1 of US$1",
            inner=InnerTitlesRun(parts=1, not_reached=1),
        )
        monkeypatch.setattr(consolidation_mod, "run_cycle_pass", AsyncMock(return_value=stopped))
        report = await run_consolidation(db_session)
        entry = next(p for p in report.passes if p.name == "group_titles")
        assert (entry.status, entry.llm_calls) == ("ran", 0)
        assert report.group_titles is stopped

    @pytest.mark.asyncio
    async def test_the_switch_skips_the_pass_and_records_no_block(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = AsyncMock()
        monkeypatch.setattr(consolidation_mod, "run_cycle_pass", called)
        get_config().graph.group_titles = False
        report = await run_consolidation(db_session)
        entry = next(p for p in report.passes if p.name == "group_titles")
        assert (entry.status, entry.detail) == ("skipped", "graph.group_titles is false")
        event = await latest_run_event(db_session)
        assert event is not None and "group_titles" not in (event.payload or {})
        called.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_structural_only_run_writes_no_title(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = AsyncMock()
        monkeypatch.setattr(consolidation_mod, "run_cycle_pass", called)
        report = await run_consolidation(db_session, structural_only=True)
        entry = next(p for p in report.passes if p.name == "group_titles")
        assert entry.status == "skipped" and "titles are LLM-priced" in (entry.detail or "")
        called.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_budget_that_refuses_the_first_request_skips_the_pass(
        self, db_session: AsyncSession, cycle_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.operations.graph_titles import GroupTitlesRun

        refused = GroupTitlesRun(budget_reason="spent US$1 of US$1", not_reached=2)
        monkeypatch.setattr(consolidation_mod, "run_cycle_pass", AsyncMock(return_value=refused))
        report = await run_consolidation(db_session)
        entry = next(p for p in report.passes if p.name == "group_titles")
        assert (entry.status, entry.detail) == ("skipped", "spent US$1 of US$1")
        assert report.group_titles is None
        # Titles are not delta-scoped: skipping them must not hold the
        # watermark back, which a budget-limited run does.
        assert report.budget is None or not report.budget.limited

    def test_the_title_purpose_never_decides_the_other_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import ProviderSelection
        from particles.operations.consolidation import _semantic_availability

        # Every purpose the cycle's own passes use runs on a keyless local
        # model; group_title falls back to the Anthropic default. With no
        # Anthropic key the cycle still has its semantic passes.
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        llm = get_config().llm
        local = ProviderSelection(provider="local", model="qwen3:14b")
        for purpose in ("extraction", "semantic_lint", "abstraction", "use_judge"):
            monkeypatch.setattr(llm, purpose, local)
        assert llm.for_purpose("group_title").provider == "anthropic"
        assert _semantic_availability(False) == (True, None)


class TestBacklogFloorUnbudgeted:
    """(acceptance 5): one unbudgeted round holds slots for the backlog."""

    @staticmethod
    def _pending(transcripts: int, backlog: int, *, stale: int = 0) -> list[Any]:
        from particles.corpus.store import PendingSnapshot

        chats = [
            PendingSnapshot(
                f"c{i}",
                f"c{i}",
                NOW - timedelta(minutes=i),
                0,
                source_type="CONVERSATION",
                mutability="APPEND_ONLY",
            )
            for i in range(transcripts)
        ]
        unread = [
            PendingSnapshot(
                f"u{i}",
                f"u{i}",
                NOW - timedelta(days=30),
                0,
                source_type="WEB_PAGE",
                mutability="MUTABLE",
            )
            for i in range(backlog)
        ]
        edits = [
            PendingSnapshot(
                f"e{i}",
                f"e{i}",
                NOW,
                0,
                source_type="LOCAL_MARKDOWN",
                mutability="MUTABLE",
                read_before=True,
            )
            for i in range(stale)
        ]
        return unread + chats + edits

    @staticmethod
    def _split(chosen: list[tuple[str, str]]) -> tuple[int, int, int]:
        return tuple(sum(1 for _, sid in chosen if sid.startswith(p)) for p in "cue")  # type: ignore[return-value]

    @pytest.mark.parametrize(
        ("backlog", "share", "expected"),
        [(5, 0.1, (18, 2, 0)), (0, 0.1, (20, 0, 0)), (1, 0.1, (19, 1, 0)), (5, 0.0, (20, 0, 0))],
    )
    def test_the_transcripts_stop_short_of_the_cap(
        self, backlog: int, share: float, expected: tuple[int, int, int]
    ) -> None:
        cfg = get_config().consolidation
        cfg.max_pending_entries = 20
        cfg.backlog_share = share
        for batching in (True, False):
            chosen = consolidation_mod._extract_selection(
                self._pending(30, backlog), batching=batching
            )
            assert self._split(chosen) == expected

    def test_the_stale_class_is_never_held_back(self) -> None:
        get_config().consolidation.max_pending_entries = 20
        chosen = consolidation_mod._extract_selection(self._pending(30, 5, stale=19), batching=True)
        assert [sid for _, sid in chosen][:19] == [f"e{i}" for i in range(19)]
        assert self._split(chosen) == (0, 1, 19)

    def test_the_run_record_carries_the_classes(self) -> None:
        from particles.operations.pass_one_order import (
            BacklogFloor,
            OrderPolicy,
            summarise_classes,
        )

        pending = self._pending(2, 1)
        summary = summarise_classes(
            pending, set(), pending, OrderPolicy.from_config(), BacklogFloor(share=0.1)
        )
        report = ConsolidationReport()
        report.extract_classes = summary
        line = consolidation_mod._pending_line(report)
        assert "by class: priority 0, stale 0, transcripts 0, backlog 0" in line
        payload = consolidation_mod.build_run_payload(
            store="default",
            actor="t",
            scope="delta",
            watermark=None,
            started_at=NOW,
            completed_at=NOW,
            semantic_degraded=False,
            semantic_degraded_reason=None,
            providers={},
            passes=[],
            census={},
            extract_classes=summary,
        )
        assert payload["extract_classes"]["backlog"]["pending_snapshots"] == 1
        assert payload["extract_classes"]["backlog_floor"]["share"] == 0.1
