# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Dream cycle — the scheduled consolidation operation.

``run_consolidation`` composes the **existing** engine passes in the fixed §3
order and adds no detection of its own: extract catch-up (capped), the
reconcile sweep, one ``collect_cards(semantic=…)`` census pass under
the probe cap + the §4 delta scope, the curation-queue
refresh over the *same* card collection, the utility-mining pass, and
the projection re-render (injected by the Surface caller — the
render-splice tail is CLI-side, so the Engine never imports upward).

Each completed run writes one ``CONSOLIDATION_RUN`` operator event (
§7 — the fold): a versioned payload carrying per-pass status /
durations / LLM call counts, the machine-readable census, degradation
disclosures, and ``started_at`` — the instant the next run's delta window
opens from (correction, v1.74.1: the window opens at the previous
run's *start*, not its completion, so particles minted mid-cycle — by pass 1
itself or by an interleaving harvest — are re-probed by the next run rather
than falling into a permanent gap; overlap re-probes are idempotent and
cheap). Only a successful, non-degraded run by this verb's own actor is
watermark-eligible. ``particles audit`` records the same event shape via
:func:`record_audit_run` (``actor: audit``) for the §7 delta report, but an
audit event neither advances the watermark nor satisfies ``--if-due``.

The cron contract (§8): one cycle at a time (the ``consolidate.lock`` file in
the integration state directory, stale-reclaimed), ``--if-due`` cadence guard,
and continue-and-report on pass failure — a flaky night never leaves the
zero-LLM passes unrun or the run record unwritten.

Progress: a caller that passes ``on_progress`` hears each pass start
(``pass`` N of M), the pass's own counter where it has one (snapshots, probes,
readings, sessions), every change to a pending Message Batches wait with the
budget left, and each pass's end with its status and a one-line
tally (:class:`PassEnded`), all as the shared progress event. The
cycle never prints; the CLI renders the events. The daemon passes nothing and
nothing is computed.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import socket
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, tzinfo
from datetime import time as wall_time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from particles import db, egress
from particles.config import get_config
from particles.core.consolidation_cadence import (
    CensusDecision,
    decide_census,
    is_due,
    is_due_at_slot,
    next_due_slot,
    next_slot,
    parse_run_at,
    schedule_warnings,
    served_slot,
)
from particles.core.contradiction_disclosure import ConfirmedPair, census_sides
from particles.core.progress import ProgressCallback, ProgressEvent
from particles.core.schema import SuggestMode
from particles.core.spend_budget import (
    ClassRate,
    RoundCandidate,
    admit_round,
    decide_spend,
)
from particles.core.status import Status
from particles.core.update_starvation import PAYLOAD_KEY as UPDATE_STARVED_PAYLOAD_KEY
from particles.core.update_starvation import StarvedStreak
from particles.db import store_of, write_transaction
from particles.egress import EgressRefused
from particles.ingest.absence import absences_last
from particles.ingest.ladder_shell import rung_tally
from particles.ingest.retirement_cap import count_capped
from particles.ingest.update_supersession import speaker_forms, speaker_openers_digest
from particles.llm.batch_budget import (
    BatchWaitBudget,
    batch_wait_budget,
    current_batch_wait_budget,
)
from particles.llm.errors import AccountLevelLLMError
from particles.llm.registry import purpose_allowed, purpose_endpoint
from particles.llm.spend_budget import SpendBudget, current_spend_budget, spend_budget
from particles.llm.usage import (
    LLMUsage,
    UsageAccumulator,
    format_usd,
    render_usage_line,
    track_usage,
)
from particles.operations._llm import llm_circuit_open
from particles.operations.abstraction import AbstractionReport, run_abstraction_pass
from particles.operations.census_changes import CensusChangeReport, put_census_changes
from particles.operations.closure_measure import (
    PAYLOAD_KEY as CLOSURE_PAYLOAD_KEY,
)
from particles.operations.closure_measure import (
    ClosureMeasure,
    measure_closure,
    measure_from_payload,
    render_closure_lines,
    window_start_after,
)
from particles.operations.consolidation_metrics import record_run_metrics
from particles.operations.contradiction_disclosure import (
    DisclosureReport,
    covered_pair_set,
    run_disclosure,
)
from particles.operations.curation.cards import (
    CardKind,
    CurationCard,
    is_on_request,
    session_bound_line,
)
from particles.operations.curation.collect import cards_from_findings, collect_cards
from particles.operations.curation.duplicate_groups import cross_subject_counts
from particles.operations.curation.reach import census_reached_ids
from particles.operations.curation.session import _suppressed_keys, build_curation_queue
from particles.operations.curation.snapshot import QueueSource, collect_and_persist
from particles.operations.embed_backfill import (
    EmbedBackfillReport,
    embedding_backfilled_particle_ids_since,
    run_embed_backfill,
)
from particles.operations.extract_budget import (
    ExtractBudgetSummary,
    ExtractRound,
    extraction_route_priced,
    pass_one_limit,
    price_candidates,
    render_budget_clause,
)
from particles.operations.extraction_reads import ReadSummary, plan_reads
from particles.operations.graph_titles import PAYLOAD_KEY as GROUP_TITLES_PAYLOAD_KEY
from particles.operations.graph_titles import (
    GroupTitlesRun,
    render_cycle_line,
    run_cycle_pass,
)
from particles.operations.graph_titles import unavailable_reason as group_titles_unavailable
from particles.operations.held_release import ReleaseReport, run_release
from particles.operations.lint import ContradictionProbeControl
from particles.operations.lint.contestedness import contested_findings_for
from particles.operations.lint.contradictions import (
    CensusLadder,
    contradiction_partner,
    count_disagreements,
)
from particles.operations.lint.open_inconsistency import open_inconsistency_findings
from particles.operations.modality import reclassified_particle_ids_since
from particles.operations.owner_labels import bar_lines
from particles.operations.paraphrases import ParaphraseReport, run_paraphrases
from particles.operations.pass_one_order import (
    BacklogFloor,
    ExtractClassesSummary,
    OrderPolicy,
    held_slots,
    order_pass_one,
    queue_class,
    round_window,
    summarise_classes,
    transcript_hold,
)
from particles.operations.rank_lift_monitor import (
    PAYLOAD_KEY as RANK_LIFT_PAYLOAD_KEY,
)
from particles.operations.rank_lift_monitor import (
    RankLiftMonitorReport,
    latest_monitor_block,
    render_rank_lift_lines,
    run_rank_lift_monitor,
)
from particles.operations.reanchor import ReanchorReport, prior_cursor, run_reanchor
from particles.operations.reconcile import (
    UPDATE_PROBE_LEDGER,
    UPDATE_PROBE_ORDER,
    count_supersession_candidates,
    count_update_candidates,
    reconcile_supersession,
    reconcile_updates,
)
from particles.operations.restated_links import (
    RestatedLinksReport,
    link_restated_claims,
    render_restated_line,
)
from particles.operations.spend_estimate import (
    PassEstimate,
    context_call_estimate,
    estimate_batch_chunk,
    planned_extraction_estimate,
    probe_estimate,
)
from particles.operations.subject_classes import (
    SUBJECT_CLASSES_PAYLOAD_KEY,
    ClassFillRun,
    fill_subject_classes,
    render_class_fill_line,
)
from particles.operations.subject_graph import (
    GRAPH_PAYLOAD_KEY,
    GraphMeasure,
    StitchRun,
    measure_graph,
    render_stitch_line,
    run_structural,
)
from particles.operations.update_starvation import render_starved_line, streak_for_run
from particles.operations.utility_exposure import ExposureReader
from particles.operations.utility_mining import (
    SessionMine,
    estimate_judge_calls,
    harvested_sessions,
    judge_sessions,
    plan_harvested_session,
    record_session_mine,
)
from particles.operations.validity import RegenerateSummary, regenerate_validity
from particles.secrets import redact_known_secrets
from particles.store.curation_snapshot_store import CollectionScope, latest_snapshot
from particles.store.event_store import (
    OperatorEvent,
    OperatorEventType,
    list_events,
    record_event,
)
from particles.store.particle_store import (
    get_census_records,
    get_particle_ids_changed_since,
    get_particle_ids_for_entries,
    get_particles_by_ids,
    get_particles_by_status,
)
from particles.store.probe_verdict_store import (
    OwnerStanding,
    ShadowStanding,
    owner_standings,
    shadow_standings,
)

if sys.platform != "win32":
    import fcntl

if TYPE_CHECKING:
    from particles.core.schema import Particle
    from particles.corpus.store import PendingSnapshot
    from particles.ingest.pipeline import SnapshotOutcome
    from particles.operations.audit import AuditReport

log = logging.getLogger(__name__)

#: Version stamp of the ``CONSOLIDATION_RUN`` event payload.
RUN_PAYLOAD_FORMAT = 1

#: The LLM purposes the cycle's passes route through (§5: existing purposes,
#: no new "consolidation" purpose) — recorded on the run record so a routing
#: change is visible in the audit trail.
_RUN_PURPOSES: tuple[str, ...] = ("extraction", "semantic_lint", "abstraction", "use_judge")

#: The purposes a run record names beside those. ``group_title`` is recorded
#: and never decides whether the cycle's other LLM passes run: it falls back to
#: ``llm.default``, so counting it in the key check would switch every semantic
#: pass off on an engine that routes the four above to a keyless provider. The
#: titles pass asks for its own key.
_RECORDED_PURPOSES: tuple[str, ...] = (*_RUN_PURPOSES, "group_title")

ProjectionRunner = Callable[[], Awaitable[dict[str, Any]]]

#: The actor every scheduled run records under; the cadence, the watermark and
#: the closure measure's history all key on it.
CONSOLIDATION_ACTOR = "memory-consolidate"

#: The §3 passes in run order: the denominator of the ``pass N/M`` progress.
PASS_ORDER: tuple[str, ...] = (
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
)


# ---------------------------------------------------------------------------
# Progress events, rendered by the CLI
# ---------------------------------------------------------------------------
#
# Phases the cycle emits:
#
# - ``pass``: a pass started. ``done`` is its position in :data:`PASS_ORDER`
#   (1-based), ``total`` the pass count, ``label`` its name.
# - ``<pass name>``: the running pass's own counter, e.g. ``extract`` 3 of 20
#   ``snapshots``. ``label`` names the unit.
# - ``batch_wait``: a Message Batches wait moved (:class:`BatchWaiting`).
# - ``pass_end``: a pass finished or was skipped (:class:`PassEnded`).

PassOutcome = Literal["ok", "degraded", "failed", "skipped"]


@dataclass(frozen=True)
class PassEnded(ProgressEvent):
    """A pass finished (or was skipped), with the tally to show for it.

    ``done`` / ``total`` / ``label`` are the pass's position and name, as on
    its ``pass`` event. ``degraded`` means the pass ran but left work undone
    (a batch cut short or cancelled, snapshots left for retry, a structural-only
    census); the report says what.
    """

    outcome: PassOutcome = "ok"
    duration_seconds: float = 0.0
    summary: str = ""


@dataclass(frozen=True)
class BatchWaiting(ProgressEvent):
    """A Message Batches wait moved.

    ``done`` is the seconds the longest-open batch has waited and ``total`` its
    cap in seconds; both are 0 once no batch is pending. ``label`` is the pass
    that submitted it. ``budget_left_seconds`` is the run's balance less the
    waits still open: the only honest upper bound on the waiting left, since
    the cycle cannot know when the batch will end.
    """

    budget_left_seconds: float = 0.0
    budget_seconds: float = 0.0


@dataclass
class _RunProgress:
    """The progress sink for one run, and the last counter each pass reported."""

    emit: ProgressCallback
    counters: dict[str, tuple[int, int]] = field(default_factory=dict)

    def send(self, event: ProgressEvent) -> None:
        # A rendering failure must never fail the cycle.
        try:
            self.emit(event)
        except Exception as exc:  # noqa: BLE001 — display only
            log.debug("consolidation: progress callback failed: %s", exc)


#: The running cycle's progress sink; ``None`` when the caller asked for none.
_active_progress: ContextVar[_RunProgress | None] = ContextVar("_active_progress", default=None)


def _pass_position(name: str) -> int:
    return PASS_ORDER.index(name) + 1 if name in PASS_ORDER else 0


def _count(pass_name: str, done: int, total: int, unit: str) -> None:
    """Report the running pass's own counter (``done`` of ``total`` ``unit``)."""
    progress = _active_progress.get()
    if progress is None:
        return
    progress.counters[pass_name] = (done, total)
    progress.send(ProgressEvent(phase=pass_name, done=done, total=total, label=unit))


def _batch_wait_publisher(progress: _RunProgress) -> Callable[[BatchWaitBudget], None]:
    """The budget's ``on_wait`` hook: turn its wait state into a progress event."""

    def _publish(budget: BatchWaitBudget) -> None:
        pending = budget.pending_wait()
        elapsed, cap = pending if pending is not None else (0.0, 0.0)
        progress.send(
            BatchWaiting(
                phase="batch_wait",
                done=int(elapsed),
                total=int(cap),
                label=budget.pass_name or "",
                budget_left_seconds=budget.live_remaining(),
                budget_seconds=budget.budget_seconds,
            )
        )

    return _publish


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _as_utc(dt: datetime) -> datetime:
    """Normalize a possibly-naive stored datetime to UTC for comparisons."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


# ---------------------------------------------------------------------------
# The cycle lockfile — one cycle at a time
# ---------------------------------------------------------------------------
#
# The lock is an OS advisory lock (``flock``) on the lock path, held for the
# whole cycle. The kernel releases it when the holder exits by any route, so a
# crashed run frees the cadence at once and a live run is never reclaimed,
# however long it runs. The file carries a JSON description of
# the holder under today's ``pid`` / ``started_at`` names, so a pre-change
# binary still honours it. Where ``flock`` is unavailable the
# lock falls back to the pid-and-age rule.

#: Written into a description by a holder of the kernel lock. A description
#: without it was written by a pre-change binary.
_KERNEL_MARK = "kernel"
_FALLBACK_MARK = "fallback"
_NO_FLOCK_ERRNOS = frozenset(
    {errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOLCK, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP)}
)
#: Lock paths already warned about falling back, so the warning is logged once.
_fallback_warned: set[str] = set()
#: Reads of a description that fails to parse before it is judged malformed: a
#: torn read clears within microseconds, a corrupt file costs ~50 ms once.
_DESCRIPTION_READ_ATTEMPTS = 5
_DESCRIPTION_RETRY_SECONDS = 0.01


@dataclass(eq=False)
class CycleLock:
    """A held cycle lock; release with :func:`release_cycle_lock`.

    ``fd`` is the descriptor holding the kernel lock, or ``None`` for a
    pid-and-age fallback lock. ``info`` is the holder description written into
    the lock file. ``died`` is the description a holder left behind when its
    process ended without releasing the lock, or ``None``. ``defer`` names the
    passes this cycle leaves out because a run was killed in them (see
    :func:`_killed_in`); the cycle sets it, the lock only carries it.
    """

    path: Path
    fd: int | None = None
    info: dict[str, Any] = field(default_factory=dict)
    died: dict[str, Any] | None = None
    defer: frozenset[str] = frozenset()
    _mutex: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _replaced_logged: bool = field(default=False, repr=False)

    def write_description(self) -> None:
        """Rewrite the holder description in place.

        Through the held descriptor, never ``os.replace``: a replace would swap
        the inode out from under the kernel lock. The fallback lock is rewritten
        in place too, because a Windows replace fails while a contender has the
        file open. See :func:`_overwrite_description` for why a reader never
        sees a partial description.
        """
        data = json.dumps(self.info).encode("utf-8")
        with self._mutex:
            if self.fd is not None:
                _overwrite_description(self.fd, data)
                return
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o600)
            try:
                _overwrite_description(fd, data)
            finally:
                os.close(fd)

    def set_pass(self, name: str) -> None:
        """Record the pass now running."""
        now = _utcnow().isoformat()
        self.info["pass"] = name
        self.info["pass_started_at"] = now
        self.info["heartbeat_at"] = now
        self.write_description()

    def beat(self) -> None:
        """Refresh ``heartbeat_at`` and notice a lock file replaced under us."""
        if self.fd is None:
            return
        if not _fd_names_path(self.fd, self.path) and not self._replaced_logged:
            self._replaced_logged = True
            other = _read_description(self.path) or {}
            log.error(
                "consolidation lock file %s was replaced while this cycle held it "
                "(pid now named there: %s); a pre-change binary may have reclaimed it "
                "",
                self.path,
                other.get("pid", "unknown"),
            )
        self.info["heartbeat_at"] = _utcnow().isoformat()
        self.write_description()

    def _start_heartbeat(self, interval_seconds: float) -> None:
        def _loop() -> None:
            while not self._stop.wait(interval_seconds):
                try:
                    self.beat()
                except OSError as exc:
                    log.warning("consolidation lock heartbeat failed: %s", exc)

        self._thread = threading.Thread(
            target=_loop, name="consolidation-lock-heartbeat", daemon=True
        )
        self._thread.start()


@dataclass(frozen=True)
class LockHeld:
    """The lock is held by a live cycle: the caller skips.

    ``reason`` is the skip message naming the holder. ``warning`` is set when
    the holder has run longer than ``consolidation.lock_timeout_minutes``, for
    the caller to put on stderr.
    """

    reason: str
    warning: str | None = None


#: The lock the current cycle holds, for ``_run_pass`` to record the pass on.
#: A context variable, not a global: the benchmark runs several cycles
#: concurrently in one process, each on its own lock path.
_active_lock: ContextVar[CycleLock | None] = ContextVar("_active_lock", default=None)
#: The run's usage scope, which a budgeted pass 1 measures each round against.
_active_usage: ContextVar[UsageAccumulator | None] = ContextVar("_active_usage", default=None)


def cycle_lock_path() -> Path:
    """``consolidate.lock`` in the integration state directory."""
    return Path(get_config().claude_code.state_dir).expanduser() / "consolidate.lock"


def _host() -> str:
    return socket.gethostname()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


def _parse_time(value: object) -> datetime | None:
    try:
        return _as_utc(datetime.fromisoformat(str(value)))
    except (TypeError, ValueError):
        return None


def _read_description(path: Path) -> dict[str, Any] | None:
    """The holder description in ``path``, or ``None`` when absent or unparseable.

    The holder rewrites the description in place while contenders read it, and
    a read that races the write can return new bytes followed by old ones. So a
    non-empty file that fails to parse is read again before it is judged
    malformed. An empty file is an unheld lock and is not retried, since the
    holder's rewrite never leaves the file empty (see
    :func:`_overwrite_description`).
    """
    for _attempt in range(_DESCRIPTION_READ_ATTEMPTS):
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        if not raw.strip():
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            time.sleep(_DESCRIPTION_RETRY_SECONDS)
            continue
        return data if isinstance(data, dict) else None
    return None


def _overwrite_description(fd: int, data: bytes) -> None:
    """Replace the file's contents with ``data`` without an empty or cut-off window.

    Contenders read the description while the holder rewrites it, and an
    unparseable one reads as "no holder" (the cross-host check) or "stale"
    (the fallback). Truncating first would leave the file empty until the
    write lands, and an empty file is an unheld lock. Instead the new
    description goes over the old one, padded with spaces to at least the old
    length so no stale tail survives, and only then is the file cut to size.
    So the file is never empty or shorter than a whole description, and once
    the write lands it parses, since JSON permits trailing whitespace. A read
    racing the write itself can still see a mix of old and new bytes, which
    :func:`_read_description` re-reads.
    """
    size = os.fstat(fd).st_size
    os.lseek(fd, 0, os.SEEK_SET)
    view = memoryview(data.ljust(size))
    while view:
        view = view[os.write(fd, view) :]
    if size > len(data):
        os.ftruncate(fd, len(data))
    os.fsync(fd)


def _fd_names_path(fd: int, path: Path) -> bool:
    """True when ``fd`` is still the file at ``path`` (not unlinked or replaced)."""
    held = os.fstat(fd)
    if held.st_nlink == 0:
        return False
    try:
        current = path.stat()
    except OSError:
        return False
    return (held.st_dev, held.st_ino) == (current.st_dev, current.st_ino)


def _legacy_live(data: dict[str, Any], timeout_minutes: int) -> bool:
    """§8's rule: live when the pid is alive and younger than the timeout."""
    pid = data.get("pid")
    if not isinstance(pid, int) or not _pid_alive(pid):
        return False
    started = _parse_time(data.get("started_at"))
    if started is None:
        return False
    return _utcnow() - started <= timedelta(minutes=timeout_minutes)


def _lock_is_stale(path: Path, timeout_minutes: int) -> bool:
    """The fallback's staleness test, used only without ``flock``.

    An unreadable / malformed lock is stale by definition — a crashed run must
    never wedge the cadence forever.
    """
    data = _read_description(path)
    return data is None or not _legacy_live(data, timeout_minutes)


def _reclaim_stale_lock(path: Path, timeout_minutes: int) -> bool:
    """Unlink ``path`` only if it is stale AND unchanged since it was judged.

    The fallback only. Closes the reclaim TOCTOU: two contenders
    can both judge the same old lock stale; without the re-verify, the slower
    one would unlink the faster one's FRESH lock. Returns ``True`` when the
    caller may retry the exclusive create.
    """
    try:
        before = path.stat()
    except OSError:
        return True  # gone already — the exclusive-create retry decides
    if not _lock_is_stale(path, timeout_minutes):
        return False
    try:
        after = path.stat()
    except OSError:
        return True
    if (after.st_ino, after.st_mtime_ns) != (before.st_ino, before.st_mtime_ns):
        # Replaced mid-judgement: a rival contender reclaimed first and holds
        # a fresh lock. Do NOT unlink it — lost the race.
        return False
    log.warning("Reclaiming stale consolidation lock at %s", path)
    with contextlib.suppress(FileNotFoundError):
        path.unlink()
    return True


def _format_held(data: dict[str, Any] | None, timeout_minutes: int) -> LockHeld:
    """The skip message naming the holder, plus the long-hold warning (§3/§4)."""
    if not data:
        return LockHeld("consolidation already running — skipped")
    parts: list[str] = []
    pid = data.get("pid")
    host = data.get("host")
    if pid is not None:
        parts.append(f"pid {pid}" + (f" on {host}" if host else ""))
    started = _parse_time(data.get("started_at"))
    if started is not None:
        parts.append(f"started {started:%Y-%m-%d %H:%M} UTC")
    current = data.get("pass")
    if current:
        since = _parse_time(data.get("pass_started_at"))
        parts.append(f"pass {current}" + (f" since {since:%H:%M} UTC" if since else ""))
    reason = "consolidation already running"
    if parts:
        reason += f" ({', '.join(parts)})"
    warning = None
    if started is not None:
        held = _utcnow() - started
        if held > timedelta(minutes=timeout_minutes):
            minutes = int(held.total_seconds() // 60)
            warning = f"consolidation lock held for {minutes // 60}h {minutes % 60:02d}m"
            if pid is not None:
                warning += f"; if it is hung, stop pid {pid}"
            reason += f"; {warning}"
            log.warning("%s", warning)
    return LockHeld(f"{reason} — skipped", warning)


def _killed_in(died: dict[str, Any] | None) -> list[str]:
    """The passes an unbroken run of killed cycles died in, oldest first.

    A cycle that ends normally empties the lock file, so a description still
    there when the kernel lock is free belongs to a process that was killed
    (out of memory, ``SIGKILL``, power loss). Its ``pass`` is where it died,
    and its own ``killed_in`` is the list it inherited the same way. A killed
    cycle writes no run record, so without this list a scheduled run is
    retried from the top after every restart and dies at the same pass again.
    The list ends with the first cycle that releases the lock.
    """
    if died is None:
        return []
    inherited = died.get("killed_in")
    names = [n for n in inherited if isinstance(n, str)] if isinstance(inherited, list) else []
    current = died.get("pass")
    if isinstance(current, str) and current and current not in names:
        names.append(current)
    return names


def _new_description(mark: str, died: dict[str, Any] | None = None) -> dict[str, Any]:
    now = _utcnow().isoformat()
    info: dict[str, Any] = {
        "pid": os.getpid(),
        "started_at": now,
        "host": _host(),
        "heartbeat_at": now,
        "lock": mark,
    }
    killed = _killed_in(died)
    if killed:
        info["killed_in"] = killed
    return info


def _acquire_fallback(path: Path, timeout_minutes: int) -> CycleLock | LockHeld:
    """§8's pid-and-age lock, where ``flock`` is unavailable."""
    key = str(path)
    if key not in _fallback_warned:
        _fallback_warned.add(key)
        log.warning(
            "consolidation: no advisory file locks at %s; using the pid-and-age cycle lock",
            path,
        )
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if attempt > 0 or not _reclaim_stale_lock(path, timeout_minutes):
                return _format_held(_read_description(path), timeout_minutes)
            continue
        lock = CycleLock(path, None, _new_description(_FALLBACK_MARK))
        # Through the creating descriptor, so the empty file a contender would
        # judge stale exists for one write, not a close and a reopen.
        try:
            _overwrite_description(fd, json.dumps(lock.info).encode("utf-8"))
        finally:
            os.close(fd)
        return lock
    return _format_held(_read_description(path), timeout_minutes)


def _unlock(fd: int) -> None:
    with contextlib.suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)


def acquire_cycle_lock(
    path: Path,
    *,
    timeout_minutes: int,
    heartbeat_seconds: float = 60.0,
    heartbeat_stale_minutes: int = 10,
) -> CycleLock | LockHeld:
    """Acquire the cycle lock, or report the live holder.

    Returns a :class:`CycleLock` for the caller to hold for the cycle, or a
    :class:`LockHeld` when a live cycle holds it — the caller exits 0 with
    its ``reason`` (contention is normal under cron, not an alarm).

    The order is load-bearing: open without truncating, take the
    kernel lock, confirm the descriptor still names the path, read the
    existing description, and only then write this holder's.
    """
    db.make_private_directory(path.parent)
    if sys.platform == "win32":
        return _acquire_fallback(path, timeout_minutes)
    host = _host()
    for _attempt in range(2):
        # Owner-only: whoever can open the file can hold its lock (RC4).
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        db.close_to_others(path)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return _format_held(_read_description(path), timeout_minutes)
        except OSError as exc:
            os.close(fd)
            if exc.errno in _NO_FLOCK_ERRNOS:
                return _acquire_fallback(path, timeout_minutes)
            raise
        if not _fd_names_path(fd, path):
            # A rival replaced or removed the file between open and flock.
            _unlock(fd)
            continue
        existing = _read_description(path)
        died: dict[str, Any] | None = None
        if existing is not None:
            if existing.get("lock") is None:
                # A pre-change holder takes no kernel lock.
                if _legacy_live(existing, timeout_minutes):
                    _unlock(fd)
                    return _format_held(existing, timeout_minutes)
            elif existing.get("host") not in (None, host):
                # A holder on another host whose kernel lock this mount does not
                # share: judged by its heartbeat.
                beat = _parse_time(existing.get("heartbeat_at"))
                fresh = beat is not None and _utcnow() - beat <= timedelta(
                    minutes=heartbeat_stale_minutes
                )
                if fresh:
                    _unlock(fd)
                    return _format_held(existing, timeout_minutes)
                log.warning(
                    "consolidation: overwriting lock of pid %s on %s, whose heartbeat stopped",
                    existing.get("pid"),
                    existing.get("host"),
                )
            if existing.get("lock") is not None:
                # The kernel lock is free and the description was never
                # cleared: its holder was killed.
                died = existing
                log.warning(
                    "consolidation: the run of pid %s started %s ended without releasing "
                    "the cycle lock%s",
                    existing.get("pid"),
                    existing.get("started_at"),
                    f", in pass {existing['pass']}" if existing.get("pass") else "",
                )
        lock = CycleLock(path, fd, _new_description(_KERNEL_MARK, died), died=died)
        lock.write_description()
        lock._start_heartbeat(heartbeat_seconds)
        return lock
    return _format_held(_read_description(path), timeout_minutes)


def release_cycle_lock(lock: CycleLock) -> None:
    """Release a held cycle lock (idempotent).

    A kernel lock file is truncated, never unlinked: an empty file is an unheld
    lock, and unlinking would let a contender lock an orphaned inode.
    """
    lock._stop.set()
    if lock._thread is not None:
        lock._thread.join(timeout=5)
        lock._thread = None
    with lock._mutex:
        fd, lock.fd = lock.fd, None
        if fd is None:
            if lock.info.get("lock") == _FALLBACK_MARK:
                lock.info["lock"] = None
                with contextlib.suppress(FileNotFoundError):
                    lock.path.unlink()
            return
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
        _unlock(fd)


# ---------------------------------------------------------------------------
# Report models
# ---------------------------------------------------------------------------


class ConsolidationPass(BaseModel):
    """One §3 pass: what ran, for how long, at what LLM spend."""

    name: str
    status: Literal["ran", "skipped", "failed"]
    #: Skip reason or error text; None for a clean "ran".
    detail: str | None = None
    duration_seconds: float = 0.0
    #: The §11 spend side. Extraction counts extracted snapshots (a lower
    #: bound: a chunked source makes one call per chunk); the census counts
    #: probes run; reconcile counts replacement-signal probes; utility counts
    #: behavioural matcher calls.
    llm_calls: int = 0
    #: What the run's batch-wait budget did to this pass: batches
    #: cut short, sets moved to sequential calls, and what each cancelled
    #: batch kept and lost. None when it did nothing.
    batch_wait: str | None = None

    def payload_status(self) -> str:
        """The run-record status string: ``ran | skipped(<r>) | failed(<e>)``."""
        if self.status == "ran":
            return "ran"
        return f"{self.status}({self.detail or 'unknown'})"


class BatchWaitSummary(BaseModel):
    """The run-level batch-wait budget's account for one run."""

    budget_seconds: float
    spent_seconds: float = 0.0
    batches: int = 0
    batches_cut_short: int = 0
    cut_short_requests: int = 0
    sequential_sets: int = 0
    sequential_requests: int = 0
    #: Every batch cancelled in the run, whatever cancelled it, and what became
    #: of its requests: read back, answered by the sequential re-run, or
    #: unavailable.
    cancelled_batches: int = 0
    cancelled_kept: int = 0
    cancelled_rerun: int = 0
    cancelled_lost: int = 0
    #: The pass during which the balance first fell below the floor.
    exhausted_in_pass: str | None = None

    @classmethod
    def from_budget(cls, budget: BatchWaitBudget) -> BatchWaitSummary:
        """Read the counters off a finished run's budget."""
        return cls(
            budget_seconds=budget.budget_seconds,
            spent_seconds=round(budget.spent_seconds, 3),
            batches=budget.batches,
            batches_cut_short=budget.batches_cut_short,
            cut_short_requests=budget.cut_short_requests,
            sequential_sets=budget.sequential_sets,
            sequential_requests=budget.sequential_requests,
            cancelled_batches=budget.cancelled_batches,
            cancelled_kept=budget.cancelled_kept,
            cancelled_rerun=budget.cancelled_rerun,
            cancelled_lost=budget.cancelled_lost,
            exhausted_in_pass=budget.exhausted_in_pass,
        )

    @property
    def moved_work(self) -> bool:
        """True when a batch was cut short or cancelled, or a set was sent sequential."""
        return bool(self.batches_cut_short or self.sequential_sets or self.cancelled_batches)


class BudgetSummary(BaseModel):
    """The run's dollar budget and what it spent.

    Written on every run record, budgeted or not, so the spend sits beside the
    budget it was held to. ``spent_usd`` is list price over the priced rows of
    the run's measured usage (an unpriced model's tokens are disclosed by the
    usage line, never folded in at zero).
    """

    #: ``consolidation.budget_usd`` at run time; ``None`` is unbounded.
    budget_usd: float | None = None
    spent_usd: float = 0.0
    #: Passes (or a pass's LLM tier) the budget skipped, in run order.
    skipped_passes: list[str] = Field(default_factory=list)
    #: Message Batches chunks not submitted, and their requests.
    skipped_chunks: int = 0
    skipped_requests: int = 0
    #: The pass during which the first chunk was declined.
    exhausted_in_pass: str | None = None

    @property
    def limited(self) -> bool:
        """True when the budget left LLM work undone this run."""
        return bool(self.skipped_passes or self.skipped_requests)


class ConsolidationReport(BaseModel):
    """The output of :func:`run_consolidation`."""

    store: str = "default"
    actor: str = CONSOLIDATION_ACTOR
    outcome: Literal["ran", "skipped"] = "ran"
    #: Set when ``outcome == "skipped"`` (lock held / --if-due not due).
    skip_reason: str | None = None
    #: Set on a lock skip when the holder has run past
    #: ``consolidation.lock_timeout_minutes``: the "stop pid N" hint the CLI
    #: writes to stderr.
    lock_warning: str | None = None
    started_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None
    # with ``consolidation.run_at`` set, the slot this run serves
    # (the set time nearest its start), how far from it the run started
    # (negative before it), and the slot the next scheduled run is due at.
    scheduled_slot: datetime | None = None
    late_by_seconds: float | None = None
    next_scheduled_slot: datetime | None = None

    # §4 scope. ``scope`` records what was asked for; ``effective_scope`` what
    # actually ran ("store" on a first run with no watermark). ``watermark``
    # is the instant the delta scope was computed FROM: the previous
    # watermark-eligible run's ``started_at`` (correction v1.74.1 — see
    # :func:`latest_run_event`).
    scope: Literal["delta", "store"] = "delta"
    effective_scope: Literal["delta", "store"] = "delta"
    watermark: datetime | None = None
    scope_particle_count: int | None = None

    passes: list[ConsolidationPass] = Field(default_factory=list)

    # §6 degradation disclosure — mirrors ``LintReport.semantic_skipped``.
    semantic_degraded: bool = False
    semantic_degraded_reason: str | None = None
    #: provider:model per purpose, so a routing change is visible (§7).
    providers: dict[str, str] = Field(default_factory=dict)

    # Pass 0.5 — local-source refresh. Zero-LLM, so it runs on
    # degraded nights too. ``refresh_unchanged_mtime`` is the no-I/O tier-1
    # short-circuit; ``refresh_unchanged_hash`` read the bytes and matched.
    refresh_checked: int = 0
    refresh_unchanged_mtime: int = 0
    refresh_unchanged_hash: int = 0
    refresh_updated: int = 0
    refresh_missing: int = 0
    # Missing, and the entry's latest record is already ABSENT: the deletion is
    # recorded, so ``refresh_missing`` counts only the unrecorded ones.
    refresh_absent_recorded: int = 0
    # Outside every allowed root, so not read.
    refresh_refused: int = 0
    # LAZY file:// entries of another host, which that host
    # pushes (informational), and ones that record no host (a warning). Neither
    # is selected, so neither takes a place under the cap.
    refresh_other_host: int = 0
    refresh_origin_unknown: int = 0
    refresh_remaining: int = 0
    # Why pass 0.5 read no local source at all: ``"cwd_store"`` when the store
    # resolves against the working directory or lies in a git work tree
    # (``fetch.cwd_relative_store``), ``"store_writable_by_others"``
    # when other users may write the store file (security review 2026-10-27-1,
    # G16), ``"config_writable_by_others"`` when they may write the config file
    # that chooses the roots; ``None`` otherwise.
    refresh_skipped: str | None = None

    # Pass 1 — extract catch-up.
    pending_total: int = 0
    #: Snapshots extracted to COMPLETE this run (``pending_empty`` included).
    pending_extracted: int = 0
    #: Of those, snapshots that completed with no belief written, carried
    #: forward or folded into an existing one. Disclosed, never silent.
    pending_empty: int = 0
    #: Confirmed contradictions between a snapshot and an earlier generation of
    #: its own MUTABLE entry, settled by the generation with no INCONSISTENCY
    #: record. Disclosed, as a record would have been.
    pending_revision_settled: int = 0
    #: Candidates folded into the earlier generation's claim they restate,
    #: instead of minted.
    pending_restated: int = 0
    #: Earlier claims a reworded candidate retired by update, named by it.
    pending_restatement_lineage: int = 0
    #: Judged restatements that would have carried had the judge been admitted.
    pending_restatement_shadow: int = 0
    #: Restatement pairs over ``generation.restatement.max_judged``, not asked.
    pending_restatement_unasked: int = 0
    #: Earlier claims looked for in an edited source's new text before the
    #: cascade retired them, and of those the re-asks.
    pending_still_stated_asked: int = 0
    pending_still_stated_reasked: int = 0
    #: Claims the new text still states that would have been kept (shadow).
    pending_still_stated_shadow: int = 0
    #: Claims kept because the new text still states them.
    pending_still_stated_kept: int = 0
    #: Asked claims the rung abstained on: no anchor, and anchors or words missing.
    pending_still_stated_no_anchor: int = 0
    pending_still_stated_not_found: int = 0
    #: Claims not asked: a candidate was near or a reading spoke against them.
    pending_still_stated_not_asked: int = 0
    #: Snapshots with a failed LLM call: the pipeline handed them back PENDING.
    #: Not extracted; the next run retries them behind every snapshot not yet
    #: tried.
    pending_retry: int = 0
    #: Of those, the snapshots that kept part of their read: an APPEND_ONLY
    #: read's answered chunks were written, and the retry reads only the rest.
    pending_partial: int = 0
    #: Snapshots not tried because an earlier snapshot of the entry holds a
    #: partial whole read: they wait until it completes.
    pending_waiting: int = 0
    #: Of ``pending_extracted``, the ``ABSENT`` records processed: a vault note
    #: no longer found, its claims retired with no model call.
    pending_absences: int = 0
    #: The claims those absences retired.
    absence_retired: int = 0
    pending_failed: int = 0
    pending_remaining: int = 0
    #: Listed as PENDING, then found superseded when its task reached it
    #: (another runner collapsed it). No longer owed; not in the remainder.
    pending_superseded_late: int = 0
    #: Snapshots stranded IN_PROGRESS by a killed run, reset to PENDING before
    #: the pass listed its work.
    pending_reset_stale: int = 0
    #: When the longest-owed entry still PENDING after the pass began owing
    #: extraction: how long the backlog has been waiting, which
    #: the count alone does not show.
    pending_oldest_at: datetime | None = None
    # Superseded generations of MUTABLE entries skipped before the pass listed
    # its work. Not part of ``pending_total``: they were never owed.
    pending_collapsed: int = 0
    #: PENDING snapshots not listed because the extraction model refused every
    #: call of their last pass and the hold is current. Still
    #: owed; not part of ``pending_total`` or the remainder.
    pending_held: int = 0
    #: PENDING snapshots of metered agent keys' entries that pass 1's
    #: per-principal share left for a later run. Still owed and
    #: part of the remainder.
    pending_deferred_metered: int = 0
    #: How many metered principals those snapshots belong to; never their names.
    metered_principals_deferred: int = 0
    #: Of ``pending_retry``, the snapshots whose every call this run was
    #: refused: recorded, so later runs hold them.
    pending_refused: int = 0

    # Pass 1b — the embed pass: vectors for beliefs stored without
    # one. Local and model-free, so it runs on degraded nights too.
    embed: EmbedBackfillReport | None = None

    # Pass 1c — the validity pass: the prose-date default on claims
    # stored since the last run, and a regeneration after a cue-rule edit.
    # Deterministic and model-free, so it runs on degraded
    # nights too.
    validity: RegenerateSummary | None = None

    # Pass 2 — reconcile sweep (probe-bearing: one semantic_lint call per
    # candidate pair, capped at consolidation.max_reconcile_probes).
    reconcile_demoted: int = 0
    # the same-subject update sweep's counters.
    update_demoted: int = 0
    update_candidate_pairs: int = 0
    update_probes_run: int = 0
    #: The cap the sweep ran under (``consolidation.max_update_probes``), as
    #: the sweep reported it, so the record reads without the config.
    update_probe_cap: int = 0
    #: The cap stopped the sweep with qualifying pairs still unprobed; those
    #: pairs sit below every probed one in the sweep's order (highest content
    #: cosine first) and ``update_not_reached`` counts them.
    update_cap_reached: bool = False
    update_not_reached: int = 0
    #: Per probe tier ("0", "1", "2"), the qualifying pairs after the ledger
    #: skip, those asked, and those the cap left, the per-tier split of
    #: ``update_not_reached``.
    update_tier_pairs: dict[str, int] = Field(default_factory=dict)
    update_tier_probed: dict[str, int] = Field(default_factory=dict)
    update_tier_not_reached: dict[str, int] = Field(default_factory=dict)
    # qualifying pairs the probe-verdict ledger had already cleared.
    update_previously_cleared: int = 0
    # confirmed pairs that give a fixed slot two values, each opened
    # for review with both claims left ACTIVE instead of retired.
    update_fixed_slot: int = 0
    # the gather's accounting. Pairs that reached the lineage-and-date
    # check, those it refused, and those only the ``multi`` regime's
    # attribution clause refused.
    update_gathered_pairs: int = 0
    update_order_declined: int = 0
    update_attribution_declined: int = 0
    # gathered pairs the lineage-and-date check qualified and the
    # observer gate then declined; disjoint from the two above.
    update_observer_declined: int = 0
    # the streak this run recorded, when attribution has starved
    # the sweep for ``consolidation.update_starved_days`` (carried forward by a
    # run that skipped the pass).
    update_starved: StarvedStreak | None = None
    # Pass 2b': the paraphrases pass, its own sub-report.
    paraphrases: ParaphraseReport | None = None
    # Pass 2e: the restated-claim links, its own sub-report.
    restated_links: RestatedLinksReport | None = None
    # Pass 2c: the re-anchor pass, its own sub-report.
    reanchor: ReanchorReport | None = None
    # Pass 2d: the held-claim release pass, its own sub-report.
    release: ReleaseReport | None = None
    reconcile_candidate_pairs: int = 0
    reconcile_probes_run: int = 0

    # Pass 3 cadence: the census runs every
    # ``consolidation.census.interval_hours``, not every night. ``census_skipped``
    # is the disclosure when this run did not run it; ``census_last_ran_at`` and
    # ``census_next_due_at`` come from the last census's run record.
    census_skipped: str | None = None
    census_last_ran_at: datetime | None = None
    census_next_due_at: datetime | None = None
    #: The last census's headline counts, read from its run record and shown
    #: on a night that skipped it. Never this night's measurement.
    census_last_headline: dict[str, int] | None = None
    # The census's own scope. Its delta window opens at the last census's
    # ``started_at``, not the last run's: a weekly census scoped to one night's
    # changes would never probe the six nights it skipped.
    census_scope: Literal["delta", "store"] | None = None
    census_watermark: datetime | None = None
    census_scope_particle_count: int | None = None

    # Pass 3 — census (the machine-readable fields).
    card_counts: dict[str, int] = Field(default_factory=dict)
    # what the episode fold would withhold on the stored
    # collection, in shadow. ``None`` when the run built no collection.
    episode_shadow: dict[str, Any] | None = None
    # the CONTESTED class basis, so a delta of "+2
    # contested" is attributable to the instrument that produced it rather
    # than being one unattributed total. A card firing two bases counts under
    # both. Additive on the versioned run-record payload — no format bump.
    contested_bases: dict[str, int] = Field(default_factory=dict)
    contradiction_candidate_pairs: int = 0
    contradiction_intra_scope_pairs: int = 0
    contradiction_probes_run: int = 0
    # The probe cap in force for this run (``audit.max_contradiction_probes``
    # as the run read it), so a record says which bound stopped the census
    # without the reader knowing the config of that night. ``None`` when the
    # probe did not run.
    contradiction_probe_cap: int | None = None
    # candidate pairs not probed because the probe-verdict ledger
    # already cleared them; outside ``contradiction_candidate_pairs``.
    contradiction_previously_cleared: int = 0
    # of the candidate pairs, those with a side a session reached
    # (tier R, after the ledger), and of the probes, those spent on them.
    contradiction_reached_pairs: int = 0
    contradiction_reached_probed: int = 0
    # the second reading of each flag, as in the interactive audit.
    # ``contradiction_verified`` False means every flag was counted.
    contradiction_verified: bool = False
    contradiction_flagged: int = 0
    contradiction_confirmed: int = 0
    contradiction_unverified: int = 0
    contradiction_verifications_run: int = 0
    # reported pairs grouped by shared claim. None when the probe
    # did not run; the headline then counts contradiction cards.
    contradiction_disagreements: int | None = None
    contradiction_grouped_pairs: int = 0
    duplicate_candidate_pairs_total: int = 0
    duplicate_in_scope: int = 0
    # the class counts groups, one curation card each; the pair
    # count above stays, for the finder's reach.
    duplicate_groups_total: int = 0
    duplicate_groups_in_scope: int = 0
    duplicate_group_beliefs: int = 0
    # the candidate pairs each withholding rung kept out of the
    # duplicate groups, by stamp; None for a rung switched off.
    duplicate_withheld: dict[str, int | None] = Field(default_factory=dict)
    # the carded duplicate pairs whose sides share no Subject,
    # and the groups holding one.
    duplicate_cross_subject_pairs: int = 0
    duplicate_cross_subject_groups: int = 0
    # what the census's contradiction ladder did, None when the
    # census did not probe.
    contradiction_ladder: CensusLadder | None = None
    # Pass 3's reported and confirmed pairs, handed to pass 3b.
    # Working state, not run-record fields.
    contradiction_finding_pairs: list[tuple[str, str, bool]] = Field(
        default_factory=list, exclude=True
    )
    contradiction_confirmed_pairs: list[ConfirmedPair] = Field(default_factory=list, exclude=True)
    # the census changes put to the update question this run, and the
    # pairs among them handed to pass 3b to disclose.
    census_changes: CensusChangeReport | None = None
    census_change_pairs: list[ConfirmedPair] = Field(default_factory=list, exclude=True)

    # Pass 3b — the contradiction disclosure.
    disclosure: DisclosureReport | None = None
    #: Open census records after the pass: each one disagreement in the
    #: contradictions headline.
    disclosure_open_records: int = 0
    #: CONTESTED cards whose claim sits in an open census record. Recorded for
    #: the run record only: since the headline counts each open
    #: record through its INCONSISTENCY card and never counts claims.
    contested_census_claims: int = 0

    # Pass 4 — curation-queue refresh. Since the card collection is
    # **persisted**, so this pass is what makes the morning's `GET /curation`
    # fast rather than a report line that is thrown away. The rendered lines
    # below stay in the run record; the cards live in `curation_snapshots`.
    curation_queue: list[str] = Field(default_factory=list)
    curation_queue_total: int = 0
    #: Subjectless claims the collection left out of the subject cards as
    #: reporting only their session's moment. Not in
    #: ``curation_queue_total``.
    curation_session_bound: int = 0
    #: Pass 3's left-out claims, handed to pass 4's persisted build. Working
    #: state, not a run-record field.
    curation_session_bound_ids: list[str] = Field(default_factory=list, exclude=True)
    # the collection this run wrote. A pointer, not the blob —
    # the audit trail says which snapshot the night produced without carrying
    # megabytes of derived cards in an append-only event.
    curation_snapshot_id: str | None = None
    #: When the served collection was built, on a night that skipped the census
    #: and served the last stored one. None when this run wrote it.
    curation_snapshot_built_at: datetime | None = None
    #: How the reach rule divided the open cards this run queued, with the
    #: awake and dormant counts per kind. None when pass 4 did
    #: not run.
    curation_reach: dict[str, Any] | None = None

    # Pass 5 — utility mining. ``utility_behavioural_exhausted_after`` is the
    # session count at which the shared per-run behavioural budget ran out
    # (None = never) — the truncation disclosure's numerator.
    utility_literal: int = 0
    utility_behavioural: int = 0
    utility_behavioural_calls: int = 0
    utility_sessions_mined: int = 0
    utility_behavioural_exhausted_after: int | None = None

    # Pass 5b — abstraction promotion: the pass's own sub-report
    # (clusters, promotions/proposals, the §5 revalidation ladder outcomes).
    abstraction: AbstractionReport | None = None

    # Pass 6 — projection re-render (the runner's telemetry dict).
    projection: dict[str, Any] | None = None

    # Pass 6a — the rank-lift monitor: whether the configured λ still
    # puts the beliefs used outside the head into it. Read only; recorded under
    # the run record's ``rank_lift`` key.
    rank_lift: RankLiftMonitorReport | None = None

    # Pass 6b — the closure measure: the store-wide contested
    # fraction and the window's autonomous versus gesture transitions. Read
    # only; recorded under the run record's ``closure`` key.
    closure: ClosureMeasure | None = None
    #: The previous run's measure, for the report's comparison. Not recorded.
    closure_previous: ClosureMeasure | None = Field(default=None, exclude=True)

    # Pass 3c — the subject graph's structure: tonight's snapshot
    # and first placements. The run record's ``graph`` key is pass 6b's.
    stitch: StitchRun | None = None
    #: The ``graph`` key: the snapshot's figures, the first-placement island
    #: rate and what left the main body. Set by pass 6b.
    graph: GraphMeasure | None = None

    # Pass 6c — written group titles: the titles the overview
    # groups of the most-connected subjects lacked, written off the read path.
    # Recorded under the run record's ``group_titles`` key.
    group_titles: GroupTitlesRun | None = None

    # Pass 2f — the Wikidata class fill: missing and expired
    # class-cache rows and missing class labels, under the per-run cap.
    # Recorded under the run record's ``subject_classes`` key.
    subject_classes: ClassFillRun | None = None

    # The run-level batch-wait budget's account; None for a run
    # recorded without one (the interactive audit).
    batch_wait: BatchWaitSummary | None = None

    # The run's dollar budget and spend; None for a run recorded
    # without one (the interactive audit).
    budget: BudgetSummary | None = None
    # Pass 1's nightly extraction budget and what it did; None when
    # no extraction budget applied.
    extract_budget: ExtractBudgetSummary | None = None
    # Pass 1's queue classes and the backlog floor; None when
    # pass 1 did not reach its listing.
    extract_classes: ExtractClassesSummary | None = None
    #: Why the census ran without its contradiction probe this run, when the
    #: budget skipped it; the headline then reads "not probed".
    census_probe_skipped: str | None = None
    #: Why the utility pass credited nothing, when the budget skipped its judge
    #: (no ruling, no event).
    utility_behavioural_skipped: str | None = None

    # §7 delta report against the most recent prior CONSOLIDATION_RUN.
    previous_run_at: datetime | None = None
    deltas: dict[str, int] = Field(default_factory=dict)

    #: Measured LLM usage for the run (the providers' own ``usage`` fields,
    #: priced at list price); also written to the run record.
    llm_usage: LLMUsage | None = None

    #: Per-ladder, per-rung verdict counts for the run, the run
    #: record's ``rungs`` block. Written on every run, structural-only included.
    rung_counts: dict[str, Any] = Field(default_factory=dict)
    #: Pairs the per-entry update bound held back this run.
    capped_updates: int = 0
    #: Each shadow rung's agreement with the model probe (ADR
    #: 0433 §4), read from the probe ledger for the report. Not recorded: the
    #: ledger is the record.
    shadow_standings: list[ShadowStanding] = Field(default_factory=list, exclude=True)
    #: Each label set's tally of the owner's labels, which its admission bar
    #: reads (§5). Not recorded, for the same reason.
    owner_standings: list[OwnerStanding] = Field(default_factory=list, exclude=True)

    #: Event id of the written run record.
    event_id: str | None = None

    @property
    def update_tier_left(self) -> str:
        """The cap disclosure's per-tier split of the pairs left, or ``""``."""
        left = [f"tier {t}: {n:,}" for t, n in sorted(self.update_tier_not_reached.items()) if n]
        return f"; left by tier: {', '.join(left)}" if left else ""

    def count(self, kind: CardKind) -> int:
        """The census count for one card class (0 when absent)."""
        return self.card_counts.get(kind.value, 0)

    @property
    def headline_contradictions(self) -> int:
        return _contradiction_headline(
            self.count(CardKind.CONTRADICTION),
            self.count(CardKind.INCONSISTENCY),
            self.contradiction_disagreements,
            self.contradiction_grouped_pairs,
        )

    @property
    def headline_stale(self) -> int:
        return (
            self.count(CardKind.STALE)
            + self.count(CardKind.RECENCY_DECAY)
            + self.count(CardKind.CONFIDENCE_DECAY)
        )

    def failed_passes(self) -> list[str]:
        """Names of the passes that failed (drives the CLI's exit 1)."""
        return [p.name for p in self.passes if p.status == "failed"]


# ---------------------------------------------------------------------------
# Run-record helpers
# ---------------------------------------------------------------------------


def _event_completed_at(event: OperatorEvent) -> datetime | None:
    """The run's ``completed_at`` (cadence-age basis), falling back to ``occurred_at``."""
    raw = (event.payload or {}).get("completed_at")
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            return _as_utc(datetime.fromisoformat(raw))
    return _as_utc(event.occurred_at)


def _event_started_at(event: OperatorEvent) -> datetime:
    """The run's ``started_at`` — the §4 delta-watermark basis (correction v1.74.1).

    The next run's delta window opens here, not at ``completed_at``: particles
    minted while the run was executing (pass 1's own output, an interleaving
    SessionEnd harvest) must land in *some* run's scope. Overlap re-probes are
    idempotent and cheap; permanent gaps are not. Falls back to ``occurred_at``
    (conservative — earlier than any payload timestamp is impossible, and the
    event row is written at completion).
    """
    raw = (event.payload or {}).get("started_at")
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            return _as_utc(datetime.fromisoformat(raw))
    return _as_utc(event.occurred_at)


def _event_scheduled_slot(event: OperatorEvent) -> datetime | None:
    """The set time the run served, or ``None`` when it recorded none."""
    raw = (event.payload or {}).get("scheduled_slot")
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            return _as_utc(datetime.fromisoformat(raw))
    return None


def _census_basis(event: OperatorEvent | None, *, by_slot: bool) -> datetime | None:
    """When the last census counts as having run, for the census cadence.

    With ``consolidation.run_at`` set, the slot its run served when the run
    started late, so a late run does not move the census a day.
    A run that started before its slot keeps its start, the earlier of the two,
    so the census never reports having run at an instant after the run did.
    Otherwise, or for a record that names no slot, its ``started_at``.
    """
    if event is None:
        return None
    started = _event_started_at(event)
    slot = _event_scheduled_slot(event) if by_slot else None
    return min(slot, started) if slot is not None else started


def consolidation_schedule() -> tuple[wall_time, tzinfo] | None:
    """``consolidation.run_at`` and its zone, or ``None`` when no set time is configured.

    The zone is loaded here, in the shell, because loading one reads tz data;
    the slot arithmetic in ``core.consolidation_cadence`` takes it ready.
    """
    cfg = get_config().consolidation
    if cfg.run_at is None:
        return None
    return parse_run_at(cfg.run_at), ZoneInfo(cfg.time_zone)


def consolidation_schedule_warnings() -> list[str]:
    """What ``config validate`` and ``hook doctor`` say about the schedule settings.

    :func:`~particles.core.consolidation_cadence.schedule_warnings` over the
    loaded ``consolidation`` section.
    """
    cfg = get_config().consolidation
    return schedule_warnings(
        run_at=cfg.run_at,
        min_interval_hours=cfg.min_interval_hours,
        default_min_interval_hours=type(cfg).model_fields["min_interval_hours"].default,
    )


def _not_due_at_slot_reason(next_due: datetime, zone_name: str, zone: tzinfo) -> str:
    """The skip disclosure under ``consolidation.run_at``."""
    local = next_due.astimezone(zone)
    return (
        f"not due: next run at {next_due:%Y-%m-%d %H:%M} UTC "
        f"({local:%H:%M} {zone_name}, consolidation.run_at)"
    )


def _event_successful(event: OperatorEvent) -> bool:
    """A run record with no ``failed(...)`` pass counts as successful."""
    passes = (event.payload or {}).get("passes")
    if not isinstance(passes, list):
        return True
    return not any(
        isinstance(p, dict) and str(p.get("status", "")).startswith("failed") for p in passes
    )


def _event_degraded(event: OperatorEvent) -> bool:
    """True when the run record disclosed a degraded run.

    Degraded is structural-only, or a run whose dollar budget left LLM work
    undone: either way some of its delta was not probed, so the
    next run's window must still open before it.
    """
    payload = event.payload or {}
    if payload.get("semantic_degraded"):
        return True
    budget = payload.get("budget")
    return isinstance(budget, dict) and bool(budget.get("limited"))


async def latest_run_event(
    session: AsyncSession,
    *,
    actor: str | None = None,
    successful_only: bool = False,
    exclude_degraded: bool = False,
) -> OperatorEvent | None:
    """The most recent ``CONSOLIDATION_RUN`` event passing the given filters.

    Correction (v1.74.1) — eligibility is filtered, not blanket:

    - The ``--if-due`` guard (§2) reads the last *successful* run **by this
      verb's own actor** — an interactive ``particles audit`` writes the same
      event type but runs none of the cross-session passes, so it must not
      satisfy the cadence. A *degraded* consolidation run still satisfies
      cadence — deliberate, so a key-less setup does not hot-loop.
    - The §4 watermark additionally requires ``exclude_degraded``: a
      structural-only night that advanced the watermark would silently convert
      its disclosed "not probed this run" into "never probed".
    - The delta report (§7) compares against the most recent prior run with
      no filters at all.
    """
    events = await list_events(session, event_type=OperatorEventType.CONSOLIDATION_RUN, limit=100)
    for event in events:
        if actor is not None and event.actor != actor:
            continue
        if successful_only and not _event_successful(event):
            continue
        if exclude_degraded and _event_degraded(event):
            continue
        return event
    return None


def _census_ran(event: OperatorEvent) -> bool:
    """Whether a run record's census pass ran (not skipped, not failed)."""
    passes = (event.payload or {}).get("passes")
    if not isinstance(passes, list):
        return False
    return any(
        isinstance(p, dict) and p.get("name") == "census" and p.get("status") == "ran"
        for p in passes
    )


async def latest_census_event(session: AsyncSession, *, actor: str) -> OperatorEvent | None:
    """The run record of the last census this verb ran on the store.

    Read the way the §4 watermark is read: this actor's runs only, so an
    interactive ``particles audit`` neither satisfies the cadence nor moves the
    census window, and never a run whose census did not probe in full
    (:func:`_census_probed`). Unlike the watermark, a run where another pass failed
    still counts: its census ran and its probes were paid for.
    """
    events = await list_events(session, event_type=OperatorEventType.CONSOLIDATION_RUN, limit=100)
    for event in events:
        if event.actor != actor or not _census_probed(event):
            continue
        if _census_ran(event):
            return event
    return None


def _census_probed(event: OperatorEvent) -> bool:
    """Whether a run record's census could have probed in full.

    Not on a structural-only run, nor when the dollar budget skipped the
    census's probe or declined batch requests. A budget that only
    skipped another pass leaves the census's own probing whole, so that run
    still satisfies the cadence.
    """
    payload = event.payload or {}
    if payload.get("semantic_degraded"):
        return False
    budget = payload.get("budget")
    if not isinstance(budget, dict):
        return True
    skipped = budget.get("skipped_passes") or []
    return "census (contradiction probe)" not in skipped and not budget.get("skipped_requests")


async def latest_measured_run_event(session: AsyncSession) -> OperatorEvent | None:
    """The most recent run record carrying census counts: the §7 delta basis.

    A night that skipped the census records none, so the next census compares
    against the last one that measured rather than against an empty night.
    """
    events = await list_events(session, event_type=OperatorEventType.CONSOLIDATION_RUN, limit=100)
    for event in events:
        if _headline_from_payload(event.payload or {}) is not None:
            return event
    return None


def build_run_payload(
    *,
    store: str,
    actor: str,
    scope: str,
    watermark: datetime | None,
    started_at: datetime,
    completed_at: datetime,
    semantic_degraded: bool,
    semantic_degraded_reason: str | None,
    providers: dict[str, str],
    passes: list[ConsolidationPass],
    census: dict[str, Any],
    llm_usage: LLMUsage | None = None,
    batch_wait: BatchWaitSummary | None = None,
    budget: BudgetSummary | None = None,
    closure: ClosureMeasure | None = None,
    rungs: Mapping[str, Any] | None = None,
    extract_budget: ExtractBudgetSummary | None = None,
    rank_lift: RankLiftMonitorReport | None = None,
    extract_classes: ExtractClassesSummary | None = None,
    capped_updates: int = 0,
    scheduled_slot: datetime | None = None,
    late_by_seconds: float | None = None,
    group_titles: GroupTitlesRun | None = None,
    subject_classes: ClassFillRun | None = None,
    graph: GraphMeasure | None = None,
) -> dict[str, Any]:
    """The versioned ``CONSOLIDATION_RUN`` payload (``format: 1``).

    Shared verbatim by the scheduled cycle and the interactive audit's
    recording (:func:`record_audit_run`) so the delta chain reads one shape.
    ``llm_usage`` is additive (no format bump): the run's measured token
    totals per purpose and model plus the list-price total, so a cost history
    reads from the event log rather than a billing export. ``None`` (a run
    recorded without a usage scope) omits the key. ``batch_wait`` is additive
    in the same way: the run's batch-wait budget account, and a
    per-pass ``batch_wait`` clause on each pass the budget changed. ``budget``
    is additive too: ``consolidation.budget_usd`` and the run's
    spend, the passes it skipped, and ``limited``, which keeps a run that left
    LLM work undone from advancing the delta watermark. ``closure`` is additive
    too: the run's contested fraction and transition split, omitted
    for a run that did not measure. ``speaker_openers`` is additive too:
    a digest of the speaker references the about-subject key
    read, so a change in the sweep's pairs can be traced to an opener edit.
    ``rungs`` is additive too: per ladder, the verdicts each
    rung returned, the ladder's settled verdicts by the rung that decided
    them, and any shadow rung's verdicts. The key is written on every run, an
    empty block on a night no ladder ran, so its absence is never ambiguous.
    ``rank_lift`` is additive too: the monitor's reading of every
    view, omitted for a run that did not monitor. ``capped_updates`` is
    additive too: the pairs the per-entry update bound sent to
    rung 3 or left for review, written on every run. ``scheduled_slot`` and
    ``late_by_seconds`` are additive too: the set time the run
    served and how far from it the run started, written when
    ``consolidation.run_at`` is set and omitted otherwise. ``group_titles`` is
    additive too: how many group titles the run wrote, kept,
    dropped and reworded, and the subjects the budget or the cap left without,
    omitted for a run whose pass was skipped. ``extract_classes`` is additive
    too: pass 1's work per queue class and what the backlog floor
    held back, omitted for a run whose pass 1 did not reach its listing.
    """
    payload: dict[str, Any] = {
        "format": RUN_PAYLOAD_FORMAT,
        "store": store,
        "actor": actor,
        "scope": scope,
        "watermark": watermark.isoformat() if watermark is not None else None,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "semantic_degraded": semantic_degraded,
        "semantic_degraded_reason": semantic_degraded_reason,
        "providers": providers,
        "speaker_openers": speaker_openers_digest(speaker_forms(get_config().subjects)),
        "passes": [
            {
                "name": p.name,
                "status": p.payload_status(),
                "duration_seconds": round(p.duration_seconds, 3),
                "llm_calls": p.llm_calls,
                **({"batch_wait": p.batch_wait} if p.batch_wait else {}),
            }
            for p in passes
        ],
        "census": census,
        "rungs": dict(rungs or {}),
        "capped_updates": capped_updates,
    }
    if llm_usage is not None:
        payload["llm_usage"] = llm_usage.model_dump(mode="json")
    if batch_wait is not None:
        payload["batch_wait"] = batch_wait.model_dump(mode="json")
    if budget is not None:
        payload["budget"] = {**budget.model_dump(mode="json"), "limited": budget.limited}
    if extract_budget is not None:
        # additive, like ``budget``.
        payload["extract_budget"] = extract_budget.payload()
    if extract_classes is not None:
        # additive, like ``extract_budget``.
        payload["extract_classes"] = extract_classes.payload()
    if closure is not None:
        payload[CLOSURE_PAYLOAD_KEY] = closure.payload()
    if rank_lift is not None:
        payload[RANK_LIFT_PAYLOAD_KEY] = rank_lift.payload()
    if scheduled_slot is not None:
        payload["scheduled_slot"] = scheduled_slot.isoformat()
        payload["late_by_seconds"] = round(late_by_seconds or 0.0, 3)
    if group_titles is not None:
        payload[GROUP_TITLES_PAYLOAD_KEY] = group_titles.payload()
    if subject_classes is not None:
        payload[SUBJECT_CLASSES_PAYLOAD_KEY] = subject_classes.payload()
    if graph is not None:
        # additive, like ``closure``.
        payload[GRAPH_PAYLOAD_KEY] = graph.payload()
    return payload


def _current_providers() -> dict[str, str]:
    """provider:model per cycle purpose — a config read, no client construction."""
    llm_cfg = get_config().llm
    out: dict[str, str] = {}
    for purpose in _RECORDED_PURPOSES:
        selection = llm_cfg.for_purpose(purpose)
        out[purpose] = f"{selection.provider}:{selection.model}"
    return out


def _semantic_availability(structural_only: bool) -> tuple[bool, str | None]:
    """(available, degradation reason) for the cycle's LLM passes (§6).

    Degraded when the operator asked (``--structural-only``), when
    ``consolidation.semantic`` is off (the §11 demotion switch), when the
    breaker is open, or when an Anthropic-routed purpose has no key.
    A purpose routed to the local provider needs no Anthropic key.
    """
    if structural_only:
        return False, "--structural-only"
    cfg = get_config()
    if not cfg.consolidation.semantic:
        return False, "consolidation.semantic is false"
    if llm_circuit_open():
        return False, "LLM unavailable (circuit breaker open)"
    if not purpose_allowed("semantic_lint"):
        # the contradiction and update probes cannot run, so the
        # LLM passes degrade with the posture named, as for a keyless install.
        host, port, _ = purpose_endpoint("semantic_lint")
        return False, f"egress: network.egress does not allow semantic_lint at {host}:{port}"
    needs_key = any(cfg.llm.for_purpose(p).provider == "anthropic" for p in _RUN_PURPOSES)
    if needs_key:
        from particles.secrets import get_anthropic_api_key_optional

        if get_anthropic_api_key_optional() is None:
            return False, "no API key (structural-only run)"
    return True, None


# ---------------------------------------------------------------------------
# The operation
# ---------------------------------------------------------------------------


async def run_consolidation(
    session: AsyncSession,
    *,
    store: str = "default",
    scope: Literal["delta", "store"] = "delta",
    structural_only: bool = False,
    if_due: bool = False,
    actor: str = CONSOLIDATION_ACTOR,
    projection_runner: ProjectionRunner | None = None,
    projection_skip_reason: str | None = None,
    lock_path: Path | None = None,
    on_progress: ProgressCallback | None = None,
) -> ConsolidationReport:
    """Run the fixed consolidation pass list and write the run record.

    Composes existing operations only; the ordering is
    load-bearing — reconcile before census so the census sees the demoted
    state, everything before the projection render so ``MEMORY.md`` reflects
    this run's work. Pass failures are caught, recorded, and the cycle
    continues (§8); the run record is written even for a partially-failed run.
    Commits are per-pass (a later failure must not roll back completed work);
    the final run-record commit happens here too, so a cron run persists its
    record regardless of the caller.

    ``projection_runner`` is the Surface-injected harvest-then-render tail
    (the SessionEnd cycle's, reused) — the Engine cannot import the CLI-side
    projection helpers without inverting the layer contract. ``None`` records
    pass 6 as skipped with ``projection_skip_reason``.

    ``lock_path`` overrides the cycle lock's location. The lock exists to stop
    two cycles running against **one store** (§8), so its natural scope is the
    store — the default global path is merely the right answer when there is
    one. A caller holding many independent stores at once (the
    benchmark's per-question scratch stores) passes a per-store path; sharing
    the global one would make every concurrent store after the first record
    ``skipped``, silently turning a consolidation-on arm into a
    consolidation-off arm.

    ``on_progress`` receives the cycle's progress events (see
    :class:`PassEnded` and the phase list above it). It never changes what the
    cycle does or reports.
    """
    cfg = get_config().consolidation
    report = ConsolidationReport(store=store, actor=actor, scope=scope, effective_scope=scope)

    # ---------------------------------------------------------- pass 0: gate
    # §2 cadence — only this verb's own successful runs count (an interactive
    # audit writes the same event type but runs none of the cross-session
    # passes). A degraded run still satisfies cadence: deliberate, so a
    # key-less setup retries next interval instead of hot-looping.
    schedule = consolidation_schedule()
    if if_due:
        last_for_cadence = await latest_run_event(session, actor=actor, successful_only=True)
        if schedule is not None:
            # due once the set time has passed and no run started
            # in its claim window.
            run_at, zone = schedule
            last_started = (
                _event_started_at(last_for_cadence) if last_for_cadence is not None else None
            )
            if last_started is not None and not is_due_at_slot(
                last_started, _utcnow(), run_at, zone
            ):
                report.outcome = "skipped"
                report.skip_reason = _not_due_at_slot_reason(
                    next_due_slot(last_started, run_at, zone), cfg.time_zone, zone
                )
                return report
        else:
            last_completed = (
                _event_completed_at(last_for_cadence) if last_for_cadence is not None else None
            )
            if not is_due(last_completed, _utcnow(), cfg.min_interval_hours):
                report.outcome = "skipped"
                report.skip_reason = (
                    f"not due: last successful run {last_completed:%Y-%m-%d %H:%M} UTC is "
                    f"younger than consolidation.min_interval_hours ({cfg.min_interval_hours}h)"
                )
                return report
    if schedule is not None:
        run_at, zone = schedule
        slot = served_slot(report.started_at, run_at, zone)
        report.scheduled_slot = slot
        report.late_by_seconds = (report.started_at - slot).total_seconds()
        report.next_scheduled_slot = next_slot(slot, run_at, zone)

    lock = acquire_cycle_lock(
        lock_path if lock_path is not None else cycle_lock_path(),
        timeout_minutes=cfg.lock_timeout_minutes,
        heartbeat_seconds=cfg.lock_heartbeat_seconds,
        heartbeat_stale_minutes=cfg.lock_heartbeat_stale_minutes,
    )
    if isinstance(lock, LockHeld):
        report.outcome = "skipped"
        report.skip_reason = lock.reason
        report.lock_warning = lock.warning
        return report
    if if_due:
        # A scheduled run leaves out the passes an unbroken run of killed
        # cycles died in, so that it completes and writes its record. A run
        # the operator starts by hand tries every pass.
        lock.defer = frozenset(_killed_in(lock.died))
        if lock.defer:
            log.warning(
                "consolidation: deferring pass(es) %s for this run: a run was killed in each",
                ", ".join(sorted(lock.defer, key=_pass_position)),
            )
    lock_token = _active_lock.set(lock)
    progress = _RunProgress(on_progress) if on_progress is not None else None
    progress_token = _active_progress.set(progress)

    # Count every completion the cycle pays for, per purpose and model, for the
    # report's usage line and the run record.
    wait_cfg = cfg.batch_wait
    budget = BatchWaitBudget(
        budget_seconds=wait_cfg.budget_seconds,
        min_remaining_seconds=wait_cfg.min_remaining_seconds,
    )
    if progress is not None:
        budget.on_wait = _batch_wait_publisher(progress)
    # the dollar budget reads the spend off this run's usage scope,
    # so it is opened inside it; with no budget configured nothing is installed.
    report.budget = BudgetSummary(budget_usd=cfg.budget_usd)
    with (
        track_usage() as usage,
        rung_tally() as tally,
        count_capped() as capped,
        batch_wait_budget(budget),
        spend_budget(_run_spend_budget(cfg.budget_usd, usage)) as spend,
    ):
        usage_token = _active_usage.set(usage)
        try:
            semantic_ok, degrade_reason = _semantic_availability(structural_only)
            report.semantic_degraded = not semantic_ok
            report.semantic_degraded_reason = degrade_reason
            report.providers = _current_providers()

            # §4 watermark basis (correction v1.74.1): the previous
            # watermark-eligible run — same actor, successful, NOT degraded (a
            # structural-only night must not convert its disclosed "not probed
            # this run" into "never probed") — and its *started_at*, so nothing
            # written mid-cycle ever falls between two runs' windows.
            watermark_event = await latest_run_event(
                session, actor=actor, successful_only=True, exclude_degraded=True
            )
            prior_started = (
                _event_started_at(watermark_event) if watermark_event is not None else None
            )

            # ---------------------------------------- pass 0.5: local refresh
            # Placed BEFORE extract so a rule file edited today is
            # re-snapshotted, extracted by pass 1, and reconciled by pass 2 in the
            # SAME run — anywhere later and a change would take three nights to
            # reach the projection. Zero-LLM, so it is not gated on ``semantic_ok``:
            # a degraded night still notices that the rules changed.
            if not get_config().local_refresh.enabled:
                _skip(report, "refresh", "local_refresh.enabled is false")
            else:
                await _run_pass(session, report, "refresh", lambda: _pass_refresh(session, report))

            # ------------------------------------------------ pass 1: extract
            if not get_config().consolidation.extract_pending:
                _skip(report, "extract", "consolidation.extract_pending is false")
            elif not semantic_ok:
                # §6: extraction is LLM-priced; the backlog is disclosed instead.
                _skip(report, "extract", f"extraction is LLM-priced ({degrade_reason})")
                with contextlib.suppress(Exception):
                    await _count_backlog(session, report)
            else:
                await _run_pass(session, report, "extract", lambda: _pass_extract(session, report))

            # ---------------------------------------- pass 1b: embed
            # Before the delta scope is computed, so a belief filled here is in
            # this run's scope, and before every pass that reads vectors. After
            # pass 1, so a snapshot extracted while the encoder was down and
            # since restored is filled in the same run. Local and model-free, so
            # it is not gated on ``semantic_ok``.
            if get_config().consolidation.embed.max_per_run == 0:
                _skip(report, "embed", "consolidation.embed.max_per_run is 0")
            else:
                await _run_pass(
                    session, report, "embed", lambda: _pass_embed(session, report, actor=actor)
                )

            # ----------------------------------- pass 1c: validity
            # After pass 1, so the claims extraction just stored are dated in
            # the same run, and before the curation refresh, whose cards then
            # carry the date. Reads every ACTIVE claim, since a cue-rule edit
            # can date one an earlier rule skipped. No model call, so it is not
            # gated on ``semantic_ok``.
            if not get_config().validity_backfill.consolidate:
                _skip(report, "validity", "validity_backfill.consolidate is false")
            else:
                await _run_pass(
                    session, report, "validity", lambda: _pass_validity(session, report)
                )

            # §4 delta scope — computed AFTER pass 1 (correction v1.74.1), so the
            # particles pass 1 just minted (asserted_at > the previous run's
            # started_at) are in THIS run's census scope rather than in no run's
            # scope ever. Particles from corpus entries deposited since the
            # watermark are folded in. Store-wide on the first run or --scope
            # store.
            scope_ids: frozenset[str] | None = None
            if scope == "delta":
                if prior_started is None:
                    report.effective_scope = "store"  # first run: nothing to delta against
                else:
                    report.watermark = prior_started
                    scope_ids = await _delta_scope_ids(session, prior_started)
                    report.scope_particle_count = len(scope_ids)

            # ---------------------------------------------- pass 2: reconcile
            if not semantic_ok:
                # §6 (correction v1.74.1): the sweep makes one replacement-signal
                # probe per candidate pair — LLM-priced, so a degraded run skips
                # it with a disclosure rather than fail-opening every probe to
                # "keep both" behind a clean-looking bill.
                _skip(
                    report,
                    "reconcile",
                    f"replacement-signal probes are LLM-priced ({degrade_reason})",
                )
            else:
                await _run_pass(
                    session, report, "reconcile", lambda: _pass_reconcile(session, report)
                )

            # ------------------------------------- pass 2b: update supersession
            if not semantic_ok:
                _skip(
                    report,
                    "reconcile_updates",
                    f"update-supersession probes are LLM-priced ({degrade_reason})",
                )
            elif not get_config().reconciliation.update_supersession.enabled:
                _skip(
                    report,
                    "reconcile_updates",
                    "reconciliation.update_supersession.enabled is false",
                )
            else:
                await _run_pass(
                    session,
                    report,
                    "reconcile_updates",
                    lambda: _pass_reconcile_updates(session, report, scope_ids),
                )

            # --------------------------- pass 2b': paraphrases
            # After the update sweep, so its retirements are triggers tonight,
            # and before re-anchoring, which then sees the phrasings retired here.
            update_cfg = get_config().reconciliation.update_supersession
            if not semantic_ok:
                _skip(
                    report,
                    "paraphrases",
                    f"update probes are LLM-priced ({degrade_reason})",
                )
            elif not update_cfg.enabled:
                _skip(
                    report,
                    "paraphrases",
                    "reconciliation.update_supersession.enabled is false",
                )
            elif update_cfg.max_paraphrases == 0:
                _skip(
                    report,
                    "paraphrases",
                    "reconciliation.update_supersession.max_paraphrases is 0",
                )
            else:
                await _run_pass(
                    session,
                    report,
                    "paraphrases",
                    lambda: _pass_paraphrases(session, report, actor=actor),
                )

            # ------------------------------ pass 2c: re-anchor
            # After both sweeps, so every update retirement of the night exists,
            # and before the census, which then sees the restatements.
            if not semantic_ok:
                _skip(
                    report,
                    "reanchor",
                    f"re-anchor probes are LLM-priced ({degrade_reason})",
                )
            elif not get_config().consolidation.reanchor.enabled:
                _skip(report, "reanchor", "consolidation.reanchor.enabled is false")
            else:
                await _run_pass(
                    session,
                    report,
                    "reanchor",
                    lambda: _pass_reanchor(session, report, actor=actor),
                )

            # -------------------------- pass 2d: held-claim release
            # After re-anchor, so every autonomous retirement of the night
            # exists, and before the census, which then sees a released claim.
            if not semantic_ok:
                _skip(
                    report,
                    "release",
                    f"contradiction probes are LLM-priced ({degrade_reason})",
                )
            elif not get_config().consolidation.release.enabled:
                _skip(report, "release", "consolidation.release.enabled is false")
            else:
                await _run_pass(session, report, "release", lambda: _pass_release(session, report))

            # ------------------------------ pass 2e: restated links
            # After every retirement of the night, so no link joins a claim
            # retired tonight, and before the census and curation, which then
            # see the pairs linked here as linked.
            if not semantic_ok:
                _skip(
                    report,
                    "restated_links",
                    f"the duplicate judge is LLM-priced ({degrade_reason})",
                )
            elif get_config().links_suggest.cross_source.admitted == "none":
                _skip(report, "restated_links", "links_suggest.cross_source.admitted is none")
            else:
                await _run_pass(
                    session,
                    report,
                    "restated_links",
                    lambda: _pass_restated_links(session, report, actor=actor),
                )

            # ----------------------------- pass 2f: subject_classes
            # After the passes that create and move links, before projection
            # and group titles, the passes that read a class. A capped network
            # step with no LLM, so it runs on degraded nights too.
            if not egress.allows(*egress.WIKIDATA_HOST):
                _skip(report, "subject_classes", "network.egress refuses www.wikidata.org")
            elif get_config().subjects.wikidata_class_max_items_per_run == 0:
                _skip(report, "subject_classes", "subjects.wikidata_class_max_items_per_run is 0")
            else:
                await _run_pass(
                    session,
                    report,
                    "subject_classes",
                    lambda: _pass_subject_classes(session, report),
                )

            # ------------------------------------------------- pass 3: census
            # the census has its own cadence. Gather the last census's
            # run record, decide (pure), then run it or disclose the skip.
            # a census whose contradiction probe would pass the
            # budget still runs, structurally (its other finders cost nothing),
            # exactly as a degraded night's census does; 3b and 4 follow suit.
            census_semantic = semantic_ok
            census_degrade_reason = degrade_reason
            cards: list[CurationCard] = []
            census_event = await latest_census_event(session, actor=actor)
            census = decide_census(
                enabled=cfg.census.enabled,
                interval_hours=cfg.census.interval_hours,
                last_ran=_census_basis(census_event, by_slot=schedule is not None),
                now=_utcnow(),
                store_wide=scope == "store",
            )
            report.census_last_ran_at = census.last_ran
            report.census_next_due_at = census.next_due
            census_scope_ids: frozenset[str] | None = None
            if census.run:
                census_scope_ids = await _census_scope(session, report, census, scope, scope_ids)

                if semantic_ok:
                    probe_skip = _budget_skip_reason(
                        "census", _census_cap_estimate(), what="contradiction probe"
                    )
                    if probe_skip is not None:
                        census_semantic = False
                        census_degrade_reason = probe_skip
                        report.census_probe_skipped = probe_skip
                        _note_budget_skip(report, "census (contradiction probe)")

                async def _census() -> int:
                    nonlocal cards
                    cards = await _pass_census(
                        session, report, semantic=census_semantic, scope_ids=census_scope_ids
                    )
                    return report.contradiction_probes_run + report.contradiction_verifications_run

                await _run_pass(session, report, "census", _census)
            else:
                report.census_skipped = census.reason
                if census_event is not None:
                    report.census_last_headline = _headline_from_payload(census_event.payload or {})
                _skip(report, "census", census.reason or "census skipped")
            census_entry = report.passes[-1]
            census_ran = census_entry.status == "ran"

            # --------------------------------- pass 3b: disclose
            # Zero-LLM. The lapse sweep runs on every night that reaches it,
            # degraded and census-failed nights included; only minting needs
            # this run's confirmed pairs (or a waiting list from the last run).
            covered_after: frozenset[frozenset[str]] = frozenset()

            async def _disclose() -> int:
                nonlocal cards, covered_after
                cards, covered_after = await _pass_disclose(
                    session,
                    report,
                    cards,
                    census_ran=census_ran,
                    semantic=census_semantic,
                    degrade_reason=census_degrade_reason,
                    actor=actor,
                    scope_ids=scope_ids,
                )
                return 0

            await _run_pass(session, report, "disclose", _disclose)

            # ------------------------------------------ pass 3c: stitch
            # Zero-LLM and store-wide on every night, degraded ones included:
            # connectivity is a property of the whole graph. After the
            # disclosure and before curation, where the second step's cards
            # will enter the same night's build.
            if not get_config().consolidation.stitch.enabled:
                _skip(report, "stitch", "consolidation.stitch.enabled is false")
            else:
                await _run_pass(session, report, "stitch", lambda: _pass_stitch(session, report))

            # ----------------------------------------- pass 4: curation queue
            # The census, not whatever pass ran last, decides whether there is
            # a collection to persist: 3b's own failure does not
            # stop pass 4.
            if census_entry.status == "failed":
                _skip(report, "curation", "census failed — no card collection to rank")
            elif report.census_skipped is not None:
                # no census tonight, so serve the last one's stored
                # collection through the live session half (suppression, status
                # re-validation, post-build resolutions) rather than rank an
                # empty one. Never a live collection: that would pay for the
                # census the cadence just skipped.
                if not get_config().curation.snapshot_enabled:
                    _skip(
                        report,
                        "curation",
                        "the census did not run and curation.snapshot_enabled is false, "
                        "so no stored collection is served",
                    )
                elif await latest_snapshot(session) is None:
                    _skip(
                        report,
                        "curation",
                        "the census did not run and no card collection is stored yet",
                    )
                else:
                    await _run_pass(
                        session, report, "curation", lambda: _pass_curation_stored(session, report)
                    )
            else:
                # the snapshot records the scope its finders ran under,
                # so tonight's delta-scoped contradiction set unions with (rather
                # than erases) the store-wide picture earlier runs built.
                collection_scope = (
                    CollectionScope.STORE if census_scope_ids is None else CollectionScope.DELTA
                )
                await _run_pass(
                    session,
                    report,
                    "curation",
                    lambda: _pass_curation(
                        session,
                        report,
                        cards,
                        scope=collection_scope,
                        semantic=census_semantic,
                        covered=covered_after,
                    ),
                )

            # ------------------------------------------------ pass 5: utility
            if not get_config().utility.mining.enabled:
                _skip(report, "utility", "utility.mining.enabled is false")
            else:
                await _run_pass(
                    session,
                    report,
                    "utility",
                    lambda: _pass_utility(
                        session,
                        report,
                        watermark=report.watermark,
                        behavioural=semantic_ok,
                    ),
                )

            # ------------------------------------- pass 5b: abstraction
            # Between utility mining (whose signals inform future eligibility) and
            # the projection render (so the projection reflects this run's
            # promotions), ahead of the reserved retention slot.
            if not get_config().consolidation.abstraction.enabled:
                _skip(report, "abstraction", "consolidation.abstraction.enabled is false")
            elif not semantic_ok:
                _skip(
                    report,
                    "abstraction",
                    f"synthesis + judges are LLM-priced ({degrade_reason})",
                )
            elif (
                abstraction_skip := _budget_skip_reason("abstraction", _abstraction_cap_estimate())
            ) is not None:
                _skip(report, "abstraction", abstraction_skip)
                _note_budget_skip(report, "abstraction")
            else:
                await _run_pass(
                    session,
                    report,
                    "abstraction",
                    lambda: _pass_abstraction(session, report, scope_ids=scope_ids),
                )

            # --------------------------------------------- pass 6: projection
            if projection_runner is None:
                _skip(
                    report,
                    "projection",
                    projection_skip_reason or "projection disabled or no memory directory",
                )
            else:
                runner: ProjectionRunner = projection_runner
                await _run_pass(
                    session, report, "projection", lambda: _pass_projection(report, runner)
                )

            # ------------------------------------ pass 6a: rank_lift
            # Zero-LLM and read-only, so it runs on degraded nights too. After
            # mining, abstraction and the re-render, so it reads tonight's store.
            if not get_config().utility.monitor.enabled:
                _skip(report, "rank_lift", "utility.monitor.enabled is false")
            elif not get_config().utility.enabled:
                _skip(report, "rank_lift", "utility.enabled is false (no rank-lift to judge)")
            else:
                await _run_pass(
                    session, report, "rank_lift", lambda: _pass_rank_lift(session, report)
                )

            # ---------------------------------------- pass 6b: measure
            # Zero-LLM and read-only, so it runs on every night, degraded ones
            # included. Last, so it reads the store this run leaves behind.
            await _run_pass(
                session, report, "measure", lambda: _pass_measure(session, report, actor=actor)
            )

            # ----------------------------------- pass 6c: group_titles
            # Last, because it is the one pass that writes nothing a later pass
            # reads, and so the first the budget skips. A render never writes a
            # title; this pass and `particles graph titles` do.
            titles_off = group_titles_unavailable()
            if titles_off is not None:
                _skip(report, "group_titles", titles_off)
            elif not semantic_ok:
                _skip(report, "group_titles", f"titles are LLM-priced ({degrade_reason})")
            else:
                await _run_pass(
                    session, report, "group_titles", lambda: _pass_group_titles(session, report)
                )

            # ---------------------------------------- pass 7: record + report
            report.completed_at = _utcnow()
            report.llm_usage = usage.snapshot()
            report.rung_counts = tally.payload()
            report.capped_updates = capped.n
            report.shadow_standings = await shadow_standings(session)
            report.owner_standings = await owner_standings(session)
            report.batch_wait = BatchWaitSummary.from_budget(budget)
            report.budget.spent_usd = report.llm_usage.priced_cost_usd
            if spend is not None:
                # += : pass 1's own backstop may have counted first.
                report.budget.skipped_chunks += spend.skipped_chunks
                report.budget.skipped_requests += spend.skipped_requests
                report.budget.exhausted_in_pass = (
                    report.budget.exhausted_in_pass or spend.exhausted_in_pass
                )
            prior = await latest_run_event(session)
            if prior is not None:
                report.previous_run_at = _event_completed_at(prior)
            # a skipped census measured nothing, so it reports no
            # deltas, and a census compares with the last run that measured.
            if report.census_skipped is None:
                measured = await latest_measured_run_event(session)
                if measured is not None:
                    report.deltas = _compute_deltas(report, measured)
            payload = build_run_payload(
                store=store,
                actor=actor,
                scope=report.effective_scope,
                watermark=report.watermark,
                started_at=report.started_at,
                completed_at=report.completed_at,
                semantic_degraded=report.semantic_degraded,
                semantic_degraded_reason=report.semantic_degraded_reason,
                providers=report.providers,
                passes=report.passes,
                census=_census_payload(report),
                llm_usage=report.llm_usage,
                batch_wait=report.batch_wait,
                budget=report.budget,
                extract_budget=report.extract_budget,
                extract_classes=report.extract_classes,
                closure=report.closure,
                rungs=report.rung_counts,
                rank_lift=report.rank_lift,
                capped_updates=report.capped_updates,
                scheduled_slot=report.scheduled_slot,
                late_by_seconds=report.late_by_seconds,
                group_titles=report.group_titles,
                subject_classes=report.subject_classes,
                graph=report.graph,
            )
            # judged from this run's own record and the runs
            # before it, so a later run reads exactly what this one decided.
            report.update_starved = await streak_for_run(session, payload, report.completed_at)
            if report.update_starved is not None:
                payload[UPDATE_STARVED_PAYLOAD_KEY] = report.update_starved.payload()
                log.warning(
                    "%s", render_starved_line(report.update_starved, _census_payload(report))
                )
            async with write_transaction(session):
                event = await record_event(
                    session,
                    actor=actor,
                    event_type=OperatorEventType.CONSOLIDATION_RUN,
                    payload=payload,
                )
            report.event_id = event.event_id
            # After the record is written: the dashboard's figures.
            await record_run_metrics(session, report, store)
        finally:
            _active_usage.reset(usage_token)
            _active_progress.reset(progress_token)
            _active_lock.reset(lock_token)
            release_cycle_lock(lock)
    return report


# ---------------------------------------------------------------------------
# Pass bodies — each an existing verb's operation, composed (§3)
# ---------------------------------------------------------------------------


class _BudgetSkip(Exception):  # noqa: N818 — a control-flow signal, not an error
    """Raised by a pass body whose gathered work would pass the run's budget.

    :func:`_run_pass` records the pass as skipped with the message, the way a
    probe cap is disclosed. The body raises it after its gather and
    before any LLM call, so nothing it would have paid for has been sent.
    """


class _EmbedSkip(Exception):  # noqa: N818 — a control-flow signal, not an error
    """Raised by the embed pass when no encoder loads.

    Nothing was written; :func:`_run_pass` records the pass as skipped with the
    reason, and the beliefs wait for the next run.
    """


class _KilledSkip(Exception):  # noqa: N818 — a control-flow signal, not an error
    """Raised for a pass a scheduled run leaves out because a run was killed in it.

    See :func:`_killed_in`. :func:`_run_pass` records the pass as skipped with
    the reason; the pass is tried again by the next cycle.
    """


class _UnscopedBudgetSkip(Exception):  # noqa: N818 — a control-flow signal, not an error
    """Raised when the budget refuses a pass whose work is not delta-scoped.

    :func:`_run_pass` records the pass as skipped with the reason and does not
    mark the run budget-limited. That mark keeps the delta watermark where it
    is so the next run redoes the delta; the titles pass has no
    delta of its own, and holding the watermark for it would make every other
    pass repeat its work each night the budget is tight.
    """


class _EgressSkip(Exception):  # noqa: N818 — a control-flow signal, not an error
    """Raised by a pass body whose LLM purpose ``network.egress`` refuses.

    Raised before any snapshot is claimed, so nothing is attempted and no
    attempt is counted; :func:`_run_pass` records the pass as skipped with
    reason ``egress`` instead of failing it every cycle.
    """


#: LLM calls one abstraction promotion makes: the synthesis plus the
#: entailment and duplicate judges. The budget's cap-bound estimate.
_ABSTRACTION_CALLS_PER_PROMOTION = 3


def _run_spend_budget(budget_usd: float | None, usage: UsageAccumulator) -> SpendBudget | None:
    """The run's dollar budget over its usage scope, or ``None`` when unbounded."""
    if budget_usd is None:
        return None
    return SpendBudget(
        budget_usd=budget_usd,
        spent=lambda: usage.snapshot().priced_cost_usd,
        estimate_chunk=estimate_batch_chunk,
    )


def _budget_skip_reason(
    name: str, estimate: PassEstimate, *, what: str | None = None
) -> str | None:
    """The disclosure for a pass the budget skips, or ``None`` when it runs.

    Gathers the run's spend so far from the open usage scope, asks the pure
    :func:`~particles.core.spend_budget.decide_spend`, and renders its "skip"
    as "spent US$X of US$Y; pass N skipped". No budget in scope runs everything.
    """
    spend = current_spend_budget()
    if spend is None or estimate.calls == 0:
        # No budget, or nothing to send: a pass with no work is never skipped.
        return None
    spent = spend.spent()
    verdict = decide_spend(spent_usd=spent, budget_usd=spend.budget_usd, estimate_usd=estimate.usd)
    if verdict == "run":
        return None
    position = _pass_position(name)
    target = f"pass {position}'s {what}" if what else f"pass {position}"
    reason = f"spent US{format_usd(spent)} of US{format_usd(spend.budget_usd)}; {target} skipped"
    if estimate.usd is not None and spent < spend.budget_usd:
        reason += (
            f" (estimated US{format_usd(estimate.usd)} for "
            f"{_plural(estimate.calls, 'LLM call')} at list price)"
        )
    return reason + " (consolidation.budget_usd)"


def _note_budget_skip(report: ConsolidationReport, label: str) -> None:
    if report.budget is not None:
        report.budget.skipped_passes.append(label)


def _census_cap_estimate() -> PassEstimate:
    """The census probe at its caps: every probe and every second reading spent.

    Cap-bound rather than gathered, because the census's gather is the whole
    lint pass; the caps are small, so the bound is close. ``--dry-run``
    gathers the real candidate count.
    """
    audit = get_config().audit
    probes = audit.max_contradiction_probes
    verifications = (
        min(audit.max_contradiction_verifications, probes) if audit.verify_contradictions else 0
    )
    # each census change is a first update reading and, on a
    # change, a confirming one on ``verification``; priced as if every one
    # reached it.
    changes = (
        audit.max_census_change_readings
        if audit.verify_contradictions and audit.census_changes_to_update
        else 0
    )
    return (
        probe_estimate(probes)
        + context_call_estimate("verification", verifications, batched=True)
        + context_call_estimate("semantic_lint", changes)
        + context_call_estimate("verification", changes)
    )


def _abstraction_cap_estimate() -> PassEstimate:
    """Abstraction at its cap: every promotion slot spent."""
    cap = get_config().consolidation.abstraction.max_promotions_per_run
    return context_call_estimate("abstraction", cap * _ABSTRACTION_CALLS_PER_PROMOTION)


def _skip(report: ConsolidationReport, name: str, reason: str) -> None:
    report.passes.append(ConsolidationPass(name=name, status="skipped", detail=reason))
    progress = _active_progress.get()
    if progress is not None:
        progress.send(
            PassEnded(
                phase="pass_end",
                done=_pass_position(name),
                total=len(PASS_ORDER),
                label=name,
                outcome="skipped",
                summary=reason,
            )
        )


async def _run_pass(
    session: AsyncSession,
    report: ConsolidationReport,
    name: str,
    body: Callable[[], Awaitable[int]],
) -> None:
    """Run one pass under the §8 continue-and-report contract.

    ``body`` returns the pass's LLM call count. A failure is caught, the
    session rolled back, and the pass recorded as ``failed(<error>)`` — the
    cycle continues, so the zero-LLM tail (projection) still runs on a flaky
    night and the run record is written regardless.
    """
    start = time.monotonic()
    held = _active_lock.get()
    deferred = held is not None and name in held.defer
    if held is not None and not deferred:
        # Descriptive only: a failed write never fails the pass.
        try:
            held.set_pass(name)
        except OSError as exc:
            log.warning("consolidation: could not record pass %s on the lock: %s", name, exc)
    entry = ConsolidationPass(name=name, status="ran")
    report.passes.append(entry)
    progress = _active_progress.get()
    if progress is not None:
        progress.send(
            ProgressEvent(
                phase="pass", done=_pass_position(name), total=len(PASS_ORDER), label=name
            )
        )
    budget = current_batch_wait_budget()
    before = (budget.counters(), budget.cancellations()) if budget is not None else None
    if budget is not None:
        budget.pass_name = name
    spend = current_spend_budget()
    if spend is not None:
        spend.pass_name = name
    try:
        if deferred:
            raise _KilledSkip(
                "deferred: an earlier run was killed during this pass; "
                "it runs again in the next cycle"
            )
        entry.llm_calls = await body()
    except _BudgetSkip as skipped:
        # the body's gather found more than the budget has left.
        entry.status = "skipped"
        entry.detail = str(skipped)
        _note_budget_skip(report, name)
    except (_EgressSkip, _EmbedSkip, _UnscopedBudgetSkip, _KilledSkip) as skipped:
        entry.status = "skipped"
        entry.detail = str(skipped)
    except Exception as exc:  # noqa: BLE001 — §8: continue and report
        with contextlib.suppress(Exception):
            await session.rollback()
        entry.status = "failed"
        # Stored in the CONSOLIDATION_RUN payload, so a credential a provider
        # echoed into the error is redacted first (security review 2026-10-25, Q13).
        entry.detail = redact_known_secrets(f"{type(exc).__name__}: {exc}")
        log.warning("consolidation: pass %s failed: %s", name, entry.detail)
    finally:
        entry.duration_seconds = time.monotonic() - start
        if budget is not None and before is not None:
            clause = _batch_wait_clause(
                before[0], budget.counters(), before[1], budget.cancellations()
            )
            if clause is not None:
                entry.batch_wait = clause
                entry.detail = clause if entry.detail is None else f"{entry.detail}; {clause}"
        if progress is not None:
            progress.send(
                PassEnded(
                    phase="pass_end",
                    done=_pass_position(name),
                    total=len(PASS_ORDER),
                    label=name,
                    outcome=_pass_outcome(report, entry),
                    duration_seconds=entry.duration_seconds,
                    summary=_pass_summary(report, entry, progress),
                )
            )


def _pass_outcome(report: ConsolidationReport, entry: ConsolidationPass) -> PassOutcome:
    """Whether a finished pass did all it set out to (the ``pass_end`` mark)."""
    if entry.status == "failed":
        return "failed"
    if entry.status == "skipped":
        return "skipped"
    if entry.batch_wait is not None:
        return "degraded"
    if entry.name == "extract" and (report.pending_retry or report.pending_failed):
        return "degraded"
    if entry.name == "census" and (report.semantic_degraded or report.census_probe_skipped):
        return "degraded"
    if entry.name == "utility" and report.utility_behavioural_skipped:
        return "degraded"
    if entry.name == "release" and report.release is not None and report.release.incomplete:
        return "degraded"
    return "ok"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


@dataclass(frozen=True)
class _Counter:
    """One :class:`ConsolidationReport` counter, phrased once for every renderer.

    The ``pass_end`` line, the report's pass line and the report's disclosures
    all read a counter's wording from here, so a new counter is described in
    one place and no two renderers phrase it differently. Every text is a
    format string: ``{n}`` is the count, ``{r}`` the report. The run-record key
    is ``field_name`` (the payload renames only ``pending_remaining``, as
    ``pending_backlog``), and the payload stays spelled out in
    :func:`_census_payload`, since it is a stored record format.
    """

    field_name: str
    #: The clause the ``pass_end`` line and the report's pass line print, or
    #: None for a counter only a disclosure names.
    phrase: str | None
    #: Print the clause at zero too (as ``zero``, when that is set).
    always: bool = False
    zero: str | None = None
    #: What the report's pass line adds to a non-zero clause: the consequence,
    #: or where to look for the cause.
    detail: str = ""
    #: The report's disclosure for a non-zero count, or None.
    disclosure: str | None = None
    #: The disclosure finishes the previous counter's disclosure line, and is
    #: left out when that line is.
    continues: bool = False

    def count(self, report: ConsolidationReport) -> int:
        return int(getattr(report, self.field_name))

    def clause(self, report: ConsolidationReport, *, detail: bool = False) -> str | None:
        n = self.count(report)
        if self.phrase is None:
            return None
        if n:
            text = self.phrase.format(n=n, r=report)
            return text + self.detail.format(n=n, r=report) if detail else text
        if self.zero is not None:
            return self.zero
        return self.phrase.format(n=n, r=report) if self.always else None


def _clauses(
    report: ConsolidationReport, counters: Sequence[_Counter], *, detail: bool = False
) -> list[str]:
    """The clauses of ``counters`` that print for this report, in order."""
    return [
        text for counter in counters if (text := counter.clause(report, detail=detail)) is not None
    ]


def _disclosures(report: ConsolidationReport, counters: Sequence[_Counter]) -> list[str]:
    """The report's disclosure lines for the non-zero ``counters``, in order."""
    lines: list[str] = []
    previous_shown = False
    for counter in counters:
        n = counter.count(report)
        text = counter.disclosure.format(n=n, r=report) if counter.disclosure and n else None
        if counter.continues:
            text = text if previous_shown else None
            if text is not None:
                lines[-1] += f" {text}"
        elif text is not None:
            lines.append(f"  {text}")
        previous_shown = text is not None
    return lines


#: Pass 0.5, the local-source refresh.
_REFRESH_COUNTERS = (
    _Counter("refresh_checked", "{n} checked", always=True),
    _Counter("refresh_updated", "{n} changed", zero="none changed", detail=" → re-extracting"),
    _Counter("refresh_missing", "{n} missing"),
    _Counter("refresh_absent_recorded", "{n} recorded as deleted"),
    _Counter(
        "refresh_refused",
        "{n} refused by the refresh roots",
        detail=" (`particles rules` names the cause and the fix)",
    ),
    _Counter("refresh_other_host", "{n} another host's (it pushes them)"),
    _Counter(
        "refresh_origin_unknown",
        "{n} with no recorded host",
        detail=" (`particles rules` names the fix)",
    ),
)

#: Why pass 0.5 read no local source (``refresh_skipped``): the reason both
#: renderers print, and the fix the report adds.
_REFRESH_SKIPS: dict[str, tuple[str, str]] = {
    "cwd_store": (
        "the store may be one a repository shipped",
        "name a store of your own outside any repository with an absolute "
        "DATABASE_URL to refresh it",
    ),
    "store_writable_by_others": (
        "other users can write the store",
        "remove group and other write permission from the store file, its SQLite "
        "sidecars and its directory to refresh it",
    ),
    "config_writable_by_others": (
        "other users can write the config file that chooses the refresh roots",
        "remove their write access, or move it to a directory only you may write, to refresh them",
    ),
}

#: Pass 1, the extract catch-up: what became of the snapshots it tried.
_EXTRACT_COUNTERS = (
    _Counter(
        "pending_failed",
        "{n} failed",
        disclosure="{n} snapshot(s) failed to extract; the log names each one and why.",
    ),
    _Counter(
        "pending_retry",
        "{n} left for retry",
        disclosure="{n} snapshot(s) left PENDING after failed LLM calls. "
        "A later run retries them after the snapshots not yet tried.",
    ),
    _Counter(
        "pending_partial",
        "{n} kept part of their read",
        disclosure="{n} of them kept the chunks that answered, "
        "and their retry reads only the rest.",
        continues=True,
    ),
    _Counter(
        "pending_waiting",
        "{n} waiting on a partial whole read",
        disclosure="{n} snapshot(s) wait on an earlier snapshot of their entry that "
        "holds a partial whole read; the log names each one. "
        "`particles reindex <entry>` releases a wait by hand.",
    ),
    _Counter(
        "pending_empty",
        "{n} with no beliefs",
        disclosure="{n} snapshot(s) completed with no beliefs. "
        "`particles lint` lists them as EMPTY_COMPLETE_SNAPSHOT.",
    ),
    _Counter("pending_revision_settled", "{n} revision pair(s) settled"),
    # The restatement match.
    _Counter("pending_restated", "{n} restated claim(s) carried forward"),
    _Counter("pending_restatement_lineage", "{n} restatement(s) recorded as updates"),
    _Counter("pending_restatement_shadow", "{n} would-be restatement carry(ies)"),
    _Counter("pending_restatement_unasked", "{n} restatement pair(s) unasked"),
    # The stated question.
    _Counter("pending_still_stated_kept", "{n} claim(s) kept as still stated"),
    _Counter("pending_still_stated_shadow", "{n} would-be still-stated keep(s)"),
    _Counter(
        "pending_reset_stale",
        None,
        disclosure="{n} snapshot(s) stranded IN_PROGRESS by an interrupted run "
        "were returned to PENDING.",
    ),
)

#: Pass 1's remainder, which the report's pending line puts in parentheses.
_PENDING_REMAINING = _Counter("pending_remaining", "{n} remain")

#: Pass 1's snapshots set aside rather than tried, after the pending line's remainder.
_EXTRACT_SET_ASIDE = (
    _Counter("pending_collapsed", "skipped {n} superseded snapshot(s)"),
    _Counter("pending_refused", "{n} declined by the extraction model and now held"),
    _Counter(
        "pending_held",
        "{n} held: refused (see `particles curate`, or "
        "`particles extract --all-pending --retry-refused`)",
    ),
    _Counter(
        "pending_deferred_metered",
        "{n} left for a later run by the per-agent-key share "
        "(consolidation.max_pending_per_metered_principal)",
    ),
)

#: Pass 2, the reconcile sweep.
_RECONCILE_DEMOTED = _Counter("reconcile_demoted", "demoted {n} superseded claim(s)", always=True)

#: Pass 2b, the same-subject update sweep. The ``pass_end`` line
#: puts the probe count after the first.
_UPDATE_COUNTERS = (
    _Counter("update_demoted", "retired {n} replaced claim(s)", always=True),
    _Counter("update_fixed_slot", "{n} fixed-slot pair(s) sent to review"),
    _Counter(
        "update_attribution_declined",
        "{n} of {r.update_gathered_pairs} gathered pair(s) declined by attribution",
    ),
    _Counter(
        "update_observer_declined",
        "{n} of {r.update_gathered_pairs} gathered pair(s) declined by observer scope",
    ),
    _Counter(
        "update_previously_cleared",
        "{n} previously cleared",
        disclosure="update sweep: {n} pair(s) skipped as previously cleared "
        "(not counted against consolidation.max_update_probes)",
    ),
    _Counter(
        "update_cap_reached",
        "cap {r.update_probe_cap} reached, {r.update_not_reached} not reached",
        disclosure="update probe: {r.update_probes_run:,} of {r.update_candidate_pairs:,} "
        "pairs probed; cap {r.update_probe_cap:,} reached (consolidation.max_update_probes; "
        "pairs are probed by tier, near-identical restatements last, then by content "
        "cosine, highest first, so the {r.update_not_reached:,} not reached rank below "
        "every probed pair{r.update_tier_left})",
    ),
)

#: Pass 3, the census: pairs the probe-verdict ledger let it skip.
_CONTRADICTION_CLEARED = _Counter(
    "contradiction_previously_cleared",
    "{n} previously cleared",
    disclosure="contradiction probe: {n} pair(s) skipped as previously cleared (both "
    "claims unchanged since a probe answered no; not counted against "
    "audit.max_contradiction_probes)",
)


def _embed_clause(embed: EmbedBackfillReport) -> str:
    """What the embed pass did, for the ``pass_end`` line and the report."""
    if embed.skipped_reason is not None:
        parts = [
            f"{_plural(embed.still_missing, 'belief')} without a vector, "
            f"not filled ({embed.skipped_reason})"
        ]
    else:
        parts = [f"filled {_plural(embed.filled, 'belief')} stored without a vector"]
    if embed.still_missing and embed.skipped_reason is None:
        parts.append(f"{embed.still_missing} still without one")
    if embed.refused:
        parts.append(f"{embed.refused} changed by another writer first")
    if embed.other_model:
        parts.append(
            f"{_plural(embed.other_model, 'belief')} embedded with another model, "
            "which no search reads until a re-embed"
        )
    return ", ".join(parts)


def _validity_clause(summary: RegenerateSummary) -> str:
    """What the validity pass did, for the ``pass_end`` line and the report."""
    parts = [
        f"dated {summary.set} of {_plural(summary.scope, 'undated or stale claim')} "
        "from their prose"
    ]
    if summary.cleared:
        parts.append(f"cleared {_plural(summary.cleared, 'stale default')}")
    if summary.failed:
        parts.append(f"{summary.failed} failed")
    coverage = summary.census.get("coverage")
    if isinstance(coverage, float):
        parts.append(f"{coverage:.1%} of active claims dated")
    return ", ".join(parts)


def _validity_payload(summary: RegenerateSummary) -> dict[str, object]:
    """The validity pass's counts for the run record, its failed ids capped."""
    return {**summary.as_dict(), "failed_ids": summary.failed_ids[:_VALIDITY_FAILED_IDS]}


#: How many failed claim ids the run record names; the count is always whole.
_VALIDITY_FAILED_IDS = 20


def _pass_summary(
    report: ConsolidationReport, entry: ConsolidationPass, progress: _RunProgress
) -> str:
    """One line on what a finished pass did, for its ``pass_end`` event.

    Built from the report fields the pass wrote; the full report still prints
    at the end. A failed pass reports its error.
    """
    if entry.status == "failed":
        return entry.detail or "failed"
    if entry.status == "skipped":
        return entry.detail or "skipped"
    parts: list[str]
    match entry.name:
        case "refresh":
            skip = _REFRESH_SKIPS.get(report.refresh_skipped or "")
            parts = [f"skipped: {skip[0]}"] if skip else _clauses(report, _REFRESH_COUNTERS)
        case "extract":
            _done, attempted = progress.counters.get("extract", (0, 0))
            parts = [
                f"{report.pending_extracted} of {attempted} extracted",
                *_clauses(report, (*_EXTRACT_COUNTERS, _PENDING_REMAINING)),
            ]
        case "embed" if report.embed is not None:
            parts = [_embed_clause(report.embed)]
        case "validity" if report.validity is not None:
            parts = [_validity_clause(report.validity)]
        case "reconcile":
            parts = _clauses(report, (_RECONCILE_DEMOTED,))
            parts.append(
                f"probed {report.reconcile_probes_run} of "
                f"{_plural(report.reconcile_candidate_pairs, 'pair')}"
            )
        case "reconcile_updates":
            retired, *rest = _clauses(report, _UPDATE_COUNTERS)
            parts = [
                retired,
                f"probed {report.update_probes_run} of "
                f"{_plural(report.update_candidate_pairs, 'pair')}",
                *rest,
            ]
        case "paraphrases" if report.paraphrases is not None:
            parts = [
                render_paraphrases_line(report.paraphrases)
                .strip()
                .removeprefix("paraphrases")
                .strip()
            ]
        case "reanchor" if report.reanchor is not None:
            parts = [
                render_reanchor_line(report.reanchor).strip().removeprefix("re-anchor").strip()
            ]
        case "release" if report.release is not None:
            parts = [render_release_line(report.release).strip().removeprefix("release").strip()]
        case "restated_links" if report.restated_links is not None:
            parts = [
                render_restated_line(report.restated_links)
                .strip()
                .removeprefix("restated links")
                .strip()
            ]
        case "census":
            parts = [_plural(report.headline_contradictions, "contradiction")]
            if report.semantic_degraded or report.census_probe_skipped:
                parts[0] += " (not probed)"
            elif report.contradiction_candidate_pairs:
                parts.append(
                    f"probed {report.contradiction_probes_run} of "
                    f"{_plural(report.contradiction_candidate_pairs, 'pair')}"
                )
                if report.contradiction_reached_pairs:
                    parts.append(
                        f"{report.contradiction_reached_probed} of "
                        f"{report.contradiction_reached_pairs} reached"
                    )
            changes = report.census_changes
            if changes is not None and changes.census_changes:
                parts.append(
                    f"{_plural(changes.census_changes, 'change')} put to the update question, "
                    f"{changes.census_changes_disclosed} to disclose"
                )
            if not report.semantic_degraded:
                parts.extend(_clauses(report, (_CONTRADICTION_CLEARED,)))
            parts.append(_plural(report.duplicate_groups_total, "duplicate group"))
            if report.duplicate_cross_subject_groups:
                parts.append(f"{report.duplicate_cross_subject_groups:,} across subjects")
            withheld = sum(n for n in report.duplicate_withheld.values() if n)
            if withheld:
                parts.append(f"{_plural(withheld, 'candidate pair')} withheld")
            parts.append(f"{report.headline_stale} stale")
        case "disclose" if report.disclosure is not None:
            parts = [
                render_disclosure_line(report.disclosure)
                .strip()
                .removeprefix("contradiction disclosure:")
                .strip()
            ]
        case "curation":
            parts = [f"{_plural(report.curation_queue_total, 'card')} queued"]
            reach = report.curation_reach or {}
            if reach.get("applied"):
                parts.append(f"{reach.get('awake', 0)} awake, {reach.get('dormant', 0)} dormant")
            if report.curation_session_bound:
                parts.append(
                    f"{_plural(report.curation_session_bound, 'session-moment claim')} "
                    "not asked for a subject"
                )
        case "utility":
            events = report.utility_literal + report.utility_behavioural
            parts = [
                f"{_plural(report.utility_sessions_mined, 'session')} mined",
                f"+{_plural(events, 'utility event')}",
            ]
        case "abstraction" if report.abstraction is not None:
            parts = [
                f"{len(report.abstraction.proposed_event_ids)} proposed",
                f"{len(report.abstraction.promoted_particle_ids)} promoted",
            ]
        case "projection" if report.projection is not None:
            parts = [f"re-rendered {_plural(report.projection.get('rendered', 0), 'memory file')}"]
        case "rank_lift" if report.rank_lift is not None:
            parts = [render_rank_lift_lines(report.rank_lift)[0].strip()]
        case "measure" if report.closure is not None:
            parts = [line.strip() for line in render_closure_lines(report.closure, None)]
        case "group_titles" if report.group_titles is not None:
            parts = [render_cycle_line(report.group_titles)]
        case "subject_classes" if report.subject_classes is not None:
            parts = [render_class_fill_line(report.subject_classes)]
        case "stitch" if report.stitch is not None:
            parts = [render_stitch_line(report.stitch)]
        case _:
            parts = [_plural(entry.llm_calls, "LLM call")]
    line = ", ".join(parts)
    if entry.batch_wait is not None:
        line += f" ({entry.batch_wait})"
    return line


def _batch_wait_clause(
    before: tuple[int, int, int, int],
    after: tuple[int, int, int, int],
    cancel_before: tuple[int, int, int, int],
    cancel_after: tuple[int, int, int, int],
) -> str | None:
    """What the batch-wait budget did during one pass, or None.

    A cancelled batch reports what it kept, re-ran and lost rather than
    calling its whole set unavailable.
    """
    cut, _cut_requests, seq_sets, seq_requests = (a - b for a, b in zip(after, before, strict=True))
    cancelled, kept, rerun, lost = (a - b for a, b in zip(cancel_after, cancel_before, strict=True))
    parts: list[str] = []
    if cut:
        parts.append(f"{cut} batch(es) cut short by the batch-wait budget")
    if cancelled:
        parts.append(
            f"{cancelled} batch(es) cancelled ({kept} kept, {rerun} re-run, {lost} unavailable)"
        )
    if seq_sets:
        parts.append(
            f"batch-wait budget spent: {seq_sets} set(s), "
            f"{seq_requests} request(s) sequential at full price"
        )
    return "; ".join(parts) if parts else None


async def _delta_scope_ids(session: AsyncSession, watermark: datetime) -> frozenset[str]:
    """The §4 delta scope: particles changed since ``watermark`` + particles
    from corpus entries deposited since + particles whose adjudicability
    default was rewritten since, threaded through the
    at-least-one-side-in-scope seams unchanged.

    The third term reads ``MODALITY_RECLASSIFIED`` events rather than the
    stamp's timestamp: an event is written for an operator verdict and for a
    value a regeneration run changed, never for a restamp that confirmed the
    stored value, so a confirming run queues nothing to re-pair.
    The fourth reads ``EMBEDDING_BACKFILLED`` events the same way: a belief the
    embed pass gave a vector keeps its old ``asserted_at``, and is paired by the
    run that filled it and the next.
    """
    from particles.corpus.store import list_entry_ids_created_since

    changed = await get_particle_ids_changed_since(session, watermark)
    entry_ids = await list_entry_ids_created_since(session, watermark)
    if entry_ids:
        changed |= await get_particle_ids_for_entries(session, entry_ids)
    changed |= await reclassified_particle_ids_since(session, watermark)
    changed |= await embedding_backfilled_particle_ids_since(session, watermark)
    return frozenset(changed)


async def catchup_listing(session: AsyncSession) -> tuple[list[PendingSnapshot], int]:
    """The catch-up's PENDING listing with held snapshots left out, and how many were.

    A snapshot a current refusal holds is still owed, but the
    catch-up neither lists nor claims it, so it does not move the
    order of the snapshots that are listed.
    """
    from particles.corpus.store import list_pending_snapshots_for_catchup
    from particles.ingest.refusal_hold import held_snapshot_ids

    pending = await list_pending_snapshots_for_catchup(session)
    held = await held_snapshot_ids(session, snapshot_ids=[p.snapshot_id for p in pending])
    return [p for p in pending if p.snapshot_id not in held], len(held)


async def _count_backlog(session: AsyncSession, report: ConsolidationReport) -> int:
    """Disclose the PENDING backlog without extracting (the degraded pass 1)."""
    pending, report.pending_held = await catchup_listing(session)
    report.pending_total = len(pending)
    report.pending_remaining = len(pending)
    report.pending_oldest_at = min((p.waiting_since for p in pending), default=None)
    return 0


async def _pass_refresh(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 0.5: re-check every LAZY ``file://`` entry against the file on disk.

    The pass — the wire that makes the loop close unattended: edit
    ``AGENTS.md`` → tonight's run stats a changed mtime → the hash differs → a
    RESPONSE snapshot lands PENDING → pass 1 extracts it → the §2 generation
    cascade retires the prior generation → pass 2 sweeps cross-entry → pass 6
    re-renders the projection.

    Returns 0: the pass makes no LLM calls at all — its cost is a ``stat`` per
    entry plus a read + SHA-256 only for the files whose mtime moved.
    Per-entry failures are disclosed and never fatal (§8). On a store that
    resolves against the working directory or lies in a git work tree
    (:func:`~particles.corpus.fetch.cwd_relative_store`) it reads nothing and
    records ``refresh_skipped``.
    """
    from particles.corpus.fetch import (
        RefreshRefusal,
        config_file_judgement,
        cwd_relative_store,
        store_refusal,
    )
    from particles.corpus.origin import count_file_entries_by_origin
    from particles.corpus.refresh_outcome import RefreshOutcome
    from particles.corpus.store import list_refreshable_local_entries
    from particles.operations.corpus_refresh import refresh_entries

    if (store := cwd_relative_store(session)) is not None and (
        store_refusal(session) is RefreshRefusal.STORE_WRITABLE_BY_OTHERS
    ):
        # Rows other users may have written choose no host file either
        # (security review 2026-10-27-1, G16).
        report.refresh_skipped = RefreshRefusal.STORE_WRITABLE_BY_OTHERS.value
        log.warning(
            "consolidation: other users can write the store %s, so its local sources are "
            "not refreshed. Remove group and other write permission from the store file.",
            store,
        )
        return 0
    if store is not None:
        # a store found in the working directory, or in a git
        # work tree, chooses no host file to read (security review
        # 2026-10-26-1, W15). Every entry this pass lists is a local one, so the pass
        # reads nothing and says why; the other passes run.
        report.refresh_skipped = "cwd_store"
        log.warning(
            "consolidation: the store %s resolves against the working directory, lies inside "
            "a git work tree, or is another user's file, so its local sources are not "
            "refreshed. Name a store of your own outside any repository with an absolute "
            "DATABASE_URL.",
            store,
        )
        return 0

    if (config := config_file_judgement()) is not None:
        # The config chooses the roots the refresh reads.
        report.refresh_skipped = RefreshRefusal.CONFIG_WRITABLE_BY_OTHERS.value
        log.warning(
            "consolidation: the config file %s is %s, and it chooses the roots the refresh "
            "reads, so its local sources are not refreshed.",
            config[0],
            config[1].cause,
        )
        return 0

    entries = await list_refreshable_local_entries(session)
    by_origin = await count_file_entries_by_origin(session, lazy_only=True)
    report.refresh_other_host = by_origin.other_hosts
    report.refresh_origin_unknown = by_origin.unstamped
    cap = get_config().local_refresh.max_entries
    report.refresh_remaining = max(0, len(entries) - cap)
    planned = min(len(entries), cap)
    _count("refresh", 0, planned, "entries")

    async for result in refresh_entries(session, (entry_id for entry_id, _ in entries[:cap])):
        report.refresh_checked += 1
        _count("refresh", report.refresh_checked, planned, "entries")
        match result.outcome:
            case None:  # §8: continue the sweep, disclose
                log.warning(
                    "consolidation: refresh failed for %s: %s", result.entry_id[:8], result.error
                )
            case RefreshOutcome.MISSING:
                report.refresh_missing += 1
            case RefreshOutcome.ABSENT_RECORDED:
                report.refresh_absent_recorded += 1
            case RefreshOutcome.UNCHANGED_MTIME:
                report.refresh_unchanged_mtime += 1
            case RefreshOutcome.UNCHANGED_HASH:
                report.refresh_unchanged_hash += 1
            case RefreshOutcome.CHANGED:
                report.refresh_updated += 1
            case RefreshOutcome.REFUSED:
                report.refresh_refused += 1
    return 0


async def _pass_extract(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 1: extract PENDING snapshots, least-tried then oldest, capped per run (§3.1).

    Under ``consolidation.extract_budget_usd`` the pass reads in
    rounds until that budget is spent instead (:func:`_pass_extract_budgeted`),
    measured against the run's usage scope.

    Level-triggered like the harvest — the corpus is the state; a
    capped run discloses the remainder and the next run continues. Per-snapshot
    failures are disclosed, never fatal (mirroring the audit's extract loop).

    Under ``consolidation.extract_batching`` (default on) the capped
    set runs as concurrent per-snapshot tasks whose LLM requests merge into
    one pooled batch; ``false`` restores this serial loop exactly.
    The pooled cap counts distinct corpus entries, so a transcript with six
    pending snapshots takes one slot of the cap rather than six.
    """
    # Deferred import: the pipeline pulls the extractor registry / LLM stack;
    # load it only when there is something to extract (AGENTS.md case 2).
    from particles.corpus.store import reset_stale_in_progress
    from particles.operations.extract import collapse_superseded_pending, extract_snapshot

    # A run killed mid-extraction leaves its claims IN_PROGRESS, where no
    # PENDING-filtered listing sees them again. ``extract --all-pending`` has
    # reset them since 0.42.2; the nightly pass never did, so a claim stranded
    # in July was still stranded in September.
    stale_minutes = get_config().extraction.stale_in_progress_minutes
    stale = await reset_stale_in_progress(
        session, older_than=_utcnow() - timedelta(minutes=stale_minutes)
    )
    await session.commit()
    report.pending_reset_stale = len(stale)
    if stale:
        log.warning(
            "consolidation: reset %d stale IN_PROGRESS snapshot(s) to PENDING "
            "(claimed more than %g min ago)",
            len(stale),
            stale_minutes,
        )

    # collapse before listing. Oldest-first plus one snapshot per
    # entry per pooled run otherwise drains a 35-edit MEMORY.md over 35 nights,
    # every one of them extracting a generation the file no longer holds.
    report.pending_collapsed = (await collapse_superseded_pending(session)).snapshots

    pending, report.pending_held = await catchup_listing(session)
    report.pending_total = len(pending)
    policy = OrderPolicy.from_config()
    # every class's backlog, before anything is read; the paths
    # that skip the pass leave it as the record.
    report.extract_classes = summarise_classes(
        pending, (), pending, policy, BacklogFloor(share=policy.backlog_share)
    )
    if pending and not purpose_allowed("extraction"):
        # no snapshot is claimed, so each stays PENDING with its
        # attempt count unchanged and resumes on the first run after the
        # policy opens. The reason is derived from the posture, never stored.
        host, port, _ = purpose_endpoint("extraction")
        report.pending_remaining = report.pending_total
        report.pending_oldest_at = await _oldest_pending_at(session)
        await session.commit()
        raise _EgressSkip(
            f"egress: network.egress does not allow the extraction endpoint "
            f"{host}:{port}; {len(pending)} snapshot(s) stay PENDING"
        )
    batching = get_config().consolidation.extract_batching
    run_spend = current_spend_budget()
    run_left = None if run_spend is None else run_spend.budget_usd - run_spend.spent()
    usage = _active_usage.get()
    limit = pass_one_limit(run_left) if usage is not None else None
    if limit is not None and not extraction_route_priced():
        # no dollar can be read, so the budget cannot mean anything.
        report.extract_budget = ExtractBudgetSummary(
            budget_usd=get_config().consolidation.extract_budget_usd or 0.0,
            limit_usd=limit,
            stopped_by="unpriced",
        )
        log.warning(
            "consolidation: consolidation.extract_budget_usd is set but the extraction "
            "model has no llm.price_per_mtok entry; pass 1 runs unbudgeted"
        )
        limit = None
    if limit is not None and usage is not None:
        floor = BacklogFloor(share=policy.backlog_share)
        admitted_ids: set[str] = set()
        extracted = await _pass_extract_budgeted(
            session, report, pending, limit, usage, floor=floor, admitted_out=admitted_ids
        )
        await _close_extract_classes(session, report, pending, admitted_ids, policy, floor)
        return extracted
    selected, deferred, held = _selection_with_floor(pending, batching=batching)
    chosen = [(item.entry_id, item.snapshot_id) for item in selected]
    floor = BacklogFloor(share=policy.backlog_share, held_slots=held, applied=held > 0)
    if current_spend_budget() is not None:
        # price the chosen snapshots before the first call.
        estimate, _ = await extraction_plan_estimate(session, chosen, batching=batching)
        reason = _budget_skip_reason("extract", estimate)
        if reason is not None:
            report.pending_remaining = report.pending_total
            report.pending_oldest_at = await _oldest_pending_at(session)
            await session.commit()
            raise _BudgetSkip(reason)
    _disclose_metered_deferral(report, deferred)
    if batching:
        # The pooled tasks open sessions of their own; end this one's read so
        # it does not pin a connection for the whole pass.
        await session.commit()
        # an absence makes no model call, so it joins no batch;
        # the absences the cap admitted are processed after the pooled
        # RESPONSE work, in this session.
        absent_ids = {item.snapshot_id for item in pending if item.absent}
        extracted = await _pass_extract_pooled(
            [pair for pair in chosen if pair[1] not in absent_ids], report
        )
        absences = [
            item for item in pending if item.absent and (item.entry_id, item.snapshot_id) in chosen
        ]
        if absences:
            extracted = await _pass_extract_serial(session, absences, report, extract_snapshot)
    else:
        chosen_serial = selected
        # the absences the cap admitted run after the RESPONSE work.
        extracted = await _pass_extract_serial(
            session,
            absences_last(chosen_serial, [item.absent for item in chosen_serial]),
            report,
            extract_snapshot,
        )
    await _close_extract_classes(
        session, report, pending, {item.snapshot_id for item in selected}, policy, floor
    )
    return extracted


async def _close_extract_classes(
    session: AsyncSession,
    report: ConsolidationReport,
    start: Sequence[PendingSnapshot],
    admitted: set[str],
    policy: OrderPolicy,
    floor: BacklogFloor,
) -> None:
    """Fill the ``extract_classes`` block and ``oldest waiting since`` from one listing."""
    end, _ = await catchup_listing(session)
    report.extract_classes = summarise_classes(start, admitted, end, policy, floor)
    report.pending_oldest_at = min((p.waiting_since for p in end), default=None)


async def _pass_extract_budgeted(
    session: AsyncSession,
    report: ConsolidationReport,
    pending: Sequence[PendingSnapshot],
    limit: float,
    usage: UsageAccumulator,
    *,
    floor: BacklogFloor | None = None,
    admitted_out: set[str] | None = None,
) -> int:
    """Pass 1 under ``consolidation.extract_budget_usd``: rounds until it is spent.

    Gather / decide / apply per round: the candidates are each unfinished
    entry's oldest pending snapshot in §4's order, priced twice from the read
    plan; :func:`~particles.core.spend_budget.admit_round` decides; the round
    runs as one pooled pass (or, unbatched, one snapshot at a time). Between
    rounds the pass reads what the round actually cost from the run's usage
    scope, which is what each class's factor is fitted on. A snapshot handed
    back PENDING ends its entry's run. The batch adapter's chunk check is held
    to the limit for the whole pass, the measured backstop.

    A round reads one queue class. While the backlog has an
    eligible head, the transcript class is held back by
    :func:`~particles.operations.pass_one_order.transcript_hold`: a share of
    the budget and the slots, and the last round the pass can start. What it
    held is written to ``floor``; the admitted snapshot ids to ``admitted_out``.
    """
    from particles.operations.extract import extract_snapshot

    cfg = get_config().consolidation
    policy = OrderPolicy.from_config()
    floor = floor if floor is not None else BacklogFloor(share=policy.backlog_share)
    batching = cfg.extract_batching
    summary = ExtractBudgetSummary(
        budget_usd=cfg.extract_budget_usd if cfg.extract_budget_usd is not None else limit,
        limit_usd=limit,
    )
    report.extract_budget = summary
    start = usage.snapshot().priced_cost_usd

    def spent() -> float:
        return usage.snapshot().priced_cost_usd - start

    wait = current_batch_wait_budget()
    wait_start = wait.spent_seconds if wait is not None else 0.0
    wait_share = wait.budget_seconds * cfg.extract_batch_wait_share if wait is not None else None
    ceiling = cfg.max_pending_entries
    rates: dict[str, ClassRate] = {}
    prices: dict[str, RoundCandidate] = {}
    finished: set[str] = set()
    passed: set[str] = set()
    admitted_total = 0
    slowest = 0.0
    # each metered principal's share, summed over the rounds.
    metered_used: dict[str, int] = {}
    metered_deferred: dict[str, PendingSnapshot] = {}
    listing: Sequence[PendingSnapshot] = pending
    backstop = SpendBudget(
        budget_usd=start + limit,
        spent=lambda: usage.snapshot().priced_cost_usd,
        estimate_chunk=estimate_batch_chunk,
        pass_name="extract",
    )
    with spend_budget(backstop):
        while True:
            if admitted_total >= ceiling:
                summary.stopped_by = "ceiling"
                break
            if batching and len(summary.rounds) >= cfg.extract_max_rounds:
                summary.stopped_by = "rounds"
                break
            if batching and wait is not None and wait_share is not None and summary.rounds:
                used = wait.spent_seconds - wait_start
                if (
                    used + slowest > wait_share
                    or wait.live_remaining() < wait.min_remaining_seconds
                ):
                    summary.stopped_by = "batch_wait"
                    break
            heads, set_aside = _within_metered_share(
                _round_heads(order_pass_one(listing, policy), finished),
                len(listing),
                dict(metered_used),
            )
            metered_deferred.update((item.snapshot_id, item) for item in set_aside)
            if not heads:
                summary.stopped_by = "queue"
                break
            left = ceiling - admitted_total
            window = round_window(heads, max(20, 2 * left), policy)
            candidates = await price_candidates(session, window, prices, batched=batching)
            await session.commit()
            # the transcript class yields the last round the pass
            # can start while the backlog waits, judged by the round limit and
            # by pass 1's batch-wait share with tonight's slowest round.
            last_round = batching and (
                len(summary.rounds) + 1 >= cfg.extract_max_rounds
                or (
                    wait is not None
                    and wait_share is not None
                    and bool(summary.rounds)
                    and (wait.spent_seconds - wait_start) + 2 * slowest > wait_share
                )
            )
            hold = transcript_hold(
                candidates,
                limit_usd=limit,
                remaining_usd=limit - spent(),
                share=policy.backlog_share,
                ceiling=ceiling,
                slots_left=left,
                last_round=last_round,
            )
            admission = admit_round(
                candidates,
                remaining_usd=limit - spent(),
                limit_usd=limit,
                rates=rates,
                slots=left if batching else 1,
                holds={"transcripts": hold} if hold is not None else None,
            )
            if hold is not None and not admission.admitted:
                # The backlog could not use what was held (a calibrated charge
                # above what is left, every head passed over): the floor never
                # costs a round it cannot use, so admit without it.
                hold = None
                admission = admit_round(
                    candidates,
                    remaining_usd=limit - spent(),
                    limit_usd=limit,
                    rates=rates,
                    slots=left if batching else 1,
                )
            if hold is not None:
                floor.applied = True
                floor.held_usd = max(floor.held_usd, round(hold.usd, 6))
                if hold.max_slots is not None:
                    floor.held_slots = max(floor.held_slots, left - hold.max_slots)
                if hold.excluded and admission.queue_class == "backlog":
                    floor.round_reserved = True

            for snapshot_id in admission.too_large:
                if snapshot_id not in summary.too_large:
                    summary.too_large.append(snapshot_id)
            by_id = {h.snapshot_id: h for h in window}
            finished.update(by_id[sid].entry_id for sid in admission.too_large)
            passed.update(admission.passed_over)
            if not admission.admitted:
                summary.stopped_by = "budget"
                break
            chosen = [(by_id[sid].entry_id, sid) for sid in admission.admitted]
            if admitted_out is not None:
                admitted_out.update(admission.admitted)
            spent_before = spent()
            wait_before = wait.spent_seconds if wait is not None else 0.0
            account: list[bool] = []
            if batching:
                await _pass_extract_pooled(chosen, report, account_level_out=account)
            else:
                await _pass_extract_serial(
                    session,
                    [by_id[sid] for sid in admission.admitted],
                    report,
                    extract_snapshot,
                    account_level_out=account,
                )
            round_spent = spent() - spent_before
            round_wait = (wait.spent_seconds if wait is not None else 0.0) - wait_before
            slowest = max(slowest, round_wait)
            admitted_total += len(chosen)
            for sid in admission.admitted:
                # A head set aside in an earlier round can be admitted once an
                # earlier head of its principal is finished without a read.
                metered_deferred.pop(sid, None)
                if (principal := by_id[sid].metered_principal) is not None:
                    metered_used[principal] = metered_used.get(principal, 0) + 1
            klass = admission.klass or "unknown"
            rates[klass] = rates.get(klass, ClassRate()).plus(
                snapshots=len(chosen), spent_usd=round_spent, estimated_usd=admission.estimated_usd
            )
            summary.rounds.append(
                ExtractRound(
                    klass=klass,
                    queue_class=admission.queue_class,
                    bounded=admission.bounded,
                    admitted=len(chosen),
                    charged_usd=round(admission.charged_usd, 6),
                    estimated_usd=round(admission.estimated_usd, 6),
                    worst_case_usd=round(admission.worst_case_usd, 6),
                    spent_usd=round(round_spent, 6),
                    wait_seconds=round(round_wait, 3),
                )
            )
            summary.worst_case_usd = round(admission.worst_case_usd, 6)
            listing, _ = await catchup_listing(session)
            still = {item.snapshot_id for item in listing}
            # A snapshot handed back PENDING ends its entry's run.
            finished.update(entry_id for entry_id, sid in chosen if sid in still)
            passed.difference_update(sid for _, sid in chosen)
            if account:
                summary.stopped_by = "failure"
                break
            if backstop.skipped_requests:
                summary.stopped_by = "budget"
                break
    absences = [item for item in order_pass_one(pending, policy) if item.absent][
        : max(0, ceiling - admitted_total)
    ]
    if admitted_out is not None:
        admitted_out.update(item.snapshot_id for item in absences)
    if absences:
        # an absence makes no model call; it follows the rounds.
        await _pass_extract_serial(session, absences, report, extract_snapshot)
    _disclose_metered_deferral(report, list(metered_deferred.values()))
    summary.admitted = admitted_total
    summary.passed_over = len(passed)
    summary.spent_usd = round(spent(), 6)
    summary.estimated_usd = round(sum(r.estimated_usd for r in summary.rounds), 6)
    summary.factor = {
        k: round(f, 4) for k, rate in rates.items() if (f := rate.factor()) is not None
    }
    summary.factor_snapshots = {k: rate.snapshots for k, rate in rates.items()}
    summary.skipped_requests = backstop.skipped_requests
    if report.budget is not None and backstop.skipped_requests:
        report.budget.skipped_chunks += backstop.skipped_chunks
        report.budget.skipped_requests += backstop.skipped_requests
        report.budget.exhausted_in_pass = report.budget.exhausted_in_pass or "extract"
    _finish_pending_counts(report)
    return report.pending_extracted


def _round_heads(ordered: Sequence[PendingSnapshot], finished: set[str]) -> list[PendingSnapshot]:
    """Each unfinished entry's oldest pending snapshot, in the order entries first appear.

    Absences are left out: they make no model call and follow the rounds.
    """
    heads: dict[str, PendingSnapshot] = {}
    for item in ordered:
        if item.absent or item.entry_id in finished:
            continue
        held = heads.get(item.entry_id)
        if held is None or (item.captured_at, item.snapshot_id) < (
            held.captured_at,
            held.snapshot_id,
        ):
            heads[item.entry_id] = item
    return list(heads.values())


def _extract_selection(
    pending: Sequence[PendingSnapshot], *, batching: bool
) -> list[tuple[str, str]]:
    """``(entry_id, snapshot_id)`` pass 1 would extract from the catch-up queue.

    The queue classes in order (priority, stale, transcripts newest
    session first, backlog; :func:`~particles.operations.pass_one_order.order_pass_one`),
    with the backlog floor's slots held from the transcripts. The
    pooled pass then takes one snapshot per entry up to the cap;
    the serial loop takes the first ``cap`` snapshots. The plan preview calls
    this same function, so it shows the set the run will take.
    """
    chosen, _ = _selection_with_share(pending, batching=batching)
    return [(item.entry_id, item.snapshot_id) for item in chosen]


def _selection_with_share(
    pending: Sequence[PendingSnapshot], *, batching: bool
) -> tuple[list[PendingSnapshot], list[PendingSnapshot]]:
    """Pass 1's chosen snapshots, and those the per-principal share set aside.

    The pooled pass counts the share after taking one snapshot per entry, so a
    later snapshot of a chosen entry never uses it; the serial loop counts each
    snapshot it would take.
    """
    chosen, deferred, _ = _selection_with_floor(pending, batching=batching)
    return chosen, deferred


def _selection_with_floor(
    pending: Sequence[PendingSnapshot], *, batching: bool
) -> tuple[list[PendingSnapshot], list[PendingSnapshot], int]:
    """:func:`_selection_with_share`, with the slots the backlog floor held.

    In one unbudgeted round the classes are taken in order, and while the
    backlog has candidates the transcripts stop :func:`held_slots` short of
    the cap, so the backlog fills the rest. Nothing is held when there is no
    transcript or no backlog candidate.
    """
    cap = get_config().consolidation.max_pending_entries
    policy = OrderPolicy.from_config()
    ordered = order_pass_one(pending, policy)
    items = _entry_heads(ordered) if batching else ordered
    classes = [queue_class(item, policy) for item in items]
    held = (
        held_slots(cap, policy.backlog_share, classes.count("backlog"))
        if "transcripts" in classes
        else 0
    )
    admitted, deferred = _within_metered_share(
        items, cap, {}, transcript_limit=cap - held if held else None, policy=policy
    )
    return admitted, deferred, held


def _entry_heads(ordered: Sequence[PendingSnapshot]) -> list[PendingSnapshot]:
    """Each entry's first snapshot in ``ordered``, in the order entries first appear.

    A pooled run takes at most one snapshot per entry. Applying
    that rule after slicing the queue to the cap spent a slot on every later
    snapshot of an entry already chosen: on the owner's store twenty slots
    bought thirteen extractions a night. Choosing entries first fills the cap.
    """
    seen: set[str] = set()
    heads: list[PendingSnapshot] = []
    for item in ordered:
        if item.entry_id not in seen:
            seen.add(item.entry_id)
            heads.append(item)
    return heads


def _within_metered_share(
    items: Sequence[PendingSnapshot],
    cap: int,
    used: dict[str, int],
    *,
    transcript_limit: int | None = None,
    policy: OrderPolicy | None = None,
) -> tuple[list[PendingSnapshot], list[PendingSnapshot]]:
    """The first ``cap`` of ``items`` within each metered principal's share.

    A snapshot of an entry a metered agent key deposited is admitted only while
    its principal has had fewer than ``consolidation.max_pending_per_metered_principal``
    admitted this run; ``used`` holds those counts and is updated in place, so
    a budgeted run sums them over its rounds. The share is checked in every
    class, the priority class included, and is not work-conserving: a slot it
    refuses is not handed to the principal's next snapshot. Returns the
    admitted items and those the share set aside before the cap filled. Pure.

    With ``transcript_limit`` (the backlog floor) a snapshot of the
    transcript class is admitted only while fewer than that many are admitted;
    the classes ahead of it have been taken already, and the backlog after it
    may fill the cap.
    """
    share = get_config().consolidation.max_pending_per_metered_principal
    admitted: list[PendingSnapshot] = []
    deferred: list[PendingSnapshot] = []
    for item in items:
        if len(admitted) >= cap:
            break
        if (
            transcript_limit is not None
            and policy is not None
            and len(admitted) >= transcript_limit
            and queue_class(item, policy) == "transcripts"
        ):
            continue
        principal = item.metered_principal
        if principal is not None:
            if used.get(principal, 0) >= share:
                deferred.append(item)
                continue
            used[principal] = used.get(principal, 0) + 1
        admitted.append(item)
    return admitted, deferred


def _disclose_metered_deferral(
    report: ConsolidationReport, deferred: Sequence[PendingSnapshot]
) -> None:
    """Count what the share set aside: snapshots and principals, never a principal's name."""
    report.pending_deferred_metered = len({item.snapshot_id for item in deferred})
    report.metered_principals_deferred = len(
        {item.metered_principal for item in deferred if item.metered_principal is not None}
    )


async def extraction_plan_estimate(
    session: AsyncSession, chosen: Sequence[tuple[str, str]], *, batching: bool
) -> tuple[PassEstimate, ReadSummary]:
    """Pass 1's estimate over the snapshots it chose, and what the read plan found.

    Each snapshot is planned as the extractor will read it
    (:func:`~particles.operations.extraction_reads.plan_reads`: the
    append-only tail, chunks carried forward left out, the per-source call
    cap), and the calls are priced at the batch discount when the pooled pass
    would submit them as a batch. The run's budget check and ``--dry-run``
    both call this, so they price the pass alike.
    """
    reads = await plan_reads(session, chosen)
    summary = ReadSummary.of(reads)
    estimate = planned_extraction_estimate(
        summary.calls, entries=sum(1 for read in reads if read.calls), batched=batching
    )
    return estimate, summary


async def _oldest_pending_at(session: AsyncSession) -> datetime | None:
    pending, _ = await catchup_listing(session)
    return min((p.waiting_since for p in pending), default=None)


@dataclass
class _SnapshotRun:
    """What one catch-up extraction wrote, read back to classify it."""

    outcome: SnapshotOutcome
    carried: list[str] = field(default_factory=list)
    suppressed: list[str] = field(default_factory=list)


def _record_extraction(
    report: ConsolidationReport,
    entry_id: str,
    snapshot_id: str,
    written: Sequence[object],
    run: _SnapshotRun,
) -> None:
    """Count one returned extraction as extracted, empty, retry, or skipped.

    ``extract_snapshot`` returns normally in four different situations, and an
    empty list reads the same in each. Before this, the pass counted every
    normal return as extracted: a snapshot whose LLM calls all failed, handed
    back PENDING with nothing written, was reported as done, night after night.
    """
    outcome = run.outcome
    report.pending_revision_settled += outcome.revision_settled
    report.pending_restated += outcome.restated
    report.pending_restatement_lineage += outcome.restatement_lineage
    report.pending_restatement_shadow += outcome.restatement_shadow
    report.pending_restatement_unasked += outcome.restatement_unasked
    report.pending_still_stated_asked += outcome.still_stated_asked
    report.pending_still_stated_reasked += outcome.still_stated_reasked
    report.pending_still_stated_shadow += outcome.still_stated_shadow
    report.pending_still_stated_kept += outcome.still_stated_kept
    report.pending_still_stated_no_anchor += outcome.still_stated_no_anchor
    report.pending_still_stated_not_found += outcome.still_stated_not_found
    report.pending_still_stated_not_asked += outcome.still_stated_not_asked
    if outcome.skipped is not None:
        if outcome.skipped == "superseded":
            report.pending_superseded_late += 1
        elif outcome.skipped == "waiting":
            report.pending_waiting += 1
            holder = (outcome.waiting_on or "")[:8]
            if outcome.waiting_on_memory_file:
                log.warning(
                    "consolidation: absence %s/%s waits on %s, an unextracted memory file of "
                    "the same project%s",
                    entry_id[:8],
                    snapshot_id[:8],
                    holder,
                    (
                        ", which is FAILED (its blob is missing): restore the blob, or run "
                        "`particles reindex` on its entry, to release the wait"
                        if outcome.waiting_on_failed
                        else "; it is processed once that file is extracted"
                    ),
                )
            elif outcome.waiting_on_failed:
                log.warning(
                    "consolidation: %s/%s waits on %s, a FAILED snapshot holding a partial "
                    "whole read (its blob is missing): restore the blob, or run "
                    "`particles reindex %s` to retire its claims and release the wait",
                    entry_id[:8],
                    snapshot_id[:8],
                    holder,
                    entry_id[:8],
                )
            else:
                log.warning(
                    "consolidation: %s/%s waits on %s, which holds a partial whole read; "
                    "it is read once that snapshot completes (`particles reindex %s` "
                    "releases it by hand)",
                    entry_id[:8],
                    snapshot_id[:8],
                    holder,
                    entry_id[:8],
                )
        return
    if outcome.failed_calls and outcome.kept_calls:
        report.pending_retry += 1
        report.pending_partial += 1
        log.warning(
            "consolidation: %s/%s left PENDING: %d LLM call(s) produced nothing usable; "
            "kept %d answered call(s), and the retry sends %d other answered call(s) again",
            entry_id[:8],
            snapshot_id[:8],
            outcome.failed_calls,
            outcome.kept_calls,
            outcome.rebilled_calls,
        )
        return
    if outcome.failed_calls and outcome.refusal_recorded:
        report.pending_retry += 1
        report.pending_refused += 1
        log.warning(
            "consolidation: %s/%s left PENDING: the extraction model declined every call%s; "
            "held until the model or the content changes or extraction.refusal_retry_days "
            "passes (`particles extract %s` sends it now)",
            entry_id[:8],
            snapshot_id[:8],
            f" (category {outcome.refusal_category})" if outcome.refusal_category else "",
            entry_id[:8],
        )
        return
    if outcome.failed_calls:
        report.pending_retry += 1
        log.warning(
            "consolidation: %s/%s left PENDING: %d LLM call(s) produced nothing usable; "
            "retried on a later run, behind snapshots not yet tried, which sends its "
            "%d answered call(s) again",
            entry_id[:8],
            snapshot_id[:8],
            outcome.failed_calls,
            outcome.rebilled_calls,
        )
        return
    report.pending_extracted += 1
    if outcome.absence_retired is not None:
        report.pending_absences += 1
        report.absence_retired += len(outcome.absence_retired)
        return
    if not written and not run.carried and not run.suppressed:
        report.pending_empty += 1
        log.warning(
            "consolidation: %s/%s completed with no beliefs (nothing extracted, carried "
            "forward or matched); check the source with `particles corpus cat`",
            entry_id[:8],
            snapshot_id[:8],
        )


def _finish_pending_counts(report: ConsolidationReport) -> None:
    # A snapshot superseded after listing is no longer owed; everything else
    # not extracted is still PENDING.
    report.pending_remaining = (
        report.pending_total - report.pending_extracted - report.pending_superseded_late
    )


async def _pass_extract_serial(
    session: AsyncSession,
    batch: Sequence[PendingSnapshot],
    report: ConsolidationReport,
    extract_snapshot: Callable[..., Awaitable[list[Particle]]],
    *,
    account_level_out: list[bool] | None = None,
) -> int:
    """The serial extract loop (``consolidation.extract_batching: false``)."""
    from particles.ingest.pipeline import SnapshotOutcome

    _count("extract", 0, len(batch), "snapshots")
    for done, item in enumerate(batch, start=1):
        entry_id, snapshot_id = item.entry_id, item.snapshot_id
        run = _SnapshotRun(SnapshotOutcome())
        try:
            written = await extract_snapshot(
                session,
                entry_id,
                snapshot_id,
                agent_id=report.actor,
                skip_if_superseded=True,
                carry_forward_ids_out=run.carried,
                suppressed_ids_out=run.suppressed,
                outcome_out=run.outcome,
            )
            await session.commit()
            _record_extraction(report, entry_id, snapshot_id, written, run)
        except AccountLevelLLMError as exc:
            # §8 says continue-and-disclose on a per-snapshot failure, but an
            # account-level failure is not per-snapshot: every remaining
            # extraction in the cap would fail identically. Stop the pass and
            # disclose once — the untried snapshots are still PENDING, so the
            # next night (or the next `extract --all-pending`) resumes.
            await session.rollback()
            report.pending_failed += 1
            log.error("consolidation: extraction unavailable (account-level): %s", exc)
            if account_level_out is not None:
                account_level_out.append(True)
            break
        except Exception as exc:  # noqa: BLE001 — §8: continue the batch, disclose
            await session.rollback()
            report.pending_failed += 1
            log.warning(
                "consolidation: extraction failed for %s/%s: %s",
                entry_id[:8],
                snapshot_id[:8],
                exc,
            )
        _count("extract", done, len(batch), "snapshots")
    _finish_pending_counts(report)
    # A lower bound on the spend (a chunked source makes one call per chunk);
    # token telemetry lives with the OTel spans.
    return report.pending_extracted


class _StoreSlot:
    """One pooled extraction task's turn at the store (``extract_db_concurrency``).

    Every snapshot task in a pooled pass joins one batch, so a pass can run
    twenty of them at once, and a SQLite engine pools fifteen connections. The
    slot bounds the tasks that touch the store at the same time, and it is
    handed back, with the session's connection, for as long as the task waits
    on the pool (:meth:`idle`): gather, then wait holding nothing, then take a
    slot again to apply. Holding the connection across the batch wait (minutes
    to an hour) is what timed out the tasks behind it on 2026-09-27.
    """

    def __init__(self, slots: asyncio.Semaphore) -> None:
        self._slots = slots
        self._held = False

    async def __aenter__(self) -> _StoreSlot:
        await self._slots.acquire()
        self._held = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._release()

    def _release(self) -> None:
        if self._held:
            self._held = False
            self._slots.release()

    def idle(
        self, session: AsyncSession
    ) -> Callable[[], contextlib.AbstractAsyncContextManager[None]]:
        """The pool's idle hook for ``session``: what the task gives up while it waits."""

        @contextlib.asynccontextmanager
        async def _idle() -> AsyncIterator[None]:
            # Ends the read transaction the extractor's carry-forward lookups
            # opened; with it goes the pooled connection. Nothing uncommitted
            # is at stake: the claim was committed before extraction began.
            await session.commit()
            self._release()
            try:
                yield
            finally:
                # A cancellation here leaves ``_held`` False, so __aexit__
                # never releases a slot this task does not hold.
                await self._slots.acquire()
                self._held = True

        return _idle


async def _pass_extract_pooled(
    batch: list[tuple[str, str]],
    report: ConsolidationReport,
    *,
    account_level_out: list[bool] | None = None,
) -> int:
    """The pooled twin of the serial extract loop.

    One asyncio task per snapshot, each on its own session, all registered on
    one :class:`~particles.llm.CompletionPool` — so every snapshot's chunk
    requests land in the same nightly batch and the turnarounds
    overlap instead of serialising. Concurrency leans entirely on machinery
    that already serves the multi-process case: the IN_PROGRESS claim
    protocol and the write lock around the pipeline's write phase.

    Two rules:

    * **At most one snapshot per corpus entry per run** — a second pending
      snapshot of the same entry stays PENDING for the next run
      (level-triggered), preserving the ordering where a later snapshot's
      carry-forward lookup sees the earlier one's persisted chunk hashes.
    * **An account-level failure stops the pass once.** The pool raises it in
      every parked task; each task's cleanup has already reset its snapshot
      IN_PROGRESS → PENDING, and it is counted as one failure here, exactly
      as the serial loop's single ``break`` discloses it.
    """
    # Deferred import: the pipeline pulls the extractor registry / LLM stack
    # (AGENTS.md case 2), mirroring the serial loop above.
    from particles.db import session_scope
    from particles.ingest.pipeline import SnapshotOutcome
    from particles.llm import CompletionPool
    from particles.operations.extract import extract_snapshot

    seen_entries: set[str] = set()
    chosen: list[tuple[str, str]] = []
    for entry_id, snapshot_id in batch:
        if entry_id in seen_entries:
            continue
        seen_entries.add(entry_id)
        chosen.append((entry_id, snapshot_id))
    if len(chosen) < len(batch):
        log.info(
            "consolidation: %d pending snapshot(s) deferred to the next run "
            "(one snapshot per corpus entry per pooled pass)",
            len(batch) - len(chosen),
        )

    # expected_participants closes the startup race: no wave dispatches until
    # every task below has registered, however quickly the first ones park.
    pool = CompletionPool("extraction", expected_participants=len(chosen))
    runs = [_SnapshotRun(SnapshotOutcome()) for _ in chosen]
    # The explicit bound on store concurrency. Registration comes first and
    # needs no slot, so a task queued for one still counts toward the
    # expected participants, and the slot holders reach the pool and hand
    # their slots on. A task waiting for a slot is not parked, so the wave
    # waits for it: every snapshot still rides the one batch.
    slots = asyncio.Semaphore(get_config().consolidation.extract_db_concurrency)
    finished = 0
    _count("extract", 0, len(chosen), "snapshots")

    async def _run_one(entry_id: str, snapshot_id: str, run: _SnapshotRun) -> list[Particle]:
        nonlocal finished
        slot = _StoreSlot(slots)
        try:
            # The run's own store: a named store's pending snapshots are
            # extracted there, never in the default store (security review R12).
            async with (
                session_scope(report.store) as task_session,
                pool.participant(idle=slot.idle(task_session)),
                slot,
            ):
                written = await extract_snapshot(
                    task_session,
                    entry_id,
                    snapshot_id,
                    agent_id=report.actor,
                    completion_pool=pool,
                    skip_if_superseded=True,
                    carry_forward_ids_out=run.carried,
                    suppressed_ids_out=run.suppressed,
                    outcome_out=run.outcome,
                )
                await task_session.commit()
                return written
        finally:
            finished += 1
            _count("extract", finished, len(chosen), "snapshots")

    outcomes = await asyncio.gather(
        *(
            _run_one(entry_id, snapshot_id, run)
            for (entry_id, snapshot_id), run in zip(chosen, runs, strict=True)
        ),
        return_exceptions=True,
    )

    account_level_seen = False
    for (entry_id, snapshot_id), run, outcome in zip(chosen, runs, outcomes, strict=True):
        if isinstance(outcome, AccountLevelLLMError):
            # Not per-snapshot: every task failed identically and each
            # snapshot was already reset to PENDING on the way out. Disclose
            # once below, mirroring the serial loop's single break.
            account_level_seen = True
        elif isinstance(outcome, BaseException):
            report.pending_failed += 1
            log.warning(
                "consolidation: extraction failed for %s/%s: %s",
                entry_id[:8],
                snapshot_id[:8],
                outcome,
            )
        else:
            _record_extraction(report, entry_id, snapshot_id, outcome or [], run)
    if account_level_seen:
        report.pending_failed += 1
        log.error(
            "consolidation: extraction unavailable (account-level); "
            "untried snapshots remain PENDING for the next run"
        )
        if account_level_out is not None:
            account_level_out.append(True)
    _finish_pending_counts(report)
    # A lower bound on the spend, as in the serial loop; per-chunk counts ride
    # the OTel spans.
    return report.pending_extracted


async def _pass_embed(session: AsyncSession, report: ConsolidationReport, *, actor: str) -> int:
    """Pass 1b: store a vector on beliefs written without one. No LLM call.

    With no encoder the pass is recorded as skipped with the reason, and the
    beliefs wait for the next run.
    """
    result = await run_embed_backfill(session, actor=actor)
    report.embed = result
    if result.skipped_reason is not None:
        raise _EmbedSkip(result.skipped_reason)
    return 0


async def _pass_validity(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 1c: date claims from the absolute dates in their prose. No LLM call.

    The ``particles validity`` operation over the whole store:
    an undated claim whose prose names one date behind a listed cue gets the
    default, a default from an earlier cue rule is regenerated, and a value
    the extractor stated or an operator set is never touched. Commits every
    ``validity_backfill.commit_interval`` writes, each under the writer lock.
    """
    report.validity = await regenerate_validity(session)
    return 0


async def _pass_reconcile(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 2: the cross-entry document-supersession sweep. Idempotent.

    Probe-bearing (one ``semantic_lint`` call per candidate pair, routed
    through the breaker seam and capped at
    ``consolidation.max_reconcile_probes``, highest-similarity-first) — so the
    caller only runs it when ``semantic_ok``, and a capped run's truncation is
    disclosed in the report ("probed X of Y candidate pairs").

    Under a dollar budget the sweep's gather runs first and its capped probe
    count is priced; a sweep that would pass the budget is skipped.
    """
    if current_spend_budget() is not None:
        cap = get_config().consolidation.max_reconcile_probes
        pairs = await count_supersession_candidates(session)
        reason = _budget_skip_reason("reconcile", probe_estimate(min(pairs, cap)))
        if reason is not None:
            raise _BudgetSkip(reason)
    summary = await reconcile_supersession(session)
    demoted = summary.get("demoted", 0)
    probed = summary.get("probed", 0)
    candidates = summary.get("candidate_pairs", 0)
    report.reconcile_demoted = demoted if isinstance(demoted, int) else 0
    report.reconcile_candidate_pairs = candidates if isinstance(candidates, int) else 0
    report.reconcile_probes_run = probed if isinstance(probed, int) else 0
    return probed if isinstance(probed, int) else 0


def _tier_map(value: object) -> dict[str, int]:
    """A sweep summary's per-tier counts, as the run record stores them."""
    if not isinstance(value, dict):
        return {}
    return {str(k): v for k, v in value.items() if isinstance(v, int)}


async def _pass_reconcile_updates(
    session: AsyncSession,
    report: ConsolidationReport,
    scope_ids: frozenset[str] | None,
) -> int:
    """Pass 2b: the same-subject update sweep. Idempotent.

    Probe-bearing like pass 2 — one contradiction probe per *qualifying* pair
    (the sweep pre-filters by lineage and date, so no probe is spent on a pair
    rung 2.5 could not act on), capped at ``consolidation.max_update_probes``
    and delta-scoped to the cycle's window, plus one update probe per pair the
    first confirms. The return value counts both as LLM calls.

    Under a dollar budget the sweep's gather runs first and is priced at two
    probes per capped pair, the most it can spend.
    """
    if current_spend_budget() is not None:
        cap = get_config().consolidation.max_update_probes
        pairs = await count_update_candidates(session, scope_ids)
        reason = _budget_skip_reason("reconcile_updates", probe_estimate(2 * min(pairs, cap)))
        if reason is not None:
            raise _BudgetSkip(reason)
    summary = await reconcile_updates(session, scope_ids=scope_ids)
    demoted = summary.get("demoted", 0)
    probed = summary.get("probed", 0)
    update_probed = summary.get("update_probed", 0)
    report.update_demoted = demoted if isinstance(demoted, int) else 0
    report.update_probes_run = probed if isinstance(probed, int) else 0
    cleared = summary.get("previously_cleared", 0)
    report.update_previously_cleared = cleared if isinstance(cleared, int) else 0
    fixed = summary.get("fixed_slot", 0)
    report.update_fixed_slot = fixed if isinstance(fixed, int) else 0
    candidates = summary.get("candidate_pairs", 0)
    report.update_candidate_pairs = candidates if isinstance(candidates, int) else 0
    probe_cap = summary.get("probe_cap", 0)
    report.update_probe_cap = probe_cap if isinstance(probe_cap, int) else 0
    report.update_cap_reached = summary.get("cap_reached") is True
    unreached = summary.get("not_reached", 0)
    report.update_not_reached = unreached if isinstance(unreached, int) else 0
    report.update_tier_pairs = _tier_map(summary.get("tier_pairs"))
    report.update_tier_probed = _tier_map(summary.get("tier_probed"))
    report.update_tier_not_reached = _tier_map(summary.get("tier_not_reached"))
    gathered = summary.get("gathered_pairs", 0)
    report.update_gathered_pairs = gathered if isinstance(gathered, int) else 0
    order_declined = summary.get("order_declined", 0)
    report.update_order_declined = order_declined if isinstance(order_declined, int) else 0
    attribution = summary.get("attribution_declined", 0)
    report.update_attribution_declined = attribution if isinstance(attribution, int) else 0
    observer = summary.get("observer_declined", 0)
    report.update_observer_declined = observer if isinstance(observer, int) else 0
    return report.update_probes_run + (update_probed if isinstance(update_probed, int) else 0)


async def _pass_paraphrases(
    session: AsyncSession, report: ConsolidationReport, *, actor: str
) -> int:
    """Pass 2b': retire the other phrasings of a value an update replaced.

    Probe-bearing: one update probe per paraphrase candidate, plus a second
    reading per ``CHANGES``, capped at ``consolidation.max_paraphrase_probes``
    first readings. No contradiction probe is asked. Resumes from the cursor
    the last run of this actor recorded.

    Under a dollar budget the pass's own dry run (no call, no write) prices it
    first: every candidate it would ask, and a second reading each.
    """
    cursor = await prior_cursor(session, actor, "paraphrases")
    if current_spend_budget() is not None:
        planned = await run_paraphrases(session, cursor=cursor, dry_run=True)
        reason = _budget_skip_reason("paraphrases", paraphrase_estimate(planned))
        if reason is not None:
            raise _BudgetSkip(reason)
    report.paraphrases = await run_paraphrases(session, cursor=cursor)
    await session.commit()
    return report.paraphrases.llm_calls


def paraphrase_estimate(planned: ParaphraseReport) -> PassEstimate:
    """A paraphrases dry run priced: each first reading, and at most a second each."""
    return probe_estimate(planned.probes) + context_call_estimate("verification", planned.probes)


async def _pass_reanchor(session: AsyncSession, report: ConsolidationReport, *, actor: str) -> int:
    """Pass 2c: restate claims that relied on a state an update retired.

    Probe-bearing: one probe per update retirement past the cursor, a second
    reading per restatement, and the duplicate and contradiction checks each
    restatement needs, all under ``consolidation.reanchor``'s caps. Resumes
    from the cursor the last run of this actor recorded.

    Under a dollar budget the pass's own dry run (no call, no write) prices it
    first: one probe per trigger and, at most, one second reading per
    candidate.
    """
    cursor = await prior_cursor(session, actor)
    if current_spend_budget() is not None:
        planned = await run_reanchor(session, cursor=cursor, actor=actor, dry_run=True)
        reason = _budget_skip_reason("reanchor", _reanchor_estimate(planned))
        if reason is not None:
            raise _BudgetSkip(reason)
    report.reanchor = await run_reanchor(session, cursor=cursor, actor=actor)
    await session.commit()
    return report.reanchor.llm_calls


async def _pass_release(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 2d: release a claim held behind a retired claim.

    Probe-bearing: one contradiction probe per pair and a second reading per
    confirmed pair, over at most ``consolidation.release.max_records`` records.
    A store with no qualifying record pays nothing. Under a dollar budget the
    pass's own dry run (no call, no write) prices it first.
    """
    if current_spend_budget() is not None:
        planned = await run_release(session, dry_run=True)
        reason = _budget_skip_reason("release", release_estimate(planned))
        if reason is not None:
            raise _BudgetSkip(reason)
    report.release = await run_release(session)
    await session.commit()
    return report.release.llm_calls


def release_estimate(planned: ReleaseReport) -> PassEstimate:
    """A release dry run priced: a probe per pair, and at most a second reading each."""
    return probe_estimate(planned.pairs) + context_call_estimate("verification", planned.pairs)


def _reanchor_estimate(planned: ReanchorReport) -> PassEstimate:
    """A re-anchor dry run priced: probes on ``extraction``, readings on ``verification``."""
    return context_call_estimate("extraction", planned.probes) + context_call_estimate(
        "verification", planned.candidates
    )


async def _census_scope(
    session: AsyncSession,
    report: ConsolidationReport,
    census: CensusDecision,
    scope: Literal["delta", "store"],
    nightly_ids: frozenset[str] | None,
) -> frozenset[str] | None:
    """The census's probe scope: changes since the last census started.

    The nightly passes scope to changes since the last *run*; the census, run
    less often, scopes to changes since the last *census*, so a belief written
    on a night the census skipped is still probed by the next one. Store-wide
    on ``--scope store`` and when no census is on record. Reuses the nightly
    scope when both windows open at the same instant.
    """
    if scope == "store" or census.last_ran is None:
        report.census_scope = "store"
        return None
    report.census_scope = "delta"
    report.census_watermark = census.last_ran
    if nightly_ids is not None and report.watermark == census.last_ran:
        ids = nightly_ids
    else:
        ids = await _delta_scope_ids(session, census.last_ran)
    report.census_scope_particle_count = len(ids)
    return ids


async def _pass_restated_links(
    session: AsyncSession, report: ConsolidationReport, *, actor: str
) -> int:
    """Pass 2e: link the claims another source restates.

    Model-priced: one duplicate-judge call per ``links_suggest.reread.
    judge_batch`` questions, capped at ``links_suggest.cross_source.
    max_per_run`` questions. Under a dollar budget the pass is priced at its
    cap before it gathers anything.
    """
    if current_spend_budget() is not None:
        cfg = get_config().links_suggest
        calls = -(-cfg.cross_source.max_per_run // max(cfg.reread.judge_batch, 1))
        reason = _budget_skip_reason(
            "restated_links", context_call_estimate("semantic_lint", calls)
        )
        if reason is not None:
            raise _BudgetSkip(reason)
    report.restated_links = await link_restated_claims(session, actor=actor)
    await session.commit()
    return report.restated_links.llm_calls


async def _pass_census(
    session: AsyncSession,
    report: ConsolidationReport,
    *,
    semantic: bool,
    scope_ids: frozenset[str] | None,
) -> list[CurationCard]:
    """Pass 3: one ``collect_cards`` pass, capped + scoped (§3.3).

    The re-audit composition: the probe control carries
    ``audit.max_contradiction_probes`` and the §4 delta scope; the
    duplicate partition keeps the store-wide tail count beside the in-scope
    headline. Duplicates run in REPORT mode (unjudged candidates — the audit's
    default; ``--judge`` remains an interactive choice). Granularity probes
    stay off on the card path (via ``collect_cards``).
    """
    probe_control: ContradictionProbeControl | None = None
    if semantic:
        probe_control = ContradictionProbeControl(
            max_probes=get_config().audit.max_contradiction_probes,
            scope_particle_ids=scope_ids,
            # The dream cycle runs unattended at 03:30: nobody is
            # waiting on these probes, so they go out as one half-price batch.
            # ``particles lint`` and the interactive first-run
            # audit leave this off and keep the sequential loop.
            latency_tolerant=True,
            # count a flag only once a second, context-rich reading
            # confirms it, so the nightly census and the curation queue it
            # persists agree with the interactive audit. The readings run one
            # at a time after the batch lands, bounded by their own cap.
            verify=get_config().audit.verify_contradictions,
            max_verifications=get_config().audit.max_contradiction_verifications,
            # a disagreement a census record already discloses is
            # reported through the record, not probed and paid for again.
            exclude_pairs=await covered_pair_set(session),
            # under the cap, pairs with a side a session reached
            # take their share first.
            reached_particle_ids=await census_reached_ids(session),
            reached_share=get_config().audit.reached_probe_share,
        )
        if _active_progress.get() is not None:
            probe_control.on_progress = lambda done, total: _count("census", done, total, "probes")
            probe_control.on_verify_progress = lambda done, total: _count(
                "census", done, total, "readings"
            )
    cards = await collect_cards(
        session,
        semantic=semantic,
        duplicate_mode=SuggestMode.REPORT,
        contradiction_probe=probe_control,
        duplicate_scope_ids=scope_ids,
        withheld=report.duplicate_withheld,
        session_bound=report.curation_session_bound_ids,
    )

    _count_cards(report, cards, scope_ids)

    if probe_control is not None:
        report.contradiction_candidate_pairs = probe_control.candidate_pairs
        report.contradiction_intra_scope_pairs = probe_control.intra_scope_pairs
        report.contradiction_probes_run = probe_control.probes_run
        report.contradiction_probe_cap = probe_control.max_probes
        report.contradiction_previously_cleared = probe_control.previously_cleared
        report.contradiction_reached_pairs = probe_control.reached_pairs
        report.contradiction_reached_probed = probe_control.reached_probed
        report.contradiction_ladder = probe_control.ladder.model_copy()
        report.contradiction_verified = probe_control.verify
        report.contradiction_flagged = probe_control.flagged
        report.contradiction_confirmed = probe_control.confirmed
        report.contradiction_unverified = probe_control.unverified
        report.contradiction_verifications_run = probe_control.verifications_run
        grouped = probe_control.disagreements()
        report.contradiction_disagreements = grouped.groups
        report.contradiction_grouped_pairs = grouped.pairs
        report.contradiction_finding_pairs = list(probe_control.finding_pairs)
        report.contradiction_confirmed_pairs = list(probe_control.confirmed_pairs)
        if probe_control.verify:
            # after the second readings, before pass 3b, so
            # tonight's rejections can be disclosed tonight.
            changes = await put_census_changes(session, probe_control.rejected_pairs)
            await session.commit()
            report.census_changes = changes.report
            report.census_change_pairs = changes.pairs
    return cards


def _count_cards(
    report: ConsolidationReport, cards: list[CurationCard], scope_ids: frozenset[str] | None
) -> None:
    """The census's per-class counts off one card collection (§7)."""
    # always recorded, so the next run's contradictions delta can
    # tell "no open conflicts" from "written before the kind existed".
    counts: dict[str, int] = {CardKind.INCONSISTENCY.value: 0}
    bases: dict[str, int] = {}
    for card in cards:
        counts[card.kind.value] = counts.get(card.kind.value, 0) + 1
        for basis in card.contested_bases or ():
            bases[basis] = bases.get(basis, 0) + 1
    report.card_counts = counts
    report.contested_bases = bases

    # hybrid: in-scope headline, store-wide tail always disclosed.
    # the class is counted in groups, and the pairs they hold
    # are kept beside it.
    groups = [c for c in cards if c.kind in (CardKind.DUPLICATE_GROUP, CardKind.DUPLICATE_PAIR)]
    report.duplicate_groups_total = len(groups)
    report.duplicate_group_beliefs = len({pid for c in groups for pid in c.particle_ids})
    report.duplicate_candidate_pairs_total = sum(
        len(c.pairs or []) if c.kind is CardKind.DUPLICATE_GROUP else 1 for c in groups
    )
    in_scope = (
        groups
        if scope_ids is None
        else [c for c in groups if any(pid in scope_ids for pid in c.particle_ids)]
    )
    report.duplicate_groups_in_scope = len(in_scope)
    crossed = cross_subject_counts(groups)
    report.duplicate_cross_subject_pairs = crossed["pairs"]
    report.duplicate_cross_subject_groups = crossed["groups"]
    report.duplicate_in_scope = sum(
        len(c.pairs or []) if c.kind is CardKind.DUPLICATE_GROUP else 1 for c in in_scope
    )


async def _pass_disclose(
    session: AsyncSession,
    report: ConsolidationReport,
    cards: list[CurationCard],
    *,
    census_ran: bool,
    semantic: bool,
    degrade_reason: str | None,
    actor: str,
    scope_ids: frozenset[str] | None,
) -> tuple[list[CurationCard], frozenset[frozenset[str]]]:
    """Pass 3b: open, close and regroup census records, then re-count.

    Minting needs this run's confirmed pairs, so it runs only when the census
    ran with the second reading on; the lapse sweep and any pairs waiting from
    the last run are handled either way. Afterwards the card collection is
    brought in line with the records: a disclosed pair's CONTRADICTION card
    gives way to the record's INCONSISTENCY card (§7, as amended),
    every conflict card is rebuilt from the records as they now stand,
    and the census counts are taken again so the headline counts each
    disagreement once.

    Returns the adjusted collection and the pairs now covered, which pass 4's
    carry-forward drops.
    """
    mint = census_ran and semantic and report.contradiction_verified
    reason: str | None = None
    if not census_ran:
        reason = "the census did not run this night"
    elif not semantic:
        reason = f"no census probe this run ({degrade_reason or 'semantic passes skipped'})"
    elif not report.contradiction_verified:
        reason = "audit.verify_contradictions is false, so no pair is confirmed"
    disclosure = await run_disclosure(
        session,
        # confirmed contradictions, then the changes to disclose;
        # pass 3b orders their groups under its cap.
        confirmed=[*report.contradiction_confirmed_pairs, *report.census_change_pairs],
        mint=mint,
        not_minting_reason=reason,
        # Rejections disclosed as changes are not skipped.
        unconfirmed=max(
            0,
            report.contradiction_flagged
            - report.contradiction_confirmed
            - len(report.census_change_pairs),
        ),
        actor=actor,
        reread=mint,
    )
    report.disclosure = disclosure
    if not disclosure.enabled:
        return cards, frozenset()

    covered = await covered_pair_set(session)
    census_members = {
        pid
        for record in await get_census_records(session)
        if record.status is Status.INCONSISTENCY and (sides := census_sides(record)) is not None
        for pid in sides.members
    }
    report.disclosure_open_records = disclosure.open_records
    if not census_ran:
        return cards, covered

    touched = set(disclosure.touched_ids)
    swapped: list[CurationCard] = []
    for card in cards:
        if card.kind is CardKind.INCONSISTENCY and touched:
            # rebuilt below from the records as they now stand,
            # since this pass opened, closed or regrouped some.
            continue
        if card.kind is CardKind.CONTRADICTION and card.particle_ids:
            partner = contradiction_partner(card.diagnostic)
            if partner is not None and frozenset((card.particle_ids[0], partner)) in covered:
                continue
        if (
            card.kind is CardKind.CONTESTED
            and card.particle_ids
            and card.particle_ids[0] in touched
        ):
            continue
        swapped.append(card)
    if touched:
        loaded = await get_particles_by_ids(session, sorted(touched))
        swapped.extend(
            cards_from_findings(await contested_findings_for(session, list(loaded.values())))
        )
        swapped.extend(cards_from_findings(await open_inconsistency_findings(session)))

    _count_cards(report, swapped, scope_ids)
    report.contested_census_claims = sum(
        1
        for c in swapped
        if c.kind is CardKind.CONTESTED
        and "inconsistency" in (c.contested_bases or ())
        and c.particle_ids
        and c.particle_ids[0] in census_members
    )
    if report.contradiction_disagreements is not None:
        remaining = [
            p for p in report.contradiction_finding_pairs if frozenset(p[:2]) not in covered
        ]
        grouped = count_disagreements(remaining)
        report.contradiction_disagreements = grouped.groups
        report.contradiction_grouped_pairs = grouped.pairs
    return swapped, covered


async def _pass_curation(
    session: AsyncSession,
    report: ConsolidationReport,
    cards: list[CurationCard],
    *,
    scope: CollectionScope,
    semantic: bool,
    covered: frozenset[frozenset[str]] = frozenset(),
) -> int:
    """Pass 4: persist the collection pass 3 paid for, and report the top worklist.

    **The original §3.4 honesty note is superseded.** The queue used to be
    computed on demand and persist nothing, so this pass ended with a rendered
    worklist and threw 13,000+ fully-formed cards away — while `GET /curation`
    rebuilt them from scratch on every request (172 s measured). The collection
    is now stored, so the night's work is what the morning's queue serves.

    ``scope`` is this run's §4 scope, which drives the §4 per-kind
    replace-vs-carry-forward rule: a delta run must not let its narrower
    contradiction set erase the store-wide picture built by earlier runs.
    """
    episode: dict[str, Any] = {}
    merged, snapshot_id = await collect_and_persist(
        session,
        semantic=semantic,
        scope=scope,
        cards=cards,
        covered_pairs=covered,
        episode_sink=episode,
        withheld=report.duplicate_withheld,
        session_bound=report.curation_session_bound_ids,
    )
    report.curation_snapshot_id = snapshot_id
    report.curation_session_bound = len(report.curation_session_bound_ids)
    report.episode_shadow = episode or None

    suppressed = await _suppressed_keys(session)
    eligible = [c for c in merged if c.key not in suppressed]
    result = await build_curation_queue(session, cards=eligible)
    # The total is of the cards the queue offers: a kind listed only on
    # request is collected and stored, and not counted here, and
    # nor is a subjectless card with no suggested member.
    report.curation_queue_total = sum(1 for c in eligible if not is_on_request(c))
    report.curation_queue = [_queue_line(card) for card in result.cards]
    report.curation_reach = result.reach.model_dump(mode="json")
    return 0


async def _pass_curation_stored(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 4 on a night the census skipped: serve the last stored collection.

    ``build_curation_queue`` reads the newest snapshot and runs only the live
    session half over it, so a card resolved, snoozed or retired
    since the census is not served. Writes no snapshot: nothing was collected.
    """
    result = await build_curation_queue(session, source=QueueSource.SNAPSHOT)
    report.curation_snapshot_id = result.snapshot_id
    report.curation_snapshot_built_at = result.built_at
    report.curation_queue_total = result.open_count
    report.curation_session_bound = result.session_bound
    report.curation_queue = [_queue_line(card) for card in result.cards]
    report.curation_reach = result.reach.model_dump(mode="json")
    return 0


def _queue_line(card: CurationCard) -> str:
    """One rendered worklist line: kind, claim text (when briefed), diagnostic."""
    text = card.particles[0].content if card.particles else None
    body = f'"{text}"' if text else (card.corpus_url or card.key)
    detail = f" — {card.diagnostic}" if card.diagnostic else ""
    return f"[{card.kind.value}] {body}{detail}"


async def _pass_utility(
    session: AsyncSession,
    report: ConsolidationReport,
    *,
    watermark: datetime | None,
    behavioural: bool,
) -> int:
    """Pass 5: the utility-mining pass over CONVERSATION entries.

    Delta runs mine transcripts harvested since the last run (idempotent
    regardless — events are keyed on ``(particle_id, session_id)``); a
    store-wide / first run re-mines everything reachable. Only beliefs a
    session was shown are candidates, and only the judge's "applied" ruling
    credits one, so a degraded run (§6), which makes no LLM call,
    credits nothing.

    ONE judge budget for the whole pass (correction v1.74.1):
    ``utility.mining.max_behavioural_calls`` is a per-*run* cap, so the
    remaining budget is threaded into every session's plan in entry order and
    judging stops when it is spent. Exhaustion is disclosed in the report
    ("use-judge budget exhausted after N of M sessions").

    Gather / decide / apply: every session is planned
    first, reads only; then all of their matcher groups go out as one pooled
    ``complete_many`` submission, so a night's sessions wait on one batch
    rather than one each; then each session's evidence is recorded under the
    store write lock, which is never held across the batch wait.
    A group the batch could not answer credits nothing in its own session, as
    a per-session batch would.
    """
    mines = await _plan_utility(session, watermark=watermark, behavioural=behavioural)
    planned = sum(len(mine.groups) for mine in mines)

    # the judge is the pass's only LLM spend. When it would pass the
    # budget, every group reads as unanswered, exactly as after a failed batch,
    # and nothing is credited.
    skip = (
        _budget_skip_reason("utility", estimate_judge_calls(mines, batched=True), what="use judge")
        if planned
        else None
    )
    replies: list[list[str | None]]
    if skip is not None:
        report.utility_behavioural_skipped = skip
        _note_budget_skip(report, "utility (use judge)")
        replies = [[None] * len(mine.groups) for mine in mines]
    else:
        # Unattended run — the pooled groups may be batched.
        replies = await judge_sessions(mines, latency_tolerant=True)

    calls = 0
    async with db.write_lock(store_of(session)):
        for mine, session_replies in zip(mines, replies, strict=True):
            result = await record_session_mine(session, mine, session_replies)
            report.utility_literal += result.literal
            report.utility_behavioural += result.behavioural
            report.utility_sessions_mined += 1
            _count("utility", report.utility_sessions_mined, len(mines), "sessions")
            calls += result.behavioural_calls
            if (
                behavioural
                and result.behavioural_truncated
                and report.utility_behavioural_exhausted_after is None
            ):
                report.utility_behavioural_exhausted_after = report.utility_sessions_mined
        await session.commit()
    report.utility_behavioural_calls = calls
    return calls


async def _plan_utility(
    session: AsyncSession, *, watermark: datetime | None, behavioural: bool
) -> list[SessionMine]:
    """The utility pass's gather: one :class:`SessionMine` per transcript to mine; reads only.

    Shared by the pass and ``memory consolidate --dry-run``, whose
    count of matcher groups is the behavioural calls the pass would make.
    """
    actives = await get_particles_by_status(session, Status.ACTIVE)
    reader = await ExposureReader.load(session)
    sessions, skipped = await harvested_sessions(
        session,
        since=watermark,
        on_read=lambda read, total: _count("utility", read, total, "transcripts read"),
    )
    if skipped:
        log.warning(
            "consolidation: %d harvested transcript(s) with a missing corpus blob skipped", skipped
        )
    budget = get_config().utility.mining.max_behavioural_calls
    planned = 0
    mines: list[SessionMine] = []
    for harvested in sessions:
        mine = await plan_harvested_session(
            session,
            reader,
            harvested,
            actives,
            behavioural_matching=None if behavioural else False,
            max_behavioural_calls=max(0, budget - planned),
        )
        planned += len(mine.groups)
        mines.append(mine)
    return mines


async def _pass_abstraction(
    session: AsyncSession,
    report: ConsolidationReport,
    *,
    scope_ids: frozenset[str] | None,
) -> int:
    """Pass 5b: the abstraction-promotion pass.

    Revalidation ladder first, then new-cluster promotion, both under
    ``consolidation.abstraction.max_promotions_per_run``. Delta scope gates
    cluster discovery only (revalidation is store-wide by design — a premise
    change outside the window still needs repair).
    """
    report.abstraction = await run_abstraction_pass(session, scope_ids=scope_ids)
    await session.commit()
    return report.abstraction.llm_calls


async def _pass_projection(report: ConsolidationReport, runner: ProjectionRunner) -> int:
    """Pass 6: the render via the Surface-injected harvest-then-render tail."""
    report.projection = await runner()
    return 0


async def _pass_rank_lift(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 6a: the rank-lift monitor. Reads only; never changes λ.

    The previous reading is the latest run record's ``rank_lift`` block, so the
    alert compares against the last night that monitored, whatever ran since.
    """
    previous = await latest_monitor_block(session)
    report.rank_lift = await run_rank_lift_monitor(
        session, run_id=report.started_at.isoformat(), previous=previous
    )
    return 0


async def _pass_subject_classes(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 2f: fetch the missing and expired Wikidata class rows.

    No LLM call. A no-egress refusal raised mid-pass skips it; a failed batch
    keeps its rows and is counted.
    """
    try:
        report.subject_classes = await fill_subject_classes(session)
    except EgressRefused as exc:
        raise _EgressSkip(f"egress: {exc}") from exc
    await session.commit()
    return 0


async def _pass_group_titles(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 6c: write the group titles the most-connected subjects' overviews lack.

    A subject's own groups first, then the groups inside each of its crowded
    groups. The budget is asked before each request.
    A budget that refuses the first subject's own request skips the pass;
    one that runs out later, a request for the groups inside that subject's
    group included, leaves what it did not reach as it was and is counted: the
    pass has then read a subject and may have dropped its dead rows, so it is
    recorded as run. Neither marks the run budget-limited: the pass has no
    delta, so the watermark has nothing of it to hold back.
    """

    def refusal(estimate: PassEstimate, what: str) -> str | None:
        return _budget_skip_reason("group_titles", estimate, what=what)

    run = await run_cycle_pass(session, budget_refusal=refusal)
    if run.budget_reason is not None and run.llm_calls == 0 and run.subjects == 0:
        raise _UnscopedBudgetSkip(run.budget_reason)
    report.group_titles = run
    return run.llm_calls


async def _pass_measure(session: AsyncSession, report: ConsolidationReport, *, actor: str) -> int:
    """Pass 6b: the closure measure over the window since this actor's last run.

    The window opens where the previous run's closed, so consecutive runs tile
    the event log (see :mod:`particles.operations.closure_measure`). Reads only.
    """
    prior = await latest_run_event(session, actor=actor)
    report.closure_previous = measure_from_payload(prior.payload) if prior is not None else None
    report.closure = await measure_closure(
        session, window_start=window_start_after(prior), window_end=_utcnow()
    )
    if report.stitch is not None:
        # read from tonight's snapshot, so a failed or skipped
        # stitch pass leaves the run record without a ``graph`` key.
        report.graph = await measure_graph(session, run_id=report.stitch.run_id)
    return 0


async def _pass_stitch(session: AsyncSession, report: ConsolidationReport) -> int:
    """Pass 3c: the subject graph and the stitch candidates.

    The structural half measures the graph and writes tonight's snapshot and
    first placements; the candidate half asks the cheap rungs about every
    stranded region, records their verdicts, and chooses the regions the
    curation pass builds a card for. The judges run within
    ``consolidation.stitch.max_judge_calls``, after every pass ahead of this
    one has drawn on the run's budget; a budget stop asks no judge, says so,
    and still runs the rest. Returns the judge calls made.
    """
    cfg = get_config().consolidation.stitch
    judge_calls = cfg.max_judge_calls
    reason = None
    if judge_calls > 0:
        reason = _budget_skip_reason(
            "stitch",
            context_call_estimate("semantic_lint", judge_calls),
            what="judges",
        )
        if reason is not None:
            judge_calls = 0
    report.stitch = await run_structural(
        session,
        run_id=report.started_at.isoformat(),
        started_at=report.started_at,
        ask_rungs=True,
        judge_calls=judge_calls,
    )
    report.stitch.judge_note = reason
    await session.commit()
    return report.stitch.judge_calls


# ---------------------------------------------------------------------------
# Delta report (§7 — the fold)
# ---------------------------------------------------------------------------

#: Headline keys the delta report tracks, and how each is computed.
_DELTA_KEYS = ("contradictions", "duplicates", "stale")


def _contradiction_headline(
    cards: int,
    open_records: int,
    disagreements: int | None,
    grouped_pairs: int,
) -> int:
    """The contradictions headline: disagreements plus open conflict records.

    Pairs connected through a shared claim count once; a contradiction card the
    probe did not report (a recorded edge) counts as its own. A run record
    written before 1.152.0 carries no grouping and counts cards. Each open
    INCONSISTENCY record counts once, census or extract-time, because it has
    one card; a night that turns a confirmed pair into a census
    record therefore reads no change.
    """
    if disagreements is None:
        return cards + open_records
    return disagreements + max(0, cards - grouped_pairs) + open_records


def _headline_values(report: ConsolidationReport) -> dict[str, int]:
    return {
        "contradictions": report.headline_contradictions,
        "duplicates": report.duplicate_groups_total,
        "stale": report.headline_stale,
    }


def _headline_from_payload(payload: dict[str, Any]) -> dict[str, int] | None:
    census = payload.get("census")
    if not isinstance(census, dict) or census.get("skipped"):
        # a run that skipped the census measured nothing.
        return None
    cards = census.get("cards")
    if not isinstance(cards, dict):
        return None

    def _count(kind: CardKind) -> int:
        value = cards.get(kind.value, 0)
        return int(value) if isinstance(value, int) else 0

    grouped = census.get("contradiction_disagreements")
    pairs = census.get("contradiction_grouped_pairs", 0)
    headline: dict[str, int] = {
        "stale": (
            _count(CardKind.STALE)
            + _count(CardKind.RECENCY_DECAY)
            + _count(CardKind.CONFIDENCE_DECAY)
        ),
    }
    # duplicates count groups. A record written before the group
    # card counted pairs, which cannot be restated as groups, so that one run
    # gets no duplicates delta.
    groups = census.get("duplicate_groups_total")
    if isinstance(groups, int):
        headline["duplicates"] = groups
    # a record written before the INCONSISTENCY card kind counted
    # conflicts by claim, and its per-record count cannot be recovered, so the
    # contradictions delta is omitted for that one run rather than reported as
    # a spurious rise.
    if CardKind.INCONSISTENCY.value in cards:
        headline["contradictions"] = _contradiction_headline(
            _count(CardKind.CONTRADICTION),
            _count(CardKind.INCONSISTENCY),
            grouped if isinstance(grouped, int) else None,
            pairs if isinstance(pairs, int) else 0,
        )
    return headline


def _compute_deltas(report: ConsolidationReport, prior: OperatorEvent) -> dict[str, int]:
    """Per-headline-class delta against the prior run's recorded census."""
    previous = _headline_from_payload(prior.payload or {})
    if previous is None:
        return {}
    current = _headline_values(report)
    if report.census_probe_skipped:
        # an unprobed census counts no new contradiction pairs, so a
        # delta against a probed night would read as conflicts resolved.
        previous.pop("contradictions", None)
    return {key: current[key] - previous[key] for key in _DELTA_KEYS if key in previous}


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _census_payload(report: ConsolidationReport) -> dict[str, Any]:
    """The machine-readable census block of the run record (§7)."""
    return {
        # the cadence. ``skipped`` marks a run that did not run the
        # census, so no later run reads its empty counts as a measurement.
        "skipped": report.census_skipped,
        "last_ran_at": _iso(report.census_last_ran_at),
        "next_due_at": _iso(report.census_next_due_at),
        "scope": report.census_scope,
        "watermark": _iso(report.census_watermark),
        "scope_particle_count": report.census_scope_particle_count,
        "cards": dict(report.card_counts),
        **({"episode": report.episode_shadow} if report.episode_shadow is not None else {}),
        "contested_bases": dict(report.contested_bases),
        "contradiction_candidate_pairs": report.contradiction_candidate_pairs,
        "contradiction_intra_scope_pairs": report.contradiction_intra_scope_pairs,
        "contradiction_probes_run": report.contradiction_probes_run,
        "contradiction_probe_cap": report.contradiction_probe_cap,
        "contradiction_previously_cleared": report.contradiction_previously_cleared,
        "contradiction_reached_pairs": report.contradiction_reached_pairs,
        "contradiction_reached_probed": report.contradiction_reached_probed,
        **(
            {"census_changes": report.census_changes.model_dump()}
            if report.census_changes is not None
            else {}
        ),
        "contradiction_verified": report.contradiction_verified,
        "contradiction_flagged": report.contradiction_flagged,
        "contradiction_confirmed": report.contradiction_confirmed,
        "contradiction_unverified": report.contradiction_unverified,
        "contradiction_disagreements": report.contradiction_disagreements,
        "contradiction_grouped_pairs": report.contradiction_grouped_pairs,
        **(
            {"contradiction_ladder": report.contradiction_ladder.payload()}
            if report.contradiction_ladder is not None
            else {}
        ),
        "disclosure_open_records": report.disclosure_open_records,
        "contested_census_claims": report.contested_census_claims,
        **({"disclosure": report.disclosure.payload()} if report.disclosure is not None else {}),
        "duplicate_candidate_pairs_total": report.duplicate_candidate_pairs_total,
        "duplicate_in_scope": report.duplicate_in_scope,
        "duplicate_groups_total": report.duplicate_groups_total,
        "duplicate_groups_in_scope": report.duplicate_groups_in_scope,
        "duplicate_group_beliefs": report.duplicate_group_beliefs,
        "duplicate_withheld": dict(report.duplicate_withheld),
        "duplicate_cross_subject_pairs": report.duplicate_cross_subject_pairs,
        "duplicate_cross_subject_groups": report.duplicate_cross_subject_groups,
        "pending_backlog": report.pending_remaining,
        "pending_extracted": report.pending_extracted,
        "pending_empty": report.pending_empty,
        "pending_revision_settled": report.pending_revision_settled,
        "pending_restated": report.pending_restated,
        "pending_restatement_lineage": report.pending_restatement_lineage,
        "pending_restatement_shadow": report.pending_restatement_shadow,
        "pending_restatement_unasked": report.pending_restatement_unasked,
        "pending_still_stated_asked": report.pending_still_stated_asked,
        "pending_still_stated_reasked": report.pending_still_stated_reasked,
        "pending_still_stated_shadow": report.pending_still_stated_shadow,
        "pending_still_stated_kept": report.pending_still_stated_kept,
        "pending_still_stated_no_anchor": report.pending_still_stated_no_anchor,
        "pending_still_stated_not_found": report.pending_still_stated_not_found,
        "pending_still_stated_not_asked": report.pending_still_stated_not_asked,
        "pending_retry": report.pending_retry,
        "pending_partial": report.pending_partial,
        "pending_waiting": report.pending_waiting,
        "pending_absences": report.pending_absences,
        "absence_retired": report.absence_retired,
        "pending_failed": report.pending_failed,
        "pending_reset_stale": report.pending_reset_stale,
        "pending_oldest_at": (
            report.pending_oldest_at.isoformat() if report.pending_oldest_at else None
        ),
        "pending_collapsed": report.pending_collapsed,
        "pending_held": report.pending_held,
        "pending_deferred_metered": report.pending_deferred_metered,
        "metered_principals_deferred": report.metered_principals_deferred,
        "pending_refused": report.pending_refused,
        "refresh_checked": report.refresh_checked,
        "refresh_updated": report.refresh_updated,
        "refresh_missing": report.refresh_missing,
        "refresh_absent_recorded": report.refresh_absent_recorded,
        "refresh_refused": report.refresh_refused,
        "refresh_other_host": report.refresh_other_host,
        "refresh_origin_unknown": report.refresh_origin_unknown,
        "refresh_skipped": report.refresh_skipped,
        # the embed pass's counts; omitted on a run that skipped it.
        **({"embed": report.embed.payload()} if report.embed is not None else {}),
        # the validity pass's counts; omitted on a run that skipped it.
        **({"validity": _validity_payload(report.validity)} if report.validity is not None else {}),
        "reconcile_demoted": report.reconcile_demoted,
        "reconcile_candidate_pairs": report.reconcile_candidate_pairs,
        "reconcile_probes_run": report.reconcile_probes_run,
        # The update sweep: what qualified, what was probed under
        # which cap, whether the cap stopped it, and in what order it went, so
        # a pair left unprobed can be told from one that never qualified. The
        # probed pairs themselves are in the probe-verdict ledger the pointer
        # names, not copied here.
        "update_candidate_pairs": report.update_candidate_pairs,
        "update_probes_run": report.update_probes_run,
        "update_probe_cap": report.update_probe_cap,
        "update_cap_reached": report.update_cap_reached,
        "update_not_reached": report.update_not_reached,
        # the same counts per probe tier.
        "update_tier_pairs": dict(report.update_tier_pairs),
        "update_tier_probed": dict(report.update_tier_probed),
        "update_tier_not_reached": dict(report.update_tier_not_reached),
        "update_ordering": UPDATE_PROBE_ORDER,
        "update_probe_ledger": dict(UPDATE_PROBE_LEDGER),
        "update_demoted": report.update_demoted,
        "update_fixed_slot": report.update_fixed_slot,
        "update_previously_cleared": report.update_previously_cleared,
        # what the gather refused before any probe, so a night that
        # probed nothing because attribution declined every pair is told from
        # a quiet one.
        "update_gathered_pairs": report.update_gathered_pairs,
        "update_order_declined": report.update_order_declined,
        "update_attribution_declined": report.update_attribution_declined,
        # the qualifying pairs the observer gate declined. Gathered
        # pairs are order-declined, observer-declined, previously cleared or
        # candidates (``update_candidate_pairs`` is counted after the ledger skip).
        "update_observer_declined": report.update_observer_declined,
        **({"paraphrases": report.paraphrases.payload()} if report.paraphrases is not None else {}),
        **({"reanchor": report.reanchor.payload()} if report.reanchor is not None else {}),
        **({"release": report.release.payload()} if report.release is not None else {}),
        **(
            {"restated_links": report.restated_links.payload()}
            if report.restated_links is not None
            else {}
        ),
        "utility_literal": report.utility_literal,
        "utility_behavioural": report.utility_behavioural,
        "utility_behavioural_calls": report.utility_behavioural_calls,
        "utility_behavioural_exhausted_after": report.utility_behavioural_exhausted_after,
        "curation_queue_total": report.curation_queue_total,
        "curation_session_bound": report.curation_session_bound,
        "curation_snapshot_id": report.curation_snapshot_id,
        "curation_snapshot_built_at": _iso(report.curation_snapshot_built_at),
        **({"curation_reach": report.curation_reach} if report.curation_reach is not None else {}),
        **(
            {
                "abstraction_clusters": report.abstraction.clusters_found,
                "abstraction_promoted": len(report.abstraction.promoted_particle_ids),
                "abstraction_proposed": len(report.abstraction.proposed_event_ids),
                "abstraction_rejected_entailment": report.abstraction.rejected_entailment,
                "abstraction_rejected_population_scope": (
                    report.abstraction.rejected_population_scope
                ),
                "abstraction_rejected_duplicate": report.abstraction.rejected_duplicate,
                # Same-text successors minted by rungs 1–3.
                "abstraction_revalidated": (
                    report.abstraction.revalidation.refreshed_structural
                    + report.abstraction.revalidation.refreshed_entailed
                    + report.abstraction.revalidation.refreshed_paraphrase
                ),
                "abstraction_superseded": report.abstraction.revalidation.superseded,
                "abstraction_retired": report.abstraction.revalidation.retired,
                "abstraction_deferred_in_review": (
                    report.abstraction.revalidation.deferred_in_review
                ),
            }
            if report.abstraction is not None
            else {}
        ),
    }


# ---------------------------------------------------------------------------
# The interactive audit's recording (§7 — ``actor: audit``)
# ---------------------------------------------------------------------------


async def record_audit_run(
    session: AsyncSession,
    audit_report: AuditReport,
    *,
    started_at: datetime,
    actor: str = "audit",
) -> None:
    """Record an interactive audit as a ``CONSOLIDATION_RUN`` event (§7).

    The audit contributes to the §7 *delta report* (the most-recent-prior-run
    comparison) — a request asked for exactly this record and is discharged
    here. Correction (v1.74.1): an ``actor: audit`` event is **not**
    watermark-eligible and does **not** satisfy ``--if-due`` — the audit runs
    neither reconcile, utility mining, curation refresh, nor projection, so it
    must not stand in for a consolidation run (see :func:`latest_run_event`).
    Flushes via
    ``record_event``; the caller owns the commit, exactly like the audit's
    other writes. (``AuditReport`` is imported under ``TYPE_CHECKING`` only:
    ``operations.audit`` imports this module at runtime for the shared payload
    shape, so a runtime import here would be a cycle.)
    """
    completed_at = _utcnow()
    harvested = audit_report.files_audited is not None or audit_report.transcripts_audited > 0
    extract_pass = ConsolidationPass(
        name="extract",
        status="ran" if harvested else "skipped",
        detail=None if harvested else "re-audit — no harvest",
        llm_calls=int(audit_report.extracted_snapshots),
    )
    census_pass = ConsolidationPass(
        name="census",
        status="ran",
        llm_calls=int(audit_report.contradiction_probes_run),
    )
    counts = {bucket.kind.value: bucket.count for bucket in audit_report.buckets}
    report = ConsolidationReport(
        store=audit_report.store,
        actor=actor,
        card_counts=counts,
        contradiction_candidate_pairs=audit_report.contradiction_candidate_pairs,
        contradiction_intra_scope_pairs=audit_report.contradiction_intra_scope_pairs,
        contradiction_probes_run=audit_report.contradiction_probes_run,
        # Built right after the audit ran, so today's config is the audit's cap.
        contradiction_probe_cap=(
            get_config().audit.max_contradiction_probes
            if audit_report.contradiction_candidate_pairs or audit_report.contradiction_probes_run
            else None
        ),
        contradiction_previously_cleared=audit_report.contradiction_previously_cleared,
        contradiction_verified=audit_report.contradiction_verified,
        contradiction_flagged=audit_report.contradiction_flagged,
        contradiction_confirmed=audit_report.contradiction_confirmed,
        contradiction_unverified=audit_report.contradiction_unverified,
        contradiction_disagreements=audit_report.contradiction_disagreements,
        contradiction_grouped_pairs=audit_report.contradiction_grouped_pairs,
        contradiction_ladder=audit_report.contradiction_ladder,
        duplicate_candidate_pairs_total=audit_report.duplicate_candidate_pairs_total,
        # the audit's store-wide duplicate count is in groups.
        duplicate_groups_total=audit_report.duplicate_candidate_pairs_total,
        duplicate_group_beliefs=audit_report.duplicate_group_beliefs,
        pending_extracted=audit_report.extracted_snapshots,
    )
    payload = build_run_payload(
        store=audit_report.store,
        actor=actor,
        scope=audit_report.contradiction_probe_scope or "store",
        watermark=None,
        started_at=started_at,
        completed_at=completed_at,
        semantic_degraded=bool(audit_report.semantic_skipped),
        semantic_degraded_reason=audit_report.semantic_skip_reason,
        providers=_current_providers(),
        passes=[extract_pass, census_pass],
        census=_census_payload(report),
        llm_usage=audit_report.llm_usage,
        rungs=audit_report.rung_counts,
    )
    # an audit never runs the update pass, so it carries the
    # streak forward and the curation card stays up through it.
    streak = await streak_for_run(session, payload, completed_at)
    if streak is not None:
        payload[UPDATE_STARVED_PAYLOAD_KEY] = streak.payload()
    await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.CONSOLIDATION_RUN,
        payload=payload,
    )


# ---------------------------------------------------------------------------
# The renderer (§7) — one renderer for terminal and --output
# ---------------------------------------------------------------------------


def _fmt_delta(deltas: dict[str, int], key: str) -> str:
    if key not in deltas:
        return ""
    value = deltas[key]
    sign = "+" if value > 0 else ""
    # Deltas compare with the last run that measured, which since is
    # the last census rather than last night.
    return f"  ({sign}{value} since the last census)"


def _pending_line(report: ConsolidationReport) -> str:
    """The pass 1 headline: what was extracted, and how much is still waiting."""
    parts = [f"extracted {report.pending_extracted}", *_clauses(report, _EXTRACT_COUNTERS)]
    line = "  pending          " + ", ".join(parts)
    remaining = _PENDING_REMAINING.clause(report)
    if remaining is not None:
        if report.pending_oldest_at is not None:
            remaining += f", oldest waiting since {report.pending_oldest_at:%Y-%m-%d}"
        line += f" ({remaining}; the next run continues)"
    for clause in _clauses(report, _EXTRACT_SET_ASIDE):
        line += f"; {clause}"
    if report.extract_classes is not None and (split := report.extract_classes.render()):
        line += f"; {split}"
    if report.extract_budget is not None:
        line += f"; {render_budget_clause(report.extract_budget)}"
    return line


def render_paraphrases_line(paraphrases: ParaphraseReport) -> str:
    """The run report's line for the paraphrases pass."""
    if paraphrases.skipped_reason is not None:
        return f"  paraphrases      skipped ({paraphrases.skipped_reason})"
    parts = [f"{paraphrases.triggers} update(s) examined"]
    if paraphrases.retired:
        parts.append(f"{len(paraphrases.retired)} other phrasing(s) retired")
    if paraphrases.kept:
        parts.append(f"{len(paraphrases.kept)} candidate(s) kept")
    if paraphrases.previously_cleared:
        parts.append(f"{paraphrases.previously_cleared} previously cleared")
    if paraphrases.capped:
        parts.append(
            f"capped at {paraphrases.probe_cap} probe(s) (consolidation.max_paraphrase_probes)"
        )
    if paraphrases.waiting:
        parts.append(f"{paraphrases.waiting} waiting")
    return "  paraphrases      " + ", ".join(parts)


def render_reanchor_line(reanchor: ReanchorReport) -> str:
    """The report line for pass 2c."""
    if reanchor.skipped_reason is not None:
        return f"  re-anchor        skipped ({reanchor.skipped_reason})"
    parts = [f"{reanchor.triggers} update(s) examined"]
    if reanchor.restated:
        parts.append(f"{len(reanchor.restated)} dependent claim(s) restated")
    if reanchor.matched_existing:
        parts.append(f"{len(reanchor.matched_existing)} matched to an existing claim")
    if reanchor.unrestated:
        parts.append(f"{len(reanchor.unrestated)} kept for review (stale_basis)")
    if reanchor.unanswered:
        parts.append(f"{reanchor.unanswered} candidate(s) the probe gave no verdict for")
    if reanchor.skipped_newer_schema:
        parts.append(
            f"{reanchor.skipped_newer_schema} candidate(s) written by a newer schema "
            "left for a newer SDK"
        )
    if reanchor.waiting:
        parts.append(f"{reanchor.waiting} waiting")
    return "  re-anchor        " + ", ".join(parts)


def render_release_line(release: ReleaseReport) -> str:
    """The report line for pass 2d."""
    if release.skipped_reason is not None:
        return f"  release          skipped ({release.skipped_reason})"
    parts = [f"{release.examined} of {release.qualifying} held claim(s) examined"]
    if release.released:
        parts.append(f"{len(release.released)} released")
    if release.blocked:
        parts.append(f"{len(release.blocked)} still contradicted (kept for review)")
    if release.incomplete:
        parts.append(f"{release.incomplete} left open on an incomplete check")
    if release.unchanged:
        parts.append(f"{release.unchanged} unchanged since last examined")
    if release.waiting:
        parts.append(f"{release.waiting} waiting")
    return "  release          " + ", ".join(parts)


def render_disclosure_line(disclosure: DisclosureReport) -> str:
    """The pass 3b report line: opened, closed, waiting, and why not."""
    if not disclosure.enabled:
        return f"  contradiction disclosure: off ({disclosure.not_minting_reason})"
    parts: list[str] = []
    if disclosure.opened:
        records = disclosure.opened_records
        claims = sum(int(o.get("members", 0)) for o in disclosure.opened)
        noun = "inconsistency" if records == 1 else "inconsistencies"
        parts.append(
            f"opened {records} {noun} ({claims} claims) for the agent (cap {disclosure.cap})"
        )
    elif disclosure.not_minting_reason:
        parts.append(f"opened none ({disclosure.not_minting_reason})")
    else:
        parts.append(f"opened none (cap {disclosure.cap})")
    lapsed = sum(1 for c in disclosure.closed if c.get("cause") == "lapsed")
    regrouped = sum(1 for c in disclosure.closed if c.get("cause") == "regrouped")
    withdrawn = sum(1 for c in disclosure.closed if c.get("cause") == "withdrawn")
    if lapsed:
        parts.append(f"closed {lapsed} whose side is no longer stated")
    if withdrawn:
        parts.append(f"closed {withdrawn} that a re-reading no longer confirms")
    if regrouped:
        parts.append(f"regrouped {regrouped}")
    parts.append(f"{len(disclosure.waiting)} waiting")
    if disclosure.dropped_waiting:
        parts.append(f"{len(disclosure.dropped_waiting)} waiting pair(s) no longer qualify")
    if disclosure.unsided:
        parts.append(f"{disclosure.unsided} group(s) could not be split into two sides")
    reread = disclosure.reread
    if reread.get("read") or reread.get("deferred"):
        note = (
            f"re-read {reread.get('read', 0)} pair(s) confirmed under an earlier instruction, "
            f"withdrew {reread.get('withdrawn', 0)}"
        )
        if reread.get("failed"):
            note += f", {reread['failed']} unread"
        if reread.get("deferred"):
            note += (
                f", {reread['deferred']} left for a later night "
                "(consolidation.contradiction_disclosure.max_rereadings_per_run)"
            )
        parts.append(note)
    extract = disclosure.extract_reread
    if extract.get("read") or extract.get("deferred"):
        # records extraction opened on the probe alone.
        note = (
            f"read {extract.get('read', 0)} record(s) extraction opened without a second "
            f"reading, withdrew {extract.get('withdrawn', 0)}"
        )
        if extract.get("failed"):
            note += f", {extract['failed']} unread"
        if extract.get("deferred"):
            note += f", {extract['deferred']} left for a later night"
        if extract.get("neighbour_probes"):
            note += f", asked the probe about {extract['neighbour_probes']} nearby claim(s)"
        parts.append(note)
    return "  contradiction disclosure: " + "; ".join(parts)


def _census_cap_line(report: ConsolidationReport) -> str:
    """The census's "probed X of Y" disclosure, naming the bound that stopped it.

    Reads the cap the run recorded, never today's config: the run's own
    ``audit.max_contradiction_probes`` is the bound when the probe spent all
    of it, and a probe that stopped short of it (the sequential loop stops
    when the LLM becomes unavailable) says so instead of blaming the cap.
    """
    probed, candidates = report.contradiction_probes_run, report.contradiction_candidate_pairs
    cap = report.contradiction_probe_cap
    head = f"  contradiction probe capped: probed {probed:,} of {candidates:,} candidate pairs"
    if cap is not None and probed >= cap:
        return f"{head} (cap reached: audit.max_contradiction_probes = {cap:,})"
    if cap is not None:
        return (
            f"  contradiction probe stopped short: probed {probed:,} of {candidates:,} "
            f"candidate pairs, before its cap (audit.max_contradiction_probes = {cap:,})"
        )
    return f"{head} (audit.max_contradiction_probes)"


def _budget_lines(report: ConsolidationReport) -> list[str]:
    """The dollar budget's disclosure; nothing when the run had none."""
    budget = report.budget
    if budget is None or budget.budget_usd is None:
        return []
    lines = [
        "",
        f"  spend budget: spent US{format_usd(budget.spent_usd)} of "
        f"US{format_usd(budget.budget_usd)} (consolidation.budget_usd)"
        + (f"; skipped {', '.join(budget.skipped_passes)}" if budget.skipped_passes else ""),
    ]
    if budget.skipped_requests:
        where = f" during {budget.exhausted_in_pass}" if budget.exhausted_in_pass else ""
        lines.append(
            f"  spend budget: {budget.skipped_requests} request(s) in "
            f"{budget.skipped_chunks} batch chunk(s) not submitted{where}; they read as "
            "unavailable and a later run retries them"
        )
    if report.census_probe_skipped:
        lines.append(f"  contradiction probe not run: {report.census_probe_skipped}")
    if report.utility_behavioural_skipped:
        lines.append(
            f"  use judge not run (no utility events credited): "
            f"{report.utility_behavioural_skipped}"
        )
    return lines


def render_rung_lines(report: ConsolidationReport) -> list[str]:
    """Which reasoners decided how much this run, and each admission's standing.

    One line per ladder that ran, its settled verdicts by deciding rung; the
    census's duplicate-key line (what the cap bought, and how many probed
    pairs were one sentence twice); then one line per shadow rung verdict and
    per label set of the owner's labels, each read on its bar: admit, keep
    watching or rejected, never a running precision.
    """
    lines: list[str] = []
    for kind, sections in sorted(report.rung_counts.items()):
        settled = sections.get("settled", {})
        if not settled:
            continue
        parts = []
        for rung, verdicts in settled.items():
            counts = ", ".join(f"{verdict} {n:,}" for verdict, n in verdicts.items())
            parts.append(f"{rung} ({counts})")
        lines.append("")
        lines.append(f"  reasoners, {kind}: " + "; ".join(parts))
    ladder = report.contradiction_ladder
    if ladder is not None and ladder.probed_distinct:
        identical = ladder.probed_identical
        share = identical / ladder.probed_distinct
        line = (
            f"  census cap bought {ladder.probed_distinct:,} distinct pairs; "
            f"{identical:,} probed pair(s) were one sentence twice ({share:.1%}), "
            f"{ladder.repeated_pairs:,} repeated pair(s) dropped"
        )
        if ladder.observer_ordered:
            line += (
                f"; {ladder.in_scope_probed:,} in scope, {ladder.cross_scope_probed:,} "
                f"cross-scope ({ladder.cross_scope_reserved:,} reserved)"
            )
        lines.append(line)
    lines.extend(bar_lines(report.shadow_standings, report.owner_standings))
    return lines


def render_consolidation_report(report: ConsolidationReport) -> str:
    """Render the §7 report shape — headline deltas, disclosures, the queue."""
    lines: list[str] = []
    when = (report.completed_at or report.started_at).strftime("%Y-%m-%d %H:%M")
    if report.previous_run_at is not None:
        prev = report.previous_run_at.strftime("%Y-%m-%d %H:%M")
        lines.append(f"Consolidated store '{report.store}' — {when} (previous run: {prev})")
    else:
        lines.append(f"Consolidated store '{report.store}' — {when} (first recorded run)")
    lines.append("")

    # --- Headline counts + deltas (a degraded run never reads "0"; §6) -----
    if report.census_skipped is not None:
        # no census tonight. Say when it last ran and when it is next
        # due, and show its counts as that census's, never as tonight's.
        lines.append(f"  {report.census_skipped}")
        last = report.census_last_headline
        if last:
            lines.append(
                f"  as of that census: {_plural(last.get('contradictions', 0), 'contradiction')}, "
                f"{_plural(last.get('duplicates', 0), 'duplicate group')}, "
                f"{last.get('stale', 0)} stale"
            )
    elif report.semantic_degraded or report.census_probe_skipped:
        reason = report.semantic_degraded_reason or report.census_probe_skipped or "LLM unavailable"
        lines.append(f"  contradictions   not probed this run ({reason})")
    else:
        contradictions_line = (
            f"  contradictions   {report.headline_contradictions}"
            f"{_fmt_delta(report.deltas, 'contradictions')}"
        )
        if report.contradiction_verified:
            # the count is confirmed flags; say what the probe flagged.
            contradictions_line += (
                f"  [first pass flagged {report.contradiction_flagged} claim pairs, "
                f"a second reading confirmed {report.contradiction_confirmed}"
                + (
                    f", {report.contradiction_unverified} not read"
                    if report.contradiction_unverified
                    else ""
                )
                + "]"
            )
        lines.append(contradictions_line)
    if report.disclosure is not None:
        lines.append(render_disclosure_line(report.disclosure))
    if report.census_skipped is None:
        dup_line = (
            f"  duplicates       {_plural(report.duplicate_groups_total, 'group')} over "
            f"{_plural(report.duplicate_group_beliefs, 'belief')}"
        )
        dup_line += _fmt_delta(report.deltas, "duplicates")
        if (
            report.census_scope == "delta"
            and report.duplicate_groups_in_scope < report.duplicate_groups_total
        ):
            dup_line += f"  [{report.duplicate_groups_in_scope} touch the census's delta]"
        lines.append(dup_line)
        lines.append(
            f"  stale            {report.headline_stale}{_fmt_delta(report.deltas, 'stale')}"
        )
    if report.closure is not None:
        lines.extend(render_closure_lines(report.closure, report.closure_previous))
    skip = _REFRESH_SKIPS.get(report.refresh_skipped or "")
    if skip is not None:
        reason, fix = skip
        lines.append(f"  local sources    not read: {reason} ({fix})")
    if report.refresh_checked:
        refresh = ", ".join(_clauses(report, _REFRESH_COUNTERS, detail=True))
        lines.append(f"  local sources    {refresh}")
    lines.append(_pending_line(report))
    if report.embed is not None and (
        report.embed.filled or report.embed.still_missing or report.embed.other_model
    ):
        lines.append(f"  embeddings       {_embed_clause(report.embed)}")
    if report.validity is not None and (
        report.validity.set or report.validity.cleared or report.validity.failed
    ):
        lines.append(f"  world time       {_validity_clause(report.validity)}")
    if _RECONCILE_DEMOTED.count(report):
        lines.append(f"  reconcile        {_RECONCILE_DEMOTED.clause(report)}")
    if any(counter.count(report) for counter in _UPDATE_COUNTERS):
        lines.append(f"  update sweep     {', '.join(_clauses(report, _UPDATE_COUNTERS))}")
    if report.update_starved is not None:
        lines.append(f"  {render_starved_line(report.update_starved, _census_payload(report))}")
    if report.paraphrases is not None:
        lines.append(render_paraphrases_line(report.paraphrases))
    if report.reanchor is not None:
        lines.append(render_reanchor_line(report.reanchor))
    if report.release is not None and (report.release.qualifying or report.release.skipped_reason):
        lines.append(render_release_line(report.release))
    if report.restated_links is not None:
        lines.append(render_restated_line(report.restated_links))
    utility = f"  utility events   +{report.utility_literal + report.utility_behavioural}"
    if report.utility_behavioural:
        utility += f" ({report.utility_behavioural} behavioural)"
    lines.append(utility)
    if report.rank_lift is not None:
        lines.extend(render_rank_lift_lines(report.rank_lift))
    if report.group_titles is not None:
        lines.append(f"  {render_cycle_line(report.group_titles)}")
    if report.subject_classes is not None:
        lines.append(f"  {render_class_fill_line(report.subject_classes)}")
    if report.abstraction is not None:
        ab = report.abstraction
        parts: list[str] = []
        if ab.proposed_event_ids:
            parts.append(f"{len(ab.proposed_event_ids)} proposed")
        if ab.promoted_particle_ids:
            parts.append(f"{len(ab.promoted_particle_ids)} promoted")
        reval = ab.revalidation
        repaired = (
            reval.refreshed_structural + reval.refreshed_entailed + reval.refreshed_paraphrase
        )
        if repaired:
            parts.append(f"{repaired} revalidated")
        if reval.superseded:
            parts.append(f"{reval.superseded} superseded")
        if reval.retired:
            parts.append(f"{reval.retired} retired")
        if reval.deferred_in_review:
            parts.append(f"{reval.deferred_in_review} held for review")
        if not parts:
            parts.append("nothing to do")
        lines.append(f"  abstraction      {', '.join(parts)}")
    if report.projection is not None:
        rendered = report.projection.get("rendered", 0)
        lines.append(f"  projection       re-rendered ({rendered} memory file(s))")
        if report.projection.get("absences_recorded"):
            lines.append(
                f"  memory files     {report.projection['absences_recorded']} recorded as "
                "deleted; their claims retire at the next extraction pass"
            )
        if report.projection.get("absences_unrecorded"):
            lines.append(
                f"  memory files     {report.projection['absences_unrecorded']} no longer "
                "found and not recorded (a first or mass deletion): run "
                "`particles memory absences`"
            )

    # --- Disclosures (§6: every skip, cap, and degradation named) ----------
    if report.batch_wait is not None and report.batch_wait.moved_work:
        bw = report.batch_wait
        where = f", spent during {bw.exhausted_in_pass}" if bw.exhausted_in_pass else ""
        lines.append("")
        lines.append(
            f"  batch-wait budget: waited {bw.spent_seconds:.0f}s of {bw.budget_seconds:.0f}s"
            f"{where}; {bw.batches_cut_short} batch(es) cut short, "
            f"{bw.cancelled_batches} cancelled ({bw.cancelled_kept} request(s) kept, "
            f"{bw.cancelled_rerun} re-run, {bw.cancelled_lost} unavailable), "
            f"{bw.sequential_sets} set(s) "
            f"sequential at full price ({bw.sequential_requests} request(s)) "
            f"(consolidation.batch_wait.budget_seconds)"
        )
    if report.semantic_degraded:
        reason = report.semantic_degraded_reason or "LLM unavailable"
        lines.append("")
        lines.append(f"  semantic passes skipped: {reason}")
    lines.extend(_budget_lines(report))
    if (
        not report.semantic_degraded
        and report.census_skipped is None
        and report.contradiction_probes_run < report.contradiction_candidate_pairs
    ):
        lines.append("")
        lines.append(_census_cap_line(report))
        if report.contradiction_reached_pairs:
            # the share of the cap spent on claims sessions read.
            lines.append(
                f"  of them {report.contradiction_reached_probed} of "
                f"{report.contradiction_reached_pairs} pairs with a side a session reached "
                f"(audit.reached_probe_share = {get_config().audit.reached_probe_share})"
            )
    # the saving from the probe-verdict ledger, as a number.
    if not report.semantic_degraded:
        for line in _disclosures(report, (_CONTRADICTION_CLEARED,)):
            lines.extend(("", line))
    lines.extend(render_rung_lines(report))
    if not report.semantic_degraded:
        for line in _disclosures(report, _UPDATE_COUNTERS):
            lines.extend(("", line))
    if (
        not report.semantic_degraded
        and report.reconcile_probes_run < report.reconcile_candidate_pairs
    ):
        reconcile_cap = get_config().consolidation.max_reconcile_probes
        lines.append("")
        lines.append(
            f"  reconcile probe capped: probed {report.reconcile_probes_run} of "
            f"{report.reconcile_candidate_pairs} candidate pairs "
            f"(consolidation.max_reconcile_probes = {reconcile_cap})"
        )
    if report.refresh_remaining:
        refresh_cap = get_config().local_refresh.max_entries
        lines.append("")
        lines.append(
            f"  local refresh capped: checked {report.refresh_checked} entries, "
            f"{report.refresh_remaining} not reached this run "
            f"(local_refresh.max_entries = {refresh_cap})"
        )
    if report.utility_behavioural_exhausted_after is not None:
        behavioural_cap = get_config().utility.mining.max_behavioural_calls
        lines.append("")
        lines.append(
            f"  use-judge budget exhausted after "
            f"{report.utility_behavioural_exhausted_after} of "
            f"{report.utility_sessions_mined} sessions "
            f"(utility.mining.max_behavioural_calls = {behavioural_cap})"
        )
    if report.reanchor is not None and report.reanchor.warnings:
        lines.append("")
        for warning in report.reanchor.warnings:
            lines.append(f"  re-anchor: {warning}")
    if report.release is not None and report.release.warnings:
        lines.append("")
        for warning in report.release.warnings:
            lines.append(f"  release: {warning}")
    if report.abstraction is not None and report.abstraction.warnings:
        lines.append("")
        for warning in report.abstraction.warnings:
            lines.append(f"  abstraction: {warning}")
    if report.effective_scope == "delta" and report.watermark is not None:
        lines.append("")
        lines.append(
            f"  semantic scope: delta since {report.watermark:%Y-%m-%d %H:%M} UTC "
            f"({report.scope_particle_count or 0} beliefs) — pass --scope store for "
            f"the whole store"
        )
    if (
        report.census_scope == "delta"
        and report.census_watermark is not None
        and report.census_watermark != report.watermark
    ):
        lines.append(
            f"  census scope: delta since the last census, "
            f"{report.census_watermark:%Y-%m-%d %H:%M} UTC "
            f"({report.census_scope_particle_count or 0} beliefs)"
        )
    for entry in report.passes:
        if entry.name == "census" and report.census_skipped is not None:
            continue  # disclosed in the headline above
        if entry.status == "skipped":
            lines.append(f"  pass skipped: {entry.name} — {entry.detail}")
        elif entry.status == "failed":
            lines.append(f"  pass FAILED: {entry.name} — {entry.detail}")
    lines.extend(_disclosures(report, _EXTRACT_COUNTERS))

    # --- The morning's curation queue (§3.4) --------------------------------
    if report.curation_queue:
        lines.append("")
        shown = len(report.curation_queue)
        source = (
            f" (from the census of {report.curation_snapshot_built_at:%Y-%m-%d %H:%M} UTC)"
            if report.curation_snapshot_built_at is not None
            else ""
        )
        reach = report.curation_reach or {}
        of = (
            f"{reach.get('awake', 0)} awake of "
            f"{reach.get('awake', 0) + reach.get('dormant', 0)} open cards"
            if reach.get("applied")
            else f"{report.curation_queue_total}"
        )
        lines.append(f"Curation queue — top {shown} of {of}{source}:")
        for line in report.curation_queue:
            lines.append(f"  • {line}")
        if report.curation_session_bound:
            lines.append(f"  {session_bound_line(report.curation_session_bound)}")
    elif report.curation_session_bound:
        # the count is said even on a night with no card to offer.
        lines.append("")
        lines.append(session_bound_line(report.curation_session_bound))

    lines.append("")
    lines.append("Run 'particles curate' to work these down.")
    if report.llm_usage is not None:
        lines.append(render_usage_line(report.llm_usage))
    return "\n".join(lines) + "\n"
