# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""quality verb — instant extraction-quality dashboard (no LLM calls)."""

from __future__ import annotations

from particles.api.cli import app, run
from particles.api.cli._terminal import terminal_echo, terminal_field
from particles.api.client import get_backend
from particles.core.schema import CurationQueueCounts, QualityReport
from particles.core.status import Status
from particles.llm.usage import render_store_spend_line
from particles.operations.curation.precision import render_precision_lines

#: Width of a row's indent and label (colon included), and of its figure. Wide
#: enough for a structurizer stamp, so every figure in the report lines up.
_LABEL = 32
_FIGURE = 9


def _row(label: str, value: int, note: str = "", *, indent: int = 2) -> str:
    """One aligned ``label: figure  note`` line."""
    tail = f"  {note}" if note else ""
    return f"{' ' * indent}{label + ':':<{_LABEL - indent}}{value:>{_FIGURE},}{tail}"


@app.command("quality")
def quality_cmd() -> None:
    """Show the extraction quality dashboard.

    \b
    Displays particle counts by status, calibration source distribution,
    corpus snapshot status, subject coverage, recorded LLM spend, the open
    curation cards by reach, and the curation queue's precision over the
    default window. No LLM calls, just an instant read from the DB. An engine
    with observability on exports the same figures as metrics on a schedule.
    For full structural and semantic diagnostics use: particles lint
    """
    report = run(get_backend().quality())

    ts = report.generated_at.strftime("%Y-%m-%d %H:%M")
    terminal_echo(f"Extraction Quality Dashboard  ({ts})\n")

    _render_particles(report)
    _render_corpus(report)

    terminal_echo("\nSubjects")
    terminal_echo(_row("Total", report.total_subjects))
    if report.subjects_without_particles:
        terminal_echo(
            _row(
                "Without particles",
                report.subjects_without_particles,
                "no ACTIVE particle (run: particles lint)",
            )
        )

    # coverage is reported, never enforced — an un-annotated
    # particle is in a legal permanent state, so there is no warning flag here.
    terminal_echo("\nStructured claims")
    annotated = report.structured_claims
    fraction = annotated / report.active_particles if report.active_particles else 0.0
    terminal_echo(_row("Annotated", annotated, f"({fraction:.1%} of ACTIVE)"))
    for stamp, count in sorted(
        report.structured_claims_by_structurizer.items(), key=lambda x: -x[1]
    ):
        terminal_echo(_row(terminal_field(stamp), count, indent=4))
    if not annotated:
        terminal_echo("    (none yet: run particles structure)")

    # list price over recorded token counts, since the first
    # recorded run; absent until a run has recorded usage.
    if report.llm_spend is not None:
        terminal_echo(f"\n{render_store_spend_line(report.llm_spend)}")

    if report.curation_queue is not None:
        _render_queue(report.curation_queue)

    # how often the curation queue was right over the default window
    # (curation.precision_window_days); absent until the store has a collection
    # or a gesture. `particles curate --precision` prints the full report.
    if report.curation_precision is not None:
        terminal_echo("")
        for line in render_precision_lines(report.curation_precision, meanings=False):
            terminal_echo(line)
        terminal_echo("  Full report with what each outcome means: particles curate --precision")


def _status_label(status: str) -> str:
    return status.replace("_", " ").capitalize()


def _render_particles(report: QualityReport) -> None:
    terminal_echo("Particles")
    terminal_echo(_row("Active", report.active_particles))
    if report.inconsistency_particles:
        terminal_echo(
            _row(
                "Inconsistency",
                report.inconsistency_particles,
                _conflict_note(report.curation_queue),
            )
        )
    # Every other status, largest first: a store accumulating stale or retired
    # claims shows it here.
    shown = {Status.ACTIVE.value, Status.INCONSISTENCY.value}
    others = sorted(
        ((s, n) for s, n in report.particles_by_status.items() if s not in shown and n),
        key=lambda x: -x[1],
    )
    for status, count in others:
        terminal_echo(_row(_status_label(status), count))
    if report.active_without_embedding:
        # semantic query scores only embedded beliefs.
        terminal_echo(
            _row(
                "No embedding",
                report.active_without_embedding,
                "ACTIVE, not retrieved until a consolidation run embeds them",
            )
        )
    terminal_echo("  Calibration of ACTIVE:")
    for bucket in report.calibration:
        flag = (
            "  ⚠ above 50% threshold"
            if (bucket.source == "EXTRACTOR_DIRECT" and bucket.fraction > 0.5)
            else ""
        )
        terminal_echo(
            _row(
                terminal_field(bucket.source),
                bucket.count,
                f"({bucket.fraction:.1%}){flag}",
                indent=4,
            )
        )
    if not report.calibration:
        terminal_echo("    (no particles)")


def _conflict_note(queue: CurationQueueCounts | None) -> str:
    """Where the open conflict records stand in the curation queue."""
    if queue is None:
        return "open conflict records (review: particles curate --kind inconsistency)"
    awake = queue.awake.get("inconsistency", 0)
    if not queue.reach_applied:
        return f"open conflict records; {awake:,} carded in the curation queue"
    dormant = queue.dormant.get("inconsistency", 0)
    return f"open conflict records; curation queue: {awake:,} offered, {dormant:,} dormant"


def _render_corpus(report: QualityReport) -> None:
    terminal_echo("\nCorpus")
    terminal_echo(_row("Entries", report.total_entries))
    terminal_echo("  Snapshots:")
    terminal_echo(_row("Complete", report.snapshots_complete, indent=4))
    if report.snapshots_pending:
        held = (
            f"({report.snapshots_held_refused:,} held: refused, see particles curate)"
            if report.snapshots_held_refused
            else ""
        )
        terminal_echo(_row("Pending", report.snapshots_pending, held, indent=4))
    if report.snapshots_in_progress:
        terminal_echo(_row("In progress", report.snapshots_in_progress, indent=4))
    if report.snapshots_failed:
        terminal_echo(_row("Failed", report.snapshots_failed, "(run: particles reindex)", indent=4))


def _render_queue(queue: CurationQueueCounts) -> None:
    """The open cards of the newest collection, divided as the queue divides them."""
    built = f"  (collection built {queue.built_at:%Y-%m-%d %H:%M} UTC)" if queue.built_at else ""
    terminal_echo(f"\nCuration queue{built}")
    awake = sum(queue.awake.values())
    dormant = sum(queue.dormant.values())
    on_request = sum(queue.on_request.values())
    if queue.reach_applied:
        terminal_echo(_row("Awake", awake, "offered by particles curate"))
        terminal_echo(
            _row(
                "Dormant",
                dormant,
                f"no session reached their beliefs in {queue.reach_window_days} days "
                "(particles curate --dormant)",
            )
        )
    else:
        terminal_echo(_row("Open", awake, "offered by particles curate"))
    if on_request:
        terminal_echo(
            _row("On request", on_request, "listed by kind (particles curate --kind KIND)")
        )
    if queue.session_bound:
        terminal_echo(
            _row(
                "Not asked",
                queue.session_bound,
                "claims that report only their session's moment (particles curate --session-bound)",
            )
        )
