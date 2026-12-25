# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""lint verb — structural + optional semantic checks over the particle store."""

from __future__ import annotations

import json

import typer

from particles.api.cli import app, run
from particles.api.cli._terminal import terminal_echo
from particles.api.client import get_backend
from particles.config import get_config
from particles.core.schema import ContradictionCheck, LintReport, RetractedRestatementCheck

_DEFAULT_VERBOSE_CAP_PER_CATEGORY = 50


@app.command("lint")
def lint_cmd(
    fix: bool = typer.Option(
        False,
        help=(
            "Apply auto-fixable status transitions "
            "(STALENESS, RETRACTION_CASCADE, CORPUS_LINK_INTEGRITY)."
        ),
    ),
    semantic: bool = typer.Option(False, help="Run LLM-assisted semantic checks (slower)"),
    verify: bool = typer.Option(
        True,
        "--verify/--no-verify",
        help=(
            "With --semantic, read each contradiction flag a second time and show an "
            "unconfirmed flag as CONTRADICTION_UNCONFIRMED at WARNING. --no-verify skips "
            "the second readings and reports every flag as CONTRADICTION at ERROR."
        ),
    ),
    output_format: str = typer.Option("markdown", help="Output format: markdown or json"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show all findings in full"),
    category: str | None = typer.Option(
        None,
        "--category",
        help=(
            "Restrict --verbose output to one finding_type "
            "(e.g. STALENESS, GRANULARITY_VIOLATION_CANDIDATE)"
        ),
    ),
    limit_per_category: int = typer.Option(
        _DEFAULT_VERBOSE_CAP_PER_CATEGORY,
        "--limit-per-category",
        help=(
            "Cap verbose findings per category to keep output manageable; "
            "remainder is summarised. 0 disables the cap."
        ),
    ),
    low_coverage_threshold: int = typer.Option(
        3, help="Subjects with fewer ACTIVE CLAIM particles are flagged"
    ),
) -> None:
    """Run lint checks over the particle store."""
    planned: list[int] = []

    def say_plan(readings: int, usd: float | None) -> None:
        # Before the readings are sent: a remote engine cannot
        # call this, and its plan line is printed with the result instead.
        planned.append(readings)
        terminal_echo(_plan_line(readings, usd, sent=False), err=True)

    report = run(
        get_backend().lint(
            fix=fix,
            semantic=semantic,
            low_coverage_threshold=low_coverage_threshold,
            verify=verify,
            on_verify_plan=say_plan,
        )
    )

    if category is not None:
        if category not in report.summary:
            available = ", ".join(sorted(report.summary.keys())) or "(none)"
            terminal_echo(
                f"No findings with finding_type={category!r}. Categories in this run: {available}",
                err=True,
            )
            raise typer.Exit(code=1)
        report = _filter_report_by_category(report, category)

    if output_format == "json":
        if verbose:
            typer.echo(report.model_dump_json(indent=2))
        else:
            terminal_echo(_lint_summary_json(report))
        return

    if verbose:
        from particles.render.markdown import render_lint_report

        terminal_echo(
            render_lint_report(
                _cap_findings_for_render(report, limit_per_category),
            )
        )
    else:
        terminal_echo(_lint_summary_text(report, fix_applied=fix))
    check = report.contradiction_check
    if check is not None:
        if not planned and check.planned_readings:
            terminal_echo(
                _plan_line(check.planned_readings, check.readings_estimate_usd, sent=True),
                err=True,
            )
        terminal_echo(_check_line(check), err=True)
    restatement = report.retracted_restatement_check
    if restatement is not None:
        line = _restatement_line(restatement)
        if line is not None:
            terminal_echo(line, err=True)
        if verbose and restatement.withheld:
            terminal_echo(_withheld_block(restatement), err=True)
    if report.semantic_skipped:
        reason = {
            "egress": "network.egress does not allow the semantic_lint endpoint",
            "llm_unavailable": "the LLM is unavailable (circuit breaker open)",
        }.get(report.semantic_skipped_reason or "", "the LLM was unavailable")
        terminal_echo(f"Semantic checks skipped: {reason}. This is not a clean bill.", err=True)


def _model_name(model: str | None) -> str:
    """``claude-sonnet-5`` from ``anthropic/claude-sonnet-5``."""
    return (model or "the verification model").rsplit("/", 1)[-1]


def _usd(usd: float | None) -> str:
    return "an unpriced amount" if usd is None else f"about US${usd:.2f}"


def _plan_line(readings: int, usd: float | None, *, sent: bool) -> str:
    """The second readings' count and price.

    ``sent`` is the remote case: the engine already sent them by the time the
    client can say so.
    """
    model = _model_name(get_config().llm.for_purpose("verification").model)
    noun = "flagged pair" if readings == 1 else "flagged pairs"
    if sent:
        return f"  second reading: read {readings} {noun} on {model}, {_usd(usd)}"
    return (
        f"  second reading: {readings} {noun} to read on {model}, {_usd(usd)} "
        "(--no-verify skips it)"
    )


def _check_line(check: ContradictionCheck) -> str:
    """The ``contradiction check:`` line."""
    probed_flags = check.flagged - check.rung_flagged
    head = (
        f"  contradiction check: the first pass flagged {probed_flags:,} of "
        f"{check.probed:,} probed pairs"
    )
    if check.rung_flagged:
        head += f" (and a deterministic rung {check.rung_flagged:,} more, unprobed)"
    if not check.verify:
        return f"{head}; no second reading (--no-verify)"
    parts = [f"confirmed {check.confirmed:,}", f"rejected {check.rejected:,}"]
    if check.unread:
        words = {
            "egress": "network.egress refuses the verification endpoint",
            "llm_unavailable": "a call failed or the LLM is unavailable",
            "cap": "past the cap",
        }
        reasons = check.unread_reasons or (
            {check.unread_reason: check.unread} if check.unread_reason else {}
        )
        why = "; ".join(
            words.get(r, r) if len(reasons) == 1 else f"{n:,} {words.get(r, r)}"
            for r, n in reasons.items()
        )
        parts.append(f"could not read {check.unread:,}" + (f" ({why})" if why else ""))
    line = f"{head}; a second reading ({_model_name(check.verify_model)}) " + ", ".join(parts)
    if check.rejected_earlier:
        noun = "pair" if check.rejected_earlier == 1 else "pairs"
        line += (
            f"; {check.rejected_earlier:,} more {noun} an earlier second reading rejected "
            "are shown without a new call"
        )
    return line


_WITHHOLD_WORDS = {
    "identifier_cross": "crossed identifiers",
    "names_a_record": "naming a record",
}


def _restatement_line(check: RetractedRestatementCheck) -> str | None:
    """The ``retracted restatements:`` line (§3, §5); ``None`` when empty."""
    unread = check.anchors_other_model + check.anchors_without_vector
    if not check.anchors and not unread:
        return None
    claims = "retracted claim" if check.anchors == 1 else "retracted claims"
    line = (
        f"  retracted restatements: {check.flagged:,} flagged against {check.anchors:,} "
        f"{claims} at cosine {check.threshold:.2f}"
    )
    withheld = sum(check.withheld_counts.values())
    if withheld:
        parts = ", ".join(
            f"{n:,} {_WITHHOLD_WORDS.get(k, k)}" for k, n in sorted(check.withheld_counts.items())
        )
        line += f"; withheld {withheld:,} ({parts}; --verbose lists them)"
    if unread:
        line += (
            f"; {unread:,} retracted claim(s) could not be compared "
            "(no vector, or one under another embedding model)"
        )
    if check.anchors_left_out:
        oldest = check.oldest_anchor_retracted_at
        line += (
            f"; {check.anchors_left_out:,} older retracted claim(s) left out past "
            "lint.max_retraction_anchors"
            + (f", the oldest compared retracted {oldest.date().isoformat()}" if oldest else "")
        )
    if check.active_other_model:
        line += (
            f"; {check.active_other_model:,} ACTIVE belief(s) under another embedding "
            "model not compared"
        )
    return line


def _withheld_block(check: RetractedRestatementCheck) -> str:
    """Every withheld pair, so a true restatement a withhold lost can be seen."""
    lines = ["Withheld retracted restatements:"]
    for w in check.withheld:
        lines.append(
            f"  {w.similarity:.3f} {_WITHHOLD_WORDS.get(w.withhold, w.withhold)}: "
            f"{w.particle_id[:8]} “{w.particle_content}” vs retracted "
            f"{w.retracted_id[:8]} “{w.retracted_content}”"
        )
    return "\n".join(lines)


def _filter_report_by_category(report: LintReport, category: str) -> LintReport:
    """Return a LintReport restricted to one finding_type.

    ``summary`` keeps the full counts so the operator still sees the global
    shape; ``findings`` is filtered.
    """
    return LintReport(
        run_at=report.run_at,
        findings=[f for f in report.findings if f.finding_type == category],
        summary=report.summary,
        fixed_counts=report.fixed_counts,
        contradiction_check=report.contradiction_check,
        retracted_restatement_check=report.retracted_restatement_check,
    )


def _cap_findings_for_render(report: LintReport, limit_per_category: int) -> LintReport:
    """Truncate findings per category and append a synthetic INFO note when capped.

    Markdown rendering of 100k lines is hostile; this caps the rendered list
    while preserving the totals in ``summary`` and leaving a breadcrumb for
    how to drill deeper.
    """
    if limit_per_category <= 0:
        return report

    from particles.core.schema import LintFinding

    seen: dict[str, int] = {}
    kept: list[LintFinding] = []
    dropped: dict[str, int] = {}
    for f in report.findings:
        ft = f.finding_type
        seen[ft] = seen.get(ft, 0) + 1
        if seen[ft] <= limit_per_category:
            kept.append(f)
        else:
            dropped[ft] = dropped.get(ft, 0) + 1

    if not dropped:
        return report

    for ft, n in sorted(dropped.items()):
        kept.append(
            LintFinding(
                finding_type=ft,
                severity="INFO",
                detail=(
                    f"…and {n} more {ft} finding(s) suppressed by "
                    f"--limit-per-category={limit_per_category}. "
                    f"Re-run with --category {ft} --limit-per-category 0 to see all."
                ),
                recommended_action=None,
            )
        )
    return LintReport(
        run_at=report.run_at,
        findings=kept,
        summary=report.summary,
        fixed_counts=report.fixed_counts,
        contradiction_check=report.contradiction_check,
        retracted_restatement_check=report.retracted_restatement_check,
    )


def _lint_summary_text(report: LintReport, fix_applied: bool) -> str:
    fix_line = _render_fix_line(report, fix_applied)
    if not report.findings:
        head = f"✓ Lint clean  ({report.run_at.strftime('%Y-%m-%d %H:%M')} UTC)"
        return head if fix_line is None else f"{head}\n{fix_line}"
    errors = sum(1 for f in report.findings if f.severity == "ERROR")
    warnings = sum(1 for f in report.findings if f.severity == "WARNING")
    info = sum(1 for f in report.findings if f.severity == "INFO")
    parts = []
    if errors:
        parts.append(f"{errors} error{'s' if errors != 1 else ''}")
    if warnings:
        parts.append(f"{warnings} warning{'s' if warnings != 1 else ''}")
    if info:
        parts.append(f"{info} info")
    summary_line = ", ".join(parts)
    lines = [f"✗ Lint: {summary_line}  (run with --verbose for details)"]
    if fix_line is not None:
        lines.append(fix_line)
    for finding_type, count in sorted(report.summary.items()):
        severity = next(
            (f.severity for f in report.findings if f.finding_type == finding_type), "INFO"
        )
        icon = "✗" if severity == "ERROR" else "⚠" if severity == "WARNING" else "·"
        lines.append(f"  {icon} {finding_type}: {count}")
    return "\n".join(lines)


def _render_fix_line(report: LintReport, fix_applied: bool) -> str | None:
    """One-line summary of what --fix did. None when fix was disabled."""
    if not fix_applied:
        return None
    from particles.core.schema import FIX_CAPABLE_CATEGORIES

    total = sum(report.fixed_counts.values())
    if total == 0:
        considered = ", ".join(FIX_CAPABLE_CATEGORIES)
        return f"  Auto-fixed: 0  (categories considered: {considered})"
    per_cat = ", ".join(f"{cat}: {n}" for cat, n in sorted(report.fixed_counts.items()) if n > 0)
    return f"  Auto-fixed: {total}  ({per_cat})"


def _lint_summary_json(report: LintReport) -> str:
    return json.dumps(
        {
            "run_at": report.run_at.isoformat(),
            "summary": report.summary,
            "fixed_counts": report.fixed_counts,
            "error_count": sum(1 for f in report.findings if f.severity == "ERROR"),
            "warning_count": sum(1 for f in report.findings if f.severity == "WARNING"),
            "contradiction_check": (
                None
                if report.contradiction_check is None
                else report.contradiction_check.model_dump(mode="json")
            ),
            "retracted_restatement_check": (
                None
                if report.retracted_restatement_check is None
                else report.retracted_restatement_check.model_dump(
                    mode="json", exclude={"withheld"}
                )
            ),
        },
        indent=2,
    )
