# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""graph sub-Typer: write and clear the titles of a neighbourhood overview.

``particles graph titles <subject>`` writes a title for each group the
subject's overview shows and lacks one for. It is the only writer besides the
consolidation cycle's ``group_titles`` pass: a render reads titles and never
writes one. The verb reads and writes the local store, so it runs where the
store is.
"""

from __future__ import annotations

from dataclasses import replace

import typer

from particles.api.cli import app, run
from particles.api.cli._estimate_text import usd
from particles.api.cli._progress import confirm
from particles.api.cli._remote import refuse_remote_sync
from particles.api.cli._terminal import terminal_echo, terminal_field
from particles.db import session_scope, write_transaction

graph_app = typer.Typer(
    help="Write and clear the titles of a subject's graph overview.",
    no_args_is_help=True,
)
app.add_typer(graph_app, name="graph")


@graph_app.command("titles")
def graph_titles_cmd(
    subject: str = typer.Argument(..., help="Subject id, or its exact name or alias"),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the request count and the list-price estimate, and send nothing",
    ),
    clear: bool = typer.Option(
        False, "--clear", help="Delete every stored title of the subject, and write none"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
) -> None:
    """Write a title for each group of a subject's overview that has none.

    An overview divides a subject's neighbours into groups and captions each
    by its three most-linked members. A title is one line a model writes from
    the store's claims about a group's members. It is a caption the engine
    composed, not a belief the store holds, and the caption stays beneath it.

    One request covers every group of the subject that lacks a title. A group
    that already has one is left alone, so a second run sends nothing. The
    command prints its estimate and asks before it sends.

    A group with many lines between the groups inside it opens as those groups
    (graph.part_groups_min_crossing_lines). Each such group gets one further
    request, for the titles of the groups inside it. The estimate covers both.
    """
    refuse_remote_sync("graph titles")
    if clear and dry_run:
        typer.echo("Error: pass --clear or --dry-run, not both.", err=True)
        raise typer.Exit(2)
    if clear:
        run(_clear(subject, yes))
    else:
        run(_write(subject, dry_run, yes))


async def _clear(subject: str, yes: bool) -> None:
    from particles.operations.graph_titles import clear_titles, resolve_anchor
    from particles.store.graph_title_store import list_titles

    async with session_scope() as session:
        try:
            anchor = await resolve_anchor(session, subject)
        except ValueError as exc:
            terminal_echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from None
        held = len(await list_titles(session, anchor))
        if not held:
            terminal_echo("No stored titles for this subject.")
            return
        if not yes and not confirm(f"Delete {held} stored title(s) of {terminal_field(subject)}?"):
            terminal_echo("Nothing deleted.")
            return
        async with write_transaction(session):
            _, removed = await clear_titles(session, anchor)
    terminal_echo(f"Deleted {removed} stored title(s).")


async def _write(subject: str, dry_run: bool, yes: bool) -> None:
    from particles.llm.usage import render_usage_line, track_usage
    from particles.operations.graph_titles import (
        apply_titles,
        finish_inner_titles,
        plan_inner_titles,
        plan_titles,
        request_titles,
        unavailable_reason,
    )

    reason = unavailable_reason()
    if reason is not None and not dry_run:
        terminal_echo(f"Titles cannot be written here: {reason}.", err=True)
        raise typer.Exit(1)

    async with session_scope() as session:
        try:
            plan = await plan_titles(session, subject)
        except ValueError as exc:
            terminal_echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from None
        inner = await plan_inner_titles(session, plan.anchor_id)

        terminal_echo(
            f"{terminal_field(plan.anchor_name)}: {plan.shown_groups} group(s) shown, "
            f"{plan.kept} with a title, {len(plan.groups)} to write."
        )
        if inner.crowded_parts:
            terminal_echo(
                f"{inner.crowded_parts} of them open as their own groups: "
                f"{inner.shown_groups} group(s) inside, {inner.kept} with a title, "
                f"{inner.groups} to write."
            )
        if not plan.overview:
            terminal_echo(
                "This subject's neighbourhood fits in graph.max_nodes, so its default "
                "render draws subjects. Titles show when the overview is asked for."
            )
        dead = (
            len(plan.stale_ids)
            + len(plan.unmatched_ids)
            + len(inner.stale_ids)
            + len(inner.unmatched_ids)
        )
        if dead:
            terminal_echo(
                f"{dead} stored title(s) no longer belong to a group or quote a "
                f"retired claim, and would be deleted."
            )
        if plan.groups:
            claims = sum(len(g.brief.claims) for g in plan.groups)
            terminal_echo(
                f"1 request: {claims} claim(s) quoted, "
                f"{len(plan.system) + len(plan.prompt):,} characters, "
                f"estimated {usd(plan.estimate.usd)} at list price."
            )
        if inner.requests:
            claims = sum(len(g.brief.claims) for part in inner.requests for g in part.groups)
            size = sum(len(part.system) + len(part.prompt) for part in inner.requests)
            terminal_echo(
                f"{len(inner.requests)} request(s) for the groups inside: {claims} claim(s) "
                f"quoted, {size:,} characters, estimated {usd(inner.estimate.usd)} at list price."
            )
        if plan.groups and inner.requests:
            terminal_echo(
                f"In all: estimated {usd((plan.estimate + inner.estimate).usd)} at list price."
            )
        if dry_run:
            if reason is not None:
                terminal_echo(f"Titles cannot be written here: {reason}.")
            terminal_echo("Dry run: nothing sent, nothing stored.")
            return
        sending = plan.requests + len(inner.requests)
        if not sending and not dead:
            terminal_echo("Nothing to do.")
            return
        if sending and not yes and not confirm(f"Send {sending} request(s)?"):
            terminal_echo("Nothing sent.")
            return

        # The model is called outside the writer lock, and each request's
        # answers are stored in their own short write transaction.
        with track_usage() as usage:
            answers = await request_titles(plan)
            async with write_transaction(session):
                report = await apply_titles(session, plan, answers)
            if report.failed is not None:
                terminal_echo(
                    f"The request failed and nothing was stored: {report.failed}", err=True
                )
                raise typer.Exit(1)
            _echo_outcomes(report.outcomes)
            terminal_echo(
                f"{report.written} title(s) written, {report.declined} group(s) left without "
                f"one, {report.kept} kept, {report.dropped} stored title(s) deleted."
            )
            # An answer for a group inside a group may not repeat that group's
            # title. A title the request above just wrote is read from a second
            # plan; the requests sent stay the ones priced and confirmed.
            sent = inner.requests
            if report.written and sent:
                fresh = {
                    part.enclosing_part: part
                    for part in (await plan_inner_titles(session, plan.anchor_id)).requests
                }
                sent = tuple(
                    replace(
                        part,
                        also_taken=fresh[part.enclosing_part].also_taken,
                        enclosing=fresh[part.enclosing_part].enclosing,
                    )
                    if part.enclosing_part in fresh
                    else part
                    for part in sent
                )
            inside = []
            for part in sent:
                got = await request_titles(part)
                async with write_transaction(session):
                    inside.append(await apply_titles(session, part, got))
                terminal_echo(f"Inside {terminal_field(part.enclosing)}:")
                if inside[-1].failed is not None:
                    terminal_echo(
                        f"  the request failed and nothing was stored: {inside[-1].failed}",
                        err=True,
                    )
                else:
                    _echo_outcomes(inside[-1].outcomes)
            async with write_transaction(session):
                dropped = await finish_inner_titles(session, inner, inside)

    if inner.crowded_parts:
        terminal_echo(
            f"Inside the groups that open as their own groups: "
            f"{sum(r.written for r in inside)} title(s) written, "
            f"{sum(r.declined for r in inside)} group(s) left without one, {inner.kept} kept, "
            f"{dropped + sum(r.dropped for r in inside)} stored title(s) deleted."
        )
    writers = sorted({r.provider_model for r in (report, *inside) if r.provider_model})
    if writers:
        terminal_echo(f"Written by {', '.join(writers)}.")
    line = render_usage_line(usage.snapshot())
    if line:
        terminal_echo(line)
    if any(r.failed is not None for r in inside):
        raise typer.Exit(1)


def _echo_outcomes(outcomes: list[tuple[str, str | None, str]]) -> None:
    for caption, title, verdict in outcomes:
        shown = title if title is not None else f"(no title: {verdict})"
        terminal_echo(f"  {terminal_field(shown)}")
        terminal_echo(f"      {terminal_field(caption)}")
