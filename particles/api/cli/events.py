# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""`events` sub-Typer — read the operator event log.

Read-only inspection of operator decisions (retract / split / merge / alias /
confirm / unlink / trust / review / links / tags). Mirrors the `GET /events`
HTTP endpoints and the MCP `events` tool one-to-one — the three front-ends
share the `list_events` / `get_event` read model.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import typer

from particles.api.cli import app, run
from particles.api.cli._terminal import terminal_echo, terminal_field

#: The event type whose payload carries a belief's subject links before and
#: after; compared by value so this module needs no store import.
_SUBJECT_CHANGED = "PARTICLE_SUBJECT_CHANGED"


def _subject_names(payload: Mapping[str, Any], ids: object) -> str:
    """A subject list as the names recorded at the time, or ``(no subject)``.

    Names are stored text, so each passes through ``terminal_field``; an id the
    payload recorded no name for shows as its first eight characters.
    """
    names = payload.get("names")
    names = names if isinstance(names, Mapping) else {}
    if not isinstance(ids, list) or not ids:
        return "(no subject)"
    return ", ".join(terminal_field(str(names[i])) if i in names else f"{str(i)[:8]}…" for i in ids)


def _subject_change_lines(payload: Mapping[str, Any]) -> list[str]:
    """The one-line change a ``PARTICLE_SUBJECT_CHANGED`` event shows in a list."""
    before = _subject_names(payload, payload.get("before"))
    after = _subject_names(payload, payload.get("after"))
    lines = [f"    change: {before} → {after}"]
    undoes = payload.get("undoes")
    if isinstance(undoes, str) and undoes:
        lines.append(f"    undoes: {terminal_field(undoes[:8])}…")
    return lines


def _subject_list_block(payload: Mapping[str, Any], key: str) -> list[str]:
    """One line per subject of ``before`` or ``after``: its id and its recorded name."""
    ids = payload.get(key)
    names = payload.get("names")
    names = names if isinstance(names, Mapping) else {}
    if not isinstance(ids, list) or not ids:
        return ["  (no subject)"]
    return [
        f"  - {terminal_field(str(i))}  {terminal_field(str(names.get(i, '')))}".rstrip()
        for i in ids
    ]


events_app = typer.Typer(help="Inspect the operator event log.", no_args_is_help=True)
app.add_typer(events_app, name="events")


@events_app.command("list")
def events_list_cmd(
    particle: str | None = typer.Option(
        None, "--particle", help="Only events touching this particle id"
    ),
    subject: str | None = typer.Option(
        None, "--subject", help="Only events touching this subject id"
    ),
    entry: str | None = typer.Option(
        None, "--entry", help="Only events touching this corpus entry id"
    ),
    event_type: str | None = typer.Option(
        None, "--type", help="Only events of this type (e.g. SOURCE_RETRACTED)"
    ),
    principal: str | None = typer.Option(
        None,
        "--principal",
        help="Only events an HTTP caller with this principal wrote (e.g. mcp:claude-code)",
    ),
    key: str | None = typer.Option(
        None, "--key", help="Only events one engine key's requests wrote (its key id)"
    ),
    limit: int = typer.Option(50, "--limit", help="Maximum events to show"),
) -> None:
    """List operator events, newest first."""
    run(_events_list(particle, subject, entry, event_type, limit, principal, key))


async def _events_list(
    particle: str | None,
    subject: str | None,
    entry: str | None,
    event_type: str | None,
    limit: int,
    principal: str | None = None,
    key: str | None = None,
) -> None:
    from particles.api.client import get_backend
    from particles.store.event_store import OperatorEventType, ref_filter

    # Validate the filter arguments up front (pure — no store) so the operator
    # gets the same actionable message in both transports; the query itself
    # routes through the backend.
    try:
        ref_filter(particle=particle, subject=subject, corpus_entry=entry)
    except ValueError as exc:
        terminal_echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    if event_type is not None:
        try:
            OperatorEventType(event_type)
        except ValueError as exc:
            valid = ", ".join(t.value for t in OperatorEventType)
            terminal_echo(f"Unknown --type {event_type!r}. Valid: {valid}", err=True)
            raise typer.Exit(1) from exc

    events = await get_backend().events_list(
        particle=particle,
        subject=subject,
        entry=entry,
        event_type=event_type,
        limit=limit,
        principal=principal,
        key=key,
    )

    if not events:
        terminal_echo("No operator events.")
        return
    for e in events:
        when = e.occurred_at.strftime("%Y-%m-%d %H:%M")
        # The actor and the reason are stored text an agent key can choose,
        # so each prints on its own line with no live control and no line
        # break that could forge a refs: line (security review 2026-10-30-1,
        # AB38, AB70).
        line = f"{when}  {e.event_id[:8]}…  {e.event_type.value}  by {terminal_field(e.actor)}"
        terminal_echo(line)
        if e.reason:
            terminal_echo(f"    reason: {terminal_field(e.reason)}")
        if e.refs:
            refs = ", ".join(f"{r.ref_kind.value}:{r.ref_id[:8]}…" for r in e.refs)
            terminal_echo(f"    refs:   {refs}")
        if e.event_type.value == _SUBJECT_CHANGED and e.payload:
            for change in _subject_change_lines(e.payload):
                terminal_echo(change)


@events_app.command("show")
def events_show_cmd(
    event_id: str = typer.Argument(..., help="Event ID"),
) -> None:
    """Show one operator event in full (header + refs + payload)."""
    run(_events_show(event_id))


async def _events_show(event_id: str) -> None:
    import json

    from particles.api.client import get_backend

    event = await get_backend().event_show(event_id)
    if event is None:
        terminal_echo(f"Event {event_id!r} not found.", err=True)
        raise typer.Exit(1)

    terminal_echo(f"Event:    {event.event_id}")
    terminal_echo(f"When:     {event.occurred_at.isoformat()}")
    terminal_echo(f"Type:     {event.event_type.value}")
    terminal_echo(f"Actor:    {terminal_field(event.actor)}")
    if event.reason:
        terminal_echo(f"Reason:   {terminal_field(event.reason)}")
    if event.refs:
        terminal_echo("Refs:")
        for r in event.refs:
            terminal_echo(f"  - {r.ref_kind.value}: {terminal_field(r.ref_id)}")
    if event.event_type.value == _SUBJECT_CHANGED and event.payload:
        terminal_echo("Before:")
        for line in _subject_list_block(event.payload, "before"):
            terminal_echo(line)
        terminal_echo("After:")
        for line in _subject_list_block(event.payload, "after"):
            terminal_echo(line)
    if event.payload:
        terminal_echo("Payload:")
        typer.echo(json.dumps(event.payload, indent=2, sort_keys=True))
