# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""curate verb — the curation queue.

``particles curate`` prints the unified, finite, leverage-ranked worklist that
unions the existing read diagnostics; ``particles curate apply <gesture> <key>``
dispatches a card's gesture onto the existing write op.

With ``engine.base_url`` set the listing, ``--card`` and ``--refresh`` route
through the :class:`~particles.api.client.Backend` seam (``GET /curation``,
``GET /curation/cards/{key}``, ``POST /curation/rebuild``); ``--precision`` and
``curate apply`` have no engine route yet, so they refuse rather than act on a
local store.
"""

from __future__ import annotations

import json
import re
import shlex
import textwrap
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, NoReturn

import typer

from particles.api.cli import app, run
from particles.api.cli._logging import configure_logging
from particles.api.cli._remote import ensure_local, refuse_remote_sync
from particles.api.cli._terminal import terminal_echo
from particles.api.client import Backend, get_backend
from particles.config import get_config
from particles.core.ladders import WITHHELD_REASONS
from particles.core.schema import ProvenanceRefType
from particles.db import session_scope
from particles.operations.curation import BeliefRevision, QueueReach
from particles.operations.curation.cards import (
    KIND_TITLES,
    ON_REQUEST_WITHOUT_SUGGESTION,
    STITCH_CANDIDATE_GESTURES,
    UNEXAMINED_MEMBER_GESTURES,
    CardKind,
    ConflictBrief,
    CurationCard,
    ObserverScopeBrief,
    ObserverScopeKind,
    ParticleBrief,
    describe_gesture,
    session_bound_line,
    suggested_line,
)
from particles.operations.curation.session import served_unexamined
from particles.operations.curation.snapshot import CurationQueueResult
from particles.operations.curation.unexamined import retire_preview

curate_app = typer.Typer(no_args_is_help=False)
app.add_typer(curate_app, name="curate")


def _episode_line(shadow: dict[str, Any] | None) -> str:
    """The episode shadow the collection recorded, in one line."""
    if not shadow:
        return ""
    withheld = int(shadow.get("withheld", 0))
    sessions = int(shadow.get("session_cards", 0))
    admitted = int(shadow.get("admitted_withheld", 0))
    net = int(shadow.get("admitted_net", 0))
    return (
        f"Episode shadow: {withheld:,} pair and group cards would fold into {sessions:,} session "
        f"cards; admitted entries {admitted:,} (net {net:,}). Nothing is withheld yet."
    )


def _subjectless_episode_lines(shadow: dict[str, Any] | None) -> list[str]:
    """What each rung reads among the subjectless cards' members (stage 1)."""
    block = (shadow or {}).get("subjectless")
    if not isinstance(block, dict):
        return []
    rungs = block.get("rungs")
    lines = [
        f"Episode shadow, subjectless cards: of {int(block.get('members', 0)):,} members "
        f"({int(block.get('suggested', 0)):,} suggested), "
        f"{int(block.get('asked', 0)):,} come from sessions alone and "
        f"{int(block.get('no_reading', 0)):,} of those have no stored reading. "
        f"{int(block.get('session_bound', 0)):,} are read as reporting only their "
        f"session's moment ({int(block.get('session_bound_suggested', 0)):,} suggested). "
        + _left_out_clause(int(block.get("left_out", 0)))
    ]
    for stamp, counts in sorted(rungs.items()) if isinstance(rungs, dict) else ():
        if not isinstance(counts, dict):
            continue
        lines.append(
            f"  {stamp}: {int(counts.get('session_bound', 0)):,} "
            f"({int(counts.get('suggested', 0)):,} suggested, "
            f"{int(counts.get('unsuggested', 0)):,} not)"
        )
    return lines


def _left_out_clause(left_out: int) -> str:
    """The shadow line's last sentence: what an admitted stamp kept off the cards."""
    if not left_out:
        return "No member is left out."
    return f"{left_out:,} more were left out under an admitted stamp."


def session_bound_lines(count: int) -> list[str]:
    """The disclosure line for the claims no subject card asks about."""
    if count <= 0:
        return []
    return [f"{session_bound_line(count)} List them with `particles curate --session-bound`."]


def _freshness_line(result: CurationQueueResult, *, bypassed: bool = False) -> str:
    """One-line staleness stamp under the store header.

    Honest staleness beats a fast lie: an operator who can see when the
    collection was built can tell a genuinely quiet queue from a stale one, and
    knows whether `--refresh` is what they want.

    ``bypassed`` distinguishes the two ways a run can be live — the operator
    asked for it with ``--no-snapshot``, or the store simply has no collection
    yet — because only the second is something to act on.
    """
    if result.source == "live" or result.built_at is None:
        live = f"Collection: {result.collection_size:,} cards, collected live for this run"
        if bypassed:
            return live + " (--no-snapshot)."
        return live + " — no stored collection yet; `particles curate --refresh` builds one."
    age = result.age_seconds or 0.0
    if age < 3600:
        ago = f"{age / 60:.0f} min ago"
    elif age < 86_400:
        ago = f"{age / 3600:.1f} h ago"
    else:
        ago = f"{age / 86_400:.1f} days ago"
    stamp = result.built_at.strftime("%Y-%m-%d %H:%M UTC")
    line = f"Collection: {result.collection_size:,} cards, built {stamp} ({ago})"
    if result.stale:
        line += f" — {_stale_hint(result)}"
    delta = sorted(k for k, v in result.per_kind_scope.items() if v == "delta")
    if delta:
        line += f"; delta-scoped: {', '.join(delta)}"
    carried = sorted(k for k, v in result.per_kind_scope.items() if v == "carried")
    if carried:
        line += f"; carried forward: {', '.join(carried)}"
    return line + "."


def _stale_hint(result: CurationQueueResult) -> str:
    """The STALE nudge, naming what a refresh rebuilds and what it carries.

    `--refresh` runs the structural finders only (no `--semantic`), so the
    census's contradiction cards are carried into the new collection rather
    than re-probed. The date is when a contradiction probe last ran for them.
    """
    as_of = result.kind_as_of.get(CardKind.CONTRADICTION.value)
    if as_of is None:
        carry = "no census has probed for contradictions yet"
    else:
        carry = f"contradiction cards carry forward from the census of {as_of:%Y-%m-%d}"
    return f"STALE: run `particles curate --refresh` (rebuilds structural cards; {carry})"


def _resolve_kind(kind: str | None) -> CardKind | None:
    if kind is None:
        return None
    if kind.lower() == CardKind.DUPLICATE_PAIR.value:
        # the duplicate class is one card per group now.
        return CardKind.DUPLICATE_GROUP
    try:
        return CardKind(kind.lower())
    except ValueError as exc:
        valid = ", ".join(k.value for k in CardKind)
        raise typer.BadParameter(f"Unknown kind {kind!r}. Valid: {valid}") from exc


@curate_app.callback(invoke_without_command=True)
def curate_main(
    ctx: typer.Context,
    limit: int | None = typer.Option(
        None, "--limit", "-n", help="Cap the cards shown (default: curation.session_size)."
    ),
    kind: str | None = typer.Option(
        None,
        "--kind",
        "-k",
        help="Restrict to one card kind: " + ", ".join(k.value for k in CardKind) + ".",
    ),
    semantic: bool = typer.Option(
        False, "--semantic", help="Run the LLM-assisted finders (semantic contradiction)."
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Rebuild the card collection before showing it. Slow: "
        "the structural finders re-run store-wide. Contradiction cards carry "
        "forward from the last census unless --semantic re-probes them. Run "
        "this once on a store with no collection yet; the nightly `memory "
        "consolidate` does it for you after that.",
    ),
    no_snapshot: bool = typer.Option(
        False,
        "--no-snapshot",
        help="Bypass the persisted collection entirely and run the finders for "
        "this invocation without caching the result.",
    ),
    precision: bool = typer.Option(
        False,
        "--precision",
        help="Instead of the queue, report how often it was right: per card kind, "
        "the cards acted on, dismissed, snoozed and never touched over a window, "
        "with the denominator. Read from the gesture log; nothing is stored. "
        "--kind narrows the table to one kind.",
    ),
    since: str | None = typer.Option(
        None,
        "--since",
        help="With --precision: the start of the window, as YYYY-MM-DD or an ISO "
        "timestamp (default: curation.precision_window_days before now).",
    ),
    format_: str = typer.Option(
        "table",
        "--format",
        help="With --precision: table (default) or json.",
    ),
    dormant: bool = typer.Option(
        False,
        "--dormant",
        help="List the dormant cards instead of the awake ones, highest leverage "
        "first. A card is dormant when no session has reached any of its beliefs "
        "inside curation.reach.window_days. It stays open and takes the same "
        "gestures. Lists nothing unless curation.reach.enabled is set.",
    ),
    session_bound: bool = typer.Option(
        False,
        "--session-bound",
        help="List, in place of the queue, the claims with no subject that no card "
        "asks about because they report only their session's moment, newest first, "
        "each by its no_subject key. Each still takes every gesture. A claim is left "
        "out only under a stamp listed in curation.episode.subject_admitted, and "
        "never when it has a suggested subject.",
    ),
    card_key: str | None = typer.Option(
        None,
        "--card",
        help="Show one open card by its key, with every belief it names, each "
        "with its own key. A subjectless_source card lists its beliefs with a "
        "suggested subject in the queue; this lists them all.",
    ),
    verbose: bool = typer.Option(False, "--verbose"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    """Review the curation queue: today's highest-leverage problems in the store.

    Each card is one problem the existing checks found (an expired or contested
    belief, a likely duplicate, an unsubjected claim, a frequently cited URL
    that was never deposited). The listing shows the beliefs involved, the
    question the card asks, and what each offered gesture would do. Resolve a
    card with `particles curate apply GESTURE KEY`.
    \b
    Gestures applied directly by `curate apply`:
      affirm          the belief is correct; hide the card for good
      snooze          hide the card for a while (--days N)
      dismiss         not a real problem; hide the card for good
      retract         the belief is wrong; retract it (--reason TEXT)
      merge           a duplicate pair is one claim; link it co-evidential
      deposit         deposit a frequently cited URL into the corpus
      assign-subject  attach an unsubjected belief (--subject ID-OR-NAME)
      accept-subject  attach the subject the listing suggests for the belief
      supersede       replace the belief with a corrected one (--content TEXT
                      --reason TEXT --confidence F)
      accept, reject  decide on a proposed generalization
    \b
    Gestures that name another command instead:
      comment         resolve an INCONSISTENCY with `particles review`
      reindex         re-extract failed snapshots with `particles reindex`
    \b
    `--precision` reports how often the queue was right over a window, read
    from the gesture log: per kind, the share of cards acted on, dismissed,
    snoozed, and never touched, and what acted and dismissed mean for that
    kind. The same block appears in `particles quality`.
    \b
    With `curation.reach.enabled`, the queue offers only awake cards: those
    with a belief a session was shown at its start, was served by a query or
    an MCP read, or used, inside `curation.reach.window_days`, or that another
    active belief is derived from. Every other open card is dormant. It stays
    open, is counted in the queue's heading, opens with `--card`, and is
    offered again once a session reaches one of its beliefs. `--dormant`
    lists the dormant cards.
    \b
    A card that asks for no decision is listed only on request. A claim the
    engine retired as replaced is already retired, and a ruling on its card
    records whether the engine was right. The queue leaves those cards out,
    says how many there are, and `--kind demotion` lists them.
    \b
    A card of claims with no subject is in the queue only while the store has
    a suggested subject for one of them. The listing shows those claims, each
    with its suggestion, and `--card KEY` lists the others. A card with no
    suggestion is counted on its own line, and `--kind subjectless_source` or
    `--kind no_subject` lists it. `dismiss` on such a card rules only on the
    claims with no suggestion.
    \b
    A claim with no subject and no suggestion that reports only its session's
    moment, such as a test run or a commit landing, is on no card once the
    stamp that read it is listed in `curation.episode.subject_admitted`. The
    queue says how many there are, `--session-bound` lists them, and each
    still opens and takes every gesture by its `no_subject` key.
    """
    if ctx.invoked_subcommand is not None:
        return
    configure_logging(verbose, debug)
    kind_enum = _resolve_kind(kind)
    if format_ not in ("table", "json"):
        raise typer.BadParameter("Use table or json.", param_hint="--format")
    if precision:
        for flag, on in (
            ("--limit", limit is not None),
            ("--semantic", semantic),
            ("--refresh", refresh),
            ("--no-snapshot", no_snapshot),
            ("--dormant", dormant),
            ("--session-bound", session_bound),
        ):
            if on:
                raise typer.BadParameter(f"{flag} does not apply to --precision.")
        run(_show_precision(since=_parse_since(since), kind=kind_enum, format_=format_))
        return
    if card_key is not None:
        if (
            precision
            or refresh
            or no_snapshot
            or semantic
            or dormant
            or session_bound
            or limit is not None
            or kind
        ):
            raise typer.BadParameter("--card takes no other option.", param_hint="--card")
        run(_show_card(card_key))
        return
    if since is not None:
        raise typer.BadParameter("--since applies only with --precision.", param_hint="--since")
    if format_ != "table":
        raise typer.BadParameter("--format applies only with --precision.", param_hint="--format")
    if session_bound and dormant:
        raise typer.BadParameter(
            "--session-bound lists claims on no card; --dormant lists cards.",
            param_hint="--session-bound",
        )
    if session_bound and kind_enum not in (None, CardKind.NO_SUBJECT):
        raise typer.BadParameter(
            "--session-bound lists no_subject cards; drop --kind or use --kind no_subject.",
            param_hint="--session-bound",
        )
    run(
        _show(
            limit=limit,
            kind=kind_enum,
            semantic=semantic,
            refresh=refresh,
            no_snapshot=no_snapshot,
            dormant=dormant,
            session_bound=session_bound,
        )
    )


@curate_app.command("apply")
def curate_apply_cmd(
    gesture: str = typer.Argument(
        ...,
        help="affirm | snooze | dismiss | retract | merge | split | deposit | assign-subject "
        "| accept-subject | supersede | accept | reject | resolve | restore | retire "
        "| merge-subjects | link-subject | separate. The queue "
        "listing says what "
        "each one does to that card.",
    ),
    card_key: str = typer.Argument(..., help="The card key shown in the queue listing."),
    reason: str | None = typer.Option(
        None,
        "--reason",
        help="Rationale, recorded on the audit event. Required for supersede, where it "
        "is also the new belief's source unless --source or --corpus-entry is given.",
    ),
    days: int | None = typer.Option(None, "--days", help="Snooze window in days."),
    subjects: list[str] | None = typer.Option(
        None,
        "--subject",
        help="Subject id or name. assign-subject takes one. For supersede, "
        "repeat it to replace the belief's subjects; omit it to keep them.",
    ),
    content: str | None = typer.Option(
        None, "--content", help="supersede: the corrected belief, one claim."
    ),
    confidence: float | None = typer.Option(
        None,
        "--confidence",
        min=0.0,
        max=1.0,
        help="supersede: your confidence in the corrected belief, 0 to 1. The new "
        "belief is attributed to curation.operator_identity as HUMAN_REVIEW.",
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        help="supersede: text to deposit as the corrected belief's source (default: "
        "the --reason text).",
    ),
    corpus_entry: str | None = typer.Option(
        None,
        "--corpus-entry",
        help="supersede: cite an existing corpus entry as the source instead.",
    ),
    action: str | None = typer.Option(
        None,
        "--action",
        help="resolve: PREFER_A, PREFER_B, BOTH_VALID, DISCARD, or DEFER. The listing "
        "names the actions this conflict offers; DEFER records a note and leaves it open.",
    ),
    note: str | None = typer.Option(None, "--note", help="resolve: a note recorded on the review."),
    members: list[str] | None = typer.Option(
        None,
        "--members",
        help="merge / split on a duplicate group, or affirm / retire / supersede / retract "
        "on an unexamined_reliance card: the members to rule on, as ids or id prefixes "
        "from the listing, comma-separated or repeated. `all` names every member of a "
        "duplicate group of ten or fewer; an unexamined_reliance card has no such default. "
        "merge-subjects / link-subject on a stranded_region card: the one candidate id "
        "from the listing.",
    ),
    keep: str | None = typer.Option(
        None,
        "--keep",
        help="merge on a duplicate group: the member the others are linked to. Defaults "
        "to the elected survivor among those named.",
    ),
    replacement: str | None = typer.Option(
        None,
        "--replacement",
        help="restore on a demotion card: your ruling on the replacing claim. `wrong` "
        "retracts it; `holds` keeps both claims active. Required, with no default.",
    ),
    preview: bool = typer.Option(
        False,
        "--preview",
        help="retire on an unexamined_reliance card: list the members it would retract "
        "and the grounds for each, and write nothing.",
    ),
) -> None:
    """Apply a gesture to a card from the curation queue.

    Copy KEY from the `key:` line of the card in `particles curate`, which also
    says what each gesture offered on that card would do.
    \b
    Examples:
      particles curate apply affirm KEY
      particles curate apply snooze KEY --days 30
      particles curate apply retract KEY --reason "Superseded upstream"
      particles curate apply assign-subject KEY --subject pre-commit
      particles curate apply accept-subject KEY
      particles curate apply supersede KEY --content "The window is 30 days."
          --reason "Changed in 1.140" --confidence 0.85
      particles curate apply resolve KEY --action BOTH_VALID --note "Different runs"
      particles curate apply merge KEY --members all
      particles curate apply split KEY --members 1a2b3c4d,5e6f7a8b
      particles curate apply restore KEY --replacement wrong
      particles curate apply retire KEY --members 1a2b3c4d,5e6f7a8b --preview
      particles curate apply retire KEY --members 1a2b3c4d,5e6f7a8b
          --reason "One session's narration"
      particles curate apply link-subject KEY --members mention:BELIEF:SUBJECT
    """
    # No engine route applies a gesture yet: refuse rather than write a local
    # store while the daily loop runs on the engine.
    refuse_remote_sync("curate apply")
    subject_list = [v for v in (subjects or []) if v.strip()]
    revision: BeliefRevision | None = None
    if gesture.lower() == "supersede":
        missing = [
            flag
            for flag, value in (
                ("--content", content),
                ("--reason", reason),
                ("--confidence", confidence),
            )
            if value is None or (isinstance(value, str) and not value.strip())
        ]
        if missing:
            _fail(f"supersede requires {', '.join(missing)}.")
        if source is not None and corpus_entry is not None:
            _fail("Pass --source or --corpus-entry, not both.")
        assert content is not None and confidence is not None  # narrowed above
        revision = BeliefRevision(
            content=content,
            confidence=confidence,
            subjects=subject_list,
            source_excerpt=source,
            corpus_entry_id=corpus_entry,
        )
    else:
        stray = [
            flag
            for flag, value in (
                ("--content", content),
                ("--confidence", confidence),
                ("--source", source),
                ("--corpus-entry", corpus_entry),
            )
            if value is not None
        ]
        if stray:
            _fail(f"{', '.join(stray)} applies only to the supersede gesture.")
        if len(subject_list) > 1:
            _fail(f"{gesture} takes one --subject.")
        if subject_list and gesture.lower() == "accept-subject":
            _fail("accept-subject takes no --subject: it links what the listing suggests.")
    if gesture.lower() not in ("resolve", "comment"):
        stray = [flag for flag, value in (("--action", action), ("--note", note)) if value]
        if stray:
            _fail(f"{', '.join(stray)} applies only to the resolve gesture.")
    member_list = [v.strip() for raw in members or [] for v in raw.split(",") if v.strip()]
    unexamined = card_key.strip("'").startswith(f"{CardKind.UNEXAMINED_RELIANCE.value}:")
    if member_list and not (
        gesture.lower() in ("merge", "split")
        or (unexamined and gesture.lower() in UNEXAMINED_MEMBER_GESTURES)
        or gesture.lower() in STITCH_CANDIDATE_GESTURES
    ):
        _fail(
            "--members applies only to merge and split on a duplicate group, to "
            "affirm, retire, supersede and retract on an unexamined_reliance card, and "
            "to merge-subjects and link-subject on a stranded_region card."
        )
    if keep and gesture.lower() != "merge":
        _fail("--keep applies only to merge on a duplicate group.")
    if preview and not (unexamined and gesture.lower() == "retire"):
        _fail("--preview applies only to retire on an unexamined_reliance card.")
    if keep and gesture.lower() != "merge":
        _fail("--keep applies only to merge.")
    if replacement is not None and gesture.lower() != "restore":
        _fail("--replacement applies only to the restore gesture.")
    run(
        _apply(
            gesture=gesture,
            card_key=card_key,
            reason=reason,
            days=days,
            subject=subject_list[0] if subject_list and revision is None else None,
            revision=revision,
            action=action,
            note=note,
            members=member_list or None,
            keep=keep,
            replacement=replacement,
            preview=preview,
        )
    )


@curate_app.command("stitch-undo")
def curate_stitch_undo_cmd(
    event_id: str = typer.Argument(
        ..., help="The event id a stitch card's merge-subjects or link-subject printed."
    ),
) -> None:
    """Reverse one merge or link taken on a stitch card.

    A merge is reversed by recreating the stranded subject and moving its
    beliefs back; a link is removed again. Refused when the event is not a
    stitch card's, was already undone, or the store has moved past it.
    """
    from particles.operations.curation.stitch import undo_stitch

    refuse_remote_sync("curate stitch-undo")

    async def _undo() -> str:
        async with session_scope(write=True) as session:
            line = await undo_stitch(session, event_id, store="default", actor="curate")
            await session.commit()
            return line

    try:
        terminal_echo(run(_undo()))
    except ValueError as exc:
        _fail(str(exc))


def _fail(message: str) -> NoReturn:
    terminal_echo(f"✗ {message}", err=True)
    raise typer.Exit(1)


def _parse_since(value: str | None) -> datetime | None:
    """``--since`` as an aware UTC instant: a date is its midnight, a naive stamp is UTC."""
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise typer.BadParameter(
            f"Could not read {value!r}; use YYYY-MM-DD or an ISO timestamp.", param_hint="--since"
        ) from exc
    parsed = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    if parsed > datetime.now(UTC):
        raise typer.BadParameter("--since is in the future.", param_hint="--since")
    return parsed


async def _show_precision(*, since: datetime | None, kind: CardKind | None, format_: str) -> None:
    """Queue precision over the window: read-only, nothing stored."""
    from particles.operations.curation import curation_precision, render_precision_lines

    ensure_local("curate --precision")
    async with session_scope() as session:
        report = await curation_precision(session, since=since)

    if report is None:
        if format_ == "json":
            terminal_echo("null")
        else:
            terminal_echo(
                "No curation precision to report: the store has no stored collection and "
                "no recorded gesture. Work the queue with `particles curate`, or build a "
                "collection with `particles curate --refresh`."
            )
        return
    if kind is not None:
        # Narrow the table and the totals to the one kind, so the summary line
        # and the row agree.
        rows = [r for r in report.kinds if r.kind == kind.value]
        totals = {
            f: sum(getattr(r, f) for r in rows)
            for f in ("offered", "acted", "dismissed", "snoozed", "open", "dormant", "expired")
        }
        decided = totals["acted"] + totals["dismissed"]
        report = report.model_copy(
            update={
                "kinds": rows,
                "precision": (totals["acted"] / decided) if decided else None,
                **totals,
            }
        )
    if format_ == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))
        return
    for line in render_precision_lines(report):
        terminal_echo(line)


async def _show(
    *,
    limit: int | None,
    kind: CardKind | None,
    semantic: bool,
    refresh: bool = False,
    no_snapshot: bool = False,
    dormant: bool = False,
    session_bound: bool = False,
) -> None:
    backend = get_backend()
    report = await backend.quality()
    if refresh:
        terminal_echo(
            "Rebuilding the curation collection (running every finder)…"
            if semantic
            else "Rebuilding the curation collection (structural finders; "
            "contradiction cards carry forward)…"
        )
        await backend.curation_rebuild(semantic=semantic)
    if session_bound:
        result = await backend.curation_queue(
            limit=limit,
            kind=kind,
            semantic=semantic,
            no_snapshot=no_snapshot,
            session_bound=True,
        )
    else:
        result = await backend.curation_queue(
            limit=limit, kind=kind, semantic=semantic, no_snapshot=no_snapshot, dormant=dormant
        )
    related = await _load_related(backend, result.cards)

    terminal_echo(
        f"Store: {report.active_particles:,} active · "
        f"{report.inconsistency_particles:,} inconsistency · "
        f"{report.snapshots_failed:,} failed snapshots · "
        f"{report.subjects_without_particles:,} subjects w/o particles"
    )
    terminal_echo(_freshness_line(result, bypassed=no_snapshot))
    episode_line = _episode_line(result.episode_shadow)
    if episode_line:
        terminal_echo(episode_line)
    for line in _subjectless_episode_lines(result.episode_shadow):
        terminal_echo(line)
    for line in withheld_lines(result.withheld):
        terminal_echo(line)
    crossed = cross_subject_line(result.cross_subject)
    if crossed:
        terminal_echo(crossed)
    terminal_echo("")

    if session_bound:
        _render_session_bound(result, related)
        return

    reach = result.reach
    not_applied = reach_not_applied_line(reach)
    cards = result.cards
    if dormant and not reach.applied:
        terminal_echo(not_applied or "No card is dormant: the reach rule is off.")
        return
    if not cards:
        if reach.applied and dormant:
            terminal_echo("No dormant cards: every open card is awake.")
        elif reach.applied and reach.dormant:
            terminal_echo(f"No awake cards. {reach_dormant_line(reach)}")
        else:
            terminal_echo("Curation queue empty — nothing flagged. ✨")
        for line in on_request_lines(result.on_request):
            terminal_echo(line)
        for line in session_bound_lines(result.session_bound):
            terminal_echo(line)
        return

    snooze_days = get_config().curation.snooze_days
    for line in queue_heading_lines(len(cards), result.open_count, reach, dormant=dormant):
        terminal_echo(line)
    if not_applied:
        terminal_echo(not_applied)
    for line in on_request_lines(result.on_request):
        terminal_echo(line)
    for line in session_bound_lines(result.session_bound):
        terminal_echo(line)
    terminal_echo("")
    for i, c in enumerate(cards, 1):
        for line in _render_card(i, c, related, snooze_days=snooze_days):
            terminal_echo(line)
        terminal_echo("")
    # The awake count is taken before the status walk drops a card whose belief
    # was retired, so a listing shorter than the limit asked for is also the end.
    spent = len(cards) >= reach.awake or (limit is not None and len(cards) < limit)
    if reach.applied and not dormant and spent and reach.dormant:
        # the awake cards have run out, so the session ends here.
        terminal_echo(f"No more awake cards. {reach_dormant_line(reach)}")
    terminal_echo("Resolve a card with:  particles curate apply GESTURE KEY")
    terminal_echo("Inspect a belief with:  particles particle show ID")


def _render_session_bound(result: CurationQueueResult, related: _Related) -> None:
    """The claims no subject card asks about, one per card, by key."""
    if not result.cards:
        if result.session_bound:
            terminal_echo(
                "Every claim this collection left out has since been given a subject or retired."
            )
        else:
            terminal_echo(
                "No claim is left out of the subject cards. A claim is left out only under a "
                "stamp listed in curation.episode.subject_admitted."
            )
        return
    terminal_echo(
        f"Claims that report only their session's moment: {len(result.cards):,} of "
        f"{result.open_count:,}, newest first. No card asks for their subject."
    )
    terminal_echo("")
    snooze_days = get_config().curation.snooze_days
    for i, c in enumerate(result.cards, 1):
        for line in _render_card(i, c, related, snooze_days=snooze_days):
            terminal_echo(line)
        terminal_echo("")
    terminal_echo("Give one a subject with:  particles curate apply assign-subject KEY --subject S")


def _cards(count: int) -> str:
    return f"{count:,} {'card' if count == 1 else 'cards'}"


def reach_dormant_line(reach: QueueReach) -> str:
    """How many cards are dormant, the window, and the flag that lists them."""
    verb = "remains" if reach.dormant == 1 else "remain"
    days = f"{reach.window_days:,} {'day' if reach.window_days == 1 else 'days'}"
    return (
        f"{_cards(reach.dormant)} {verb} dormant: no session was shown, served or used "
        f"their beliefs in the last {days}. List them with `particles curate --dormant`."
    )


def reach_not_applied_line(reach: QueueReach) -> str | None:
    """Why the reach rule did not run on this queue, when it is set but could not."""
    days = f"{reach.window_days:,} {'day' if reach.window_days == 1 else 'days'}"
    if reach.reason == "no_evidence":
        return (
            "Reach rule not applied: the store recorded no session exposure and no "
            f"use in the last {days}, so every open card is offered."
        )
    if reach.reason == "collection_predates_reach":
        return (
            "Reach rule not applied: the stored collection was built before the rule. "
            "`particles curate --refresh` rebuilds it; until then every open card is offered."
        )
    return None


def queue_heading_lines(
    shown: int, open_count: int, reach: QueueReach, *, dormant: bool = False
) -> list[str]:
    """The queue's heading: the open count keeps its meaning beside the awake one."""
    if not reach.applied:
        return [f"Curation queue: {shown} of {open_count:,} open cards, highest leverage first."]
    if dormant:
        return [
            f"Dormant cards: {shown:,} of {reach.dormant:,} ({open_count:,} open, "
            f"{reach.awake:,} awake), highest leverage first.",
            "Each stays open and takes the same gestures. It is offered in the queue "
            "again once a session reaches one of its beliefs.",
        ]
    lines = [
        f"Curation queue: {reach.awake:,} awake of {open_count:,} open cards. "
        f"Showing {shown:,}, highest leverage first."
    ]
    if reach.dormant:
        lines.append(reach_dormant_line(reach))
    return lines


def others_line(count: int) -> str:
    """The fold over a source card's beliefs with no suggestion."""
    return f"{count:,} {'other' if count == 1 else 'others'} with no subject"


def on_request_lines(on_request: dict[str, int]) -> list[str]:
    """One line per reason the queue lists a card only on request, with the flag that lists it.

    The two subjectless kinds share one line: a card of either
    is left out for the same reason, that no belief on it has a suggestion.
    """
    lines: list[str] = []
    subjectless = sum(
        max(on_request.get(k.value, 0), 0) for k in sorted(ON_REQUEST_WITHOUT_SUGGESTION)
    )
    for value, n in sorted(on_request.items()):
        if n <= 0 or value in {k.value for k in ON_REQUEST_WITHOUT_SUGGESTION}:
            continue
        try:
            title = KIND_TITLES[CardKind(value)][0]
        except (ValueError, KeyError):
            # A kind a newer engine names and this client does not know.
            title = value.replace("_", " ")
        verb = "is" if n == 1 else "are"
        lines.append(
            f"{n:,} “{title}” {'card' if n == 1 else 'cards'} {verb} listed only on "
            "request: the engine has already acted, and a ruling records whether it "
            f"was right. List them with `particles curate --kind {value}`."
        )
    if subjectless:
        verb = "is" if subjectless == 1 else "are"
        lines.append(
            f"{subjectless:,} {'card' if subjectless == 1 else 'cards'} of claims with no "
            f"subject and no suggestion {verb} listed only on request. List them with "
            "`particles curate --kind subjectless_source` or `--kind no_subject`."
        )
    return lines


def withheld_lines(withheld: dict[str, int | None]) -> list[str]:
    """One line per withholding rung that withheld a pair or was switched off."""
    lines: list[str] = []
    for stamp, n in sorted(withheld.items()):
        if n is None:
            lines.append(f"{stamp} off: every duplicate candidate pair is on the queue")
        elif n:
            reason = WITHHELD_REASONS.get(stamp.partition("@")[0], "a rung ruled them different")
            noun = "pair" if n == 1 else "pairs"
            lines.append(f"{n:,} duplicate candidate {noun} withheld: {reason} ({stamp})")
    return lines


def cross_subject_line(counts: dict[str, int]) -> str | None:
    """The duplicate groups whose claims were filed under different subjects."""
    groups = counts.get("groups", 0)
    if not groups:
        return None
    pairs = counts.get("pairs", 0)
    return (
        f"{groups:,} duplicate group{'s' if groups != 1 else ''} join claims filed under "
        f"different subjects ({pairs:,} pair{'s' if pairs != 1 else ''})"
    )


async def _show_card(key: str) -> None:
    backend = get_backend()
    card = await backend.curation_card(key)
    related = await _load_related(backend, [card]) if card is not None else _Related()
    if card is None:
        _fail(f"No open card with key {key!r}.")
    snooze_days = get_config().curation.snooze_days
    for line in _render_card(1, card, related, snooze_days=snooze_days):
        terminal_echo(line)


_WIDTH = 88
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _wrap(text: str, indent: str, first: str | None = None) -> list[str]:
    """Wrap ``text`` to the listing width, ``first`` prefixing the opening line."""
    return textwrap.wrap(
        " ".join(text.split()),
        width=_WIDTH,
        initial_indent=first if first is not None else indent,
        subsequent_indent=indent,
    ) or [first or indent]


_INDENT = "      "


def _quote(tag: str, content: str) -> list[str]:
    """A belief's text, quoted and wrapped under a short ``tag`` (A, B, vs)."""
    return _wrap(f"“{content}”", _INDENT, first=f"   {tag.ljust(2)} ")


def _brief_meta(brief: ParticleBrief) -> str:
    meta = f"id {brief.particle_id[:8]} · confidence {brief.effective_confidence:.2f}"
    if brief.subject_labels:
        meta += " · subjects: " + ", ".join(brief.subject_labels)
    if brief.observer_scope is not None:
        meta += " · in view: " + _scope_text(brief.observer_scope)
    if brief.exposure_sessions is not None:
        # how many sessions were shown it, and when last.
        meta += f" · shown to {brief.exposure_sessions} sessions"
        if brief.last_exposed_at is not None:
            meta += f", last {brief.last_exposed_at.date().isoformat()}"
    return meta


def _scope_text(scope: ObserverScopeBrief) -> str:
    """Which projects see a belief, as one short phrase."""
    if scope.widened or scope.kind is ObserverScopeKind.GLOBAL:
        text = "every project"
        if scope.widened and scope.kind is not ObserverScopeKind.GLOBAL:
            text += " (widened)"
        return text
    if scope.kind is ObserverScopeKind.PROJECTS:
        return ", ".join(scope.projects)
    return f"no project ({scope.kind.value})"


@dataclass
class _Related:
    """What a card mentions but carries no brief for (see ``_load_related``)."""

    # Content of a belief named only in a card's diagnostic, keyed by its id.
    beliefs: dict[str, str] = field(default_factory=dict)
    # An INCONSISTENCY's two sides in its own A/B order, as (particle id, text).
    sides: dict[str, list[tuple[str | None, str]]] = field(default_factory=dict)


_SIDE_LINE = re.compile(r"^Particle ([AB])[^:]*: (?:(" + _UUID.pattern + r") — )?(.*)$")


async def _load_related(backend: Backend, cards: list[CurationCard]) -> _Related:
    """Load the other half of each disagreement the listing shows.

    A contradiction or retraction-cascade finding names its other belief only
    in the diagnostic text, and a contested card's opposing claim lives in its
    INCONSISTENCY particle. Without them a curator sees one side of the
    disagreement. An INCONSISTENCY's sides are kept in its A/B order, because
    that is the order `particles review --action PREFER_A|PREFER_B` refers to.
    """
    out = _Related()
    for c in cards:
        for pid in _UUID.findall(c.diagnostic):
            if pid in c.particle_ids or pid in out.beliefs:
                continue
            p = await backend.particle_show(pid)
            if p is not None:
                out.beliefs[pid] = p.content
        if c.inconsistency_id is None or c.inconsistency_id in out.sides:
            continue
        inc = await backend.particle_show(c.inconsistency_id)
        if inc is None:
            continue
        # The INCONSISTENCY's first two PARTICLE refs are A then B; its content
        # repeats them (truncated) as a fallback when a side is gone.
        ref_ids = [
            r.corpus_entry_id for r in inc.provenance if r.type is ProvenanceRefType.PARTICLE
        ][:2]
        text = {
            m.group(1): m.group(3)
            for line in inc.content.splitlines()
            if (m := _SIDE_LINE.match(line))
        }
        sides: list[tuple[str | None, str]] = []
        for n, label in enumerate("AB"):
            ref_id = ref_ids[n] if n < len(ref_ids) else None
            side = await backend.particle_show(ref_id) if ref_id else None
            if side is not None:
                sides.append((side.id, side.content))
            elif label in text:
                sides.append((ref_id, text[label]))
        out.sides[c.inconsistency_id] = sides
    return out


def _conflict_briefs(card: CurationCard) -> list[ParticleBrief]:
    """Every member brief a conflict card shows in its sides block."""
    c = card.conflict
    if card.kind is not CardKind.INCONSISTENCY or c is None:
        return []
    return [b for b in (c.a, c.b, *c.further_a, *c.further_b) if b is not None]


def _conflict_lines(conflict: ConflictBrief) -> list[str]:
    """Claim A and claim B (plus any further census members), in review's order."""
    lines: list[str] = []
    for label, head, more in (
        ("A", conflict.a, conflict.further_a),
        ("B", conflict.b, conflict.further_b),
    ):
        members = [b for b in (head, *more) if b is not None]
        if not members:
            lines += _quote(label, "(no longer in the store)")
        for brief in members:
            lines += _quote(label, brief.content)
            lines.append(_INDENT + _brief_meta(brief))
    return lines


def _render_card(
    index: int, card: CurationCard, related: _Related, *, snooze_days: int
) -> list[str]:
    """The listing block for one card: the question, the evidence, the choices."""
    # The card's own title and question: a retired-value record's card words
    # them for the retirement it asks about.
    title, question = card.title, card.question
    lines = [f"{index}. {title}  [{card.kind.value}, leverage {card.leverage:.2f}]"]
    if question:
        lines += _wrap(question, "   ")
    # A conflict card draws its sides below, so it states only what the
    # diagnostic adds to their quotes.
    conflict = card.conflict if card.kind is CardKind.INCONSISTENCY else None
    note = card.conflict_note if conflict is not None else None
    if note is None:
        lines += _wrap(card.diagnostic, "   ")
    elif note:
        lines += _wrap(note, "   ")

    if conflict is not None:
        # the card is the record; its sides are the evidence.
        lines += _conflict_lines(conflict)
        sides: list[tuple[str | None, str]] = []
    else:
        sides = related.sides.get(card.inconsistency_id or "", [])
    side_ids = {pid for pid, _ in sides} | {b.particle_id for b in _conflict_briefs(card)}
    briefs = {b.particle_id: b for b in card.particles}
    shown = [b for b in card.particles if b.particle_id not in side_ids]
    # A pair reads as A / B; a batch card's beliefs are a list, one bullet each.
    group = card.kind is CardKind.DUPLICATE_GROUP
    batch = group or card.kind is CardKind.SUBJECTLESS_SOURCE
    labels = "AB" if len(shown) == 2 and not batch else "•" * len(shown)
    linked_with = {pid: s for s in card.linked_sets or [] for pid in s}
    for tag, brief in zip(labels, shown, strict=False):
        lines += _quote(tag, brief.content)
        meta = _brief_meta(brief)
        if group and brief.particle_id == card.survivor_id:
            meta += " · survivor"
        if group and brief.particle_id in linked_with:
            others = [p[:8] for p in linked_with[brief.particle_id] if p != brief.particle_id]
            meta += " · linked with " + ", ".join(others)
        lines.append(_INDENT + meta)
        for suggestion in brief.suggested_subjects:
            # what accept-subject would link, before it is applied.
            lines += _wrap(suggested_line(suggestion), _INDENT)
        if card.kind is CardKind.SUBJECTLESS_SOURCE:
            # each belief can still be fixed on its own key.
            own = f"{CardKind.NO_SUBJECT.value}:{brief.particle_id}"
            lines.append(f"{_INDENT}key: {shlex.quote(own)}")
    unshown = len(card.particle_ids) - len(card.particles)
    suggested = card.suggested_ids() if card.kind is CardKind.SUBJECTLESS_SOURCE else []
    if suggested and card.particles and unshown > 0:
        # the listing shows the suggested beliefs; the others
        # open with the card.
        opener = f"particles curate --card {shlex.quote(card.key)}"
        more = len(suggested) - sum(1 for b in card.particles if b.particle_id in set(suggested))
        if more > 0:
            lines.append(f"   … and {more} more with a suggested subject: {opener}")
        unsuggested = len(card.unsuggested_ids())
        if unsuggested > 0:
            lines.append(f"   {others_line(unsuggested)}: {opener}")
    elif batch and card.particles and unshown > 0:
        lines.append(f"   … and {unshown} more: particles curate --card {shlex.quote(card.key)}")
    for classes in card.prior_rulings or []:
        # a cut a later claim has bridged; no merge may cross it.
        cut = " | ".join(", ".join(pid[:8] for pid in c) for c in classes)
        lines += _wrap(f"Ruled earlier as different claims: {cut}", "   ")

    if card.verdict is not None:
        judge = f"LLM judge: {card.verdict.verdict.value}"
        if card.verdict.rationale:
            judge += f". {card.verdict.rationale}"
        lines += _wrap(judge, "   ")
    if card.scope_note:
        lines += _wrap(card.scope_note, "   ")
    if card.region is not None:
        # each candidate names the id the gesture takes.
        for c in card.region.candidates:
            lines.append(f"{_INDENT}candidate: {c.id}")
    if card.stake_note:
        # what this claim alone holds on, and the card that offers a link.
        lines += _wrap(f"{card.stake_note} Stitch card: {card.stake_card}", "   ")
    if card.demotion is not None:
        # The retirement's own record: both ids, the event, the dates compared.
        for note in card.demotion.notes:
            lines += _wrap(note, "   ")

    for pid in dict.fromkeys(_UUID.findall(card.diagnostic)):
        if pid in related.beliefs and pid not in card.particle_ids:
            lines += _quote("vs", related.beliefs[pid])
            lines.append(f"{_INDENT}id {pid[:8]}")
    if sides:
        lines.append(f"   INCONSISTENCY {(card.inconsistency_id or '')[:8]} records two sides:")
        for label, (pid, text) in zip("AB", sides, strict=False):
            lines += _quote(label, text)
            if pid in briefs:
                lines.append(f"{_INDENT}{_brief_meta(briefs[pid])} (this card's belief)")
            elif pid is not None:
                lines.append(f"{_INDENT}id {pid[:8]}")

    if card.corpus_url:
        lines.append(f"   URL: {card.corpus_url}")

    lines.append("   Gestures:")
    width = max((len(g) for g in card.suggested_gestures), default=0)
    for g in card.suggested_gestures:
        text = describe_gesture(card, g, snooze_days=snooze_days)
        pad = " " * (7 + width)
        lines += _wrap(text, pad, first=f"     {g.ljust(width)}  ")
    # Shell-quoted: a pair key joins its ids with `|` and an uncited-URL key
    # carries `&` / `?`, so the raw key breaks when pasted into `curate apply`.
    lines.append(f"   key: {shlex.quote(card.key)}")
    return lines


async def _apply(
    *,
    gesture: str,
    card_key: str,
    reason: str | None,
    days: int | None,
    subject: str | None = None,
    revision: BeliefRevision | None = None,
    action: str | None = None,
    note: str | None = None,
    members: list[str] | None = None,
    keep: str | None = None,
    replacement: str | None = None,
    preview: bool = False,
) -> None:
    from particles.operations.curation import apply_gesture

    # The listing prints the key shell-quoted; pasted inside a second pair of
    # quotes, those single quotes arrive literally. No key starts with one.
    if len(card_key) >= 2 and card_key[0] == card_key[-1] == "'":
        card_key = card_key[1:-1]
    try:
        card = CurationCard.from_key(card_key)
    except ValueError as exc:
        terminal_echo(f"✗ {exc}", err=True)
        raise typer.Exit(1) from exc

    if preview:
        await _retire_preview(card_key, members)
        return

    async with session_scope() as session:
        try:
            message = await apply_gesture(
                session,
                card,
                gesture,
                reason=reason,
                days=days,
                subject=subject,
                revision=revision,
                action=action,
                note=note,
                members=members,
                keep=keep,
                replacement=replacement,
            )
        except ValueError as exc:
            terminal_echo(f"✗ {exc}", err=True)
            raise typer.Exit(1) from exc
        # A gesture that committed its own writes under the writer lock
        # (supersede, assign-subject, accept-subject) leaves nothing to commit here.
        if session.in_transaction():
            await session.commit()
    terminal_echo(f"✓ {message}")


async def _retire_preview(card_key: str, members: list[str] | None) -> None:
    """Print what ``retire`` would retract on an unexamined card, writing nothing."""
    async with session_scope() as session:
        try:
            served = await served_unexamined(session, card_key)
            lines = await retire_preview(session, served, members)
        except ValueError as exc:
            terminal_echo(f"✗ {exc}", err=True)
            raise typer.Exit(1) from exc
    terminal_echo(f"retire would retract {len(lines)} belief(s) on {card_key}:")
    for line in lines:
        terminal_echo(f"  {line.particle_id[:8]}  {line.content}")
        terminal_echo(f"            {line.grounds}")
    terminal_echo("Nothing was written. Run it again without --preview, with --reason, to retire.")
