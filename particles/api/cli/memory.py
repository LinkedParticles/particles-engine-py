# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""memory group — agent-memory maintenance verbs.

``rebuild-utility`` re-derives every utility channel from its own system of
record — the mined evidence from the harvested transcripts, the explicit
credits from the ``BELIEF_MARKED_USEFUL`` event log. The backfill that credits
history when the feature is turned on or the matchers change.

``useful`` is the explicit operator gesture: the second utility
channel, for the belief class action mining cannot reach at all. A prohibition
("never prepend ``export PATH``") or a design stance is complied with by *not*
acting, and the miner reads tool-call lines — so those beliefs are unobservable
by construction and stay out of the projection head no matter how the matchers
are tuned. Marking one useful credits it directly. Operator-only: there is
deliberately no MCP tool.

``consolidate`` is the dream cycle: the scheduled verb that runs
the cross-session maintenance passes in order — extract catch-up, reconcile,
capped+scoped census, curation-queue refresh, utility mining, projection
re-render — records each run as a ``CONSOLIDATION_RUN`` operator event, and
degrades to a disclosed structural-only pass without an LLM. Cadence comes
from launchd/cron (`--if-due` makes over-scheduling harmless); the CLI stays
thin over ``operations.consolidation.run_consolidation``.

``sweep-rank-lift`` is the calibration harness: a read-only sweep of
the usefulness rank-lift ``λ`` reporting where each operator-named target belief
lands, how many head slots hold distinct content, and the resulting admissible
band per rendered surface. Auto-fitting ``λ`` was declined on measured
grounds, so the harness ships instead of a fit — the operator supplies the one
input a fit cannot manufacture.

``serve`` runs the reference memory-server compatibility façade over stdio—
the drop-in swap for ``@modelcontextprotocol/server-memory``,
backed by the store — and ``tools`` dumps its surface for the parity golden.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from particles.api.cli import app, prepare_stdio_server_store, run
from particles.api.cli._output import (
    DEBUG_OPTION,
    PROGRESS_OPTION,
    QUIET_OPTION,
    VERBOSE_OPTION,
    configure_output,
    current_output,
)
from particles.api.cli._progress import (
    confirm,
    format_elapsed,
    heartbeat_paused,
    progress_line,
    set_heartbeat_status,
)
from particles.api.cli._remote import refuse_remote_sync
from particles.api.cli._terminal import terminal_echo
from particles.core.progress import ProgressEvent
from particles.core.schema import ObserverScopeNote
from particles.db import DEFAULT_STORE, session_scope, write_transaction
from particles.operations.utility_feedback import CLI_ACTOR
from particles.operations.utility_sweep import (
    DEFAULT_DISTINCT_RATIO,
    DEFAULT_GRID_MAX,
    DEFAULT_GRID_STEPS,
    DEFAULT_MAX_OWNER_SHARE,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from particles.operations.consolidation import PassEnded, ProjectionRunner
    from particles.operations.utility_sweep import PressSimulation

memory_app = typer.Typer(help="Agent-memory maintenance.", no_args_is_help=True)
app.add_typer(memory_app, name="memory")

_FORMATS = ("markdown", "json")
_SCOPES = ("delta", "store")


@memory_app.command("rebuild-utility")
def rebuild_utility_cmd(
    store: str = typer.Option(
        DEFAULT_STORE, "--store", help="Store handle to rebuild utility evidence for."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the cost confirmation and start the re-mine."
    ),
    batch: bool = typer.Option(
        True,
        "--batch/--no-batch",
        help="Send the judge calls as one half-price batch (the default), or one at a time.",
    ),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Re-mine harvested session transcripts into fresh utility evidence.

    A belief is credited only when the session was shown it and an LLM judge
    rules that the session's actions applied it. A literal token match only
    nominates a candidate for the judge. The command plans every session
    first and prints the judge calls and their list-price cost before it
    clears anything. With `utility.mining.behavioural_matching` off the judge
    never runs, so a literal-only rebuild now records no mined events. The
    explicit channel (`memory useful`) is rebuilt from its event log either way.
    """
    refuse_remote_sync("memory rebuild-utility")
    configure_output(verbose, debug, quiet, progress)
    run(_rebuild_utility(store, yes=yes, batch=batch))


async def _rebuild_utility(store: str, *, yes: bool, batch: bool) -> None:
    from particles.config import get_config
    from particles.llm.usage import format_usd
    from particles.operations.utility_mining import plan_store_utility, rebuild_store_utility

    plan = await plan_store_utility(store)
    estimate = plan.estimate()
    if estimate.usd is None:
        cost = "the judge model has no configured price"
    else:
        discount = get_config().llm.batch_discount if batch else 0.0
        cost = f"≈ US{format_usd(estimate.usd)} at list price"
        if batch:
            cost += f", ≈ US{format_usd(estimate.usd * (1.0 - discount))} batched"
    with heartbeat_paused():
        typer.echo(
            f"Re-mining {len(plan.mines)} harvested session(s) for store {store!r}: "
            f"{plan.calls} judge call(s), {cost}. Clears every utility event first."
        )
        if not get_config().utility.mining.behavioural_matching:
            typer.echo(
                "utility.mining.behavioural_matching is off: the judge will not run, so the "
                "mined channel will be rebuilt empty."
            )
    if not yes and not confirm("Proceed?"):
        raise typer.Exit(1)
    result = await rebuild_store_utility(store, plan, latency_tolerant=batch)
    line = (
        f"Rebuilt utility evidence for store {store!r}: "
        f"{result.literal} literal + {result.behavioural} behavioural events "
        f"from {result.literal_nominated} literal nomination(s) "
        f"({result.behavioural_calls} judge call(s))."
    )
    if result.skipped_missing_blob:
        noun = "entry" if result.skipped_missing_blob == 1 else "entries"
        line += (
            f" Skipped {result.skipped_missing_blob} harvested {noun} with a missing"
            " corpus blob — those sessions contributed no evidence."
        )
    if result.explicit:
        noun = "credit" if result.explicit == 1 else "credits"
        line += f" Re-derived {result.explicit} explicit operator {noun} from the event log."
    typer.echo(line)


# ---------------------------------------------------------------------------
# useful — the explicit operator gesture
# ---------------------------------------------------------------------------


@memory_app.command("useful")
def useful_cmd(
    particle_id: str = typer.Argument(
        ...,
        metavar="PARTICLE_ID",
        help=(
            "The belief that earned its place. Full UUID, a unique id prefix, or the "
            "`p-xxxxxxxx` display form the digest and `particle show` print."
        ),
    ),
    reason: str | None = typer.Option(
        None, "--reason", help="Optional note recorded on the operator event."
    ),
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle."),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Mark a belief useful: the explicit utility gesture.

    Use this for the beliefs the transcript miner cannot see: prohibitions
    ("never do X") and design stances, which you comply with by *not* acting and
    which therefore leave no tool-call trace. One press lifts a belief with no
    other use by `utility.explicit_target_lift` in the ranking, whatever the
    rank-lift is set to. It is capped at one credit per belief per
    day, so pressing twice is recorded but not double-counted.

    This lifts the belief in the projection and digest **ranking only**. It never
    touches the stored confidence, never claims the belief is *true*, and can
    only promote. For "still true", the gesture is
    `particles curate apply affirm`.
    """
    refuse_remote_sync("memory useful")
    configure_output(verbose, debug, quiet, progress)
    run(_useful(particle_id, reason=reason, store=store))


async def _useful(particle_id: str, *, reason: str | None, store: str) -> None:
    from particles.operations.utility_feedback import (
        BeliefNotCreditable,
        mark_belief_useful,
    )

    async with session_scope(store) as session:
        resolved = (
            await _resolve_target_ids(
                session,
                [particle_id],
                store=store,
                label="PARTICLE_ID",
                active_only_note=(
                    "Only ACTIVE beliefs are projected, so crediting a retracted or "
                    "superseded one could not surface anything."
                ),
            )
        )[0]
        try:
            # The credit and its event commit under the store's writer lock
            # (security review 2026-10-30-1, Z69).
            async with write_transaction(session, store):
                result = await mark_belief_useful(session, resolved, actor=CLI_ACTOR, reason=reason)
        except BeliefNotCreditable as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(2) from exc

    if result.counted:
        typer.echo(
            f"Marked {result.particle_id} useful. It now carries an explicit operator "
            "credit and will rank higher in the projection and digest."
        )
    else:
        typer.echo(
            f"Already marked {result.particle_id} useful today — recorded the gesture, "
            "but the credit is unchanged (one per belief per day). Mark it again on a "
            "later day to reinforce it further."
        )


# ---------------------------------------------------------------------------
# sweep-rank-lift — the calibration harness
# ---------------------------------------------------------------------------


@memory_app.command("rescope")
def rescope_cmd(
    assign: tuple[str, str] | None = typer.Option(
        None,
        "--assign",
        metavar="ENTRY_ID KEY",
        help="Give one corpus entry a project key, then stop. Refuses a global entry.",
    ),
    default_key: str | None = typer.Option(
        None,
        "--default-key",
        metavar="KEY",
        help=(
            "Give this key to every harvested entry that is still unattributed afterwards. "
            "On a one-project machine this is the one flag you need; `.` means the project "
            "of the current directory."
        ),
    ),
    mark_agent_writes: bool = typer.Option(
        False,
        "--mark-agent-writes",
        help=(
            "Mark each existing keyless agent write `scope:unattributed`, so it reads as "
            "unattributed rather than global, then stop. Each mark is recorded."
        ),
    ),
    identity: list[str] = typer.Option(
        [],
        "--identity",
        metavar="NAME",
        help=(
            "With --mark-agent-writes, also treat this depositor as an agent (repeatable). "
            "The two configured asserter identities are always included."
        ),
    ),
    unmark: str | None = typer.Option(
        None,
        "--unmark",
        metavar="ENTRY_ID",
        help="Reverse one recorded --mark-agent-writes mark, then stop.",
    ),
    withdraw: tuple[str, str] | None = typer.Option(
        None,
        "--withdraw",
        metavar="ENTRY_ID KEY",
        help=(
            "Remove one wrong project key from one entry, then stop. Refuses the entry's "
            "last key unless --leave-unattributed."
        ),
    ),
    leave_unattributed: bool = typer.Option(
        False,
        "--leave-unattributed",
        help=(
            "With --withdraw, allow the last key to go: the entry is left in view for no "
            "project, never global."
        ),
    ),
    mark_reference: bool = typer.Option(
        False,
        "--mark-reference",
        help=(
            "List every global document entry (keyless, not harvested, not a rule file or "
            "vocabulary document) that `scope:reference` would mark, then stop. With "
            "--apply, mark them: each still answers questions from every project, and the "
            "session-start digest and the agent-memory region leave it out. "
            "Each mark is recorded. Run --apply only from a runtime that ships this flag."
        ),
    ),
    except_entries: list[str] = typer.Option(
        [],
        "--except",
        metavar="ENTRY_ID",
        help="With --mark-reference, keep this listed entry global (repeatable).",
    ),
    apply: bool = typer.Option(
        False, "--apply", help="With --mark-reference, write the marks the preview lists."
    ),
    unmark_reference: str | None = typer.Option(
        None,
        "--unmark-reference",
        metavar="ENTRY_ID",
        help="Remove one entry's `scope:reference` mark, so it is global again, then stop.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report what would change; write nothing."
    ),
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle."),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Bring a store's project keys up to date, so a project observer can read it.

    A belief is *in view* for a project when one of its sources was harvested
    there, which is read from the `project:` tag on the source's corpus entry.
    Older versions stamped a per-worktree name, or nothing at all. This verb
    adds the project's real key beside whatever an entry already carries. It
    never removes a tag, and running it twice changes nothing.

    It reports the two things you need to see: harvested entries it could not
    attribute (in view for **no** project until you `--assign` them or pass
    `--default-key`), and entries whose every key names a project that no longer
    exists. `particles init claude-code` runs it for you. Until it has run once,
    `claude_code.observer_scope: project` stays store-wide and says so.

    Agent writes made with no project binding carry the `scope:unattributed`
    marker, so they read as unattributed rather than global. Older
    ones change only when you run `--mark-agent-writes`, which matches entries
    by who deposited them and lists every depositor it did not match;
    `--unmark` reverses one mark. `--default-key` never attributes a marked
    entry, since its project is not known: `--assign` does.

    A wrong key is repaired with `--withdraw ENTRY_ID KEY`, recorded as its
    own event. It never removes an entry's last key unless you also pass
    `--leave-unattributed`, and even then the entry is left in view for no
    project rather than made global. Putting a belief in view everywhere is
    `particles memory widen`.

    Documents you deposited with no project (web pages, articles, files) are
    reference material: they answer questions from every project, and the
    session-start digest and the agent-memory region leave them out and say
    how many. New deposits are marked as they arrive; older ones
    change only when you run `--mark-reference --apply`, after previewing the
    list without `--apply`. `--except ENTRY_ID` keeps one global, and
    `--unmark-reference ENTRY_ID` reverses a mark.
    """
    refuse_remote_sync("memory rescope")
    configure_output(verbose, debug, quiet, progress)
    modes = [
        assign is not None,
        mark_agent_writes,
        unmark is not None,
        withdraw is not None,
        mark_reference,
        unmark_reference is not None,
    ]
    if sum(modes) > 1:
        typer.echo(
            "Error: --assign, --mark-agent-writes, --unmark, --withdraw, --mark-reference and "
            "--unmark-reference are separate steps.",
            err=True,
        )
        raise typer.Exit(2)
    if (except_entries or apply) and not mark_reference:
        typer.echo("Error: --except and --apply apply only with --mark-reference.", err=True)
        raise typer.Exit(2)
    if mark_reference:
        run(_mark_reference(except_entries, apply=apply and not dry_run, store=store))
        return
    if unmark_reference is not None:
        run(_unmark_reference(unmark_reference, store=store))
        return
    if identity and not mark_agent_writes:
        typer.echo("Error: --identity applies only with --mark-agent-writes.", err=True)
        raise typer.Exit(2)
    if leave_unattributed and withdraw is None:
        typer.echo("Error: --leave-unattributed applies only with --withdraw.", err=True)
        raise typer.Exit(2)
    if withdraw is not None:
        run(_withdraw(withdraw, leave_unattributed=leave_unattributed, store=store))
        return
    if mark_agent_writes:
        run(_mark_agent_writes(identity, dry_run=dry_run, store=store))
        return
    if unmark is not None:
        run(_unmark(unmark, store=store))
        return
    run(_rescope(assign=assign, default_key=default_key, dry_run=dry_run, store=store))


async def _mark_agent_writes(extra: list[str], *, dry_run: bool, store: str) -> None:
    from particles.operations.observer_scope import agent_identities, mark_agent_writes

    identities = agent_identities(extra)
    async with session_scope(store, write=not dry_run) as session:
        report = await mark_agent_writes(
            session, identities=identities, dry_run=dry_run, actor=CLI_ACTOR
        )
        if not dry_run:
            await session.commit()
    verb = "would mark" if dry_run else "marked"
    typer.echo(
        f"Agent writes in '{store}': {verb} {len(report.marked)} keyless "
        f"entr{'y' if len(report.marked) == 1 else 'ies'} `scope:unattributed`."
    )
    # Depositor names are stored text: printed through the terminal escape
    # (security review 2026-10-28-2, AA31).
    terminal_echo(f"  Agent identities: {', '.join(identities)}")
    for who, count in sorted(report.conversation_by_depositor.items()):
        matched = "matched" if who in identities else "not matched"
        terminal_echo(f"  {count:5d}  keyless conversation entries by {who} ({matched})")
    if report.unmatched:
        typer.echo("  A depositor you recognise as an agent can be added with `--identity NAME`.")
    if dry_run:
        typer.echo("\nDry run: nothing was written.")


async def _mark_reference(excepted: list[str], *, apply: bool, store: str) -> None:
    from particles.operations.observer_scope import mark_reference

    async with session_scope(store, write=apply) as session:
        try:
            report = await mark_reference(
                session, excepted=excepted, dry_run=not apply, actor=CLI_ACTOR
            )
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(2) from exc
        if apply:
            await session.commit()
    excepted_ids = set(report.excepted)
    typer.echo(
        f"Global document entries in '{store}': {len(report.listed)} listed, "
        f"{len(report.excepted)} kept global, "
        f"{'marked' if apply else 'would mark'} {len(report.marked)} `scope:reference`."
    )
    # A URI is a link a source published: printed through the terminal escape.
    for entry_id, source_type, uri_r in report.listed:
        state = "keep" if entry_id in excepted_ids else ("marked" if apply else "mark")
        terminal_echo(f"  {state:6s}  {entry_id}  {source_type:<16s}  {uri_r or '(no URI)'}")
    if report.skipped_vocabulary:
        typer.echo(
            f"  {report.skipped_vocabulary} vocabulary document(s) skipped: they are the "
            "store's own statements."
        )
    if not apply:
        typer.echo(
            "\nPreview: nothing was written. Re-run with --apply to mark them "
            "(--except ENTRY_ID keeps one global)."
        )


async def _unmark_reference(entry_id: str, *, store: str) -> None:
    from particles.operations.observer_scope import unmark_reference

    async with session_scope(store, write=True) as session:
        try:
            changed = await unmark_reference(
                session, entry_id, actor=CLI_ACTOR, by="unmark-reference"
            )
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(2) from exc
        await session.commit()
    typer.echo(
        f"Entry {entry_id} is global again."
        if changed
        else f"Entry {entry_id} was not marked reference."
    )


async def _withdraw(target: tuple[str, str], *, leave_unattributed: bool, store: str) -> None:
    from particles.operations.observer_scope import withdraw_key

    entry_id, key = target[0], _resolve_key_argument(target[1])
    async with session_scope(store, write=True) as session:
        try:
            changed = await withdraw_key(
                session, entry_id, key, actor=CLI_ACTOR, leave_unattributed=leave_unattributed
            )
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(2) from exc
        await session.commit()
    typer.echo(
        f"Entry {entry_id} no longer carries project key {key}."
        if changed
        else f"Entry {entry_id} did not carry project key {key}."
    )


async def _unmark(entry_id: str, *, store: str) -> None:
    from particles.operations.observer_scope import unmark

    async with session_scope(store, write=True) as session:
        try:
            changed = await unmark(session, entry_id, actor=CLI_ACTOR)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(2) from exc
        await session.commit()
    typer.echo(
        f"Entry {entry_id} is no longer marked unattributed."
        if changed
        else f"Entry {entry_id} was already unmarked."
    )


def _claude_projects_root() -> Path:
    return Path.home() / ".claude" / "projects"


def _resolve_key_argument(key: str) -> str:
    from particles.api.cli._claude_code import claude_project_slug, repository_root

    return claude_project_slug(repository_root(Path.cwd())) if key == "." else key


async def _rescope(
    *, assign: tuple[str, str] | None, default_key: str | None, dry_run: bool, store: str
) -> None:
    from particles.api.cli._claude_code import entry_project_key, is_live_project_key
    from particles.operations.observer_scope import assign_key, rescope

    root = _claude_projects_root()
    if assign is not None:
        entry_id, key = assign[0], _resolve_key_argument(assign[1])
        async with session_scope(store, write=True) as session:
            try:
                changed = await assign_key(session, entry_id, key, actor=CLI_ACTOR)
            except ValueError as exc:
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(2) from exc
            await session.commit()
        typer.echo(
            f"Entry {entry_id} now carries project key {key}."
            if changed
            else f"Entry {entry_id} already carried project key {key}."
        )
        return

    resolved_default = _resolve_key_argument(default_key) if default_key else None
    async with session_scope(store, write=not dry_run) as session:
        report = await rescope(
            session,
            key_for=lambda _entry_id, uri_r, tags: entry_project_key(uri_r, tags, root),
            default_key=resolved_default,
            dry_run=dry_run,
            actor=CLI_ACTOR,
        )
        if not dry_run:
            await session.commit()

    verb = "would add" if dry_run else "added"
    typer.echo(
        f"Rescope of '{store}': examined {report.examined} corpus entries, "
        f"{verb} {len(report.added)} project key(s)."
    )
    for key, count in report.entries_per_key.most_common():
        if is_live_project_key(key, root):
            typer.echo(f"  {count:5d}  {key}")
    orphaned = sorted(
        entry_id
        for entry_id, keys in report.keys_by_entry.items()
        if not any(is_live_project_key(key, root) for key in keys)
    )
    if orphaned:
        typer.echo(
            f"\n{len(orphaned)} entr{'y' if len(orphaned) == 1 else 'ies'} carry only keys of "
            "projects that no longer exist, so no session will see their beliefs:"
        )
        for entry_id in orphaned[:10]:
            typer.echo(f"  {entry_id}  ({', '.join(sorted(report.keys_by_entry[entry_id]))})")
        typer.echo("  Give one a live key with `particles memory rescope --assign ENTRY_ID KEY`.")
    if report.unattributed:
        typer.echo(
            f"\n{len(report.unattributed)} harvested entr"
            f"{'y is' if len(report.unattributed) == 1 else 'ies are'} unattributed — in view "
            "store-wide and for no project:"
        )
        for entry_id in report.unattributed[:10]:
            typer.echo(f"  {entry_id}")
        typer.echo(
            "  `--assign ENTRY_ID KEY` attributes one; `--default-key KEY` (or `.`) "
            "attributes them all."
        )
    if report.marked:
        typer.echo(
            f"\n{len(report.marked)} agent write{' is' if len(report.marked) == 1 else 's are'} "
            "marked unattributed, so no project sees them; `--assign ENTRY_ID KEY` "
            "or `particles memory widen --entry` places one."
        )
    if dry_run:
        typer.echo("\nDry run: nothing was written.")


@memory_app.command("widen")
def widen_cmd(
    target_id: str = typer.Argument(
        ...,
        metavar="ID",
        help=(
            "The belief (full UUID, unique prefix, or `p-xxxxxxxx`); "
            "with --entry, a corpus entry id."
        ),
    ),
    entry: bool = typer.Option(
        False, "--entry", help="ID is a corpus entry: widen every belief sourced from it."
    ),
    revoke: bool = typer.Option(False, "--revoke", help="Take a widening back."),
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle."),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Put a belief in view for every project.

    "This rule I learned in one project is how I work everywhere" is your
    judgement, so it is yours to record. The belief and its sources are not
    touched: the widening is a standing statement the read lens consults, and
    `--revoke` withdraws it. There is deliberately no agent-facing way to do
    this: an agent that could widen its own belief could put it in front of
    every future session.
    """
    refuse_remote_sync("memory widen")
    configure_output(verbose, debug, quiet, progress)
    run(_widen(target_id, entry=entry, revoke=revoke, store=store))


async def _widen(target_id: str, *, entry: bool, revoke: bool, store: str) -> None:
    from particles.operations.observer_scope import widen
    from particles.store.observer_scope_store import ScopeTarget

    async with session_scope(store, write=True) as session:
        if entry:
            kind, resolved = ScopeTarget.CORPUS_ENTRY, target_id
        else:
            kind = ScopeTarget.PARTICLE
            resolved = (
                await _resolve_target_ids(
                    session,
                    [target_id],
                    store=store,
                    label="ID",
                    active_only_note="Only ACTIVE beliefs are read through the lens.",
                )
            )[0]
        try:
            changed = await widen(session, kind, resolved, actor=CLI_ACTOR, revoke=revoke)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(2) from exc
        await session.commit()
    noun = "Entry" if entry else "Belief"
    if revoke:
        typer.echo(
            f"{noun} {resolved} is no longer widened."
            if changed
            else f"{noun} {resolved} was not widened."
        )
    else:
        typer.echo(
            f"{noun} {resolved} is now in view for every project."
            if changed
            else f"{noun} {resolved} was already widened."
        )


@memory_app.command("redate")
def redate_cmd(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report what would change; write nothing."
    ),
    transcripts: Path | None = typer.Option(
        None,
        "--transcripts",
        metavar="DIR",
        help=(
            "Read the transcripts from DIR instead of Claude Code's projects folder: "
            "the folder given to `audit --transcripts`, or a copy of the projects folder."
        ),
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    reread: bool = typer.Option(
        False,
        "--reread",
        help=(
            "Re-read each session that spans more than one day, from its first day "
            "change, so its acts are dated by their own day. Calls the extraction model: "
            "prints the estimate and asks first (with --dry-run, stops after the estimate)."
        ),
    ),
    yes: bool = typer.Option(
        False, "--yes", help="With --reread: spend without asking (a non-interactive run)."
    ),
    skip: list[str] = typer.Option(  # noqa: B008 — Typer reads the default
        [],
        "--skip",
        metavar="ENTRY_ID",
        help="With --reread: leave this session's entry as it is. Repeatable.",
    ),
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle."),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Give each harvested session its own dates.

    A claim about an act a session performed is dated to the day of the turn
    that reports it (the `session` basis of `valid_from`). Sessions harvested
    before 1.190.1 carried no date of their own, so their claims were anchored
    at the day they were extracted instead. This verb reads each session's
    days from its transcript, records its start on the session's snapshots,
    and moves every `session`-dated claim on a day the session never saw to
    its start. That part makes no model call, never touches a claim dated any
    other way, and lists the sessions whose transcript is gone rather than
    guessing. Running it twice changes nothing.

    It also lists the sessions that span more than one day. Their claims were
    extracted before transcripts carried their days, so every act is dated to
    the first day, in the claim's date and in its text. `--reread` re-reads
    them from their first day change: it retires the claims read from that
    point on and reads the text again, so the tags, links and use history on
    a retired claim do not carry over. It prints what it would retire and
    spend, and asks first. Exit codes: 0 done, 1 a session's re-read failed,
    2 not started. Local store only.
    """
    refuse_remote_sync("memory redate")
    configure_output(verbose, debug, quiet, progress)
    run(
        _redate(
            dry_run=dry_run,
            store=store,
            transcripts=transcripts,
            reread=reread,
            yes=yes,
            skip=set(skip),
        )
    )


async def _redate(
    *,
    dry_run: bool,
    store: str,
    transcripts: Path | None = None,
    reread: bool = False,
    yes: bool = False,
    skip: set[str] | None = None,
) -> None:
    from particles.api.cli._claude_code import session_started_at, session_turn_days
    from particles.operations.validity import REDATE_ACTOR, redate_sessions

    root = transcripts if transcripts is not None else _claude_projects_root()
    flat = transcripts is not None
    async with session_scope(store, write=not dry_run) as session:
        report = await redate_sessions(
            session,
            started_at_for=lambda _entry_id, uri_r, _tags: session_started_at(
                uri_r, root, flat=flat
            ),
            turn_days_for=lambda _entry_id, uri_r, _tags: session_turn_days(uri_r, root, flat=flat),
            dry_run=dry_run,
            actor=REDATE_ACTOR,
        )
        if not dry_run:
            await session.commit()
    verb = "would" if dry_run else "did"
    typer.echo(
        f"Redate of '{store}': examined {report.examined} harvested session(s), dated "
        f"{report.resolved} from their transcripts; {verb} set the date on "
        f"{report.snapshots_dated} snapshot(s) and move {report.claims_redated} of "
        f"{report.claims_examined} session-dated claim(s) ({report.claims_unchanged} already "
        "on their day)."
    )
    if report.claims_failed:
        typer.echo(f"  {len(report.claims_failed)} claim(s) could not be moved (see the log).")
    if report.unresolved:
        typer.echo(
            f"\n{len(report.unresolved)} session(s) have no transcript on this machine and keep "
            "their dates:"
        )
        for entry_id in report.unresolved[:10]:
            typer.echo(f"  {entry_id}")
        if transcripts is None:
            typer.echo(
                "If their transcripts were copied elsewhere, name that folder with "
                "--transcripts DIR."
            )
    if report.multi_day:
        sessions = sorted(report.multi_day, key=lambda m: m.span_days, reverse=True)
        on_first_day = sum(m.first_day_claims for m in sessions)
        typer.echo(
            f"\n{len(sessions)} session(s) span more than one day; their acts after the "
            f"first day were dated to it when extracted ({on_first_day} session-dated "
            "claim(s) on a first day):"
        )
        for found in sessions[:10]:
            typer.echo(
                f"  {found.entry_id}  {found.days} day(s) over {found.span_days + 1}, "
                f"{found.first_day_claims} claim(s) on the first day"
            )
        if not reread:
            typer.echo("Re-read them with --reread (calls the extraction model; asks first).")
    if reread:
        code = await _reread_sessions(
            store=store,
            root=root,
            flat=flat,
            entry_ids=[m.entry_id for m in report.multi_day if m.entry_id not in (skip or set())],
            dry_run=dry_run,
            yes=yes,
        )
        if code:
            raise typer.Exit(code)
    elif dry_run:
        typer.echo("\nDry run: nothing was written.")


async def _reread_sessions(
    *,
    store: str,
    root: Path,
    flat: bool,
    entry_ids: list[str],
    dry_run: bool,
    yes: bool,
) -> int:
    """``memory redate --reread``: estimate, confirm, deposit, re-read."""
    import sys

    from particles.api.cli._claude_code import (
        distill_transcript,
        redact_secrets,
        session_transcripts,
        transcript_started_at,
    )
    from particles.api.cli._estimate_text import range_text
    from particles.core.schema import Mutability
    from particles.corpus.store import get_entry
    from particles.operations.deposit import deposit_text_versioned
    from particles.operations.llm_spend import MeteredExtractRun
    from particles.operations.session_reread import plan_reread, run_reread
    from particles.operations.spend_estimate import extraction_range

    if not entry_ids:
        typer.echo("\nNo session to re-read.")
        return 0
    # The rendering each session's transcript distills to now, as a harvest
    # would deposit it: distilled with its day marks, then redacted.
    renderings: dict[str, tuple[str, str, Any]] = {}
    plans = []
    async with session_scope(store) as session:
        for entry_id in entry_ids:
            entry = await get_entry(session, entry_id)
            if entry is None or not entry.uri_r:
                continue
            session_id = entry.uri_r.rsplit("/", 1)[-1]
            for transcript in session_transcripts(entry.uri_r, root, flat=flat):
                try:
                    raw = transcript.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                text = redact_secrets(distill_transcript(raw, session_id))
                renderings[entry_id] = (text, entry.uri_r, transcript_started_at(raw))
                break
            if entry_id in renderings:
                plans.append(
                    await plan_reread(session, entry_id, renderings[entry_id][0].encode("utf-8"))
                )
    ready = [plan for plan in plans if plan.refusal is None]
    calls = [call for plan in ready for call in plan.calls]
    retire = sum(len(plan.retire) for plan in ready)
    with_state = sum(plan.retire_with_state for plan in ready)
    typer.echo(
        f"\nRe-read of {len(ready)} session(s): retire {retire} claim(s) "
        f"({with_state} carry a tag, a link or use history, which do not carry over) "
        f"and read {sum(plan.read_chars for plan in ready):,} character(s) again in "
        f"{len(calls)} call(s), {range_text(extraction_range(calls, entries=len(ready)))}."
    )
    for plan in plans:
        if plan.refusal is not None:
            typer.echo(f"  skipped {plan.entry_id}: {plan.refusal}")
    if not ready:
        return 0
    if dry_run:
        typer.echo("\nDry run: nothing was written or spent.")
        return 0
    if not yes:
        if not sys.stdin.isatty():
            typer.echo(
                "Error: --reread spends on the extraction model and asks first; pass --yes "
                "in a non-interactive run. Nothing was spent.",
                err=True,
            )
            return 2
        if not confirm(f"Re-read {len(ready)} session(s)?"):
            typer.echo("Aborted: nothing was spent.")
            return 2

    failed = 0
    retired = 0
    meter = MeteredExtractRun(actor="cli:memory-redate", route="reread")
    async with meter:
        for plan in ready:
            text, uri_r, started = renderings[plan.entry_id]
            try:
                async with session_scope(store, write=True) as session:
                    entry = await get_entry(session, plan.entry_id)
                    if entry is None:
                        continue
                    await deposit_text_versioned(
                        session,
                        text=text,
                        uri_r=uri_r,
                        source_type=entry.source_type,
                        mutability=Mutability.APPEND_ONLY,
                        tags=list(entry.tags or []),
                        deposited_by=entry.deposited_by or "claude-code-hook",
                        content_published_at=started,
                    )
                    await session.commit()
                    current = await plan_reread(session, plan.entry_id)
                    if current.refusal is not None:
                        typer.echo(f"  skipped {plan.entry_id}: {current.refusal}")
                        continue
                    retired += await run_reread(session, current)
            except (RuntimeError, ValueError) as exc:
                failed += 1
                typer.echo(f"  {plan.entry_id}: the re-read stopped ({exc})", err=True)
        meter.snapshots = len(ready)
    typer.echo(
        f"Re-read {len(ready) - failed} session(s); retired {retired} claim(s) and read their "
        "text again."
    )
    return 1 if failed else 0


@memory_app.command("absences")
def absences_cmd(
    memory_dir: list[Path] = typer.Option(  # noqa: B008 — Typer reads the default
        [],
        "--memory-dir",
        help=(
            "A Claude Code memory directory to check. Repeatable. Default: every "
            "memory directory the store serves."
        ),
    ),
    record: bool = typer.Option(
        False,
        "--record",
        help=(
            "Record the absences and process them now, with no model call. Without it, "
            "the verb reports and writes nothing."
        ),
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle."),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Report the memory files that no longer exist, and with `--record` retire their claims.

    A memory file deleted from a Claude Code memory directory keeps its claims
    until an absence is recorded for it. The session-end hook records one for
    each small deletion. It holds back the first deletion ever seen in a
    directory, and a deletion of more than a quarter of its files (and at least
    five), and reports them in the next session's digest.

    Without `--record` this reports, per directory, the files no longer found,
    the beliefs their absences would retire, and how many of those are lines of
    `MEMORY.md`. It writes nothing and makes no model call. With `--record` it
    records every absence, then processes them at once. A belief another
    current memory file still states is kept. When another memory file of the
    project is still waiting to be read, the absences are left for the next
    extraction pass, which reads that file first. Local store only. Exit code 0
    when done, 1 when a directory could not be read in full (nothing is
    recorded there), 2 when the verb could not start.
    """
    configure_output(verbose, debug, quiet, progress)
    code = run(_absences(list(memory_dir), record=record, as_json=as_json, store=store))
    if code:
        raise typer.Exit(code)


async def _absences(dirs: list[Path], *, record: bool, as_json: bool, store: str) -> int:
    from particles.api.cli._claude_code import (
        discover_memory_dirs,
        is_claude_code_memory_dir,
        projection_refusal,
        walk_memory_dir,
    )
    from particles.api.cli._remote import ensure_local
    from particles.operations.memory_absence import (
        NAMED_MISSING,
        MemoryWalk,
        preview_memory_absences,
        process_recorded_absences,
        record_memory_absences,
    )

    ensure_local("memory absences")
    if dirs:
        for d in dirs:
            reason = (
                None
                if is_claude_code_memory_dir(d)
                else "not a memory directory Claude Code reads (~/.claude/projects/<key>/memory)"
            ) or projection_refusal(store, d)
            if reason is not None:
                typer.echo(f"Error: {d}: {reason}", err=True)
                return 2
    else:
        dirs = list(discover_memory_dirs(store).bound)
        if not dirs:
            typer.echo(f"Error: store {store!r} serves no Claude Code memory directory.", err=True)
            return 2

    results: list[dict[str, Any]] = []
    incomplete = False
    async with session_scope(store) as session:
        for d in dirs:
            walk = walk_memory_dir(d)
            facts = MemoryWalk(
                directory=d.resolve(),
                project_key=d.parent.name,
                listed=walk.listed_uris(),
                errors=walk.errors,
            )
            preview = await preview_memory_absences(session, facts)
            found = preview.report
            incomplete = incomplete or found.skipped == "walk_incomplete"
            index = _read_index(d)
            entry: dict[str, Any] = {
                "directory": str(d),
                "project": facts.project_key,
                "listed": found.listed,
                "previously_harvested": found.previously_harvested,
                "missing": [str(note.path) for note in found.missing],
                "skipped": found.skipped,
                "hook_refusal": found.refusal,
                "would_retire": len(preview.would_retire),
                "would_retire_in_memory_md": sum(
                    1 for pid in preview.would_retire if f"`p-{pid[:8]}`" in index
                ),
                "waiting_on": preview.holder.snapshot_id if preview.holder else None,
                "walk_errors": list(found.walk_errors),
            }
            if record and found.skipped is None and found.missing:
                written = await record_memory_absences(session, facts, confirmed=True)
                retired, holder = await process_recorded_absences(session, written)
                entry["recorded"] = len(written.absences)
                entry["retired"] = len(retired)
                entry["left_pending_behind"] = holder.snapshot_id if holder else None
            results.append(entry)

    if as_json:
        typer.echo(json.dumps({"store": store, "record": record, "directories": results}, indent=2))
    else:
        for entry in results:
            _echo_absences(entry, named=NAMED_MISSING)
        if not record and any(e["missing"] and not e["skipped"] for e in results):
            typer.echo(
                "\nDry run: nothing was written. `particles memory absences --record` "
                "records these absences."
            )
    return 1 if incomplete else 0


def _read_index(memory_dir: Path) -> str:
    """The directory's ``MEMORY.md`` text, or ``""`` (never a symlink's target)."""
    index = memory_dir / "MEMORY.md"
    if index.is_symlink() or not index.is_file():
        return ""
    try:
        return index.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _echo_absences(entry: dict[str, Any], *, named: int) -> None:
    missing: list[str] = entry["missing"]
    typer.echo(f"\n{entry['directory']}")
    share = f" ({len(missing) / entry['previously_harvested']:.0%})" if missing else ""
    typer.echo(
        f"  {entry['listed']} memory file(s) listed, {entry['previously_harvested']} "
        f"previously harvested, {len(missing)} no longer found{share}"
    )
    if entry["skipped"] == "walk_incomplete":
        typer.echo("  the directory could not be read in full, so nothing is recorded here:")
        for error in entry["walk_errors"][:5]:
            typer.echo(f"    {error}")
        return
    if entry["skipped"] == "empty_listing":
        typer.echo("  the directory lists no memory file, so nothing is recorded here")
        return
    if not missing:
        return
    for path in missing[:named]:
        typer.echo(f"    {Path(path).name}")
    if len(missing) > named:
        typer.echo(f"    … and {len(missing) - named} more")
    typer.echo(
        f"  their absences retire {entry['would_retire']} belief(s), "
        f"{entry['would_retire_in_memory_md']} of them line(s) of MEMORY.md"
    )
    if entry["hook_refusal"] == "first":
        typer.echo("  the hook holds these back: no deletion was ever recorded in this directory")
    elif entry["hook_refusal"] == "mass":
        typer.echo("  the hook holds these back: too large a share of the directory at once")
    if "recorded" in entry:
        if entry["left_pending_behind"]:
            typer.echo(
                f"  recorded {entry['recorded']} absence(s); they wait for snapshot "
                f"{entry['left_pending_behind'][:8]}, an unextracted memory file of this "
                "project, and are processed at the next extraction pass"
            )
        else:
            typer.echo(
                f"  recorded {entry['recorded']} absence(s) and retired {entry['retired']} "
                "belief(s)"
            )
    elif entry["waiting_on"]:
        typer.echo(
            f"  --record would leave them pending behind snapshot {entry['waiting_on'][:8]}, "
            "an unextracted memory file of this project"
        )


@memory_app.command("sweep-rank-lift")
def sweep_rank_lift_cmd(
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle to sweep."),
    target: list[str] = typer.Option(
        [],
        "--target",
        help=(
            "Particle id of a belief you assert ought to reach the head; repeatable. "
            "Full UUID, a unique id prefix, or the `p-xxxxxxxx` digest display form; "
            "resolved against ACTIVE beliefs, and an id that matches none (or more "
            "than one) is an error rather than a silent rank-0. This is the judgment "
            "a fit cannot supply; without any, only head diversity "
            "constrains the band."
        ),
    ),
    head: list[int] = typer.Option(
        [],
        "--head",
        help=(
            "A rendered head size N to evaluate; repeatable. Defaults to the digest's "
            "mcp.recall.digest_max_beliefs. Pass every N you actually render; the "
            "band is a property of the surface, not the store."
        ),
    ),
    grid_max: float = typer.Option(
        DEFAULT_GRID_MAX, "--grid-max", help="Largest lambda to evaluate."
    ),
    grid_steps: int = typer.Option(
        DEFAULT_GRID_STEPS,
        "--grid-steps",
        help="Non-zero grid points; band edges resolve to one step.",
    ),
    distinct_ratio: float = typer.Option(
        DEFAULT_DISTINCT_RATIO,
        "--distinct-ratio",
        help=(
            "Fraction of head slots that must hold distinct content. Not 1.0; that "
            "is unsatisfiable at large N on any store with over-extraction."
        ),
    ),
    project: str | None = typer.Option(
        None,
        "--project",
        metavar="KEY",
        help=(
            "Rank the head a session in this project sees: global beliefs plus the "
            "project's own (gate B). `.` means the current directory's project."
        ),
    ),
    press: list[str] = typer.Option(
        [],
        "--press",
        help=(
            "Particle id of a belief to press once in simulation; repeatable, resolved "
            "as --target is. Reports the rank each would take after one fresh "
            "`memory useful` press at every lambda on the grid, in the plain view and, "
            "with an owner lens, the owner view, plus a probe at the highest effective "
            "confidence. Nothing is written."
        ),
    ),
    press_lift: float | None = typer.Option(
        None,
        "--press-lift",
        help=(
            "With --press: the lift to hold the simulated press at, instead of "
            "utility.explicit_target_lift (or a pinned utility.explicit_weight)."
        ),
    ),
    off_head_cohort: bool = typer.Option(
        False,
        "--off-head-cohort",
        help=(
            "Judge the configured lambda the way the nightly monitor does, "
            "with no targets to name: the head must hold the beliefs applied outside "
            "it, and keep room for beliefs with no use yet. Prints the verdict and "
            "both bands for the view."
        ),
    ),
    min_sessions: int | None = typer.Option(
        None,
        "--min-sessions",
        help=(
            "With --off-head-cohort: sessions a belief must have been applied in, "
            "outside the head, to join the cohort. Default utility.monitor.min_sessions."
        ),
    ),
    capture: float | None = typer.Option(
        None,
        "--capture",
        help=(
            "With --off-head-cohort: the share of the cohort the head must hold. "
            "Default utility.monitor.capture."
        ),
    ),
    entry_share: float | None = typer.Option(
        None,
        "--entry-share",
        help=(
            "With --off-head-cohort: the share of head slots that must hold beliefs "
            "with no use yet. Default utility.monitor.entry_share."
        ),
    ),
    format_: str = typer.Option(
        "markdown", "--format", help="Output format: markdown (default) or json."
    ),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Sweep the usefulness rank-lift and report its admissible band.

    Read-only: no writes, no LLM calls, no embeddings. `λ`
    (`utility.default.rank_lift`) is deliberately **not** auto-fitted: every
    candidate closed form was measured and none found defensible,
    because no label says which belief *should* occupy a head slot. This is the harness
    that makes setting it by hand a single command instead of a research
    project: name the beliefs that ought to reach the head with `--target`, and
    the sweep reports where they land, how many head slots hold distinct
    content, the resulting band per surface, and whether the configured value
    is inside it.

    `--off-head-cohort` reads the configured value the way the nightly
    consolidation monitor does, so a verdict it recorded reproduces
    by hand.

    `--press` simulates one `memory useful` press on each named belief and
    reports where it would land at every grid value. Use it to
    calibrate `utility.explicit_target_lift` against your own head.
    """
    refuse_remote_sync("memory sweep-rank-lift")
    configure_output(verbose, debug, quiet, progress)
    if press_lift is not None and not press:
        typer.echo("Error: --press-lift needs --press.", err=True)
        raise typer.Exit(2)
    if press_lift is not None and press_lift < 0.0:
        typer.echo("Error: --press-lift must be at least 0.", err=True)
        raise typer.Exit(2)
    if press and off_head_cohort:
        typer.echo("Error: --press does not combine with --off-head-cohort.", err=True)
        raise typer.Exit(2)
    if not off_head_cohort and any(v is not None for v in (min_sessions, capture, entry_share)):
        typer.echo(
            "Error: --min-sessions, --capture and --entry-share need --off-head-cohort.",
            err=True,
        )
        raise typer.Exit(2)
    if min_sessions is not None and min_sessions < 1:
        typer.echo("Error: --min-sessions must be at least 1.", err=True)
        raise typer.Exit(2)
    if capture is not None and not 0.0 < capture <= 1.0:
        typer.echo("Error: --capture must be in (0, 1].", err=True)
        raise typer.Exit(2)
    if entry_share is not None and not 0.0 <= entry_share < 1.0:
        typer.echo("Error: --entry-share must be in [0, 1).", err=True)
        raise typer.Exit(2)
    if format_ not in _FORMATS:
        typer.echo(f"Error: --format must be one of: {', '.join(_FORMATS)}.", err=True)
        raise typer.Exit(2)
    if grid_max <= 0.0:
        typer.echo("Error: --grid-max must be greater than 0.", err=True)
        raise typer.Exit(2)
    if grid_steps < 1:
        typer.echo("Error: --grid-steps must be at least 1.", err=True)
        raise typer.Exit(2)
    if not 0.0 < distinct_ratio <= 1.0:
        typer.echo("Error: --distinct-ratio must be in (0, 1].", err=True)
        raise typer.Exit(2)
    if any(n < 1 for n in head):
        typer.echo("Error: --head must be at least 1.", err=True)
        raise typer.Exit(2)
    if off_head_cohort:
        run(
            _monitor_rank_lift(
                store=store,
                heads=list(head),
                min_sessions=min_sessions,
                capture=capture,
                entry_share=entry_share,
                fmt=format_,
                project=_resolve_key_argument(project) if project else None,
            )
        )
        return
    run(
        _sweep_rank_lift(
            store=store,
            targets=list(target),
            heads=list(head),
            grid_max=grid_max,
            grid_steps=grid_steps,
            distinct_ratio=distinct_ratio,
            fmt=format_,
            project=_resolve_key_argument(project) if project else None,
            presses=list(press),
            press_lift=press_lift,
        )
    )


async def _sweep_rank_lift(
    *,
    store: str,
    targets: list[str],
    heads: list[int],
    grid_max: float,
    grid_steps: int,
    distinct_ratio: float,
    fmt: str,
    project: str | None = None,
    presses: list[str] | None = None,
    press_lift: float | None = None,
) -> None:
    import json

    from particles.config import get_config
    from particles.operations.utility_sweep import (
        head_population,
        load_sweep_rows,
        render_press_simulation,
        render_rank_lift_sweep,
        simulate_store_presses,
        sweep_store_rank_lift,
    )

    if not heads:
        # The one head size the store itself declares. A projection manifest's
        # per-section `top_k` is per-document, so it comes in via --head.
        digest_cap = get_config().mcp.recall.digest_max_beliefs
        heads = [digest_cap] if digest_cap > 0 else [60]

    async with session_scope(store) as session:
        # Resolve before scoring: an unresolvable target must fail fast and
        # loudly, not ride through the sweep as a rank-0 (see the helper).
        target_ids = await _resolve_target_ids(session, targets, store=store)
        population, scope_note = await head_population(session, project)
        # Scored once, for the sweep and the press simulation both.
        rows = await load_sweep_rows(session, population)
        sweep = await sweep_store_rank_lift(
            session,
            head_sizes=heads,
            target_ids=target_ids,
            grid_max=grid_max,
            grid_steps=grid_steps,
            distinct_ratio=distinct_ratio,
            particles=population,
            rows=rows,
        )
        simulation: PressSimulation | None = None
        if presses:
            press_ids = await _resolve_target_ids(session, presses, store=store, label="--press")
            simulation = await simulate_store_presses(
                session,
                press_ids=press_ids,
                head_sizes=heads,
                press_lift=press_lift,
                grid_max=grid_max,
                grid_steps=grid_steps,
                particles=population,
                rows=rows,
            )

    if fmt == "json":
        typer.echo(
            json.dumps(
                {
                    "observer": scope_note.model_dump() if scope_note else None,
                    "scored": sweep.scored,
                    "configured_rank_lift": sweep.configured_rank_lift,
                    "configured_admissible": sweep.configured_admissible,
                    "intersection": {
                        "low": sweep.intersection.low,
                        "high": sweep.intersection.high,
                        "contiguous": sweep.intersection.contiguous,
                    },
                    "bands": [
                        {
                            "head_size": n,
                            "low": band.low,
                            "high": band.high,
                            "contiguous": band.contiguous,
                        }
                        for n, band in sweep.bands
                    ],
                    "points": [
                        {
                            "rank_lift": point.rank_lift,
                            "target_ranks": dict(point.heads[0].target_ranks),
                            "heads": [
                                {
                                    "head_size": h.head_size,
                                    "distinct_contents": h.distinct_contents,
                                    "largest_duplicate_cluster": h.largest_duplicate_cluster,
                                    "admissible": h.admissible,
                                }
                                for h in point.heads
                            ],
                        }
                        for point in sweep.points
                    ],
                    "press": _press_json(simulation) if simulation is not None else None,
                },
                indent=2,
            )
        )
        return
    _echo_sweep_scope(scope_note)
    typer.echo(render_rank_lift_sweep(sweep))
    if simulation is not None:
        typer.echo(render_press_simulation(simulation))


def _press_json(sim: PressSimulation) -> dict[str, object]:
    """A press simulation as the ``--format json`` block."""
    return {
        "target_lift": sim.target_lift,
        "pinned_weight": sim.pinned_weight,
        "owner_lift": sim.owner_lift,
        "probe_confidence": sim.probe_confidence,
        "landings": [
            {
                "rank_lift": landing.rank_lift,
                "weight": landing.weight,
                "lift": landing.lift,
                "ranks": {pid: rank for pid, rank, _owner in landing.ranks},
                "owner_ranks": (
                    {pid: owner for pid, _rank, owner in landing.ranks}
                    if sim.owner_lift > 0
                    else None
                ),
                "probe_rank": landing.probe_rank,
            }
            for landing in sim.landings
        ],
    }


async def _monitor_rank_lift(
    *,
    store: str,
    heads: list[int],
    min_sessions: int | None,
    capture: float | None,
    entry_share: float | None,
    fmt: str,
    project: str | None,
) -> None:
    import json

    from particles.core.scoring.utility import MonitorThresholds
    from particles.operations.rank_lift_monitor import (
        render_rank_lift_monitor,
        run_rank_lift_monitor,
        thresholds_from_config,
    )

    configured, _sessions = thresholds_from_config()
    thresholds = MonitorThresholds(
        capture=capture if capture is not None else configured.capture,
        min_cohort=configured.min_cohort,
        entry_share=entry_share if entry_share is not None else configured.entry_share,
    )
    async with session_scope(store) as session:
        report = await run_rank_lift_monitor(
            session,
            run_id="manual",
            thresholds=thresholds,
            min_sessions=min_sessions,
            head_sizes=heads or None,
            only=project,
        )
    if fmt == "json":
        typer.echo(json.dumps(report.payload(), indent=2))
        return
    typer.echo(render_rank_lift_monitor(report))


def _echo_sweep_scope(note: ObserverScopeNote | None) -> None:
    """The head a ``--project`` sweep ranked, said before its report."""
    if note is None:
        return
    from particles.render.markdown import observer_scope_line

    typer.echo(observer_scope_line(note) + "\n")


async def _resolve_target_ids(
    session: AsyncSession,
    targets: list[str],
    *,
    store: str,
    label: str = "--target",
    active_only_note: str = (
        "The sweep ranks ACTIVE beliefs only, so a non-ACTIVE target can never reach the head."
    ),
) -> list[str]:
    """Resolve every ``--target`` to a full ACTIVE particle id, or exit 2.

    Shared by ``sweep-rank-lift`` and ``useful`` — ``label`` and
    ``active_only_note`` adapt the diagnostics to the calling verb, since the two
    have different reasons for insisting on a resolved ACTIVE id.

    Errors loudly on purpose. first acceptance criterion is "every
    named target ranks inside the head", and
    :class:`~particles.core.scoring.utility.HeadOutcome` scores a target it
    cannot find as rank ``0`` — which fails ``0 < rank <= head_size`` at every
    ``λ`` on the grid. A mistyped id therefore renders as an **empty admissible
    band on every surface**, indistinguishable from a store that genuinely
    cannot be calibrated. That is the worst failure mode a calibration tool
    has, so a target that resolves to nothing stops the sweep instead of
    quietly scoring zero.

    Resolution matches the sibling verbs (``particle show``, ``links add``):
    prefix-LIKE against ``ParticleRow.id``, so the truncated 8-char id an
    operator reads out of a digest works as well as the full UUID. It is
    additionally scoped to **ACTIVE** — the only population
    :func:`~particles.operations.utility_sweep.load_sweep_rows` ranks — so a
    retracted or superseded id is reported as such rather than resolving to a
    row the sweep will never score.

    Args:
        session: Active store session.
        targets: The raw ``--target`` values, display prefixes and all.
        store: Store handle, for the error messages.

    Returns:
        One full particle id per target, in the order given.
    """
    from sqlalchemy import select

    from particles.api.cli._id_norm import normalise_particle_id
    from particles.core.status import Status
    from particles.sql_safety import LIKE_ESCAPE, escape_like_pattern
    from particles.store.particle_store import ParticleRow

    resolved: list[str] = []
    for raw in targets:
        norm = normalise_particle_id(raw)
        if not norm:
            typer.echo(f"Error: {label} must not be empty.", err=True)
            raise typer.Exit(2)
        rows = (
            await session.execute(
                select(ParticleRow.id, ParticleRow.status).where(
                    ParticleRow.id.like(f"{escape_like_pattern(norm)}%", escape=LIKE_ESCAPE)
                )
            )
        ).all()
        active = [pid for pid, status in rows if Status(status) is Status.ACTIVE]
        if len(active) == 1:
            resolved.append(str(active[0]))
            continue
        if len(active) > 1:
            typer.echo(
                f"Error: {label} {raw!r} is ambiguous — it matches {len(active)} ACTIVE beliefs:",
                err=True,
            )
            for pid in sorted(active)[:10]:
                typer.echo(f"  {pid}", err=True)
            typer.echo("Pass a longer prefix or the full id.", err=True)
            raise typer.Exit(2)
        if rows:
            seen = ", ".join(sorted({str(status) for _pid, status in rows}))
            typer.echo(
                f"Error: {label} {raw!r} matches no ACTIVE belief in store {store!r} "
                f"(matched {len(rows)} belief(s) with status: {seen}). {active_only_note}",
                err=True,
            )
            raise typer.Exit(2)
        typer.echo(
            f"Error: {label} {raw!r} matches no belief in store {store!r}. This "
            "accepts a full particle id, a unique id prefix, or the `p-xxxxxxxx` "
            "display form — check the id against `particles particle show`.",
            err=True,
        )
        raise typer.Exit(2)
    return resolved


# ---------------------------------------------------------------------------
# consolidate — the dream cycle
# ---------------------------------------------------------------------------


@memory_app.command("consolidate")
def consolidate_cmd(
    store: str = typer.Option(
        DEFAULT_STORE, "--store", help="Store handle to consolidate (default: the default store)."
    ),
    if_due: bool = typer.Option(
        False,
        "--if-due",
        help=(
            "Exit 0 without running unless the last successful run is older than "
            "consolidation.min_interval_hours; makes over-scheduling harmless."
        ),
    ),
    structural_only: bool = typer.Option(
        False,
        "--structural-only",
        help="Skip all LLM passes (disclosed in the report and the run record).",
    ),
    scope: str = typer.Option(
        "delta",
        "--scope",
        help=(
            "Semantic-pass scope: 'delta' (default; particles changed since the "
            "previous run's watermark) or 'store' (the whole store, still capped)."
        ),
    ),
    output: Path | None = typer.Option(
        None, "--output", help="Write the run report as Markdown to FILE as well."
    ),
    format_: str = typer.Option(
        "markdown", "--format", help="Terminal format: markdown (default) or json."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help=(
            "Run each pass's gather only and report the snapshots and pairs it would "
            "extract or probe, with a list-price estimate per pass. Writes nothing and "
            "makes no LLM call."
        ),
    ),
    history: bool = typer.Option(
        False,
        "--history",
        help=(
            "Print the contested fraction, the autonomous share of lifecycle "
            "transitions, and the held claims returned without review that each "
            "past run recorded, oldest first, then the closures since the store "
            "began. Runs nothing."
        ),
    ),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Run the scheduled consolidation cycle: the memory dream cycle.

    With consolidation.budget_usd set, a pass whose estimate would carry the
    run past the budget is skipped and disclosed. --dry-run prints each pass's
    estimate without running it; compare it with the "LLM usage" line a
    metered run prints.

    On a terminal the status line names the running pass (pass 2/12 extract),
    its own counter, and any Message Batches wait with the batch-wait budget
    left; each pass prints one line as it ends. Off a terminal, and under
    --quiet, none of this is printed.

    Every run ends with a read-only measure: the share of ACTIVE beliefs under
    the contested badge, and how many lifecycle transitions since the previous
    run were autonomous rather than caused by a gesture. Both are written to
    the run record; --history prints the series.

    Exit codes (cron observability): 0 means success, including disclosed
    structural-only runs and --if-due / lock skips; 1 means one or more passes
    failed (run record written); 2 means the cycle could not start.
    """
    configure_output(verbose, debug, quiet, progress)
    if format_ not in _FORMATS:
        typer.echo(f"Error: --format must be one of: {', '.join(_FORMATS)}.", err=True)
        raise typer.Exit(2)
    if scope not in _SCOPES:
        typer.echo(f"Error: --scope must be one of: {', '.join(_SCOPES)}.", err=True)
        raise typer.Exit(2)
    if history:
        if dry_run or if_due or structural_only:
            typer.echo(
                "Error: --history reads past runs and cannot be combined with "
                "--dry-run, --if-due or --structural-only.",
                err=True,
            )
            raise typer.Exit(2)
        run(_consolidate_history_impl(store=store, output=output, fmt=format_))
        return
    if dry_run:
        if if_due:
            typer.echo("Error: --dry-run and --if-due cannot be combined.", err=True)
            raise typer.Exit(2)
        run(
            _consolidate_plan_impl(
                store=store,
                structural_only=structural_only,
                scope=scope,
                output=output,
                fmt=format_,
            )
        )
        return
    run(
        _consolidate_impl(
            store=store,
            if_due=if_due,
            structural_only=structural_only,
            scope=scope,
            output=output,
            fmt=format_,
        )
    )


async def _consolidate_impl(
    *,
    store: str,
    if_due: bool,
    structural_only: bool,
    scope: str,
    output: Path | None,
    fmt: str,
) -> None:
    """Enter the explicitly scoped scheduled credential fallback before paid passes."""
    from particles.api.cli._codex_runtime import health_summary, paths
    from particles.api.cli._scheduled_credentials import credential_binding, credential_status
    from particles.secrets import scheduled_credential_scope

    # This channel runs on --if-due no-ops and needs no later host delivery.
    tracking = False
    try:
        _home, state, store_id = paths(store)
        tracking = (state.parent.parent / "installations" / f"{store_id}.json").exists()
        if (state / "health.json").exists():
            typer.echo(health_summary(store), err=True)
    except (ValueError, OSError):
        pass
    try:
        binding = None if structural_only else credential_binding(store)
    except (ValueError, KeyError, OSError):
        typer.echo("learning blocked: invalid scheduled credential/store binding", err=True)
        raise typer.Exit(2) from None
    with scheduled_credential_scope(binding):
        if not structural_only:
            status = credential_status(binding) if binding is not None else None
            if tracking:
                from particles.api.cli._codex_runtime import record_learning_status
                from particles.api.cli._scheduled_credentials import environment_status

                if status is None:
                    status = environment_status(store)
                try:
                    record_learning_status(store, status)
                except (OSError, ValueError):
                    typer.echo(
                        "warning: scheduled credential status could not be recorded", err=True
                    )
            if binding is not None and status in {"missing", "locked/denied"}:
                typer.echo(f"learning blocked: {status} scheduled extraction credential", err=True)
                raise typer.Exit(2)
        await _consolidate_impl_scoped(
            store=store,
            if_due=if_due,
            structural_only=structural_only,
            scope=scope,
            output=output,
            fmt=fmt,
        )


async def _consolidate_impl_scoped(
    *,
    store: str,
    if_due: bool,
    structural_only: bool,
    scope: str,
    output: Path | None,
    fmt: str,
) -> None:
    from particles.api.client import get_backend

    if get_backend().remote:
        typer.echo(
            "Error: `particles memory consolidate` consolidates one local store per "
            "invocation (§ Deferred); run it on the machine that holds the "
            "store.",
            err=True,
        )
        raise typer.Exit(2)

    # Deferred import: the operation pulls the reconcile/curation/lint stack —
    # and tests patch ``particles.operations.consolidation.run_consolidation``
    # at call time (tests/AGENTS.md § Mocking strategy).
    from particles.operations.consolidation import (
        render_consolidation_report,
        run_consolidation,
    )

    await _refuse_a_store_behind_this_install(store)
    projection_runner, projection_skip = build_projection_runner(store)
    try:
        async with session_scope(store) as session:
            report = await run_consolidation(
                session,
                store=store,
                scope="store" if scope == "store" else "delta",
                structural_only=structural_only,
                if_due=if_due,
                projection_runner=projection_runner,
                projection_skip_reason=projection_skip,
                on_progress=consolidation_progress_renderer(),
            )
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 — §8 exit-code contract: 2 = could not start
        typer.echo(f"Error: consolidation could not start: {exc}", err=True)
        raise typer.Exit(2) from exc

    # The report starts on a fresh line, not on the heartbeat's open one.
    with heartbeat_paused():
        if report.outcome == "skipped":
            # Cron-friendly: contention / not-due is normal, not an alarm (§8).
            typer.echo(report.skip_reason or "consolidation skipped")
            if report.lock_warning:
                # Still exit 0 (§8), but where launchd / cron put failures.
                typer.echo(f"warning: {report.lock_warning}", err=True)
            return

        rendered = render_consolidation_report(report)
        if fmt == "json":
            typer.echo(report.model_dump_json(indent=2))
        else:
            typer.echo(rendered)
        if output is not None:
            from particles.render.markdown import atomic_write_text

            atomic_write_text(output, rendered)
            typer.echo(f"Report written to {output}.")

    failed = report.failed_passes()
    if failed:
        typer.echo(f"consolidation: pass(es) failed: {', '.join(failed)}", err=True)
        raise typer.Exit(1)


async def _refuse_a_store_behind_this_install(store: str) -> None:
    """Exit 2 before any pass when the store lacks one of this install's migrations.

    Passes that call a model run before the first write that touches a pending
    migration's column, so a run against such a store spent on extraction and
    probes it could not record (2026-10-18). A store whose state cannot be read
    is left to the run, which reports its own failure.
    """
    from particles.api.cli._schema import behind_summary, migrate_command
    from particles.db import schema_state

    try:
        state = await schema_state(store)
    except Exception:  # noqa: BLE001 — the probe is advisory; the run reports for itself
        return
    if state is None or not state.pending:
        return
    typer.echo(
        f"Error: consolidation could not start: {behind_summary(state)}. Migrate it with "
        f"this install, then re-run:\n  {migrate_command(store)}",
        err=True,
    )
    raise typer.Exit(2)


async def _consolidate_plan_impl(
    *,
    store: str,
    structural_only: bool,
    scope: str,
    output: Path | None,
    fmt: str,
) -> None:
    """``--dry-run``: each pass's gather and estimate; no write, no LLM call."""
    from particles.api.client import get_backend

    if get_backend().remote:
        typer.echo(
            "Error: `particles memory consolidate` consolidates one local store per "
            "invocation; run it on the machine that holds the store.",
            err=True,
        )
        raise typer.Exit(2)

    # Deferred import: the plan pulls the same reconcile/curation/lint stack as
    # the run (AGENTS.md § Deferred imports, case 2).
    from particles.operations.consolidation_plan import (
        plan_consolidation,
        render_consolidation_plan,
    )

    _runner, projection_skip = build_projection_runner(store)
    async with session_scope(store) as session:
        plan = await plan_consolidation(
            session,
            store=store,
            scope="store" if scope == "store" else "delta",
            structural_only=structural_only,
            projection_skip_reason=projection_skip,
        )
        # Reads only; end the transaction without committing anything.
        await session.rollback()
    rendered = render_consolidation_plan(plan)
    if fmt == "json":
        typer.echo(plan.model_dump_json(indent=2))
    else:
        typer.echo(rendered)
    if output is not None:
        from particles.render.markdown import atomic_write_text

        atomic_write_text(output, rendered)
        typer.echo(f"Report written to {output}.")


async def _consolidate_history_impl(*, store: str, output: Path | None, fmt: str) -> None:
    """``--history``: the closure measure each past run recorded."""
    from particles.api.client import get_backend

    if get_backend().remote:
        typer.echo(
            "Error: `particles memory consolidate --history` reads one local store's run "
            "records; run it on the machine that holds the store.",
            err=True,
        )
        raise typer.Exit(2)

    from particles.operations.closure_measure import closure_history, render_closure_history
    from particles.operations.consolidation import CONSOLIDATION_ACTOR

    async with session_scope(store) as session:
        history = await closure_history(session, store=store, actor=CONSOLIDATION_ACTOR)
        # Reads only; end the transaction without committing anything.
        await session.rollback()
    rendered = render_closure_history(history)
    if fmt == "json":
        typer.echo(json.dumps(history.payload(), indent=2))
    else:
        typer.echo(rendered, nl=False)
    if output is not None:
        from particles.render.markdown import atomic_write_text

        atomic_write_text(output, rendered)
        typer.echo(f"Report written to {output}.")


#: The mark each pass-end line leads with, so a degraded or failed pass stands out.
_PASS_MARKS = {"ok": "✓", "degraded": "!", "failed": "✗", "skipped": "-"}


def _minutes(seconds: float) -> str:
    """A wait rounded down to whole minutes (``23m``), or seconds under a minute."""
    return f"{int(seconds) // 60}m" if seconds >= 60 else f"{int(seconds)}s"


def render_pass_end(event: PassEnded) -> str:
    """The stderr line for a finished pass: mark, name, duration, tally."""
    mark = _PASS_MARKS[event.outcome]
    if event.outcome == "skipped":
        return f"  {mark} {event.label} skipped: {event.summary}"
    qualifier = f" ({event.outcome})" if event.outcome in ("degraded", "failed") else ""
    elapsed = format_elapsed(event.duration_seconds)
    return f"  {mark} {event.label} {elapsed}{qualifier}: {event.summary}"


def consolidation_progress_renderer() -> Callable[[ProgressEvent], None] | None:
    """Render the cycle's progress events on a terminal, or ``None``.

    The heartbeat status becomes ``pass 2/12 extract · snapshots 3/20``, and
    while a Message Batches job is pending ``… · batch waiting 23m of 60m ·
    budget 37m left``. The budget is the only honest bound on the wait left,
    so no percentage or ETA is invented. Each pass's end prints one
    line so the tally builds up during the run.

    ``None`` when progress is off (not a terminal, ``--quiet``,
    ``--no-progress``): nothing is rendered and stderr keeps its old content.
    """
    from particles.operations.consolidation import BatchWaiting, PassEnded

    if not current_output().show_progress():
        return None
    current_pass: str | None = None
    counter: str | None = None
    waiting: str | None = None

    def _publish() -> None:
        parts = [p for p in (current_pass, counter, waiting) if p]
        set_heartbeat_status(" · ".join(parts) if parts else None)

    def _render(event: ProgressEvent) -> None:
        nonlocal current_pass, counter, waiting
        if isinstance(event, PassEnded):
            progress_line(render_pass_end(event))
            current_pass = counter = waiting = None
        elif isinstance(event, BatchWaiting):
            waiting = (
                f"batch waiting {_minutes(event.done)} of {_minutes(event.total)} · "
                f"budget {_minutes(event.budget_left_seconds)} left"
                if event.total
                else None
            )
        elif event.phase == "pass":
            current_pass = f"pass {event.done}/{event.total} {event.label}"
            counter = waiting = None
        else:
            counter = f"{event.label} {event.done}/{event.total}"
        _publish()

    return _render


def build_projection_runner(store: str) -> tuple[ProjectionRunner | None, str | None]:
    """The pass-6 projection callback — the SessionEnd harvest-then-render tail, reused.

    The Engine operation cannot import the CLI-side projection helpers (that
    would invert the Surface > Engine layer contract), so the Surface builds
    the callback and injects it. Returns ``(None, <disclosed reason>)`` when
    the projection is disabled, no Claude Code memory directory exists, or
    none of them is served by ``store``.

    A memory directory is served by the store the installed Claude Code hooks
    name (``_claude_code.projection_refusal``). Every other directory is left
    out of both halves: ``store`` does not harvest it and does not render into
    it. A consolidation run against a scratch store therefore reads and writes
    nothing under ``~/.claude/projects``.

    Public because ``engine serve --daemon`` registers it as the daemon's
    projection-runner factory, so a resident daemon renders
    ``MEMORY.md`` exactly as the launchd recipe does.
    """
    from particles.api.cli._claude_code import discover_memory_dirs, projection_enabled

    if not projection_enabled():
        return None, "agent_memory.projection.enabled is false"
    # A linked worktree's memory directory is this SDK's own stray output, never
    # Claude Code's: harvesting it re-ingests the projection and rendering into
    # it reaches no session. `particles hook doctor` lists them.
    found = discover_memory_dirs(store)
    root, strays, unbound = found.root, found.strays, list(found.refused)
    memory_dirs = list(found.bound)
    if not memory_dirs and not unbound:
        return None, f"no memory directories under {root}"
    if not memory_dirs:
        first = found.refused[unbound[0]]
        return None, (
            f"store {store!r} serves none of the {len(unbound)} memory directories "
            f"under {root} ({first})"
        )

    async def _run() -> dict[str, Any]:
        # The same tail the SessionEnd hook runs (§6/§7): read +
        # sentinel-strip + deposit the memory files (dirty/authored content
        # routes through the ladder), THEN render-splice with the just-read
        # text — never a bare splice, so the §7 "never destroy unharvested
        # content" invariant is inherited rather than re-proven.
        from particles.api.cli._memory_projection import run_projection_cycle
        from particles.api.cli.hook import _harvest_memory_files

        telemetry: dict[str, Any] = {
            "dirs": len(memory_dirs),
            "stray_dirs_skipped": len(strays),
            "unbound_dirs_skipped": len(unbound),
            "harvested": 0,
            "rendered": 0,
            "absences_recorded": 0,
            "absences_unrecorded": 0,
        }
        for memory_dir in memory_dirs:
            project = memory_dir.parent.name
            # The same walk, so the same guards, as the SessionEnd hook.
            absence_log: dict[str, Any] = {}
            harvested, _unchanged, memory_md_text = await _harvest_memory_files(
                store, memory_dir, project, absence_log=absence_log
            )
            telemetry["harvested"] += len(harvested)
            recorded = int(absence_log.get("recorded", 0))
            telemetry["absences_recorded"] += recorded
            if not recorded:
                telemetry["absences_unrecorded"] += int(absence_log.get("missing", 0))
            outcome = await run_projection_cycle(store, memory_dir, memory_md_text)
            if outcome.get("outcome") in ("rendered", "created"):
                telemetry["rendered"] += 1
        return telemetry

    return _run, None


async def _refuse_a_store_this_install_cannot_serve(store: str) -> None:
    """Exit before serving when the store has no schema or lacks one of this install's migrations.

    Once the stdio transport is up, a store failure reaches the client only as
    a tool error, on every call (a fresh store answers each tool with
    ``no such table: subjects``). The façade never creates or migrates the
    store it opens, so a mistyped path fails here instead of starting an empty
    memory, and a missing SQLite file is refused before the probe would create
    it. Any other probe failure is left to the server, which reports its own.
    """
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from particles.api.cli._schema import behind_summary, migrate_command
    from particles.config import get_config, sqlite_file_path
    from particles.db import schema_state

    storage = get_config().storage
    db_file = sqlite_file_path(
        storage.database_url if store == DEFAULT_STORE else storage.stores[store]
    )
    problem: str | None = None
    if db_file is not None and not Path(db_file).exists():
        problem = f"there is no store at {db_file}"
    else:
        try:
            state = await schema_state(store)
        except (OperationalError, ProgrammingError) as exc:
            msg = str(exc).lower()
            if "no such table" not in msg and "does not exist" not in msg:
                raise
            problem = "the store has no Particles schema"
        except Exception:  # noqa: BLE001 — the probe is advisory beyond a missing schema
            return
        else:
            if state is None or not state.pending:
                return
            problem = behind_summary(state)
    typer.echo(
        f"Error: the memory server could not start: {problem}. Initialize or migrate it "
        f"with this install, then restart the server:\n  {migrate_command(store)}",
        err=True,
    )
    raise typer.Exit(2)


@memory_app.command("serve")
def memory_serve_cmd(
    store: str = typer.Option(
        None, "--store", help="Store handle to bind (default: the default store)."
    ),
) -> None:
    """Serve the reference memory-server compatibility façade over stdio.

    The drop-in swap for ``@modelcontextprotocol/server-memory``: same nine
    tools, same schemas, same responses, backed by a Particles store. In your
    MCP client config, replace the reference server's command with::

        "memory": {"command": "uvx",
                   "args": ["--from", "linkedparticles",
                            "particles", "memory", "serve"]}

    Run ``particles db init`` against the store first: the server never
    creates or migrates the store it opens, and refuses to start (exit 2) on
    one without this install's schema, printing the command that fixes it.

    Args:
        store: Store handle to bind. Defaults to the default store. Writes
            additionally require the store to be listed in
            ``mcp.write.enabled_stores`` (default-deny); the write
            tools stay visible either way and refuse with an actionable
            message when it is not.
    """
    from particles.config import get_config
    from particles.egress import UncoveredEventLoop
    from particles.mcp.memory_compat import main as serve_main

    # The facade opens the local store even when a remote engine is
    # configured, so the store rule applies regardless (security review R11).
    prepare_stdio_server_store(store or DEFAULT_STORE, local_store=True)
    if store is None:
        # With no --store the write path names the sole allowlisted store, so
        # that store meets the same rule before serving starts (security
        # review 2026-10-30-1, AB31).
        allowed = get_config().mcp.write.enabled_stores
        if len(allowed) == 1 and allowed[0] != DEFAULT_STORE:
            prepare_stdio_server_store(allowed[0], local_store=True)
            run(_refuse_a_store_this_install_cannot_serve(allowed[0]))
    run(_refuse_a_store_this_install_cannot_serve(store or DEFAULT_STORE))
    try:
        serve_main(store)
    except UncoveredEventLoop as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


@memory_app.command("tools")
def memory_tools_cmd(
    output_format: str = typer.Option(
        "json", "--format", help='Output format: "json" (default) or "text".'
    ),
) -> None:
    """Print the façade's tool surface: name, title, schemas, annotations.

    The debugging sibling of ``particles mcp tools``, and the generator for
    ``tests/mcp/memory-tool-schema.json``. That golden is what turns a parity
    regression into a failed build instead of a broken agent.

    Args:
        output_format: ``json`` (default) or ``text`` for a one-line summary.
    """
    import json

    from particles.mcp.memory_compat.server import tool_surface

    surface = tool_surface()

    if output_format == "text":
        for entry in surface:
            typer.echo(str(entry["name"]))
            description = str(entry["description"] or "")
            typer.echo(f"  {description.splitlines()[0] if description else ''}")
        return

    typer.echo(json.dumps(surface, indent=2, sort_keys=True))


@memory_app.command("sweep-owner-lift")
def sweep_owner_lift_cmd(
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle to sweep."),
    target: list[str] = typer.Option(
        [],
        "--target",
        help=(
            "Particle id of a belief that must STAY in the head; repeatable. Pass the "
            "beliefs your utility lift was calibrated to surface; the third criterion "
            " is that adding aboutness does not push them out. Same id "
            "forms as `sweep-rank-lift`."
        ),
    ),
    head: list[int] = typer.Option(
        [],
        "--head",
        help=(
            "A rendered head size N to evaluate; repeatable. Defaults to the digest's "
            "mcp.recall.digest_max_beliefs."
        ),
    ),
    grid_max: float = typer.Option(
        DEFAULT_GRID_MAX, "--grid-max", help="Largest omega to evaluate."
    ),
    grid_steps: int = typer.Option(
        DEFAULT_GRID_STEPS,
        "--grid-steps",
        help="Non-zero grid points; band edges resolve to one step.",
    ),
    min_owner_in_head: int = typer.Option(
        1,
        "--min-owner",
        help="Viewer beliefs the head must hold for an omega to pass (criterion 1).",
    ),
    max_owner_share: float = typer.Option(
        DEFAULT_MAX_OWNER_SHARE,
        "--max-owner-share",
        help=(
            "Largest fraction of the head the viewer cohort may occupy (criterion 2). "
            "This is the quantity to calibrate against: A(p) is a flat step, so omega "
            "behaves as a threshold over the whole cohort rather than a graded lift."
        ),
    ),
    project: str | None = typer.Option(
        None,
        "--project",
        metavar="KEY",
        help=(
            "Rank the head a session in this project sees: global beliefs plus the "
            "project's own (gate B). `.` means the current directory's project."
        ),
    ),
    format_: str = typer.Option(
        "markdown", "--format", help="Output format: markdown (default) or json."
    ),
    verbose: bool = VERBOSE_OPTION,
    debug: bool = DEBUG_OPTION,
    quiet: bool = QUIET_OPTION,
    progress: bool | None = PROGRESS_OPTION,
) -> None:
    """Sweep the owner-relevance rank-lift and report its band.

    Read-only: no writes, no LLM calls, no embeddings. `ω`
    (`owner_lens.rank_lift`) is store-specific and deliberately ships `0.0`
    (inert); this is the harness for choosing it. Unlike the utility lift, `ω`
    multiplies a flat 0/1 indicator, so it acts as a *threshold* over the whole
    viewer cohort: below it nothing moves, above it every belief about the
    viewer arrives in the head at once. The report is therefore keyed on the
    cohort's **share of the head**, and the utility `λ` in force is held fixed
    so the non-regression criterion is measured against the head utility has
    already shaped.
    """
    refuse_remote_sync("memory sweep-owner-lift")
    configure_output(verbose, debug, quiet, progress)
    if format_ not in _FORMATS:
        typer.echo(f"Error: --format must be one of: {', '.join(_FORMATS)}.", err=True)
        raise typer.Exit(2)
    if grid_max <= 0.0:
        typer.echo("Error: --grid-max must be greater than 0.", err=True)
        raise typer.Exit(2)
    if grid_steps < 1:
        typer.echo("Error: --grid-steps must be at least 1.", err=True)
        raise typer.Exit(2)
    if not 0.0 < max_owner_share <= 1.0:
        typer.echo("Error: --max-owner-share must be in (0, 1].", err=True)
        raise typer.Exit(2)
    if min_owner_in_head < 1:
        typer.echo("Error: --min-owner must be at least 1.", err=True)
        raise typer.Exit(2)
    if any(n < 1 for n in head):
        typer.echo("Error: --head must be at least 1.", err=True)
        raise typer.Exit(2)
    run(
        _sweep_owner_lift(
            store=store,
            targets=list(target),
            heads=list(head),
            grid_max=grid_max,
            grid_steps=grid_steps,
            min_owner_in_head=min_owner_in_head,
            max_owner_share=max_owner_share,
            fmt=format_,
            project=_resolve_key_argument(project) if project else None,
        )
    )


async def _sweep_owner_lift(
    *,
    store: str,
    targets: list[str],
    heads: list[int],
    grid_max: float,
    grid_steps: int,
    min_owner_in_head: int,
    max_owner_share: float,
    fmt: str,
    project: str | None = None,
) -> None:
    import json

    from particles.config import get_config
    from particles.operations.utility_sweep import (
        head_population,
        render_owner_rank_lift_sweep,
        sweep_store_owner_rank_lift,
    )

    if not heads:
        digest_cap = get_config().mcp.recall.digest_max_beliefs
        heads = [digest_cap] if digest_cap > 0 else [60]

    async with session_scope(store) as session:
        target_ids = await _resolve_target_ids(
            session,
            targets,
            store=store,
            active_only_note=(
                "The sweep ranks ACTIVE beliefs only, so a non-ACTIVE target can never "
                "stay in the head."
            ),
        )
        population, scope_note = await head_population(session, project)
        sweep = await sweep_store_owner_rank_lift(
            session,
            head_sizes=heads,
            target_ids=target_ids,
            grid_max=grid_max,
            grid_steps=grid_steps,
            min_owner_in_head=min_owner_in_head,
            max_owner_share=max_owner_share,
            particles=population,
        )

    if fmt == "json":
        typer.echo(
            json.dumps(
                {
                    "observer": scope_note.model_dump() if scope_note else None,
                    "scored": sweep.scored,
                    "owner_population": sweep.owner_population,
                    "configured_rank_lift": sweep.configured_rank_lift,
                    "configured_admissible": sweep.configured_admissible,
                    "intersection": {
                        "low": sweep.intersection.low,
                        "high": sweep.intersection.high,
                        "contiguous": sweep.intersection.contiguous,
                    },
                    "bands": [
                        {
                            "head_size": n,
                            "low": band.low,
                            "high": band.high,
                            "contiguous": band.contiguous,
                        }
                        for n, band in sweep.bands
                    ],
                    "points": [
                        {
                            "rank_lift": point.rank_lift,
                            "target_ranks": dict(point.heads[0].target_ranks),
                            "heads": [
                                {
                                    "head_size": h.head_size,
                                    "owner_in_head": h.owner_in_head,
                                    "owner_share": h.owner_share,
                                    "admissible": h.admissible,
                                }
                                for h in point.heads
                            ],
                        }
                        for point in sweep.points
                    ],
                },
                indent=2,
            )
        )
        return
    _echo_sweep_scope(scope_note)
    typer.echo(render_owner_rank_lift_sweep(sweep))


@memory_app.command("purge-questions")
def purge_questions_cmd(
    before: str = typer.Option(
        ...,
        "--before",
        metavar="DATE",
        help=(
            "Remove the question text of every result served before this ISO-8601 date "
            "or datetime (a bare date means the start of that day, UTC)."
        ),
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report how many questions would go; remove nothing."
    ),
    yes: bool = typer.Option(False, "--yes", help="Remove without asking."),
    store: str = typer.Option(DEFAULT_STORE, "--store", help="Store handle."),
) -> None:
    """Remove kept question text from the served-results record.

    Under `served_results.questions: text` the store keeps the question behind
    each recorded query result, with credentials masked. Names of people or
    clients are not masked. This command deletes the question text of results
    served before DATE and records one event with the date and the count. The
    served rows stay whole: which beliefs were served, when, and to which
    project is not removed. The deletion cannot be undone.
    """
    refuse_remote_sync("memory purge-questions")
    try:
        cutoff = datetime.fromisoformat(before)
    except ValueError:
        terminal_echo(
            f"Invalid --before value {before!r}: expected an ISO-8601 date or datetime "
            "(e.g. 2026-10-01).",
            err=True,
        )
        raise typer.Exit(2) from None
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=UTC)
    run(_purge_questions(cutoff, dry_run=dry_run, yes=yes, store=store))


async def _purge_questions(cutoff: datetime, *, dry_run: bool, yes: bool, store: str) -> None:
    from particles.operations.served_results import purge_questions
    from particles.store.session_exposure_store import count_served_questions

    async with session_scope(store) as session:
        pending = await count_served_questions(session, cutoff)
    day = cutoff.astimezone(UTC).date().isoformat()
    if dry_run or not pending:
        terminal_echo(f"{pending} kept question(s) were served before {day}. Nothing removed.")
        return
    if not yes and not confirm(
        f"Remove the text of {pending} question(s) served before {day}? This cannot be undone."
    ):
        terminal_echo("Nothing removed.")
        raise typer.Exit(1)
    async with session_scope(store, write=True) as session:
        removed = await purge_questions(session, before=cutoff, actor="cli:memory-purge-questions")
        await session.commit()
    terminal_echo(f"Removed the text of {removed} question(s) served before {day}.")
