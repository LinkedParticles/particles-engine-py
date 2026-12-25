# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""subjects command — manage canonical real-world entities.

This is a single Typer command with manual action dispatch via a positional
argument (list, search, show, alias, merge, confirm, unlink, split, delete,
gc, set-class, fill-classes, fix-labels, find-duplicates, relink-gated,
rebuild-aliases, fold-artifacts) — Typer sub-Typer
style would be more idiomatic but the current shape is preserved for
backwards compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

from particles.api.cli import app, run
from particles.api.cli._progress import confirm
from particles.api.cli._terminal import terminal_echo, terminal_field
from particles.core.schema import Subject
from particles.db import session_scope

if TYPE_CHECKING:
    from particles.api.client.base import Backend
    from particles.core.subject_class import SubjectClassReading
    from particles.operations.artifact_fold import FoldReport
    from particles.operations.subject_provisional import BackfillReport, ProvisionalEntry
    from particles.operations.subject_relink import RelinkReport
    from particles.operations.work_fold import WorkFoldReport
    from particles.store.subject_store import AliasIndexDrift

# (b): subjects actions with no engine endpoint. They refuse in
# remote mode (per-action, inside ``subjects_cmd``) rather than silently
# hitting the local store. The endpoint-backed actions (list / search / show /
# alias / merge / split) route through the backend instead.
_SUBJECTS_LOCAL_ONLY = frozenset(
    {
        "set-class",
        "fill-classes",
        "delete",
        "gc",
        "prune-empty",
        "confirm",
        "unlink",
        "fix-labels",
        "find-duplicates",
        "relink-gated",
        "rebuild-aliases",
        "fold-artifacts",
        "fold-work-ids",
        "provisional-backfill",
    }
)


def _provisional_note(subject: Subject) -> str:
    """`` (provisional: P)`` for a provisional Subject, empty for a confirmed one."""
    mark = getattr(subject, "provisional", None)
    if mark is None:
        return ""
    shared = f", shared by {terminal_field(mark.shared_by)}" if mark.shared_by else ""
    return f"  (provisional: {terminal_field(mark.principal)}{shared})"


@app.command("subjects")
def subjects_cmd(
    action: str = typer.Argument(
        "list",
        help=(
            "Action: list, search, show, alias, accept, confirm, unlink, merge, split, "
            "delete, gc, set-class, fill-classes, fix-labels, find-duplicates, relink-gated, "
            "rebuild-aliases, fold-artifacts, fold-work-ids, provisional-backfill"
        ),
    ),
    rest: list[str] | None = typer.Argument(None, help="Arguments for the chosen action"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview merge/split/gc without committing"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="merge only: skip the confirmation prompt"),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help=(
            "fill-classes only: refetch every linked item's class and every class label,"
            " whatever its age, under the per-run cap"
        ),
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="delete only: remove a non-phantom subject (one with ACTIVE particles)",
    ),
    phantoms_only: bool = typer.Option(
        False,
        "--phantoms-only",
        help="list only: restrict to phantom subjects (zero ACTIVE particles)",
    ),
    provisional: bool = typer.Option(
        False,
        "--provisional",
        help=(
            "list only: the provisional Subjects agent principals minted, oldest first,"
            " each with any confirmed Subject that holds its name"
        ),
    ),
    order: str = typer.Option(
        "name",
        "--order",
        help=("list only: 'name' (alphabetical) or 'degree' (most ACTIVE linked particles first)"),
    ),
    particle: list[str] | None = typer.Option(
        None,
        "--particle",
        "-p",
        help="Particle ID to split off from the source (split only; repeat for multiple)",
    ),
    new_name: str | None = typer.Option(
        None,
        "--new-name",
        help="Approximate name for the new Subject (split only). Canonicalised via the resolver.",
    ),
    new_external_id: str | None = typer.Option(
        None,
        "--new-external-id",
        help=(
            "Authoritative external identifier for the new Subject (split only), "
            "e.g. wikidata:Q30297735. Skips resolver search; pulls metadata directly."
        ),
    ),
    apply: bool = typer.Option(
        False,
        "--apply",
        help=(
            "relink-gated and fold-artifacts only: write the links or merges."
            " Without it the run only reports."
        ),
    ),
    tier: list[int] | None = typer.Option(
        None,
        "--tier",
        help=(
            "relink-gated only: a recovery tier to use (1 record, 2 structured claim, "
            "3 backticks). Repeat for several. Default: subject_gate.relink_tiers."
        ),
    ),
    sample: int = typer.Option(
        0,
        "--sample",
        min=0,
        help="relink-gated only: print this many planned relinks, for a precision check.",
    ),
    seed: int = typer.Option(
        0, "--seed", help="relink-gated only: the seed that picks the --sample relinks."
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help=(
            "rebuild-aliases only: report how the alias index differs from a rebuild,"
            " change nothing, and exit 1 when it does."
        ),
    ),
    namespace: str | None = typer.Option(
        None,
        "--namespace",
        help=(
            "fold-artifacts and fold-work-ids: the project key to fold. Defaults to the"
            " key of the --repo checkout."
        ),
    ),
    repo: Path | None = typer.Option(
        None,
        "--repo",
        help=(
            "fold-artifacts and fold-work-ids: a git checkout of the project."
            " fold-artifacts reads its file list (without it only absolute paths fold);"
            " fold-work-ids reads its origin, tags and commits."
        ),
    ),
    undo: str | None = typer.Option(
        None,
        "--undo",
        help=(
            "fold-artifacts and fold-work-ids: reverse the fold step that recorded this event id."
        ),
    ),
    retire: bool = typer.Option(
        False,
        "--retire",
        help=(
            "fold-work-ids only: also list (and with --apply, delete) the commit, branch"
            " and task-id Subjects. Each deletion is undoable from its event."
        ),
    ),
    tags_file: Path | None = typer.Option(
        None,
        "--tags",
        help=(
            "fold-work-ids only: a file of the repository's tags, one per line"
            " (`git tag -l`), when no --repo checkout is at hand."
        ),
    ),
    commits_file: Path | None = typer.Option(
        None,
        "--commits",
        help=(
            "fold-work-ids only: a file of the repository's full commit ids, one per"
            " line (`git rev-list --all`), when no --repo checkout is at hand."
        ),
    ),
) -> None:
    """Manage subjects (canonical real-world entities).

    \b
        particles subjects list [--order name|degree] [--phantoms-only]
        particles subjects list --provisional
        particles subjects search QUERY
        particles subjects show ID|NAME
        particles subjects alias ID NAME [NAME ...]
        particles subjects accept SUBJECT_ID
        particles subjects provisional-backfill [--dry-run]
        particles subjects confirm SUBJECT_ID NAMESPACE:ID
        particles subjects unlink SUBJECT_ID NAMESPACE:ID
        particles subjects merge SOURCE_ID [SOURCE_ID ...] TARGET_ID [--dry-run] [--yes]
        particles subjects delete SUBJECT_ID [--force]
        particles subjects gc [--dry-run]          (alias: prune-empty)
        particles subjects set-class SUBJECT_ID CLASS   (e.g. nmo:NumismaticObject)
        particles subjects fill-classes [--refresh] [--dry-run]
        particles subjects split SOURCE_ID --particle PID [--particle PID ...] \\
            (--new-name "Applied Optoelectronics" | --new-external-id wikidata:Q30297735) \\
            [--dry-run]
        particles subjects relink-gated [--tier N ...] [--sample N --seed S] [--apply]
        particles subjects rebuild-aliases [--check]
        particles subjects fold-artifacts [--repo DIR] [--namespace KEY] [--apply]
        particles subjects fold-artifacts --undo EVENT_ID
        particles subjects fold-work-ids --namespace KEY [--repo DIR | --tags F --commits F]
            [--retire] [--apply]
        particles subjects fold-work-ids --undo EVENT_ID
    """
    args = rest or []

    from particles.api.client import get_backend

    backend = get_backend()
    # route or refuse: no-endpoint actions fail loud in remote
    # mode; the endpoint-backed ones below route through the backend.
    if action in _SUBJECTS_LOCAL_ONLY:
        from particles.api.cli._remote import refuse_remote_sync

        refuse_remote_sync(f"subjects {action}")

    if action == "list" and provisional:
        from particles.api.cli._remote import refuse_remote_sync

        refuse_remote_sync("subjects list --provisional")
        _print_provisional(run(_list_provisional()))

    elif action == "list":
        if phantoms_only:
            # Phantom detection has no engine endpoint — local-only.
            from particles.api.cli._remote import refuse_remote_sync

            refuse_remote_sync("subjects list --phantoms-only")
            subjects = run(_list_phantom_subjects())
        else:
            if order not in ("name", "degree"):
                terminal_echo("--order must be 'name' or 'degree'.", err=True)
                raise typer.Exit(code=1)
            subjects = run(backend.subjects_list(order="degree" if order == "degree" else "name"))
        if not subjects:
            terminal_echo("No phantom subjects found." if phantoms_only else "No subjects found.")
            return
        # Phantom markers need per-subject particle counts (no endpoint), so they
        # render local-only and degrade in remote mode.
        counts = {} if backend.remote else run(_subject_particle_counts([s.id for s in subjects]))
        for s in subjects:
            ext = terminal_field(", ".join(f"{r.namespace}:{r.id}" for r in s.external_ids))
            phantom = "  (phantom)" if (not backend.remote and counts.get(s.id, 0) == 0) else ""
            terminal_echo(
                f"  {s.id[:8]}…  {terminal_field(s.canonical_name)}"
                + (f"  [{ext}]" if ext else "")
                + phantom
                + _provisional_note(s)
            )

    elif action == "search":
        if not args:
            terminal_echo("Provide a search query.", err=True)
            raise typer.Exit(1)
        subjects = run(backend.subjects_search(args[0]))
        needle = args[0].lower()
        for s in subjects:
            ext = terminal_field(", ".join(f"{r.namespace}:{r.id}" for r in s.external_ids))
            # Name the alias that matched when the canonical name did not.
            via = (
                ""
                if needle in s.canonical_name.lower()
                else next(
                    (f"  (alias: {terminal_field(a)})" for a in s.aliases if needle in a.lower()),
                    "",
                )
            )
            terminal_echo(
                f"  {s.id[:8]}…  {terminal_field(s.canonical_name)}{via}"
                + (f"  [{ext}]" if ext else "")
                + _provisional_note(s)
            )
        if not subjects:
            terminal_echo(f"No subjects matching '{args[0]}'.")

    elif action == "show":
        if not args:
            terminal_echo("Provide a subject ID or name.", err=True)
            raise typer.Exit(1)
        try:
            subject = run(backend.subject_show(args[0], by_name=True))
        except ValueError as exc:
            terminal_echo(str(exc), err=True)
            raise typer.Exit(1) from None
        if subject is None:
            terminal_echo(f"No subject matches {args[0]!r} by ID, ID prefix, or name.", err=True)
            raise typer.Exit(1)
        terminal_echo(f"ID:          {subject.id}")
        terminal_echo(f"Name:        {terminal_field(subject.canonical_name)}")
        if subject.description:
            terminal_echo(f"Description: {terminal_field(subject.description)}")
        if subject.aliases:
            terminal_echo(f"Aliases:     {', '.join(terminal_field(a) for a in subject.aliases)}")
        for ref in subject.external_ids:
            line = f"{ref.namespace}:{ref.id}" + (f"  {ref.uri}" if ref.uri else "")
            terminal_echo(f"External:    {terminal_field(line)}")
        for line in _class_lines(backend, subject):
            terminal_echo(line)
        if (mark := getattr(subject, "provisional", None)) is not None:
            shared = f", shared by {terminal_field(mark.shared_by)}" if mark.shared_by else ""
            terminal_echo(f"Provisional: {terminal_field(mark.principal)}{shared}")
            terminal_echo(
                "             Only agent principals resolve this name to it;"
                " `subjects accept` confirms it."
            )

    elif action == "accept":
        if len(args) != 1:
            terminal_echo("Usage: subjects accept SUBJECT_ID", err=True)
            raise typer.Exit(1)
        try:
            accepted = run(backend.subject_accept(args[0]))
        except ValueError as exc:
            terminal_echo(str(exc), err=True)
            raise typer.Exit(1) from None
        label = f"{accepted.subject.id[:8]}… ({terminal_field(accepted.subject.canonical_name)})"
        if accepted.accepted:
            terminal_echo(f"Accepted {label}: every resolution of its name now reaches it.")
        else:
            terminal_echo(f"{label} was already confirmed; nothing changed.")

    elif action == "provisional-backfill":
        _print_backfill(run(_provisional_backfill(dry_run=dry_run)))

    elif action == "alias":
        if len(args) < 2:
            terminal_echo("Usage: subjects alias SUBJECT_ID NAME [NAME ...]", err=True)
            raise typer.Exit(1)
        subject_id, new_aliases = args[0], args[1:]
        try:
            alias_outcome = run(backend.subject_alias(subject_id, new_aliases))
        except ValueError as exc:
            terminal_echo(str(exc), err=True)
            raise typer.Exit(1) from exc
        subject, added = alias_outcome.subject, alias_outcome.added
        ext = ", ".join(f"{r.namespace}:{r.id}" for r in subject.external_ids)
        terminal_echo(
            f"  {subject.id[:8]}…  {terminal_field(subject.canonical_name)}"
            + (f"  [{ext}]" if ext else "")
        )
        if added:
            for a in added:
                terminal_echo(f"  + alias: {terminal_field(a)}")
        else:
            terminal_echo("  (no new aliases — all names already present)")

    elif action == "fix-labels":
        fixed, skipped, repaired, cleared = run(_fix_subject_labels())
        terminal_echo(f"Fixed: {fixed}  Skipped (no label found): {skipped}")
        terminal_echo(
            f"Label cache: {repaired} repaired, {cleared} cleared"
            " (Wikidata unreachable; re-fetched on next use)"
        )
        if repaired or cleared:
            terminal_echo(
                "Wikidata snapshots extracted while those labels were cached may have"
                " dropped statements; re-extract them with"
                " `particles reindex --extractor-id wikidata-extractor`."
            )

    elif action == "relink-gated":
        if tier is not None and any(t not in (1, 2, 3) for t in tier):
            terminal_echo("--tier must be 1, 2 or 3.", err=True)
            raise typer.Exit(1)
        report = run(_relink_gated(apply=apply, tiers=tier, sample=sample, seed=seed))
        _print_relink_report(report)

    elif action == "rebuild-aliases":
        _rebuild_aliases(check=check)

    elif action == "fold-artifacts":
        _fold_artifacts(namespace=namespace, repo=repo, apply=apply, undo=undo)

    elif action == "fold-work-ids":
        _fold_work_ids(
            namespace=namespace,
            repo=repo,
            tags_file=tags_file,
            commits_file=commits_file,
            retire=retire,
            apply=apply,
            undo=undo,
        )

    elif action == "find-duplicates":
        pairs = run(_find_duplicate_subjects())
        if pairs is None:
            terminal_echo("Embedding model unavailable; cannot compute name similarity.", err=True)
            raise typer.Exit(1)
        if not pairs:
            terminal_echo("No candidate-duplicate subjects found.")
            return
        terminal_echo(f"{len(pairs)} candidate-duplicate pair(s) (review, then `subjects merge`):")
        for s_a, s_b, sim in pairs:
            terminal_echo(
                f"  {sim:.3f}  {s_a.id[:8]}… {terminal_field(s_a.canonical_name)}"
                f"  ~  {s_b.id[:8]}… {terminal_field(s_b.canonical_name)}"
            )

    elif action == "merge":
        if len(args) < 2:
            terminal_echo(
                "Usage: subjects merge SOURCE_ID [SOURCE_ID ...] TARGET_ID [--dry-run] [--yes]",
                err=True,
            )
            raise typer.Exit(1)
        _merge_subjects(backend, args[:-1], args[-1], dry_run=dry_run, yes=yes)

    elif action == "delete":
        if not args:
            terminal_echo("Usage: subjects delete SUBJECT_ID [--force]", err=True)
            raise typer.Exit(1)
        subject = _subject_by_id(backend, args[0])
        if subject is None:
            terminal_echo(f"Subject {args[0]!r} not found.", err=True)
            raise typer.Exit(1)
        active = run(_subject_particle_counts([subject.id]))[subject.id]
        if active > 0 and not force:
            terminal_echo(
                f"Refusing to delete {subject.id[:8]}… ({terminal_field(subject.canonical_name)}): "
                f"it has {active} ACTIVE particle(s). It is not a phantom. Re-link or "
                f"retract them first, or pass --force to delete anyway.",
                err=True,
            )
            raise typer.Exit(1)
        detached = run(_delete_subject(subject.id))
        terminal_echo(f"Deleted {subject.id[:8]}… ({terminal_field(subject.canonical_name)}).")
        if detached:
            terminal_echo(f"  Detached from {detached} particle(s).")

    elif action in ("gc", "prune-empty"):
        # : sweep every phantom subject (zero ACTIVE CLAIM
        # particles, the same definition as `list --phantoms-only` and the
        # `delete` guard). Useful after split/merge churn leaves stragglers.
        pruned, detached = run(_gc_phantom_subjects(dry_run=dry_run))
        if not pruned:
            terminal_echo("No phantom subjects to prune.")
            return
        terminal_echo(f"{'Would prune' if dry_run else 'Pruned'} {len(pruned)} phantom subject(s):")
        for s in pruned:
            terminal_echo(f"  {s.id[:8]}…  {terminal_field(s.canonical_name)}")
        if dry_run:
            terminal_echo("  (no changes made)")
        elif detached:
            terminal_echo(f"  Detached from {detached} non-active particle(s).")

    elif action == "set-class":
        # : operator override of the resolver's Nomisma class.
        if len(args) < 2:
            terminal_echo(
                "Usage: subjects set-class SUBJECT_ID CLASS (e.g. nmo:NumismaticObject)",
                err=True,
            )
            raise typer.Exit(1)
        subject_id, new_class = args[0], args[1]
        if not new_class.strip():
            terminal_echo("CLASS must be a non-empty value (e.g. nmo:Material).", err=True)
            raise typer.Exit(1)
        subject = _subject_by_id(backend, subject_id)
        if subject is None:
            terminal_echo(f"Subject {subject_id!r} not found.", err=True)
            raise typer.Exit(1)
        updated, previous = run(_set_subject_class_command(subject.id, new_class))
        if previous == new_class:
            terminal_echo(
                f"  {updated.id[:8]}… ({terminal_field(updated.canonical_name)}) already classed "
                f"{new_class} — no change."
            )
        else:
            prev_label = previous if previous is not None else "(unset)"
            terminal_echo(
                f"Reclassified {updated.id[:8]}… ({terminal_field(updated.canonical_name)}): "
                f"{prev_label} → {new_class}"
            )
            terminal_echo("  Re-export to apply the matching exporter template.")

    elif action == "fill-classes":
        # fetch the Wikidata class rows that are missing or past
        # their refetch age, and the labels of class items, under the per-run
        # cap; then print the class coverage (§8). --dry-run fetches nothing.
        run(_fill_classes_command(refresh=refresh, dry_run=dry_run))

    elif action == "confirm":
        if len(args) < 2:
            terminal_echo("Usage: subjects confirm SUBJECT_ID NAMESPACE:ID", err=True)
            raise typer.Exit(1)
        subject_id, ref_label = args[0], args[1]
        if ":" not in ref_label:
            terminal_echo("NAMESPACE:ID must contain a colon (e.g. wikidata:Q47462183).", err=True)
            raise typer.Exit(1)
        namespace, ref_id = ref_label.split(":", 1)
        subject = _subject_by_id(backend, subject_id)
        if subject is None:
            terminal_echo(f"Subject {subject_id!r} not found.", err=True)
            raise typer.Exit(1)
        ok = run(_confirm_subject_link(subject.id, namespace, ref_id))
        if not ok:
            terminal_echo(
                f"No {namespace}:{ref_id} link found on {terminal_field(subject.canonical_name)}.",
                err=True,
            )
            raise typer.Exit(1)
        terminal_echo(
            f"Confirmed {namespace}:{ref_id} on {subject.id[:8]}… ("
            f"{terminal_field(subject.canonical_name)})."
        )
        terminal_echo("  Confidence set to 1.0 — re-export to update Obsidian notes.")

    elif action == "unlink":
        if len(args) < 2:
            terminal_echo("Usage: subjects unlink SUBJECT_ID NAMESPACE:ID", err=True)
            raise typer.Exit(1)
        subject_id, ref_label = args[0], args[1]
        if ":" not in ref_label:
            terminal_echo("NAMESPACE:ID must contain a colon (e.g. wikidata:Q37230).", err=True)
            raise typer.Exit(1)
        namespace, ref_id = ref_label.split(":", 1)
        subject = _subject_by_id(backend, subject_id)
        if subject is None:
            terminal_echo(f"Subject {subject_id!r} not found.", err=True)
            raise typer.Exit(1)
        ok = run(_unlink_subject_ref(subject.id, namespace, ref_id))
        if not ok:
            terminal_echo(
                f"No {namespace}:{ref_id} link found on {terminal_field(subject.canonical_name)}.",
                err=True,
            )
            raise typer.Exit(1)
        terminal_echo(
            f"Removed {namespace}:{ref_id} from {subject.id[:8]}… ("
            f"{terminal_field(subject.canonical_name)})."
        )
        terminal_echo(
            "  Subject and its particles are unchanged; re-export to drop the "
            "stale link from Obsidian notes."
        )

    elif action == "split":
        # re-link some particles off a source Subject onto a new
        # one created via the resolver (either by-name lookup or by-ID).
        if not args:
            terminal_echo(
                "Usage: subjects split SOURCE_ID --particle PID [--particle PID ...] "
                "(--new-name NAME | --new-external-id NS:ID) [--dry-run]",
                err=True,
            )
            raise typer.Exit(1)
        source_id_arg = args[0]
        particle_ids = list(particle or [])
        if not particle_ids:
            terminal_echo("subjects split requires at least one --particle PID.", err=True)
            raise typer.Exit(1)
        if not new_name and not new_external_id:
            terminal_echo(
                "subjects split requires --new-name or --new-external-id.",
                err=True,
            )
            raise typer.Exit(1)
        source = _subject_by_id(backend, source_id_arg)
        if source is None:
            terminal_echo(f"Source subject {source_id_arg!r} not found.", err=True)
            raise typer.Exit(1)
        try:
            split_outcome = run(
                backend.subject_split(
                    source_id=source.id,
                    particle_ids=particle_ids,
                    new_name=new_name,
                    new_external_id=new_external_id,
                    dry_run=dry_run,
                )
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        new_subject = split_outcome.new_subject
        split_relinked = split_outcome.relinked_particle_ids
        not_bound = split_outcome.not_bound_particle_ids
        if dry_run:
            terminal_echo(
                f"Dry run: would split {len(split_relinked)} particle(s) off "
                f"{source.id[:8]}… ({terminal_field(source.canonical_name)})"
            )
            terminal_echo(
                f"  New subject: {terminal_field(new_subject.canonical_name)}"
                + (
                    f"  [{', '.join(f'{r.namespace}:{r.id}' for r in new_subject.external_ids)}]"
                    if new_subject.external_ids
                    else ""
                )
            )
            if new_subject.subject_class:
                terminal_echo(f"  Class: {terminal_field(new_subject.subject_class)}")
            if not_bound:
                terminal_echo(
                    f"  Warning: {len(not_bound)} particle(s) were not bound to source; skipped:"
                )
                for pid in not_bound:
                    terminal_echo(f"    {pid[:8]}…")
            terminal_echo("  (no changes made)")
            return
        terminal_echo(
            f"Split {len(split_relinked)} particle(s) off {source.id[:8]}…"
            f" ({terminal_field(source.canonical_name)})"
        )
        terminal_echo(
            f"  → {new_subject.id[:8]}… ({terminal_field(new_subject.canonical_name)})"
            + (
                f"  [{', '.join(f'{r.namespace}:{r.id}' for r in new_subject.external_ids)}]"
                if new_subject.external_ids
                else ""
            )
        )
        if not_bound:
            terminal_echo(
                f"  Skipped {len(not_bound)} particle(s) not bound to the source: "
                + ", ".join(pid[:8] + "…" for pid in not_bound)
            )
        terminal_echo(
            "  Next: re-export to render the corrected attribution; "
            "optionally re-lint for stale relation edges."
        )

    else:
        terminal_echo(
            f"Unknown action: {action}."
            " Use list, search, show, alias, accept, merge, split, delete, gc, set-class,"
            " fill-classes,"
            " confirm, unlink, fix-labels, find-duplicates, relink-gated, rebuild-aliases,"
            " fold-artifacts, or provisional-backfill.",
            err=True,
        )
        raise typer.Exit(1)


async def _list_provisional() -> list[ProvisionalEntry]:
    from particles.operations.subject_provisional import list_provisional

    async with session_scope() as session:
        return await list_provisional(session)


def _print_provisional(entries: list[ProvisionalEntry]) -> None:
    """The operator's queue of provisional Subjects."""
    if not entries:
        terminal_echo("No provisional subjects.")
        return
    terminal_echo(
        f"{len(entries)} provisional subject(s), oldest first"
        " (`subjects accept ID` confirms one, `subjects merge` folds one):"
    )
    for entry in entries:
        s, mark = entry.subject, entry.mark
        shared = f", shared by {terminal_field(mark.shared_by)}" if mark.shared_by else ""
        ext = ", ".join(f"{r.namespace}:{r.id}" for r in s.external_ids)
        terminal_echo(
            f"  {s.id[:8]}…  {terminal_field(s.canonical_name)}"
            + (f"  [{terminal_field(ext)}]" if ext else "")
            + f"  minted by {terminal_field(mark.principal)} {mark.minted_at:%Y-%m-%d}{shared}"
        )
        for held in entry.held_with:
            terminal_echo(
                f"      held beside confirmed {held.id[:8]}…  {terminal_field(held.canonical_name)}"
            )


def _agent_principals() -> set[str]:
    """The labels an agent principal writes under, reserved labels removed."""
    from particles.api import _keys
    from particles.config import get_config

    cfg = get_config().mcp
    labels = {cfg.write.asserter_identity, cfg.memory_compat.asserter_identity}
    try:
        records = list(_keys.all_keys().values())
    except _keys.KeyFileUnusable:
        records = []
    labels.update(r.principal for r in records if r.role is not _keys.Role.OPERATOR)
    return labels - _keys.reserved_principals()


async def _provisional_backfill(*, dry_run: bool) -> BackfillReport:
    from particles.operations.subject_provisional import backfill

    principals = _agent_principals()
    async with session_scope(write=not dry_run) as session:
        report = await backfill(session, agent_principals=principals, dry_run=dry_run)
        if not dry_run:
            await session.commit()
        return report


def _print_backfill(report: BackfillReport) -> None:
    """What the backfill marks and what it leaves confirmed, twenty of each."""
    verb = "Would mark" if report.dry_run else "Marked"
    terminal_echo(f"{verb} {len(report.marked)} subject(s) provisional (scoped to their minter):")
    for s in report.marked[:20]:
        terminal_echo(
            f"  {s.id[:8]}…  {terminal_field(s.canonical_name)}  ({terminal_field(s.asserted_by)})"
        )
    terminal_echo(
        f"{len(report.already_shared)} agent-minted subject(s) are already shared"
        " (another principal's claims, an external reference or an operator's act)"
        " and stay confirmed:"
    )
    for s in report.already_shared[:20]:
        terminal_echo(
            f"  {s.id[:8]}…  {terminal_field(s.canonical_name)}  ({terminal_field(s.asserted_by)})"
        )
    if report.dry_run:
        terminal_echo("  (no changes made)")


async def _relink_gated(
    *, apply: bool, tiers: list[int] | None, sample: int, seed: int
) -> RelinkReport:
    from particles.operations.subject_relink import (
        apply_gated_relink,
        build_report,
        plan_gated_relink,
    )

    async with session_scope() as session:
        plan = await plan_gated_relink(session, tiers=tiers)
        if not apply:
            return build_report(plan, sample=sample, seed=seed)
        result = await apply_gated_relink(session, plan, actor="cli:subjects-relink-gated")
        await session.commit()
        return build_report(plan, sample=sample, seed=seed, result=result)


def _subject_by_id(backend: Backend, ref: str) -> Subject | None:
    """The Subject an ID or ID prefix names, or ``None``.

    A prefix several Subjects share is refused with the backend's message and
    exit 1, on both transports, rather than escaping ``run()`` as a traceback.
    """
    try:
        return run(backend.subject_show(ref))
    except ValueError as exc:
        terminal_echo(str(exc), err=True)
        raise typer.Exit(1) from None


def _merge_subjects(
    backend: Backend, source_ids: list[str], target_id: str, *, dry_run: bool, yes: bool
) -> None:
    """Fold every source into the target after one preview and one confirmation."""
    try:
        plan = run(backend.subject_merge(source_ids, target_id, dry_run=True))
    except ValueError as exc:
        terminal_echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    target = plan.subject
    verb = "Would merge" if dry_run else "Merging"
    terminal_echo(
        f"{verb} {len(plan.sources)} subject(s) into {target.id[:8]}… "
        f"({terminal_field(target.canonical_name)}):"
    )
    for src in plan.sources:
        terminal_echo(
            f"  {src.subject_id[:8]}… {terminal_field(src.canonical_name)}"
            f"  ({src.particles_relinked} particle link(s))"
        )
        for ref in src.refs_carried:
            terminal_echo(f"    carries {ref} to the target")
        for ref in src.refs_withheld:
            # a ``work`` ref is withheld when the target is another change.
            why = (
                "the target is another change or release"
                if str(ref).startswith("work:")
                else "it names another project"
            )
            terminal_echo(f"    drops {ref}: {why}")
    if plan.aliases_added:
        terminal_echo(f"  Aliases to add: {', '.join(plan.aliases_added)}")
    terminal_echo(f"  Particle links to re-point: {plan.particles_relinked}")
    terminal_echo("  The source subjects are deleted. A merge cannot be undone.")
    if dry_run:
        terminal_echo("  (no changes made)")
        return
    if not yes:
        confirm(f"Merge {len(plan.sources)} subject(s)?", abort=True)

    # Re-plan inside the write: the store validates every source again, so a
    # source another session merged meanwhile refuses the whole merge.
    try:
        outcome = run(backend.subject_merge([s.subject_id for s in plan.sources], target.id))
    except ValueError as exc:
        terminal_echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    updated = outcome.subject
    terminal_echo(
        f"Merged {len(outcome.sources)} subject(s)"
        f" into {updated.id[:8]}… ({terminal_field(updated.canonical_name)})"
    )
    if outcome.aliases_added:
        terminal_echo(f"  Aliases added: {', '.join(outcome.aliases_added)}")
    terminal_echo(f"  Particles re-linked: {outcome.particles_relinked}")
    terminal_echo("  Source subjects deleted.")


def _print_relink_report(report: RelinkReport) -> None:
    tiers = ", ".join(str(t) for t in report.tiers)
    terminal_echo(f"Subjectless beliefs that owe a subject: {report.orphans}")
    terminal_echo(f"Recoverable with tiers {tiers}: {report.recoverable}")
    for t, n in report.by_tier.items():
        terminal_echo(f"  tier {t}: {n}")
    for cls, n in report.by_class.items():
        terminal_echo(f"  {cls}: {n} name(s)")
    terminal_echo(
        f"Withheld, no project key: {report.fail_closed_no_key}; "
        f"several projects: {report.fail_closed_several}; "
        f"nothing recoverable: {report.unrecovered}"
    )
    for item in report.sample:
        names = ", ".join(f"{n.name} [{n.token_class}, tier {n.tier}]" for n in item.names)
        terminal_echo(f"\n  {item.particle_id[:8]}…  {names}\n    {item.content}")
    if report.applied:
        terminal_echo(
            f"\nRelinked {report.relinked} belief(s) to {report.subjects} subject(s); "
            f"skipped {report.skipped}."
        )
    else:
        terminal_echo("\nNothing written. Re-run with --apply to link them.")


def _checkout_files(repo: Path) -> tuple[str, list[str]]:
    """The project key and tracked file list of the checkout at ``repo``.

    The key is the Claude Code adapter's for the checkout's repository root,
    so a linked worktree names its main checkout's project.
    """
    import os
    import subprocess

    from particles.api.cli._claude_code import claude_project_slug, repository_root
    from particles.url_safety import GIT_LOCAL_ARGS, local_git_env

    root = repository_root(repo.expanduser().absolute())
    try:
        done = subprocess.run(  # noqa: S603 — fixed argv, no shell
            ["git", *GIT_LOCAL_ARGS, "-C", str(repo), "ls-files", "-z"],  # noqa: S607
            capture_output=True,
            check=True,
            env=local_git_env(os.environ),
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        terminal_echo(f"Cannot list the files of {repo}: {exc}", err=True)
        raise typer.Exit(2) from exc
    files = [f for f in done.stdout.decode("utf-8", "replace").split("\0") if f]
    return claude_project_slug(root), files


def _fold_artifacts(
    *, namespace: str | None, repo: Path | None, apply: bool, undo: str | None
) -> None:
    """Fold a file's other spellings into its path Subject, or undo one fold."""
    from particles.operations.artifact_fold import build_fold_report, undo_fold

    if undo is not None:

        async def _undo() -> list[str]:
            async with session_scope(write=True) as session:
                moved = await undo_fold(session, undo)
                await session.commit()
                return moved

        try:
            moved = run(_undo())
        except ValueError as exc:
            terminal_echo(str(exc), err=True)
            raise typer.Exit(1) from exc
        terminal_echo(f"Undid fold {undo}: {len(moved)} particle link(s) moved back.")
        return

    files: list[str] | None = None
    if repo is not None:
        repo_key, files = _checkout_files(repo)
        if namespace is not None and namespace != repo_key:
            terminal_echo(
                f"--repo {repo} is project {repo_key}, not {namespace}; refusing to fold"
                " one project against another's files.",
                err=True,
            )
            raise typer.Exit(1)
        namespace = repo_key
    if namespace is None:
        terminal_echo(
            "Provide --repo DIR (or --namespace KEY to fold absolute paths only).", err=True
        )
        raise typer.Exit(1)

    async def _fold() -> FoldReport:
        async with session_scope(write=apply) as session:
            report = await build_fold_report(session, namespace, files, apply=apply)
            if apply:
                await session.commit()
            return report

    _print_fold_report(run(_fold()), applied=apply)


def _git_lines(repo: Path, *args: str) -> list[str]:
    """One git query's output lines, run as `_checkout_files` runs git."""
    import os
    import subprocess

    from particles.url_safety import GIT_LOCAL_ARGS, local_git_env

    done = subprocess.run(  # noqa: S603 — fixed argv, no shell
        ["git", *GIT_LOCAL_ARGS, "-C", str(repo), *args],  # noqa: S607
        capture_output=True,
        check=False,
        env=local_git_env(os.environ),
    )
    if done.returncode != 0:
        return []
    return [line for line in done.stdout.decode("utf-8", "replace").splitlines() if line]


def _origin_slug(url: str) -> str | None:
    """``Owner/repo`` from a GitHub remote URL (https or ssh), else ``None``."""
    import re

    m = re.search(r"github\.com[:/]([A-Za-z0-9][\w.-]*)/([A-Za-z0-9][\w.-]*?)(?:\.git)?/?$", url)
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _checkout_work_refs(repo: Path) -> tuple[str, str | None, list[str], list[str]]:
    """The checkout's project key, ``origin`` repository, tags and commit ids."""
    from particles.api.cli._claude_code import claude_project_slug, repository_root

    root = repository_root(repo.expanduser().absolute())
    tags = _git_lines(repo, "tag", "-l")
    commits = _git_lines(repo, "rev-list", "--all")
    if not commits:
        terminal_echo(f"Cannot list the commits of {repo}.", err=True)
        raise typer.Exit(2)
    origin = _git_lines(repo, "config", "--get", "remote.origin.url")
    return claude_project_slug(root), _origin_slug(origin[0]) if origin else None, tags, commits


def _read_lines(path: Path) -> list[str]:
    try:
        return [line.strip() for line in path.expanduser().read_text().splitlines() if line.strip()]
    except OSError as exc:
        terminal_echo(f"Cannot read {path}: {exc}", err=True)
        raise typer.Exit(2) from exc


def _fold_work_ids(
    *,
    namespace: str | None,
    repo: Path | None,
    tags_file: Path | None,
    commits_file: Path | None,
    retire: bool,
    apply: bool,
    undo: str | None,
) -> None:
    """Fold pull-request and release spellings; retire commits, branches, task ids."""
    from particles.operations.work_fold import (
        build_work_fold_report,
        checkout_repository,
        undo_step,
    )

    if undo is not None:

        async def _undo() -> str:
            async with session_scope(write=True) as session:
                said = await undo_step(session, undo)
                await session.commit()
                return said

        try:
            said = run(_undo())
        except ValueError as exc:
            terminal_echo(str(exc), err=True)
            raise typer.Exit(1) from exc
        terminal_echo(f"Undid {undo}: {said}.")
        return

    slug: str | None = None
    tags: list[str] | None = _read_lines(tags_file) if tags_file is not None else None
    commits: list[str] | None = _read_lines(commits_file) if commits_file is not None else None
    if repo is not None:
        repo_key, slug, repo_tags, repo_commits = _checkout_work_refs(repo)
        if namespace is not None and namespace != repo_key:
            terminal_echo(
                f"--repo {repo} is project {repo_key}, not {namespace}; refusing to fold"
                " one project against another's repository.",
                err=True,
            )
            raise typer.Exit(1)
        namespace = repo_key
        tags = repo_tags if tags is None else tags
        commits = repo_commits if commits is None else commits
    if namespace is None:
        terminal_echo("Provide --namespace KEY or --repo DIR.", err=True)
        raise typer.Exit(1)
    repository = checkout_repository(namespace, slug=slug, tags=tags, commits=commits)

    async def _fold() -> WorkFoldReport:
        async with session_scope(write=apply) as session:
            report = await build_work_fold_report(
                session, namespace, repository, retire=retire, apply=apply
            )
            if apply:
                await session.commit()
            return report

    _print_work_fold_report(run(_fold()), applied=apply, retire=retire)


def _print_work_fold_report(report: WorkFoldReport, *, applied: bool, retire: bool) -> None:
    from collections import Counter

    def _claims(subject_id: str) -> str:
        span = report.spans.get(subject_id)
        return f"{span.claims if span else 0} claims"

    plan = report.plan
    known = [
        "tags" if report.has_tags else "no tags",
        "commits" if report.has_commits else "no commits",
    ]
    terminal_echo(
        f"Project {report.namespace_key}: repository {report.repository or '(none)'}"
        f" ({', '.join(known)})."
    )
    for group in plan.groups:
        terminal_echo(
            f"  {group.placement.canonical_name}  <- {group.target_name}"
            f" [{_claims(group.target_id)}]" + (" (gains the identity)" if group.anchor else "")
        )
        for sid, name in zip(group.source_ids, group.source_names, strict=True):
            terminal_echo(f"      merges {name}  [{_claims(sid)}]")
    terminal_echo(f"\n{len(plan.groups)} identit(ies), {plan.merges} merge(s).")
    if retire:
        by_kind = Counter(r.kind.value for r in plan.retirements)
        terminal_echo(
            f"{len(plan.retirements)} Subject(s) to retire: "
            + (", ".join(f"{n} {k}" for k, n in sorted(by_kind.items())) or "none")
            + f", carrying {sum(r.active_claims for r in plan.retirements)} active claim link(s)."
        )
        for retirement in plan.retirements:
            terminal_echo(
                f"  retire {retirement.kind.value:7s} {retirement.name}"
                f"  [{retirement.active_claims} claims]"
            )
    if plan.refusals:
        terminal_echo(f"{len(plan.refusals)} left as they are:")
        for reason, n in Counter(r.reason.value for r in plan.refusals).most_common():
            terminal_echo(f"  {n:5d}  {reason}")
        for r in plan.refusals:
            terminal_echo(f"  {r.kind.value:7s} {r.name}: {r.reason.value}")
    if applied:
        terminal_echo(
            f"\nApplied {len(report.applied_events)} step(s). Undo one with"
            " `particles subjects fold-work-ids --undo EVENT_ID` (a group's merges before"
            " its identity)."
        )
    else:
        terminal_echo("\nNothing written. Re-run with --apply to fold them.")


def _print_fold_report(report: FoldReport, *, applied: bool) -> None:
    from collections import Counter

    def _span(subject_id: str) -> str:
        span = report.spans.get(subject_id)
        if span is None or span.first is None or span.last is None:
            return "0 claims"
        return f"{span.claims} claims, {span.first:%Y-%m-%d}..{span.last:%Y-%m-%d}"

    source = f"{report.repo_files} files in the checkout" if report.repo_files else "no checkout"
    terminal_echo(f"Project {report.namespace_key} ({source}).")
    for fold in report.folds:
        terminal_echo(
            f"  {fold.rule.value:8s} {fold.source_name}  [{_span(fold.source_id)}]"
            f"\n           -> {fold.target_path}  [{_span(fold.target_id)}]"
        )
    by_rule = Counter(f.rule.value for f in report.folds)
    terminal_echo(
        f"\n{len(report.folds)} fold(s): "
        + (", ".join(f"{n} {rule}" for rule, n in sorted(by_rule.items())) or "none")
    )
    if report.refusals:
        terminal_echo(f"{len(report.refusals)} left as they are:")
        for reason, n in Counter(r.reason.value for r in report.refusals).most_common():
            terminal_echo(f"  {n:5d}  {reason}")
        for r in report.refusals:
            terminal_echo(f"  {r.rule.value:8s} {r.name}: {r.reason.value}")
    if applied:
        terminal_echo(
            f"\nApplied {len(report.applied_events)} fold(s). Undo one with"
            " `particles subjects fold-artifacts --undo EVENT_ID`."
        )
    else:
        terminal_echo("\nNothing written. Re-run with --apply to merge them.")


def _rebuild_aliases(*, check: bool) -> None:
    """Rebuild the alias index from the recorded aliases, or report its drift."""
    from particles.store.subject_store import check_alias_index, rebuild_alias_index

    async def _check() -> AliasIndexDrift:
        async with session_scope() as session:
            return await check_alias_index(session)

    async def _rebuild() -> int:
        async with session_scope(write=True) as session:  # writer lock
            written = await rebuild_alias_index(session)
            await session.commit()
            return written

    if not check:
        terminal_echo(f"Alias index rebuilt: {run(_rebuild())} row(s).")
        return
    drift = run(_check())
    if drift.clean:
        terminal_echo("Alias index matches the recorded aliases.")
        return
    terminal_echo(
        f"Alias index differs from a rebuild: {drift.missing} missing, {drift.extra} extra,"
        f" {drift.orphaned} for deleted subjects, across {len(drift.subject_ids)} subject(s)."
        " Run `particles subjects rebuild-aliases` to repair it.",
        err=True,
    )
    for sid in drift.subject_ids[:20]:
        terminal_echo(f"  {sid}", err=True)
    raise typer.Exit(1)


async def _find_duplicate_subjects() -> list[tuple[Subject, Subject, float]] | None:
    """Return candidate-duplicate pairs, or None if the embedding model is absent."""
    from particles.config import get_config
    from particles.embeddings import get_embedding_model
    from particles.store.subject_store import find_duplicate_subjects

    if get_embedding_model() is None:
        return None
    threshold = get_config().subjects.find_duplicates_similarity_threshold
    async with session_scope() as session:
        return await find_duplicate_subjects(session, threshold=threshold)


async def _list_phantom_subjects() -> list[Subject]:
    from particles.store.subject_store import get_phantom_subjects

    async with session_scope() as session:
        return await get_phantom_subjects(session)


async def _subject_particle_counts(subject_ids: list[str]) -> dict[str, int]:
    from particles.store.subject_store import get_particle_count_for_subject

    async with session_scope() as session:
        return {sid: await get_particle_count_for_subject(session, sid) for sid in subject_ids}


async def _fix_subject_labels() -> tuple[int, int, int, int]:
    """Repair raw-id labels: subjects named by a QID, and poisoned cache rows.

    A subject whose canonical_name is a raw QID gets its fetched label. A
    ``wikidata_label_cache`` row whose label equals its own id (item or
    property) may be an outage's fallback persisted before, so it is
    re-fetched: a fetched label replaces it, and a failed fetch deletes it so
    the next extraction asks again. A row Wikidata confirms (an entity with no
    English label) is kept.

    Returns:
        (subjects fixed, subjects skipped, cache rows repaired, cache rows cleared).
    """
    import re as _re

    from sqlalchemy import delete as _delete
    from sqlalchemy import select as _select

    from particles.extraction.wikidata import fetch_live_label
    from particles.store.subject_store import SubjectRow
    from particles.store.wikidata_cache import WikidataLabelRow, get_label, set_label

    _QID_RE = _re.compile(r"^Q\d+$")

    # Refuse up front rather than report every row as "no label found".
    from particles import egress

    egress.check(*egress.WIKIDATA_HOST, "subjects fix-labels")

    fixed = skipped = repaired = cleared = 0
    async with session_scope() as session:
        # The label cache first, so a repaired item row serves the subjects below.
        cached = await session.execute(
            _select(WikidataLabelRow.qid).where(WikidataLabelRow.label == WikidataLabelRow.qid)
        )
        for entity_id in list(cached.scalars()):
            fetched = await fetch_live_label(entity_id)
            if fetched is None:
                await session.execute(
                    _delete(WikidataLabelRow).where(WikidataLabelRow.qid == entity_id)
                )
                cleared += 1
            elif fetched != entity_id:
                await set_label(session, entity_id, fetched)
                repaired += 1
                terminal_echo(f"  cache {entity_id} → {fetched}")

        result = await session.execute(_select(SubjectRow))
        rows = [r for r in result.scalars() if _QID_RE.match(r.canonical_name)]

        for row in rows:
            qid = row.canonical_name
            # Check DB cache first
            label = await get_label(session, qid)
            if label is None or label == qid:
                label = await fetch_live_label(qid)
                if label is not None and label != qid:
                    await set_label(session, qid, label)

            if label and label != qid:
                row.canonical_name = label
                fixed += 1
                terminal_echo(f"  {qid} → {label}")
            else:
                skipped += 1

        await session.commit()
    return fixed, skipped, repaired, cleared


async def _delete_subject(subject_id: str) -> int:
    """Delete a subject; return the number of particles it was detached from."""
    from particles.store.subject_store import delete_subject

    async with session_scope() as session:
        _, detached = await delete_subject(session, subject_id)
        await session.commit()
        return detached


async def _set_subject_class_command(
    subject_id: str, subject_class: str
) -> tuple[Subject, str | None]:
    """Override a subject's Nomisma class; record the operator event."""
    from particles.store.subject_store import reclassify_subject

    async with session_scope() as session:
        updated, previous = await reclassify_subject(session, subject_id, subject_class)
        # A class change is an operator's act on this node.
        from particles.operations.subject_provisional import operator_touched

        await operator_touched(session, subject_id, actor="subjects-set-class", act="set-class")
        await session.commit()
        return updated, previous


async def _gc_phantom_subjects(*, dry_run: bool) -> tuple[list[Subject], int]:
    """Sweep every phantom subject (zero ACTIVE CLAIM particles).

    Reuses the same phantom definition as ``list --phantoms-only`` and the
    ``delete`` guard. Each deletion detaches the subject from any non-active /
    non-CLAIM particles still referencing it (recorded in the operator event
    log as a SUBJECT_DELETED event with actor ``subjects-gc``).

    Returns:
        Tuple of (pruned_subjects, total_detached). In dry-run mode nothing is
        committed and ``total_detached`` is 0 (the phantoms are listed only).
    """
    from particles.store.subject_store import delete_subject, get_phantom_subjects

    async with session_scope() as session:
        phantoms = await get_phantom_subjects(session)
        if dry_run or not phantoms:
            return phantoms, 0
        total_detached = 0
        for s in phantoms:
            _, detached = await delete_subject(session, s.id, actor="subjects-gc")
            total_detached += detached
        await session.commit()
        return phantoms, total_detached


async def _confirm_subject_link(subject_id: str, namespace: str, ref_id: str) -> bool:
    from particles.store.subject_store import set_external_ref_confidence

    async with session_scope() as session:
        ok = await set_external_ref_confidence(session, subject_id, namespace, ref_id, 1.0)
        if ok:
            await session.commit()
        return ok


async def _unlink_subject_ref(subject_id: str, namespace: str, ref_id: str) -> bool:
    from particles.store.subject_store import remove_external_ref

    async with session_scope() as session:
        ok = await remove_external_ref(session, subject_id, namespace, ref_id)
        if ok:
            await session.commit()
        return ok


def _class_lines(backend: Backend, subject: Subject) -> list[str]:
    """The ``Class:`` lines of ``subjects show``.

    Against a local store the stored class and the Wikidata class are both
    shown, with the link's confidence and the fetch date. A remote engine
    sends the stored class only.
    """
    if backend.remote:
        return (
            [f"Class:       {terminal_field(subject.subject_class)}  (stored)"]
            if (subject.subject_class)
            else []
        )
    reading, label = run(_class_reading(subject))
    lines: list[str] = []
    if reading.stored:
        lines.append(f"Class:       {terminal_field(reading.stored)}  (stored)")
    if reading.wikidata:
        named = f" {terminal_field(label)}" if label else ""
        fetched = reading.fetched_at.date().isoformat() if reading.fetched_at else "?"
        expired = ", past its refetch age" if reading.expired else ""
        confidence = reading.link_confidence or 0.0
        lines.append(
            f"Class:       {terminal_field(reading.wikidata)}{named}  (Wikidata,"
            f" link {confidence:.2f}, fetched {fetched}{expired})"
        )
    elif reading.wikidata_reason is not None and reading.wikidata_reason != "no_link":
        lines.append(f"Class:       no Wikidata class ({reading.wikidata_reason.value})")
    return lines


async def _class_reading(subject: Subject) -> tuple[SubjectClassReading, str | None]:
    from particles.operations.subject_classes import read_subject_classes
    from particles.store.wikidata_cache import get_labels

    async with session_scope() as session:
        reading = (await read_subject_classes(session, [subject]))[subject.id]
        label = None
        if reading.wikidata:
            key = reading.wikidata.removeprefix("wd:")
            label = (await get_labels(session, [key])).get(key)
    return reading, label


async def _fill_classes_command(*, refresh: bool, dry_run: bool) -> None:
    from particles.egress import EgressRefused
    from particles.operations.subject_classes import (
        class_coverage,
        class_display_names,
        fill_subject_classes,
        render_class_fill_line,
    )

    async with session_scope() as session:
        if not dry_run:
            try:
                fill = await fill_subject_classes(session, refresh=refresh)
            except EgressRefused as exc:
                terminal_echo(f"Wikidata is refused by network.egress: {exc}", err=True)
                raise typer.Exit(1) from None
            await session.commit()
            terminal_echo(render_class_fill_line(fill))
        coverage = await class_coverage(session)
        shown = await class_display_names(session, list(coverage.by_class)[:10])
    terminal_echo(
        f"Wikidata-linked subjects with an ACTIVE claim: {coverage.linked};"
        f" with a class: {coverage.effective_classed}"
        f" ({coverage.stored_classed} stored, {coverage.wikidata_classed} from Wikidata)"
    )
    for reason, count in coverage.unclassed_by_reason.items():
        terminal_echo(f"  no Wikidata class, {reason}: {count}")
    if coverage.served_expired:
        terminal_echo(f"  served past their refetch age: {coverage.served_expired}")
    if coverage.internal or coverage.gone_links:
        terminal_echo(
            f"  signs of a wrong link: {coverage.internal} Wikimedia-internal classes,"
            f" {coverage.gone_links} links to a gone item"
        )
    if coverage.by_class:
        terminal_echo("  most common Wikidata classes:")
    for value, count in list(coverage.by_class.items())[:10]:
        terminal_echo(f"    {terminal_field(shown.get(value, value))}: {count}")
