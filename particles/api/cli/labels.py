# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""labels sub-Typer: record the owner's labels and read the admission bars.

``particles labels record <sheet>`` writes a labelling sheet's labels to the
probe ledger as owner rows of one label set, so an admission bar is read in
the store and survives a lost sheet. ``particles labels standings`` reads
every label set and every shadow rung on its bar. The verbs read and write
the local store, so they run where the store is: for the engine
container, through ``docker exec``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import typer

from particles.api.cli import app, run
from particles.api.cli._remote import refuse_remote_sync
from particles.api.cli._terminal import terminal_echo
from particles.core.ladders import STILL_STATED
from particles.core.probe_verdict import LabelSet, owner_verdict
from particles.core.rung_ladder import QuestionKind
from particles.db import session_scope, write_transaction
from particles.operations.owner_labels import bar_lines, read_sheet
from particles.operations.still_stated_sheet import SHEET_COLUMNS, draw_sheet
from particles.render.escape import csv_row
from particles.store.probe_verdict_store import (
    owner_standings,
    record_owner_labels,
    shadow_standings,
)
from particles.store.told_store import sample_told_verdicts

labels_app = typer.Typer(
    help="Record the owner's labels and read the admission bars.",
    no_args_is_help=True,
)
app.add_typer(labels_app, name="labels")

_QUESTIONS = (
    "contradiction",
    "duplicate",
    "update",
    "entailment",
    "episode",
    "told",
    "stated",
    "subject_identity",
    "subject_mention",
)


@labels_app.command("record")
def labels_record_cmd(
    sheet: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="CSV sheet with a label column and two claim columns, or one for the episode question",
    ),
    question: str = typer.Option(
        ..., "--question", help="The question the labels answer: " + ", ".join(_QUESTIONS)
    ),
    subject: str = typer.Option(
        ...,
        "--subject",
        help="The population the sheet was drawn from: a rung stamp or an admission and stratum",
    ),
    audits: str = typer.Option(
        ...,
        "--audits",
        help="The verdict the population holds, such as same, different or session_bound",
    ),
    bar: str = typer.Option(
        ..., "--bar", help="The bar the labels are read on: write@1, withhold@1"
    ),
    stratum: str | None = typer.Option(
        None, "--stratum", help="Read only the rows whose stratum column matches"
    ),
) -> None:
    """Record a sheet's labels, taken from the top to the first unlabelled row."""
    refuse_remote_sync("labels record")
    run(_labels_record(sheet, question, subject, audits, bar, stratum))


async def _labels_record(
    sheet: Path, question: str, subject: str, audits: str, bar: str, stratum: str | None
) -> None:
    if question not in _QUESTIONS:
        terminal_echo(f"--question must be one of {', '.join(_QUESTIONS)}.", err=True)
        raise typer.Exit(1)
    kind = QuestionKind(question)
    try:
        audited = owner_verdict(kind, audits)
        label_set = LabelSet(subject=subject, audits=audited, bar=bar)
        read = read_sheet(sheet, kind, stratum)
    except (ValueError, OSError) as exc:
        terminal_echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from None
    async with session_scope() as session, write_transaction(session):
        written = await record_owner_labels(session, kind, label_set, read.labels)
    terminal_echo(
        f"{label_set.tag}: {len(read.labels):,} label(s) read, {written:,} new row(s) written."
    )
    if read.stopped_at is not None:
        terminal_echo(
            f"Stopped at sheet row {read.stopped_at}, the first unlabelled row; "
            "labels below it count toward no bar until it is labelled."
        )


@labels_app.command("standings")
def labels_standings_cmd() -> None:
    """Read every label set and shadow rung on its bar: admit, keep watching or rejected."""
    refuse_remote_sync("labels standings")
    run(_labels_standings())


async def _labels_standings() -> None:
    async with session_scope() as session:
        lines = bar_lines(await shadow_standings(session), await owner_standings(session))
    if not lines:
        terminal_echo("No owner labels and no shadow rung yet.")
        return
    for line in lines:
        terminal_echo(line.strip())


#: The told-question sheet's columns. ``text_a`` is the session's claim and
#: ``text_b`` the told sentence: the question is directional.
_TOLD_COLUMNS = ("text_a", "text_b", "teller_class", "teller_label", "rung_verdict", "label")


@labels_app.command("sheet")
def labels_sheet_cmd(
    out: Path = typer.Argument(..., dir_okay=False, help="CSV file to write the sheet to"),
    rung: str = typer.Option(
        ...,
        "--rung",
        help="The rung to sample: a told rung's stamp, such as told-exact@1, the "
        "still_stated rung, or a stitch rung's name: alias_collision, "
        "external_ref_conflict, verbatim_identifier, identity_judge or mention_judge",
    ),
    question: str | None = typer.Option(
        None,
        "--question",
        help="The rung's question: told, stated, subject_identity or subject_mention. "
        "Read from the rung when left out",
    ),
    size: int = typer.Option(50, "--size", min=1, help="Rows to draw"),
    seed: int | None = typer.Option(None, "--seed", help="Seed for a repeatable draw"),
    verdict: str | None = typer.Option(
        None,
        "--verdict",
        help="A stitch rung's verdict to sample: yes (the default) or no",
    ),
) -> None:
    """Draw a labelling sheet of one rung's verdicts; the label column is left empty.

    A told rung's sheet holds its shadow pairs: label each row told or
    not_told. The still_stated rung's sheet holds each claim it
    found stated beside the passage it matched: label each row yes or no, and
    a row that cannot be told from the passage no. A stitch rung's
    sheet holds its newest yes, or no,
    answers on the current graph: label each row yes or no. Label
    from the top, then record the sheet with the ``labels record`` command
    this prints.
    """
    from particles.operations.stitch import stitch_rung_question

    refuse_remote_sync("labels sheet")
    name = rung.split("@", 1)[0]
    stitch = stitch_rung_question(name)
    stated = name == STILL_STATED.name
    answers = stitch.value if stitch is not None else ("stated" if stated else "told")
    if question is not None and question != answers:
        terminal_echo(f"--rung {rung} answers the {answers} question, not {question}.", err=True)
        raise typer.Exit(1)
    if out.exists():
        terminal_echo(f"{out} exists; name a new file.", err=True)
        raise typer.Exit(1)
    if stitch is None:
        if verdict is not None:
            terminal_echo("--verdict applies to a stitch rung only.", err=True)
            raise typer.Exit(1)
        run((_stated_sheet if stated else _labels_sheet)(out, rung, size, seed))
        return
    _stitch_sheet(out, rung, name, size, seed, verdict or "yes")


def _stitch_sheet(
    out: Path, rung: str, name: str, size: int, seed: int | None, verdict: str
) -> None:
    from particles.operations.stitch import stitch_rung_stamp, write_sheet

    if verdict not in ("yes", "no"):
        terminal_echo("--verdict must be yes or no.", err=True)
        raise typer.Exit(1)
    current = str(stitch_rung_stamp(name))
    if "@" in rung and rung != current:
        terminal_echo(f"{rung} is not the rung's current version; it is {current}.", err=True)
        raise typer.Exit(1)

    async def _sample() -> tuple[str, str, int, int]:
        async with session_scope() as session:
            question, stamp, pool, written = await write_sheet(
                session, out, name, size=size, seed=seed, verdict=verdict
            )
        return question.value, str(stamp), pool, written

    question, stamp, pool, written = run(_sample())
    terminal_echo(f"Wrote {written:,} of {pool:,} {verdict} answer(s) from {stamp} to {out}.")
    if written:
        bar = "write@1" if verdict == "yes" else "withhold@1"
        terminal_echo(
            f"Record it with: particles labels record {out} --question {question} "
            f"--subject {stamp} --audits {verdict} --bar {bar}"
        )


async def _stated_sheet(out: Path, rung: str, size: int, seed: int | None) -> None:
    current = STILL_STATED.stamp
    if "@" in rung and rung != str(current):
        terminal_echo(f"{rung} is not the rung's current version; it is {current}.", err=True)
        raise typer.Exit(1)
    async with session_scope() as session:
        sheet = await draw_sheet(session, current, size, seed=seed)
    if sheet.unreadable:
        terminal_echo(
            f"{sheet.unreadable:,} recorded verdict(s) left out: the claim, the snapshot "
            "or the matching passage could not be read again."
        )
    if not sheet.rows:
        terminal_echo(f"No shadow verdicts recorded for {current}.", err=True)
        raise typer.Exit(1)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(csv_row(SHEET_COLUMNS))
        for row in sheet.rows:
            writer.writerow(csv_row(row.cells()))
    terminal_echo(f"Wrote {len(sheet.rows):,} of {sheet.pool:,} claim(s) of {current} to {out}.")
    for title, counts in (("source type", sheet.by_source_type), ("source", sheet.by_source)):
        shown = ", ".join(f"{name or 'unknown'}: {n:,}" for name, n in counts.most_common(8))
        more = f", and {len(counts) - 8:,} more" if len(counts) > 8 else ""
        terminal_echo(f"Recorded verdicts by {title}: {shown}{more}.")
    terminal_echo(
        f"Record it with: particles labels record {out} --question stated "
        f"--subject {current} --audits stated --bar write@1"
    )


async def _labels_sheet(out: Path, rung: str, size: int, seed: int | None) -> None:
    async with session_scope() as session:
        drawn = await sample_told_verdicts(session, rung, size, seed=seed)
    if not drawn:
        terminal_echo(f"No shadow verdicts recorded for {rung}.", err=True)
        raise typer.Exit(1)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(csv_row(_TOLD_COLUMNS))
        for record in drawn:
            writer.writerow(
                csv_row(
                    [
                        record.candidate_text,
                        record.told_text,
                        record.teller_class,
                        record.teller_label,
                        record.verdict,
                        "",
                    ]
                )
            )
    terminal_echo(f"{len(drawn):,} pair(s) of {rung} written to {out}.")
    terminal_echo(
        f"Record it with: particles labels record {out} --question told "
        f"--subject {rung} --audits told --bar write@1"
    )
