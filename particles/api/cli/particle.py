# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""particle sub-Typer — inspect individual extracted particles by ID.

Read/tag-only except for five narrow *operator* mutations. ``retract``
retires a single belief under operator authority, which is the
escape hatch the cross-asserter guardrail deliberately withholds
from agents. ``reclassify`` sets one claim's adjudicability default
by operator verdict, with a reason, and pins it against regeneration.
``restore`` returns a claim an automatic rung retired as replaced,
by minting a successor, under the operator's ruling on the replacement.
``change-subject`` and ``undo-subject`` swap or remove one subject
link of a belief in place, and undo such a write or an assign.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from particles.api.cli import app, run
from particles.api.cli._claude_code import harness_session_id, server_project_key
from particles.api.cli._progress import confirm
from particles.api.cli._terminal import indented, terminal_safe
from particles.api.client.served import report
from particles.core.episode import reading_of
from particles.core.open_enum import decode_known, display
from particles.core.status import Status
from particles.core.told import TOLD_BY_KEY, TOLD_CLASS_KEY, TOLD_RULE_KEY, is_told
from particles.db import DEFAULT_STORE, session_scope
from particles.sql_safety import LIKE_ESCAPE, escape_like_pattern
from particles.store.session_exposure_store import ServedBelief, ServedResult

if TYPE_CHECKING:
    from datetime import datetime

    from sqlalchemy.ext.asyncio import AsyncSession

    from particles.core.schema import AssertionModality, Particle, ValidKind

particle_app = typer.Typer(help="Inspect individual extracted particles.", no_args_is_help=True)
app.add_typer(particle_app, name="particle")


def _echo(message: str = "", *, err: bool = False) -> None:
    """Print one line; every verb here echoes stored text through this.

    Claim text, subject names, source URIs and passages are shown with each
    control character as a visible escape, so none reaches the terminal live
    (security review 2026-10-28-1, O39).
    """
    typer.echo(terminal_safe(message), err=err)


@particle_app.command("show")
def particle_show_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK, first 8 chars)"),
) -> None:
    """Show one particle's content, status, confidence, subjects, and source URL."""
    run(_particle_show(particle_id))


async def _particle_show(id_prefix: str) -> None:
    from particles.api.cli._id_norm import normalise_particle_id
    from particles.api.client import get_backend

    backend = get_backend()
    norm = normalise_particle_id(id_prefix)

    # Prefix resolution reads the local store, so it is local-only;
    # the engine takes full UUIDs. The single-particle fetch routes through the
    # backend in both modes.
    if not backend.remote:
        async with session_scope() as session:
            norm = await _resolve_show_prefix(session, norm, id_prefix)

    particle = await backend.particle_show(norm)
    if particle is None:
        _echo(f"Particle {id_prefix!r} not found.", err=True)
        raise typer.Exit(1)

    _render_particle_header(particle)

    # Subject names, provenance URIs, and narrative connective tissue
    # require extra store lookups the single-particle endpoint does not serve,
    # so they render local-only and degrade gracefully in remote mode.
    if not backend.remote:
        async with session_scope() as session:
            await _render_particle_detail(session, particle)
    await _record_opened(particle.id, particle.content)


async def _record_opened(particle_id: str, content: str) -> None:
    """Report the one belief this command printed, before it exits.

    Bounded and fail-open. A read by id is addressing, so no observer scope
    applied to it.
    """

    def _build() -> ServedResult:
        return ServedResult(
            surface="cli:particle-show",
            session_id=harness_session_id(),
            project_key=server_project_key(Path.cwd()) or "",
            observer_scope_applied=False,
            beliefs=[ServedBelief(particle_id=particle_id, shown_as="opened")],
            retrieved=1,
            # The printed size is not captured; the claim's text stands in.
            result_chars=len(content),
        )

    await report(DEFAULT_STORE, _build)


async def _resolve_show_prefix(session: AsyncSession, norm: str, original: str) -> str:
    """Resolve a (possibly truncated) particle id to a full id for ``particle show``."""
    from sqlalchemy import select

    from particles.store.particle_store import ParticleRow

    if len(norm) >= 36:
        return norm
    result = await session.execute(
        select(ParticleRow.id).where(
            ParticleRow.id.like(f"{escape_like_pattern(norm)}%", escape=LIKE_ESCAPE)
        )
    )
    rows = result.scalars().all()
    if not rows:
        _echo(f"No particle matches prefix {original!r}.", err=True)
        raise typer.Exit(1)
    if len(rows) > 1:
        _echo(f"Ambiguous prefix {original!r} matches {len(rows)} particles:", err=True)
        for r in rows[:10]:
            _echo(f"  {r}", err=True)
        raise typer.Exit(1)
    return str(rows[0])


def _render_particle_header(particle: Particle) -> None:
    """Render the transport-agnostic header block (works local + remote)."""
    _echo(f"ID:           {particle.id}")
    _echo(f"Status:       {particle.status}")
    if particle.status_reason is not None:
        _echo(f"Reason:       {display(particle.status_reason)}")
    _echo(f"Type:         {display(particle.particle_type)}")
    _echo(f"Modality:     {display(particle.assertion_modality)}")
    calib = display(particle.confidence.calibration_source)
    _echo(f"Confidence:   {particle.confidence.value:.2f} ({calib})")
    _echo(f"Uncertainty:  {particle.uncertainty_nature}")
    _echo(f"Asserted by:  {particle.asserted_by}")
    _echo(f"Asserted at:  {particle.asserted_at.isoformat()}")
    # the world-time axis, when the claim carries it.
    if particle.valid_from is not None or particle.valid_until is not None:
        start = particle.valid_from.date().isoformat() if particle.valid_from else "?"
        end = particle.valid_until.date().isoformat() if particle.valid_until else "open"
        kind = particle.valid_kind.value if particle.valid_kind else "unkinded"
        basis = (particle.properties or {}).get("extraction:valid_from_basis")
        basis_note = f" [{basis}]" if basis else ""
        _echo(f"Holds:        {start} → {end} ({kind}){basis_note}")
    # the stored episode reading and the stamp that wrote it.
    episode = reading_of(particle.properties, particle.extraction_provider_model)
    if episode is not None:
        _echo(f"Episode:      {episode.verdict.value} ({episode.stamp})")
    # a claim its session was only told names its teller.
    props = particle.properties or {}
    if is_told(props):
        _echo(
            f"Basis:        told by {props.get(TOLD_CLASS_KEY)} {props.get(TOLD_BY_KEY)}"
            f" ({props.get(TOLD_RULE_KEY)})"
        )
    if particle.extractor_ref:
        ext_name = particle.extractor_ref.name
        ext_version = particle.extractor_ref.version
        _echo(f"Extractor:    {ext_name} v{ext_version}")
    # Sibling of extractor_ref, not a key inside it — and
    # independently absent: a superseding agent write carries the pairing over
    # with no extractor_ref of its own, while a pre-0229 particle legally has
    # neither. Its own line keeps all four combinations readable.
    if particle.extraction_provider_model:
        _echo(f"Model:        {particle.extraction_provider_model}")
    if particle.context_fingerprint:
        _echo(f"Fingerprint:  {particle.context_fingerprint[:16]}…")
    _echo("")
    _echo("Content:")
    # Every line of the claim stays indented under its heading, so a stored
    # line break cannot print a line that reads as a field (AA62).
    _echo(indented(particle.content, "  "))
    _echo("")
    # the source now states this claim in other words. The content
    # keeps its first wording; the latest restatement is shown beside it.
    restated = (particle.properties or {}).get("restated_as")
    if isinstance(restated, dict) and restated.get("text"):
        snapshot = str(restated.get("snapshot_id") or "")[:8]
        _echo(f"Restated as (snapshot {snapshot}):")
        _echo(indented(str(restated["text"]), "  "))
        _echo("")
    # the latest reading of the source left this claim out, and a
    # rule found the source's text still states it.
    still = (particle.properties or {}).get("still_stated")
    if particle.status is Status.ACTIVE and isinstance(still, dict) and still.get("snapshot_id"):
        _echo(
            f"Still stated: snapshot {str(still['snapshot_id'])[:8]} states this claim "
            f"({still.get('decided_by') or 'rule unknown'}); its reading did not return it."
        )
        _echo("")


async def _render_particle_detail(session: AsyncSession, particle: Particle) -> None:
    """Render subjects / provenance / narrative blocks (local-only enrichment)."""
    from particles.core.schema import ParticleType
    from particles.corpus.store import CorpusEntryRow
    from particles.operations.modality import particle_stamp
    from particles.operations.narrative import (
        get_narrative_sequence,
        get_narratives_containing,
    )
    from particles.store.subject_store import SubjectRow

    stamped = await particle_stamp(session, particle.id)
    if stamped is not None:
        stamp, state = stamped
        model = f", {stamp.model}" if stamp.model else ""
        when = f", {stamp.classified_at.date().isoformat()}" if stamp.classified_at else ""
        _echo(f"Classifier:   {stamp.classifier} ({state.value}{model}{when})")
        _echo("")

    if particle.subject_ids:
        _echo("Subjects:")
        for sid in particle.subject_ids:
            srow = await session.get(SubjectRow, sid)
            name = srow.canonical_name if srow else "(unknown)"
            _echo(f"  {sid[:8]}…  {name}")
        _echo("")

    if particle.provenance:
        _echo("Provenance:")
        for ref in particle.provenance:
            eid = ref.corpus_entry_id
            if not eid:
                _echo(f"  {ref.type}  (no corpus entry)")
                continue
            entry = await session.get(CorpusEntryRow, eid)
            uri = entry.uri_r if entry else None
            source_type = entry.source_type if entry else "?"
            _echo(f"  {ref.type}  {eid[:8]}…  ({source_type})")
            if uri:
                _echo(f"            URL: {uri}")
            if ref.snapshot_id:
                _echo(f"            Snapshot: {ref.snapshot_id[:8]}…")

    containing = await get_narratives_containing(session, particle.id)
    if containing:
        _echo("")
        _echo("Part of narratives:")
        for nar in containing:
            _echo(f"  {nar.id[:8]}…  {nar.content}")

    if particle.particle_type == ParticleType.NARRATIVE:
        sequence = await get_narrative_sequence(session, particle.id)
        _echo("")
        _echo(f"Narrative constituents ({len(sequence)}, in sequence):")
        for i, member in enumerate(sequence, start=1):
            preview = member.content if len(member.content) <= 70 else member.content[:67] + "…"
            _echo(f"  {i}. {member.id[:8]}…  {preview}")


@particle_app.command("source")
def particle_source_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK, first 8 chars)"),
) -> None:
    """Show the source passage a particle was extracted from.

    Re-derives the passage from the stored snapshot, reading nothing from the
    original location. The match line says how it was found: ``exact`` is the
    chunk the extractor saw, verified by its recorded hash; ``located`` is the
    paragraph sharing the most terms with the belief (short documents record
    no chunk hash, so this is the usual result for them) and is a reading aid,
    not verification; ``whole source`` means no passage stood out. Metadata is
    written to stderr, so stdout carries only the passage text.
    """
    run(_particle_source(particle_id))


async def _particle_source(id_prefix: str) -> None:
    from particles.api.cli._id_norm import normalise_particle_id
    from particles.api.cli._source_passage import header_lines
    from particles.api.client import get_backend

    backend = get_backend()
    norm = normalise_particle_id(id_prefix)
    # Prefix resolution is local-only, as for ``particle show``.
    if not backend.remote:
        async with session_scope() as session:
            norm = await _resolve_show_prefix(session, norm, id_prefix)

    passage = await backend.particle_source(norm)
    if passage is None:
        _echo(f"Particle {id_prefix!r} not found.", err=True)
        raise typer.Exit(1)
    for line in header_lines(passage):
        _echo(line, err=True)
    if not passage.text:
        raise typer.Exit(1)
    _echo("", err=True)
    _echo(passage.text)


@particle_app.command("narrative")
def particle_narrative_cmd(
    particle_id: str = typer.Argument(..., help="NARRATIVE particle ID (prefix OK, ≥ 8 chars)"),
    synthesize: bool = typer.Option(
        False,
        "--synthesize",
        help="Render the narrative as one cited prose article instead of listing its constituents.",
    ),
) -> None:
    """Show a NARRATIVE particle's constituents in SEQUENCE_IN order.

    With ``--synthesize``, render the narrative as one cited prose article by
    traversing its SEQUENCE_IN chain. This is the same synthesis engine the
    wiki/Obsidian exporters use, here scoped to a single narrative.
    """
    run(_particle_narrative(particle_id, synthesize=synthesize))


async def _particle_narrative(id_prefix: str, *, synthesize: bool = False) -> None:
    from particles.api.cli._remote import ensure_local
    from particles.core.schema import ParticleType
    from particles.operations.narrative import get_narrative_sequence
    from particles.store.particle_store import get_particle

    ensure_local("particle narrative")

    async with session_scope() as session:
        narrative_id = await _resolve_particle_id(session, id_prefix)
        narrative = await get_particle(session, narrative_id)
        if narrative is None:
            _echo(f"Particle {narrative_id!r} not found.", err=True)
            raise typer.Exit(1)
        if narrative.particle_type != ParticleType.NARRATIVE:
            _echo(
                f"Particle {narrative_id[:8]}… is {narrative.particle_type}, not NARRATIVE. "
                f"`particle narrative` only applies to NARRATIVE particles.",
                err=True,
            )
            raise typer.Exit(1)

        if synthesize:
            from particles.operations.narrative_synthesis import synthesize_narrative

            article = await synthesize_narrative(session, narrative_id)
            if article is None or not article.constituents:
                _echo(
                    "No constituents yet — nothing to synthesize. Link claims with:\n"
                    f"  particles links add <claim-id> {narrative_id[:8]} --type part-of"
                )
                return
            _echo(article.body)
            if not article.used_synthesis:
                _echo(
                    "\n(structured-listing fallback — no LLM synthesis; "
                    "set ANTHROPIC_API_KEY for prose)",
                    err=True,
                )
            return

        _echo(f"Narrative:  {narrative.content}")
        _echo(f"ID:         {narrative.id}")
        _echo("")

        sequence = await get_narrative_sequence(session, narrative_id)
        if not sequence:
            _echo(
                "No constituents yet. Link claims into this narrative with:\n"
                f"  particles links add <claim-id> {narrative_id[:8]} --type part-of\n"
                "and order them with `--type sequence-in` between adjacent claims."
            )
            return
        _echo(f"Constituents ({len(sequence)}, in sequence):")
        for i, member in enumerate(sequence, start=1):
            preview = member.content if len(member.content) <= 80 else member.content[:77] + "…"
            _echo(f"  {i}. {member.id[:8]}…  {preview}")


@particle_app.command("tag")
def particle_tag_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK)"),
    tag: list[str] = typer.Option(
        ..., "--tag", help="Tag path to add (repeatable, e.g. coins/germany)"
    ),
    force: bool = typer.Option(
        False, "--force", help="Allow tags that aren't in any active taxonomy"
    ),
    supersede: bool = typer.Option(
        False,
        "--supersede",
        help="Reserved for the immutable-revision audit trail (not yet implemented)",
    ),
) -> None:
    """Add taxonomy tags to a particle."""
    if not tag:
        _echo("Provide at least one --tag value.", err=True)
        raise typer.Exit(1)
    if supersede:
        _echo(
            "--supersede is reserved for Phase B; Phase A edits in place only.",
            err=True,
        )
        raise typer.Exit(2)
    run(_particle_tag(particle_id, list(tag), force=force))


@particle_app.command("untag")
def particle_untag_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK)"),
    tag: list[str] = typer.Option(..., "--tag", help="Tag path to remove (repeatable)"),
    supersede: bool = typer.Option(
        False,
        "--supersede",
        help="Reserved for the immutable-revision audit trail (not yet implemented)",
    ),
) -> None:
    """Remove taxonomy tags from a particle."""
    if not tag:
        _echo("Provide at least one --tag value.", err=True)
        raise typer.Exit(1)
    if supersede:
        _echo(
            "--supersede is reserved for Phase B; Phase A edits in place only.",
            err=True,
        )
        raise typer.Exit(2)
    run(_particle_untag(particle_id, list(tag)))


async def _resolve_particle_id(session: AsyncSession, id_prefix: str) -> str:
    """Resolve a (possibly truncated) particle ID to a full UUID, or exit."""
    from sqlalchemy import select

    from particles.api.cli._id_norm import normalise_particle_id
    from particles.store.particle_store import ParticleRow

    id_prefix = normalise_particle_id(id_prefix)
    if len(id_prefix) == 36:
        return id_prefix
    result = await session.execute(
        select(ParticleRow.id).where(
            ParticleRow.id.like(f"{escape_like_pattern(id_prefix)}%", escape=LIKE_ESCAPE)
        )
    )
    ids = list(result.scalars())
    if not ids:
        _echo(f"No particle matches prefix {id_prefix!r}.", err=True)
        raise typer.Exit(1)
    if len(ids) > 1:
        _echo(
            f"Ambiguous prefix {id_prefix!r} matches {len(ids)} particles.",
            err=True,
        )
        raise typer.Exit(1)
    return ids[0]


async def _particle_tag(id_prefix: str, tags: list[str], *, force: bool) -> None:
    from particles.api.cli._id_norm import normalise_particle_id
    from particles.api.client import get_backend
    from particles.store.taxonomy_store import RESERVED_TAGS

    reserved = sorted(RESERVED_TAGS.intersection(tags))
    if reserved:
        # Refused here too, before the engine round trip, so a remote tag says why.
        _echo(
            f"Refusing to add {', '.join(reserved)}: only `particles import mcp-memory` "
            "stamps that tag, when it creates a belief, and the memory-server facade "
            "reads it as its own memory.",
            err=True,
        )
        raise typer.Exit(1)
    backend = get_backend()
    if backend.remote:
        # Prefix resolution + taxonomy validation read the local store, so they
        # are local-only; the engine takes full UUIDs and the
        # /particles/{id}/tags endpoint adds without taxonomy validation.
        particle_id = normalise_particle_id(id_prefix)
    else:
        from particles.store.taxonomy_store import tag_exists

        async with session_scope() as session:
            particle_id = await _resolve_particle_id(session, id_prefix)
            if not force:
                for t in tags:
                    if not await tag_exists(session, t):
                        _echo(
                            f"Tag {t!r} is not defined in any active taxonomy. "
                            f"Pass --force to apply ad-hoc tags.",
                            err=True,
                        )
                        raise typer.Exit(1)
    added = await backend.particle_tag(particle_id, tags)
    if added:
        _echo(f"Tagged {particle_id[:8]}… with {', '.join(added)}")
    else:
        _echo(f"Particle {particle_id[:8]}… already had all requested tags.")


async def _particle_untag(id_prefix: str, tags: list[str]) -> None:
    from particles.api.cli._id_norm import normalise_particle_id
    from particles.api.client import get_backend

    backend = get_backend()
    if backend.remote:
        particle_id = normalise_particle_id(id_prefix)
    else:
        async with session_scope() as session:
            particle_id = await _resolve_particle_id(session, id_prefix)
    removed = await backend.particle_untag(particle_id, tags)
    if removed:
        _echo(f"Untagged {particle_id[:8]}… from {', '.join(removed)}")
    else:
        _echo(f"Particle {particle_id[:8]}… had none of the requested tags.")


@particle_app.command("retract")
def particle_retract_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK, first 8 chars)"),
    reason: str = typer.Option(
        ..., "--reason", help="Why this belief is being retired; recorded in the event log"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan without writing"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
) -> None:
    """Retract one belief under operator authority.

    The narrow escape hatch beside the cross-asserter guardrail:
    ``corpus retract`` retires *every* live particle from a source, and flipping
    ``mcp.write.allow_cross_asserter`` would widen what every future agent
    session may mutate in order to fix one row. This retires exactly one.

    ACTIVE → RETRACTED with reason ``EXPLICIT_RETRACTION``, routed through
    ``update_particle_status`` so the ``retired_at`` stamp and the
    ``PARTICLE_RETRACTED`` event (carrying ``--reason``) are both
    written. An operator-asserted (HUMAN_REVIEW) claim is retractable too;
    a HUMAN_REVIEW REVIEW record is not, since revising one is
    Review's job. Run ``particles lint`` afterwards to cascade
    ``PROVENANCE_STALE`` to anything that depended on it.
    """
    if not reason.strip():
        _echo("--reason must be non-empty.", err=True)
        raise typer.Exit(1)
    run(_particle_retract(particle_id, reason, dry_run=dry_run, yes=yes))


#: Event actor for a shell retraction, so ``particles events`` distinguishes it
#: from the HTTP route and from an agent's own writes.
RETRACT_ACTOR = "cli:particle-retract"


async def _particle_retract(id_prefix: str, reason: str, *, dry_run: bool, yes: bool) -> None:
    """Resolve, show, confirm, then retract.

    Deliberately **not** gated on ``mcp.write.enabled_stores``:
    that knob is policy about what agents may do over MCP, and this is the
    operator's own hands on their own store. The guardrail is about
    the *asserter* and is untouched — ``allow_cross_asserter`` stays false and
    the MCP surface is unchanged.
    """
    from particles.api.cli._remote import ensure_local
    from particles.operations.agent_write import retract_belief
    from particles.store.particle_store import get_particle

    ensure_local("particle retract")

    async with session_scope() as session:
        particle_id = await _resolve_particle_id(session, id_prefix)
        target = await get_particle(session, particle_id)
    if target is None:  # pragma: no cover — the resolver already exits on a miss
        _echo(f"Particle {id_prefix!r} not found.", err=True)
        raise typer.Exit(1)

    # You identified it by eight characters; see what you are about to retire.
    _echo(f"  {particle_id}")
    _echo(f"  status      {target.status.value}")
    _echo(f"  asserted by {target.asserted_by}")
    _echo(f"  confidence  {target.confidence.value:.2f}")
    _echo(f"  content     {target.content}")
    _echo(f"  reason      {reason}")

    if dry_run:
        _echo("\n--dry-run: nothing written.")
        return
    if not yes:
        confirm("\nRetract this belief?", abort=True)

    async with session_scope(write=True) as session:  # writer lock
        try:
            await retract_belief(
                session,
                store=DEFAULT_STORE,
                particle_id=particle_id,
                reason=reason,
                operator=True,
                actor=RETRACT_ACTOR,
            )
        except ValueError as exc:
            # The §6 guards (HUMAN_REVIEW non-claims, ACTIVE-only) and the §6.6 transition
            # table surface here. Idempotence is theirs, not a special case: a
            # second run reports "is RETRACTED, not ACTIVE".
            _echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        await session.commit()

    _echo(f"\nRetracted {particle_id[:8]}… (EXPLICIT_RETRACTION); reason recorded.")
    _echo("Run `particles lint` to cascade PROVENANCE_STALE to dependents.")


#: Event actors for the shell's subject writes, so ``particles events`` tells
#: them from the HTTP routes.
CHANGE_SUBJECT_ACTOR = "cli:particle-change-subject"
_UUID_LENGTH = 36
UNDO_SUBJECT_ACTOR = "cli:particle-undo-subject"


@particle_app.command("change-subject")
def particle_change_subject_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK, first 8 chars)"),
    from_subject: str = typer.Option(
        ...,
        "--from",
        help="The linked subject to change: its id, an id prefix or its name, "
        "matched against this belief's own subjects only",
    ),
    to_subject: str | None = typer.Option(
        None, "--to", help="The new subject: an existing subject id, or a name to resolve"
    ),
    remove: bool = typer.Option(False, "--remove", help="Remove the link instead of replacing it"),
) -> None:
    """Swap or remove one subject link of a belief, in place.

    The belief keeps its id, confidence, provenance and utility evidence; only
    the one link changes, and the change is recorded as a
    ``PARTICLE_SUBJECT_CHANGED`` event with the subjects before and after. A
    subject the removal leaves with no beliefs is kept. Removing the last
    subject returns the belief to the subjectless queue. Undo the write with
    ``particles particle undo-subject``.
    """
    if (to_subject is None) == (not remove):
        _echo("Give exactly one of --to or --remove.", err=True)
        raise typer.Exit(1)
    run(_particle_change_subject(particle_id, from_subject, to_subject))


@particle_app.command("undo-subject")
def particle_undo_subject_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK, first 8 chars)"),
    event_id: str = typer.Argument(
        ..., help="The subject write to undo: a change-subject or assign-subject event id"
    ),
) -> None:
    """Undo one subject write on a belief.

    Applies the inverse of a change-subject or assign-subject event, only while
    the belief's subjects are still what that write left, and only once. The
    Undo is itself recorded as a ``PARTICLE_SUBJECT_CHANGED`` event.
    """
    run(_particle_undo_subject(particle_id, event_id))


async def _subject_event_id(session: AsyncSession, particle_id: str, spelled: str) -> str:
    """The full id of this belief's subject write that ``spelled`` names, or exit.

    ``events list`` prints an event's first eight characters, so a unique prefix
    among the belief's own change-subject and assign-subject events is accepted;
    a full id passes through unchanged.
    """
    from particles.store.event_store import EventRefKind, OperatorEventType, list_events

    if len(spelled) == _UUID_LENGTH:
        return spelled
    matches: list[str] = []
    for kind in (OperatorEventType.PARTICLE_SUBJECT_CHANGED, OperatorEventType.SUBJECTS_RELINKED):
        events = await list_events(
            session, ref_kind=EventRefKind.PARTICLE, ref_id=particle_id, event_type=kind, limit=1000
        )
        matches += [e.event_id for e in events if e.event_id.startswith(spelled)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        _echo(f"No subject write on this belief matches {spelled!r}.", err=True)
    else:
        _echo(f"{spelled!r} matches {len(matches)} subject writes; pass more of the id.", err=True)
    raise typer.Exit(1)


async def _linked_subject(session: AsyncSession, particle_id: str, spelled: str) -> str:
    """The one subject of this belief that ``spelled`` names, or exit.

    Matched against the belief's own links only: a full id, an id prefix, or a
    canonical name or alias, case-insensitively. A spelling that names two of
    them is refused with both ids listed.
    """
    from particles.store.particle_store import get_particle
    from particles.store.subject_store import get_subject

    target = await get_particle(session, particle_id)
    if target is None:
        _echo(f"Particle {particle_id!r} not found.", err=True)
        raise typer.Exit(1)
    wanted = spelled.strip()
    folded = wanted.casefold()
    matches: list[str] = []
    for sid in target.subject_ids:
        subject = await get_subject(session, sid)
        names = [] if subject is None else [subject.canonical_name, *subject.aliases]
        by_id = sid == wanted or (len(wanted) >= 4 and sid.startswith(wanted))
        if by_id or any(n.strip().casefold() == folded for n in names):
            matches.append(sid)
    if not matches:
        _echo(f"The belief has no subject matching {spelled!r}.", err=True)
        raise typer.Exit(1)
    if len(matches) > 1:
        _echo(f"{spelled!r} names {len(matches)} of the belief's subjects:", err=True)
        for sid in matches:
            _echo(f"  {sid}", err=True)
        _echo("Pass the id instead.", err=True)
        raise typer.Exit(1)
    return matches[0]


async def _print_change(session: AsyncSession, result: Any) -> None:
    from particles.store.subject_store import get_subject

    async def _label(sid: str) -> str:
        subject = await get_subject(session, sid)
        return f"{subject.canonical_name} ({sid[:8]}…)" if subject else f"{sid[:8]}…"

    before = [await _label(sid) for sid in result.before]
    after = [await _label(sid) for sid in result.after]
    _echo(f"  before  {', '.join(before) or '(no subject)'}")
    _echo(f"  after   {', '.join(after) or '(no subject)'}")
    _echo(f"  event   {result.event_id}")
    if result.subjectless:
        _echo("The belief has no subject now; it returns to the subjectless queue.")


async def _particle_change_subject(
    id_prefix: str, from_subject: str, to_subject: str | None
) -> None:
    """Resolve the belief and its link, then change it.

    Local store only, and not gated on ``mcp.write.enabled_stores``, as
    ``particle retract`` is not: this is the operator's own hand on their own
    store.
    """
    from particles.api.cli._remote import ensure_local
    from particles.operations.subject_change import change_subject
    from particles.store.subject_store import get_subject

    ensure_local("particle change-subject")

    async with session_scope() as session:
        particle_id = await _resolve_particle_id(session, id_prefix)
        from_id = await _linked_subject(session, particle_id, from_subject)
        to_id: str | None = None
        to_name: str | None = None
        if to_subject is not None:
            value = to_subject.strip()
            # An id only when a full UUID names a subject: ``get_subject`` also
            # matches a prefix, so a short name could otherwise be read as an
            # unrelated subject's id, or raise on an ambiguous one.
            if len(value) == _UUID_LENGTH and await get_subject(session, value) is not None:
                to_id = value
            else:
                to_name = value
        try:
            result = await change_subject(
                session,
                store=DEFAULT_STORE,
                particle_id=particle_id,
                from_subject_id=from_id,
                to_subject_id=to_id,
                to_subject_name=to_name,
                remove=to_subject is None,
                actor=CHANGE_SUBJECT_ACTOR,
                commit_under_lock=True,
            )
        except ValueError as exc:
            _echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        _echo(f"Changed a subject of {particle_id[:8]}…")
        await _print_change(session, result)


async def _particle_undo_subject(id_prefix: str, event_id: str) -> None:
    """Resolve the belief, then undo the named subject write."""
    from particles.api.cli._remote import ensure_local
    from particles.operations.subject_change import undo_subject_change

    ensure_local("particle undo-subject")

    async with session_scope() as session:
        particle_id = await _resolve_particle_id(session, id_prefix)
        full_event_id = await _subject_event_id(session, particle_id, event_id.strip())
        try:
            result = await undo_subject_change(
                session,
                store=DEFAULT_STORE,
                particle_id=particle_id,
                event_id=full_event_id,
                actor=UNDO_SUBJECT_ACTOR,
                commit_under_lock=True,
            )
        except ValueError as exc:
            _echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        _echo(f"Undid event {full_event_id[:8]}… on {particle_id[:8]}…")
        await _print_change(session, result)


@particle_app.command("restore")
def particle_restore_cmd(
    particle_id: str | None = typer.Argument(
        None, help="The retired claim's ID (prefix OK); omit it with --from-entry"
    ),
    replacement: str = typer.Option(
        ...,
        "--replacement",
        help=(
            "What the replacing claim was: 'wrong' retracts it, 'holds' keeps both "
            "claims current. Required: the two fail in opposite directions"
        ),
    ),
    from_entry: str | None = typer.Option(
        None,
        "--from-entry",
        help=(
            "Restore every claim whose replacement came from this corpus entry "
            "(prefix OK) within mcp.recall.digest_retirement_window_days"
        ),
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan without writing"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt"),
) -> None:
    """Return a claim an automatic rung retired as replaced.

    Covers the retirements that name a replacing claim: an update, a document
    supersession, a re-anchor restatement. The retired row is never revived. A
    successor is minted with the claim's content, confidence, provenance,
    subjects and embedding, and a RETIREMENT_RESTORED event records the
    ruling. With ``--replacement wrong`` the replacing claim is retracted under
    operator authority, so a re-extraction of it is held for review. With
    ``--replacement holds`` both claims stay ACTIVE, and the restored claim is
    never again retired by a replacement: a later conflicting claim is held for
    review. The session-start digest prints this command for each source that
    retired claims since your last session.
    """
    if replacement not in ("wrong", "holds"):
        _echo("--replacement must be 'wrong' or 'holds'.", err=True)
        raise typer.Exit(1)
    if (particle_id is None) == (from_entry is None):
        _echo("Give a particle ID or --from-entry, not both and not neither.", err=True)
        raise typer.Exit(1)
    run(_particle_restore(particle_id, from_entry, replacement, dry_run=dry_run, yes=yes))


#: Event actor for an operator restore.
RESTORE_ACTOR = "cli:particle-restore"


def _one_line(text: str) -> str:
    """Stored text on one line, its own line breaks and tabs folded to spaces."""
    return " ".join(text.split())


async def _particle_restore(
    id_prefix: str | None,
    entry_prefix: str | None,
    ruling: str,
    *,
    dry_run: bool,
    yes: bool,
) -> None:
    """Resolve, show, confirm, then restore each claim."""
    from particles.api.cli._remote import ensure_local
    from particles.operations.retirement_restore import (
        RestoreRefused,
        check_restorable,
        replacement_of,
        restore_retirement,
        retired_by_entry,
    )
    from particles.store.particle_store import get_particle

    ensure_local("particle restore")

    async with session_scope() as session:
        if entry_prefix is not None:
            from particles.api.cli.corpus import _resolve_entry_id

            entry_id = await _resolve_entry_id(session, entry_prefix)
            targets = await retired_by_entry(session, entry_id)
            if not targets:
                _echo(f"No retired claim whose replacement came from {entry_id[:8]} is restorable.")
                return
        else:
            assert id_prefix is not None
            found = await get_particle(session, await _resolve_particle_id(session, id_prefix))
            if found is None:  # pragma: no cover — the resolver already exits on a miss
                _echo(f"Particle {id_prefix!r} not found.", err=True)
                raise typer.Exit(1)
            try:
                await check_restorable(session, found)
            except RestoreRefused as exc:
                _echo(f"Error: {exc}", err=True)
                raise typer.Exit(1) from exc
            targets = [found]
        for target in targets:
            replaced_by = await replacement_of(session, target)
            reason = target.status_reason.value if target.status_reason else ""
            _echo(f"  {target.id}  ({reason})")
            # One line per claim: ``_echo`` escapes control characters, and
            # flattening keeps a claim's own line breaks from forging a line.
            _echo(f"    retired     {_one_line(target.content)}")
            if replaced_by is not None:
                _echo(f"    replacement {_one_line(replaced_by.content)}  [{replaced_by.id[:8]}]")
    verb = "retract each replacement" if ruling == "wrong" else "keep both claims current"
    _echo(f"\nRuling: the replacement {'was wrong' if ruling == 'wrong' else 'holds'} ({verb}).")
    if dry_run:
        _echo("--dry-run: nothing written.")
        return
    if not yes:
        confirm(f"\nRestore {len(targets)} claim(s)?", abort=True)

    async with session_scope(write=True) as session:  # writer lock
        outcomes = []
        for target in targets:
            try:
                outcomes.append(
                    await restore_retirement(
                        session, target.id, ruling, actor=RESTORE_ACTOR, store=DEFAULT_STORE
                    )
                )
            except (RestoreRefused, ValueError) as exc:
                _echo(f"Error: {exc}", err=True)
                raise typer.Exit(1) from exc
        await session.commit()

    for outcome in outcomes:
        line = f"Restored {outcome.retired.id[:8]} as {outcome.successor.id[:8]}"
        if outcome.retracted and outcome.replacement is not None:
            line += f"; retracted {outcome.replacement.id[:8]}"
        _echo(line + ".")
        for original in outcome.reanchored:
            _echo(
                f"  {original[:8]} was restated as history of this claim; restore it the "
                f"same way if it still holds: particles particle restore {original[:8]} "
                "--replacement holds"
            )
        if outcome.fixture_note:
            _echo(f"  {outcome.fixture_note}")


@particle_app.command("reclassify")
def particle_reclassify_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK, first 8 chars)"),
    modality: str = typer.Option(
        ...,
        "--modality",
        help="The new default: FALSIFIABLE, EVALUATIVE, EXPERIENTIAL, or CONSTITUTIVE",
    ),
    reason: str = typer.Option(
        ..., "--reason", help="Why the default is wrong; recorded in the event log"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan without writing"),
) -> None:
    """Set one claim's adjudicability default by operator verdict.

    The default (`assertion_modality`) decides whether the write path may
    arbitrate the claim against another: only FALSIFIABLE claims are compared,
    superseded, or filed as an INCONSISTENCY. The extractor sets it once; this
    verb corrects it for one claim. The verdict is pinned: `particles modality`
    never overwrites it. The event log records a MODALITY_RECLASSIFIED event
    with the reason and the prior and new values.

    Content, confidence, provenance and status do not change. A claim an
    earlier arbitration retired stays retired. The next `particles memory
    consolidate` run re-pairs the claim under its new default.
    """
    from particles.core.schema import AssertionModality

    try:
        target = decode_known(AssertionModality, modality.strip().upper())
    except ValueError:
        valid = ", ".join(m.value for m in AssertionModality)
        _echo(f"Unknown modality {modality!r}. Valid: {valid}.", err=True)
        raise typer.Exit(1) from None
    if not reason.strip():
        _echo("--reason must be non-empty.", err=True)
        raise typer.Exit(1)
    run(_particle_reclassify(particle_id, target, reason, dry_run=dry_run))


#: Event actor for an operator verdict on a claim's adjudicability default.
RECLASSIFY_ACTOR = "cli:particle-reclassify"


async def _particle_reclassify(
    id_prefix: str, modality: AssertionModality, reason: str, *, dry_run: bool
) -> None:
    """Resolve, show, then write the operator verdict."""
    from particles.api.cli._remote import ensure_local
    from particles.operations.modality import particle_stamp, reclassify_particle
    from particles.store.particle_store import get_particle

    ensure_local("particle reclassify")

    async with session_scope() as session:
        particle_id = await _resolve_particle_id(session, id_prefix)
        target = await get_particle(session, particle_id)
        stamped = await particle_stamp(session, particle_id)
    if target is None:  # pragma: no cover — the resolver already exits on a miss
        _echo(f"Particle {id_prefix!r} not found.", err=True)
        raise typer.Exit(1)

    classifier = stamped[0].classifier if stamped is not None else "unknown"
    _echo(f"  {particle_id}")
    _echo(f"  status      {target.status.value}")
    _echo(f"  content     {target.content}")
    _echo(f"  modality    {target.assertion_modality.value} (set by {classifier})")
    _echo(f"  new         {modality.value}")
    _echo(f"  reason      {reason}")

    if dry_run:
        _echo("\n--dry-run: nothing written.")
        return

    async with session_scope(write=True) as session:  # writer lock
        result = await reclassify_particle(
            session, particle_id, modality, reason=reason, actor=RECLASSIFY_ACTOR
        )
        await session.commit()

    if result.prior == result.modality:
        _echo(f"\nPinned {particle_id[:8]}… at {modality.value} by operator verdict.")
    else:
        _echo(
            f"\nReclassified {particle_id[:8]}… {result.prior.value} → {modality.value}; "
            "reason recorded."
        )
    _echo("The next `particles memory consolidate` run re-pairs it under the new default.")


@particle_app.command("date")
def particle_date_cmd(
    particle_id: str = typer.Argument(..., help="Particle ID (prefix OK, first 8 chars)"),
    valid_from: str | None = typer.Option(
        None,
        "--from",
        help="The date the claim begins to hold (ISO-8601; a bare date means the start "
        "of that day, UTC). Omit with --clear to remove the record.",
    ),
    kind: str | None = typer.Option(
        None,
        "--kind",
        help="EVENT (a moment: the claim is about that date and no other) or STATE "
        "(a span: it holds from that date until it closes).",
    ),
    reason: str = typer.Option(
        ..., "--reason", help="Why the record is being set; recorded in the event log"
    ),
    clear: bool = typer.Option(False, "--clear", help="Remove the world-time record"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan without writing"),
) -> None:
    """Set one claim's world-time start by operator verdict.

    `valid_from` and `valid_kind` say when a claim begins to hold and whether
    it is a moment or a span; `particles query --during` reads them. The
    extractor sets them when the source states a start, and `particles
    validity` reads a default off the dates in a claim's prose; this verb
    corrects one claim. The verdict is pinned: `particles validity` never
    overwrites it. The event log records a PARTICLE_DATED event with the
    reason and the values.

    Content, confidence, provenance, status and `valid_until` do not change.
    An EVENT cannot be set on a claim that carries a `valid_until`: a moment
    has one end.
    """
    from datetime import UTC, datetime

    from particles.core.schema import ValidKind

    if not reason.strip():
        _echo("--reason must be non-empty.", err=True)
        raise typer.Exit(1)
    if clear and (valid_from is not None or kind is not None):
        _echo("--clear takes no --from or --kind.", err=True)
        raise typer.Exit(1)
    if not clear and (valid_from is None or kind is None):
        _echo("--from and --kind are both required (or pass --clear).", err=True)
        raise typer.Exit(1)
    start: datetime | None = None
    target: ValidKind | None = None
    if not clear:
        assert valid_from is not None and kind is not None
        try:
            start = datetime.fromisoformat(valid_from)
        except ValueError:
            _echo(
                f"Invalid --from value {valid_from!r}: expected an ISO-8601 date or datetime.",
                err=True,
            )
            raise typer.Exit(1) from None
        if start.tzinfo is None:
            start = start.replace(tzinfo=UTC)
        try:
            target = ValidKind(kind.strip().upper())
        except ValueError:
            _echo(f"Unknown kind {kind!r}. Valid: EVENT, STATE.", err=True)
            raise typer.Exit(1) from None
    run(_particle_date(particle_id, start, target, reason, dry_run=dry_run))


async def _particle_date(
    id_prefix: str,
    valid_from: datetime | None,
    valid_kind: ValidKind | None,
    reason: str,
    *,
    dry_run: bool,
) -> None:
    """Resolve, show, then write the operator verdict."""
    from particles.api.cli._remote import ensure_local
    from particles.operations.validity import date_particle
    from particles.store.particle_store import get_particle

    ensure_local("particle date")

    async with session_scope() as session:
        particle_id = await _resolve_particle_id(session, id_prefix)
        target = await get_particle(session, particle_id)
    if target is None:  # pragma: no cover — the resolver already exits on a miss
        _echo(f"Particle {id_prefix!r} not found.", err=True)
        raise typer.Exit(1)

    current = target.valid_from.date().isoformat() if target.valid_from else "none"
    current_kind = target.valid_kind.value if target.valid_kind else "unkinded"
    _echo(f"  {particle_id}")
    _echo(f"  status      {target.status.value}")
    _echo(f"  content     {target.content}")
    _echo(f"  valid_from  {current} ({current_kind})")
    if valid_from is None:
        _echo("  new         cleared")
    else:
        assert valid_kind is not None
        _echo(f"  new         {valid_from.date().isoformat()} ({valid_kind.value})")
    _echo(f"  reason      {reason}")

    if dry_run:
        _echo("\n--dry-run: nothing written.")
        return

    async with session_scope(write=True) as session:  # writer lock
        try:
            await date_particle(
                session, particle_id, valid_from=valid_from, valid_kind=valid_kind, reason=reason
            )
        except ValueError as exc:
            _echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from None
        await session.commit()

    if valid_from is None:
        _echo(f"\nCleared the world-time record on {particle_id[:8]}…; reason recorded.")
    else:
        assert valid_kind is not None
        _echo(
            f"\nDated {particle_id[:8]}… from {valid_from.date().isoformat()} "
            f"({valid_kind.value}) by operator verdict; reason recorded."
        )


@particle_app.command("search")
def particle_search_cmd(
    fingerprint: str = typer.Option(
        ...,
        "--fingerprint",
        help="Context fingerprint (full SHA-256 hex or prefix ≥ 8 chars)",
    ),
    limit: int = typer.Option(50, "--limit", help="Maximum particles to list"),
) -> None:
    """List particles sharing a context fingerprint."""
    run(_particle_search(fingerprint, limit))


async def _particle_search(fingerprint: str, limit: int) -> None:
    from sqlalchemy import select

    from particles.api.cli._remote import ensure_local
    from particles.store.particle_store import ParticleRow

    ensure_local("particle search")

    fp = fingerprint.lower().strip()
    if len(fp) < 8:
        _echo("Fingerprint prefix must be at least 8 hex characters.", err=True)
        raise typer.Exit(1)
    if any(ch not in "0123456789abcdef" for ch in fp):
        _echo("Fingerprint must be hexadecimal.", err=True)
        raise typer.Exit(1)

    async with session_scope() as session:
        if len(fp) == 64:
            stmt = select(ParticleRow).where(ParticleRow.context_fingerprint == fp)
        else:
            stmt = select(ParticleRow).where(
                ParticleRow.context_fingerprint.like(
                    f"{escape_like_pattern(fp)}%", escape=LIKE_ESCAPE
                )
            )
        result = await session.execute(stmt.limit(limit))
        rows = result.scalars().all()

        if not rows:
            _echo(f"No particles found with fingerprint {fp[:16]}….", err=True)
            raise typer.Exit(1)

        _echo(f"{len(rows)} particle(s) sharing fingerprint {fp[:16]}…:")
        _echo("")
        for r in rows:
            content_preview = r.content if len(r.content) <= 80 else r.content[:77] + "…"
            _echo(f"  {r.id[:8]}…  [{r.status}]  {content_preview}")
