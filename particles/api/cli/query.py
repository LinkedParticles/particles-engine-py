# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""query verb — natural-language Q&A over the particle store."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import typer

from particles.api.cli import app, run
from particles.api.cli._claude_code import harness_session_id, server_project_key
from particles.api.cli._terminal import clip, terminal_echo, terminal_field
from particles.api.client import Backend, get_backend
from particles.api.client.served import report
from particles.config import get_config
from particles.core.open_enum import decode_known
from particles.core.schema import (
    AnswerFailureCause,
    AssertionModality,
    AudienceHint,
    LinkBand,
    ObjectShape,
    QueryRequest,
    QueryResponse,
    StructuralGroupBy,
    TimeWindow,
    VocabularyReport,
    WindowHit,
)
from particles.db import DEFAULT_STORE
from particles.store.session_exposure_store import ServedBelief, ServedResult

#: Per-cause operator advice for a failed answer call. The provider's own
#: message names *what* broke; these name what the operator can do about it,
#: which differs enough between the two classes that collapsing them into one
#: banner sent operators looking for a network fault when the real cause was
#: their own token cap.
_ANSWER_FAILURE_ADVICE: dict[AnswerFailureCause, str] = {
    AnswerFailureCause.BUDGET: (
        "The model returned no text within its token budget — an "
        "extended-thinking model spends thinking tokens from the same "
        "allowance. Raise query.answer_max_tokens (and "
        "query.answer_retry_max_tokens, already tried once)."
    ),
    AnswerFailureCause.PROVIDER: (
        "The provider call itself failed (billing, network, or a refusal) — "
        "this is not a token-budget problem."
    ),
}


def _render_attribution(result: QueryResponse) -> None:
    """The grounded answer's attribution footer.

    One count line, then each cited particle once under the handle the answer
    cites it by. An invalid citation is a warning (stderr).
    """
    from particles.core.schema import AttributionKind
    from particles.operations.query.grounding import composed_particles, particle_handles

    attribution = result.answer_attribution
    if attribution is None:
        return
    shown = composed_particles(result.particles, result.narrative_constituents)
    handles = particle_handles(shown)
    by_id = {p.id: p for p in shown}
    counts = " · ".join(f"{attribution.count(kind)} {kind.value}" for kind in AttributionKind)
    terminal_echo(f"\nAttribution: {counts}")
    cited = dict.fromkeys(pid for s in attribution.sentences for pid in s.cited_ids)
    for pid in cited:
        particle = by_id.get(pid)
        if particle is not None:
            terminal_echo(f"  [{handles[pid]}] {terminal_field(clip(particle.content, 80))}")
    invalid = attribution.invalid_citation_count
    if invalid:
        terminal_echo(
            f"⚠  {invalid} citation(s) named a particle that was not retrieved for this "
            "answer. A sentence left with no valid citation is labelled [unattributed].",
            err=True,
        )


def _answer_failure_lines(result: QueryResponse) -> list[str]:
    """The stderr disclosure for an answer that degraded to the listing."""
    lines = [f"⚠  Answer generation failed: {result.answer_generation_error}"]
    cause = result.answer_generation_error_cause
    if cause is not None:
        lines.append(f"   {cause.value}: {_ANSWER_FAILURE_ADVICE[cause]}")
    return lines


@app.command("query")
def query_cmd(
    question: str | None = typer.Argument(
        None,
        help="Natural language question. Omit it with structural claim flags "
        "for the deterministic (no-LLM) modes.",
    ),
    min_confidence: float = typer.Option(0.0, help="Minimum confidence threshold"),
    audience: str = typer.Option("GENERAL", help="GENERAL, EXPERT, or REGULATORY"),
    top_k: int | None = typer.Option(
        None,
        help="Number of particles to retrieve (default: query.default_top_k, 40).",
    ),
    subject: str | None = typer.Option(
        None,
        "--subject",
        help="Filter to particles about this subject: an ID, an ID prefix, or a name or alias",
    ),
    tag: list[str] = typer.Option(
        [],
        "--tag",
        help="Filter by taxonomy tag (subtree-expanded; repeatable)",
    ),
    include_ancestors: bool = typer.Option(
        False,
        "--include-ancestors",
        help="Match particles tagged with a broader ancestor of each --tag as well "
        "(up-expansion over taxonomy parent links)",
    ),
    show_particles: bool = typer.Option(
        False,
        "--show-particles",
        help="Print retrieved particles with scores before the answer. When the "
        "answer refuses, this also asks for the nearest beliefs, which are "
        "otherwise withheld as likely unrelated.",
    ),
    show_source: bool = typer.Option(
        False,
        "--show-source",
        help="After the answer, print the source passage behind each of the top "
        "hits, labelled exact (hash-verified chunk), located (best term overlap; "
        "not verified), or whole source. Display only: never affects ranking. "
        "`particles particle source <id>` does the same for one belief.",
    ),
    contestedness: bool = typer.Option(
        False,
        "--contestedness",
        help="Show per-result contestedness: the max−min spread of effective "
        "confidence across your policy set (local + adopted lenses). "
        "Absent when fewer than two policies are configured.",
    ),
    include_document_meta: bool = typer.Option(
        False,
        "--include-document-meta",
        help="Include DOCUMENT_META particles (claims about a source's own structure)",
    ),
    include_non_asserted: bool = typer.Option(
        False,
        "--include-non-asserted",
        help="Include non-asserted particles: a document's rejected / superseded / "
        "deferred / counterfactual prose (polarity DECLINED / HYPOTHETICAL)",
    ),
    assertion_modality: str | None = typer.Option(
        None,
        "--assertion-modality",
        help="Filter to one modality: FALSIFIABLE, EVALUATIVE, EXPERIENTIAL, or "
        "CONSTITUTIVE. Omit to return every modality.",
    ),
    store: list[str] = typer.Option(
        [],
        "--store",
        help="Federate the query across these store handles (repeatable). "
        "Omit to query the default store. The first handle is the viewer whose "
        "trust policy ranks the merged results.",
    ),
    predicate: str | None = typer.Option(
        None,
        "--predicate",
        help="Filter to claims whose predicate term equals this string "
        "(case-insensitive, exact: a CURIE and its expanded IRI are different "
        "strings; discover terms with --predicates).",
    ),
    object_eq: str | None = typer.Option(
        None,
        "--object-eq",
        help="Filter to claims whose object equals this value (typed when both "
        "sides normalize, i.e. numbers and ISO dates; else case-insensitive text).",
    ),
    object_gt: str | None = typer.Option(
        None,
        "--object-gt",
        help="Filter to claims whose object is greater than this number or "
        "ISO date. Claims whose object would not normalize are excluded and "
        "the exclusion count disclosed.",
    ),
    object_lt: str | None = typer.Option(
        None,
        "--object-lt",
        help="Filter to claims whose object is less than this number or ISO "
        "date (same normalization and disclosure as --object-gt).",
    ),
    object_contains: str | None = typer.Option(
        None,
        "--object-contains",
        help="Filter to claims whose object contains this substring "
        "(case-insensitive; works on every term kind).",
    ),
    count: bool = typer.Option(
        False,
        "--count",
        help="Deterministic aggregate: the number of matching claims with "
        "their effective-confidence distribution. No question, no LLM call.",
    ),
    group_by: str | None = typer.Option(
        None,
        "--group-by",
        help="Deterministic aggregate: bucket matching claims by 'subject', "
        "'predicate', or 'object' with per-bucket counts and confidence "
        "distribution. No question, no LLM call.",
    ),
    min_effective_confidence: float | None = typer.Option(
        None,
        "--min-effective-confidence",
        help="Explicit confidence floor for the aggregate modes; excluded rows "
        "are disclosed. There is no default floor.",
    ),
    predicates: bool = typer.Option(
        False,
        "--predicates",
        help="List the distinct predicate terms with kind and claim count: "
        "the vocabulary the exact-string --predicate filter matches against.",
    ),
    vocabulary: bool = typer.Option(
        False,
        "--vocabulary",
        help="Report the store's vocabulary: each canonical predicate with its "
        "surface forms, claim count, object value shapes, the subject classes "
        "it attaches to, and its alignment, under a header of subject "
        "alignment and class counts and confirmed modelling decisions. "
        "Computed at read time, never stored. No question, no LLM call.",
    ),
    output_format: str = typer.Option(
        "table",
        "--format",
        help="Output format for --vocabulary: 'table' (default) or 'json'.",
    ),
    grounded: bool | None = typer.Option(
        None,
        "--grounded/--ungrounded",
        help="Grounded answer: every sentence cites the retrieved particle ids it "
        "rests on, and a sentence the model added is labelled [inference] (drawn "
        "over cited claims) or [background] (from nothing in the store). Cited ids "
        "are checked against the retrieved set and nothing is dropped. Default: "
        "query.grounded_answers.",
    ),
    during: str | None = typer.Option(
        None,
        "--during",
        help="Answer about a period of world time, START..END (ISO-8601 dates, "
        "inclusive; either side may be empty: 2026-10-10.. or ..2026-10-16). "
        "Selects the claims that began in the window or were in force during "
        "it, before ranking; without a question, lists them in date order. A "
        "retired claim is admitted for the period it held, marked. Reads "
        "valid_from; undated claims are counted, never placed.",
    ),
    on: str | None = typer.Option(
        None,
        "--on",
        help="The point form of --during: what held or happened on this date "
        "(ISO-8601). An EVENT on the date, a STATE whose interval covers it.",
    ),
    as_of: str | None = typer.Option(
        None,
        "--as-of",
        help="Answer as of this past instant (ISO-8601; a bare date means the "
        "start of that day, UTC): what did the store believe at T, and why did "
        "it stop believing it? Retired hits carry their supersession crossing; "
        "retirements the store cannot date are excluded with a disclosure line "
        ". A future instant is rejected.",
    ),
) -> None:
    """Query the particle store with a natural language question."""
    if output_format not in ("table", "json"):
        terminal_echo(f"Unknown --format {output_format!r}. Valid: table, json.", err=True)
        raise typer.Exit(1)
    if output_format == "json" and not vocabulary:
        terminal_echo("--format json applies to --vocabulary only.", err=True)
        raise typer.Exit(1)
    backend = get_backend()
    window = _parse_window(during, on)
    as_of_dt: datetime | None = None
    if as_of is not None:
        try:
            as_of_dt = datetime.fromisoformat(as_of)
        except ValueError:
            terminal_echo(
                f"Invalid --as-of value {as_of!r}: expected an ISO-8601 date or "
                "datetime (e.g. 2000-01-01 or 2006-08-24T12:00:00+00:00).",
                err=True,
            )
            raise typer.Exit(1) from None
    resolved_subject: str | None = None
    if subject is not None:
        # The local backend and a remote engine resolve the same ID, ID prefix,
        # name or alias, and refuse the same ambiguity.
        try:
            s = run(backend.subject_show(subject, by_name=True))
        except ValueError as exc:
            terminal_echo(str(exc), err=True)
            raise typer.Exit(1) from None
        if s is None:
            terminal_echo(f"No subject matches {subject!r} by ID, ID prefix, or name.", err=True)
            raise typer.Exit(1)
        resolved_subject = s.id
    modality: AssertionModality | None = None
    if assertion_modality is not None:
        try:
            modality = decode_known(AssertionModality, assertion_modality.strip().upper())
        except ValueError:
            valid = ", ".join(m.value for m in AssertionModality)
            terminal_echo(
                f"Unknown assertion modality {assertion_modality!r}. Valid: {valid}.", err=True
            )
            raise typer.Exit(1) from None
    group_by_val: StructuralGroupBy | None = None
    if group_by is not None:
        try:
            group_by_val = StructuralGroupBy(group_by.strip().lower())
        except ValueError:
            valid = ", ".join(g.value for g in StructuralGroupBy)
            terminal_echo(f"Unknown --group-by axis {group_by!r}. Valid: {valid}.", err=True)
            raise typer.Exit(1) from None
    try:
        req = QueryRequest(
            question=question,
            min_confidence=min_confidence,
            audience=AudienceHint(audience),
            # the configured default, read at call time.
            top_k=top_k if top_k is not None else get_config().query.default_top_k,
            subject_id=resolved_subject,
            tags=list(tag),
            include_ancestors=include_ancestors,
            include_document_meta=include_document_meta,
            include_non_asserted=include_non_asserted,
            assertion_modality=modality,
            include_contestedness=contestedness,
            as_of=as_of_dt,
            window=window,
            predicate=predicate,
            object_eq=object_eq,
            object_gt=object_gt,
            object_lt=object_lt,
            object_contains=object_contains,
            count=count,
            group_by=group_by_val,
            min_effective_confidence=min_effective_confidence,
            list_predicates=predicates,
            list_vocabulary=vocabulary,
            grounded=grounded,
            # the flag that prints the retrieved particles is also
            # the one that asks for them when the answer refuses.
            include_refused_candidates=show_particles,
        )
    except ValueError as exc:
        # Pydantic validation — e.g. a future --as-of instant,
        # a question combined with an aggregate, or a non-comparable
        # --object-gt/--object-lt bound.
        terminal_echo(f"Invalid query request: {exc}", err=True)
        raise typer.Exit(1) from None
    if store and show_source:
        # Hydration reads one store's corpus; federated hits span several.
        terminal_echo(
            "--show-source is not available with --store federation; run "
            "`particles particle source <id>` against the store holding the hit.",
            err=True,
        )
        raise typer.Exit(1)
    if store:
        if backend.remote:
            terminal_echo(
                "--store federation runs locally and is not available against a remote engine.",
                err=True,
            )
            raise typer.Exit(1)
        from particles.operations.query import query_federated

        result = run(query_federated(list(store), req))
    else:
        result = run(backend.query(req))
    _render_result(
        result,
        req,
        backend,
        output_format=output_format,
        show_source=show_source,
        show_particles=show_particles,
        contestedness=contestedness,
        as_of_dt=as_of_dt,
    )
    if not store:
        # A federated answer spans several stores, so no one store's record
        # can say what it served.
        _record_served(
            result,
            req,
            show_particles=show_particles,
            contestedness=contestedness,
            show_source=show_source,
        )


def _printed_indices(
    result: QueryResponse,
    req: QueryRequest,
    *,
    show_particles: bool,
    contestedness: bool = False,
    show_source: bool = False,
) -> list[int]:
    """Which retrieved hits the command printed, by rank.

    A listing prints every claim it returns. An answer prints the particles its
    attribution footer cites and the ones a contested line names. With
    ``--show-particles``, with a ``--contestedness`` table, or under a refusal
    that still returns its nearest beliefs, it prints them all, and
    ``--show-source`` prints the top hits' passages. A vocabulary report and an
    aggregate print no belief. Keep this in step with :func:`_render_result`.
    """
    n = len(result.particles)
    if req.list_vocabulary:
        return []
    if req.is_window_listing:
        printed = {i for i, hit in enumerate(result.window_hits[:n]) if hit is not None}
    elif (
        req.is_structural_mode
        or show_particles
        or result.answer_refused
        or (contestedness and result.contestedness)
    ):
        return list(range(n))
    else:
        printed = set()
        if result.answer_attribution is not None:
            index = {p.id: i for i, p in enumerate(result.particles)}
            for sentence in result.answer_attribution.sentences:
                printed.update(index[pid] for pid in sentence.cited_ids if pid in index)
        printed.update(i for i, badge in enumerate(result.contested[:n]) if badge is not None)
    if show_source:
        printed.update(range(min(n, get_config().source_passage.query_show_limit)))
    return sorted(printed)


def _record_served(
    result: QueryResponse,
    req: QueryRequest,
    *,
    show_particles: bool,
    contestedness: bool,
    show_source: bool,
) -> None:
    """Report the beliefs this command printed, before it exits.

    Bounded and fail-open: a report that cannot be built, or a write that fails
    or cannot take the writer lock in time, is logged and dropped, and the
    command's output is already printed.
    """

    def _build() -> ServedResult | None:
        printed = _printed_indices(
            result,
            req,
            show_particles=show_particles,
            contestedness=contestedness,
            show_source=show_source,
        )
        if not req.question and not printed:
            return None
        aligned = len(result.effective_confidences) == len(result.particles)
        badged = len(result.contested) == len(result.particles)
        beliefs = []
        for i in printed:
            badge = result.contested[i] if badged else None
            beliefs.append(
                ServedBelief(
                    particle_id=result.particles[i].id,
                    shown_as="listed",
                    rank=i,
                    effective_confidence=result.effective_confidences[i] if aligned else None,
                    contested_bases=list(badge.bases) if badge is not None else [],
                )
            )
        filters = {
            key: value
            for key, value in req.model_dump(
                mode="json", exclude={"question", "observer_project"}, exclude_defaults=True
            ).items()
            if value not in (None, [], {}, "")
        }
        relevance = result.relevance
        return ServedResult(
            surface="cli:query",
            session_id=harness_session_id(),
            project_key=server_project_key(Path.cwd()) or "",
            observer_scope_applied=req.observer_project is not None,
            beliefs=beliefs,
            retrieved=len(result.particles) + result.withheld_candidates,
            refused=result.answer_refused,
            max_similarity=relevance.max_similarity if relevance is not None else None,
            # The printed size is not captured; the answer and the printed claims stand in.
            result_chars=len(result.answer)
            + sum(len(result.particles[i].content) for i in printed),
            question=req.question or None,
            filters=filters,
        )

    run(report(DEFAULT_STORE, _build))


def _render_result(
    result: QueryResponse,
    req: QueryRequest,
    backend: Backend,
    *,
    output_format: str,
    show_source: bool,
    show_particles: bool,
    contestedness: bool,
    as_of_dt: datetime | None,
) -> None:
    """Print one query result: the listing, the aggregate, or the answer and its notes."""
    if req.list_vocabulary and output_format == "json":
        if result.vocabulary_report is not None:
            # ASCII JSON, so a stored control or format character in a
            # predicate never reaches the terminal raw (security review
            # 2026-10-30-1, AB37).
            import json

            typer.echo(json.dumps(result.vocabulary_report.model_dump(mode="json"), indent=2))
        return
    if req.is_window_listing:
        _render_window_listing(result)
        if show_source:
            _render_sources(backend, result)
        return
    if req.is_structural_mode:
        _render_structural(result, req)
        _render_window_notes(result)
        if show_source:
            _render_sources(backend, result)
        return
    # a refusal (the deterministic below-floor answer, or the §4
    # responder-declared one) relabels its nearest beliefs. They are withheld
    # unless --show-particles asked for them, and then one line
    # says how many and how to list them.
    if result.withheld_candidates:
        terminal_echo(
            f"{result.withheld_candidates} nearest beliefs withheld as likely "
            "unrelated (--show-particles lists them)"
        )
    if show_particles or (result.answer_refused and result.particles):
        if result.answer_refused:
            terminal_echo("Nearest beliefs — likely unrelated:")
        terminal_echo(f"{'CONF':>5}  {'EFF':>5}  {'AGE':>6}  {'EXTRACTOR':<28}  CONTENT")
        terminal_echo("-" * 100)
        for p, eff, pub_at in zip(
            result.particles,
            result.effective_confidences,
            result.content_published_ats or [None] * len(result.particles),
            strict=False,
        ):
            extractor = p.extractor_ref.name if p.extractor_ref else "unknown"
            if pub_at is not None:
                if pub_at.tzinfo is None:
                    pub_at = pub_at.replace(tzinfo=UTC)
                age_days = (datetime.now(UTC) - pub_at).days
                age_str = f"{age_days}d"
            else:
                age_str = "—"
            terminal_echo(
                f"{p.confidence.value:>5.2f}  {eff:>5.2f}  {age_str:>6}  "
                f"{extractor:<28}  {terminal_field(clip(p.content, 60))}"
            )
        terminal_echo("")
    if contestedness and result.contestedness:
        terminal_echo("Contestedness (spread of effective confidence across your policy set):")
        for p, reading in zip(result.particles, result.contestedness, strict=False):
            renderings = sorted(
                reading.renderings, key=lambda r: (-r.effective_confidence, r.policy)
            )
            attributed = ", ".join(f"{r.policy}:{r.effective_confidence:.2f}" for r in renderings)
            claim = terminal_field(clip(p.content, 50))
            terminal_echo(f"  {reading.spread:>5.2f}  {claim:<50}  [{attributed}]")
        terminal_echo("")
    elif contestedness:
        terminal_echo(
            "Contestedness unavailable: fewer than two policies configured "
            "(adopt a lens with `particles trust lens adopt`).\n",
            err=True,
        )
    if result.ranking_degraded:
        # disclosed degradation (warnings to stderr). The
        # hits below were not selected by the question at all.
        terminal_echo(f"⚠  {result.ranking_degraded}", err=True)
    if result.answer_generation_error:
        # Disclosed degradation (warnings to stderr): the "answer"
        # below is the deterministic fallback listing, not generated prose.
        for line in _answer_failure_lines(result):
            terminal_echo(line, err=True)
    terminal_echo(result.answer)
    if result.answer_attribution is not None:
        _render_attribution(result)
    # on a claim-prefiltered semantic query, the coverage
    # footer + the gt/lt non-normalizable disclosure ride below the answer.
    if result.claim_coverage is not None:
        from particles.operations.query.structural import coverage_line, disclosure_lines

        terminal_echo(coverage_line(result.claim_coverage))
        for line in disclosure_lines(result.claim_coverage):
            terminal_echo(f"⚠  {line}", err=True)
    # the composed contested badge — one basis-carrying line per
    # badged result, on by default (contestedness.badge_enabled). Disclosure
    # only; --contestedness above remains the divergence drill-down.
    badge_caveat: str | None = None
    for p, badge in zip(result.particles, result.contested, strict=False):
        if badge is None:
            continue
        versus = f" (vs. p-{badge.inconsistency_id[:8]})" if badge.inconsistency_id else ""
        claim = terminal_field(clip(p.content, 60))
        terminal_echo(f"⚠ contested ({', '.join(badge.bases)}) — {claim}{versus}")
        if badge.caveat:
            badge_caveat = badge.caveat
    if badge_caveat:
        terminal_echo(f"  note: {badge_caveat}")
    if as_of_dt is not None:
        # one line per hit whose belief has since ended — the
        # supersession crossing (current status, the retirement instant + its
        # basis, and the replacing belief). `particle show <id>` on the
        # successor id is the drill-down.
        for p, note in zip(result.particles, result.as_of_notes, strict=False):
            if note is None:
                continue
            line = (
                f"↳ {terminal_field(clip(p.content, 60))} — now {note.status.value}"
                f"{f' ({note.status_reason.value})' if note.status_reason else ''}, "
                f"retired {note.retired_at.isoformat()} [basis: {note.basis}]"
            )
            if note.successor is not None:
                line += (
                    f"; superseded by {note.successor.id[:8]}: {clip(note.successor.content, 60)}"
                )
            terminal_echo(line)
        if result.as_of_excluded_undatable:
            terminal_echo(
                f"\n⚠  {result.as_of_excluded_undatable} retired particle(s) whose "
                "retirement time is not reconstructible were excluded from this "
                "as-of view.",
                err=True,
            )
    _render_window_notes(result)
    if result.truncation_warning:
        terminal_echo(f"\n⚠  {result.truncation_warning}", err=True)
    if result.coverage_gaps:
        terminal_echo(
            f"\n⚠  Coverage gap: {len(result.coverage_gaps)} entries not yet extracted.",
            err=True,
        )
    if show_source:
        _render_sources(backend, result)


def _parse_window(during: str | None, on: str | None) -> TimeWindow | None:
    """Parse ``--during START..END`` / ``--on DATE`` into a window."""
    from particles.core.validity import window_end_of_day, window_for_day

    if during is not None and on is not None:
        terminal_echo("--during and --on are alternatives; pass one.", err=True)
        raise typer.Exit(1)
    if on is not None:
        try:
            return window_for_day(datetime.fromisoformat(on))
        except ValueError:
            terminal_echo(f"Invalid --on value {on!r}: expected an ISO-8601 date.", err=True)
            raise typer.Exit(1) from None
    if during is None:
        return None
    if ".." not in during:
        terminal_echo(
            f"Invalid --during value {during!r}: expected START..END (either side may "
            "be empty, e.g. 2026-10-10..2026-10-16 or 2026-10-10..).",
            err=True,
        )
        raise typer.Exit(1)
    raw_start, raw_end = during.split("..", 1)
    try:
        start = datetime.fromisoformat(raw_start) if raw_start else None
        end = window_end_of_day(datetime.fromisoformat(raw_end)) if raw_end else None
    except ValueError:
        terminal_echo(
            f"Invalid --during value {during!r}: the bounds must be ISO-8601 dates.", err=True
        )
        raise typer.Exit(1) from None
    try:
        return TimeWindow(start=start, end=end)
    except ValueError as exc:
        terminal_echo(f"Invalid --during value: {exc}", err=True)
        raise typer.Exit(1) from None


def _window_hit_label(hit: WindowHit) -> str:
    label = hit.reading.value.lower().replace("_", " ")
    span = hit.valid_from.date().isoformat()
    if hit.closed_at is not None:
        span += f" → {hit.closed_at.date().isoformat()} [{hit.close_basis}]"
    elif hit.valid_kind is not None and hit.valid_kind.value == "STATE":
        span += " → open"
    return f"{label}: {span}"


def _render_window_listing(result: QueryResponse) -> None:
    """Render the deterministic window listing: date order, readings."""
    terminal_echo(f"{'FROM':<10}  {'READING':<9}  {'KIND':<6}  {'EFF':>5}  CONTENT")
    terminal_echo("-" * 100)
    for p, eff, hit in zip(
        result.particles, result.effective_confidences, result.window_hits, strict=False
    ):
        if hit is None:
            continue
        kind = hit.valid_kind.value if hit.valid_kind else "?"
        reading = hit.reading.value.lower().replace("_", " ")
        marker = ""
        if hit.retired is not None:
            marker = f"  [retired {hit.retired.status.value}]"
        if hit.restates is not None:
            marker += f"  [restates p-{hit.restates[:8]}]"
        terminal_echo(
            f"{hit.valid_from.date().isoformat():<10}  {reading:<9}  {kind:<6}  "
            f"{eff:>5.2f}  {terminal_field(clip(p.content, 55))}{marker}"
        )
    terminal_echo("")
    terminal_echo(result.answer)
    _render_window_notes(result)


def _render_window_notes(result: QueryResponse) -> None:
    """The per-hit window readings on a question path and the coverage footer."""
    if result.window is None:
        return
    if result.window_hits and result.particles and result.answer:
        for p, hit in zip(result.particles, result.window_hits, strict=False):
            if hit is None:
                continue
            line = f"↳ {clip(p.content, 60)} — {_window_hit_label(hit)}"
            if hit.retired is not None:
                reason = hit.retired.status_reason
                line += f"; retired {hit.retired.status.value}"
                if reason is not None:
                    line += f" ({reason.value})"
                if hit.retired.successor is not None:
                    line += f", superseded by {hit.retired.successor.id[:8]}"
            if hit.restates is not None:
                line += f"; restates p-{hit.restates[:8]}"
            terminal_echo(line)
    cov = result.window_coverage
    if cov is not None:
        terminal_echo(
            f"Window: {cov.admitted} of {cov.candidates} dated claims admitted; "
            f"{cov.undated} ACTIVE claims undated, {cov.unkinded} unkinded, "
            f"{cov.retired_admitted} retired admitted, {cov.restated} restated."
        )


def _render_sources(backend: Backend, result: QueryResponse) -> None:
    """Print the source passage behind each of the top hits (``--show-source``).

    Runs after the response is final, over its already-ranked particles, so the
    hydrated text cannot influence what was retrieved or how it was ordered.
    """
    from particles.api.cli._source_passage import header_lines
    from particles.operations.source_passage import SourcePassage

    hits = result.particles[: get_config().source_passage.query_show_limit]
    if not hits:
        return

    async def _hydrate() -> list[SourcePassage | None]:
        return [await backend.particle_source(p.id) for p in hits]

    terminal_echo(f"\nSources behind the top {len(hits)} of {len(result.particles)} hit(s):")
    for p, passage in zip(hits, run(_hydrate()), strict=True):
        terminal_echo(f"\n▸ p-{p.id[:8]}  {terminal_field(clip(p.content, 80))}")
        if passage is None:
            terminal_echo("  Match:     unavailable")
            continue
        for line in header_lines(passage):
            terminal_echo(f"  {line}")
        for text_line in passage.text.splitlines():
            terminal_echo(f"  │ {text_line}")


#: The vocabulary table's column heading for each object shape.
_SHAPE_COLUMNS: dict[ObjectShape, str] = {
    ObjectShape.TEXT: "TEXT",
    ObjectShape.NUMERIC: "NUM",
    ObjectShape.DATED: "DATE",
    ObjectShape.URI: "URI",
    ObjectShape.TOKEN: "TOKEN",
}

#: How many subject classes a vocabulary row lists before folding the rest.
_VOCAB_CLASSES_SHOWN = 5


def _joined(pairs: list[tuple[str, int]], limit: int | None = None) -> str:
    shown = pairs if limit is None else pairs[:limit]
    text = " · ".join(f"{name} {n:,}" for name, n in shown)
    if limit is not None and len(pairs) > limit:
        text += f" · +{len(pairs) - limit} more"
    return text


def _render_vocabulary(report: VocabularyReport) -> None:
    """Render the vocabulary report: the store header, then one block per predicate."""
    if report.as_of is not None:
        terminal_echo(
            f"As of {report.as_of.isoformat()}: subjects created and decisions "
            "recorded by then; classes and links as they stand now."
        )
    terminal_echo(
        f"Subjects: {report.subjects_total:,} · aligned {report.subjects_aligned:,} · "
        f"classed {report.subjects_classed:,}"
    )
    if report.aligned_by_namespace:
        bands = " / ".join(band.value for band in LinkBand)
        terminal_echo(
            f"  aligned by namespace, by link band ({bands}; suppress threshold "
            f"{report.link_suppress_threshold:g}):"
        )
        for ns in report.aligned_by_namespace:
            counts = " / ".join(f"{ns.bands.get(band, 0):,}" for band in LinkBand)
            terminal_echo(f"    {ns.namespace:<16} {ns.subjects:>7,}   {counts}")
    if report.classed_by_namespace:
        pairs = [(c.subject_class, c.count) for c in report.classed_by_namespace]
        terminal_echo(f"  classed by namespace: {_joined(pairs)}")
        pairs = [(c.subject_class, c.count) for c in report.classed_by_class]
        terminal_echo(f"  classed by class: {_joined(pairs)}")
    terminal_echo(
        f"Structured claims: {report.structured_claims_total:,} in store · "
        f"{report.claims_in_view:,} in view"
    )
    kinds = [(k.value, n) for k, n in report.object_kinds.items()]
    terminal_echo(f"  object kinds: {_joined(kinds)}")
    shapes = [(k.value, n) for k, n in report.object_shapes.items()]
    terminal_echo(f"  object shapes: {_joined(shapes)}")
    terminal_echo(
        f"Predicates: {report.predicates_distinct:,} distinct terms in "
        f"{report.predicates_canonical:,} canonical forms"
    )
    if report.alignment_source is None:
        terminal_echo("Alignment: no vocabulary document adopted; every predicate is unaligned.")
    else:
        terminal_echo(f"Alignment: from {report.alignment_source}")
    recorded = [(t, n) for t, n in report.modelling_decisions.items() if n]
    line = f"Modelling decisions in the operator log: {sum(n for _, n in recorded):,}"
    terminal_echo(f"{line} ({_joined(recorded)})" if recorded else line)
    terminal_echo("")
    header = "".join(f"{_SHAPE_COLUMNS[s]:>7}" for s in ObjectShape)
    terminal_echo(f"{'CLAIMS':>7}{header}  {'ALN':>3}  PREDICATE  [canonical]")
    terminal_echo("-" * 100)
    pad = " " * (7 + 7 * len(ObjectShape) + 7)
    for row in report.predicates:
        cells = "".join(f"{row.object_shapes.get(s, 0):>7,}" for s in ObjectShape)
        aligned = f"{len(row.alignments)}" if row.alignments else "—"
        canonical = f"  [{row.canonical}]" if row.canonical != row.label else ""
        terminal_echo(
            f"{row.claim_count:>7,}{cells}  {aligned:>3}  {terminal_field(row.label)}{canonical}"
        )
        if len(row.surface_forms) > 1:
            forms = [(terminal_field(f.value), f.claim_count) for f in row.surface_forms]
            terminal_echo(f"{pad}forms: {_joined(forms)}")
        classes = [(terminal_field(c.subject_class), c.count) for c in row.subject_classes]
        terminal_echo(f"{pad}classes: {_joined(classes, _VOCAB_CLASSES_SHOWN)}")
        if row.alignments:
            terminal_echo(f"{pad}aligned: {terminal_field(', '.join(row.alignments))}")
    terminal_echo("")


def _render_structural(result: QueryResponse, req: QueryRequest) -> None:
    """Render a deterministic result (listing / aggregate / vocabulary).

    Every shape ends with the §2.6 coverage footer and any §2.2 / §2.5
    exclusion disclosures — never silently dropped rows.
    """
    from particles.operations.query.structural import coverage_line, disclosure_lines

    if req.list_vocabulary:
        if result.vocabulary_report is not None:
            _render_vocabulary(result.vocabulary_report)
    elif req.list_predicates:
        terminal_echo(f"{'COUNT':>6}  {'KIND':<7}  PREDICATE")
        terminal_echo("-" * 70)
        for info in result.predicate_vocabulary:
            terminal_echo(
                f"{info.claim_count:>6}  {info.kind.value:<7}  {terminal_field(info.value)}"
            )
        terminal_echo("")
    elif result.structural_aggregate is not None:
        agg = result.structural_aggregate
        if agg.group_by is not None:
            terminal_echo(
                f"{'CLAIMS':>6}  {'MIN':>5}  {'MED':>5}  {'MAX':>5}  {agg.group_by.upper()}"
            )
            terminal_echo("-" * 80)
            for bucket in agg.buckets:
                label = f"{bucket.label}  [{bucket.key}]" if bucket.label else bucket.key
                terminal_echo(
                    f"{bucket.claim_count:>6}  {bucket.min_effective_confidence:>5.2f}  "
                    f"{bucket.median_effective_confidence:>5.2f}  "
                    f"{bucket.max_effective_confidence:>5.2f}  {label[:60]}"
                )
            terminal_echo("")
        elif (
            agg.min_effective_confidence is not None
            and agg.median_effective_confidence is not None
            and agg.max_effective_confidence is not None
        ):
            terminal_echo(
                "effective confidence "
                f"min {agg.min_effective_confidence:.2f} / "
                f"median {agg.median_effective_confidence:.2f} / "
                f"max {agg.max_effective_confidence:.2f}"
            )
    elif req.has_claim_filters:
        # Deterministic listing — the --show-particles table with the claim
        # terms in place of the age/extractor columns.
        terminal_echo(f"{'CONF':>5}  {'EFF':>5}  {'PREDICATE':<24}  {'OBJECT':<20}  CONTENT")
        terminal_echo("-" * 100)
        for p, eff in zip(result.particles, result.effective_confidences, strict=False):
            claim = p.structured_claim
            pred = terminal_field(claim.predicate.value) if claim else ""
            obj = terminal_field(claim.object.value) if claim else ""
            terminal_echo(
                f"{p.confidence.value:>5.2f}  {eff:>5.2f}  {pred[:24]:<24}  "
                f"{obj[:20]:<20}  {terminal_field(clip(p.content, 40))}"
            )
        terminal_echo("")
    if result.ranking_degraded:
        terminal_echo(f"⚠  {result.ranking_degraded}", err=True)
    if result.answer_generation_error:
        for line in _answer_failure_lines(result):
            terminal_echo(line, err=True)
    terminal_echo(result.answer)
    if result.claim_coverage is not None:
        terminal_echo(coverage_line(result.claim_coverage))
        for line in disclosure_lines(result.claim_coverage):
            terminal_echo(f"⚠  {line}", err=True)
    if result.as_of is not None and result.as_of_excluded_undatable:
        terminal_echo(
            f"\n⚠  {result.as_of_excluded_undatable} retired particle(s) whose "
            "retirement time is not reconstructible were excluded from this "
            "as-of view.",
            err=True,
        )
