# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""First-run memory audit — the activation-moment census.

``run_memory_audit`` composes the **existing** machinery and adds no detection
of its own: the standard extract pipeline over the harvested snapshots, then
``collect_cards`` finder-normalization seam — **uncapped and
snooze-unfiltered** (an audit is a census, not a worklist) — leverage-ranked
exemplars per class, and ``get_quality_report`` header counts, assembled into
an :class:`AuditReport`.

The harvest itself (file walk, sentinel filter, transcript distillation) is
Surface-side — it reuses the helpers in
``particles/api/cli/_claude_code.py`` and lives with the ``particles audit``
verb (``particles/api/cli/audit.py``); this Engine module receives the
harvested entry ids. ``estimate_extraction`` is the §4 dry-run cost estimate
(source sizes × the extraction chunker × an output model that scales with the
characters each call reads), computed before anything is deposited;
``plan_extraction`` reads the store first so it counts only the sources the
run will actually extract.

The renderer bakes the ADR's honesty stance into the copy (§5/§6, approved
verbatim 2026-07-11): hedged class labels ("potential", "likely-",
"probably-"), the uncalibrated-confidence footnote, disclosed skips, and a
next verb per class — the report is a door into the existing loops, not a
dead end.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import logging
import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, computed_field
from sqlalchemy.ext.asyncio import AsyncSession

from particles import egress
from particles.config import ProviderSelection, TokenPrice, get_config, lookup_by_model
from particles.core.contradiction_disclosure import census_sides, group_pairs
from particles.core.ladders import WITHHELD_REASONS
from particles.core.progress import ProgressEvent
from particles.core.schema import (
    ExtractionStatus,
    JudgeVerdictKind,
    Mutability,
    QualityReport,
    SuggestMode,
    WarcRecordType,
)
from particles.core.status import Status
from particles.corpus.deposit import load_blob
from particles.corpus.store import get_entry_by_uri, list_snapshots_for_entry
from particles.db import store_is_in_memory
from particles.ingest.absence import absences_last
from particles.ingest.ladder_shell import rung_tally
from particles.llm.errors import AccountLevelLLMError, describe_account_level_failure
from particles.llm.usage import (
    LLMUsage,
    UsageAccumulator,
    format_usd,
    render_usage_line,
    track_usage,
)
from particles.operations._llm import (
    llm_circuit_open,
    llm_failure_count,
    llm_trip_count,
    llm_unavailable_cause,
)
from particles.operations.curation.cards import CardKind, CurationCard, DuplicateEdge
from particles.operations.curation.collect import collect_cards
from particles.operations.curation.duplicate_groups import split_card
from particles.operations.curation.leverage import contested_ids_from, score_cards
from particles.operations.curation.session import _attach_particle_briefs
from particles.operations.lint import ContradictionProbeControl
from particles.operations.lint.contradictions import CensusLadder, one_line
from particles.operations.quality import get_quality_report
from particles.store.particle_store import (
    get_census_records,
    get_particle_ids_for_entries,
    get_particles_by_ids,
)

if TYPE_CHECKING:
    from particles.ingest.pipeline import SnapshotOutcome
    from particles.operations.extract_run import BudgetGate

log = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Cost estimate — pure, computed before anything is deposited
# ---------------------------------------------------------------------------


class AuditCost(BaseModel):
    """A dollar range at list price: expected low/high and a hard ceiling (US$)."""

    expected_low_usd: float
    expected_high_usd: float
    ceiling_usd: float
    #: The subject-resolution calls' part of the high end and the ceiling
    #: (none of the low end), so the estimate can say what share they are.
    resolution_usd: float = 0.0


def price_range(
    *,
    input_tokens: int,
    output_tokens_low: int,
    output_tokens_high: int,
    output_tokens_ceiling: int,
    probe_input_tokens: int,
    probe_output_tokens: int,
    extraction_price: TokenPrice | None,
    probe_price: TokenPrice | None,
    retry_input_tokens: int = 0,
    verify_input_tokens: int = 0,
    verify_output_tokens: int = 0,
    verify_price: TokenPrice | None = None,
    resolution_input_tokens: int = 0,
    resolution_output_tokens: int = 0,
    resolution_price: TokenPrice | None = None,
) -> AuditCost | None:
    """Price the audit's token projection, or ``None`` when any spending model is unpriced.

    Pure arithmetic. The low end spends no retries and no probes; the high end
    and the ceiling add the retries' re-sent input and every probe. The probe
    tokens are the audit cap plus the expected §6.6 probes, so the expected
    range spans no probes (low) to all of them (high). The second readings of
    flagged contradictions and the subject-resolution calls
    are priced the same way: none (low) to every one spent (high).
    A partial figure would read as a total, so a single unpriced component
    that is actually spent on prices nothing.
    """
    probes_spent = probe_input_tokens > 0 or probe_output_tokens > 0
    verify_spent = verify_input_tokens > 0 or verify_output_tokens > 0
    resolution_spent = resolution_input_tokens > 0 or resolution_output_tokens > 0
    if (
        extraction_price is None
        or (probes_spent and probe_price is None)
        or (verify_spent and verify_price is None)
        or (resolution_spent and resolution_price is None)
    ):
        return None

    def _extraction(inputs: int, output_tokens: int) -> float:
        return (
            inputs * extraction_price.input + output_tokens * extraction_price.output
        ) / 1_000_000

    probes = 0.0
    if probe_price is not None:
        probes = (
            probe_input_tokens * probe_price.input + probe_output_tokens * probe_price.output
        ) / 1_000_000
    if verify_price is not None:
        probes += (
            verify_input_tokens * verify_price.input + verify_output_tokens * verify_price.output
        ) / 1_000_000
    resolution = 0.0
    if resolution_price is not None:
        resolution = (
            resolution_input_tokens * resolution_price.input
            + resolution_output_tokens * resolution_price.output
        ) / 1_000_000
    with_retries = input_tokens + retry_input_tokens
    return AuditCost(
        expected_low_usd=_extraction(input_tokens, output_tokens_low),
        expected_high_usd=_extraction(with_retries, output_tokens_high) + probes + resolution,
        ceiling_usd=_extraction(with_retries, output_tokens_ceiling) + probes + resolution,
        resolution_usd=resolution,
    )


class AuditEstimate(BaseModel):
    """Dry-run extraction cost and time estimate from harvested byte counts.

    Mirrors the general extractor's chunking: one LLM call per source at or
    under ``extraction.html_chunk_size`` characters, else one call per chunk,
    bounded by ``extraction.max_llm_calls_per_source`` (text past the cap is
    never read). Each call's output is a fixed part plus a part proportional
    to the characters it reads (``audit.estimate_output_tokens_per_call_base``,
    ``audit.estimate_output_tokens_per_source_char``, scaled per model), so a
    dense document costs what its length implies rather than a flat per-call
    figure. A call whose output would pass ``extraction.max_tokens`` is billed
    that whole first budget plus a retry at ``extraction.retry_max_tokens``.
    Contradiction probes are density-dependent, so they enter the dollar range
    as zero to the audit cap (``audit.max_contradiction_probes``) plus the
    expected §6.6 probes the extraction pipeline makes. So do the
    subject-resolution calls the pipeline makes for ambiguous names:
    zero to ``audit.estimate_resolution_calls_per_1k_output_tokens``
    times the high end's extraction output, counted over the reply each call
    keeps and only for sources that may reach the judge
    (:func:`resolves_subjects`), none when no name can (:func:`resolution_off`).
    """

    entries: int = 0
    #: Harvested entries the run will not extract: their content is already in
    #: the store and no snapshot of theirs is waiting (``plan_extraction``).
    already_captured: int = 0
    #: Characters the calls will read; ``unread_chars`` lie past the per-source
    #: call cap and are never sent.
    total_chars: int = 0
    unread_chars: int = 0
    #: First-attempt extraction calls; ``expected_retries`` rides on top.
    estimated_llm_calls: int = 0
    #: Source text only, at ~4 characters per token.
    estimated_tokens: int = 0
    #: Resolved models the estimate is priced against (``llm.extraction`` and
    #: ``llm.semantic_lint``, which carries both contradiction probes).
    extraction_model: str = ""
    probe_model: str = ""
    #: Extraction input: source text plus the per-call prompt overhead, first
    #: attempts only. ``retry_input_tokens`` is what the high end's retries re-send.
    input_tokens: int = 0
    retry_input_tokens: int = 0
    #: Retries expected at ``extraction.retry_max_tokens`` (0 when the retry is
    #: disabled): calls likely to run past ``extraction.max_tokens``, at least
    #: ``audit.estimate_extraction_retry_rate`` of all calls.
    expected_retries: float = 0.0
    #: The output model after the per-model scale: a fixed part per call plus
    #: a rate per source character, and where they came from.
    output_tokens_per_call_base: int = 0
    output_tokens_per_source_char: float = 0.0
    output_basis: str = ""
    #: Extraction output: the expected band, its middle (what the wall time is
    #: timed on), and the ceiling (first attempts at ``extraction.max_tokens``
    #: plus the high end's retries at their budget).
    output_tokens_low: int = 0
    output_tokens_expected: int = 0
    output_tokens_high: int = 0
    output_tokens_ceiling: int = 0
    #: Retries the ceiling counts at ``extraction.retry_max_tokens``.
    ceiling_retries: int = 0
    #: Calls whose output at the high end passes the last budget they get, so
    #: their reply may be cut and the claims past the cut lost.
    calls_at_risk_of_truncation: int = 0
    #: Audit contradiction probes at the cap, plus the expected §6.6 probes the
    #: extraction pipeline makes. The token totals cover both.
    probe_cap: int = 0
    reconcile_probes: int = 0
    probe_input_tokens: int = 0
    probe_output_tokens: int = 0
    #: Second readings of flagged contradictions at their cap; 0
    #: when ``audit.verify_contradictions`` is off. Priced on ``llm.verification``.
    verify_cap: int = 0
    verify_model: str = ""
    verify_input_tokens: int = 0
    verify_output_tokens: int = 0
    #: Subject-resolution calls at the high end: the Wikidata judge
    #: asked about ambiguous names while extraction resolves the subjects of
    #: new claims, priced on ``llm.subject_resolution``. 0 when no name can
    #: reach the judge, and ``resolution_off`` then says why.
    resolution_calls: int = 0
    resolution_model: str = ""
    resolution_input_tokens: int = 0
    resolution_output_tokens: int = 0
    resolution_off: str = ""
    #: Expected wall time in seconds: every call, retries, probes, second
    #: readings and subject-resolution calls included, in turn.
    wall_seconds: float = 0.0
    #: List prices used, ``None`` for an unpriced model.
    extraction_price: TokenPrice | None = None
    probe_price: TokenPrice | None = None
    verify_price: TokenPrice | None = None
    resolution_price: TokenPrice | None = None
    #: ``None`` when a model that would be spent on has no price entry.
    cost: AuditCost | None = None
    #: ``provider:model (llm.<purpose>)`` for each unpriced model.
    unpriced: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class OutputModel:
    """Expected output tokens of one extraction call: ``base + per_char × chars``."""

    base: float
    per_char: float
    #: The config keys the figures came from, for the printed estimate.
    basis: str

    def expected(self, chars: int, density: float = 1.0) -> float:
        """Expected output of one call that reads ``chars`` characters of source.

        ``density`` scales the per-character part only, for a source type that
        states fewer claims per character than the documents the rate was
        fitted on (``audit.estimate_output_scale_by_source_type``).
        """
        return self.base + self.per_char * density * chars


def extraction_output_model(provider: str, model: str) -> OutputModel:
    """The configured output model for extraction on ``provider:model``.

    Shared by the audit estimate and the consolidation cycle's spend estimates
    (``operations/spend_estimate.py``), so the two price extraction alike.
    """
    audit_cfg = get_config().audit
    base = float(audit_cfg.estimate_output_tokens_per_call_base)
    per_char = audit_cfg.estimate_output_tokens_per_source_char
    basis = (
        "audit.estimate_output_tokens_per_call_base, audit.estimate_output_tokens_per_source_char"
    )
    scale, key = lookup_by_model(audit_cfg.estimate_output_scale_by_model, provider, model)
    if scale is not None:
        base *= scale
        per_char *= scale
        basis += f", ×{scale:g} by audit.estimate_output_scale_by_model[{key}]"
    return OutputModel(base=base, per_char=per_char, basis=basis)


def chunk_sizes(chars: int) -> list[int]:
    """The characters each extraction call reads from a source of ``chars`` characters.

    One call at or under ``extraction.html_chunk_size``; above it, full chunks
    and a remainder, cut off at ``extraction.max_llm_calls_per_source`` (the
    extractor's paragraph chunker lands each cut a little short of the size,
    which this ignores).
    """
    cfg = get_config().extraction
    if chars <= 0:
        return []
    if chars <= cfg.html_chunk_size:
        return [chars]
    full, rest = divmod(chars, cfg.html_chunk_size)
    sizes = [cfg.html_chunk_size] * full + ([rest] if rest else [])
    return sizes[: cfg.max_llm_calls_per_source]


@dataclass(frozen=True)
class ExtractionCall:
    """One extraction call as an estimate sees it."""

    #: Source characters the call extracts from.
    chars: int
    #: Already-extracted text sent before them as context on an append-only
    #: delta read: billed as input, extracted from never.
    context_chars: int = 0
    #: Scale on the per-character output rate for the call's source type
    #: (:func:`output_density`).
    density: float = 1.0
    #: Whether the pipeline may ask the subject-resolution judge about the
    #: names this call's claims bring (:func:`resolves_subjects`).
    resolves_subjects: bool = True


def resolves_subjects(source_type: object) -> bool:
    """Whether extracting a source of ``source_type`` may call the subject-resolution judge.

    A type in ``subjects.skip_live_authorities_source_types`` (transcripts and
    journals by default) never asks Wikidata, so its names never reach the
    judge. An unknown type may.
    """
    if not isinstance(source_type, str):
        return True
    return source_type not in get_config().subjects.skip_live_authorities_source_types


def output_density(source_type: object) -> float:
    """``audit.estimate_output_scale_by_source_type`` for ``source_type``; 1 when unlisted."""
    scales = get_config().audit.estimate_output_scale_by_source_type
    return scales.get(source_type, 1.0) if isinstance(source_type, str) else 1.0


@dataclass(frozen=True)
class _CallOutput:
    """One call's billed output at one end of the band, and what it took."""

    tokens: float
    retried: bool
    cut: bool


def _billed_output(output: float, max_tokens: int, retry_max_tokens: int) -> _CallOutput:
    """What a call wanting ``output`` tokens bills, given the two budgets.

    Within ``max_tokens`` it bills what it writes. Past it, the first reply is
    cut and billed in full, then the retry at ``retry_max_tokens`` writes the
    call again, itself cut if the output passes that budget too. With the
    retry disabled the cut first reply is all there is.
    """
    if output <= max_tokens:
        return _CallOutput(output, retried=False, cut=False)
    if retry_max_tokens <= max_tokens:
        return _CallOutput(float(max_tokens), retried=False, cut=True)
    return _CallOutput(
        max_tokens + min(output, retry_max_tokens),
        retried=True,
        cut=output > retry_max_tokens,
    )


def _overflow_probability(expected: float, spread: float, max_tokens: int) -> float:
    """Chance a call's output passes ``max_tokens``, its output uniform within ``±spread``."""
    low, high = expected * (1 - spread), expected * (1 + spread)
    if high <= max_tokens:
        return 0.0
    if low > max_tokens or high == low:
        return 1.0
    return (high - max_tokens) / (high - low)


def resolution_off() -> str:
    """Why extraction would make no subject-resolution call, or ``""`` when it may.

    The judge is asked only under ``subjects.wikidata_candidate_selection``
    ``llm_judge``, and only about the candidates a Wikidata search returned,
    so a posture that refuses the Wikidata host leaves it nothing to judge.
    """
    selection = get_config().subjects.wikidata_candidate_selection
    if selection != "llm_judge":
        return f"subjects.wikidata_candidate_selection is {selection}"
    if not egress.allows(*egress.WIKIDATA_HOST):
        return "network.egress refuses www.wikidata.org"
    return ""


def estimate_extraction(
    char_counts: Sequence[int],
    *,
    already_captured: int = 0,
    resolves: Sequence[bool] | None = None,
) -> AuditEstimate:
    """Estimate extraction LLM calls, tokens, dollars, and wall time for texts of these sizes.

    ``char_counts`` are the sources the run will extract (``plan_extraction``
    sizes them and drops what is already captured); ``already_captured`` is
    how many harvested entries it skips, disclosed beside the count.
    ``resolves``, aligned with ``char_counts``, says which sources may call
    the subject-resolution judge (:func:`resolves_subjects`); every one may
    when it is omitted.
    """
    if resolves is not None and len(resolves) != len(char_counts):
        raise ValueError("resolves must have one entry per char count")
    entries = 0
    unread_chars = 0
    calls: list[ExtractionCall] = []
    for i, n in enumerate(char_counts):
        if n <= 0:
            continue
        entries += 1
        sizes = chunk_sizes(n)
        resolving = True if resolves is None else resolves[i]
        calls.extend(ExtractionCall(chars=size, resolves_subjects=resolving) for size in sizes)
        unread_chars += n - sum(sizes)
    return estimate_extraction_calls(
        calls, entries=entries, unread_chars=unread_chars, already_captured=already_captured
    )


def estimate_extraction_calls(
    planned: Sequence[ExtractionCall],
    *,
    entries: int,
    unread_chars: int = 0,
    already_captured: int = 0,
    chars_per_token: float = 4.0,
) -> AuditEstimate:
    """:func:`estimate_extraction` over calls a caller has already planned.

    For a caller that sees more than source sizes: the consolidation dry run
    plans each snapshot's calls as the extractor will make them (the
    append-only tail with its context, chunks carried forward left out) and
    passes the extraction model's characters per token.
    """
    config = get_config()
    cfg = config.extraction
    audit_cfg = config.audit
    extraction_sel = config.llm.for_purpose("extraction")
    probe_sel = config.llm.for_purpose("semantic_lint")
    verify_sel = config.llm.for_purpose("verification")
    resolution_sel = config.llm.for_purpose("subject_resolution")
    output_model = extraction_output_model(extraction_sel.provider, extraction_sel.model)
    spread = audit_cfg.estimate_output_spread
    retry_enabled = cfg.retry_max_tokens > cfg.max_tokens

    chunks = [call.chars for call in planned]
    read_chars = sum(chunks)
    sent_chars = read_chars + sum(call.context_chars for call in planned)
    calls = len(planned)

    # ~4 chars per token is the standard rough conversion; the estimate is a
    # magnitude signal for the confirm gate, not a billing quote.
    source_tokens_total = int(sent_chars / chars_per_token)
    input_tokens = source_tokens_total + calls * cfg.estimate_prompt_overhead_tokens

    # Each end of the band takes every call at that end of its spread, so a
    # call near the first budget retries at the high end and not at the low.
    low = [
        _billed_output(
            output_model.expected(c.chars, c.density) * (1 - spread),
            cfg.max_tokens,
            cfg.retry_max_tokens,
        )
        for c in planned
    ]
    high = [
        _billed_output(
            output_model.expected(c.chars, c.density) * (1 + spread),
            cfg.max_tokens,
            cfg.retry_max_tokens,
        )
        for c in planned
    ]
    # The middle weighs each call's retry by its chance of passing the budget.
    expected_out = 0.0
    length_retries = 0.0
    for call in planned:
        want = output_model.expected(call.chars, call.density)
        if not retry_enabled:
            expected_out += min(want, cfg.max_tokens)
            continue
        p = _overflow_probability(want, spread, cfg.max_tokens)
        length_retries += p
        expected_out += min(want, cfg.retry_max_tokens) + p * cfg.max_tokens

    # The retry rate is a floor for every cause (empty and unparseable replies
    # too); calls retried for any other reason re-run an average call.
    floor = calls * audit_cfg.estimate_extraction_retry_rate if retry_enabled else 0.0
    high_length_retries = sum(1 for c in high if c.retried)
    mid_other = max(0.0, floor - length_retries)
    high_other = max(0.0, floor - high_length_retries)
    if calls:
        expected_out += mid_other * expected_out / calls
    high_out = sum(c.tokens for c in high)
    if calls:
        high_out += high_other * high_out / calls
    retries = length_retries + mid_other
    high_retries = high_length_retries + high_other

    # A retry re-sends its call. Length retries re-send their own chunk;
    # the rest re-send an average call.
    per_call_input = input_tokens / calls if calls else 0.0
    retry_input = round(
        sum(
            int((call.chars + call.context_chars) / chars_per_token)
            + cfg.estimate_prompt_overhead_tokens
            for call, c in zip(planned, high, strict=True)
            if c.retried
        )
        + high_other * per_call_input
    )

    output_low = round(sum(c.tokens for c in low))
    output_high = round(high_out)
    # The ceiling counts every call at its first budget and every retry the
    # high end expects at its full budget, rounded up.
    ceiling_retries = math.ceil(high_retries)
    output_ceiling = calls * cfg.max_tokens + ceiling_retries * cfg.retry_max_tokens

    probe_cap = audit_cfg.max_contradiction_probes if entries else 0
    reconcile_probes = round(calls * audit_cfg.estimate_reconcile_probes_per_extraction_call)
    probes = probe_cap + reconcile_probes
    probe_input = probes * audit_cfg.estimate_probe_input_tokens
    probe_output = probes * audit_cfg.estimate_probe_output_tokens
    # A second reading follows only an audit-probe flag, so the audit
    # probe cap bounds the verification cap too.
    verify_cap = (
        min(audit_cfg.max_contradiction_verifications, probe_cap)
        if audit_cfg.verify_contradictions
        else 0
    )
    verify_input = verify_cap * audit_cfg.estimate_verify_input_tokens
    verify_output = verify_cap * audit_cfg.estimate_verify_output_tokens
    # The judge is asked once per ambiguous name the new claims bring, so the
    # calls follow the claims written: a rate per extraction output token, at
    # the high end of the band, over the reply each call keeps (a cut first
    # reply is billed but its claims are written again by the retry) and only
    # for the calls whose source may reach the judge.
    resolving = [call for call in planned if call.resolves_subjects]
    off = resolution_off() if resolving else ""
    final_budget = max(cfg.max_tokens, cfg.retry_max_tokens)
    claims_output = sum(
        min(output_model.expected(c.chars, c.density) * (1 + spread), final_budget)
        for c in resolving
    )
    resolution_calls = (
        0
        if off or not resolving
        else math.ceil(
            claims_output * audit_cfg.estimate_resolution_calls_per_1k_output_tokens / 1000
        )
    )
    resolution_input = resolution_calls * audit_cfg.estimate_resolution_input_tokens
    resolution_output = resolution_calls * audit_cfg.estimate_resolution_output_tokens

    wall_seconds = (
        expected_out / audit_cfg.estimate_extraction_output_tokens_per_second
        + (probes + resolution_calls) * audit_cfg.estimate_seconds_per_probe
        + verify_cap * audit_cfg.estimate_seconds_per_verification
    )

    extraction_price = config.llm.price_for(extraction_sel)
    probe_price = config.llm.price_for(probe_sel)
    verify_price = config.llm.price_for(verify_sel)
    resolution_price = config.llm.price_for(resolution_sel)
    unpriced: list[str] = []
    listed: list[ProviderSelection] = []
    for selection, price, spent, purpose in (
        (extraction_sel, extraction_price, calls, "extraction"),
        (probe_sel, probe_price, probes, "semantic_lint"),
        (verify_sel, verify_price, verify_cap, "verification"),
        (resolution_sel, resolution_price, resolution_calls, "subject_resolution"),
    ):
        if price is None and spent and selection not in listed:
            listed.append(selection)
            unpriced.append(f"{selection.provider}:{selection.model} (llm.{purpose})")

    return AuditEstimate(
        entries=entries,
        already_captured=already_captured,
        total_chars=read_chars,
        unread_chars=unread_chars,
        estimated_llm_calls=calls,
        estimated_tokens=source_tokens_total,
        extraction_model=extraction_sel.model,
        probe_model=probe_sel.model,
        input_tokens=input_tokens,
        retry_input_tokens=retry_input,
        expected_retries=retries,
        output_tokens_per_call_base=round(output_model.base),
        output_tokens_per_source_char=output_model.per_char,
        output_basis=output_model.basis,
        output_tokens_low=output_low,
        output_tokens_expected=round(expected_out),
        output_tokens_high=output_high,
        output_tokens_ceiling=output_ceiling,
        ceiling_retries=ceiling_retries,
        calls_at_risk_of_truncation=sum(1 for c in high if c.cut),
        probe_cap=probe_cap,
        reconcile_probes=reconcile_probes,
        probe_input_tokens=probe_input,
        probe_output_tokens=probe_output,
        verify_cap=verify_cap,
        verify_model=verify_sel.model,
        verify_input_tokens=verify_input,
        verify_output_tokens=verify_output,
        resolution_calls=resolution_calls,
        resolution_model=resolution_sel.model,
        resolution_input_tokens=resolution_input,
        resolution_output_tokens=resolution_output,
        resolution_off=off,
        wall_seconds=wall_seconds,
        extraction_price=extraction_price,
        probe_price=probe_price,
        verify_price=verify_price,
        resolution_price=resolution_price,
        cost=price_range(
            input_tokens=input_tokens,
            retry_input_tokens=retry_input,
            output_tokens_low=output_low,
            output_tokens_high=output_high,
            output_tokens_ceiling=output_ceiling,
            probe_input_tokens=probe_input,
            probe_output_tokens=probe_output,
            extraction_price=extraction_price,
            probe_price=probe_price,
            verify_input_tokens=verify_input,
            verify_output_tokens=verify_output,
            verify_price=verify_price,
            resolution_input_tokens=resolution_input,
            resolution_output_tokens=resolution_output,
            resolution_price=resolution_price,
        ),
        unpriced=unpriced,
    )


@dataclass(frozen=True)
class PriorCapture:
    """What the store already holds for one harvested source, gathered before deposit."""

    mutability: Mutability
    #: Content hash of the entry's newest snapshot.
    latest_hash: str
    #: Whether a snapshot the run would extract is waiting: the newest one for
    #: a collapsing ``MUTABLE`` entry, any one otherwise.
    pending: bool
    #: Text of the newest COMPLETE snapshot of an ``APPEND_ONLY`` entry, the
    #: base its next read is a delta from; ``None`` otherwise.
    append_base: str | None = None


@dataclass(frozen=True)
class ExtractionPlan:
    """Sizes of the sources a harvest run will extract, and how many it will skip."""

    char_counts: list[int]
    already_captured: int
    #: Aligned with ``char_counts``: whether each source may call the
    #: subject-resolution judge (:func:`resolves_subjects`).
    resolves: list[bool] = field(default_factory=list)


def extraction_chars(text: str, prior: PriorCapture | None) -> int:
    """Characters the run will read from ``text``; 0 when it will not extract it.

    Pure. A new source is read whole. An unchanged one (its newest snapshot
    already carries this content) is deposited as a no-op, so it is extracted
    only when a snapshot of it is still waiting. An ``APPEND_ONLY`` source that
    grew past its last extracted text is read as the new tail only. A changed
    ``MUTABLE`` source is counted whole, though carry-forward may reuse the
    chunks an edit left alone, so it leans high.
    """
    if prior is None:
        return len(text)
    unchanged = prior.latest_hash == hashlib.sha256(text.encode("utf-8")).hexdigest()
    if unchanged and not prior.pending:
        return 0
    base = prior.append_base
    if base is not None and text.startswith(base):
        return len(text) - len(base)
    return len(text)


async def plan_extraction(
    session: AsyncSession,
    sources: Sequence[tuple[str, str]],
    source_types: Sequence[str] | None = None,
) -> ExtractionPlan:
    """Size what a harvest of ``(uri_r, text)`` sources will extract, before depositing it.

    ``run_memory_audit`` extracts only the PENDING snapshots of the harvested
    entries, so an unchanged file whose snapshot is COMPLETE costs nothing and
    is counted in ``already_captured`` instead (read-only; nothing is written).
    ``source_types``, aligned with ``sources``, decides which of them may call
    the subject-resolution judge; every one may when it is omitted.
    """
    collapse = get_config().extraction.collapse_superseded_pending
    counts: list[int] = []
    resolves: list[bool] = []
    skipped = 0
    for index, (uri_r, text) in enumerate(sources):
        prior: PriorCapture | None = None
        entry = await get_entry_by_uri(session, uri_r)
        snaps = await list_snapshots_for_entry(session, entry.entry_id) if entry else []
        if entry is not None and snaps:
            latest = max(snaps, key=lambda s: s.captured_at)
            pending = (
                latest.extraction_status is ExtractionStatus.PENDING
                if collapse and entry.mutability is Mutability.MUTABLE
                else any(s.extraction_status is ExtractionStatus.PENDING for s in snaps)
            )
            append_base: str | None = None
            if entry.mutability is Mutability.APPEND_ONLY:
                complete = [s for s in snaps if s.extraction_status is ExtractionStatus.COMPLETE]
                if complete:
                    newest = max(complete, key=lambda s: s.captured_at)
                    try:
                        append_base = load_blob(newest.content_hash).decode(
                            "utf-8", errors="replace"
                        )
                    except FileNotFoundError:
                        append_base = None
            prior = PriorCapture(
                mutability=entry.mutability,
                latest_hash=latest.content_hash,
                pending=pending,
                append_base=append_base,
            )
        chars = extraction_chars(text, prior)
        if chars > 0:
            counts.append(chars)
            resolves.append(
                True if source_types is None else resolves_subjects(source_types[index])
            )
        else:
            skipped += 1
    return ExtractionPlan(char_counts=counts, already_captured=skipped, resolves=resolves)


def _per_mtok(price: TokenPrice) -> str:
    return f"${price.input:g}/${price.output:g} per MTok"


def _duration(seconds: float) -> str:
    """``45 s``, ``12 min``, or ``1.6 h``."""
    if seconds < 120:
        return f"{max(1, round(seconds))} s"
    minutes = seconds / 60
    if minutes < 90:
        return f"{round(minutes)} min"
    return f"{minutes / 60:.1f} h"


def time_summary(estimate: AuditEstimate) -> str | None:
    """``about 1.6 h, ~60 s per file``, or ``None`` when there is nothing to run."""
    if not estimate.entries or estimate.wall_seconds <= 0:
        return None
    per_file = _duration(estimate.wall_seconds / estimate.entries)
    return f"about {_duration(estimate.wall_seconds)}, ~{per_file} per file"


def cost_summary(estimate: AuditEstimate) -> str | None:
    """``≈ $5.63–10.33 expected, $19 ceiling``, or ``None`` when unpriced."""
    cost = estimate.cost
    if cost is None:
        return None
    low, high = format_usd(cost.expected_low_usd), format_usd(cost.expected_high_usd)
    if cost.expected_low_usd < 10 <= cost.expected_high_usd:
        # One precision across the range: ``$5.63–10.33``, not ``$5.63–10``.
        high = f"${cost.expected_high_usd:,.2f}"
    expected = low if low == high else f"{low}–{high.removeprefix('$')}"
    return f"≈ {expected} expected, {format_usd(cost.ceiling_usd)} ceiling"


def render_cost(estimate: AuditEstimate) -> str:
    """The dollar line under the estimate: a list-price range, or why there is none.

    Shared by the ``--estimate`` output and the confirmation prompt, so the
    user sees the same figures before saying yes.
    """
    cost = estimate.cost
    if cost is None or estimate.extraction_price is None:
        models = "; ".join(estimate.unpriced)
        key = estimate.unpriced[0].split(" ", 1)[0] if estimate.unpriced else "<provider>:<model>"
        return (
            f"Cost: not priced. No list price is configured for {models}. "
            "Add one under llm.price_per_mtok in config.yaml, for example "
            f'`price_per_mtok: {{"{key}": {{input: 0.5, output: 1.5}}}}` '
            "(US$ per million tokens), to see a dollar range here."
        )
    expected = cost_summary(estimate)
    prices = f"{estimate.extraction_model} list price ({_per_mtok(estimate.extraction_price)})"
    if (
        (estimate.probe_cap or estimate.reconcile_probes)
        and estimate.probe_price is not None
        and (
            estimate.probe_model != estimate.extraction_model
            or estimate.probe_price != estimate.extraction_price
        )
    ):
        prices += f", probes at {estimate.probe_model} ({_per_mtok(estimate.probe_price)})"
    if (
        estimate.verify_cap
        and estimate.verify_price is not None
        and (
            estimate.verify_model != estimate.extraction_model
            or estimate.verify_price != estimate.extraction_price
        )
    ):
        prices += (
            f", second readings at {estimate.verify_model} ({_per_mtok(estimate.verify_price)})"
        )
    if (
        estimate.resolution_calls
        and estimate.resolution_price is not None
        and (
            estimate.resolution_model != estimate.extraction_model
            or estimate.resolution_price != estimate.extraction_price
        )
    ):
        prices += (
            f", subject resolution at {estimate.resolution_model} "
            f"({_per_mtok(estimate.resolution_price)})"
        )
    share = ""
    if estimate.resolution_calls and cost.expected_high_usd > 0:
        percent = round(100 * cost.resolution_usd / cost.expected_high_usd)
        share = (
            f" Of the high end, {format_usd(cost.resolution_usd)} ({percent}%) is "
            f"{estimate.resolution_calls} subject-resolution call(s) on "
            f"{estimate.resolution_model}."
        )
    return (
        f"Cost: {expected} at {prices}.{share} "
        "Actual cost depends on output length. This is an estimate from list price; "
        "prompt-cache and batch discounts are not applied."
    )


def _entries(n: int) -> str:
    return f"{n} entr{'y' if n == 1 else 'ies'}"


def render_estimate(estimate: AuditEstimate) -> str:
    """Human rendering of the §4 estimate (always printed pre-extraction)."""
    config = get_config()
    cfg = config.extraction
    audit_cfg = config.audit
    retries = round(estimate.expected_retries)
    retry_clause = (
        f" plus ~{retries} expected retr{'y' if retries == 1 else 'ies'} at "
        f"extraction.retry_max_tokens"
        if retries
        else ""
    )
    skipped = (
        f" ({_entries(estimate.already_captured)} already captured, skipped)"
        if estimate.already_captured
        else ""
    )
    unread = (
        f" {estimate.unread_chars:,} characters past extraction.max_llm_calls_per_source "
        "are not read."
        if estimate.unread_chars
        else ""
    )
    lines = [
        f"Estimate: {_entries(estimate.entries)} to extract{skipped} → "
        f"~{estimate.estimated_llm_calls} extraction LLM call(s){retry_clause}, "
        f"~{estimate.estimated_tokens:,} tokens of source text.{unread} Contradiction probes are "
        f"similarity-gated and scale with near-duplicate density, not n²: up to "
        f"{estimate.probe_cap} in the audit (audit.max_contradiction_probes) and "
        f"~{estimate.reconcile_probes} expected while extraction reconciles new beliefs"
        + (
            f", and up to {estimate.verify_cap} second reading(s) of the audit's flags "
            f"(audit.max_contradiction_verifications)."
            if estimate.verify_cap
            else "."
        )
        + _resolution_clause(estimate),
        render_cost(estimate),
    ]
    elapsed = time_summary(estimate)
    if elapsed is not None:
        # The rates were measured one call at a time, so with concurrent
        # extraction the figure is an upper bound.
        concurrency = audit_cfg.extraction_concurrency
        timing = (
            f"Time: {elapsed} at most. It assumes the calls run one at a time, and up to "
            f"{concurrency} extraction calls run at once (audit.extraction_concurrency). "
            "The rates are "
            if concurrency > 1
            else f"Time: {elapsed}. Calls run one at a time, at "
        )
        lines.append(
            timing + f"~{audit_cfg.estimate_extraction_output_tokens_per_second:g} output tokens a "
            f"second for extraction and ~{audit_cfg.estimate_seconds_per_probe:g} s per probe "
            + ("or subject-resolution call " if estimate.resolution_calls else "")
            + "(audit.estimate_extraction_output_tokens_per_second, "
            "audit.estimate_seconds_per_probe)"
            + (
                f", ~{audit_cfg.estimate_seconds_per_verification:g} s per second reading "
                f"(audit.estimate_seconds_per_verification)."
                if estimate.verify_cap
                else "."
            )
        )
    ceiling = f"{estimate.estimated_llm_calls} call(s) × extraction.max_tokens {cfg.max_tokens:,}"
    if estimate.ceiling_retries:
        ceiling += (
            f", plus {estimate.ceiling_retries} × extraction.retry_max_tokens "
            f"{cfg.retry_max_tokens:,}"
        )
    spread = round(audit_cfg.estimate_output_spread * 100)
    truncation = (
        f" {estimate.calls_at_risk_of_truncation} call(s) may be cut even at "
        "extraction.retry_max_tokens, losing the claims past the cut."
        if estimate.calls_at_risk_of_truncation
        else ""
    )
    lines.append(
        f"  Tokens: ~{estimate.input_tokens + estimate.retry_input_tokens:,} extraction "
        f"input (source plus the per-call prompt, retries included); "
        f"~{estimate.output_tokens_low:,} to ~{estimate.output_tokens_high:,} output "
        f"expected, assuming ~{estimate.output_tokens_per_source_char:.1f} output tokens per "
        f"source character plus ~{estimate.output_tokens_per_call_base:,} per call for "
        f"{estimate.extraction_model} ({estimate.output_basis}; ±{spread}%, a call past "
        f"extraction.max_tokens billed in full and retried), at most "
        f"{estimate.output_tokens_ceiling:,} ({ceiling}).{truncation} "
        f"Up to {estimate.probe_cap + estimate.reconcile_probes} probe(s) at "
        f"~{audit_cfg.estimate_probe_input_tokens} in / "
        f"{audit_cfg.estimate_probe_output_tokens} out tokens each"
        + (
            f"; up to {estimate.verify_cap} second reading(s) of flagged contradictions at "
            f"~{audit_cfg.estimate_verify_input_tokens} in / "
            f"{audit_cfg.estimate_verify_output_tokens} out tokens each"
            if estimate.verify_cap
            else ""
        )
        + (
            f"; up to {estimate.resolution_calls} subject-resolution call(s) at "
            f"~{audit_cfg.estimate_resolution_input_tokens} in / "
            f"{audit_cfg.estimate_resolution_output_tokens} out tokens each "
            "(audit.estimate_resolution_input_tokens, estimate_resolution_output_tokens)."
            if estimate.resolution_calls
            else "."
        )
    )
    return "\n".join(lines)


def _resolution_clause(estimate: AuditEstimate) -> str:
    """The estimate's sentence on subject-resolution calls, or why there are none."""
    if estimate.resolution_calls:
        rate = get_config().audit.estimate_resolution_calls_per_1k_output_tokens
        return (
            f" Up to {estimate.resolution_calls} subject-resolution call(s) on "
            f"{estimate.resolution_model} (llm.subject_resolution) while extraction "
            f"resolves the names in new claims: one per ambiguous name, at "
            f"~{rate:g} per 1,000 extraction output tokens "
            "(audit.estimate_resolution_calls_per_1k_output_tokens)."
        )
    if estimate.resolution_off and estimate.estimated_llm_calls:
        return f" No subject-resolution calls: {estimate.resolution_off}."
    return ""


# ---------------------------------------------------------------------------
# The report model (SDK-internal, like SuggestReport / QualityReport)
# ---------------------------------------------------------------------------


class AuditBucket(BaseModel):
    """One card class in the census: the full count plus a few exemplars."""

    kind: CardKind
    count: int
    # Top ``audit.exemplars_per_class`` cards by leverage, briefs attached
    # so every exemplar carries its claim text.
    exemplars: list[CurationCard] = Field(default_factory=list)
    # for the CONTESTED class, how many cards each contested basis
    # fired on (a card firing two bases counts under both, so these need not
    # sum to ``count``). Empty for every other kind. The class composes three
    # incommensurable signals, so reporting one unattributed total would hide
    # which instrument produced the census — the same auditability
    # built into the badge itself.
    bases: dict[str, int] = Field(default_factory=dict)


class AuditReport(BaseModel):
    """The census output of ``run_memory_audit``."""

    generated_at: datetime = Field(default_factory=_utcnow)
    store: str = "default"
    # Harvest header. ``files_audited`` is None on a re-audit (no PATH).
    files_audited: int | None = None
    transcripts_audited: int = 0
    harvested_new: int = 0
    harvested_unchanged: int = 0
    # Per-file extraction outcome (§6). ``extracted_snapshots`` counts the
    # snapshots that wrote their claims, ``extraction_failures`` the ones that
    # produced nothing (an LLM call failed or returned nothing usable; the
    # snapshot is left PENDING so a re-run retries it). A file in
    # ``extraction_partial_files`` extracted, but a reply was cut at the output
    # budget and the claims after the cut were lost. Files are named by their
    # URI tail (filename or session id).
    extracted_snapshots: int = 0
    extraction_failures: int = 0
    extraction_failed_files: list[str] = Field(default_factory=list)
    extraction_partial_files: list[str] = Field(default_factory=list)
    # files the extraction model refused, reported as ``held:
    # refused`` and never as a failure. ``extraction_refused_files`` were
    # refused this run; ``extraction_held_files`` were refused before and not
    # sent, since the hold is current. Both stay PENDING.
    extraction_refused_files: list[str] = Field(default_factory=list)
    extraction_held_files: list[str] = Field(default_factory=list)
    # extraction stopped on an account-level LLM failure (no credit, a
    # rejected key, no permission), since every later call would fail the same
    # way. ``extraction_stopped_reason`` is the error; ``extraction_untried``
    # counts the snapshots it left PENDING, including the one that hit it.
    extraction_stopped_reason: str | None = None
    extraction_untried: int = 0
    # ``--budget-usd``, the stop. ``extraction_budget_left``
    # counts the snapshots the budget left PENDING (0 when it never bound);
    # ``extraction_spent_usd`` is the extraction phase's metered spend at list
    # price, and the finish figures price what is left on the extraction model.
    extraction_budget_usd: float | None = None
    extraction_budget_left: int = 0
    extraction_budget_left_chars: int = 0
    extraction_spent_usd: float | None = None
    extraction_finish_low_usd: float | None = None
    extraction_finish_high_usd: float | None = None
    # Store-level counts (the get_quality_report header).
    beliefs: int = 0
    subjects: int = 0
    snapshots_failed: int = 0
    # The census: complete per-kind counts + leverage-ranked exemplars.
    buckets: list[AuditBucket] = Field(default_factory=list)
    # the subjectless beliefs whose card carries a suggested
    # subject, each counted once. They are among the no-subject counts above,
    # and are what `particles subjects relink-gated` would link.
    subjects_suggested: int = 0
    # the subjectless beliefs no card asks about, as reporting
    # only their session's moment under an admitted stamp. Counted in the
    # no-subject count with the rest, and named in its clause.
    subjects_session_bound: int = 0
    # ``--judge``: duplicate pairs carry LLM_JUDGE verdicts and the
    # label upgrades to "verified duplicates".
    judged: bool = False
    # §6/§7 disclosure flags: the contradiction probe did not run (no API key,
    # or the circuit breaker is open) — never a silent clean bill.
    semantic_skipped: bool = False
    semantic_skip_reason: str | None = None
    # Per-probe failures during the finding scan (refusals, transient errors):
    # each skips one candidate pair without tripping the breaker, so counts can
    # read low — disclosed, never silent (§6).
    semantic_probe_failures: int = 0
    # contradiction-probe census. ``scope`` is the
    # candidate-pair scope the probe ran under ("harvested" = at least one side
    # of every pair traces to this harvest's entries; "store" = store-wide);
    # None when the probe didn't run. When ``probes_run`` <
    # ``candidate_pairs``, the ``audit.max_contradiction_probes`` cap bound and
    # the report discloses "probed X of Y candidate pairs" (§6) — the
    # contradiction count is a lower bound, not a census. Under harvested
    # scope, ``intra_scope_pairs`` is the both-sides-in-scope subset of the
    # candidates — probed first, and named in the capped
    # disclosure's tier split ("N intra-harvest, M cross-store").
    contradiction_probe_scope: Literal["harvested", "store"] | None = None
    contradiction_candidate_pairs: int = 0
    contradiction_intra_scope_pairs: int = 0
    contradiction_probes_run: int = 0
    # pairs not probed because the probe-verdict ledger already holds
    # a NO for them under the current prompt. Outside ``candidate_pairs``, so
    # they never bind the cap; disclosed beside the probe counts.
    contradiction_previously_cleared: int = 0
    # what the contradiction ladder did; None when it did not run.
    contradiction_ladder: CensusLadder | None = None
    # per-ladder, per-rung verdict counts for the run.
    rung_counts: dict[str, Any] = Field(default_factory=dict)
    # the probe's flags and their second reading. ``flagged`` pairs
    # got a YES from the probe; under ``contradiction_verified`` only the
    # ``confirmed`` ones became findings, and ``unverified`` flags (past
    # ``audit.max_contradiction_verifications``, or a failed reading) were
    # dropped uncounted. ``same_source`` counts the reported pairs whose two
    # claims came from one note, which is what the headline's "across files"
    # split subtracts.
    contradiction_verified: bool = False
    contradiction_verify_model: str | None = None
    contradiction_flagged: int = 0
    contradiction_confirmed: int = 0
    contradiction_unverified: int = 0
    contradiction_same_source: int = 0
    # the probe's reported pairs grouped into disagreements (pairs
    # connected through a shared claim count once). None when the probe did not
    # run, and the headline then counts contradiction cards as before.
    contradiction_disagreements: int | None = None
    contradiction_disagreements_within_one_note: int = 0
    contradiction_grouped_pairs: int = 0
    # what the agent is already shown. ``disclosure_open_records``
    # counts the open census records (each one cross-source disagreement the
    # session digest flags); ``contested_census_claims`` the contested claims
    # sitting in them, which the headline counts through their record rather
    # than one by one; ``disclosure_not_yet`` the confirmed cross-source
    # disagreements this audit found that no record covers yet. The audit
    # reports these and opens no record.
    disclosure_open_records: int = 0
    contested_census_claims: int = 0
    disclosure_not_yet: int = 0
    # duplicate-scan census — the DUPLICATE class analogue of the
    # contradiction fields above. ``duplicate_scope`` is "harvested" when the
    # headline / exemplars were filtered to pairs touching this harvest,
    # "store" when store-wide (re-audit / ``--scope store``).
    # ``duplicate_candidate_pairs_total`` is the store-wide candidate count M
    # (before scoping), counted in groups since; when it exceeds the
    # harvest-scoped headline count, the report discloses the store-wide tail
    # so the scan's full reach — e.g. pre-existing store pollution — is never
    # hidden behind the scoped count.
    duplicate_scope: Literal["harvested", "store"] | None = None
    duplicate_candidate_pairs_total: int = 0
    # unjudged candidate pairs set aside because their two claims
    # differ only in a number or an ordinal (one series' log lines, two runs'
    # results). Outside every duplicate count above; disclosed beside them.
    duplicate_number_variants: int = 0
    # candidate pairs each withholding rung kept out of the duplicate
    # groups before grouping, by stamp (``None``: switched off). Store-wide,
    # like the finder's enumeration; disclosed beside the counts above.
    duplicate_withheld: dict[str, int | None] = Field(default_factory=dict)
    # the beliefs the in-scope duplicate groups hold (the class
    # counts groups; ``duplicate_candidate_pairs_total`` counts groups too).
    duplicate_group_beliefs: int = 0
    # The §4 estimate the run was gated on, when a harvest happened.
    estimate: AuditEstimate | None = None
    # ``--judge`` verdict split over ALL duplicate cards (not just exemplars):
    # verdict value → count. Empty unless ``judged``.
    duplicate_verdicts: dict[str, int] = Field(default_factory=dict)
    # Set by the CLI when the projection cycle re-rendered MEMORY.md
    # at the end of the run.
    projection_rendered: bool = False
    # Measured LLM usage for this run, from the providers' own ``usage`` fields
    # and priced at list price. Recorded on the CONSOLIDATION_RUN event too.
    llm_usage: LLMUsage | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def complete(self) -> bool:
        """False when the audit did less than asked.

        Four causes, each disclosed on its own: the semantic phase was skipped
        (the contradiction check did not run), a harvested file produced no
        beliefs because its extraction failed (the census never saw what it
        says), extraction stopped on an account-level LLM failure and left
        the rest of the harvest untried, or the ``--budget-usd``
        stop left it untried. The structural findings
        still stand. The CLI turns this into its exit status and headline, and
        ``--format json`` carries it next to ``semantic_skip_reason`` and
        ``extraction_failed_files``.
        """
        return (
            not self.semantic_skipped
            and not self.extraction_failures
            and self.extraction_stopped_reason is None
            and not self.extraction_budget_left
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def extracted_fully(self) -> int:
        """Snapshots whose every reply parsed whole."""
        return max(0, self.extracted_snapshots - len(self.extraction_partial_files))

    def count(self, kind: CardKind) -> int:
        """The census count for one card class (0 when absent)."""
        for bucket in self.buckets:
            if bucket.kind is kind:
                return bucket.count
        return 0

    def bucket(self, kind: CardKind) -> AuditBucket | None:
        """The bucket for one card class, or None when the class is empty."""
        for b in self.buckets:
            if b.kind is kind:
                return b
        return None

    def contested_split(self) -> tuple[int, int]:
        """(open conflict records, observer-contested beliefs).

        the first stays in the "potential contradictions" headline
        — an open INCONSISTENCY *is* the store contradicting itself. Since
        it counts records (one ``INCONSISTENCY`` card each), not the
        claims in them. The second is every ``CONTESTED`` card: a belief the
        badge fired on for a lens spread or a declared DISPUTES, which is not a
        contradiction and must not inflate the headline the wedge's trust claim
        rests on. A contested belief that also sits in a conflict is counted
        once in each, because each is a different question.
        """
        return self.count(CardKind.INCONSISTENCY), self.count(CardKind.CONTESTED)


# ---------------------------------------------------------------------------
# Assembly (pure given cards + quality) — unit-testable without a store
# ---------------------------------------------------------------------------

# Stable bucket order: headline classes first, then the secondary kinds in the
# §5 "Also:" order.
#: The duplicate class: one card per group since, and the pair cards
#: an older collection still holds.
_DUPLICATE_KINDS: tuple[CardKind, ...] = (CardKind.DUPLICATE_GROUP, CardKind.DUPLICATE_PAIR)

_BUCKET_ORDER: tuple[CardKind, ...] = (
    CardKind.CONTRADICTION,
    CardKind.INCONSISTENCY,
    CardKind.CONTESTED,
    CardKind.DUPLICATE_PAIR,
    CardKind.DUPLICATE_GROUP,
    CardKind.STALE,
    CardKind.RECENCY_DECAY,
    CardKind.CONFIDENCE_DECAY,
    CardKind.UNCITED_URL,
    CardKind.NO_SUBJECT,
    CardKind.SUBJECTLESS_SOURCE,
    CardKind.GATED_SUBJECTS,
    CardKind.RETRACTION_CASCADE,
    CardKind.BROKEN_PROVENANCE,
    CardKind.FAILED_SNAPSHOTS,
    CardKind.RANK_LIFT,
    CardKind.UPDATE_STARVED,
    CardKind.REFUSED_SNAPSHOTS,
    CardKind.RETRACTED_RESTATEMENT,
    CardKind.UNEXAMINED_RELIANCE,
)


def count_suggested(cards: Sequence[CurationCard]) -> int:
    """The beliefs carrying a suggested subject in this collection, each once."""
    return len({pid for card in cards for pid, names in card.suggested_subjects.items() if names})


def build_buckets(cards: Sequence[CurationCard], exemplars_per_class: int) -> list[AuditBucket]:
    """Group scored cards by kind: full counts, top-N exemplars by leverage."""
    by_kind: dict[CardKind, list[CurationCard]] = {}
    for card in cards:
        by_kind.setdefault(card.kind, []).append(card)

    buckets: list[AuditBucket] = []
    kinds = [k for k in _BUCKET_ORDER if k in by_kind]
    kinds += [k for k in by_kind if k not in _BUCKET_ORDER]  # future kinds never vanish
    for kind in kinds:
        group = sorted(by_kind[kind], key=lambda c: (-c.leverage, c.key))
        bases: dict[str, int] = {}
        if kind is CardKind.CONTESTED:
            for card in group:
                for basis in card.contested_bases or ():
                    bases[basis] = bases.get(basis, 0) + 1
        # A source card is one card over many beliefs, as the
        # batch card of an older collection was; the census
        # counts the beliefs, so folding orphans into it never shrinks the
        # count.
        count = (
            sum(len(c.particle_ids) for c in group)
            if kind in (CardKind.GATED_SUBJECTS, CardKind.SUBJECTLESS_SOURCE)
            else len(group)
        )
        buckets.append(
            AuditBucket(
                kind=kind,
                count=count,
                exemplars=group[:exemplars_per_class],
                bases=bases,
            )
        )
    return buckets


# ---------------------------------------------------------------------------
# Progress events (rendered by the CLI; the operation itself never prints)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditProgress(ProgressEvent):
    """One progress event from :func:`run_memory_audit`.

    The extraction phase can take many minutes (one LLM call per pending
    snapshot, plus subject resolution); without feedback the activation-moment
    audit is indistinguishable from a hang. The same goes for the
    contradiction probe on a populated store, so it emits per-pair ``probe``
    events (``done``/``total`` over the planned probe set
    — proposed). The Engine emits these events and the Surface renders them —
    the operation itself never prints (AGENTS.md § Code conventions).

    The shared :class:`~particles.core.progress.ProgressEvent` carries the
    four common fields; this subclass narrows ``phase`` and adds the
    per-unit extraction outcome.
    """

    phase: Literal["extract", "census", "probe"]
    #: Beliefs written for this unit (``extract`` phase, successful units only).
    particles: int | None = None
    failed: bool = False
    #: The unit's reply was cut at the output budget: its claims after the cut were lost.
    partial: bool = False


ProgressCallback = Callable[[AuditProgress], None]


def record_contradiction_census(
    report: AuditReport, control: ContradictionProbeControl | None
) -> None:
    """Copy the flag census from a probe control onto ``report``.

    Shared by the interactive audit and the nightly re-audit, which
    build their own controls but report the same census. ``None`` (the probe
    did not run) leaves the report's empty-run defaults.
    """
    if control is None:
        return
    report.contradiction_previously_cleared = control.previously_cleared
    report.contradiction_ladder = control.ladder.model_copy()
    report.contradiction_verified = control.verify
    report.contradiction_verify_model = (
        get_config().llm.for_purpose("verification").model if control.verify else None
    )
    report.contradiction_flagged = control.flagged
    report.contradiction_confirmed = control.confirmed
    report.contradiction_unverified = control.unverified
    report.contradiction_same_source = control.same_source_findings
    grouped = control.disagreements()
    report.contradiction_disagreements = grouped.groups
    report.contradiction_disagreements_within_one_note = grouped.within_one_note
    report.contradiction_grouped_pairs = grouped.pairs
    # The confirmed pairs a nightly cycle would open: cross-source ones,
    # grouped by shared claim. Covered pairs were never probed.
    report.disclosure_not_yet = len(
        group_pairs([p for p in control.confirmed_pairs if not p.same_source])
    )


async def record_disclosure_state(
    session: AsyncSession, report: AuditReport, cards: list[CurationCard]
) -> None:
    """Record what the agent is already shown about contradictions (§7).

    Reads the open census records and counts the contested claims in them
    among ``cards``. Read-only: the audit never opens a record (§6).
    """
    members: set[str] = set()
    for record in await get_census_records(session):
        if record.status is Status.INCONSISTENCY and (sides := census_sides(record)) is not None:
            report.disclosure_open_records += 1
            members |= set(sides.members)
    report.contested_census_claims = sum(
        1
        for c in cards
        if c.kind is CardKind.CONTESTED
        and "inconsistency" in (c.contested_bases or ())
        and c.particle_ids
        and c.particle_ids[0] in members
    )


# ---------------------------------------------------------------------------
# The operation
# ---------------------------------------------------------------------------


class _ReadSlot:
    """One concurrent extraction task's hold on a model-call slot.

    Held from the claim through the extractor's read, and handed back as the
    task starts to wait for its turn at the store. A task that waits for its
    turn holding a slot can starve the task whose turn comes first, so the
    release is what keeps the pass from deadlocking. Releasing twice is a no-op.
    """

    def __init__(self, slots: asyncio.Semaphore) -> None:
        self._slots = slots
        self._held = False

    async def __aenter__(self) -> _ReadSlot:
        await self._slots.acquire()
        self._held = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.release()

    def release(self) -> None:
        if self._held:
            self._held = False
            self._slots.release()


@dataclass
class ExtractionBudget:
    """The audit's ``--budget-usd`` stop, asked before each extraction call is sent.

    The decision is the extract verb's: ``gate`` is its
    :class:`~particles.operations.extract_run.BudgetGate`, which scales each
    snapshot's high-end estimate by the run's observed total-over-extraction
    ratio and asks ``decide_spend``. What a concurrent loop adds is the
    reservation: a snapshot admitted but not yet settled has spent little of
    what it will, so its scaled estimate counts as spent until it settles.
    Calls already in flight therefore cannot carry the run past the budget
    together. A settled snapshot's spend is then the meter's. A snapshot's own
    measured spend and its reservation overlap while it runs, which only makes
    the check stricter.

    Once one snapshot is refused, every later one is too, so what is left is
    the tail of the read order and no later generation of an entry is read
    before an earlier one. An absence costs nothing and is always admitted.
    """

    gate: BudgetGate
    #: Each snapshot's high-end extraction estimate in US$, ``None`` unpriced.
    estimates: Mapping[str, float | None]
    usage: UsageAccumulator
    absent: frozenset[str] = frozenset()
    reserved: dict[str, float] = field(default_factory=dict)
    #: Snapshots the budget refused, in refusal order.
    left: list[str] = field(default_factory=list)
    stopped: bool = False

    def admit(self, snapshot_id: str) -> bool:
        """Whether ``snapshot_id``'s extraction may be sent now; a refusal is recorded."""
        if snapshot_id in self.absent:
            return True
        if not self.stopped:
            so_far = self.usage.snapshot()
            self.gate.observe(so_far)
            estimate = self.estimates.get(snapshot_id)
            spent = so_far.priced_cost_usd + sum(self.reserved.values())
            if self.gate.allows(spent_usd=spent, estimate_usd=estimate):
                if estimate is not None:
                    self.reserved[snapshot_id] = estimate * self.gate.ratio
                return True
            self.stopped = True
        self.left.append(snapshot_id)
        return False

    def settle(self, snapshot_id: str) -> None:
        """``snapshot_id`` finished (or failed): its spend is now the meter's."""
        self.reserved.pop(snapshot_id, None)


# a token that carries a number or an ordinal: ``3``, ``0.81``,
# ``#12``, ``v1.2``, ``3rd``, ``40%``, ``2026-09-25``, or a spelled-out one.
_NUMBER_TOKEN_RE = re.compile(r"^[#v]?[+-]?\d[\d.,:/x×-]*(?:st|nd|rd|th|s|k|m|ms|h|d|%)?$")
_NUMBER_WORDS = frozenset(
    [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "twenty",
        "hundred",
        "thousand",
        "million",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
        "last",
        "once",
        "twice",
    ]
)
_TOKEN_STRIP = ".,;:!?()[]{}\"'`*_"


def _claim_tokens(text: str) -> list[str]:
    return [tok for raw in text.lower().split() if (tok := raw.strip(_TOKEN_STRIP))]


def _is_number_token(token: str) -> bool:
    return token in _NUMBER_WORDS or bool(_NUMBER_TOKEN_RE.match(token))


def differs_only_in_numbers(a: str, b: str) -> bool:
    """True when two claims are one sentence template with different numbers.

    Every token run that differs must be a run of number or ordinal tokens on
    both sides: ``iteration 3 scored 0.81`` against ``iteration 4 scored 0.79``.
    The embedding barely sees such a token, so the pair reads as a near
    duplicate while the number carries the whole distinction. Identical claims
    are not a variant; an added or removed word is a real difference.
    """
    ta, tb = _claim_tokens(a), _claim_tokens(b)
    if ta == tb:
        return False
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace":
            return False
        if not all(map(_is_number_token, ta[i1:i2] + tb[j1:j2])):
            return False
    return True


async def _drop_number_variants(
    session: AsyncSession, cards: list[CurationCard]
) -> tuple[list[CurationCard], int]:
    """Set aside unjudged duplicate pairs whose claims differ only in a number.

    A group keeps its other pairs, regrouped, so setting one pair aside can
    break a group in two or leave a single claim with no card.
    """
    groups = [c for c in cards if c.kind is CardKind.DUPLICATE_GROUP and c.pairs]
    if not groups:
        return cards, 0
    by_id = await get_particles_by_ids(session, [pid for c in groups for pid in c.particle_ids])
    dropped = 0
    out: list[CurationCard] = []
    for card in cards:
        if card.kind is not CardKind.DUPLICATE_GROUP or not card.pairs:
            out.append(card)
            continue

        def keep(edge: DuplicateEdge) -> bool:
            if edge.verdict is not None or edge.a not in by_id or edge.b not in by_id:
                return True
            return not differs_only_in_numbers(by_id[edge.a].content, by_id[edge.b].content)

        kept = sum(1 for e in card.pairs if keep(e))
        if kept == len(card.pairs):
            out.append(card)
            continue
        dropped += len(card.pairs) - kept
        out.extend(split_card(card, keep))
    return out, dropped


async def _extract_concurrently(
    pending: Sequence[tuple[str, str, str]],
    *,
    store: str,
    agent_id: str,
    concurrency: int,
    extract_snapshot: Callable[..., Awaitable[list[Any]]],
    on_settled: Callable[[int, str, Sequence[object], SnapshotOutcome], None],
    on_failed: Callable[[int, str, str, str, Exception], None],
    on_untried: Callable[[str], None],
    budget: ExtractionBudget | None = None,
) -> AccountLevelLLMError | None:
    """Extract ``pending`` with up to ``concurrency`` model calls at once.

    The gather / decide / apply split, at the extractor call: each
    snapshot's claim and read run in a task of its own, on a session of its
    own, and the task then waits for its turn (``extract_snapshot``'s
    ``before_apply``). Turns go in harvest order and one at a time, so each
    reconcile-and-write pass sees every earlier pass's writes, exactly as in
    the serial loop, and the store has one writer. ``on_settled`` and
    ``on_failed`` run inside the turn, so progress and the report's lists keep
    harvest order too. A later snapshot of an entry already in the list starts
    only after the earlier one is written, since its read depends on it (the
    append-only delta base). A rate-limited call waits and retries
    at the extraction seam rather than failing its file
    (``extraction.rate_limit_retries``).

    An account-level failure stops the run: no snapshot sends its
    call after the first one, every snapshot it leaves PENDING goes to
    ``on_untried`` (in-flight calls that hit it too), and the error is
    returned. A stopped snapshot still waits its turn, so the writes that do
    land keep harvest order.

    ``budget`` is asked once a snapshot holds a slot, right before
    its call would be sent, so the check sees every call already in flight. A
    snapshot it refuses is not sent, waits its turn like a stopped one, and
    is recorded on the budget rather than passed to ``on_untried``.
    """
    from particles.db import session_scope
    from particles.operations.extract import SnapshotOutcome

    done = [asyncio.Event() for _ in pending]
    slots = asyncio.Semaphore(concurrency)
    stopped: list[AccountLevelLLMError] = []
    earlier_of_entry: list[int | None] = []
    last_index: dict[str, int] = {}
    for i, (entry_id, _snapshot_id, _label) in enumerate(pending):
        earlier_of_entry.append(last_index.get(entry_id))
        last_index[entry_id] = i

    async def _turn(i: int) -> None:
        if i:
            await done[i - 1].wait()

    async def _one(i: int, entry_id: str, snapshot_id: str, label: str) -> None:
        try:
            earlier = earlier_of_entry[i]
            if earlier is not None:
                await done[earlier].wait()
            outcome = SnapshotOutcome()
            slot = _ReadSlot(slots)

            async def _take_turn() -> None:
                slot.release()
                await _turn(i)

            async with session_scope(store) as task_session:
                try:
                    written: Sequence[object] | None = None
                    async with slot:
                        # Checked once a slot is free, so no call is sent after
                        # a stop; the turn is waited for outside the slot.
                        if not stopped and (budget is None or budget.admit(snapshot_id)):
                            written = await extract_snapshot(
                                task_session,
                                entry_id,
                                snapshot_id,
                                agent_id=agent_id,
                                skip_if_superseded=True,
                                outcome_out=outcome,
                                before_apply=_take_turn,
                            )
                    if written is None:
                        await _turn(i)
                        if budget is None or snapshot_id not in budget.left:
                            on_untried(label)
                        return
                    # A snapshot skipped before its read never took its turn.
                    await _turn(i)
                    await task_session.commit()
                except AccountLevelLLMError as exc:
                    await task_session.rollback()
                    stopped.append(exc)
                    await _turn(i)
                    on_untried(label)
                except Exception as exc:  # noqa: BLE001 — census the rest; disclose the failure
                    await task_session.rollback()
                    await _turn(i)
                    on_failed(i + 1, entry_id, snapshot_id, label, exc)
                else:
                    on_settled(i + 1, label, written, outcome)
        finally:
            if budget is not None:
                budget.settle(snapshot_id)
            done[i].set()

    async with asyncio.TaskGroup() as group:
        for i, (entry_id, snapshot_id, label) in enumerate(pending):
            group.create_task(_one(i, entry_id, snapshot_id, label))
    return stopped[0] if stopped else None


async def run_memory_audit(
    session: AsyncSession,
    *,
    store: str = "default",
    files_audited: int | None = None,
    transcripts_audited: int = 0,
    harvested_new: int = 0,
    harvested_unchanged: int = 0,
    harvested_entry_ids: Sequence[str] | None = None,
    semantic: bool = True,
    judge: bool = False,
    semantic_skip_reason: str | None = None,
    estimate: AuditEstimate | None = None,
    agent_id: str = "audit",
    on_progress: ProgressCallback | None = None,
    contradiction_scope: Literal["harvested", "store"] = "store",
    budget_usd: float | None = None,
) -> AuditReport:
    """Extract the harvested entries, census the findings, assemble the report.

    Composes existing pieces only: the standard extract pipeline
    over PENDING snapshots of ``harvested_entry_ids`` (COMPLETE snapshots skip
    — idempotence against the harvest is structural), then the
    ``collect_cards(semantic=...)`` **uncapped and snooze-unfiltered**,
    leverage scoring to rank exemplars *within* each class, brief attachment,
    and ``get_quality_report`` for the header.

    ``semantic`` gates the contradiction probe; ``judge`` runs the
    duplicate finder in ``LLM_JUDGE`` mode (default ``REPORT`` — unjudged
    similarity candidates). Commits after each extracted snapshot (a later
    failure must not roll back completed extraction work); otherwise the
    caller owns the transaction.

    ``contradiction_scope`` bounds the probe's candidate
    pairs: ``"harvested"`` keeps only pairs where at least one side's particle
    traces to ``harvested_entry_ids`` (the CLI's default on a harvest run);
    ``"store"`` is the store-wide set (the re-audit default).
    ``"harvested"`` with no harvested entries probes nothing — the caller
    should not ask for it. The ``audit.max_contradiction_probes`` cap applies
    in both scopes; the census fields on the report disclose what was probed.
    Under ``"harvested"``, both the contradiction probe and the ``--judge``
    duplicate pass consume their candidates in two tiers:
    intra-harvest pairs (both sides in scope) first, mixed pairs second,
    highest similarity within each — so a binding cap never starves the
    harvest's own pairs behind coincidental cross-store neighbours.

    ``budget_usd`` is the extract verb's ``--budget-usd`` stop
    over the extraction phase: a snapshot whose estimate would
    carry the phase's spend past it is not sent, the run stops scheduling
    there, and the report says what is left and its price. The census probes
    that follow are bounded by ``audit.max_contradiction_probes``, not by it.

    Each run also records one ``CONSOLIDATION_RUN`` operator event
    (``actor: audit``) so the interactive audit contributes to —
    and its census deltas are readable from — the same delta chain the
    scheduled consolidation cycle keys off.
    """
    # Count every completion this run pays for, per purpose and model, for the
    # report's usage line and the run record.
    with track_usage() as usage, rung_tally() as tally:
        started_at = _utcnow()
        # 1. Extract — PENDING snapshots scoped to this harvest's entries.
        extracted = 0
        failures = 0
        failed_labels: list[str] = []
        partial_labels: list[str] = []
        refused_labels: list[str] = []
        held_labels: list[str] = []
        stopped: AccountLevelLLMError | None = None
        untried = 0
        budget: ExtractionBudget | None = None
        budget_finish: tuple[int, int, float | None, float | None] = (0, 0, None, None)
        if harvested_entry_ids:
            # Deferred import: the pipeline pulls the extractor registry / LLM
            # stack; load it only when there is something to extract (AGENTS.md
            # deferred-import case 2).
            from particles.corpus.store import get_entry, list_snapshots_for_entry
            from particles.operations.extract import (
                SnapshotOutcome,
                collapse_superseded_pending,
                extract_snapshot,
            )

            # a re-run audit over memory files edited since the last
            # extraction pays for the newest generation of each, not every one.
            collapse = await collapse_superseded_pending(
                session, entry_ids=list(dict.fromkeys(harvested_entry_ids))
            )
            collapse_line = collapse.summary()
            if collapse_line:
                log.info("%s", collapse_line)

            pending: list[tuple[str, str, str]] = []  # (entry_id, snapshot_id, label)
            absent: list[bool] = []
            for entry_id in dict.fromkeys(harvested_entry_ids):  # de-dupe, keep order
                label: str | None = None
                for snap in await list_snapshots_for_entry(session, entry_id):
                    if snap.extraction_status is not ExtractionStatus.PENDING:
                        continue
                    if label is None:
                        entry = await get_entry(session, entry_id)
                        # Human handle: the URI tail (filename / session id), never
                        # the opaque entry uuid.
                        uri = entry.uri_r if entry is not None else None
                        label = uri.rstrip("/").rsplit("/", 1)[-1] if uri else entry_id[:8]
                    pending.append((entry_id, snap.snapshot_id, label))
                    absent.append(snap.warc_record_type is WarcRecordType.ABSENT)
            # a file whose every call the model refused is not sent
            # again while the hold is current; it is reported as held.
            from particles.ingest.refusal_hold import held_snapshot_ids

            held = await held_snapshot_ids(session, snapshot_ids=[s for _, s, _ in pending])
            held_labels.extend(label for _, s, label in pending if s in held)
            absent = [a for (_, s, _), a in zip(pending, absent, strict=True) if s not in held]
            pending = [item for item in pending if item[1] not in held]
            absent_ids = frozenset(s for (_, s, _), a in zip(pending, absent, strict=True) if a)
            # absences after the RESPONSE work, as every extract loop.
            pending = absences_last(pending, absent)
            plan = None
            if budget_usd is not None:
                # Deferred import: extract_run imports this module (AGENTS.md
                # deferred-import case 1).
                from particles.operations.extract_run import (
                    BudgetGate,
                    PendingSnapshot,
                    plan_run,
                )

                plan = await plan_run(
                    session,
                    [PendingSnapshot(e, s, absent=s in absent_ids) for e, s, _ in pending],
                )
                budget = ExtractionBudget(
                    gate=BudgetGate(budget_usd),
                    estimates=plan.high_usd,
                    usage=usage,
                    absent=absent_ids,
                )

            def _settled(
                index: int, label: str, written: Sequence[object], outcome: SnapshotOutcome
            ) -> None:
                nonlocal extracted, failures
                # An empty write is not proof of an empty source: a call that
                # produced nothing usable left the snapshot PENDING and wrote
                # nothing, and a reply cut at the budget lost its tail. Both are
                # disclosed per file (§6), never counted as a clean extraction.
                match outcome.extracted:
                    case "none" if outcome.refusal_recorded:
                        # Every call refused: held, not a failure.
                        refused_labels.append(label)
                    case "none":
                        failures += 1
                        failed_labels.append(label)
                    case "partial":
                        extracted += 1
                        partial_labels.append(label)
                    case "full":
                        extracted += 1
                if on_progress is not None:
                    on_progress(
                        AuditProgress(
                            phase="extract",
                            done=index,
                            total=len(pending),
                            label=label,
                            particles=len(written),
                            failed=outcome.extracted == "none",
                            partial=outcome.extracted == "partial",
                        )
                    )

            def _failed(
                index: int, entry_id: str, snapshot_id: str, label: str, exc: Exception
            ) -> None:
                nonlocal failures
                failures += 1
                failed_labels.append(label)
                log.warning(
                    "audit: extraction failed for %s/%s: %s",
                    entry_id[:8],
                    snapshot_id[:8],
                    exc,
                )
                if on_progress is not None:
                    on_progress(
                        AuditProgress(
                            phase="extract",
                            done=index,
                            total=len(pending),
                            label=label,
                            failed=True,
                        )
                    )

            def _untried(label: str) -> None:
                nonlocal untried
                untried += 1

            # the model calls overlap, the store writes do not. An
            # in-memory store cannot give each task its own session.
            concurrency = get_config().audit.extraction_concurrency
            if concurrency > 1 and len(pending) > 1 and not store_is_in_memory(store):
                stopped = await _extract_concurrently(
                    pending,
                    store=store,
                    agent_id=agent_id,
                    concurrency=concurrency,
                    extract_snapshot=extract_snapshot,
                    on_settled=_settled,
                    on_failed=_failed,
                    on_untried=_untried,
                    budget=budget,
                )
            else:
                for index, (entry_id, snapshot_id, label) in enumerate(pending, start=1):
                    if budget is not None and not budget.admit(snapshot_id):
                        continue
                    outcome = SnapshotOutcome()
                    try:
                        written = await extract_snapshot(
                            session,
                            entry_id,
                            snapshot_id,
                            agent_id=agent_id,
                            skip_if_superseded=True,
                            outcome_out=outcome,
                        )
                        await session.commit()
                    except AccountLevelLLMError as exc:
                        # not a per-file failure. Every later call
                        # would fail the same way, so stop and disclose once;
                        # this snapshot and the rest are still PENDING.
                        await session.rollback()
                        stopped = exc
                        untried = len(pending) - index + 1
                        break
                    except Exception as exc:  # noqa: BLE001 — census the rest; disclose the failure
                        await session.rollback()
                        _failed(index, entry_id, snapshot_id, label, exc)
                        continue
                    finally:
                        if budget is not None:
                            budget.settle(snapshot_id)
                    _settled(index, label, written, outcome)
            if stopped is not None:
                log.error(
                    "audit: extraction stopped (account-level), %d snapshot(s) untried: %s",
                    untried,
                    stopped,
                )
            if budget is not None and budget.left and plan is not None:
                left = set(budget.left)
                count, chars, rest = plan.remaining({s.snapshot_id for s in plan.snapshots} - left)
                budget_finish = (count, chars, rest.low_usd, rest.high_usd)
                log.info("audit: budget reached, %d snapshot(s) left pending", count)
        extraction_spent = usage.snapshot().priced_cost_usd if budget_usd is not None else None

        # 2–3. Collect findings through the shared finder-normalization seam.
        duplicate_mode = SuggestMode.LLM_JUDGE if (judge and semantic) else SuggestMode.REPORT
        if on_progress is not None:
            census_label = (
                "contradiction probe + duplicate scan"
                if semantic and not llm_circuit_open()
                else "structural checks + duplicate scan"
            )
            on_progress(AuditProgress(phase="census", done=0, total=1, label=census_label))

        # Harvested-scope particle-id set: pairs where at least one side traces to
        # this harvest's entries. Shared by the contradiction probe and the
        # duplicate scan (computed once, independent of ``semantic`` since
        # the duplicate scan runs even when semantic is off). ``None`` ⇒ store-wide
        # (the re-audit / ``--scope store`` path).
        harvested_scope_ids: frozenset[str] | None = None
        if contradiction_scope == "harvested":
            harvested_scope_ids = frozenset(
                await get_particle_ids_for_entries(session, list(harvested_entry_ids or []))
            )

        # Bound the probe: the audit — unlike lint —
        # is cost-gated, so it always caps, optionally scopes to this harvest's
        # beliefs, and streams per-pair progress. The control carries the
        # candidate-pair census back out for the §6 "probed X of Y" disclosure.
        probe_control: ContradictionProbeControl | None = None
        if semantic:

            def _probe_progress(done: int, total: int) -> None:
                if on_progress is not None:
                    on_progress(
                        AuditProgress(
                            phase="probe", done=done, total=total, label="contradiction probe"
                        )
                    )

            def _verify_progress(done: int, total: int) -> None:
                if on_progress is not None:
                    on_progress(
                        AuditProgress(
                            phase="probe",
                            done=done,
                            total=total,
                            label="second reading of flagged pairs",
                        )
                    )

            audit_cfg = get_config().audit
            probe_control = ContradictionProbeControl(
                max_probes=audit_cfg.max_contradiction_probes,
                scope_particle_ids=harvested_scope_ids,
                on_progress=_probe_progress if on_progress is not None else None,
                # a flag counts in the headline only once a second,
                # context-rich reading confirms it.
                verify=audit_cfg.verify_contradictions,
                max_verifications=audit_cfg.max_contradiction_verifications,
                on_verify_progress=_verify_progress if on_progress is not None else None,
            )

        failures_before = llm_failure_count()
        trips_before = llm_trip_count()
        withheld: dict[str, int | None] = {}
        session_bound: list[str] = []
        cards = await collect_cards(
            session,
            semantic=semantic,
            duplicate_mode=duplicate_mode,
            contradiction_probe=probe_control,
            duplicate_scope_ids=harvested_scope_ids,
            withheld=withheld,
            session_bound=session_bound,
        )
        probe_failures = llm_failure_count() - failures_before
        # read the composed-badge set off the full collection, before
        # the duplicate harvest-scoping below narrows it.
        contested_ids = contested_ids_from(cards)
        disclosure_cards = list(cards)
        cards, number_variants = await _drop_number_variants(session, cards)

        # harvest-scope the duplicate headline/exemplars. The scan ran
        # store-wide (REPORT enumeration is pure cosine); keep the store-wide total
        # M for the tail disclosure, then drop DUPLICATE_PAIR cards that don't touch
        # this harvest so the headline / exemplars / verdict census describe the
        # harvest — never store-wide pollution mislabelled as a harvest finding.
        duplicate_total = sum(1 for c in cards if c.kind in _DUPLICATE_KINDS)
        if harvested_scope_ids is not None:
            cards = [
                c
                for c in cards
                if c.kind not in _DUPLICATE_KINDS
                or any(pid in harvested_scope_ids for pid in c.particle_ids)
            ]
        duplicate_beliefs = len(
            {pid for c in cards if c.kind is CardKind.DUPLICATE_GROUP for pid in c.particle_ids}
        )

        await score_cards(session, cards, contested_ids=contested_ids)

        # 4. Assemble: full per-kind counts, top exemplars with claim text.
        exemplars_per_class = get_config().audit.exemplars_per_class
        buckets = build_buckets(cards, exemplars_per_class)
        await _attach_particle_briefs(
            session, [card for bucket in buckets for card in bucket.exemplars]
        )
        quality: QualityReport = await get_quality_report(session)

        # The breaker half-opens after ``llm.unavailable_backoff_seconds``, so a
        # trip during a long census may already have expired here; the trip count
        # remembers it.
        llm_lost = llm_circuit_open() or llm_trip_count() > trips_before
        skipped = (not semantic) or llm_lost
        reason = semantic_skip_reason
        if skipped and reason is None:
            if llm_lost:
                cause = llm_unavailable_cause()
                reason = f"LLM unavailable ({cause})" if cause else "LLM unavailable"
            else:
                reason = "semantic checks disabled"

        verdict_counts: dict[str, int] = {}
        if judge and semantic:
            # the judge reads pairs, so its census counts pairs.
            for card in cards:
                if card.kind is not CardKind.DUPLICATE_GROUP:
                    continue
                for edge in card.pairs or []:
                    value = (
                        edge.verdict.verdict.value
                        if edge.verdict
                        else JudgeVerdictKind.UNSURE.value
                    )
                    verdict_counts[value] = verdict_counts.get(value, 0) + 1

        report = AuditReport(
            store=store,
            files_audited=files_audited,
            transcripts_audited=transcripts_audited,
            harvested_new=harvested_new,
            harvested_unchanged=harvested_unchanged,
            extracted_snapshots=extracted,
            extraction_failures=failures,
            extraction_failed_files=failed_labels,
            extraction_partial_files=partial_labels,
            extraction_refused_files=refused_labels,
            extraction_held_files=held_labels,
            extraction_stopped_reason=(
                describe_account_level_failure(stopped.cause) if stopped is not None else None
            ),
            extraction_untried=untried,
            extraction_budget_usd=budget_usd,
            extraction_budget_left=budget_finish[0],
            extraction_budget_left_chars=budget_finish[1],
            extraction_spent_usd=extraction_spent,
            extraction_finish_low_usd=budget_finish[2],
            extraction_finish_high_usd=budget_finish[3],
            beliefs=quality.active_particles,
            subjects=quality.total_subjects,
            snapshots_failed=quality.snapshots_failed,
            buckets=buckets,
            subjects_suggested=count_suggested(cards),
            subjects_session_bound=len(session_bound),
            judged=judge and semantic,
            duplicate_verdicts=verdict_counts,
            semantic_skipped=skipped,
            semantic_skip_reason=reason if skipped else None,
            semantic_probe_failures=probe_failures,
            contradiction_probe_scope=contradiction_scope if probe_control is not None else None,
            contradiction_candidate_pairs=(
                probe_control.candidate_pairs if probe_control is not None else 0
            ),
            contradiction_intra_scope_pairs=(
                probe_control.intra_scope_pairs if probe_control is not None else 0
            ),
            contradiction_probes_run=probe_control.probes_run if probe_control is not None else 0,
            duplicate_scope="harvested" if harvested_scope_ids is not None else "store",
            duplicate_candidate_pairs_total=duplicate_total,
            duplicate_group_beliefs=duplicate_beliefs,
            duplicate_number_variants=number_variants,
            duplicate_withheld=withheld,
            estimate=estimate,
        )
    record_contradiction_census(report, probe_control)
    await record_disclosure_state(session, report, disclosure_cards)
    report.llm_usage = usage.snapshot()
    report.rung_counts = tally.payload()

    # the run-record fold. Deferred import — the
    # consolidation module pulls the reconcile/ingest stack this census path
    # otherwise never loads (AGENTS.md deferred-import case 2).
    from particles.operations.consolidation import record_audit_run

    await record_audit_run(session, report, started_at=started_at, actor=agent_id)
    return report


# ---------------------------------------------------------------------------
# The renderer (§6) — one renderer for terminal and --output
# ---------------------------------------------------------------------------

# Per-class next verbs (§5): every class ends with its door into an existing loop.
_NEXT_VERBS: dict[str, str] = {
    "contradictions": (
        "next: particles curate --kind inconsistency · particles curate --kind contradiction"
    ),
    "duplicates": "next: particles links suggest --judge · particles curate --kind duplicate_group",
    "stale": "next: particles curate --kind stale",
    # a divergence- or stance-only card has no INCONSISTENCY for
    # `review` to resolve, so its door is the drill-down that shows the reading.
    "contested": ("next: particles query --contestedness · particles curate --kind contested"),
}

_STALE_KINDS = (CardKind.STALE, CardKind.RECENCY_DECAY, CardKind.CONFIDENCE_DECAY)


def _short(pid: str) -> str:
    return f"{pid[:8]}…"


def _exemplar_lines(card: CurationCard) -> list[str]:
    """Render one exemplar: claim text, partner claim for pairs, short id."""
    lines: list[str] = []
    briefs = {b.particle_id: b for b in card.particles}
    if card.particle_ids:
        first = card.particle_ids[0]
        content = briefs[first].content if first in briefs else "(claim text unavailable)"
        lines.append(f'  • "{content}"  [{_short(first)}]')
        for partner in card.particle_ids[1:]:
            partner_content = (
                briefs[partner].content if partner in briefs else "(claim text unavailable)"
            )
            lines.append(f'    ↔ "{partner_content}"  [{_short(partner)}]')
    elif card.corpus_url is not None:
        lines.append(f"  • {card.corpus_url}")
    if card.diagnostic:
        # One line, cut at a word with an ellipsis: a model-written description
        # can run to a paragraph, and a finding line is a pointer, not the text.
        lines.append(f"    — {one_line(card.diagnostic, 200)}")
    return lines


def _judged_duplicate_split(report: AuditReport) -> tuple[int, int, int]:
    """(paraphrase, distinct, unsure) counts from the report's verdict census."""
    counts = report.duplicate_verdicts
    paraphrase = counts.get(JudgeVerdictKind.PARAPHRASE.value, 0)
    distinct = counts.get(JudgeVerdictKind.DISTINCT.value, 0)
    unsure = sum(counts.values()) - paraphrase - distinct
    return paraphrase, distinct, max(0, unsure)


def _incomplete_label(report: AuditReport) -> str:
    """``INCOMPLETE: contradiction check skipped, LLM unavailable`` for the header.

    The header names the cause *class* only; the lines below it carry the
    detail (``LLM unavailable (credit balance too low)``, the files that were
    not extracted).
    """
    causes: list[str] = []
    if report.extraction_stopped_reason is not None:
        n = report.extraction_untried
        causes.append(f"extraction stopped, {n} {_unit_noun(report, n)} untried")
    if report.extraction_budget_left:
        n = report.extraction_budget_left
        causes.append(f"budget reached, {n} {_unit_noun(report, n)} untried")
    if report.extraction_failures:
        n = report.extraction_failures
        causes.append(f"{n} {_unit_noun(report, n)} not extracted")
    if report.semantic_skipped:
        reason = (report.semantic_skip_reason or "LLM unavailable").split(" (", 1)[0]
        causes.append(f"contradiction check skipped, {reason}")
    return "INCOMPLETE: " + "; ".join(causes)


#: How many file names an extraction disclosure line spells out before "and N more".
_NAMED_FILES = 5


def _unit_noun(report: AuditReport, n: int) -> str:
    """``file`` for a memory-file harvest, ``entry`` once transcripts ride along."""
    if report.transcripts_audited:
        return "entry" if n == 1 else "entries"
    return "file" if n == 1 else "files"


def _name_files(labels: Sequence[str]) -> str:
    named = ", ".join(labels[:_NAMED_FILES])
    rest = len(labels) - _NAMED_FILES
    return f"{named} and {rest} more" if rest > 0 else named


def _extraction_lines(report: AuditReport) -> list[str]:
    """The per-file extraction outcome, printed directly under the header (§6).

    Empty when this run extracted nothing (a re-audit, or a harvest whose
    every file was already extracted). Otherwise it always prints, including
    the all-clear, so a reader never has to infer that no file was lost. A run
    that stopped on an account-level failure says so on its own line.
    """
    refused = report.extraction_refused_files + report.extraction_held_files
    attempted = report.extracted_snapshots + report.extraction_failures
    stopped = report.extraction_stopped_reason is not None or report.extraction_budget_left > 0
    if not attempted and not refused and not stopped:
        return []
    held_lines = (
        [
            f"    held: refused by the extraction model, so absent from every count below "
            f"until the model or the file changes: {_name_files(refused)}"
        ]
        if refused
        else []
    )
    if stopped:
        n = report.extraction_untried
        held_lines.append(
            f"    stopped: the LLM account is unavailable ({report.extraction_stopped_reason}), "
            f"so {n} {_unit_noun(report, n)} were not tried and are still pending"
        )
    if report.extraction_budget_left:
        n = report.extraction_budget_left
        held_lines.append(
            f"    stopped: the budget was reached ({_budget_spend(report)} spent), so {n} "
            f"{_unit_noun(report, n)} {_were(n)} not tried and {_are(n)} still pending"
        )
    if not attempted:
        head = (
            f"  Extraction: {_count(len(refused), 'file')} held: refused, none extracted."
            if refused
            else "  Extraction: stopped before any file was extracted."
        )
        return [head, *held_lines]
    full = report.extracted_fully
    partial = len(report.extraction_partial_files)
    failed = report.extraction_failures
    if not partial and not failed:
        every = "" if stopped else "all "
        return [
            f"  Extraction: {every}{attempted} {_unit_noun(report, attempted)} extracted in full.",
            *held_lines,
        ]
    lines = [
        f"  Extraction: {full} of {attempted} {_unit_noun(report, attempted)} in full, "
        f"{partial} cut short at the output-token limit, {failed} not at all."
    ]
    if failed:
        lines.append(
            f"    not extracted, so absent from every count below: "
            f"{_name_files(report.extraction_failed_files)}"
        )
    if partial:
        lines.append(
            f"    cut short, so claims after the cut are missing: "
            f"{_name_files(report.extraction_partial_files)}"
        )
    lines.extend(held_lines)
    return lines


def _were(n: int) -> str:
    return "was" if n == 1 else "were"


def _are(n: int) -> str:
    return "is" if n == 1 else "are"


def _usd_or_unknown(value: float | None) -> str:
    return "$?" if value is None else format_usd(value)


def _budget_spend(report: AuditReport) -> str:
    """``$1.20 of $3.00``: the extraction phase's spend against its budget."""
    budget = _usd_or_unknown(report.extraction_budget_usd)
    if report.extraction_spent_usd is None:
        return budget
    return f"{_usd_or_unknown(report.extraction_spent_usd)} of {budget}"


def _finish_price(report: AuditReport) -> str:
    """What reading the budget's remainder would cost, or why there is no figure."""
    low, high = report.extraction_finish_low_usd, report.extraction_finish_high_usd
    if high is None:
        return "unpriced on the extraction model"
    return f"about {_usd_or_unknown(low)}–{_usd_or_unknown(high)} at list price"


def _count(n: int, singular: str, plural: str | None = None) -> str:
    """``1 belief pair`` / ``2 belief pairs``: a count with its noun in agreement."""
    return f"{n} {singular if n == 1 else (plural or singular + 's')}"


def render_audit_report(report: AuditReport) -> str:
    """Render the census in the §5 approved shape — terminal and Markdown share it."""
    lines: list[str] = []

    # --- Header -----------------------------------------------------------
    # An incomplete run says so where the eye lands first, not only in a
    # disclosure line below the counts.
    incomplete = "" if report.complete else f" ({_incomplete_label(report)})"
    if report.files_audited is not None:
        sources = f"{report.files_audited} memory file{'s' if report.files_audited != 1 else ''}"
        if report.transcripts_audited:
            sources += (
                f" + {report.transcripts_audited} "
                f"transcript{'s' if report.transcripts_audited != 1 else ''}"
            )
        lines.append(
            f"Audited {sources}{incomplete} → {report.beliefs} beliefs "
            f"about {report.subjects} subjects."
        )
    else:
        lines.append(
            f"Re-audited store '{report.store}'{incomplete} → {report.beliefs} beliefs "
            f"about {report.subjects} subjects."
        )
    lines.extend(_extraction_lines(report))
    lines.append("")

    # --- Headline classes (always shown, zero or not; §5) ------------------
    contradiction_n = report.count(CardKind.CONTRADICTION)
    # The open-record term counts records, one INCONSISTENCY card each.
    # An open census record is one cross-source disagreement,
    # so it counts once, across files; the rest were recorded at
    # extract time.
    records_n, observer_contested_n = report.contested_split()
    census_n = min(report.disclosure_open_records, records_n)
    contested_n = records_n - census_n
    dup_n = report.count(CardKind.DUPLICATE_GROUP) + report.count(CardKind.DUPLICATE_PAIR)
    over = f" over {_count(report.duplicate_group_beliefs, 'belief')}"
    expired_n = report.count(CardKind.STALE)
    aged_n = report.count(CardKind.RECENCY_DECAY) + report.count(CardKind.CONFIDENCE_DECAY)

    # the class counts disagreements, not claim pairs; pairs
    # connected through a shared claim count once. A contradiction card the
    # probe did not report (a recorded CONTRADICTS edge) counts as
    # its own disagreement. "Across files" is computed per group.
    if report.contradiction_disagreements is not None:
        unprobed = max(0, contradiction_n - report.contradiction_grouped_pairs)
        contradiction_n = report.contradiction_disagreements + unprobed
        within_file_n = report.contradiction_disagreements_within_one_note
    else:
        within_file_n = min(report.contradiction_same_source, contradiction_n)
    by_origin = [f"{contradiction_n - within_file_n + census_n} across files"]
    if within_file_n:
        by_origin.append(f"{within_file_n} within one file")
    by_origin.append(f"{contested_n} contested at extract time")
    headline: list[tuple[str, str]] = []
    headline.append(
        (
            _count(contradiction_n + contested_n + census_n, "potential contradiction"),
            f"({', '.join(by_origin)})",
        )
    )
    if report.judged:
        paraphrase, distinct, unsure = _judged_duplicate_split(report)
        headline.append(
            (
                _count(dup_n, "group of possible duplicates", "groups of possible duplicates")
                + over,
                f"(LLM-judged pairs: {paraphrase} paraphrase, {distinct} distinct, "
                f"{unsure} unsure)",
            )
        )
    else:
        headline.append(
            (
                _count(dup_n, "group of likely duplicates", "groups of likely duplicates") + over,
                "(unjudged similarity candidates; --judge to verify)",
            )
        )
    headline.append(
        (
            _count(expired_n + aged_n, "probably-stale fact"),
            f"({aged_n} aged past their source's decay horizon, {expired_n} expired)",
        )
    )
    width = max(len(label) for label, _ in headline)
    for label, detail in headline:
        lines.append(f"  {label.ljust(width)}  {detail}")

    if report.semantic_skipped:
        reason = report.semantic_skip_reason or "LLM unavailable"
        lines.append(f"  contradiction check skipped: {reason}")
    elif report.semantic_probe_failures:
        # Only when the phase ran: the call that trips the breaker also counts
        # as a failure, and "skipped" already says everything it would.
        n = report.semantic_probe_failures
        if n == 1:
            what = "probe failed or was declined by the model and was skipped"
        else:
            what = "probes failed or were declined by the model and were skipped"
        lines.append(f"  {n} semantic {what} — contradiction and duplicate counts may read low")
    # the headline counts confirmed pairs, so say how many the first
    # pass flagged and what the second reading kept.
    if report.contradiction_verified and not report.semantic_skipped:
        model = report.contradiction_verify_model or "llm.verification"
        line = (
            f"  contradiction check: the first pass flagged {report.contradiction_flagged} "
            f"of {report.contradiction_probes_run} probed pairs; a second reading "
            f"({model}) confirmed {report.contradiction_confirmed}"
        )
        if report.contradiction_unverified:
            line += (
                f"; {report.contradiction_unverified} not read a second time "
                f"(audit.max_contradiction_verifications or a failed call) and not counted"
            )
        lines.append(line)
    if report.disclosure_open_records or report.disclosure_not_yet:
        total = report.disclosure_open_records + report.disclosure_not_yet
        noun = "disagreement is" if total == 1 else "disagreements are"
        lines.append(
            f"  agent disclosure: {report.disclosure_open_records} of {total} confirmed "
            f"cross-source {noun} an open inconsistency the session digest flags; "
            f"{report.disclosure_not_yet} not yet (the nightly consolidation opens them)"
        )
    if (
        report.contradiction_disagreements is not None
        and report.contradiction_grouped_pairs > report.contradiction_disagreements
    ):
        lines.append(
            f"  {_count(report.contradiction_grouped_pairs, 'contradiction claim pair')} "
            f"count as {_count(report.contradiction_disagreements, 'disagreement')}: "
            f"pairs that share a claim count once"
        )
    # Proposed disclosures: a scoped or capped probe is a lower
    # bound, never a silent partial census (§6).
    if report.contradiction_probe_scope == "harvested" and not report.semantic_skipped:
        lines.append(
            "  contradiction probe scoped to this harvest's beliefs (each probed "
            "pair touches at least one; intra-harvest pairs probed first) — "
            "pass --scope store to probe the whole store"
        )
    # the saving from the probe-verdict ledger, as a number.
    if report.contradiction_previously_cleared and not report.semantic_skipped:
        lines.append(
            f"  contradiction probe: {_count(report.contradiction_previously_cleared, 'pair')} "
            f"skipped as previously cleared (both claims unchanged since a probe answered "
            f"no; not counted against audit.max_contradiction_probes)"
        )
    if (
        not report.semantic_skipped
        and report.contradiction_probes_run < report.contradiction_candidate_pairs
    ):
        cap = get_config().audit.max_contradiction_probes
        # under harvested scope, name the tier split so the operator
        # can see whether the cap ever reached the cross-store tier.
        split = ""
        if report.contradiction_probe_scope == "harvested":
            intra = report.contradiction_intra_scope_pairs
            cross = report.contradiction_candidate_pairs - intra
            split = f"{intra} intra-harvest, {cross} cross-store; "
        lines.append(
            f"  contradiction probe capped: probed {report.contradiction_probes_run} of "
            f"{report.contradiction_candidate_pairs} candidate pairs "
            f"({split}audit.max_contradiction_probes = {cap}) — the contradiction count "
            f"may read low"
        )
    # a harvest-scoped duplicate headline discloses the store-wide
    # total so the scan's full reach (e.g. pre-existing store pollution) is
    # never hidden behind the harvest-scoped count.
    if report.duplicate_scope == "harvested" and report.duplicate_candidate_pairs_total > dup_n:
        store_dups = report.duplicate_candidate_pairs_total
        lines.append(
            f"  duplicate scan is store-wide; {store_dups} candidate groups total, "
            f"{dup_n} involve this harvest — pass --scope store to surface "
            f"all {store_dups}"
        )

    if report.duplicate_number_variants:
        n = report.duplicate_number_variants
        lines.append(
            f"  {_count(n, 'candidate pair')} set aside as not duplicates: the two claims "
            f"differ only in a number"
        )
    for stamp, held in sorted(report.duplicate_withheld.items()):
        if held is None:
            lines.append(f"  {stamp} off: no candidate pair was withheld")
        elif held:
            reason = WITHHELD_REASONS.get(stamp.partition("@")[0], "a rung ruled them different")
            lines.append(
                f"  {_count(held, 'candidate pair')} withheld across the store: {reason} ({stamp})"
            )

    # --- Secondary line (only nonzero kinds; §5) ----------------------------
    also: list[str] = []
    uncited_n = report.count(CardKind.UNCITED_URL)
    no_subject_n = (
        report.count(CardKind.NO_SUBJECT)
        + report.count(CardKind.SUBJECTLESS_SOURCE)
        + report.subjects_session_bound
    )
    cascade_n = report.count(CardKind.RETRACTION_CASCADE)
    provenance_n = report.count(CardKind.BROKEN_PROVENANCE)
    if uncited_n:
        also.append(f"{uncited_n} cited sources never captured")
    if no_subject_n:
        line = f"{no_subject_n} beliefs have no resolvable subject"
        notes: list[str] = []
        if report.subjects_suggested:
            # the beliefs whose card carries a suggested subject.
            notes.append(
                f"{report.subjects_suggested} recoverable by `particles subjects relink-gated`"
            )
        if report.subjects_session_bound:
            # counted with the rest, and not asked about.
            notes.append(
                f"{report.subjects_session_bound} report only their session's moment "
                "and are not asked for a subject"
            )
        if notes:
            line += f" ({'; '.join(notes)})"
        also.append(line)
    if cascade_n:
        also.append(f"{cascade_n} beliefs depend on a retracted belief")
    if provenance_n:
        also.append(f"{provenance_n} beliefs cite a missing corpus entry")
    if report.snapshots_failed:
        also.append(f"{report.snapshots_failed} snapshots failed extraction")
    if observer_contested_n:
        contested_bucket = report.bucket(CardKind.CONTESTED)
        counted = contested_bucket.bases if contested_bucket is not None else {}
        by_basis = ", ".join(
            f"{counted[b]} {b}" for b in ("stance", "divergence") if counted.get(b)
        )
        also.append(f"{observer_contested_n} beliefs contested by observer signal ({by_basis})")
    if also:
        lines.append("")
        lines.append("  Also: " + " · ".join(also))
        if uncited_n:
            lines.append("  next: particles deposit <url> · particles curate --kind uncited_url")

    # --- Exemplars per headline class (§5) ----------------------------------
    def _class_block(
        title: str,
        kinds: Sequence[CardKind],
        verbs: str,
        where: Callable[[CurationCard], bool] | None = None,
    ) -> None:
        exemplars: list[CurationCard] = []
        for kind in kinds:
            bucket = report.bucket(kind)
            if bucket is not None:
                exemplars.extend(c for c in bucket.exemplars if where is None or where(c))
        if not exemplars:
            return
        exemplars.sort(key=lambda c: (-c.leverage, c.key))
        limit = get_config().audit.exemplars_per_class
        lines.append("")
        lines.append(title)
        for card in exemplars[:limit]:
            lines.extend(_exemplar_lines(card))
        lines.append(f"  {verbs}")

    dup_title = "Verified duplicates" if report.judged else "Likely-duplicate groups"
    _class_block(
        "Potential contradictions",
        (CardKind.CONTRADICTION, CardKind.INCONSISTENCY),
        _NEXT_VERBS["contradictions"],
    )
    if observer_contested_n:
        # every CONTESTED card now fires an observer-signal basis.
        _class_block(
            "Contested by observer signal", (CardKind.CONTESTED,), _NEXT_VERBS["contested"]
        )
    _class_block(dup_title, _DUPLICATE_KINDS, _NEXT_VERBS["duplicates"])
    _class_block("Probably-stale facts", _STALE_KINDS, _NEXT_VERBS["stale"])

    # --- Disclosures + footer (§5/§6) ---------------------------------------
    if report.extraction_stopped_reason is not None:
        n = report.extraction_untried
        lines.append("")
        lines.append(
            f"  Extraction stopped: the LLM account is unavailable, so {n} "
            f"{_unit_noun(report, n)} were not tried. They are still pending: re-run this "
            f"audit, or run 'particles extract --all-pending', once the account works."
        )
    if report.extraction_budget_left:
        n = report.extraction_budget_left
        lines.append("")
        lines.append(
            f"  Budget reached: spent {_budget_spend(report)} on extraction, so {n} "
            f"{_unit_noun(report, n)} ({report.extraction_budget_left_chars:,} characters) "
            f"{_were(n)} not tried. They stay pending and are not in query answers until read; "
            f"finishing them is {_finish_price(report)}. Re-run this audit, with "
            f"--budget-usd for the next part, or run 'particles extract --all-pending'."
        )
    if report.extraction_failures:
        n = report.extraction_failures
        lines.append("")
        lines.append(
            f"  {n} {_unit_noun(report, n)} produced no beliefs because extraction failed. "
            f"They are still pending: re-run this audit to retry them."
        )
    lines.append("")
    if report.beliefs:
        lines.append(
            "note: confidence on this content is self-reported and capped, "
            "not benchmark-calibrated."
        )
    lines.append("Run 'particles curate' to work these down a few at a time.")
    if report.projection_rendered:
        lines.append(
            "MEMORY.md was re-projected from the audited store — its memory-index "
            "region now reflects these beliefs."
        )
    if report.llm_usage is not None:
        lines.append(render_usage_line(report.llm_usage))
    return "\n".join(lines) + "\n"
