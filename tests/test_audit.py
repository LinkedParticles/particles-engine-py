# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the first-run memory audit operation + renderer.

Pins the deterministic parts with injected cards / mocked finders: bucket
grouping and counts, exemplar ranking and claim-text attachment, the approved
§5 renderer phrasing (hedged labels, secondary lines, next verbs, disclosed
skips, the uncalibrated-confidence footnote), the §4 estimate math, the
extract-scoping, and the ``RECENCY_DECAY`` shared-seam card mapping. The
end-to-end fixture run with live extraction is the integration tier
(``tests/test_integration_audit.py``).
"""

from __future__ import annotations

import math
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import ProviderSelection, TokenPrice, get_config
from particles.core.schema import (
    Confidence,
    ExtractionStatus,
    JudgeVerdictKind,
    LintFinding,
    LintReport,
    Mutability,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    SuggestMode,
    SuggestReport,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.llm.usage import format_usd
from particles.operations.audit import (
    AuditBucket,
    AuditReport,
    build_buckets,
    cost_summary,
    estimate_extraction,
    extraction_chars,
    plan_extraction,
    price_range,
    render_audit_report,
    render_cost,
    render_estimate,
    resolves_subjects,
    run_memory_audit,
)
from particles.operations.curation.cards import (
    CardKind,
    CurationCard,
    DuplicateEdge,
    DuplicateVerdict,
    ParticleBrief,
    gestures_for,
)
from particles.operations.curation.collect import collect_cards
from tests._client_fixtures import stream_via_create


def _group(a: str, b: str, verdict: JudgeVerdictKind | None = None) -> CurationCard:
    """A one-pair ``duplicate_group`` card, as the finder now emits."""
    edge = DuplicateEdge(
        a=a,
        b=b,
        similarity=0.95,
        verdict=DuplicateVerdict(verdict=verdict) if verdict is not None else None,
    )
    return CurationCard(
        kind=CardKind.DUPLICATE_GROUP,
        particle_ids=[a, b],
        diagnostic="diag",
        suggested_gestures=gestures_for(CardKind.DUPLICATE_GROUP),
        pairs=[edge],
        survivor_id=a,
    )


def _card(
    kind: CardKind,
    *ids: str,
    leverage: float = 0.0,
    diagnostic: str = "diag",
    url: str | None = None,
    verdict: JudgeVerdictKind | None = None,
    bases: list[str] | None = None,
) -> CurationCard:
    return CurationCard(
        kind=kind,
        particle_ids=list(ids),
        corpus_url=url,
        diagnostic=diagnostic,
        suggested_gestures=gestures_for(kind),
        leverage=leverage,
        verdict=DuplicateVerdict(verdict=verdict) if verdict is not None else None,
        contested_bases=bases,
    )


def _brief(pid: str, content: str) -> ParticleBrief:
    return ParticleBrief(
        particle_id=pid, content=content, effective_confidence=0.5, status="ACTIVE"
    )


# ---------------------------------------------------------------------------
# Estimate
# ---------------------------------------------------------------------------


class TestEstimate:
    def test_small_source_is_one_call(self) -> None:
        est = estimate_extraction([100])
        assert est.entries == 1
        assert est.estimated_llm_calls == 1
        assert est.total_chars == 100
        assert est.estimated_tokens == 25

    def test_large_source_chunks(self) -> None:
        # html_chunk_size default 15000 → ceil(40000 / 15000) = 3 calls.
        assert estimate_extraction([40_000]).estimated_llm_calls == 3

    def test_capped_at_max_llm_calls_per_source(self) -> None:
        # max_llm_calls_per_source default 8; 200k chars would be 14 chunks.
        assert estimate_extraction([200_000]).estimated_llm_calls == 8

    def test_empty_texts_skipped(self) -> None:
        est = estimate_extraction([0, 100, 0])
        assert est.entries == 1
        assert est.estimated_llm_calls == 1

    def test_render_estimate_mentions_probes(self) -> None:
        line = render_estimate(estimate_extraction([100, 100]))
        assert "Estimate: 2 entries" in line
        assert "Contradiction probes" in line
        assert "while extraction reconciles new beliefs" in line


class TestEstimatePricing:
    """The dollar range: list price over the token projection, or an honest refusal."""

    @pytest.fixture(autouse=True)
    def _unscaled(self) -> None:
        """Measure the per-call model unscaled; the shipped scale has its own test."""
        get_config().audit.estimate_output_scale_by_model = {}

    def test_price_range_arithmetic(self) -> None:
        cost = price_range(
            input_tokens=1_000_000,
            output_tokens_low=100_000,
            output_tokens_high=200_000,
            output_tokens_ceiling=500_000,
            probe_input_tokens=1_000_000,
            probe_output_tokens=100_000,
            extraction_price=TokenPrice(input=2.0, output=10.0),
            probe_price=TokenPrice(input=1.0, output=5.0),
        )
        assert cost is not None
        # Low spends no probes; high and ceiling spend every capped probe ($1.50).
        assert cost.expected_low_usd == pytest.approx(2.0 + 1.0)
        assert cost.expected_high_usd == pytest.approx(2.0 + 2.0 + 1.5)
        assert cost.ceiling_usd == pytest.approx(2.0 + 5.0 + 1.5)

    def test_unpriced_extraction_model_prices_nothing(self) -> None:
        assert (
            price_range(
                input_tokens=10,
                output_tokens_low=10,
                output_tokens_high=10,
                output_tokens_ceiling=10,
                probe_input_tokens=0,
                probe_output_tokens=0,
                extraction_price=None,
                probe_price=TokenPrice(input=1.0, output=5.0),
            )
            is None
        )

    def test_unpriced_probe_model_prices_nothing_only_when_probes_run(self) -> None:
        kwargs: dict[str, Any] = {
            "input_tokens": 10,
            "output_tokens_low": 10,
            "output_tokens_high": 10,
            "output_tokens_ceiling": 10,
            "extraction_price": TokenPrice(input=1.0, output=1.0),
            "probe_price": None,
        }
        assert price_range(probe_input_tokens=300, probe_output_tokens=100, **kwargs) is None
        assert price_range(probe_input_tokens=0, probe_output_tokens=0, **kwargs) is not None

    def test_ceiling_is_calls_times_max_tokens_plus_the_expected_retries(self) -> None:
        # Four short entries, none near the first budget: the retry rate alone
        # is the floor, so one retry rides on the ceiling at its own budget.
        get_config().audit.estimate_extraction_retry_rate = 0.25
        est = estimate_extraction([100] * 4)
        extraction = get_config().extraction
        assert est.estimated_llm_calls == 4
        assert est.expected_retries == pytest.approx(1.0)
        assert est.ceiling_retries == 1
        assert est.output_tokens_ceiling == 4 * extraction.max_tokens + extraction.retry_max_tokens
        assert est.output_tokens_low <= est.output_tokens_high <= est.output_tokens_ceiling

    def test_the_default_models_shipped_scale_applies_and_merges_under_operator_entries(
        self,
    ) -> None:
        """the compiled default is estimated with its measured scale."""
        from particles.config import AuditConfig, ProviderSelection

        audit = get_config().audit
        audit.estimate_output_scale_by_model = AuditConfig().estimate_output_scale_by_model
        audit.estimate_output_tokens_per_call_base = 1000
        audit.estimate_output_tokens_per_source_char = 2.0
        audit.estimate_output_spread = 0.0
        audit.estimate_extraction_retry_rate = 0.0
        scale = audit.estimate_output_scale_by_model[ProviderSelection().model]
        assert estimate_extraction([2_000]).output_tokens_expected == round(5_000 * scale)
        merged = AuditConfig.model_validate(
            {"estimate_output_scale_by_model": {"claude-haiku-4-5": 0.55}}
        ).estimate_output_scale_by_model
        assert merged["claude-haiku-4-5"] == 0.55
        assert merged[ProviderSelection().model] == scale

    def test_no_retries_expected_when_the_retry_is_disabled(self) -> None:
        extraction = get_config().extraction
        extraction.retry_max_tokens = extraction.max_tokens
        est = estimate_extraction([100] * 20)
        assert est.expected_retries == 0.0
        assert est.retry_input_tokens == 0
        assert est.output_tokens_ceiling == 20 * extraction.max_tokens
        assert "retr" not in render_estimate(est).split("Contradiction")[0]

    def test_output_scales_with_the_characters_each_call_reads(self) -> None:
        audit = get_config().audit
        audit.estimate_output_tokens_per_call_base = 1000
        audit.estimate_output_tokens_per_source_char = 2.0
        audit.estimate_output_spread = 0.0
        audit.estimate_extraction_retry_rate = 0.0
        assert estimate_extraction([2_000]).output_tokens_expected == 1000 + 4_000
        # Ten times the text is ten times the per-character part, not one more
        # flat call: 15,000 characters is still one chunk and one call.
        est = estimate_extraction([15_000])
        assert est.estimated_llm_calls == 1
        assert est.output_tokens_expected == 1000 + 30_000

    def test_a_call_past_the_first_budget_bills_it_and_retries(self) -> None:
        extraction = get_config().extraction
        audit = get_config().audit
        audit.estimate_output_tokens_per_call_base = 0
        audit.estimate_output_tokens_per_source_char = 4.0
        audit.estimate_output_spread = 0.0
        audit.estimate_extraction_retry_rate = 0.0
        # 10,000 characters want 40,000 tokens: the reply is cut at 32,000 and
        # billed, and the retry at 64,000 writes the call again.
        est = estimate_extraction([10_000])
        assert est.expected_retries == pytest.approx(1.0)
        assert est.output_tokens_expected == extraction.max_tokens + 40_000
        assert est.output_tokens_high == extraction.max_tokens + 40_000
        assert est.retry_input_tokens == 2_500 + extraction.estimate_prompt_overhead_tokens
        assert est.output_tokens_ceiling == extraction.max_tokens + extraction.retry_max_tokens
        assert est.calls_at_risk_of_truncation == 0

    def test_a_call_past_both_budgets_is_disclosed_as_at_risk_of_truncation(self) -> None:
        extraction = get_config().extraction
        get_config().audit.estimate_output_tokens_per_source_char = 10.0
        est = estimate_extraction([15_000])
        assert est.calls_at_risk_of_truncation == 1
        # Neither attempt can bill more than its budget.
        assert est.output_tokens_high == extraction.max_tokens + extraction.retry_max_tokens
        assert "1 call(s) may be cut even at extraction.retry_max_tokens" in render_estimate(est)

    def test_retry_disabled_bills_the_cut_reply_only(self) -> None:
        extraction = get_config().extraction
        extraction.retry_max_tokens = 0
        get_config().audit.estimate_output_tokens_per_source_char = 10.0
        est = estimate_extraction([15_000])
        assert est.expected_retries == 0.0
        assert est.output_tokens_expected == est.output_tokens_high == extraction.max_tokens
        assert est.calls_at_risk_of_truncation == 1

    def test_text_past_the_call_cap_is_not_read_and_is_disclosed(self) -> None:
        # max_llm_calls_per_source 8 × html_chunk_size 15,000 = 120,000 read.
        est = estimate_extraction([200_000])
        assert est.total_chars == 120_000
        assert est.unread_chars == 80_000
        assert est.estimated_tokens == 30_000
        assert "80,000 characters past extraction.max_llm_calls_per_source" in (
            render_estimate(est)
        )

    def test_per_model_scale_multiplies_both_figures(self) -> None:
        get_config().llm.extraction = ProviderSelection(model="claude-haiku-4-5")
        get_config().audit.estimate_output_scale_by_model = {"claude-haiku-4-5": 0.5}
        est = estimate_extraction([100])
        audit = get_config().audit
        assert est.output_tokens_per_call_base == audit.estimate_output_tokens_per_call_base // 2
        assert est.output_tokens_per_source_char == pytest.approx(
            audit.estimate_output_tokens_per_source_char / 2
        )
        assert "×0.5 by audit.estimate_output_scale_by_model[claude-haiku-4-5]" in (
            est.output_basis
        )
        assert "for claude-haiku-4-5" in render_estimate(est)
        get_config().llm.extraction = ProviderSelection(model="claude-sonnet-5")
        assert "estimate_output_scale_by_model" not in estimate_extraction([100]).output_basis

    def test_render_discloses_the_assumed_density(self) -> None:
        line = render_estimate(estimate_extraction([4_000]))
        assert "~2.0 output tokens per source character plus ~1,600 per call" in line
        assert "audit.estimate_output_tokens_per_source_char" in line

    def test_reproduces_the_measured_2026_09_25_run(self) -> None:
        """96 memory files, ~53k source tokens, sonnet-5 extraction, haiku-4-5 probes.

        The run billed $7.97 over 104 extraction calls (8 retried) and 374
        semantic-lint calls, in 96 minutes. The estimate printed before it said
        $1.92-3.57: 2.2 to 4.2 times low. The range has to contain what the
        account was charged, and the time has to be in the right hour.
        """
        config = get_config()
        config.llm.extraction = ProviderSelection(model="claude-sonnet-5")
        config.llm.semantic_lint = ProviderSelection(model="claude-haiku-4-5")
        config.audit.max_contradiction_probes = 200  # the owner's setting
        # The measured run predates the second reading and the
        # subject-resolution judge.
        config.audit.verify_contradictions = False
        config.subjects.wikidata_candidate_selection = "top_hit"
        # 212,792 characters over 96 files, each one extraction call.
        char_counts = [2216] * 95 + [212_792 - 95 * 2216]
        # Today's budgets change only the ceiling, which must count every call
        # at its full budget: 96 first calls at 32,000 plus 8 retries at 64,000.
        now = estimate_extraction(char_counts)
        assert now.output_tokens_ceiling == 96 * 32_000 + 8 * 64_000
        # The run itself used the budgets of its day.
        config.extraction.max_tokens = 16384
        config.extraction.retry_max_tokens = 20000

        est = estimate_extraction(char_counts)
        assert now.cost is not None and est.cost is not None
        assert now.cost.ceiling_usd > est.cost.ceiling_usd
        assert now.cost.expected_high_usd == est.cost.expected_high_usd

        # The same inputs the original estimate printed ("~293,198 extraction input").
        assert est.estimated_llm_calls == 96
        assert est.input_tokens == 293_198
        assert round(est.expected_retries) == 8
        assert est.probe_cap + est.reconcile_probes == pytest.approx(374, abs=5)
        # A memory note is short, so the flat ~7,000 a call still holds for it.
        assert est.output_tokens_expected / 96 == pytest.approx(6_500, rel=0.1)
        assert est.cost.expected_low_usd < 7.97 < est.cost.expected_high_usd
        assert 7.97 < est.cost.ceiling_usd <= 20.0
        assert 80 * 60 <= est.wall_seconds <= 110 * 60
        summary = cost_summary(est)
        assert summary is not None and summary.startswith("≈ $4.93–9.07 expected")
        assert "Time: about 1.5 h, ~58 s per file at most." in render_estimate(est)

    def test_reproduces_the_measured_2026_10_04_design_documents(self) -> None:
        """Six active ADRs, 13-22k characters each, at today's budgets.

        Measured 2026-10-04: 13 extraction calls (11 chunks, 2 retried after a
        reply hit 32,000), 71k input and 317k output tokens, 776 claims, about
        $3.31 of extraction at claude-sonnet-5 list price. The flat 7,000 a
        call the estimate used before priced the 11 calls at 77k output, about
        a quarter of it. The range has to contain the measurement and the
        middle has to be near it.
        """
        config = get_config()
        config.llm.extraction = ProviderSelection(model="claude-sonnet-5")
        config.audit.max_contradiction_probes = 0  # extraction alone
        config.audit.estimate_reconcile_probes_per_extraction_call = 0
        config.audit.verify_contradictions = False
        config.audit.estimate_resolution_calls_per_1k_output_tokens = 0
        est = estimate_extraction([13_400, 20_700, 19_000, 16_800, 21_900, 22_400])
        assert est.estimated_llm_calls == 11
        assert est.output_tokens_low < 317_000 < est.output_tokens_high
        assert est.output_tokens_expected == pytest.approx(317_000, rel=0.1)
        # The full 15,000-character chunks sit near the first budget; about two
        # or three of the eleven calls are expected to retry.
        assert 2 <= est.expected_retries <= 3
        assert est.cost is not None
        assert est.cost.expected_low_usd < 3.31 < est.cost.expected_high_usd
        assert est.cost.expected_high_usd < est.cost.ceiling_usd

    def test_reproduces_the_measured_2026_12_14_web_page(self) -> None:
        """One 130,316-character web page into an empty store, at the defaults.

        Measured 2026-12-14 on claude-sonnet-5-5: 8 extraction calls and 172
        subject-resolution calls, about $1.37 at list price, of which the
        resolution calls were about $0.36. The estimate printed before it
        named no resolution call at all. The range has to contain the bill,
        and the resolution calls have to be counted at no fewer than were made.
        """
        config = get_config()
        config.audit.estimate_output_scale_by_model = {"claude-sonnet-5-5": 0.534}
        est = estimate_extraction([130_316])
        assert est.estimated_llm_calls == 8
        assert est.resolution_calls >= 172
        assert est.cost is not None
        assert est.cost.expected_low_usd < 1.37 < est.cost.expected_high_usd
        assert est.cost.resolution_usd >= 0.36

    def test_a_dense_document_costs_its_length_not_a_flat_call(self) -> None:
        """The case that undershot: one 20k-character design document.

        It is two calls, and at about 7 claims per 1,000 characters it writes
        some 140 claims, far past two memory notes' worth of output.
        """
        note = estimate_extraction([2_000])
        doc = estimate_extraction([20_000])
        assert doc.estimated_llm_calls == 2
        assert doc.output_tokens_expected > 6 * note.output_tokens_expected
        assert doc.output_tokens_expected > 40_000

    def test_input_adds_the_prompt_overhead_per_call(self) -> None:
        est = estimate_extraction([40_000])
        overhead = get_config().extraction.estimate_prompt_overhead_tokens
        assert est.input_tokens == 10_000 + 3 * overhead

    def test_default_model_is_priced_and_rendered_in_dollars(self) -> None:
        est = estimate_extraction([4_000] * 10)
        model = get_config().llm.for_purpose("extraction").model
        assert est.cost is not None and est.unpriced == []
        line = render_cost(est)
        assert line.startswith("Cost: ≈ $")
        assert "expected" in line and "ceiling" in line
        assert f"{model} list price ($" in line
        assert "per MTok" in line
        assert "estimate from list price" in line
        assert "not applied" in line
        assert "Cost: ≈ $" in render_estimate(est)
        summary = cost_summary(est)
        assert summary is not None and summary in line

    def test_probe_model_is_named_when_it_differs(self) -> None:
        get_config().llm.semantic_lint = ProviderSelection(model="claude-haiku-4-5")
        line = render_cost(estimate_extraction([4_000]))
        assert "probes at claude-haiku-4-5 ($1/$5 per MTok)" in line

    def test_unpriced_model_prints_tokens_and_how_to_add_a_price(self) -> None:
        get_config().llm.extraction = ProviderSelection(provider="local", model="llama3.1")
        est = estimate_extraction([4_000])
        assert est.cost is None
        assert est.unpriced == ["local:llama3.1 (llm.extraction)"]
        assert cost_summary(est) is None
        line = render_cost(est)
        assert "$" not in line.split("for example")[0]
        assert "not priced" in line
        assert "llm.price_per_mtok" in line and "config.yaml" in line
        assert '"local:llama3.1"' in line
        # The token projection still prints.
        assert "Tokens: ~" in render_estimate(est)

    def test_operator_price_entry_overrides_the_shipped_one(self) -> None:
        model = get_config().llm.for_purpose("extraction").model
        get_config().llm.price_per_mtok[model] = TokenPrice(input=0.0, output=0.0)
        est = estimate_extraction([4_000])
        assert est.cost is not None
        assert est.cost.ceiling_usd == 0.0
        assert "($0/$0 per MTok)" in render_cost(est)


class TestPlanExtraction:
    """Only what the run will extract is priced (``plan_extraction``)."""

    async def _deposit(
        self,
        session: AsyncSession,
        uri: str,
        text: str,
        *,
        mutability: Mutability = Mutability.MUTABLE,
        status: ExtractionStatus | None = None,
    ) -> str:
        from particles.corpus.store import update_extraction_status
        from particles.operations.deposit import deposit_text_versioned

        _entry, snapshot, _ = await deposit_text_versioned(
            session,
            text=text,
            uri_r=uri,
            source_type="LOCAL_MARKDOWN",
            mutability=mutability,
            deposited_by="audit",
        )
        if status is not None:
            await update_extraction_status(session, snapshot, status)
        await session.commit()
        return snapshot

    def test_new_source_is_read_whole(self) -> None:
        assert extraction_chars("abc", None) == 3

    async def test_already_complete_files_are_skipped_and_counted(
        self, db_session: AsyncSession
    ) -> None:
        # 14 files, 8 of them already extracted and unchanged: the estimate
        # prices the other 6 and says so.
        texts = {f"file:///mem/{i}.md": f"note {i} " * 200 for i in range(14)}
        for i, (uri, text) in enumerate(texts.items()):
            if i < 8:
                await self._deposit(db_session, uri, text, status=ExtractionStatus.COMPLETE)
        plan = await plan_extraction(db_session, list(texts.items()))
        assert plan.already_captured == 8
        assert len(plan.char_counts) == 6

        est = estimate_extraction(plan.char_counts, already_captured=plan.already_captured)
        assert est.entries == 6
        assert est.estimated_llm_calls == 6
        assert est.already_captured == 8
        assert render_estimate(est).startswith(
            "Estimate: 6 entries to extract (8 entries already captured, skipped) → ~6 "
        )
        assert est.input_tokens < estimate_extraction([len(t) for t in texts.values()]).input_tokens

    async def test_everything_captured_estimates_nothing(self, db_session: AsyncSession) -> None:
        await self._deposit(
            db_session, "file:///m/a.md", "a" * 500, status=ExtractionStatus.COMPLETE
        )
        plan = await plan_extraction(db_session, [("file:///m/a.md", "a" * 500)])
        est = estimate_extraction(plan.char_counts, already_captured=plan.already_captured)
        assert est.estimated_llm_calls == 0
        assert est.cost is not None and est.cost.ceiling_usd == 0.0

    async def test_unchanged_but_still_pending_is_extracted(self, db_session: AsyncSession) -> None:
        await self._deposit(db_session, "file:///m/a.md", "a" * 500)
        plan = await plan_extraction(db_session, [("file:///m/a.md", "a" * 500)])
        assert plan.char_counts == [500]
        assert plan.already_captured == 0

    async def test_unchanged_but_failed_is_skipped(self, db_session: AsyncSession) -> None:
        # The audit extracts PENDING snapshots only; a FAILED one waits for
        # `particles extract` and costs this run nothing.
        await self._deposit(db_session, "file:///m/a.md", "a" * 500, status=ExtractionStatus.FAILED)
        plan = await plan_extraction(db_session, [("file:///m/a.md", "a" * 500)])
        assert plan.already_captured == 1

    async def test_changed_file_is_read_whole(self, db_session: AsyncSession) -> None:
        await self._deposit(
            db_session, "file:///m/a.md", "a" * 500, status=ExtractionStatus.COMPLETE
        )
        plan = await plan_extraction(db_session, [("file:///m/a.md", "b" * 700)])
        assert plan.char_counts == [700]

    async def test_grown_append_only_source_is_read_as_its_tail(
        self, db_session: AsyncSession
    ) -> None:
        uri = "claude-code://session/s1"
        await self._deposit(
            db_session,
            uri,
            "turn one\n" * 50,
            mutability=Mutability.APPEND_ONLY,
            status=ExtractionStatus.COMPLETE,
        )
        grown = "turn one\n" * 50 + "turn two\n" * 10
        plan = await plan_extraction(db_session, [(uri, grown)])
        assert plan.char_counts == [len("turn two\n" * 10)]


# ---------------------------------------------------------------------------
# Bucket assembly (census grouping + exemplar ranking)
# ---------------------------------------------------------------------------


class TestBuildBuckets:
    def test_counts_are_complete_and_exemplars_capped(self) -> None:
        cards = [_card(CardKind.STALE, f"p{i}", leverage=i / 10) for i in range(5)]
        buckets = build_buckets(cards, exemplars_per_class=3)
        assert len(buckets) == 1
        assert buckets[0].count == 5  # full census count, not the exemplar cap
        assert len(buckets[0].exemplars) == 3

    def test_exemplars_ranked_by_leverage(self) -> None:
        cards = [
            _card(CardKind.CONTRADICTION, "a", leverage=0.1),
            _card(CardKind.CONTRADICTION, "b", leverage=0.9),
            _card(CardKind.CONTRADICTION, "c", leverage=0.5),
        ]
        buckets = build_buckets(cards, exemplars_per_class=2)
        assert [c.particle_ids[0] for c in buckets[0].exemplars] == ["b", "c"]

    def test_headline_kinds_come_first(self) -> None:
        cards = [
            _card(CardKind.UNCITED_URL, url="https://x.example"),
            _card(CardKind.CONTRADICTION, "a"),
        ]
        kinds = [b.kind for b in build_buckets(cards, exemplars_per_class=3)]
        assert kinds.index(CardKind.CONTRADICTION) < kinds.index(CardKind.UNCITED_URL)


# ---------------------------------------------------------------------------
# The RECENCY_DECAY shared-seam extension
# ---------------------------------------------------------------------------


class TestRecencyDecayCard:
    @pytest.mark.asyncio
    async def test_recency_decay_finding_becomes_card(self, db_session: AsyncSession) -> None:
        report = LintReport(
            findings=[
                LintFinding(
                    particle_id="p-old",
                    finding_type="RECENCY_DECAY",
                    severity="INFO",
                    detail="aged past the decay floor",
                )
            ]
        )
        with patch(
            "particles.operations.curation.collect.run_lint",
            AsyncMock(return_value=report),
        ):
            cards = await collect_cards(db_session, semantic=False)
        recency = [c for c in cards if c.kind is CardKind.RECENCY_DECAY]
        assert len(recency) == 1
        assert recency[0].particle_ids == ["p-old"]
        assert recency[0].suggested_gestures == ["affirm", "supersede", "snooze"]

    @pytest.mark.asyncio
    async def test_duplicate_mode_override_decouples_judge_from_semantic(
        self, db_session: AsyncSession
    ) -> None:
        suggest = AsyncMock(return_value=SuggestReport(mode=SuggestMode.REPORT, clusters=[]))
        with (
            patch(
                "particles.operations.curation.collect.run_lint",
                AsyncMock(return_value=LintReport()),
            ),
            patch("particles.operations.curation.collect.suggest_co_evidential", suggest),
        ):
            await collect_cards(db_session, semantic=True, duplicate_mode=SuggestMode.REPORT)
            assert suggest.call_args.kwargs["mode"] is SuggestMode.REPORT
            # Default (None) keeps the coupling: semantic ⇒ LLM_JUDGE.
            await collect_cards(db_session, semantic=True)
            assert suggest.call_args.kwargs["mode"] is SuggestMode.LLM_JUDGE


# ---------------------------------------------------------------------------
# run_memory_audit — extract scoping, degradation flags, verdict census
# ---------------------------------------------------------------------------


class TestRunMemoryAudit:
    @pytest.mark.asyncio
    async def test_extracts_only_pending_snapshots_of_harvested_entries(
        self, db_session: AsyncSession
    ) -> None:
        from particles.corpus.store import update_extraction_status
        from particles.operations.deposit import deposit_text_versioned

        e1, s1, _ = await deposit_text_versioned(
            db_session,
            text="pending entry",
            uri_r="file:///mem/a.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
        )
        e2, s2, _ = await deposit_text_versioned(
            db_session,
            text="complete entry",
            uri_r="file:///mem/b.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
        )
        await update_extraction_status(db_session, s2, ExtractionStatus.COMPLETE)
        # A third entry exists but was NOT harvested by this audit run.
        e3, _s3, _ = await deposit_text_versioned(
            db_session,
            text="unrelated entry",
            uri_r="file:///other.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
        )
        await db_session.commit()

        extract = AsyncMock(return_value=[])
        with patch("particles.operations.extract.extract_snapshot", extract):
            report = await run_memory_audit(
                db_session,
                files_audited=2,
                harvested_entry_ids=[e1, e2],
                semantic=False,
            )
        assert extract.call_count == 1
        assert extract.call_args.args[1:3] == (e1, s1)
        assert report.extracted_snapshots == 1
        assert report.extraction_failures == 0
        assert e3 not in {c.args[1] for c in extract.call_args_list}

    @pytest.mark.asyncio
    async def test_extraction_failure_is_counted_not_fatal(self, db_session: AsyncSession) -> None:
        from particles.operations.deposit import deposit_text_versioned

        e1, _s1, _ = await deposit_text_versioned(
            db_session,
            text="will fail",
            uri_r="file:///mem/fail.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
        )
        await db_session.commit()
        with patch(
            "particles.operations.extract.extract_snapshot",
            AsyncMock(side_effect=RuntimeError("boom")),
        ):
            report = await run_memory_audit(db_session, harvested_entry_ids=[e1], semantic=False)
        assert report.extraction_failures == 1
        assert report.extracted_snapshots == 0

    @pytest.mark.asyncio
    async def test_account_level_failure_stops_extraction(self, db_session: AsyncSession) -> None:
        """no doomed call per remaining snapshot, and the run is incomplete."""
        from particles.llm.errors import AccountLevelLLMError
        from particles.operations.deposit import deposit_text_versioned

        entry_ids = []
        for name in ("a", "b", "c", "d"):
            entry_id, _s, _ = await deposit_text_versioned(
                db_session,
                text=f"memory {name}",
                uri_r=f"file:///mem/{name}.md",
                source_type="LOCAL_MARKDOWN",
                mutability=Mutability.MUTABLE,
            )
            entry_ids.append(entry_id)
        await db_session.commit()
        no_credit = AccountLevelLLMError(RuntimeError("Your credit balance is too low"))
        extract = AsyncMock(side_effect=[["p1"], no_credit, ["p3"], ["p4"]])
        with patch("particles.operations.extract.extract_snapshot", extract):
            report = await run_memory_audit(
                db_session, harvested_entry_ids=entry_ids, semantic=False
            )

        assert extract.call_count == 2
        assert report.extracted_snapshots == 1
        assert report.extraction_failures == 0
        assert report.extraction_untried == 3
        assert report.extraction_stopped_reason == "credit balance too low"
        assert report.complete is False
        rendered = render_audit_report(report)
        assert "INCOMPLETE: extraction stopped, 3 files untried" in rendered
        assert "credit balance too low" in rendered
        assert "particles extract --all-pending" in rendered

    @pytest.mark.asyncio
    async def test_progress_events_emitted_per_snapshot_and_census(
        self, db_session: AsyncSession
    ) -> None:
        from particles.operations.audit import AuditProgress
        from particles.operations.deposit import deposit_text_versioned

        e1, _s1, _ = await deposit_text_versioned(
            db_session,
            text="first memory",
            uri_r="file:///mem/alpha.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
        )
        e2, _s2, _ = await deposit_text_versioned(
            db_session,
            text="second memory",
            uri_r="file:///mem/beta.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
        )
        await db_session.commit()

        events: list[AuditProgress] = []
        with patch(
            "particles.operations.extract.extract_snapshot",
            AsyncMock(return_value=["p1", "p2"]),
        ):
            await run_memory_audit(
                db_session,
                harvested_entry_ids=[e1, e2],
                semantic=False,
                on_progress=events.append,
            )

        extract_events = [e for e in events if e.phase == "extract"]
        assert [(e.done, e.total) for e in extract_events] == [(1, 2), (2, 2)]
        assert [e.label for e in extract_events] == ["alpha.md", "beta.md"]
        assert all(e.particles == 2 and not e.failed for e in extract_events)
        census_events = [e for e in events if e.phase == "census"]
        assert len(census_events) == 1
        assert census_events[0].label == "structural checks + duplicate scan"
        # Census event precedes nothing else emitted after extraction.
        assert events.index(census_events[0]) == len(events) - 1

    @pytest.mark.asyncio
    async def test_progress_failure_event(self, db_session: AsyncSession) -> None:
        from particles.operations.audit import AuditProgress
        from particles.operations.deposit import deposit_text_versioned

        e1, _s1, _ = await deposit_text_versioned(
            db_session,
            text="will fail",
            uri_r="file:///mem/broken.md",
            source_type="LOCAL_MARKDOWN",
            mutability=Mutability.MUTABLE,
        )
        await db_session.commit()

        events: list[AuditProgress] = []
        with patch(
            "particles.operations.extract.extract_snapshot",
            AsyncMock(side_effect=RuntimeError("boom")),
        ):
            report = await run_memory_audit(
                db_session,
                harvested_entry_ids=[e1],
                semantic=False,
                on_progress=events.append,
            )
        assert report.extraction_failures == 1
        failed = [e for e in events if e.phase == "extract"]
        assert len(failed) == 1
        assert failed[0].failed is True
        assert failed[0].label == "broken.md"
        assert failed[0].particles is None

    @pytest.mark.asyncio
    async def test_semantic_skip_reason_carried(self, db_session: AsyncSession) -> None:
        report = await run_memory_audit(
            db_session, semantic=False, semantic_skip_reason="no API key"
        )
        assert report.semantic_skipped is True
        assert report.semantic_skip_reason == "no API key"
        assert report.files_audited is None  # re-audit shape

    @pytest.mark.asyncio
    async def test_semantic_on_is_not_skipped(self, db_session: AsyncSession) -> None:
        with patch("particles.operations.audit.collect_cards", AsyncMock(return_value=[])):
            report = await run_memory_audit(db_session, semantic=True)
        assert report.semantic_skipped is False
        assert report.semantic_skip_reason is None

    @pytest.mark.asyncio
    async def test_judged_duplicate_verdict_census(self, db_session: AsyncSession) -> None:
        cards = [
            _group("a", "b", verdict=JudgeVerdictKind.PARAPHRASE),
            _group("c", "d", verdict=JudgeVerdictKind.DISTINCT),
            _group("e", "f"),  # judge returned nothing → unsure
        ]
        with patch(
            "particles.operations.audit.collect_cards", AsyncMock(return_value=cards)
        ) as collect:
            report = await run_memory_audit(db_session, semantic=True, judge=True)
        assert collect.call_args.kwargs["duplicate_mode"] is SuggestMode.LLM_JUDGE
        assert report.judged is True
        assert report.duplicate_verdicts == {"PARAPHRASE": 1, "DISTINCT": 1, "UNSURE": 1}

    @pytest.mark.asyncio
    async def test_number_variant_pairs_are_set_aside(self, db_session: AsyncSession) -> None:
        """an unjudged pair that differs only in a number is not a duplicate."""
        from types import SimpleNamespace

        contents = {
            "a": "Iteration 3 scored 0.81 on the eval.",
            "b": "Iteration 4 scored 0.79 on the eval.",
            "c": "The deploy uses port 8000.",
            "d": "The deployment uses port 8000.",
            "e": "Run 5 passed.",
            "f": "Run 6 passed.",
        }
        cards = [
            _group("a", "b"),
            _group("c", "d"),
            # A judged pair keeps the judge's verdict, number or not.
            _group("e", "f", verdict=JudgeVerdictKind.DISTINCT),
        ]
        by_id = {pid: SimpleNamespace(content=text) for pid, text in contents.items()}
        with (
            patch("particles.operations.audit.collect_cards", AsyncMock(return_value=cards)),
            patch("particles.operations.audit.get_particles_by_ids", AsyncMock(return_value=by_id)),
        ):
            report = await run_memory_audit(db_session, semantic=False)
        assert report.duplicate_number_variants == 1
        assert report.count(CardKind.DUPLICATE_GROUP) == 2
        assert report.duplicate_candidate_pairs_total == 2
        assert "1 candidate pair set aside as not duplicates" in render_audit_report(report)

    @pytest.mark.asyncio
    async def test_the_withheld_count_is_recorded_and_rendered(
        self, db_session: AsyncSession
    ) -> None:
        """the pairs the identifier rung withheld are disclosed."""

        async def collect(*_: object, withheld: dict[str, int | None], **__: object) -> list:
            withheld["identifier_cross@1"] = 12
            return []

        with patch("particles.operations.audit.collect_cards", collect):
            report = await run_memory_audit(db_session, semantic=False)
        assert report.duplicate_withheld == {"identifier_cross@1": 12}
        assert (
            "12 candidate pairs withheld across the store: each claim names an identifier "
            "the other lacks (identifier_cross@1)"
        ) in render_audit_report(report)

    @pytest.mark.asyncio
    async def test_default_duplicates_stay_report_mode(self, db_session: AsyncSession) -> None:
        with patch(
            "particles.operations.audit.collect_cards", AsyncMock(return_value=[])
        ) as collect:
            report = await run_memory_audit(db_session, semantic=True, judge=False)
        assert collect.call_args.kwargs["duplicate_mode"] is SuggestMode.REPORT
        assert report.judged is False

    @pytest.mark.asyncio
    async def test_census_is_uncapped(self, db_session: AsyncSession) -> None:
        # Far more cards than curation.session_size (7) — the census keeps them all.
        cards = [_card(CardKind.STALE, f"p{i}") for i in range(30)]
        with patch("particles.operations.audit.collect_cards", AsyncMock(return_value=cards)):
            report = await run_memory_audit(db_session, semantic=False)
        assert report.count(CardKind.STALE) == 30


# ---------------------------------------------------------------------------
# Contradiction-probe bounding: cap, scope, per-pair
# progress, and the report census the §6 disclosures render from.
# ---------------------------------------------------------------------------

# Two orthogonal high-similarity embedding clusters (MiniLM is 384-dim; the
# 0.6 gate sits between ~1.0 within a cluster and 0.0 across them).
_EMB_ONE_A = [0.6, 0.8] + [0.0] * 382
_EMB_ONE_B = [0.61, 0.79] + [0.0] * 382
_EMB_TWO_A = [0.0, 0.0, 0.6, 0.8] + [0.0] * 380
_EMB_TWO_B = [0.0, 0.0, 0.61, 0.79] + [0.0] * 380


def _claim(content: str, entry_id: str) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test-agent",
        provenance=[ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id)],
    )


class TestContradictionProbeBounding:
    @pytest.mark.asyncio
    async def test_probe_census_and_per_pair_progress(self, db_session: AsyncSession) -> None:
        """A store-scope audit reports the probe census and streams probe events."""
        from particles.operations.audit import AuditProgress
        from particles.store.particle_store import insert_particle

        p_a = _claim("The API listens on port 8000.", "ce-a")
        p_b = _claim("The API listens on port 9000.", "ce-b")
        await insert_particle(db_session, p_a, embedding=_EMB_ONE_A)
        await insert_particle(db_session, p_b, embedding=_EMB_ONE_B)
        await db_session.commit()

        from particles.operations.lint.contradictions import ProbeVerdict

        events: list[AuditProgress] = []
        with (
            patch(
                "particles.operations.lint.contradictions._llm_check_contradiction",
                return_value="YES: different ports",
            ),
            patch(
                "particles.operations.lint.contradictions._llm_verify_contradiction",
                return_value=ProbeVerdict(usable=True, contradicts=True, description="ports"),
            ),
        ):
            report = await run_memory_audit(db_session, semantic=True, on_progress=events.append)

        assert report.contradiction_probe_scope == "store"
        assert report.contradiction_candidate_pairs == 1
        assert report.contradiction_probes_run == 1
        assert report.count(CardKind.CONTRADICTION) == 1
        # the flag was read a second time and confirmed.
        assert report.contradiction_verified is True
        assert (report.contradiction_flagged, report.contradiction_confirmed) == (1, 1)
        assert report.contradiction_same_source == 0
        probe_events = [e for e in events if e.phase == "probe"]
        assert [(e.label, e.done, e.total) for e in probe_events] == [
            ("contradiction probe", 1, 1),
            ("second reading of flagged pairs", 1, 1),
        ]

    @pytest.mark.asyncio
    async def test_unconfirmed_flag_is_not_counted(self, db_session: AsyncSession) -> None:
        """a flag the second reading rejects never reaches the headline."""
        from particles.operations.lint.contradictions import ProbeVerdict
        from particles.store.particle_store import insert_particle

        await insert_particle(db_session, _claim("Port 8000.", "ce-a"), embedding=_EMB_ONE_A)
        await insert_particle(db_session, _claim("Port 9000.", "ce-b"), embedding=_EMB_ONE_B)
        await db_session.commit()

        with (
            patch(
                "particles.operations.lint.contradictions._llm_check_contradiction",
                return_value="YES: different ports",
            ),
            patch(
                "particles.operations.lint.contradictions._llm_verify_contradiction",
                return_value=ProbeVerdict(usable=True, contradicts=False),
            ),
        ):
            report = await run_memory_audit(db_session, semantic=True)

        assert report.count(CardKind.CONTRADICTION) == 0
        assert (report.contradiction_flagged, report.contradiction_confirmed) == (1, 0)

    @pytest.mark.asyncio
    async def test_cap_binds_and_census_discloses(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``audit.max_contradiction_probes`` bounds the LLM spend; the census shows it."""
        from particles.config import get_config
        from particles.store.particle_store import insert_particle

        # Mutate the cached singleton (reset_config() would dispose the
        # db_session engine); the autouse reset restores it for the next test.
        monkeypatch.setattr(get_config().audit, "max_contradiction_probes", 1)

        # Three mutually-similar particles → three candidate pairs.
        for i, emb in enumerate((_EMB_ONE_A, _EMB_ONE_B, _EMB_ONE_A)):
            await insert_particle(db_session, _claim(f"Claim {i}.", f"ce-{i}"), embedding=emb)
        await db_session.commit()

        with patch(
            "particles.operations.lint.contradictions._llm_check_contradiction",
            return_value=None,
        ) as probe:
            report = await run_memory_audit(db_session, semantic=True)

        assert probe.call_count == 1
        assert report.contradiction_candidate_pairs == 3
        assert report.contradiction_probes_run == 1

    @pytest.mark.asyncio
    async def test_harvested_scope_limits_pairs_to_harvest(self, db_session: AsyncSession) -> None:
        """``contradiction_scope="harvested"`` drops pairs with no harvested side."""
        from particles.store.particle_store import insert_particle

        harvested = _claim("Harvested claim.", "ce-harvest")
        partner = _claim("Pre-existing near-duplicate.", "ce-old-1")
        old_a = _claim("Old claim Y.", "ce-old-2")
        old_b = _claim("Old claim not Y.", "ce-old-3")
        await insert_particle(db_session, harvested, embedding=_EMB_ONE_A)
        await insert_particle(db_session, partner, embedding=_EMB_ONE_B)
        await insert_particle(db_session, old_a, embedding=_EMB_TWO_A)
        await insert_particle(db_session, old_b, embedding=_EMB_TWO_B)
        await db_session.commit()

        with patch(
            "particles.operations.lint.contradictions._llm_check_contradiction",
            return_value=None,
        ) as probe:
            report = await run_memory_audit(
                db_session,
                semantic=True,
                harvested_entry_ids=["ce-harvest"],
                contradiction_scope="harvested",
            )

        # Only the (harvested, partner) pair qualifies; the old-store pair is
        # out of scope even though it clears the similarity gate.
        assert probe.call_count == 1
        assert report.contradiction_probe_scope == "harvested"
        assert report.contradiction_candidate_pairs == 1
        assert report.contradiction_probes_run == 1

    @pytest.mark.asyncio
    async def test_store_pollution_cannot_starve_intra_harvest_pairs(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """regression: the owner-dogfood 3-vs-0 asymmetry cannot recur.

        A harvested contradiction pair plus a store particle that is MORE
        similar to a harvested belief than the harvested beliefs are to each
        other. Under the old pure-similarity order a cap of 1 went to the
        coincidental mixed pair, so identical memory files reported 0
        contradictions on a populated store but found them on an empty one.
        With the two-tier order the intra-harvest pair wins the budget, so the
        intra-harvest findings are the same regardless of store population
        (given cap ≥ intra-harvest pair count). The unpolluted-store baseline is
        ``test_harvested_scope_limits_pairs_to_harvest`` above.
        """
        from particles.config import get_config
        from particles.store.particle_store import insert_particle

        monkeypatch.setattr(get_config().audit, "max_contradiction_probes", 1)

        # Intra-harvest pair at cosine ~0.99; the store particle sits at
        # ~0.99995 to h1 (and ~0.99 to h2) — the mixed pairs out-similar the
        # intra pair, exactly the starvation shape from the dogfood run.
        h1 = _claim("Memory says the port is 8000.", "ce-harvest")
        h2 = _claim("Memory says the port is 9000.", "ce-harvest")
        s1 = _claim("Unrelated store claim.", "ce-old")
        await insert_particle(db_session, h1, embedding=[1.0, 0.0] + [0.0] * 382)
        await insert_particle(db_session, h2, embedding=[0.99, 0.141] + [0.0] * 382)
        await insert_particle(db_session, s1, embedding=[0.9999, 0.0141] + [0.0] * 382)
        await db_session.commit()

        probed: list[tuple[str, str]] = []

        async def _judge(content_a: str, content_b: str) -> str | None:
            probed.append((content_a, content_b))
            return "YES: different ports"

        from particles.operations.lint.contradictions import ProbeVerdict

        with (
            patch(
                "particles.operations.lint.contradictions._llm_check_contradiction",
                side_effect=_judge,
            ),
            # the flag is read a second time before it counts. Mock it,
            # so the test never reaches a live model when a key is set.
            patch(
                "particles.operations.lint.contradictions._llm_verify_contradiction",
                return_value=ProbeVerdict(usable=True, contradicts=True, description="ports"),
            ),
        ):
            report = await run_memory_audit(
                db_session,
                semantic=True,
                harvested_entry_ids=["ce-harvest"],
                contradiction_scope="harvested",
            )

        # The single unit of budget went to the intra-harvest pair.
        assert probed == [("Memory says the port is 8000.", "Memory says the port is 9000.")]
        assert report.count(CardKind.CONTRADICTION) == 1
        assert report.contradiction_candidate_pairs == 3
        assert report.contradiction_intra_scope_pairs == 1
        assert report.contradiction_probes_run == 1
        # The capped disclosure names the tier split (§6 honesty stance).
        text = render_audit_report(report)
        assert "probed 1 of 3 candidate pairs" in text
        assert "1 intra-harvest, 2 cross-store" in text

    @pytest.mark.asyncio
    async def test_probe_census_zero_when_semantic_off(self, db_session: AsyncSession) -> None:
        report = await run_memory_audit(db_session, semantic=False)
        assert report.contradiction_probe_scope is None
        assert report.contradiction_candidate_pairs == 0
        assert report.contradiction_probes_run == 0


# ---------------------------------------------------------------------------
# Duplicate-scan harvest scoping: the headline / exemplars are
# partitioned to the harvest, the store-wide total is disclosed in a tail line.
# ---------------------------------------------------------------------------


def _subject_claim(content: str, entry_id: str, subject_id: str) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test-agent",
        subject_ids=[subject_id],
        provenance=[ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id)],
    )


class TestDuplicateScanScoping:
    async def _seed_two_pairs(self, session: AsyncSession) -> None:
        """One duplicate pair touching a harvested entry, one purely store-side.

        The store-side pair is the *planted out-of-scope duplicate*: it clears
        the similarity gate but neither side traces to the harvest, so a
        harvest-scoped headline must exclude it while the store-wide total counts
        it.
        """
        from particles.core.schema import Subject
        from particles.store.particle_store import insert_particle
        from particles.store.subject_store import insert_subject

        s1 = Subject(canonical_name="Harvested topic", asserted_by="test")
        s2 = Subject(canonical_name="Store-only topic", asserted_by="test")
        await insert_subject(session, s1)
        await insert_subject(session, s2)

        # S1: a harvested particle + a near-duplicate → in-scope pair.
        await insert_particle(
            session, _subject_claim("Harvested claim.", "ce-harvest", s1.id), embedding=_EMB_ONE_A
        )
        await insert_particle(
            session,
            _subject_claim("Harvested near-duplicate.", "ce-old-1", s1.id),
            embedding=_EMB_ONE_B,
        )
        # S2: two pre-existing particles → out-of-scope pair (planted pollution).
        await insert_particle(
            session, _subject_claim("Old claim.", "ce-old-2", s2.id), embedding=_EMB_TWO_A
        )
        await insert_particle(
            session, _subject_claim("Old near-duplicate.", "ce-old-3", s2.id), embedding=_EMB_TWO_B
        )
        await session.commit()

    @pytest.mark.asyncio
    async def test_harvested_scope_partitions_headline_and_discloses_total(
        self, db_session: AsyncSession
    ) -> None:
        await self._seed_two_pairs(db_session)

        report = await run_memory_audit(
            db_session,
            semantic=False,
            harvested_entry_ids=["ce-harvest"],
            contradiction_scope="harvested",
        )

        # Headline counts only the harvest-touching pair; the store-wide total M
        # is retained for the tail disclosure.
        assert report.duplicate_scope == "harvested"
        assert report.count(CardKind.DUPLICATE_GROUP) == 1
        assert report.duplicate_candidate_pairs_total == 2

        text = render_audit_report(report)
        assert "1 group of likely duplicates over" in text
        assert (
            "duplicate scan is store-wide; 2 candidate groups total, 1 involve this harvest"
        ) in text

    @pytest.mark.asyncio
    async def test_store_scope_keeps_all_pairs_and_omits_tail(
        self, db_session: AsyncSession
    ) -> None:
        await self._seed_two_pairs(db_session)

        report = await run_memory_audit(
            db_session,
            semantic=False,
            harvested_entry_ids=["ce-harvest"],
            contradiction_scope="store",
        )

        # A re-audit / --scope store leaves the duplicate scan store-wide: both
        # pairs count and no tail line is printed.
        assert report.duplicate_scope == "store"
        assert report.count(CardKind.DUPLICATE_GROUP) == 2
        assert report.duplicate_candidate_pairs_total == 2
        assert "duplicate scan is store-wide;" not in render_audit_report(report)


# ---------------------------------------------------------------------------
# Renderer (§5/§6 — the approved copy)
# ---------------------------------------------------------------------------


def _report(**kwargs: object) -> AuditReport:
    defaults: dict[str, object] = {
        "store": "default",
        "files_audited": 23,
        "beliefs": 212,
        "subjects": 58,
    }
    defaults.update(kwargs)
    return AuditReport(**defaults)  # type: ignore[arg-type]


class TestRenderer:
    def test_header_matches_approved_copy(self) -> None:
        text = render_audit_report(_report())
        assert "Audited 23 memory files → 212 beliefs about 58 subjects." in text

    def test_headline_classes_always_shown_with_hedged_labels(self) -> None:
        text = render_audit_report(_report())
        # Zero counts still render — an audit never hides a class (§5).
        assert "0 potential contradictions" in text
        assert "0 groups of likely duplicates" in text
        assert "0 probably-stale facts" in text
        assert "(0 across files, 0 contested at extract time)" in text
        assert "(unjudged similarity candidates; --judge to verify)" in text
        assert "(0 aged past their source's decay horizon, 0 expired)" in text

    def test_headline_counts_compose_the_kinds(self) -> None:
        buckets = [
            AuditBucket(kind=CardKind.CONTRADICTION, count=2),
            AuditBucket(kind=CardKind.INCONSISTENCY, count=2),
            AuditBucket(kind=CardKind.DUPLICATE_PAIR, count=11),
            AuditBucket(kind=CardKind.STALE, count=2),
            AuditBucket(kind=CardKind.RECENCY_DECAY, count=3),
            AuditBucket(kind=CardKind.CONFIDENCE_DECAY, count=2),
        ]
        text = render_audit_report(_report(buckets=buckets))
        assert "4 potential contradictions" in text
        assert "(2 across files, 2 contested at extract time)" in text
        assert "11 groups of likely duplicates" in text
        assert "7 probably-stale facts" in text
        assert "(5 aged past their source's decay horizon, 2 expired)" in text

    def test_census_records_count_once_across_files(self) -> None:
        """an open census record is one cross-source disagreement."""
        buckets = [
            AuditBucket(kind=CardKind.CONTRADICTION, count=1),
            # one card per open record, 1 census + 2 extract-time.
            AuditBucket(kind=CardKind.INCONSISTENCY, count=3),
        ]
        report = _report(
            buckets=buckets,
            contradiction_disagreements=1,
            contradiction_grouped_pairs=1,
            disclosure_open_records=1,
            contested_census_claims=2,
        )
        text = render_audit_report(report)
        # 1 probe disagreement + 1 census record across files; 2 records from
        # extraction. The census record's claims are never counted one by one.
        assert "4 potential contradictions" in text
        assert "(2 across files, 2 contested at extract time)" in text

    def test_a_record_counts_once_however_many_claims_are_active(self) -> None:
        """an extract-time record with both sides ACTIVE is one, not two."""
        cards = [_card(CardKind.INCONSISTENCY, "a", "b")]
        text = render_audit_report(_report(buckets=build_buckets(cards, 3)))
        assert "1 potential contradiction " in text
        assert "(0 across files, 1 contested at extract time)" in text

    def test_disclosure_line_says_what_the_agent_is_shown(self) -> None:
        text = render_audit_report(_report(disclosure_open_records=1, disclosure_not_yet=2))
        assert (
            "  agent disclosure: 1 of 3 confirmed cross-source disagreements are an open "
            "inconsistency the session digest flags; 2 not yet (the nightly consolidation "
            "opens them)"
        ) in text
        assert "agent disclosure" not in render_audit_report(_report())

    def test_secondary_lines_only_when_nonzero(self) -> None:
        assert "Also:" not in render_audit_report(_report())
        buckets = [
            AuditBucket(kind=CardKind.UNCITED_URL, count=3),
            AuditBucket(kind=CardKind.NO_SUBJECT, count=6),
        ]
        text = render_audit_report(_report(buckets=buckets))
        assert "Also: 3 cited sources never captured · 6 beliefs have no resolvable subject" in text
        assert "particles deposit <url>" in text
        assert "recoverable by" not in text

    def test_the_recoverable_clause_counts_claims_carrying_a_suggestion(self) -> None:
        """each claim once, whichever card holds it and however many names."""
        from particles.operations.audit import count_suggested
        from particles.operations.curation.cards import SuggestedSubject

        name = SuggestedSubject(name="a.py", token_class="filename", project="k")
        source = _card(CardKind.SUBJECTLESS_SOURCE, "p1", "p2", "p3")
        source.suggested_subjects = {"p1": [name, name], "p2": [name], "p3": []}
        lone = _card(CardKind.NO_SUBJECT, "p4")
        lone.suggested_subjects = {"p4": [name]}
        assert count_suggested([source, lone, _card(CardKind.NO_SUBJECT, "p5")]) == 3

        buckets = [
            AuditBucket(kind=CardKind.NO_SUBJECT, count=2),
            AuditBucket(kind=CardKind.SUBJECTLESS_SOURCE, count=3),
        ]
        text = render_audit_report(_report(buckets=buckets, subjects_suggested=3))
        assert (
            "5 beliefs have no resolvable subject "
            "(3 recoverable by `particles subjects relink-gated`)"
        ) in text

    def test_the_session_bound_clause_keeps_them_in_the_count(self) -> None:
        """a claim no card asks about is still counted as subjectless."""
        buckets = [AuditBucket(kind=CardKind.SUBJECTLESS_SOURCE, count=3)]
        text = render_audit_report(
            _report(buckets=buckets, subjects_suggested=1, subjects_session_bound=4)
        )
        assert (
            "7 beliefs have no resolvable subject "
            "(1 recoverable by `particles subjects relink-gated`; "
            "4 report only their session's moment and are not asked for a subject)"
        ) in text
        text = render_audit_report(_report(subjects_session_bound=2))
        assert (
            "2 beliefs have no resolvable subject (2 report only their session's moment"
        ) in text

    def test_exemplars_carry_claim_text_partner_and_next_verb(self) -> None:
        card = _card(
            CardKind.CONTRADICTION,
            "aaaaaaaa-1111",
            "bbbbbbbb-2222",
            diagnostic="claims disagree about Jenkins",
        )
        card.particles = [
            _brief("aaaaaaaa-1111", "Staging runs on Jenkins."),
            _brief("bbbbbbbb-2222", "Jenkins no longer runs staging."),
        ]
        buckets = [AuditBucket(kind=CardKind.CONTRADICTION, count=1, exemplars=[card])]
        text = render_audit_report(_report(buckets=buckets))
        assert '"Staging runs on Jenkins."  [aaaaaaaa…]' in text
        assert '↔ "Jenkins no longer runs staging."  [bbbbbbbb…]' in text
        assert "claims disagree about Jenkins" in text
        assert (
            "next: particles curate --kind inconsistency · particles curate --kind contradiction"
        ) in text

    def test_every_headline_class_has_its_next_verb(self) -> None:
        buckets = [
            AuditBucket(
                kind=CardKind.DUPLICATE_PAIR,
                count=1,
                exemplars=[_card(CardKind.DUPLICATE_PAIR, "a", "b")],
            ),
            AuditBucket(kind=CardKind.STALE, count=1, exemplars=[_card(CardKind.STALE, "c")]),
        ]
        text = render_audit_report(_report(buckets=buckets))
        assert (
            "next: particles links suggest --judge · particles curate --kind duplicate_group"
            in text
        )
        assert "next: particles curate --kind stale" in text

    def test_judged_relabels_verified_duplicates(self) -> None:
        buckets = [AuditBucket(kind=CardKind.DUPLICATE_PAIR, count=3)]
        text = render_audit_report(
            _report(
                buckets=buckets,
                judged=True,
                duplicate_verdicts={"PARAPHRASE": 1, "DISTINCT": 1, "UNSURE": 1},
            )
        )
        assert "3 groups of possible duplicates" in text
        assert "(LLM-judged pairs: 1 paraphrase, 1 distinct, 1 unsure)" in text
        assert "unjudged similarity candidates" not in text

    def test_skip_line_mirrors_semantic_skipped(self) -> None:
        text = render_audit_report(
            _report(semantic_skipped=True, semantic_skip_reason="no API key")
        )
        assert "contradiction check skipped: no API key" in text

    def test_no_skip_line_when_semantic_ran(self) -> None:
        assert "skipped" not in render_audit_report(_report())

    def test_uncalibrated_confidence_footnote(self) -> None:
        text = render_audit_report(_report())
        assert (
            "confidence on this content is self-reported and capped, "
            "not benchmark-calibrated" in text
        )
        # No beliefs → nothing to disclose confidence about.
        assert "self-reported" not in render_audit_report(_report(beliefs=0))

    def test_footer_hands_off_to_curate(self) -> None:
        assert "Run 'particles curate' to work these down a few at a time." in render_audit_report(
            _report()
        )

    def test_projection_closing_line(self) -> None:
        assert "MEMORY.md" not in render_audit_report(_report())
        text = render_audit_report(_report(projection_rendered=True))
        assert "MEMORY.md was re-projected from the audited store" in text

    def test_reaudit_header_names_the_store(self) -> None:
        text = render_audit_report(_report(files_audited=None, store="memory"))
        assert "Re-audited store 'memory' → 212 beliefs about 58 subjects." in text

    def test_transcripts_counted_in_header(self) -> None:
        text = render_audit_report(_report(transcripts_audited=5))
        assert "Audited 23 memory files + 5 transcripts →" in text


class TestProbeFailureDisclosure:
    """§6 honesty: per-probe failures are counted and disclosed (v1.67.2)."""

    def test_renderer_discloses_probe_failures(self) -> None:
        text = render_audit_report(_report(semantic_probe_failures=3))
        assert (
            "3 semantic probes failed or were declined by the model and were "
            "skipped — contradiction and duplicate counts may read low"
        ) in text

    def test_renderer_singular_probe(self) -> None:
        text = render_audit_report(_report(semantic_probe_failures=1))
        assert "1 semantic probe failed" in text

    def test_zero_failures_render_nothing(self) -> None:
        assert "semantic probe" not in render_audit_report(_report())

    @pytest.mark.asyncio
    async def test_run_memory_audit_counts_probe_failures(self, db_session: AsyncSession) -> None:
        from particles.operations import _llm

        async def _failing_collect(*args: object, **kwargs: object) -> list[object]:
            # Simulate two contradiction probes failing inside the finder scan
            # (each failed _llm_call increments the process counter).
            _llm._failure_count += 2
            return []

        with patch("particles.operations.audit.collect_cards", _failing_collect):
            report = await run_memory_audit(db_session, semantic=False)
        assert report.semantic_probe_failures == 2


class TestProbeBoundingDisclosure:
    """§6 honesty for the bounded probe: a scoped or
    capped probe is disclosed as a lower bound, never a silent partial census."""

    def test_capped_probe_discloses_probed_x_of_y(self) -> None:
        text = render_audit_report(
            _report(
                contradiction_probe_scope="store",
                contradiction_candidate_pairs=400,
                contradiction_probes_run=50,
            )
        )
        assert "probed 50 of 400 candidate pairs" in text
        assert "audit.max_contradiction_probes" in text

    def test_harvested_scope_discloses_and_names_the_opt_out(self) -> None:
        text = render_audit_report(
            _report(
                contradiction_probe_scope="harvested",
                contradiction_candidate_pairs=3,
                contradiction_probes_run=3,
            )
        )
        assert "contradiction probe scoped to this harvest's beliefs" in text
        assert "intra-harvest pairs probed first" in text
        assert "--scope store" in text

    def test_capped_harvested_probe_discloses_tier_split(self) -> None:
        """a capped harvested-scope probe names the tier split, so the
        operator can see whether the budget ever reached the cross-store tier."""
        text = render_audit_report(
            _report(
                contradiction_probe_scope="harvested",
                contradiction_candidate_pairs=400,
                contradiction_intra_scope_pairs=12,
                contradiction_probes_run=50,
            )
        )
        assert "probed 50 of 400 candidate pairs" in text
        assert "12 intra-harvest, 388 cross-store" in text

    def test_capped_store_probe_has_no_tier_split(self) -> None:
        """Store-wide runs have no harvested set, so no tier split is rendered."""
        text = render_audit_report(
            _report(
                contradiction_probe_scope="store",
                contradiction_candidate_pairs=400,
                contradiction_probes_run=50,
            )
        )
        assert "probed 50 of 400 candidate pairs" in text
        assert "intra-harvest" not in text

    def test_uncapped_store_probe_discloses_nothing(self) -> None:
        text = render_audit_report(
            _report(
                contradiction_probe_scope="store",
                contradiction_candidate_pairs=7,
                contradiction_probes_run=7,
            )
        )
        assert "probed" not in text
        assert "scoped to this harvest" not in text

    def test_skipped_semantic_suppresses_the_capped_line(self) -> None:
        # When the semantic pass was skipped (no key / breaker), the skip line
        # owns the disclosure; a "probed 0 of N" line would double-report.
        text = render_audit_report(
            _report(
                semantic_skipped=True,
                contradiction_probe_scope="store",
                contradiction_candidate_pairs=5,
                contradiction_probes_run=0,
            )
        )
        assert "contradiction check skipped" in text
        assert "candidate pairs" not in text


class TestContestedBasisSplit:
    """the class widens; the contradictions headline does not."""

    def test_bucket_counts_each_basis(self) -> None:
        cards = [
            _card(CardKind.CONTESTED, "a", bases=["inconsistency"]),
            _card(CardKind.CONTESTED, "b", bases=["stance", "divergence"]),
            _card(CardKind.CONTESTED, "c", bases=["divergence", "inconsistency"]),
        ]
        bucket = build_buckets(cards, 3)[0]
        assert bucket.count == 3
        # A card firing two bases counts under both — they need not sum to count.
        assert bucket.bases == {"inconsistency": 2, "stance": 1, "divergence": 2}

    def test_observer_only_contested_stays_out_of_the_contradictions_headline(self) -> None:
        """A lens disagreement is not the store contradicting itself."""
        cards = [
            _card(CardKind.CONTRADICTION, "x", "y"),
            _card(CardKind.INCONSISTENCY, "a", "z"),
            _card(CardKind.CONTESTED, "b", bases=["stance"]),
            _card(CardKind.CONTESTED, "c", bases=["divergence"]),
        ]
        text = render_audit_report(_report(buckets=build_buckets(cards, 3)))
        # 1 contradiction + 1 open record — not 1 + 3.
        assert "2 potential contradictions" in text
        assert "(1 across files, 1 contested at extract time)" in text
        assert "2 beliefs contested by observer signal (1 stance, 1 divergence)" in text

    def test_observer_line_absent_when_only_records_are_open(self) -> None:
        """The line the dogfood store never sees: no new noise where nothing fired."""
        cards = [_card(CardKind.INCONSISTENCY, "a", "b")]
        text = render_audit_report(_report(buckets=build_buckets(cards, 3)))
        assert "contested by observer signal" not in text
        assert "(0 across files, 1 contested at extract time)" in text

    def test_a_contested_belief_in_a_conflict_counts_in_each(self) -> None:
        """the conflict counts through its card, the lens spread as observer."""
        cards = [
            _card(CardKind.INCONSISTENCY, "a", "b"),
            _card(CardKind.CONTESTED, "a", bases=["divergence", "inconsistency"]),
        ]
        report = _report(buckets=build_buckets(cards, 3))
        assert report.contested_split() == (1, 1)
        assert "1 potential contradiction " in render_audit_report(report)


class TestIncompleteReport:
    """A skipped semantic phase is an incomplete audit, said once (2026-09-25)."""

    def _skipped(self, **kwargs: object) -> AuditReport:
        return _report(
            semantic_skipped=True,
            semantic_skip_reason="LLM unavailable (credit balance too low)",
            **kwargs,
        )

    def test_header_says_incomplete(self) -> None:
        text = render_audit_report(self._skipped(files_audited=None, store="default"))
        assert text.startswith(
            "Re-audited store 'default' (INCOMPLETE: contradiction check skipped, "
            "LLM unavailable) → 212 beliefs about 58 subjects."
        )

    def test_harvest_header_says_incomplete(self) -> None:
        text = render_audit_report(self._skipped())
        assert text.startswith("Audited 23 memory files (INCOMPLETE: ")

    def test_only_the_skip_line_when_the_phase_was_skipped(self) -> None:
        # The call that trips the breaker is also counted as a probe failure;
        # both lines together read as a contradiction.
        text = render_audit_report(
            self._skipped(semantic_probe_failures=1, contradiction_probe_scope="harvested")
        )
        assert text.count("contradiction check skipped:") == 1
        assert "contradiction check skipped: LLM unavailable (credit balance too low)" in text
        assert "semantic probe" not in text
        assert "scoped to this harvest" not in text

    def test_complete_run_has_no_incomplete_marker(self) -> None:
        report = _report()
        assert report.complete is True
        assert "INCOMPLETE" not in render_audit_report(report)

    def test_complete_is_serialized(self) -> None:
        import json

        payload = json.loads(self._skipped().model_dump_json())
        assert payload["complete"] is False
        assert payload["semantic_skip_reason"] == "LLM unavailable (credit balance too low)"

    def test_singular_failure_line_agrees_in_number(self) -> None:
        text = render_audit_report(_report(semantic_probe_failures=1))
        assert (
            "1 semantic probe failed or was declined by the model and was skipped — "
            "contradiction and duplicate counts may read low"
        ) in text

    @pytest.mark.asyncio
    async def test_trip_during_the_run_is_remembered_after_the_breaker_closes(
        self, db_session: AsyncSession
    ) -> None:
        """A long census can outlast the backoff; the skip must still be reported."""
        from particles.operations import _llm

        async def _trip_then_expire(*args: object, **kwargs: object) -> list[object]:
            _llm._trip(_CreditError())
            _llm._tripped_until = 0.0  # the backoff elapsed before the census ended
            return []

        with patch("particles.operations.audit.collect_cards", _trip_then_expire):
            report = await run_memory_audit(db_session, semantic=True)
        assert report.semantic_skipped is True
        assert report.complete is False
        assert report.semantic_skip_reason == "LLM unavailable (credit balance too low)"

    @pytest.mark.asyncio
    async def test_probe_loop_stops_once_the_breaker_opens(self, db_session: AsyncSession) -> None:
        from particles.operations import _llm
        from particles.store.particle_store import insert_particle

        for i, emb in enumerate((_EMB_ONE_A, _EMB_ONE_B, _EMB_ONE_A)):
            await insert_particle(db_session, _claim(f"Claim {i}.", f"ce-{i}"), embedding=emb)
        await db_session.commit()

        async def _first_probe_trips(content_a: str, content_b: str) -> None:
            _llm._trip(_CreditError())

        with patch(
            "particles.operations.lint.contradictions._llm_check_contradiction",
            side_effect=_first_probe_trips,
        ) as probe:
            report = await run_memory_audit(db_session, semantic=True)

        assert probe.call_count == 1  # not three instant no-ops
        assert report.contradiction_candidate_pairs == 3
        assert report.contradiction_probes_run == 1
        assert report.semantic_skipped is True


class _CreditError(Exception):
    status_code = 400

    def __init__(self) -> None:
        super().__init__("Your credit balance is too low to access the Anthropic API.")


# ---------------------------------------------------------------------------
# Per-file extraction disclosure (§6): the 2026-09-25 audit printed "Audited 96
# memory files → 1306 beliefs" while 5 files produced nothing and 12 were cut
# short. These run the real extract pipeline with the Anthropic client mocked.
# ---------------------------------------------------------------------------

_WHOLE = '[{"content": "The staging port is 8080.", "confidence_value": 0.9}]'
_CUT = (
    '[{"content": "The staging port is 8080.", "confidence_value": 0.9}, '
    '{"content": "The deploy key rot'
)


def _reply(text: str | None, stop_reason: str = "end_turn") -> object:
    from unittest.mock import MagicMock

    if text is None:  # an adaptive-thinking model spent the budget thinking
        block = MagicMock(spec=["type", "thinking"])
        block.type = "thinking"
    else:
        block = MagicMock(spec=["type", "text"])
        block.type = "text"
        block.text = text
    resp = MagicMock(spec=["content", "stop_reason"])
    resp.content = [block]
    resp.stop_reason = stop_reason
    return resp


class TestExtractionDisclosure:
    @pytest.fixture(autouse=True)
    def _encoder(self) -> object:
        from unittest.mock import MagicMock

        from particles import embeddings as ep

        model = MagicMock()
        model.encode = MagicMock(
            side_effect=lambda texts, **_: [[0.1, 0.2, 0.3, 0.4] for _ in texts]
        )
        original = ep._embedding_model
        ep.set_embedding_model(model)
        yield
        ep.set_embedding_model(original)

    async def _audit(
        self, db_session: AsyncSession, files: dict[str, str], *replies: object
    ) -> tuple[AuditReport, dict[str, str]]:
        from unittest.mock import MagicMock

        import anthropic

        from particles.llm import set_client
        from particles.operations.deposit import deposit_text_versioned

        snapshots: dict[str, str] = {}
        entry_ids: list[str] = []
        for name, text in files.items():
            entry_id, snapshot_id, _ = await deposit_text_versioned(
                db_session,
                text=text,
                uri_r=f"file:///mem/{name}",
                source_type="LOCAL_MARKDOWN",
                mutability=Mutability.MUTABLE,
            )
            entry_ids.append(entry_id)
            snapshots[name] = snapshot_id
        await db_session.commit()

        client = MagicMock(spec=anthropic.Anthropic)
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=list(replies))
        stream_via_create(client)
        set_client(client)
        try:
            # The census is not under test here: an empty finder set keeps the
            # scripted replies for extraction alone, with the semantic phase on.
            with patch("particles.operations.audit.collect_cards", AsyncMock(return_value=[])):
                report = await run_memory_audit(
                    db_session,
                    files_audited=len(files),
                    harvested_entry_ids=entry_ids,
                    semantic=True,
                )
        finally:
            set_client(None)
        return report, snapshots

    @pytest.mark.asyncio
    async def test_empty_completion_then_successful_retry_is_a_full_extraction(
        self, db_session: AsyncSession
    ) -> None:
        report, _ = await self._audit(
            db_session,
            {"ports.md": "- Staging runs on 8080."},
            _reply(None, stop_reason="max_tokens"),
            _reply(_WHOLE),
        )
        assert report.extracted_snapshots == 1
        assert report.extraction_failures == 0
        assert report.extraction_partial_files == []
        assert report.beliefs == 1
        assert report.complete is True
        assert "Extraction: all 1 file extracted in full." in render_audit_report(report)

    @pytest.mark.asyncio
    async def test_truncated_completion_is_partial_and_disclosed(
        self, db_session: AsyncSession
    ) -> None:
        import json

        report, _ = await self._audit(
            db_session,
            {"ports.md": "- Staging runs on 8080.\n- The deploy key rotates."},
            _reply(_CUT, stop_reason="max_tokens"),
            _reply(_CUT, stop_reason="max_tokens"),
        )
        assert report.extracted_snapshots == 1
        assert report.extracted_fully == 0
        assert report.extraction_partial_files == ["ports.md"]
        # Cut short is disclosed, and is not an incomplete audit: the file's
        # leading claims are in the census.
        assert report.complete is True
        text = render_audit_report(report)
        header, extraction_line = text.splitlines()[:2]
        assert header.startswith("Audited 1 memory file →")
        assert extraction_line == (
            "  Extraction: 0 of 1 file in full, 1 cut short at the output-token limit, "
            "0 not at all."
        )
        assert "cut short, so claims after the cut are missing: ports.md" in text
        payload = json.loads(report.model_dump_json())
        assert payload["extraction_partial_files"] == ["ports.md"]
        assert payload["extracted_fully"] == 0

    @pytest.mark.asyncio
    async def test_file_with_no_usable_reply_makes_the_audit_incomplete(
        self, db_session: AsyncSession
    ) -> None:
        import json

        from particles.corpus.store import get_snapshot

        report, snapshots = await self._audit(
            db_session,
            {"a.md": "- Staging runs on 8080.", "b.md": "- A second memory."},
            _reply(_WHOLE),
            _reply(None, stop_reason="max_tokens"),
            _reply(None, stop_reason="max_tokens"),
        )
        assert report.extracted_snapshots == 1
        assert report.extraction_failures == 1
        assert report.extraction_failed_files == ["b.md"]
        assert report.complete is False
        # Left PENDING, so re-running the audit retries it.
        snap = await get_snapshot(db_session, snapshots["b.md"])
        assert snap is not None
        assert snap.extraction_status is ExtractionStatus.PENDING

        text = render_audit_report(report)
        lines = text.splitlines()
        assert lines[0].startswith("Audited 2 memory files (INCOMPLETE: 1 file not extracted) →")
        assert lines[1] == (
            "  Extraction: 1 of 2 files in full, 0 cut short at the output-token limit, "
            "1 not at all."
        )
        assert lines[2] == "    not extracted, so absent from every count below: b.md"
        payload = json.loads(report.model_dump_json())
        assert payload["complete"] is False
        assert payload["extraction_failed_files"] == ["b.md"]

    def test_failed_file_names_are_capped(self) -> None:
        names = [f"f{i}.md" for i in range(8)]
        text = render_audit_report(
            _report(extracted_snapshots=2, extraction_failures=8, extraction_failed_files=names)
        )
        assert "f0.md, f1.md, f2.md, f3.md, f4.md and 3 more" in text
        assert "INCOMPLETE: 8 files not extracted" in text


def test_probe_cost_estimate_is_an_expectation_within_the_probe_budget() -> None:
    """The estimate prices a probe's expected reply, not its thinking headroom.

    The batch-chunk estimator takes the smaller of this figure and the call's
    ``max_tokens``, so an estimate above the budget would be silently capped.
    """
    from particles.config import get_config
    from particles.operations.lint.contradictions import _PROBE_MAX_TOKENS

    assert 0 < get_config().audit.estimate_probe_output_tokens <= _PROBE_MAX_TOKENS


class TestContradictionVerificationReport:
    """the headline counts confirmed pairs, says how many came from one
    note, and discloses what the first pass flagged and the second reading kept."""

    def test_across_files_excludes_pairs_from_one_note(self) -> None:
        buckets = [
            AuditBucket(kind=CardKind.CONTRADICTION, count=3),
            AuditBucket(kind=CardKind.INCONSISTENCY, count=1),
        ]
        text = render_audit_report(_report(buckets=buckets, contradiction_same_source=2))
        assert "4 potential contradictions" in text
        assert "(1 across files, 2 within one file, 1 contested at extract time)" in text

    def test_within_one_file_is_omitted_when_zero(self) -> None:
        buckets = [AuditBucket(kind=CardKind.CONTRADICTION, count=2)]
        text = render_audit_report(_report(buckets=buckets))
        assert "(2 across files, 0 contested at extract time)" in text
        assert "within one file" not in text

    def test_same_source_count_never_exceeds_the_class(self) -> None:
        # A recorded contradiction can leave the class, never make it negative.
        buckets = [AuditBucket(kind=CardKind.CONTRADICTION, count=1)]
        text = render_audit_report(_report(buckets=buckets, contradiction_same_source=3))
        assert "(0 across files, 1 within one file, 0 contested at extract time)" in text

    def test_discloses_flagged_and_confirmed(self) -> None:
        text = render_audit_report(
            _report(
                contradiction_probe_scope="store",
                contradiction_candidate_pairs=200,
                contradiction_probes_run=200,
                contradiction_verified=True,
                contradiction_verify_model="claude-test",
                contradiction_flagged=22,
                contradiction_confirmed=5,
            )
        )
        assert (
            "contradiction check: the first pass flagged 22 of 200 probed pairs; "
            "a second reading (claude-test) confirmed 5"
        ) in text
        assert "not read a second time" not in text

    def test_discloses_unverified_flags(self) -> None:
        text = render_audit_report(
            _report(
                contradiction_probes_run=50,
                contradiction_candidate_pairs=50,
                contradiction_verified=True,
                contradiction_flagged=30,
                contradiction_confirmed=4,
                contradiction_unverified=5,
            )
        )
        assert "5 not read a second time" in text
        assert "audit.max_contradiction_verifications" in text

    def test_no_disclosure_without_verification_or_when_skipped(self) -> None:
        assert "contradiction check: the first pass" not in render_audit_report(
            _report(contradiction_flagged=3)
        )
        skipped = _report(
            contradiction_verified=True,
            contradiction_flagged=3,
            semantic_skipped=True,
            semantic_skip_reason="LLM unavailable",
        )
        assert "contradiction check: the first pass" not in render_audit_report(skipped)

    def test_new_output_follows_the_public_prose_register(self) -> None:
        text = render_audit_report(
            _report(
                buckets=[AuditBucket(kind=CardKind.CONTRADICTION, count=2)],
                contradiction_same_source=1,
                contradiction_verified=True,
                contradiction_flagged=9,
                contradiction_confirmed=2,
                contradiction_unverified=1,
            )
        )
        new_lines = [
            line for line in text.splitlines() if "across files" in line or "second reading" in line
        ]
        assert len(new_lines) == 2
        for line in new_lines:
            assert "—" not in line and "–" not in line


class TestVerificationEstimate:
    """the second readings are in the dollar range, bounded by their cap."""

    def test_price_range_adds_second_readings_to_high_and_ceiling(self) -> None:
        cost = price_range(
            input_tokens=1_000_000,
            output_tokens_low=100_000,
            output_tokens_high=200_000,
            output_tokens_ceiling=500_000,
            probe_input_tokens=0,
            probe_output_tokens=0,
            extraction_price=TokenPrice(input=2.0, output=10.0),
            probe_price=None,
            verify_input_tokens=1_000_000,
            verify_output_tokens=100_000,
            verify_price=TokenPrice(input=3.0, output=15.0),
        )
        assert cost is not None
        assert cost.expected_low_usd == pytest.approx(3.0)
        assert cost.expected_high_usd == pytest.approx(4.0 + 4.5)
        assert cost.ceiling_usd == pytest.approx(7.0 + 4.5)

    def test_unpriced_verification_model_prices_nothing_only_when_spent(self) -> None:
        kwargs: dict[str, Any] = {
            "input_tokens": 10,
            "output_tokens_low": 10,
            "output_tokens_high": 10,
            "output_tokens_ceiling": 10,
            "probe_input_tokens": 0,
            "probe_output_tokens": 0,
            "extraction_price": TokenPrice(input=1.0, output=1.0),
            "probe_price": None,
            "verify_price": None,
        }
        assert price_range(verify_input_tokens=100, verify_output_tokens=10, **kwargs) is None
        assert price_range(**kwargs) is not None

    def test_verification_cap_is_bounded_by_the_probe_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(get_config().audit, "max_contradiction_probes", 10)
        monkeypatch.setattr(get_config().audit, "max_contradiction_verifications", 25)
        est = estimate_extraction([100])
        assert est.verify_cap == 10
        assert est.verify_input_tokens == 10 * get_config().audit.estimate_verify_input_tokens
        assert "up to 10 second reading(s)" in render_estimate(est)

    def test_verification_off_spends_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_config().audit, "verify_contradictions", False)
        est = estimate_extraction([100])
        assert est.verify_cap == 0
        assert est.verify_input_tokens == 0
        assert "second reading" not in render_estimate(est)


class TestResolutionEstimate:
    """the subject-resolution calls extraction makes are in the estimate.

    The 2026-12-14 estimate of one web page priced its extraction calls and
    probes and left out the 172 resolution calls that were about a quarter of
    the bill.
    """

    def test_price_range_adds_resolution_to_high_and_ceiling(self) -> None:
        cost = price_range(
            input_tokens=1_000_000,
            output_tokens_low=100_000,
            output_tokens_high=200_000,
            output_tokens_ceiling=500_000,
            probe_input_tokens=0,
            probe_output_tokens=0,
            extraction_price=TokenPrice(input=2.0, output=10.0),
            probe_price=None,
            resolution_input_tokens=1_000_000,
            resolution_output_tokens=100_000,
            resolution_price=TokenPrice(input=3.0, output=15.0),
        )
        assert cost is not None
        assert cost.expected_low_usd == pytest.approx(3.0)
        assert cost.expected_high_usd == pytest.approx(4.0 + 4.5)
        assert cost.ceiling_usd == pytest.approx(7.0 + 4.5)
        assert cost.resolution_usd == pytest.approx(4.5)

    def test_calls_follow_the_high_end_output(self, monkeypatch: pytest.MonkeyPatch) -> None:
        audit = get_config().audit
        monkeypatch.setattr(audit, "estimate_resolution_calls_per_1k_output_tokens", 2.0)
        # No call reaches its budget, so every reply billed is a reply kept.
        monkeypatch.setattr(get_config().extraction, "max_tokens", 1_000_000)
        monkeypatch.setattr(audit, "estimate_extraction_retry_rate", 0.0)
        est = estimate_extraction([130_316])
        assert est.resolution_calls == math.ceil(est.output_tokens_high * 2.0 / 1000)
        assert est.resolution_calls > 0
        assert est.resolution_model == get_config().llm.for_purpose("subject_resolution").model
        assert est.resolution_input_tokens == (
            est.resolution_calls * audit.estimate_resolution_input_tokens
        )
        assert est.resolution_output_tokens == (
            est.resolution_calls * audit.estimate_resolution_output_tokens
        )
        assert est.resolution_off == ""

    def test_resolution_is_priced_into_the_range(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with_resolution = estimate_extraction([20_000])
        monkeypatch.setattr(get_config().audit, "estimate_resolution_calls_per_1k_output_tokens", 0)
        without = estimate_extraction([20_000])
        assert without.resolution_calls == 0
        assert with_resolution.cost is not None and without.cost is not None
        assert without.cost.resolution_usd == 0.0
        assert with_resolution.cost.resolution_usd > 0
        # None of it at the low end; all of it at the high end and the ceiling.
        assert with_resolution.cost.expected_low_usd == without.cost.expected_low_usd
        assert with_resolution.cost.expected_high_usd == pytest.approx(
            without.cost.expected_high_usd + with_resolution.cost.resolution_usd
        )
        assert with_resolution.cost.ceiling_usd == pytest.approx(
            without.cost.ceiling_usd + with_resolution.cost.resolution_usd
        )
        assert with_resolution.wall_seconds > without.wall_seconds

    def test_no_judge_no_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(get_config().subjects, "wikidata_candidate_selection", "top_hit")
        est = estimate_extraction([20_000])
        assert est.resolution_calls == 0
        assert est.resolution_input_tokens == 0
        assert est.resolution_off == "subjects.wikidata_candidate_selection is top_hit"
        text = render_estimate(est)
        assert "No subject-resolution calls: subjects.wikidata_candidate_selection is top_hit" in (
            text
        )
        assert "Of the high end" not in text

    def test_a_refused_wikidata_host_makes_no_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from particles import egress

        monkeypatch.setattr(egress, "allows", lambda host, port: False)
        est = estimate_extraction([20_000])
        assert est.resolution_calls == 0
        assert est.resolution_off == "network.egress refuses www.wikidata.org"

    def test_nothing_to_extract_names_no_resolution(self) -> None:
        est = estimate_extraction([])
        assert est.resolution_calls == 0
        assert "subject-resolution" not in render_estimate(est)

    def test_render_names_the_calls_model_and_share(self) -> None:
        get_config().llm.subject_resolution = ProviderSelection(
            provider="anthropic", model="claude-haiku-4-5"
        )
        est = estimate_extraction([130_316])
        assert est.cost is not None
        text = render_estimate(est)
        n = est.resolution_calls
        assert f"Up to {n} subject-resolution call(s) on claude-haiku-4-5" in text
        assert "(llm.subject_resolution)" in text
        assert "audit.estimate_resolution_calls_per_1k_output_tokens" in text
        assert "subject resolution at claude-haiku-4-5 ($1/$5 per MTok)" in text
        percent = round(100 * est.cost.resolution_usd / est.cost.expected_high_usd)
        assert (
            f"Of the high end, {format_usd(est.cost.resolution_usd)} ({percent}%) is {n} "
            "subject-resolution call(s) on claude-haiku-4-5." in text
        )
        assert f"up to {n} subject-resolution call(s) at ~900 in / 80 out tokens each" in text
        assert "per probe or subject-resolution call" in text
        # The confirmation prompt shows the same share.
        assert "Of the high end" in render_cost(est)

    def test_sources_that_skip_wikidata_make_no_calls(self) -> None:
        """Transcripts and journals never ask Wikidata, so never reach the judge."""
        assert not resolves_subjects("CONVERSATION")
        assert resolves_subjects("LOCAL_MARKDOWN")
        assert resolves_subjects(None)
        mixed = estimate_extraction([20_000, 20_000], resolves=[True, False])
        one = estimate_extraction([20_000])
        assert mixed.resolution_calls == one.resolution_calls > 0
        none = estimate_extraction([20_000], resolves=[False])
        assert none.resolution_calls == 0
        assert none.resolution_off == ""
        assert "subject-resolution" not in render_estimate(none)
        with pytest.raises(ValueError):
            estimate_extraction([100, 100], resolves=[True])

    def test_a_retried_call_counts_its_claims_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A cut first reply is billed, but the retry writes its claims again."""
        cfg = get_config().extraction
        monkeypatch.setattr(cfg, "max_tokens", 1_000)
        monkeypatch.setattr(cfg, "retry_max_tokens", 1_000_000)
        est = estimate_extraction([10_000])
        assert est.calls_at_risk_of_truncation == 0
        rate = get_config().audit.estimate_resolution_calls_per_1k_output_tokens
        # The high end bills the cut 1,000-token reply as well as the retry.
        assert est.resolution_calls == math.ceil((est.output_tokens_high - 1_000) * rate / 1000)

    async def test_plan_extraction_marks_sources_that_resolve(
        self, db_session: AsyncSession
    ) -> None:
        plan = await plan_extraction(
            db_session,
            [("file:///a.md", "note"), ("file:///t.jsonl", "turns")],
            ["LOCAL_MARKDOWN", "CONVERSATION"],
        )
        assert plan.char_counts == [4, 5]
        assert plan.resolves == [True, False]
        unknown = await plan_extraction(db_session, [("file:///a.md", "note")])
        assert unknown.resolves == [True]

    def test_an_unpriced_resolution_model_prices_nothing(self) -> None:
        get_config().llm.subject_resolution = ProviderSelection(
            provider="anthropic", model="unpriced-judge"
        )
        est = estimate_extraction([4_000])
        assert est.resolution_calls > 0
        assert est.cost is None
        assert est.unpriced == ["anthropic:unpriced-judge (llm.subject_resolution)"]
        line = render_cost(est)
        assert line.startswith("Cost: not priced.")
        assert "anthropic:unpriced-judge (llm.subject_resolution)" in line

    def test_an_unpriced_resolution_model_is_harmless_when_no_call_is_made(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        get_config().llm.subject_resolution = ProviderSelection(
            provider="anthropic", model="unpriced-judge"
        )
        monkeypatch.setattr(get_config().subjects, "wikidata_candidate_selection", "top_hit")
        est = estimate_extraction([4_000])
        assert est.cost is not None
        assert est.unpriced == []

    def test_one_unpriced_model_is_listed_once(self) -> None:
        unpriced = ProviderSelection(provider="anthropic", model="unpriced-x")
        llm = get_config().llm
        for purpose in ("extraction", "semantic_lint", "verification", "subject_resolution"):
            setattr(llm, purpose, unpriced)
        est = estimate_extraction([4_000])
        assert est.unpriced == ["anthropic:unpriced-x (llm.extraction)"]


class TestDisagreementCounting:
    """the headline counts disagreements, not claim pairs."""

    def test_headline_counts_groups_and_discloses_the_pairs(self) -> None:
        buckets = [
            AuditBucket(kind=CardKind.CONTRADICTION, count=4),
            AuditBucket(kind=CardKind.INCONSISTENCY, count=1),
        ]
        text = render_audit_report(
            _report(
                buckets=buckets,
                contradiction_disagreements=2,
                contradiction_grouped_pairs=4,
            )
        )
        assert "3 potential contradictions" in text
        assert "(2 across files, 1 contested at extract time)" in text
        assert "4 contradiction claim pairs count as 2 disagreements" in text

    def test_within_one_note_groups_and_unprobed_cards(self) -> None:
        # 3 probe pairs in 2 groups (1 within one note), plus 1 recorded edge.
        buckets = [AuditBucket(kind=CardKind.CONTRADICTION, count=4)]
        text = render_audit_report(
            _report(
                buckets=buckets,
                contradiction_disagreements=2,
                contradiction_disagreements_within_one_note=1,
                contradiction_grouped_pairs=3,
            )
        )
        assert "3 potential contradictions" in text
        assert "(2 across files, 1 within one file, 0 contested at extract time)" in text

    def test_no_grouping_line_when_every_pair_stands_alone(self) -> None:
        buckets = [AuditBucket(kind=CardKind.CONTRADICTION, count=2)]
        text = render_audit_report(
            _report(buckets=buckets, contradiction_disagreements=2, contradiction_grouped_pairs=2)
        )
        assert "count as" not in text


class TestSingularCounts:
    """A count of one takes a singular noun in the headline and the grouping line."""

    def test_one_of_each_class(self) -> None:
        buckets = [
            AuditBucket(kind=CardKind.CONTRADICTION, count=2),
            AuditBucket(kind=CardKind.DUPLICATE_PAIR, count=1),
            AuditBucket(kind=CardKind.STALE, count=1),
        ]
        text = render_audit_report(
            _report(buckets=buckets, contradiction_disagreements=1, contradiction_grouped_pairs=2)
        )
        assert "1 potential contradiction " in text
        assert "1 group of likely duplicates over" in text
        assert "1 probably-stale fact " in text
        assert "2 contradiction claim pairs count as 1 disagreement:" in text

    def test_plural_counts_are_unchanged(self) -> None:
        text = render_audit_report(_report())
        assert "0 potential contradictions" in text
        assert "0 groups of likely duplicates" in text
        assert "0 probably-stale facts" in text


# ---------------------------------------------------------------------------
# Concurrent extraction: overlapping reads, serial ordered writes
# ---------------------------------------------------------------------------


class _FakeExtract:
    """Stands in for ``extract_snapshot``: a timed read, then a turn-gated apply.

    ``read_seconds`` maps a snapshot id to how long its read takes, so a test can
    make the reads finish out of harvest order. Records how many reads were in
    flight at once, and fails if two applies ever overlap.
    """

    def __init__(
        self,
        read_seconds: dict[str, float] | None = None,
        *,
        fail: frozenset[str] = frozenset(),
        skip: frozenset[str] = frozenset(),
    ) -> None:
        self.read_seconds = read_seconds or {}
        self.fail = fail
        self.skip = skip
        self.in_flight = 0
        self.max_in_flight = 0
        self.applying = False
        self.events: list[tuple[str, str]] = []

    async def __call__(
        self,
        session: AsyncSession,
        entry_id: str,
        snapshot_id: str,
        *,
        before_apply: Any = None,
        **_kwargs: Any,
    ) -> list[str]:
        import asyncio

        self.events.append(("read", snapshot_id))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.read_seconds.get(snapshot_id, 0.0))
        finally:
            self.in_flight -= 1
        if snapshot_id in self.fail:
            raise RuntimeError(f"boom {snapshot_id}")
        if snapshot_id in self.skip:
            return []  # skipped before the read: never takes a turn
        assert before_apply is not None
        await before_apply()
        assert not self.applying, "two apply passes overlapped"
        self.applying = True
        self.events.append(("apply", snapshot_id))
        await asyncio.sleep(0.001)
        self.applying = False
        return [f"p-{snapshot_id}"]


class TestExtractConcurrently:
    @staticmethod
    async def _run(
        pending: list[tuple[str, str, str]], fake: _FakeExtract, *, concurrency: int
    ) -> tuple[list[tuple[int, str, int]], list[tuple[int, str]]]:
        import asyncio

        from particles.operations.audit import _extract_concurrently

        settled: list[tuple[int, str, int]] = []
        failed: list[tuple[int, str]] = []
        await asyncio.wait_for(
            _extract_concurrently(
                pending,
                store="default",
                agent_id="audit",
                concurrency=concurrency,
                extract_snapshot=fake,
                on_settled=lambda i, label, written, _o: settled.append((i, label, len(written))),
                on_failed=lambda i, _e, _s, label, _exc: failed.append((i, label)),
                on_untried=lambda label: pytest.fail(f"{label} untried without a stop"),
            ),
            timeout=10,
        )
        return settled, failed

    @pytest.mark.asyncio
    async def test_reads_overlap_and_writes_run_alone_in_harvest_order(self) -> None:
        pending = [(f"e{i}", f"s{i}", f"f{i}.md") for i in range(6)]
        # The first files read slowest, so the reads finish in reverse order.
        fake = _FakeExtract({f"s{i}": 0.06 - 0.01 * i for i in range(6)})
        settled, failed = await self._run(pending, fake, concurrency=3)

        assert fake.max_in_flight == 3
        applies = [sid for kind, sid in fake.events if kind == "apply"]
        assert applies == [f"s{i}" for i in range(6)]
        assert settled == [(i + 1, f"f{i}.md", 1) for i in range(6)]
        assert failed == []

    @pytest.mark.asyncio
    async def test_a_later_snapshot_of_an_entry_waits_for_the_earlier_one(self) -> None:
        pending = [("A", "a0", "a.md"), ("A", "a1", "a.md"), ("B", "b0", "b.md")]
        fake = _FakeExtract({"a0": 0.03})
        settled, _ = await self._run(pending, fake, concurrency=3)

        events = fake.events
        assert events.index(("read", "a1")) > events.index(("apply", "a0"))
        assert [i for i, _, _ in settled] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_no_deadlock_when_slots_are_scarce(self) -> None:
        # One slot: a0 holds it, a1 waits on a0, and b0 / c0 queue for the slot.
        # A task that waited for its turn holding the slot would starve a1.
        pending = [("A", "a0", "a"), ("A", "a1", "a"), ("B", "b0", "b"), ("C", "c0", "c")]
        for concurrency in (2, 3):
            fake = _FakeExtract({"a0": 0.02, "b0": 0.0, "c0": 0.0})
            settled, _ = await self._run(pending, fake, concurrency=concurrency)
            assert [i for i, _, _ in settled] == [1, 2, 3, 4]

    @pytest.mark.asyncio
    async def test_a_failure_and_a_skip_keep_their_place(self) -> None:
        pending = [(f"e{i}", f"s{i}", f"f{i}") for i in range(4)]
        fake = _FakeExtract({"s0": 0.02}, fail=frozenset({"s1"}), skip=frozenset({"s2"}))
        settled, failed = await self._run(pending, fake, concurrency=4)

        assert failed == [(2, "f1")]
        assert settled == [(1, "f0", 1), (3, "f2", 0), (4, "f3", 1)]


class TestExtractConcurrentlyStop:
    """an account-level failure stops the concurrent run too."""

    @pytest.mark.asyncio
    async def test_no_call_is_sent_after_the_stop(self) -> None:
        import asyncio

        from particles.llm.errors import AccountLevelLLMError
        from particles.operations.audit import _extract_concurrently

        class _NoCredit(_FakeExtract):
            async def __call__(
                self, session: AsyncSession, entry_id: str, snapshot_id: str, **kw: Any
            ) -> list[str]:
                if snapshot_id == "s1":
                    self.events.append(("read", snapshot_id))
                    raise AccountLevelLLMError(RuntimeError("credit balance is too low"))
                return await super().__call__(session, entry_id, snapshot_id, **kw)

        pending = [(f"e{i}", f"s{i}", f"f{i}") for i in range(5)]
        fake = _NoCredit({"s0": 0.03})
        settled: list[tuple[int, str]] = []
        untried: list[str] = []
        stopped = await asyncio.wait_for(
            _extract_concurrently(
                pending,
                store="default",
                agent_id="audit",
                concurrency=2,
                extract_snapshot=fake,
                on_settled=lambda i, label, _w, _o: settled.append((i, label)),
                on_failed=lambda *_a: pytest.fail("an account-level error is not a file failure"),
                on_untried=untried.append,
            ),
            timeout=10,
        )

        assert isinstance(stopped, AccountLevelLLMError)
        assert {sid for kind, sid in fake.events if kind == "read"} == {"s0", "s1"}
        assert settled == [(1, "f0")]
        assert untried == ["f1", "f2", "f3", "f4"]


class TestRunMemoryAuditConcurrent:
    """The whole path on a file-backed store: real pipeline, mocked model."""

    @staticmethod
    async def _deposit(session: AsyncSession, count: int) -> list[str]:
        from particles.operations.deposit import deposit_text_versioned

        entry_ids = []
        for i in range(count):
            entry_id, _snapshot_id, _ = await deposit_text_versioned(
                session,
                text=f"Memory note {i}: fact-{i} holds.",
                uri_r=f"file:///mem/note-{i}.md",
                source_type="LOCAL_MARKDOWN",
                mutability=Mutability.MUTABLE,
            )
            entry_ids.append(entry_id)
        await session.commit()
        return entry_ids

    @pytest.mark.asyncio
    async def test_concurrent_audit_writes_every_file_once(
        self,
        file_db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
        no_embedding_model: None,
    ) -> None:
        import asyncio
        import re

        from particles.corpus.store import get_entry
        from particles.db import session_scope
        from particles.operations.audit import AuditProgress
        from particles.store.particle_store import get_active_particles_for_entry

        monkeypatch.setattr(get_config().audit, "extraction_concurrency", 3)
        monkeypatch.setattr(get_config().extraction, "rate_limit_backoff_seconds", 0.0)
        entry_ids = await self._deposit(file_db_session, 6)

        class _RateLimited(Exception):
            status_code = 429

        state = {"in_flight": 0, "max": 0, "limited": False}

        async def _fake_complete(purpose: str, prompt: str, **kwargs: Any) -> tuple[str, str]:
            match = re.search(r"fact-(\d+)", prompt)
            assert purpose == "extraction" and match is not None
            n = int(match.group(1))
            if n == 2 and not state["limited"]:
                state["limited"] = True
                raise _RateLimited("rate limited")
            state["in_flight"] += 1
            state["max"] = max(state["max"], state["in_flight"])
            try:
                await asyncio.sleep(0.05)
            finally:
                state["in_flight"] -= 1
            reply = (
                f'[{{"content": "Fact {n} holds.", "subjects": [], '
                '"confidence_value": 0.9, "uncertainty_nature": "EPISTEMIC"}]'
            )
            return reply, "anthropic:test-model"

        events: list[AuditProgress] = []
        with patch("particles.llm.complete_with_provider_model", _fake_complete):
            report = await run_memory_audit(
                file_db_session,
                harvested_entry_ids=entry_ids,
                semantic=False,
                on_progress=events.append,
            )

        assert state["limited"] is True  # the 429 happened, and was waited out
        assert state["max"] >= 2  # the model calls overlapped
        assert report.extracted_snapshots == 6
        assert report.extraction_failures == 0
        extract_events = [e for e in events if e.phase == "extract"]
        assert [e.label for e in extract_events] == [f"note-{i}.md" for i in range(6)]
        assert [e.done for e in extract_events] == list(range(1, 7))

        async with session_scope() as s:
            for i, entry_id in enumerate(entry_ids):
                written = await get_active_particles_for_entry(s, entry_id)
                assert [p.content for p in written] == [f"Fact {i} holds."]
                entry = await get_entry(s, entry_id)
                assert entry is not None
                assert {snap.extraction_status for snap in entry.snapshots} == {
                    ExtractionStatus.COMPLETE
                }


# ---------------------------------------------------------------------------
# duplicate pairs that differ only in a number
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Iteration 3 scored 0.81 on the eval.", "Iteration 4 scored 0.79 on the eval."),
        ("The second run took 40%.", "The third run took 45%."),
        ("Run 12 passed on 2026-09-24.", "Run #13 passed on 2026-09-25."),
        ("Shipped in v1.2 after 3 days", "Shipped in v1.3 after 2 days"),
    ],
)
def test_number_variants_are_detected(a: str, b: str) -> None:
    from particles.operations.audit import differs_only_in_numbers

    assert differs_only_in_numbers(a, b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("The cap is 200.", "The cap is 200."),
        ("Uses Python 3", "Uses Python 3.11 with uv"),
        ("Domain a.com is primary", "Domain b.com is primary"),
        ("Run 3 passed", "Run 3 failed"),
        ("Run 3 passed", "Run 4 failed"),
    ],
)
def test_other_differences_are_not_number_variants(a: str, b: str) -> None:
    from particles.operations.audit import differs_only_in_numbers

    assert not differs_only_in_numbers(a, b)


# ---------------------------------------------------------------------------
# the audit's --budget-usd stop
# ---------------------------------------------------------------------------


class _FakeUsage:
    """Stands in for the run's ``track_usage`` accumulator: extraction spend only."""

    def __init__(self) -> None:
        self.spent: list[float] = []

    def snapshot(self) -> Any:
        from particles.llm.usage import LLMUsage, UsageRow

        rows = [
            UsageRow(purpose="extraction", provider="anthropic", model="m", calls=1, cost_usd=c)
            for c in self.spent
        ]
        return LLMUsage(rows=rows, cost_usd=sum(self.spent))


def _budget(
    budget_usd: float | None,
    estimates: dict[str, float | None],
    usage: _FakeUsage,
    absent: frozenset[str] = frozenset(),
) -> Any:
    from particles.operations.audit import ExtractionBudget
    from particles.operations.extract_run import BudgetGate

    return ExtractionBudget(
        gate=BudgetGate(budget_usd),
        estimates=estimates,
        usage=usage,  # type: ignore[arg-type]
        absent=absent,
    )


class TestExtractionBudget:
    def test_in_flight_estimates_count_as_spent(self) -> None:
        usage = _FakeUsage()
        budget = _budget(2.5, {"s0": 1.0, "s1": 1.0, "s2": 1.0}, usage)
        assert budget.admit("s0")
        assert budget.admit("s1")
        # Nothing is metered yet, but s0 and s1 are in flight: 2.0 + 1.0 > 2.5.
        assert not budget.admit("s2")
        assert budget.left == ["s2"]

    def test_a_settled_snapshot_is_counted_by_the_meter(self) -> None:
        usage = _FakeUsage()
        budget = _budget(2.5, {"s0": 1.0, "s1": 1.0}, usage)
        assert budget.admit("s0")
        usage.spent.append(0.4)
        budget.settle("s0")
        assert budget.reserved == {}
        assert budget.admit("s1")  # 0.4 + 1.0 fits

    def test_the_stop_is_sticky_and_absences_still_run(self) -> None:
        usage = _FakeUsage()
        budget = _budget(1.0, {"big": 2.0, "small": 0.1}, usage, absent=frozenset({"gone"}))
        assert not budget.admit("big")
        # Never skip ahead to a smaller one.
        assert not budget.admit("small")
        assert budget.admit("gone")
        assert budget.left == ["big", "small"]

    def test_an_estimate_landing_on_the_budget_runs(self) -> None:
        budget = _budget(1.0, {"s0": 1.0}, _FakeUsage())
        assert budget.admit("s0")

    def test_an_unpriced_snapshot_runs_until_spend_reaches_the_budget(self) -> None:
        usage = _FakeUsage()
        budget = _budget(1.0, {"s0": None, "s1": None}, usage)
        assert budget.admit("s0")
        usage.spent.append(1.0)
        assert not budget.admit("s1")


class TestExtractConcurrentlyBudget:
    @pytest.mark.asyncio
    async def test_concurrent_calls_never_cross_the_budget(self) -> None:
        import asyncio

        from particles.operations.audit import _extract_concurrently

        usage = _FakeUsage()

        class _Spending(_FakeExtract):
            async def __call__(
                self, session: AsyncSession, entry_id: str, snapshot_id: str, **kw: Any
            ) -> list[str]:
                out = await super().__call__(session, entry_id, snapshot_id, **kw)
                usage.spent.append(1.0)  # each snapshot costs its estimate
                return out

        pending = [(f"e{i}", f"s{i}", f"f{i}") for i in range(6)]
        # Every read is slow, so all five slots would be taken at once without
        # the reservation, with nothing yet metered.
        fake = _Spending({f"s{i}": 0.03 for i in range(6)})
        budget = _budget(2.5, {f"s{i}": 1.0 for i in range(6)}, usage)
        settled: list[str] = []
        await asyncio.wait_for(
            _extract_concurrently(
                pending,
                store="default",
                agent_id="audit",
                concurrency=5,
                extract_snapshot=fake,
                on_settled=lambda _i, label, _w, _o: settled.append(label),
                on_failed=lambda *_a: pytest.fail("no file fails"),
                on_untried=lambda label: pytest.fail(f"{label} is the budget's, not untried"),
                budget=budget,
            ),
            timeout=10,
        )

        assert {sid for kind, sid in fake.events if kind == "read"} == {"s0", "s1"}
        assert settled == ["f0", "f1"]
        assert sum(usage.spent) <= 2.5
        assert budget.left == ["s2", "s3", "s4", "s5"]
        assert budget.reserved == {}


class TestRunMemoryAuditBudget:
    @staticmethod
    async def _deposit(session: AsyncSession, names: list[str]) -> list[str]:
        from particles.operations.deposit import deposit_text_versioned

        entry_ids = []
        for name in names:
            entry_id, _s, _ = await deposit_text_versioned(
                session,
                text=f"memory {name} " * 50,
                uri_r=f"file:///mem/{name}.md",
                source_type="LOCAL_MARKDOWN",
                mutability=Mutability.MUTABLE,
            )
            entry_ids.append(entry_id)
        await session.commit()
        return entry_ids

    @staticmethod
    def _plan_at(usd: float) -> Any:
        """A ``plan_run`` stand-in pricing every snapshot at ``usd``."""
        from particles.operations.audit import ExtractionCall
        from particles.operations.extract_run import RunPlan

        async def _plan(_session: AsyncSession, snapshots: Any) -> RunPlan:
            plan = RunPlan(snapshots=list(snapshots))
            for s in snapshots:
                plan.calls[s.snapshot_id] = (ExtractionCall(chars=100),)
                plan.high_usd[s.snapshot_id] = usd
            return plan

        return _plan

    @staticmethod
    def _spending_extract(usd: float) -> AsyncMock:
        """An ``extract_snapshot`` that bills ``usd`` of extraction on the open meter."""
        from particles.llm.usage import purpose_scope, record_usage

        price = get_config().llm.price_per_mtok
        price["anthropic:test-model"] = TokenPrice(input=0.0, output=1.0)

        async def _extract(*_a: Any, **_kw: Any) -> list[str]:
            with purpose_scope("extraction"):
                record_usage("anthropic:test-model", output_tokens=round(usd * 1_000_000))
            return ["p"]

        return AsyncMock(side_effect=_extract)

    @pytest.mark.asyncio
    async def test_the_budget_stops_extraction_and_reports_the_rest(
        self, db_session: AsyncSession
    ) -> None:
        entry_ids = await self._deposit(db_session, ["a", "b", "c", "d"])
        extract = self._spending_extract(1.0)
        with (
            patch("particles.operations.extract.extract_snapshot", extract),
            patch("particles.operations.extract_run.plan_run", self._plan_at(1.0)),
        ):
            report = await run_memory_audit(
                db_session, harvested_entry_ids=entry_ids, semantic=False, budget_usd=2.5
            )

        assert extract.call_count == 2
        assert report.extracted_snapshots == 2
        assert report.extraction_budget_left == 2
        assert report.extraction_budget_left_chars == 200
        assert report.extraction_spent_usd == pytest.approx(2.0)
        assert report.extraction_finish_high_usd is not None
        assert report.extraction_untried == 0
        # The budget alone makes the run incomplete (``semantic=False`` would too).
        assert report.model_copy(update={"semantic_skipped": False}).complete is False
        assert report.model_dump()["complete"] is False
        rendered = render_audit_report(report)
        assert "INCOMPLETE: budget reached, 2 files untried" in rendered
        assert "stopped: the budget was reached ($2.00 of $2.50 spent)" in rendered
        assert "200 characters" in rendered
        assert "--budget-usd" in rendered

    @pytest.mark.asyncio
    async def test_a_budget_that_fits_leaves_the_audit_complete(
        self, db_session: AsyncSession
    ) -> None:
        entry_ids = await self._deposit(db_session, ["a", "b"])
        extract = self._spending_extract(0.5)
        with (
            patch("particles.operations.extract.extract_snapshot", extract),
            patch("particles.operations.extract_run.plan_run", self._plan_at(0.5)),
        ):
            report = await run_memory_audit(
                db_session, harvested_entry_ids=entry_ids, semantic=False, budget_usd=5.0
            )

        assert extract.call_count == 2
        assert report.extraction_budget_left == 0
        # ``semantic=False`` marks the run incomplete on its own; the budget adds nothing.
        assert "budget" not in render_audit_report(report).lower()
        assert report.model_copy(update={"semantic_skipped": False}).complete is True

    @pytest.mark.asyncio
    async def test_no_budget_plans_nothing_and_reads_everything(
        self, db_session: AsyncSession
    ) -> None:
        entry_ids = await self._deposit(db_session, ["a", "b", "c"])
        extract = self._spending_extract(5.0)
        plan = AsyncMock()
        with (
            patch("particles.operations.extract.extract_snapshot", extract),
            patch("particles.operations.extract_run.plan_run", plan),
        ):
            report = await run_memory_audit(
                db_session, harvested_entry_ids=entry_ids, semantic=False
            )

        plan.assert_not_called()
        assert extract.call_count == 3
        assert report.extraction_budget_usd is None
        assert report.extraction_spent_usd is None
        assert report.extraction_budget_left == 0
        assert "budget" not in render_audit_report(report).lower()
