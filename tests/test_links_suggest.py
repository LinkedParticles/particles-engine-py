# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for operations/links_suggest.py — `links suggest`.

Covers REPORT-mode candidate proposal (the logic that used to be the L-IDX-01
lint check), the LLM-judge verdict mapping, the --apply path, the
apply-confirm-threshold guard, and the legacy config-key deprecation shim.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

from particles.core.schema import (
    AssertionModality,
    CandidateCluster,
    CoEvidentialCandidate,
    Confidence,
    JudgeVerdictKind,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    RelationCreatedBy,
    RelationType,
    Subject,
    SuggestMode,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.operations.links_suggest import (
    ApplyConfirmationRequired,
    suggest_co_evidential,
)
from particles.store.particle_store import insert_particle
from particles.store.relation_store import create_relation, get_co_evidential_group
from particles.store.subject_store import insert_subject

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

# Two near-identical unit vectors (cosine sim ≈ 1.0) vs an orthogonal one.
_EMB_A = np.array([0.6, 0.8] + [0.0] * 382, dtype=np.float32)
_EMB_B = np.array([0.61, 0.79] + [0.0] * 382, dtype=np.float32)
_EMB_ORTHO = np.array([0.0, 1.0] + [0.0] * 382, dtype=np.float32)
_PID_A = "00000000-0000-0000-0000-00000000000a"
_PID_B = "00000000-0000-0000-0000-00000000000b"


def _mk_particle(
    content: str,
    particle_id: str,
    subject_id: str,
    *,
    modality: AssertionModality = AssertionModality.FALSIFIABLE,
) -> Particle:
    return Particle(
        id=particle_id,
        content=content,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        subject_ids=[subject_id],
        provenance=[ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="ce-default")],
        assertion_modality=modality,
    )


async def _seed_pair(
    session: AsyncSession,
    *,
    emb_b: np.ndarray = _EMB_B,
    content_a: str = "Acme acquired Widget.",
    content_b: str = "Acme Corp bought Widget.",
) -> Subject:
    subj = Subject(canonical_name="Acme Corp", asserted_by="test")
    await insert_subject(session, subj)
    p_a = _mk_particle(content_a, _PID_A, subj.id)
    p_b = _mk_particle(content_b, _PID_B, subj.id)
    await insert_particle(session, p_a, embedding=_EMB_A.tolist())
    await insert_particle(session, p_b, embedding=emb_b.tolist())
    await session.commit()
    return subj


@pytest.mark.asyncio
async def test_report_proposes_high_similarity_pair(
    db_session: AsyncSession, candidate_cache_mode: str
) -> None:
    """REPORT mode surfaces a same-Subject pair above threshold as a candidate."""
    subj = await _seed_pair(db_session)

    report = await suggest_co_evidential(db_session, subject_id=subj.id)

    assert report.mode is SuggestMode.REPORT
    assert report.total_candidates == 1
    assert len(report.clusters) == 1
    cluster = report.clusters[0]
    assert cluster.subject_id == subj.id
    assert cluster.subject_name == "Acme Corp"
    cand = cluster.candidates[0]
    assert {cand.particle_a, cand.particle_b} == {_PID_A, _PID_B}
    assert cand.similarity >= 0.92
    assert cand.verdict is None  # REPORT never judges
    assert cand.applied is False


@pytest.mark.asyncio
async def test_non_falsifiable_excluded_from_candidates(db_session: AsyncSession) -> None:
    """a near-identical EVALUATIVE particle is never a co-evidential candidate."""
    subj = Subject(canonical_name="Acme Corp", asserted_by="test")
    await insert_subject(db_session, subj)
    p_a = _mk_particle("Acme acquired Widget.", _PID_A, subj.id)
    p_b = _mk_particle(
        "Acme buying Widget was a great move.",
        _PID_B,
        subj.id,
        modality=AssertionModality.EVALUATIVE,
    )
    await insert_particle(db_session, p_a, embedding=_EMB_A.tolist())
    await insert_particle(db_session, p_b, embedding=_EMB_B.tolist())
    await db_session.commit()

    # Only one truth-apt particle remains in the subject → no pair, no candidate.
    report = await suggest_co_evidential(db_session, subject_id=subj.id)
    assert report.total_candidates == 0


@pytest.mark.asyncio
async def test_different_holder_stances_not_co_evidential(db_session: AsyncSession) -> None:
    """M2: two near-identical stances by DIFFERENT holders are never
    proposed as co-evidential — merging would collapse distinct positions."""
    from particles.core.stance import STANCE_HOLDER_KEY

    subj = Subject(canonical_name="Acme Corp", asserted_by="test")
    await insert_subject(db_session, subj)
    p_a = _mk_particle("alice endorses the claim.", _PID_A, subj.id).model_copy(
        update={"properties": {STANCE_HOLDER_KEY: "x:alice"}}
    )
    p_b = _mk_particle("bob endorses the claim.", _PID_B, subj.id).model_copy(
        update={"properties": {STANCE_HOLDER_KEY: "x:bob"}}
    )
    await insert_particle(db_session, p_a, embedding=_EMB_A.tolist())
    await insert_particle(db_session, p_b, embedding=_EMB_B.tolist())
    await db_session.commit()

    report = await suggest_co_evidential(db_session, subject_id=subj.id)
    assert report.total_candidates == 0


@pytest.mark.asyncio
async def test_same_holder_stances_remain_co_evidential(db_session: AsyncSession) -> None:
    """Two same-holder stances (two sources for one attitude) are still
    co-evidence candidates — M2 only excludes holder *mismatches*."""
    from particles.core.stance import STANCE_HOLDER_KEY

    subj = Subject(canonical_name="Acme Corp", asserted_by="test")
    await insert_subject(db_session, subj)
    p_a = _mk_particle("alice endorses the claim.", _PID_A, subj.id).model_copy(
        update={"properties": {STANCE_HOLDER_KEY: "x:alice"}}
    )
    p_b = _mk_particle("alice endorses the claim (mirror).", _PID_B, subj.id).model_copy(
        update={"properties": {STANCE_HOLDER_KEY: "x:alice"}}
    )
    await insert_particle(db_session, p_a, embedding=_EMB_A.tolist())
    await insert_particle(db_session, p_b, embedding=_EMB_B.tolist())
    await db_session.commit()

    report = await suggest_co_evidential(db_session, subject_id=subj.id)
    assert report.total_candidates == 1


@pytest.mark.asyncio
async def test_report_skips_already_linked_pairs(db_session: AsyncSession) -> None:
    """A pair already linked CO_EVIDENTIAL is not re-proposed."""
    subj = await _seed_pair(db_session)
    await create_relation(
        db_session, _PID_A, _PID_B, RelationType.CO_EVIDENTIAL, RelationCreatedBy.HUMAN_REVIEW
    )
    await db_session.commit()

    report = await suggest_co_evidential(db_session, subject_id=subj.id)
    assert report.total_candidates == 0


@pytest.mark.asyncio
async def test_report_respects_threshold(db_session: AsyncSession) -> None:
    """A dissimilar pair (orthogonal embeddings) is below threshold and skipped."""
    subj = await _seed_pair(db_session, emb_b=_EMB_ORTHO)

    report = await suggest_co_evidential(db_session, subject_id=subj.id)
    assert report.total_candidates == 0


@pytest.mark.asyncio
async def test_explicit_threshold_override(db_session: AsyncSession) -> None:
    """The explicit threshold argument overrides the config default both ways."""
    subj = await _seed_pair(db_session)

    # The pair's cosine similarity ≈ 0.9999: a low floor admits it, 1.0 excludes it.
    report_lo = await suggest_co_evidential(db_session, subject_id=subj.id, threshold=0.5)
    report_hi = await suggest_co_evidential(db_session, subject_id=subj.id, threshold=1.0)
    assert report_lo.total_candidates == 1
    assert report_hi.total_candidates == 0


@pytest.mark.asyncio
async def test_unknown_subject_yields_warning(db_session: AsyncSession) -> None:
    """A missing subject_id produces no candidates and a warning, not an error."""
    report = await suggest_co_evidential(db_session, subject_id="does-not-exist")
    assert report.total_candidates == 0
    assert any("not found" in w for w in report.warnings)


@pytest.mark.asyncio
async def test_llm_judge_assigns_verdicts(db_session: AsyncSession) -> None:
    """LLM_JUDGE maps the model's JSON verdict onto each candidate; no mutation."""
    subj = await _seed_pair(db_session)
    key = "p0"

    # Patch the shared LLM seam where links_suggest defers its import.
    with patch(
        "particles.operations._llm._llm_call",
        return_value=f'{{"{key}": "PARAPHRASE"}}',
    ) as mock_llm:
        report = await suggest_co_evidential(
            db_session, subject_id=subj.id, mode=SuggestMode.LLM_JUDGE
        )

    mock_llm.assert_called_once()
    assert report.judged_pairs == 1
    assert report.applied_pairs == 0
    assert report.clusters[0].candidates[0].verdict is JudgeVerdictKind.PARAPHRASE
    # LLM_JUDGE must not create a relation.
    assert await get_co_evidential_group(db_session, _PID_A) == {_PID_A}


@pytest.mark.asyncio
async def test_llm_judge_unreturned_pair_defaults_unsure(db_session: AsyncSession) -> None:
    """A candidate the LLM omits from its JSON defaults to UNSURE."""
    subj = await _seed_pair(db_session)

    with patch("particles.operations._llm._llm_call", return_value="{}"):
        report = await suggest_co_evidential(
            db_session, subject_id=subj.id, mode=SuggestMode.LLM_JUDGE
        )
    assert report.clusters[0].candidates[0].verdict is JudgeVerdictKind.UNSURE


@pytest.mark.asyncio
async def test_apply_links_paraphrase_pairs(db_session: AsyncSession) -> None:
    """APPLY links PARAPHRASE pairs via a CO_EVIDENTIAL relation (created_by=LLM_JUDGE)."""
    subj = await _seed_pair(db_session)
    key = "p0"

    with patch(
        "particles.operations._llm._llm_call",
        return_value=f'{{"{key}": "PARAPHRASE"}}',
    ):
        report = await suggest_co_evidential(db_session, subject_id=subj.id, mode=SuggestMode.APPLY)

    assert report.applied_pairs == 1
    assert report.clusters[0].candidates[0].applied is True
    group = await get_co_evidential_group(db_session, _PID_A)
    assert group == {_PID_A, _PID_B}
    from particles.store.relation_store import get_relations_for_particle

    rels = await get_relations_for_particle(db_session, _PID_A)
    assert rels[0].created_by is RelationCreatedBy.LLM_JUDGE


@pytest.mark.asyncio
async def test_apply_skips_non_paraphrase(db_session: AsyncSession) -> None:
    """DISTINCT / UNSURE verdicts are never auto-linked."""
    subj = await _seed_pair(db_session)
    key = "p0"

    with patch(
        "particles.operations._llm._llm_call",
        return_value=f'{{"{key}": "DISTINCT"}}',
    ):
        report = await suggest_co_evidential(db_session, subject_id=subj.id, mode=SuggestMode.APPLY)

    assert report.applied_pairs == 0
    assert await get_co_evidential_group(db_session, _PID_A) == {_PID_A}


@pytest.mark.asyncio
async def test_apply_confirm_threshold_guard(db_session: AsyncSession) -> None:
    """APPLY over the confirm threshold raises unless confirmed; nothing is linked."""
    # Force the threshold to 0 so a single paraphrase pair trips the guard.
    # The autouse config-reset fixture restores the default for the next test.
    from particles.config import get_config

    get_config().links_suggest.apply_confirm_threshold = 0

    subj = await _seed_pair(db_session)
    key = "p0"

    with patch(
        "particles.operations._llm._llm_call",
        return_value=f'{{"{key}": "PARAPHRASE"}}',
    ):
        with pytest.raises(ApplyConfirmationRequired) as excinfo:
            await suggest_co_evidential(db_session, subject_id=subj.id, mode=SuggestMode.APPLY)
        # No link was written on the guarded path.
        assert await get_co_evidential_group(db_session, _PID_A) == {_PID_A}

        # Re-run confirmed=True → it links.
        report = await suggest_co_evidential(
            db_session, subject_id=subj.id, mode=SuggestMode.APPLY, confirmed=True
        )

    assert excinfo.value.pair_count == 1
    assert excinfo.value.threshold == 0
    assert report.applied_pairs == 1


def test_legacy_config_key_migrates_with_warning(caplog) -> None:
    """The deprecated lint.co_evidential_candidate_threshold key is migrated + warned."""
    from particles.config import _migrate_legacy_keys

    raw: dict = {"lint": {"co_evidential_candidate_threshold": 0.81}}
    with caplog.at_level(logging.WARNING, logger="particles.config"):
        _migrate_legacy_keys(raw)

    assert raw["links_suggest"]["candidate_threshold"] == 0.81
    assert "co_evidential_candidate_threshold" not in raw["lint"]
    assert "deprecated" in caplog.text.lower()


def test_legacy_config_key_does_not_override_new(caplog) -> None:
    """When both keys are present, the new key wins and the old is dropped."""
    from particles.config import _migrate_legacy_keys

    raw: dict = {
        "lint": {"co_evidential_candidate_threshold": 0.81},
        "links_suggest": {"candidate_threshold": 0.95},
    }
    _migrate_legacy_keys(raw)
    assert raw["links_suggest"]["candidate_threshold"] == 0.95


@pytest.mark.asyncio
async def test_scope_particle_ids_bounds_judge_to_in_scope_pairs(
    db_session: AsyncSession,
) -> None:
    """LLM_JUDGE judges only pairs touching the scope set.

    Enumeration stays store-wide (all pairs remain in ``clusters`` /
    ``total_candidates``), so the audit can still report the store-wide total;
    only the verdict pass is bounded, keeping the ``--judge`` LLM cost scaled to
    the harvest.
    """
    subj = Subject(canonical_name="Acme Corp", asserted_by="test")
    await insert_subject(db_session, subj)
    pid_a = "00000000-0000-0000-0000-0000000000a1"
    pid_b = "00000000-0000-0000-0000-0000000000b1"
    pid_c = "00000000-0000-0000-0000-0000000000c1"
    emb_c = np.array([0.62, 0.78] + [0.0] * 382, dtype=np.float32)
    await insert_particle(db_session, _mk_particle("A.", pid_a, subj.id), embedding=_EMB_A.tolist())
    await insert_particle(db_session, _mk_particle("B.", pid_b, subj.id), embedding=_EMB_B.tolist())
    await insert_particle(db_session, _mk_particle("C.", pid_c, subj.id), embedding=emb_c.tolist())
    await db_session.commit()

    # Patch the LLM batch call to a no-op verdict map; judged candidates then
    # default to UNSURE, so a non-None verdict marks "was judged".
    with patch("particles.operations.links_suggest._judge_batch", return_value=[]):
        report = await suggest_co_evidential(
            db_session,
            mode=SuggestMode.LLM_JUDGE,
            scope_particle_ids=frozenset({pid_a}),
        )

    # Enumeration is store-wide: all three pairs are candidates.
    assert report.total_candidates == 3
    candidates = {
        frozenset({c.particle_a, c.particle_b}): c
        for cluster in report.clusters
        for c in cluster.candidates
    }
    # The two pairs touching A are judged; (B, C) — no side in scope — is not.
    assert candidates[frozenset({pid_a, pid_b})].verdict is JudgeVerdictKind.UNSURE
    assert candidates[frozenset({pid_a, pid_c})].verdict is JudgeVerdictKind.UNSURE
    assert candidates[frozenset({pid_b, pid_c})].verdict is None
    assert report.judged_pairs == 2


@pytest.mark.asyncio
async def test_scope_judge_order_is_intra_scope_pairs_first(
    db_session: AsyncSession,
) -> None:
    """under a harvest scope, LLM_JUDGE consumes pairs in two tiers.

    The mixed (harvested ↔ store) pair is deliberately MORE similar than the
    (harvested ↔ harvested) pair, yet the intra-scope pair is judged in the
    first LLM batch and the mixed pairs in a later one — so a judge pass cut
    short (circuit breaker) has verdicted the pairs a memory audit is
    about before spending on coincidental cross-store neighbours.
    """
    subj = Subject(canonical_name="Acme Corp", asserted_by="test")
    await insert_subject(db_session, subj)
    pid_h1 = "00000000-0000-0000-0000-0000000000d1"
    pid_h2 = "00000000-0000-0000-0000-0000000000d2"
    pid_s = "00000000-0000-0000-0000-0000000000d3"
    # (h1, h2) ~0.99; (h1, s) ~0.99995 — the highest-similarity pair is mixed.
    emb_h1 = np.array([1.0, 0.0] + [0.0] * 382, dtype=np.float32)
    emb_h2 = np.array([0.99, 0.141] + [0.0] * 382, dtype=np.float32)
    emb_s = np.array([0.9999, 0.0141] + [0.0] * 382, dtype=np.float32)
    await insert_particle(
        db_session, _mk_particle("H1.", pid_h1, subj.id), embedding=emb_h1.tolist()
    )
    await insert_particle(
        db_session, _mk_particle("H2.", pid_h2, subj.id), embedding=emb_h2.tolist()
    )
    await insert_particle(db_session, _mk_particle("S.", pid_s, subj.id), embedding=emb_s.tolist())
    await db_session.commit()

    batches: list[list[frozenset[str]]] = []

    def _record_batch(batch_candidates: list, content_for: dict) -> list:  # type: ignore[type-arg]
        batches.append([frozenset({c.particle_a, c.particle_b}) for c in batch_candidates])
        return []

    with patch("particles.operations.links_suggest._judge_batch", side_effect=_record_batch):
        report = await suggest_co_evidential(
            db_session,
            mode=SuggestMode.LLM_JUDGE,
            scope_particle_ids=frozenset({pid_h1, pid_h2}),
        )

    # First batch: the intra-scope pair alone, despite its lower similarity;
    # the mixed pairs ride a later batch. All three in-scope pairs are judged.
    assert batches[0] == [frozenset({pid_h1, pid_h2})]
    assert [p for batch in batches[1:] for p in batch] == [
        frozenset({pid_h1, pid_s}),
        frozenset({pid_h2, pid_s}),
    ]
    assert report.judged_pairs == 3


# --------------------------------------------------------------------------- #
# the store-wide fetch replaces the per-Subject N+1              #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_store_wide_scan_issues_one_embedding_fetch(
    db_session: AsyncSession, candidate_cache_mode: str
) -> None:
    """A store-wide scan fetches embeddings ONCE, not once per Subject.

    This loop used to issue one ``get_active_particles_with_embeddings(
    subject_id=…)`` per Subject. On the 2026-08-02 dogfood store that was 4,009
    queries costing 301.9 s of a 324 s call, and it was the single largest term
    in the 172 s curation-queue build. Guard the fix: if this
    assertion ever reads more than one call, the N+1 is back.
    """
    import particles.store.candidate_cache as cc

    await _seed_pair(db_session)
    # A second Subject, so a per-Subject implementation would fetch twice.
    other = Subject(canonical_name="Other Corp", asserted_by="test")
    await insert_subject(db_session, other)
    await insert_particle(
        db_session,
        _mk_particle("Other thing.", "00000000-0000-0000-0000-00000000000c", other.id),
        embedding=_EMB_ORTHO.tolist(),
    )
    await db_session.commit()

    real = cc.load_active_candidates
    calls: list[str | None] = []

    async def counting(session, *a, **kw):  # type: ignore[no-untyped-def]
        calls.append(kw.get("subject_id"))
        return await real(session, *a, **kw)

    with patch.object(cc, "load_active_candidates", counting):
        report = await suggest_co_evidential(db_session, mode=SuggestMode.REPORT)

    assert calls == [None], f"expected one store-wide fetch, got {len(calls)}: {calls}"
    # And the batched path still finds the pair the per-Subject one did.
    assert report.total_candidates == 1


@pytest.mark.asyncio
async def test_single_subject_scan_keeps_the_targeted_query(db_session: AsyncSession) -> None:
    """With the per-Subject scan, `--subject X` issues one targeted join.

    The batch path is for the store-wide scan; making a single-Subject lookup
    read every ACTIVE particle would trade one N+1 for a different regression.
    The cross-Subject scan reads every claim by design, since a
    partner may be filed under another Subject.
    """
    import particles.store.candidate_cache as cc
    from particles.config import get_config

    get_config().links_suggest.cross_subject = False
    subj = await _seed_pair(db_session)
    real = cc.load_active_candidates
    calls: list[str | None] = []

    async def counting(session, *a, **kw):  # type: ignore[no-untyped-def]
        calls.append(kw.get("subject_id"))
        return await real(session, *a, **kw)

    with patch.object(cc, "load_active_candidates", counting):
        report = await suggest_co_evidential(db_session, subject_id=subj.id)

    assert calls == [subj.id]
    assert report.total_candidates == 1


@pytest.mark.asyncio
async def test_judge_claim_pairs_batches_and_keeps_order() -> None:
    """The judge over bare content pairs (``reindex --estimate``).

    Pairs go ``batch_size`` to a call, verdicts come back in input order, and a
    pair the model leaves out is UNSURE.
    """
    import json as _json

    from particles.operations.links_suggest import judge_claim_pairs

    prompts: list[str] = []

    async def fake_call(prompt: str, **_: object) -> str:
        prompts.append(prompt)
        keys = [line[1:-1] for line in prompt.splitlines() if line.startswith("[")]
        # Answer every pair but the last of each call.
        return _json.dumps({key: "PARAPHRASE" for key in keys[:-1]})

    pairs = [(f"old {i}", f"new {i}") for i in range(5)]
    with patch("particles.operations._llm._llm_call", side_effect=fake_call):
        verdicts = await judge_claim_pairs(pairs, batch_size=2)
    assert len(prompts) == 3
    assert "\nold 4\n" in prompts[2] and "\nnew 4\n" in prompts[2]
    assert verdicts == [
        JudgeVerdictKind.PARAPHRASE,
        JudgeVerdictKind.UNSURE,
        JudgeVerdictKind.PARAPHRASE,
        JudgeVerdictKind.UNSURE,
        JudgeVerdictKind.UNSURE,
    ]


# --------------------------------------------------------------------------- #
# positional judge keys and a budget a verbose tokenizer cannot    #
# outrun                                                                      #
# --------------------------------------------------------------------------- #


def _worst_case_reply(pair_count: int) -> str:
    """The longest reply the judge plausibly writes: fenced, indented, all PARAPHRASE."""
    import json as _json

    from particles.operations.links_suggest import _judge_key

    body = _json.dumps({_judge_key(i): "PARAPHRASE" for i in range(pair_count)}, indent=2)
    return f"```json\n{body}\n```"


@pytest.mark.parametrize("pair_count", [1, 4, 25, 50, 100, 250])
def test_judge_budget_covers_a_token_per_byte_reply(pair_count: int) -> None:
    """The budget outlasts a reply that spends one token on every byte.

    A byte-level tokenizer never spends more than one token per ASCII byte, so
    this is the ceiling no model's tokenizer can outrun. The old ``a8+b8`` keys
    cost ``claude-haiku-5-5`` about 57 tokens an entry against a 40-per-pair
    budget; a 25-pair batch truncated and every verdict read UNSURE.
    """
    from particles.operations.links_suggest import _judge_max_tokens

    reply = _worst_case_reply(pair_count)
    assert len(reply.encode()) <= _judge_max_tokens(pair_count)


def test_judge_budget_beats_the_measured_haiku_rate_per_entry() -> None:
    """Pinned against the measurement that found the bug (phase 2).

    Haiku spent about 57 output tokens on an entry whose key was 17 characters
    of hex and a plus sign. A positional key is at most four characters below
    a thousand pairs, so a generous upper bound on the same tokenizer is the
    measured rate less the 13 key characters saved at one token each, which
    the per-pair allowance must still clear.
    """
    from particles.operations.links_suggest import _JUDGE_TOKENS_PER_PAIR

    measured_hex_entry = 57
    saved_key_chars = len("c42e15ba+cdcaa152") - len("p999")
    assert measured_hex_entry - saved_key_chars <= _JUDGE_TOKENS_PER_PAIR


@pytest.mark.parametrize(
    ("key", "index"),
    [("p0", 0), ("p24", 24), ("P7", 7), ("[p3]", 3), (" p1 ", 1), ("x1", None), ("p", None)],
)
def test_key_index_tolerates_case_and_brackets(key: str, index: int | None) -> None:
    from particles.operations.links_suggest import _key_index

    assert _key_index(key) == index


@pytest.mark.asyncio
async def test_judge_pairs_maps_positional_keys_back_in_order() -> None:
    """Reply keys map back to their pair by position; strays and gaps are None."""
    import json as _json

    from particles.operations.links_suggest import _judge_max_tokens, _judge_pairs

    reply = (
        "```json\n"
        + _json.dumps({"p2": "distinct", "P0": "PARAPHRASE", "p9": "PARAPHRASE", "p1": "maybe"})
        + "\n```"
    )
    budgets: list[int] = []

    async def fake_call(prompt: str, *, max_tokens: int, **_: object) -> str:
        budgets.append(max_tokens)
        # Security F3: each claim behind its own labelled fence, one nonce a call.
        system = _["system"]
        assert isinstance(system, str) and "PARAPHRASE" in system
        nonce = system.split('nonce="', 1)[1].split('"', 1)[0]
        assert f'[p0]\nA:\n<p0_a nonce="{nonce}">\na0\n</p0_a nonce="{nonce}">\nB:\n' in prompt
        assert f'<p3_b nonce="{nonce}">\nb3\n</p3_b nonce="{nonce}">' in prompt
        assert "PARAPHRASE" not in prompt
        return reply

    pairs = [(f"a{i}", f"b{i}") for i in range(4)]
    with patch("particles.operations._llm._llm_call", side_effect=fake_call):
        verdicts = await _judge_pairs(pairs)
    assert verdicts == [JudgeVerdictKind.PARAPHRASE, None, JudgeVerdictKind.DISTINCT, None]
    assert budgets == [_judge_max_tokens(4)]


@pytest.mark.asyncio
async def test_judge_pairs_full_batch_survives_a_verbose_reply() -> None:
    """A 25-pair batch, the ``reindex --estimate`` default, parses every verdict."""
    from particles.operations.links_suggest import _judge_pairs

    async def fake_call(prompt: str, *, max_tokens: int, **_: object) -> str:
        reply = _worst_case_reply(25)
        # Truncate as the adapter would if the budget ran out at a byte a token.
        return reply[:max_tokens]

    with patch("particles.operations._llm._llm_call", side_effect=fake_call):
        verdicts = await _judge_pairs([(f"a{i}", f"b{i}") for i in range(25)])
    assert verdicts == [JudgeVerdictKind.PARAPHRASE] * 25


# --------------------------------------------------------------------------- #
# a withholding rung, asked before the judge                       #
# --------------------------------------------------------------------------- #

_CROSSED = ("PR #284 was opened for the fix.", "PR #288 was opened for the fix.")


@pytest.mark.asyncio
async def test_withhold_leaves_a_crossed_pair_out_and_counts_it(db_session: AsyncSession) -> None:
    from particles.core.ladders import IDENTIFIER_CROSS
    from particles.core.rung_ladder import QuestionKind
    from particles.ingest.ladder_shell import rung_tally

    subj = await _seed_pair(db_session, content_a=_CROSSED[0], content_b=_CROSSED[1])
    with rung_tally() as tally:
        report = await suggest_co_evidential(
            db_session, subject_id=subj.id, withhold=IDENTIFIER_CROSS
        )

    assert report.total_candidates == 0
    assert report.clusters == []
    assert report.withheld == {"identifier_cross@1": 1}
    counts = tally.payload()[QuestionKind.DUPLICATE.value]
    assert counts["rungs"]["identifier_cross@1"] == {"different": 1}
    assert counts["settled"]["identifier_cross@1"] == {"different": 1}


@pytest.mark.asyncio
async def test_withhold_keeps_a_restatement(db_session: AsyncSession) -> None:
    from particles.core.ladders import IDENTIFIER_CROSS

    subj = await _seed_pair(db_session)
    report = await suggest_co_evidential(db_session, subject_id=subj.id, withhold=IDENTIFIER_CROSS)

    assert report.total_candidates == 1
    assert report.withheld == {"identifier_cross@1": 0}


@pytest.mark.asyncio
async def test_the_judge_is_not_asked_about_a_withheld_pair(db_session: AsyncSession) -> None:
    from particles.core.ladders import IDENTIFIER_CROSS

    subj = await _seed_pair(db_session, content_a=_CROSSED[0], content_b=_CROSSED[1])
    with patch("particles.operations._llm._llm_call", return_value="{}") as mock_llm:
        report = await suggest_co_evidential(
            db_session, subject_id=subj.id, mode=SuggestMode.LLM_JUDGE, withhold=IDENTIFIER_CROSS
        )

    mock_llm.assert_not_called()
    assert report.judged_pairs == 0


@pytest.mark.asyncio
async def test_without_a_rung_the_finder_reports_the_crossed_pair(
    db_session: AsyncSession,
) -> None:
    subj = await _seed_pair(db_session, content_a=_CROSSED[0], content_b=_CROSSED[1])
    report = await suggest_co_evidential(db_session, subject_id=subj.id)

    assert report.total_candidates == 1
    assert report.withheld == {}


@pytest.mark.asyncio
async def test_withhold_refuses_a_rung_it_cannot_run(db_session: AsyncSession) -> None:
    from particles.core.rung_ladder import CostClass, DuplicateVerdict, Rung

    model_rung: Rung[tuple[str, str], DuplicateVerdict] = Rung(
        name="judge", version="x", cost=CostClass.MODEL
    )
    with pytest.raises(ValueError, match="pure or local rung"):
        await suggest_co_evidential(db_session, withhold=model_rung)


# --------------------------------------------------------------------------- #
# the Subject is not a candidacy rule                              #
# --------------------------------------------------------------------------- #


async def _seed_split_pair(
    session: AsyncSession,
    *,
    content_a: str = "The store lives at /data/particles.db.",
    content_b: str = "The particles database is at /data/particles.db.",
) -> tuple[Subject, Subject]:
    """Two near-identical claims extraction filed under two different Subjects."""
    one = Subject(canonical_name="particles.db", asserted_by="test")
    two = Subject(canonical_name="particles-engine-py", asserted_by="test")
    await insert_subject(session, one)
    await insert_subject(session, two)
    await insert_particle(
        session, _mk_particle(content_a, _PID_A, one.id), embedding=_EMB_A.tolist()
    )
    await insert_particle(
        session, _mk_particle(content_b, _PID_B, two.id), embedding=_EMB_B.tolist()
    )
    await session.commit()
    return one, two


@pytest.mark.asyncio
async def test_a_pair_on_disjoint_subjects_is_a_cross_subject_candidate(
    db_session: AsyncSession,
) -> None:
    await _seed_split_pair(db_session)

    report = await suggest_co_evidential(db_session)

    assert report.total_candidates == 1
    [cluster] = report.clusters
    assert cluster.subject_id is None
    [pair] = cluster.candidates
    assert {pair.particle_a, pair.particle_b} == {_PID_A, _PID_B}
    assert pair.cross_subject is True


@pytest.mark.asyncio
async def test_a_crossed_pair_on_disjoint_subjects_is_withheld(db_session: AsyncSession) -> None:
    from particles.core.ladders import IDENTIFIER_CROSS

    await _seed_split_pair(db_session, content_a=_CROSSED[0], content_b=_CROSSED[1])

    report = await suggest_co_evidential(db_session, withhold=IDENTIFIER_CROSS)

    assert report.total_candidates == 0
    assert report.withheld == {"identifier_cross@1": 1}


@pytest.mark.asyncio
async def test_the_off_switch_restores_the_per_subject_scan(db_session: AsyncSession) -> None:
    from particles.config import get_config

    get_config().links_suggest.cross_subject = False
    await _seed_split_pair(db_session)

    report = await suggest_co_evidential(db_session)

    assert report.total_candidates == 0


@pytest.mark.asyncio
async def test_a_shared_subject_pair_is_reported_under_it(db_session: AsyncSession) -> None:
    subj = await _seed_pair(db_session)

    report = await suggest_co_evidential(db_session)

    [cluster] = report.clusters
    assert cluster.subject_id == subj.id
    assert cluster.subject_name == "Acme Corp"
    assert cluster.candidates[0].cross_subject is False


@pytest.mark.asyncio
async def test_a_subject_scan_keeps_a_pair_with_one_side_in_it(db_session: AsyncSession) -> None:
    one, two = await _seed_split_pair(db_session)

    for sid in (one.id, two.id):
        report = await suggest_co_evidential(db_session, subject_id=sid)
        assert report.total_candidates == 1
        assert report.clusters[0].subject_id is None
        assert report.clusters[0].candidates[0].cross_subject is True


@pytest.mark.asyncio
async def test_a_subject_scan_leaves_out_pairs_with_no_side_in_it(
    db_session: AsyncSession,
) -> None:
    await _seed_split_pair(db_session)
    third = Subject(canonical_name="Unrelated", asserted_by="test")
    await insert_subject(db_session, third)
    await db_session.commit()

    report = await suggest_co_evidential(db_session, subject_id=third.id)

    assert report.total_candidates == 0


@pytest.mark.asyncio
async def test_a_subjectless_claim_is_paired(db_session: AsyncSession) -> None:
    subj = Subject(canonical_name="particles.db", asserted_by="test")
    await insert_subject(db_session, subj)
    await insert_particle(
        db_session,
        _mk_particle("The store lives at /data/particles.db.", _PID_A, subj.id),
        embedding=_EMB_A.tolist(),
    )
    loose = _mk_particle("The particles database is at /data/particles.db.", _PID_B, subj.id)
    loose = loose.model_copy(update={"subject_ids": []})
    await insert_particle(db_session, loose, embedding=_EMB_B.tolist())
    await db_session.commit()

    report = await suggest_co_evidential(db_session)

    assert report.total_candidates == 1
    assert report.clusters[0].candidates[0].cross_subject is True


@pytest.mark.asyncio
async def test_apply_leaves_a_cross_subject_pair_unlinked(db_session: AsyncSession) -> None:
    """such a pair reaches the curator through a card only, unjudged."""
    await _seed_split_pair(db_session)

    with patch("particles.operations._llm._llm_call", return_value='{"p0": "PARAPHRASE"}') as judge:
        report = await suggest_co_evidential(db_session, mode=SuggestMode.APPLY)

    judge.assert_not_called()
    assert report.clusters[0].candidates[0].verdict is None
    assert report.judged_pairs == 0
    assert report.applied_pairs == 0
    assert await get_co_evidential_group(db_session, _PID_A) == {_PID_A}
    assert any("share no Subject" in w for w in report.warnings)


@pytest.mark.asyncio
async def test_a_fan_out_warning_reaches_the_report(db_session: AsyncSession) -> None:
    from particles.config import get_config

    get_config().links_suggest.max_cluster_size = 1
    subj = await _seed_pair(db_session)

    with patch("particles.operations.links_suggest._judge_batch", return_value=[]):
        report = await suggest_co_evidential(
            db_session, subject_id=subj.id, mode=SuggestMode.LLM_JUDGE
        )

    assert any("fanned out" in w for w in report.warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", [0.0, -1.0, 0.49, 1.01])
async def test_a_threshold_outside_the_request_bounds_is_refused(
    db_session: AsyncSession, threshold: float
) -> None:
    """a low threshold would return most pairs in the store."""
    from particles.operations.links_suggest import ThresholdOutOfRange

    await _seed_split_pair(db_session)
    with pytest.raises(ThresholdOutOfRange):
        await suggest_co_evidential(db_session, threshold=threshold)


@pytest.mark.asyncio
async def test_the_scan_stops_at_max_pairs_and_says_so(db_session: AsyncSession) -> None:
    """one request materialises at most ``max_pairs`` pairs."""
    from particles.config import get_config

    await _seed_split_pair(db_session)
    get_config().links_suggest.max_pairs = 1
    report = await suggest_co_evidential(db_session, threshold=0.5)
    assert report.total_candidates <= 1
    assert any("links_suggest.max_pairs" in w for w in report.warnings)


def test_the_judge_budget_reads_shared_subject_pairs_first() -> None:
    """one request judges at most ``max_judged_pairs`` pairs."""
    from particles.operations.links_suggest import _within_judge_budget

    def cand(a: str, b: str, *, crossed: bool = False) -> CoEvidentialCandidate:
        return CoEvidentialCandidate(
            particle_a=a, particle_b=b, similarity=0.95, cross_subject=crossed
        )

    crossed = CandidateCluster(
        subject_id=None, subject_name=None, candidates=[cand("x1", "x2", crossed=True)]
    )
    shared = CandidateCluster(
        subject_id="s", subject_name="S", candidates=[cand("a", "b"), cand("c", "d")]
    )
    warnings: list[str] = []
    kept = _within_judge_budget([crossed, shared], 2, warnings)
    assert [c.subject_id for c in kept] == ["s"]
    assert sum(len(c.candidates) for c in kept) == 2
    assert any("max_judged_pairs" in w for w in warnings)


@pytest.mark.asyncio
async def test_a_zero_judge_budget_calls_no_model(db_session: AsyncSession) -> None:
    """the budget bounds the provider calls, whatever the scan found."""
    from particles.config import get_config

    await _seed_split_pair(db_session)
    get_config().links_suggest.max_judged_pairs = 0
    with patch("particles.operations._llm._llm_call", return_value="{}") as judge:
        report = await suggest_co_evidential(db_session, mode=SuggestMode.LLM_JUDGE)
    judge.assert_not_called()
    assert report.judged_pairs == 0
    assert report.total_candidates == 1
    assert any("max_judged_pairs" in w for w in report.warnings)
