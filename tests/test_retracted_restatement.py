# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The retracted-restatement finding and its curation card.

The pure half pins the record-naming rule and the pair rungs; the shell half
pins the cosine gate and both withholds on synthetic vectors, the stamp
guard, the anchor cap, the before/after wording, and the card's gestures.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.observer_scope import BeliefScope
from particles.core.retracted_restatement import (
    PairOutcome,
    decide_pair,
    names_a_record,
)
from particles.core.schema import (
    AssertionModality,
    Confidence,
    ExtractionStatus,
    LintFinding,
    Mutability,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.corpus.deposit import deposit_text_versioned
from particles.corpus.store import update_extraction_status
from particles.operations.curation.cards import (
    VERBATIM_RESTATEMENT_QUESTION,
    CardKind,
    CurationCard,
    describe_gesture,
    restatement_scope_note,
    restatement_source_note,
)
from particles.operations.curation.collect import cards_from_findings
from particles.operations.curation.session import (
    _restatement_source_note,
    _take_live_cards,
    apply_gesture,
)
from particles.operations.curation.suppression import suppressed_keys
from particles.operations.lint import run_lint
from particles.operations.lint.retracted_restatement import (
    check_retracted_restatements,
    restatement_detail,
)
from particles.store.event_store import (
    EventRefKind,
    OperatorEventType,
    list_events,
    record_event,
)
from particles.store.particle_store import (
    ParticleRow,
    get_particle,
    insert_particle,
    update_particle_status,
)

# --- The pure rules ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Particle `p-20a27e4a` claims that pre-commit is found by prefixing PATH.",
        "The belief 2be65615-c6bd-4436-9e6a-83335652cd45 says the hook failed.",
        "particle 20a27e4a states the commit was signed.",
    ],
)
def test_a_claim_naming_a_particle_is_about_a_record(text: str) -> None:
    assert names_a_record(text)


@pytest.mark.parametrize(
    "text",
    [
        "Commands need the DEVELOPER_DIR prefix.",
        "The p-value was below 0.05.",
        "The importer wrote particles 120000 times faster.",
        "Particles keeps beliefs with their sources.",
    ],
)
def test_an_ordinary_claim_names_no_record(text: str) -> None:
    assert not names_a_record(text)


def test_a_verbatim_copy_is_reported_by_the_duplicate_key() -> None:
    decision = decide_pair(
        "Commands need the DEVELOPER_DIR prefix.", "Commands need the DEVELOPER_DIR prefix."
    )
    assert decision.outcome is PairOutcome.REPORT
    assert decision.decided_by == "duplicate_key@2"


def test_crossed_identifiers_withhold_the_pair() -> None:
    decision = decide_pair(
        "Build 189 was implemented in PR #224.", "Build 230 was implemented and pushed as PR #341."
    )
    assert decision.outcome is PairOutcome.WITHHELD_IDENTIFIER_CROSS
    assert decision.decided_by == "identifier_cross@1"


def test_a_reworded_copy_is_reported_with_no_rung() -> None:
    decision = decide_pair(
        "A backgrounded git commit passes all pre-commit hooks.",
        "A git commit run in the background passes every pre-commit hook.",
    )
    assert decision == decision.__class__(PairOutcome.REPORT, None)


def test_the_detail_says_which_side_of_the_retraction_the_belief_was_stated() -> None:
    when = datetime(2026, 9, 19, 12, tzinfo=UTC)
    after = _particle("x", asserted_at=when + timedelta(days=30))
    before = _particle("x", asserted_at=when - timedelta(days=30))
    text = restatement_detail(after, "the claim", when, "wrong after the licence")
    assert text == (
        "Restates a claim the operator retracted on 2026-09-19: “the claim” "
        "(stated after the retraction). Retracted because: wrong after the licence"
    )
    assert restatement_detail(before, "the claim", when, None).endswith(
        "(stated before it, and not retracted with it)"
    )
    assert restatement_detail(before, "the claim", None, None) == (
        "Restates a claim the operator retracted: “the claim”"
    )


def test_the_scope_note_names_where_the_retracted_claim_came_from() -> None:
    a = BeliefScope(keys=frozenset({"alpha"}))
    b = BeliefScope(keys=frozenset({"beta"}))
    assert restatement_scope_note(copy=a, retracted=a) is None
    assert restatement_scope_note(copy=a, retracted=b) == (
        "The retracted claim came from project beta; this belief is in view for project "
        "alpha. A claim retracted in one project may still hold in another."
    )


def test_no_scope_note_when_the_retracted_claim_is_in_view_for_no_project() -> None:
    # A lapsed or unattributed retracted claim says nothing about where the
    # retraction applied, so the note gives the operator no reason to hesitate.
    copy = BeliefScope(keys=frozenset({"alpha"}))
    assert restatement_scope_note(copy=copy, retracted=BeliefScope(lapsed=True)) is None
    assert restatement_scope_note(copy=copy, retracted=BeliefScope()) is None


# --- The finder over a store ------------------------------------------------------


def _vec(*xs: float) -> list[float]:
    v = np.asarray(xs, dtype=np.float32)
    return (v / np.linalg.norm(v)).tolist()  # type: ignore[no-any-return]


#: The retracted claim's direction, a copy at cosine ~0.995, and an unrelated one.
ANCHOR = _vec(1, 0, 0, 0)
NEAR = _vec(1, 0.1, 0, 0)
FAR = _vec(0, 1, 0, 0)


def _particle(content: str, **fields: Any) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        **fields,
    )


async def _belief(
    session: AsyncSession, content: str, vector: list[float], **fields: Any
) -> Particle:
    p = _particle(content, **fields)
    await insert_particle(session, p, vector)
    return p


async def _retracted(
    session: AsyncSession,
    content: str,
    vector: list[float] = ANCHOR,
    *,
    reason: str | None = "it was wrong",
    status_reason: StatusReason = StatusReason.EXPLICIT_RETRACTION,
) -> Particle:
    p = await _belief(session, content, vector)
    await update_particle_status(session, p.id, Status.RETRACTED, status_reason)
    if status_reason is StatusReason.EXPLICIT_RETRACTION:
        await record_event(
            session,
            actor="test",
            event_type=OperatorEventType.PARTICLE_RETRACTED,
            reason=reason,
            refs=[(EventRefKind.PARTICLE, p.id)],
        )
    await session.flush()
    return p


def _later() -> datetime:
    return datetime.now(UTC) + timedelta(days=1)


async def test_a_near_copy_is_flagged_and_a_far_belief_is_not(db_session: AsyncSession) -> None:
    anchor = await _retracted(db_session, "Commands need the DEVELOPER_DIR prefix.")
    copy = await _belief(
        db_session, "Shell commands need DEVELOPER_DIR set first.", NEAR, asserted_at=_later()
    )
    await _belief(db_session, "The suite takes four minutes.", FAR)

    findings, check = await check_retracted_restatements(db_session)

    assert [f.particle_id for f in findings] == [copy.id]
    f = findings[0]
    assert f.finding_type == "RETRACTED_RESTATEMENT"
    assert f.severity == "WARNING"
    assert f.retracted_id == anchor.id
    assert f.particle_content == copy.content
    assert f.similarity == pytest.approx(0.995, abs=1e-3)
    assert f.decided_by is None
    assert "(stated after the retraction)" in f.detail
    assert f.detail.endswith("Retracted because: it was wrong")
    assert f.recommended_action is not None and copy.id in f.recommended_action
    assert (check.anchors, check.flagged, check.withheld) == (1, 1, [])


async def test_a_verbatim_copy_carries_the_duplicate_key(db_session: AsyncSession) -> None:
    await _retracted(db_session, "Commands need the DEVELOPER_DIR prefix.")
    await _belief(db_session, "Commands need the DEVELOPER_DIR prefix.", NEAR)
    findings, _ = await check_retracted_restatements(db_session)
    assert [f.decided_by for f in findings] == ["duplicate_key@2"]


async def test_nothing_is_compared_against_a_source_retraction(db_session: AsyncSession) -> None:
    await _retracted(
        db_session, "Commands need the prefix.", status_reason=StatusReason.SOURCE_RETRACTED
    )
    await _belief(db_session, "Commands need the prefix set.", NEAR)
    findings, check = await check_retracted_restatements(db_session)
    assert findings == [] and check.anchors == 0


async def test_a_belief_that_is_not_truth_apt_is_not_a_candidate(db_session: AsyncSession) -> None:
    await _retracted(db_session, "Commands need the prefix.")
    await _belief(
        db_session,
        "I find the prefix annoying.",
        NEAR,
        assertion_modality=AssertionModality.EVALUATIVE,
    )
    findings, _ = await check_retracted_restatements(db_session)
    assert findings == []


async def test_both_withholds_are_counted_and_listed(db_session: AsyncSession) -> None:
    await _retracted(db_session, "Build 230 was implemented and pushed as PR #341.")
    crossed = await _belief(db_session, "Build 189 was implemented in PR #224.", NEAR)
    record = await _belief(
        db_session, "Particle `p-20a27e4a` claims Build 230 shipped as PR #341.", NEAR
    )

    findings, check = await check_retracted_restatements(db_session)

    assert findings == []
    assert check.withheld_counts == {"identifier_cross": 1, "names_a_record": 1}
    by_withhold = {w.withhold: w.particle_id for w in check.withheld}
    assert by_withhold == {"identifier_cross": crossed.id, "names_a_record": record.id}


async def test_the_closest_anchor_not_withheld_is_the_one_reported(
    db_session: AsyncSession,
) -> None:
    await _retracted(db_session, "Build 230 was implemented as PR #341.", _vec(1, 0.05, 0, 0))
    second = await _retracted(db_session, "Build 189 was implemented.", _vec(1, 0.2, 0, 0))
    copy = await _belief(db_session, "Build 189 was implemented in PR #224.", NEAR)

    findings, check = await check_retracted_restatements(db_session)

    assert [(f.particle_id, f.retracted_id) for f in findings] == [(copy.id, second.id)]
    assert check.withheld_counts == {"identifier_cross": 1}


async def test_vectors_under_another_model_are_skipped_and_counted(
    db_session: AsyncSession,
) -> None:
    other = await _retracted(db_session, "Commands need the prefix.")
    stale = await _belief(db_session, "Commands need the prefix set.", NEAR)
    await db_session.execute(
        update(ParticleRow)
        .where(ParticleRow.id.in_([other.id, stale.id]))
        .values(embedding_model_id="some-other-model")
    )
    await db_session.flush()

    findings, check = await check_retracted_restatements(db_session)

    assert findings == []
    assert (check.anchors, check.anchors_other_model) == (0, 1)

    await _retracted(db_session, "Commands need the prefix, again.")
    _, check = await check_retracted_restatements(db_session)
    assert (check.anchors, check.active_other_model) == (1, 1)


async def test_the_anchor_cap_keeps_the_newest_retractions_and_says_so(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = await _retracted(db_session, "The suite takes four minutes.", FAR)
    new = await _retracted(db_session, "Commands need the prefix.")
    await db_session.execute(
        update(ParticleRow)
        .where(ParticleRow.id == old.id)
        .values(retired_at=datetime.now(UTC) - timedelta(days=10))
    )
    await _belief(db_session, "The suite takes four whole minutes.", FAR)
    await _belief(db_session, "Commands need the prefix set.", NEAR)
    monkeypatch.setattr(get_config().lint, "max_retraction_anchors", 1)

    findings, check = await check_retracted_restatements(db_session)

    assert [f.retracted_id for f in findings] == [new.id]
    assert (check.anchors, check.anchors_left_out) == (1, 1)
    assert check.oldest_anchor_retracted_at is not None


async def test_lint_reports_the_finding_and_the_check(db_session: AsyncSession) -> None:
    await _retracted(db_session, "Commands need the prefix.")
    await _belief(db_session, "Commands need the prefix set.", NEAR)
    report = await run_lint(db_session, semantic=False)
    assert report.summary.get("RETRACTED_RESTATEMENT") == 1
    assert report.retracted_restatement_check is not None
    assert report.retracted_restatement_check.flagged == 1


# --- The curation card ---------------------------------------------------------------


def _finding(copy_id: str, anchor_id: str) -> LintFinding:
    return LintFinding(
        particle_id=copy_id,
        finding_type="RETRACTED_RESTATEMENT",
        severity="WARNING",
        detail="Restates a claim the operator retracted",
        retracted_id=anchor_id,
        similarity=0.95,
    )


def test_the_card_holds_the_pair_in_order_and_round_trips_its_key() -> None:
    [card] = cards_from_findings([_finding("b-copy", "a-anchor")])
    assert card.kind is CardKind.RETRACTED_RESTATEMENT
    assert card.particle_ids == ["b-copy", "a-anchor"]
    assert card.key == "retracted_restatement:b-copy|a-anchor"
    assert card.diagnostic.startswith("Similarity 0.950. Restates")
    assert card.suggested_gestures == ["retract", "dismiss", "snooze"]
    assert CurationCard.from_key(card.key).particle_ids == ["b-copy", "a-anchor"]
    with pytest.raises(ValueError):
        CurationCard.from_key("retracted_restatement:only-one")


def test_a_verbatim_copy_asks_whether_the_retraction_holds_not_whether_it_is_the_same() -> None:
    # duplicate_key already said SAME, so "is it the same claim?" has one answer.
    verbatim = _finding("b-copy", "a-anchor").model_copy(update={"decided_by": "duplicate_key@2"})
    [card] = cards_from_findings([verbatim])
    assert card.restates_verbatim is True
    assert card.question == VERBATIM_RESTATEMENT_QUESTION
    assert "question" in card.model_dump()

    [reworded] = cards_from_findings([_finding("b-copy", "a-anchor")])
    assert reworded.restates_verbatim is False
    assert reworded.question.endswith("Is it the same claim?")

    other = _finding("b-copy", "a-anchor").model_copy(update={"decided_by": "not a stamp"})
    assert cards_from_findings([other])[0].restates_verbatim is False


def test_the_source_note_names_the_sources_and_counts_past_three() -> None:
    assert restatement_source_note([]) is None
    one = restatement_source_note(["file:///m/MEMORY.md"])
    assert one == (
        "Its source still states the claim: file:///m/MEMORY.md. Retracting the belief "
        "does not change that source, and a later change to it can extract the claim again."
    )
    two = restatement_source_note(["file:///a", "file:///b"])
    assert two is not None and two.startswith(
        "Its sources still state the claim: file:///a and file:///b."
    )
    five = restatement_source_note([f"file:///{c}" for c in "abcde"])
    assert five is not None and "file:///a, file:///b, file:///c and 2 more." in five


async def _sourced(
    session: AsyncSession, text: str, uri: str, mutability: Mutability
) -> tuple[Particle, str]:
    entry_id, snapshot_id, _ = await deposit_text_versioned(
        session, text=text, uri_r=uri, source_type="LOCAL_MARKDOWN", mutability=mutability
    )
    ref = ProvenanceRef(
        type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id=snapshot_id
    )
    copy = await _belief(session, "Commands need the prefix.", NEAR, provenance=[ref])
    return copy, entry_id


async def test_the_source_note_reads_the_changeable_sources_that_state_the_copy_now(
    db_session: AsyncSession,
) -> None:
    copy, _ = await _sourced(
        db_session, "Commands need the prefix.", "file:///m/MEMORY.md", Mutability.MUTABLE
    )
    note = await _restatement_source_note(db_session, copy)
    assert note is not None and note.startswith(
        "Its source still states the claim: file:///m/MEMORY.md."
    )
    assert await _restatement_source_note(db_session, None) is None


async def test_no_source_note_for_a_source_that_cannot_change(db_session: AsyncSession) -> None:
    # Nothing re-extracts a stable source, so there is nothing to edit.
    copy, _ = await _sourced(
        db_session, "Commands need the prefix.", "file:///archive/page.md", Mutability.STABLE
    )
    assert await _restatement_source_note(db_session, copy) is None


async def test_no_source_note_once_the_source_no_longer_states_the_copy(
    db_session: AsyncSession,
) -> None:
    # The copy cites the first generation; the source's current one dropped
    # the claim, so naming it would send the operator to the wrong place.
    copy, _ = await _sourced(
        db_session, "Commands need the prefix.", "file:///m/MEMORY.md", Mutability.MUTABLE
    )
    _, newer, _ = await deposit_text_versioned(
        db_session,
        text="Something else entirely.",
        uri_r="file:///m/MEMORY.md",
        source_type="LOCAL_MARKDOWN",
        mutability=Mutability.MUTABLE,
    )
    await update_extraction_status(db_session, newer, ExtractionStatus.COMPLETE)
    assert await _restatement_source_note(db_session, copy) is None


def test_the_cli_dismiss_help_follows_the_verbatim_question() -> None:
    verbatim = _finding("b-copy", "a-anchor").model_copy(update={"decided_by": "duplicate_key@2"})
    [card] = cards_from_findings([verbatim])
    assert describe_gesture(card, "dismiss", snooze_days=7).startswith(
        "The retraction does not apply to this copy"
    )
    [reworded] = cards_from_findings([_finding("b-copy", "a-anchor")])
    assert describe_gesture(reworded, "dismiss", snooze_days=7).startswith(
        "It is a different claim"
    )


async def _card(session: AsyncSession) -> tuple[CurationCard, Particle, Particle]:
    anchor = await _retracted(session, "Commands need the prefix.")
    copy = await _belief(session, "Commands need the prefix set.", NEAR)
    findings, _ = await check_retracted_restatements(session)
    [card] = cards_from_findings(findings)
    return card, copy, anchor


async def test_retract_retracts_the_copy_naming_the_claim_it_restates(
    db_session: AsyncSession,
) -> None:
    card, copy, anchor = await _card(db_session)
    assert await _take_live_cards(db_session, [card], 5) == [card]

    await apply_gesture(db_session, CurationCard.from_key(card.key), "retract", actor="test")

    retracted = await get_particle(db_session, copy.id)
    assert retracted is not None and retracted.status is Status.RETRACTED
    [event] = await list_events(
        db_session,
        ref_kind=EventRefKind.PARTICLE,
        ref_id=copy.id,
        event_type=OperatorEventType.PARTICLE_RETRACTED,
    )
    assert event.reason == f"restates {anchor.id}"
    assert await _take_live_cards(db_session, [card], 5) == []


async def test_dismiss_hides_the_pair_for_good(db_session: AsyncSession) -> None:
    card, copy, _ = await _card(db_session)
    await apply_gesture(db_session, CurationCard.from_key(card.key), "dismiss", actor="test")
    assert card.key in await suppressed_keys(db_session)
    still = await get_particle(db_session, copy.id)
    assert still is not None and still.status is Status.ACTIVE


async def test_snooze_hides_the_card_for_a_while(db_session: AsyncSession) -> None:
    card, _, _ = await _card(db_session)
    await apply_gesture(db_session, CurationCard.from_key(card.key), "snooze", actor="test", days=3)
    assert card.key in await suppressed_keys(db_session)
