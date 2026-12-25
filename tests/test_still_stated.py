# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The cascade keeps a claim the new text still states.

A reading of an edited ``MUTABLE`` note can leave out a fact the note still
states, and the generation cascade then retires it. These tests pin the pure
rule of ``still_stated@1`` on authored text, the selection of the claims it is
asked of, the shadow period (verdicts recorded, the pass writing what it wrote
before), the carry once the stamp is admitted, the re-ask at the next
generation, and the labelling sheet. No test calls a model.
"""

from __future__ import annotations

import csv
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from particles.config import get_config
from particles.core.conflict_resolution import SlotVerdict
from particles.core.duplicate_key import content_hash
from particles.core.ladders import STILL_STATED, still_stated_ladder
from particles.core.probe_verdict import LabelSet, owner_key, owner_verdict
from particles.core.rung_ladder import WRITE_BAR, CostClass, QuestionKind, StatedVerdict, settle
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.status import Status, StatusReason
from particles.core.still_stated import (
    MAX_WINDOWS,
    STILL_STATED_KEY,
    WINDOW,
    StatedAbstain,
    StatedInput,
    anchors,
    carried_before,
    enough_anchors,
    read_statement,
)
from particles.extraction.general import CandidateParticle, ExtractionResult
from particles.ingest.ladder_shell import rung_tally
from particles.ingest.pipeline import SnapshotOutcome
from particles.ingest.second_reading import ProbeVerdict
from particles.ingest.still_stated import STILL_STATED as KEPT_NOTE
from particles.ingest.still_stated import (
    STILL_STATED_SHADOW,
    StillStatedOutcome,
    select_asked,
    still_stated_notes,
)
from particles.operations.owner_labels import declared_bar, read_sheet
from particles.operations.still_stated_sheet import SHEET_COLUMNS, draw_sheet, headings_above

T0 = datetime(2026, 6, 1, tzinfo=UTC)
STAMP = "still_stated@1"

PORT = "The engine listens on port `8100` inside the container `particles-engine-1`."
PORT_LINE = "The engine listens on port `8100` inside the container `particles-engine-1` today."
BACKUP = "Backups run under RFC 9110 every 24 hours."
LOCK = "The gate lock lives at `~/.particles/locks/laptop-gate.lock`."


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


class TestAnchors:
    def test_code_spans_named_numbers_and_figures_are_anchors(self) -> None:
        found = anchors("Per RFC 9110 the `particles-data` volume holds 3 copies for 24 hours.")
        assert set(found) == {"particles-data", "RFC 9110", "9110", "24"}

    def test_a_code_span_under_three_characters_is_not_an_anchor(self) -> None:
        assert anchors("Pass `-s` when committing.") == ()

    def test_a_figure_inside_a_code_span_is_not_counted_twice(self) -> None:
        assert anchors("Run `port 8100` first.") == ("port 8100",)

    @pytest.mark.parametrize(
        ("found", "enough"),
        [
            (("8100", "particles-engine-1"), True),
            (("particles-engine-1",), True),
            (("consolidation",), False),  # one ordinary word matches wherever it is used
            (("v1.2",), False),  # too short to stand alone
            ((), False),
        ],
    )
    def test_two_anchors_or_one_distinctive_one(self, found: tuple[str, ...], enough: bool) -> None:
        assert enough_anchors(found) is enough


class TestReadStatement:
    def test_a_claim_the_text_states_is_stated(self) -> None:
        text = f"# Engine\n\n{PORT_LINE}\n\nNothing else."
        reading = read_statement(PORT, text)
        assert reading.stated and reading.abstain is None
        assert reading.match is not None
        assert PORT_LINE in text[reading.match.start : reading.match.end]

    def test_a_claim_with_no_anchor_abstains(self) -> None:
        reading = read_statement("The owner prefers short replies.", "The owner prefers short.")
        assert not reading.stated and reading.abstain is StatedAbstain.NO_ANCHOR

    def test_a_changed_figure_is_not_stated(self) -> None:
        reading = read_statement(PORT, PORT_LINE.replace("8100", "8200"))
        assert reading.abstain is StatedAbstain.NOT_FOUND

    def test_anchors_farther_apart_than_the_window_are_not_stated(self) -> None:
        text = "port `8100` is open. " + "filler words. " * (WINDOW // 5) + "`particles-engine-1`"
        assert read_statement(PORT, text).abstain is StatedAbstain.NOT_FOUND

    @pytest.mark.parametrize(("repeats", "stated"), [(MAX_WINDOWS - 1, True), (MAX_WINDOWS, False)])
    def test_only_the_first_occurrences_of_the_rarest_anchor_are_read(
        self, repeats: int, stated: bool
    ) -> None:
        # Each unit names both anchors with none of the claim's words near, and
        # is wider than a window, so only a window on the last line can match.
        unit = "`8100` `particles-engine-1` " + "zzz. " * (WINDOW // 2)
        reading = read_statement(PORT, unit * repeats + PORT_LINE)
        assert reading.stated is stated
        if not stated:
            assert reading.abstain is StatedAbstain.NOT_FOUND

    def test_anchors_without_the_claims_words_are_not_stated(self) -> None:
        text = "See `8100` and `particles-engine-1` in the table below."
        assert read_statement(PORT, text).abstain is StatedAbstain.NOT_FOUND

    def test_the_window_holding_most_of_the_claim_is_returned(self) -> None:
        early = "The engine uses `8100` inside `particles-engine-1`, the container."
        text = early + " " + "x " * WINDOW * 2 + PORT_LINE
        match = read_statement(PORT, text).match
        assert match is not None and match.share == 1.0
        assert match.start > len(early)

    def test_a_negation_that_keeps_every_anchor_still_reads_stated(self) -> None:
        """The exposure version 1 accepts: no anchor changed."""
        text = PORT_LINE.replace("listens", "no longer listens")
        assert read_statement(PORT, text).stated


class TestLadder:
    def test_the_rung_is_pure_and_shadow_on_the_write_bar(self) -> None:
        assert str(STILL_STATED.stamp) == STAMP
        assert STILL_STATED.cost is CostClass.PURE
        assert STILL_STATED.shadow and STILL_STATED.bar is WRITE_BAR
        assert declared_bar(STAMP) is WRITE_BAR

    def test_in_shadow_a_stated_verdict_is_recorded_and_not_returned(self) -> None:
        settled = settle(still_stated_ladder(), StatedInput(PORT, PORT_LINE))
        assert settled.verdict is StatedVerdict.ABSTAIN and settled.decided_by is None
        assert [(str(s), v) for s, v in settled.shadow] == [(STAMP, StatedVerdict.STATED)]

    def test_an_admitted_stamp_returns_its_verdict(self) -> None:
        ladder = still_stated_ladder(frozenset({STAMP}))
        settled = settle(ladder, StatedInput(PORT, PORT_LINE))
        assert settled.verdict is StatedVerdict.STATED and str(settled.decided_by) == STAMP

    def test_another_versions_stamp_admits_nothing(self) -> None:
        settled = settle(
            still_stated_ladder(frozenset({"still_stated@2"})), StatedInput(PORT, PORT_LINE)
        )
        assert settled.verdict is StatedVerdict.ABSTAIN

    def test_a_miss_abstains_and_never_answers_not_stated(self) -> None:
        ladder = still_stated_ladder(frozenset({STAMP}))
        for text in ("", "Unrelated prose.", PORT_LINE.replace("8100", "8200")):
            assert settle(ladder, StatedInput(PORT, text)).verdict is StatedVerdict.ABSTAIN


class TestOwnerLabels:
    def test_unsure_counts_as_a_no(self) -> None:
        assert owner_verdict(QuestionKind.STATED, "yes") == "stated"
        assert owner_verdict(QuestionKind.STATED, "no") == "not_stated"
        assert owner_verdict(QuestionKind.STATED, "unsure") == "not_stated"

    def test_the_label_key_is_directional(self) -> None:
        key = owner_key(QuestionKind.STATED, "zz claim", "aa passage")
        assert key == (content_hash("zz claim"), content_hash("aa passage"))

    def test_headings_above_a_match(self) -> None:
        text = "# Top\n\n## First\n\nbody\n\n## Second\n\n### Deep\n\nhere\n\n## Third\n"
        assert headings_above(text, text.index("here")) == "Top > Second > Deep"
        assert headings_above(text, 0) == ""


# ---------------------------------------------------------------------------
# Which claims are asked
# ---------------------------------------------------------------------------


def _vec(*values: float) -> Any:
    out = np.zeros(4, dtype=np.float32)
    out[: len(values)] = values
    return out / np.linalg.norm(out)


def _claim(content: str, properties: dict[str, Any] | None = None) -> Particle:
    return Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.8),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        status=Status.ACTIVE,
        asserted_by="test",
        asserted_at=T0,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id="E", snapshot_id="v1")
        ],
        properties=properties,
    )


class TestSelectAsked:
    def test_a_claim_with_nothing_near_is_asked(self) -> None:
        x = _claim(PORT)
        asked, skipped = select_asked(
            [x], {x.id: _vec(1, 0)}, [_vec(0, 1)], floor=0.7, spoken_against=()
        )
        assert asked == [x] and skipped == 0

    def test_a_claim_with_a_near_candidate_is_the_restatement_matchs(self) -> None:
        x = _claim(PORT)
        asked, skipped = select_asked(
            [x], {x.id: _vec(1, 0)}, [_vec(0, 1), _vec(1, 0.2)], floor=0.7, spoken_against=()
        )
        assert asked == [] and skipped == 1

    def test_a_claim_without_an_embedding_is_not_asked(self) -> None:
        x = _claim(PORT)
        assert select_asked([x], {}, [_vec(0, 1)], floor=0.7, spoken_against=()) == ([], 1)

    def test_a_candidate_without_an_embedding_asks_nothing(self) -> None:
        x = _claim(PORT)
        asked, skipped = select_asked(
            [x], {x.id: _vec(1, 0)}, [_vec(0, 1), None], floor=0.7, spoken_against=()
        )
        assert asked == [] and skipped == 1

    def test_a_claim_a_reading_spoke_against_is_not_asked(self) -> None:
        x = _claim(PORT)
        asked, skipped = select_asked(
            [x], {x.id: _vec(1, 0)}, [_vec(0, 1)], floor=0.7, spoken_against={x.id}
        )
        assert asked == [] and skipped == 1

    def test_a_pass_with_no_candidates_asks_every_embedded_claim(self) -> None:
        x = _claim(PORT)
        assert select_asked([x], {x.id: _vec(1, 0)}, [], floor=0.7, spoken_against=())[0] == [x]


def test_a_claim_kept_before_is_a_re_ask() -> None:
    kept = {STILL_STATED_KEY: {"snapshot_id": "s2"}}
    assert not carried_before(None, "s2") and not carried_before({"other": 1}, "s2")
    assert carried_before(kept, "s2")
    # A later reading stated the claim again: the next ask is a first ask.
    assert not carried_before(kept, "s3") and not carried_before(kept, None)


def test_notes_disclose_keeps_and_would_be_keeps() -> None:
    assert still_stated_notes(StillStatedOutcome()) == []
    notes = still_stated_notes(StillStatedOutcome(shadow=2, carried=["a"]))
    assert notes == [
        f"{KEPT_NOTE}: 1 claim(s) kept because the new text still states them",
        f"{STILL_STATED_SHADOW}: 2 claim(s) the new text still states would have been kept",
    ]


# ---------------------------------------------------------------------------
# The pipeline: generations of one note
# ---------------------------------------------------------------------------


class _Apart:
    """Each distinct text embeds to its own axis; texts in ``same`` share one."""

    def __init__(self) -> None:
        self.axes: dict[str, int] = {}
        self.same: dict[str, str] = {}

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            key = self.same.get(text, text)
            out[row, self.axes.setdefault(key, len(self.axes))] = 1.0
        return out


class _Scripted:
    """An extractor emitting scripted claims per deposited text, keeping each result."""

    EXTRACTOR_ID = "test-extractor"
    EXTRACTOR_VERSION = "1"

    def __init__(self) -> None:
        self.claims: dict[bytes, list[str]] = {}
        self.results: list[ExtractionResult] = []

    def accepts(self, source_type: str) -> bool:
        return True

    async def extract(self, snapshot: Any, content: bytes, **kwargs: object) -> ExtractionResult:
        result = ExtractionResult(
            candidates=[
                CandidateParticle(
                    content=claim,
                    confidence_value=0.9,
                    uncertainty_nature=UncertaintyNature.EPISTEMIC,
                    subjects=["the engine"],
                )
                for claim in self.claims[content]
            ]
        )
        self.results.append(result)
        return result


class _Note:
    """One ``MUTABLE`` note: each ``say`` is a new generation with its own reading."""

    def __init__(self, session: Any) -> None:
        self.session = session
        self.extractor = _Scripted()
        self.uri = f"file:///vault/{uuid.uuid4()}.md"
        self.entry_id = ""
        self.snapshots: list[str] = []

    async def say(self, text: str, claims: list[str], *, day: int) -> SnapshotOutcome:
        from particles.corpus.deposit import deposit_text_versioned
        from particles.ingest.pipeline import extract_snapshot

        self.extractor.claims[text.encode()] = claims
        entry_id, snapshot_id, unchanged = await deposit_text_versioned(
            self.session,
            text=text,
            uri_r=self.uri,
            source_type="LOCAL_MARKDOWN",
            mutability="MUTABLE",
            content_published_at=T0 + timedelta(days=day),
        )
        assert not unchanged
        self.entry_id = entry_id
        self.snapshots.append(snapshot_id)
        await self.session.commit()
        outcome = SnapshotOutcome()
        await extract_snapshot(
            self.session, entry_id, snapshot_id, extractor=self.extractor, outcome_out=outcome
        )
        await self.session.commit()
        return outcome

    def notes(self, key: str) -> list[str]:
        return [
            n for r in self.extractor.results for n in r.quality_notes if n.startswith(f"{key}:")
        ]


@pytest.fixture
def apart() -> Generator[_Apart, None, None]:
    """Distinct embeddings per text, and every model seam of the pass stubbed."""
    from particles import embeddings as ep

    model = _Apart()
    original = ep._embedding_model
    ep.set_embedding_model(model)  # type: ignore[arg-type]
    try:
        with (
            patch(
                "particles.ingest.pipeline._restatement_judge_call",
                AsyncMock(return_value='{"p0": "DISTINCT"}'),
            ),
            patch(
                "particles.ingest.pipeline._has_contradiction_signal",
                AsyncMock(return_value=False),
            ),
            patch(
                "particles.ingest.pipeline._has_update_signal",
                AsyncMock(return_value=SlotVerdict.DIFFERENT),
            ),
            patch(
                "particles.ingest.pipeline.read_pair",
                AsyncMock(return_value=ProbeVerdict(usable=True, contradicts=False)),
            ),
        ):
            yield model
    finally:
        ep.set_embedding_model(original)


def _admit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_config().generation.still_stated, "admitted", [STAMP])


async def _one(session: Any, content: str) -> Particle:
    from particles.store.particle_store import get_particles_by_status

    [found] = [
        p
        for status in Status
        for p in await get_particles_by_status(session, status)
        if p.content == content
    ]
    return found


async def _carried_events(session: Any) -> list[Any]:
    from particles.store.event_store import OperatorEventType, list_events

    return await list_events(session, event_type=OperatorEventType.CLAIMS_CARRIED, limit=50)


async def _ledger_keys(session: Any) -> list[tuple[str, str]]:
    from particles.store.probe_verdict_store import rung_verdict_keys

    return await rung_verdict_keys(session, STILL_STATED.stamp, "stated", shadow=True)


V1 = f"# Engine\n\n{PORT}\n\n{BACKUP}\n"
V2 = f"# Engine\n\n## Network\n\n{PORT_LINE}\n\nA new paragraph about the lock.\n"


@pytest.mark.asyncio
class TestShadow:
    async def test_a_would_be_keep_is_recorded_and_the_claim_retired_as_before(
        self, db_session: Any, apart: _Apart
    ) -> None:
        note = _Note(db_session)
        await note.say(V1, [PORT, BACKUP], day=1)
        with rung_tally() as tally:
            outcome = await note.say(V2, [LOCK], day=2)

        port, backup = await _one(db_session, PORT), await _one(db_session, BACKUP)
        for claim in (port, backup):
            assert claim.status is Status.PROVENANCE_STALE
            assert claim.status_reason is StatusReason.RETRACTED_DEPENDENCY
            assert STILL_STATED_KEY not in (claim.properties or {})
            assert {r.snapshot_id for r in claim.provenance} == {note.snapshots[0]}
        assert await _carried_events(db_session) == []

        [(claim_hash, _)] = await _ledger_keys(db_session)
        assert claim_hash == content_hash(PORT)
        assert outcome.still_stated_asked == 2 and outcome.still_stated_reasked == 0
        assert outcome.still_stated_shadow == 1 and outcome.still_stated_kept == 0
        assert outcome.still_stated_not_found == 1 and outcome.still_stated_no_anchor == 0
        assert note.notes(STILL_STATED_SHADOW) == [
            f"{STILL_STATED_SHADOW}: 1 claim(s) the new text still states would have been kept"
        ]
        assert note.notes(KEPT_NOTE) == []
        counts = tally.payload()["stated"]
        assert counts["shadow"] == {STAMP: {"abstain": 1, "stated": 1}}
        assert counts["settled"] == {"none": {"abstain": 2}}

    async def test_disabled_asks_nothing_and_records_nothing(
        self, db_session: Any, apart: _Apart, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(get_config().generation.still_stated, "enabled", False)
        note = _Note(db_session)
        await note.say(V1, [PORT, BACKUP], day=1)
        outcome = await note.say(V2, [LOCK], day=2)

        assert (await _one(db_session, PORT)).status is Status.PROVENANCE_STALE
        assert await _ledger_keys(db_session) == []
        assert outcome.still_stated_asked == 0 and note.notes(STILL_STATED_SHADOW) == []

    async def test_a_claim_with_a_near_candidate_is_not_asked(
        self, db_session: Any, apart: _Apart
    ) -> None:
        reworded = "On port `8100` the engine listens, in `particles-engine-1`."
        apart.same[reworded] = PORT
        note = _Note(db_session)
        await note.say(V1, [PORT], day=1)
        outcome = await note.say(V2, [reworded], day=2)

        assert outcome.still_stated_asked == 0 and outcome.still_stated_not_asked == 1
        assert await _ledger_keys(db_session) == []

    async def test_a_claim_another_entry_still_states_is_not_asked(
        self, db_session: Any, apart: _Apart
    ) -> None:
        note, other = _Note(db_session), _Note(db_session)
        await note.say(V1, [PORT], day=1)
        await other.say(f"Elsewhere: {PORT}", [PORT], day=1)
        outcome = await note.say(V2, [LOCK], day=2)

        assert (await _one(db_session, PORT)).status is Status.ACTIVE
        assert outcome.still_stated_asked == 0 and outcome.still_stated_not_asked == 0

    async def test_a_generation_with_no_text_asks_nothing(
        self, db_session: Any, apart: _Apart
    ) -> None:
        from particles.corpus.store import get_entry, get_snapshot
        from particles.ingest.still_stated import keep_still_stated

        note = _Note(db_session)
        await note.say(V1, [PORT], day=1)
        entry = await get_entry(db_session, note.entry_id)
        snapshot = await get_snapshot(db_session, note.snapshots[0])
        assert entry is not None and snapshot is not None
        outcome = await keep_still_stated(
            db_session,
            entry=entry,
            snapshot=snapshot,
            text="  ",
            exclude_ids=frozenset(),
            candidate_embeddings=[],
            spoken_against=(),
        )
        assert outcome == StillStatedOutcome()


@pytest.mark.asyncio
class TestCarry:
    async def test_an_admitted_verdict_keeps_the_claim_on_the_new_snapshot(
        self, db_session: Any, apart: _Apart, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _admit(monkeypatch)
        note = _Note(db_session)
        await note.say(V1, [PORT, BACKUP], day=1)
        before = await _one(db_session, PORT)
        outcome = await note.say(V2, [LOCK], day=2)

        kept = await _one(db_session, PORT)
        assert kept.status is Status.ACTIVE and kept.id == before.id
        assert kept.content == before.content
        assert kept.confidence.value == before.confidence.value
        assert kept.provenance[0] == before.provenance[0]
        assert [r.snapshot_id for r in kept.provenance] == note.snapshots
        assert {r.corpus_entry_id for r in kept.provenance} == {note.entry_id}
        assert (kept.properties or {})[STILL_STATED_KEY] == {
            "snapshot_id": note.snapshots[1],
            "decided_by": STAMP,
        }
        # The claim the new text dropped is retired as before.
        assert (await _one(db_session, BACKUP)).status is Status.PROVENANCE_STALE

        [event] = await _carried_events(db_session)
        assert event.payload["route"] == "still_stated"
        assert event.payload["carried_ids"] == [kept.id]
        assert event.payload["reasked_ids"] == []
        assert event.payload["decided_by"] == STAMP
        assert event.payload["snapshot_id"] == note.snapshots[1]
        assert outcome.still_stated_kept == 1 and outcome.still_stated_shadow == 0
        assert note.notes(KEPT_NOTE) == [
            f"{KEPT_NOTE}: 1 claim(s) kept because the new text still states them"
        ]
        # An admitted rung's verdicts are not shadow rows.
        assert await _ledger_keys(db_session) == []

    async def test_the_keep_is_earned_again_at_each_generation(
        self, db_session: Any, apart: _Apart, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _admit(monkeypatch)
        note = _Note(db_session)
        await note.say(V1, [PORT], day=1)
        await note.say(V2, [LOCK], day=2)
        third = await note.say(V2 + "\nOne more line.\n", [LOCK], day=3)

        kept = await _one(db_session, PORT)
        assert kept.status is Status.ACTIVE
        assert [r.snapshot_id for r in kept.provenance] == note.snapshots
        assert (kept.properties or {})[STILL_STATED_KEY]["snapshot_id"] == note.snapshots[2]
        assert third.still_stated_asked == 1 and third.still_stated_reasked == 1
        events = await _carried_events(db_session)
        assert sorted(tuple(e.payload["reasked_ids"]) for e in events) == [(), (kept.id,)]

        # The edit that removes the sentence retires the claim.
        await note.say("# Engine\n\nThe engine moved to port `8200`.\n", [LOCK], day=4)
        gone = await _one(db_session, PORT)
        assert gone.status is Status.PROVENANCE_STALE
        assert len(await _carried_events(db_session)) == 2

    async def test_a_late_pass_asks_nothing(
        self, db_session: Any, apart: _Apart, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.corpus.deposit import deposit_text_versioned
        from particles.ingest.pipeline import extract_snapshot

        _admit(monkeypatch)
        note = _Note(db_session)
        await note.say(V1, [PORT], day=1)
        # Two newer generations are deposited; the newest is extracted first.
        ids = []
        for day, text in ((2, V2), (3, V2 + "\nNewest.\n")):
            note.extractor.claims[text.encode()] = [LOCK]
            _, snapshot_id, _ = await deposit_text_versioned(
                db_session,
                text=text,
                uri_r=note.uri,
                source_type="LOCAL_MARKDOWN",
                mutability="MUTABLE",
                content_published_at=T0 + timedelta(days=day),
            )
            ids.append(snapshot_id)
        await db_session.commit()
        await extract_snapshot(db_session, note.entry_id, ids[1], extractor=note.extractor)
        await db_session.commit()
        events = len(await _carried_events(db_session))
        late = SnapshotOutcome()
        await extract_snapshot(
            db_session, note.entry_id, ids[0], extractor=note.extractor, outcome_out=late
        )
        await db_session.commit()

        assert late.still_stated_asked == 0
        assert len(await _carried_events(db_session)) == events


# ---------------------------------------------------------------------------
# The sheet and the bar
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_sheet_shows_each_would_be_keep_beside_its_passage(
    db_session: Any, apart: _Apart, tmp_path: Path
) -> None:
    from particles.store.probe_verdict_store import owner_standings, record_owner_labels

    note = _Note(db_session)
    await note.say(V1, [PORT, BACKUP], day=1)
    await note.say(V2, [LOCK], day=2)

    sheet = await draw_sheet(db_session, STILL_STATED.stamp, 10, seed=1)
    assert sheet.pool == 1 and sheet.unreadable == 0
    [row] = sheet.rows
    assert row.claim == PORT and PORT_LINE in row.passage
    assert row.headings == "Engine > Network"
    assert row.source == note.uri and row.source_type == "LOCAL_MARKDOWN"
    assert sheet.by_source_type == {"LOCAL_MARKDOWN": 1}

    path = tmp_path / "sheet.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(SHEET_COLUMNS)
        writer.writerow([*row.cells()[:-1], "yes"])
    read = read_sheet(path, QuestionKind.STATED)
    assert read.labels == {owner_key(QuestionKind.STATED, PORT, row.passage): "stated"}

    label_set = LabelSet(subject=STAMP, audits="stated", bar="write@1")
    await record_owner_labels(db_session, QuestionKind.STATED, label_set, read.labels)
    [standing] = await owner_standings(db_session)
    assert standing.question == "stated"
    assert (standing.labelled, standing.correct) == (1, 1)


@pytest.mark.asyncio
async def test_a_second_label_set_is_read_on_its_own(db_session: Any) -> None:
    """Re-asks are labelled apart from first asks."""
    from particles.store.probe_verdict_store import owner_standings, record_owner_labels

    first = LabelSet(subject=STAMP, audits="stated", bar="write@1")
    reasks = LabelSet(subject=f"{STAMP}.reasks", audits="stated", bar="write@1")
    key = owner_key(QuestionKind.STATED, PORT, PORT_LINE)
    await record_owner_labels(db_session, QuestionKind.STATED, first, {key: "stated"})
    await record_owner_labels(db_session, QuestionKind.STATED, reasks, {key: "not_stated"})

    standings = {
        s.label_set.subject: (s.labelled, s.correct) for s in await owner_standings(db_session)
    }
    assert standings == {STAMP: (1, 1), f"{STAMP}.reasks": (1, 0)}
