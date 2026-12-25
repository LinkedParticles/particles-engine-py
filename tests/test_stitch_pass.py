# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The stitch pass's candidate half: the ledger, the judges and the sheet (§4)."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from particles.core.probe_verdict import LabelSet, owner_verdict
from particles.core.rung_ladder import QuestionKind
from particles.operations import stitch as stitch_ops
from particles.operations.owner_labels import read_sheet
from particles.operations.subject_graph import measure_graph
from particles.store.probe_verdict_store import ProbeVerdictRow, record_owner_labels
from particles.store.subject_graph_store import latest_snapshots

from ._stitch_store import admit, build, run_pass


async def _rung_rows(session: Any) -> list[tuple[str, str, bool]]:
    rows = (await session.execute(select(ProbeVerdictRow))).scalars()
    return sorted(
        (r.probe_kind, r.rung_verdict, bool(r.shadow))
        for r in rows
        if r.probe_kind.startswith("rung:")
    )


class TestShadow:
    @pytest.mark.asyncio
    async def test_shadow_rungs_record_and_card_nothing(self, db_session: Any) -> None:
        await build(db_session)
        run_id = await run_pass(db_session, judge_calls=0)
        snap = (await latest_snapshots(db_session, limit=1))[0]
        block = snap.payload["stitch"]
        assert block["identity_candidates"] == 1
        assert block["mention_candidates"] == 1
        assert block["carded"] == []
        assert await _rung_rows(db_session) == [
            ("rung:alias_collision", "yes", True),
            ("rung:verbatim_identifier", "yes", True),
        ]
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None and measure.stitch is not None
        assert measure.regions_with_admitted_candidate == 0
        assert measure.stitch.cards_built == 0

    @pytest.mark.asyncio
    async def test_a_second_run_writes_no_duplicate_rows(self, db_session: Any) -> None:
        await build(db_session)
        await run_pass(db_session, judge_calls=0)
        first = await _rung_rows(db_session)
        await run_pass(db_session, judge_calls=0)
        assert await _rung_rows(db_session) == first


class TestAdmitted:
    @pytest.mark.asyncio
    async def test_admitted_yes_cards_the_region(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await build(db_session)
        admit(monkeypatch)
        run_id = await run_pass(db_session, judge_calls=0)
        snap = (await latest_snapshots(db_session, limit=1))[0]
        [carded] = snap.payload["stitch"]["carded"]
        assert carded["key"] == min(store.stranded, store.other)
        assert carded["held_by"] == []
        kinds = sorted(c["kind"] for c in carded["candidates"])
        assert kinds == ["identity", "mention"]
        assert store.mention_belief in carded["belief_ids"]
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None and measure.regions_with_admitted_candidate == 1

    @pytest.mark.asyncio
    async def test_max_cards_bounds_new_regions(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await build(db_session)
        admit(monkeypatch)
        from particles.config import get_config

        get_config().consolidation.stitch.max_cards = 0
        await run_pass(db_session, judge_calls=0)
        snap = (await latest_snapshots(db_session, limit=1))[0]
        assert snap.payload["stitch"]["carded"] == []


class TestJudges:
    @pytest.mark.asyncio
    async def test_judges_answer_within_the_cap_and_are_not_asked_twice(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await build(db_session)
        # A common-word candidate the cheap rung leaves to the judge.
        from ._stitch_store import belief, subject

        release_main = await subject(db_session, "release")
        await belief(db_session, [release_main, store.main], "Curation Core ships each release.")
        release_island = await subject(db_session, "Release")
        await belief(db_session, [release_island], "A release is cut on Mondays.")

        prompts: list[str] = []

        async def fake(prompt: str, *, max_tokens: int, system: str | None = None) -> str:
            prompts.append(prompt)
            return json.dumps({"q0": "YES", "q1": "NO"})

        monkeypatch.setattr(stitch_ops, "_judge_call", fake)
        await run_pass(db_session, judge_calls=1)
        assert len(prompts) == 1
        rows = await _rung_rows(db_session)
        assert ("rung:identity_judge", "yes", True) in rows
        # The same question at the same version is read from the ledger, not asked.
        await run_pass(db_session, judge_calls=5)
        assert len(prompts) == 2  # only the mention judge, never asked before

    @pytest.mark.asyncio
    async def test_a_failing_judge_never_fails_the_pass(
        self, db_session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = await build(db_session)
        from ._stitch_store import belief, subject

        await subject(db_session, "release")
        island = await subject(db_session, "Release")
        await belief(db_session, [island], "A release is cut on Mondays.")
        await belief(db_session, [store.main], "Curation Core has a release.")

        async def boom(prompt: str, *, max_tokens: int, system: str | None = None) -> str:
            raise RuntimeError("down")

        monkeypatch.setattr(stitch_ops, "_judge_call", boom)
        run_id = await run_pass(db_session, judge_calls=3)
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None and measure.stitch is not None
        assert measure.stitch.judge_calls == 0


class TestSheet:
    @pytest.mark.asyncio
    async def test_a_labelled_sheet_keys_as_the_rung_did(
        self, db_session: Any, tmp_path: Path
    ) -> None:
        await build(db_session)
        await run_pass(db_session, judge_calls=0)
        out = tmp_path / "alias.csv"
        question, stamp, pool, written = await stitch_ops.write_sheet(
            db_session, out, "alias_collision", size=10
        )
        assert (question, pool, written) == (QuestionKind.SUBJECT_IDENTITY, 1, 1)
        with out.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert list(rows[0]) == list(stitch_ops.SHEET_COLUMNS)
        rows[0]["label"] = "yes"
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=stitch_ops.SHEET_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

        read = read_sheet(out, question, None)
        labels = LabelSet(subject=str(stamp), audits=owner_verdict(question, "yes"), bar="write@1")
        assert await record_owner_labels(db_session, question, labels, read.labels) == 1
        rung_keys = {
            (r.hash_a, r.hash_b)
            for r in (await db_session.execute(select(ProbeVerdictRow))).scalars()
            if r.probe_kind == "rung:alias_collision"
        }
        assert set(read.labels) <= rung_keys

    @pytest.mark.asyncio
    async def test_an_unknown_rung_is_refused(self, db_session: Any, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no stitch rung"):
            await stitch_ops.write_sheet(db_session, tmp_path / "x.csv", "nope")


async def _bulk_store(session: Any, rng: random.Random) -> int:
    """A synthetic store of the owner's shape, from the 2026-12-15 figures.

    A core of 9,500 subjects carries 80,000 beliefs; 6,500 subjects hang off it
    by one holder belief each (pendant regions); 9,460 subjects are islands.
    1,000 island subjects share a spelling with a core subject, and half the
    island beliefs name a core subject in their text, so both candidate scans
    and the ledger have real work. Returns the subjects in the graph.
    """
    from sqlalchemy import insert

    from particles.core.schema import Confidence, Particle, Subject, UncertaintyNature
    from particles.core.scoring.confidence import CalibrationSource
    from particles.store.particle_store import ParticleRow
    from particles.store.subject_store import ParticleSubjectRow, SubjectAliasRow, SubjectRow

    def columns(row: Any) -> dict[str, Any]:
        return {c.key: getattr(row, c.key) for c in row.__table__.columns}

    core = [Subject(canonical_name=f"core_{i}", asserted_by="o") for i in range(9_500)]
    pendant = [Subject(canonical_name=f"pendant {i}", asserted_by="o") for i in range(6_500)]
    island = [
        Subject(canonical_name=f"core_{i}" if i < 1_000 else f"island {i}", asserted_by="o")
        for i in range(9_460)
    ]
    subjects = [*core, *pendant, *island]
    await session.execute(insert(SubjectRow), [columns(SubjectRow.from_model(s)) for s in subjects])
    await session.execute(
        insert(SubjectAliasRow),
        [
            {"subject_id": s.id, "alias_key": s.canonical_name.lower(), "alias": s.canonical_name}
            for s in subjects
        ],
    )
    conf = Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT)
    filler = "and the general state of things in this part of the store, written out in full."

    def claim(i: int, ids: list[str], named: str) -> Particle:
        return Particle(
            content=f"Claim {i} about {named} {filler}",
            confidence=conf,
            uncertainty_nature=UncertaintyNature.EPISTEMIC,
            asserted_by="general-extractor",
            subject_ids=ids,
        )

    beliefs: list[Particle] = []
    for i in range(80_000):
        k = rng.choices((1, 2, 3), weights=(6, 3, 1))[0]
        picked = list(dict.fromkeys(rng.choice(core).id for _ in range(k)))
        beliefs.append(claim(i, picked, "the core"))
    for s in pendant:
        beliefs.append(claim(len(beliefs), [s.id, rng.choice(core).id], "a holder"))
        beliefs.append(claim(len(beliefs), [s.id], "the pendant"))
    for n, s in enumerate(island):
        named = f"core_{rng.randrange(9_500)}" if n % 2 else "nothing known"
        beliefs.append(claim(len(beliefs), [s.id], named))
    beliefs = beliefs[:102_957]
    for start in range(0, len(beliefs), 5_000):
        chunk = beliefs[start : start + 5_000]
        await session.execute(
            insert(ParticleRow), [columns(ParticleRow.from_model(p)) for p in chunk]
        )
        await session.execute(
            insert(ParticleSubjectRow),
            [{"particle_id": p.id, "subject_id": sid} for p in chunk for sid in p.subject_ids],
        )
    await session.flush()
    return len(subjects)


class TestSlowBar:
    """the whole pass without the model rungs takes under 60 seconds."""

    # Over the 30 s per-test ceiling (D2.4): building a store of the
    # owner's size (25,460 subjects, 102,957 beliefs) is most of the time; the
    # bar is on the pass alone, and it can only be read at that size.
    @pytest.mark.asyncio
    async def test_owner_sized_store(self, db_session: Any) -> None:
        await _bulk_store(db_session, random.Random(437))
        start = time.monotonic()
        run_id = await run_pass(db_session, judge_calls=0)
        elapsed = time.monotonic() - start
        measure = await measure_graph(db_session, run_id=run_id)
        assert measure is not None and measure.stitch is not None
        assert measure.subjects_in_graph > 20_000
        assert measure.stitch.identity_candidates >= 1_000
        assert measure.stitch.mention_candidates > 1_000
        assert elapsed < 60.0, f"the stitch pass took {elapsed:.1f} s"
