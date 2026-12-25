# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The owner's labels and the admission-bar report lines (§4, §5)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from typer.testing import CliRunner

from particles.core.probe_verdict import LabelSet, owner_claim_key, owner_key
from particles.core.rung_ladder import QuestionKind
from particles.operations.owner_labels import bar_lines, declared_bar, read_sheet
from particles.store.probe_verdict_store import OwnerStanding, ShadowStanding


def _sheet(path: Path, rows: list[dict[str, str]], fields: list[str] | None = None) -> Path:
    names = fields or ["stratum", "survivor_text", "copy_text", "label"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    return path


class TestReadSheet:
    def test_labels_are_read_from_the_top_and_stop_at_the_first_gap(self, tmp_path: Path) -> None:
        sheet = _sheet(
            tmp_path / "s.csv",
            [
                {"stratum": "high", "survivor_text": "a1", "copy_text": "b1", "label": "y"},
                {"stratum": "low", "survivor_text": "a2", "copy_text": "b2", "label": ""},
                {"stratum": "high", "survivor_text": "a3", "copy_text": "b3", "label": "no"},
                {"stratum": "high", "survivor_text": "a4", "copy_text": "b4", "label": ""},
                {"stratum": "high", "survivor_text": "a5", "copy_text": "b5", "label": "same"},
            ],
        )
        read = read_sheet(sheet, QuestionKind.DUPLICATE, "high")
        q = QuestionKind.DUPLICATE
        assert read.labels == {
            owner_key(q, "a1", "b1"): "same",
            owner_key(q, "a3", "b3"): "different",
        }
        # Row 5 of the file (the header is row 1) is the first unlabelled high row.
        assert (read.rows_read, read.stopped_at) == (3, 5)
        # Without a stratum the low row's gap stops the read at once.
        assert read_sheet(sheet, q).stopped_at == 3

    def test_the_generic_columns_are_read_too(self, tmp_path: Path) -> None:
        sheet = _sheet(
            tmp_path / "g.csv",
            [{"text_a": "x", "text_b": "y", "label": "yes"}],
            ["text_a", "text_b", "label"],
        )
        read = read_sheet(sheet, QuestionKind.CONTRADICTION)
        assert read.labels == {owner_key(QuestionKind.CONTRADICTION, "x", "y"): "yes"}
        assert read.stopped_at is None

    def test_an_unknown_label_or_missing_column_names_the_problem(self, tmp_path: Path) -> None:
        bad = _sheet(
            tmp_path / "b.csv",
            [{"stratum": "high", "survivor_text": "a", "copy_text": "b", "label": "maybe"}],
        )
        with pytest.raises(ValueError, match="row 2: not a duplicate label"):
            read_sheet(bad, QuestionKind.DUPLICATE)
        bare = _sheet(tmp_path / "n.csv", [{"x": "1"}], ["x"])
        with pytest.raises(ValueError, match="needs a label column"):
            read_sheet(bare, QuestionKind.DUPLICATE)
        flat = _sheet(
            tmp_path / "f.csv",
            [{"text_a": "x", "text_b": "y", "label": "y"}],
            ["text_a", "text_b", "label"],
        )
        with pytest.raises(ValueError, match="needs a stratum column"):
            read_sheet(flat, QuestionKind.DUPLICATE, "high")


class TestBarLines:
    def test_a_shadow_rung_is_read_on_its_owner_labels_with_agreement_apart(self) -> None:
        shadow = ShadowStanding(
            rung="example@1", verdict="no", recorded=300, probe_labelled=210, probe_agreed=204
        )
        owner = OwnerStanding(
            question="contradiction",
            label_set=LabelSet("example@1", "no", "write@1"),
            labelled=42,
            correct=41,
        )
        (line,) = bar_lines([shadow], [owner])
        assert line == (
            "  shadow example@1 'no' (write@1): keep watching, 41 of 42 owner labels; "
            "85 more correct admit. Probe agreement 0.97 over 210."
        )
        assert "precision" not in line

    def test_a_shadow_rung_with_no_labels_is_read_on_its_declared_bar(self) -> None:
        shadow = ShadowStanding(
            rung="shape@abc", verdict="session_bound", recorded=5, probe_labelled=0, probe_agreed=0
        )
        (line,) = bar_lines([shadow], [])
        assert "(withhold@1): keep watching, 0 of 0 owner labels; 43 more correct admit" in line
        assert line.endswith("No probe answer yet.")
        assert declared_bar("unknown@1").name == "write@1"

    def test_a_held_admission_reads_admit_or_rejected(self) -> None:
        admitted = OwnerStanding(
            question="duplicate",
            label_set=LabelSet("cross_source.high", "same", "write@1"),
            labelled=110,
            correct=110,
        )
        rejected = OwnerStanding(
            question="duplicate",
            label_set=LabelSet("judge", "same", "write@1"),
            labelled=2,
            correct=0,
        )
        lines = bar_lines([], [admitted, rejected])
        assert lines == [
            "  labels cross_source.high 'same' (write@1, duplicate): admit, 110 of 110 owner "
            "labels; the owner may record the admission.",
            "  labels judge 'same' (write@1, duplicate): rejected at 2, 0 of 2 owner labels; "
            "only the owner reopens it, on a fresh sample.",
        ]

    def test_a_tally_the_cap_overtakes_says_it_cannot_admit(self) -> None:
        owner = OwnerStanding(
            question="duplicate",
            label_set=LabelSet("identifier_cross@1", "different", "withhold@1"),
            labelled=195,
            correct=185,
        )
        (line,) = bar_lines([], [owner])
        assert line.endswith("the cap comes first, so it cannot admit.")


class TestLabelsCli:
    def test_record_then_standings(self, cli_db: Path, tmp_path: Path) -> None:
        from particles.api.cli import app

        rows = [
            {"stratum": "high", "survivor_text": f"a{i}", "copy_text": f"b{i}", "label": "y"}
            for i in range(3)
        ]
        rows.append({"stratum": "high", "survivor_text": "a9", "copy_text": "b9", "label": ""})
        sheet = _sheet(tmp_path / "sheet.csv", rows)
        args = ["labels", "record", str(sheet), "--question", "duplicate"]
        args += ["--subject", "reread.high", "--audits", "same", "--bar", "write@1"]
        args += ["--stratum", "high"]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        assert "reread.high/same/write@1: 3 label(s) read, 3 new row(s) written." in result.output
        assert "Stopped at sheet row 5" in result.output
        again = CliRunner().invoke(app, args)
        assert "0 new row(s) written" in again.output

        standings = CliRunner().invoke(app, ["labels", "standings"])
        assert standings.exit_code == 0, standings.output
        assert (
            "labels reread.high 'same' (write@1, duplicate): keep watching, 3 of 3 owner "
            "labels; 84 more correct admit." in standings.output
        )

    def test_a_bad_question_or_bar_is_refused_before_anything_is_written(
        self, cli_db: Path, tmp_path: Path
    ) -> None:
        from particles.api.cli import app

        sheet = _sheet(tmp_path / "s.csv", [])
        base = ["labels", "record", str(sheet), "--subject", "s", "--audits", "same"]
        bad_question = CliRunner().invoke(app, [*base, "--question", "worth", "--bar", "write@1"])
        assert bad_question.exit_code == 1
        assert "--question must be one of" in bad_question.output
        bad_bar = CliRunner().invoke(app, [*base, "--question", "duplicate", "--bar", "write@9"])
        assert bad_bar.exit_code == 1
        assert "unknown bar" in bad_bar.output

    def test_sheet_writes_a_stitch_sheet_on_an_empty_store(
        self, cli_db: Path, tmp_path: Path
    ) -> None:
        from particles.api.cli import app

        out = tmp_path / "alias.csv"
        result = CliRunner().invoke(app, ["labels", "sheet", str(out), "--rung", "alias_collision"])
        assert result.exit_code == 0, result.output
        assert "Wrote 0 of 0 yes answer(s) from alias_collision@" in result.output
        assert out.read_text(encoding="utf-8").startswith("n,stratum,region,")

    def test_sheet_takes_a_stitch_rung_by_its_current_stamp(
        self, cli_db: Path, tmp_path: Path
    ) -> None:
        from particles.api.cli import app
        from particles.operations.stitch import stitch_rung_stamp

        stamp = str(stitch_rung_stamp("verbatim_identifier"))
        out = tmp_path / "mention.csv"
        args = ["labels", "sheet", str(out), "--rung", stamp, "--question", "subject_mention"]
        result = CliRunner().invoke(app, [*args, "--verdict", "no"])
        assert result.exit_code == 0, result.output
        assert f"0 of 0 no answer(s) from {stamp}" in result.output

    def test_sheet_refusals(self, cli_db: Path, tmp_path: Path) -> None:
        from particles.api.cli import app

        out = tmp_path / "s.csv"
        base = ["labels", "sheet", str(out)]
        stale = CliRunner().invoke(app, [*base, "--rung", "alias_collision@0"])
        assert stale.exit_code == 1 and "not the rung's current version" in stale.output
        verdict = CliRunner().invoke(
            app, [*base, "--rung", "alias_collision", "--verdict", "maybe"]
        )
        assert verdict.exit_code == 1 and "--verdict must be yes or no" in verdict.output
        mismatch = CliRunner().invoke(
            app, [*base, "--rung", "alias_collision", "--question", "told"]
        )
        assert mismatch.exit_code == 1
        assert "answers the subject_identity question, not told" in mismatch.output
        told_mismatch = CliRunner().invoke(
            app, [*base, "--rung", "told-exact@1", "--question", "subject_mention"]
        )
        assert told_mismatch.exit_code == 1 and "answers the told question" in told_mismatch.output
        told_verdict = CliRunner().invoke(
            app, [*base, "--rung", "told-exact@1", "--verdict", "yes"]
        )
        assert told_verdict.exit_code == 1
        assert "--verdict applies to a stitch rung only" in told_verdict.output
        out.write_text("x", encoding="utf-8")
        exists = CliRunner().invoke(app, [*base, "--rung", "alias_collision"])
        assert exists.exit_code == 1 and "name a new file" in exists.output
        assert out.read_text(encoding="utf-8") == "x"

    def test_sheet_for_a_told_rung_with_no_verdicts(self, cli_db: Path, tmp_path: Path) -> None:
        from particles.api.cli import app

        out = tmp_path / "told.csv"
        result = CliRunner().invoke(app, ["labels", "sheet", str(out), "--rung", "told-exact@1"])
        assert result.exit_code == 1
        assert "No shadow verdicts recorded for told-exact@1." in result.output
        assert not out.exists()

    def test_standings_on_an_empty_store(self, cli_db: Path) -> None:
        from particles.api.cli import app

        result = CliRunner().invoke(app, ["labels", "standings"])
        assert result.exit_code == 0
        assert "No owner labels and no shadow rung yet." in result.output


class TestReviewFixes:
    def test_a_sheet_with_a_byte_order_mark_is_read(self, tmp_path: Path) -> None:
        path = tmp_path / "bom.csv"
        path.write_text("﻿text_a,text_b,label\nx,y,same\n", encoding="utf-8")
        read = read_sheet(path, QuestionKind.DUPLICATE)
        assert read.labels == {owner_key(QuestionKind.DUPLICATE, "x", "y"): "same"}

    def test_a_pair_listed_twice_counts_once_and_may_not_disagree(self, tmp_path: Path) -> None:
        fields = ["text_a", "text_b", "label"]
        twice = _sheet(
            tmp_path / "t.csv",
            [
                {"text_a": "x", "text_b": "y", "label": "y"},
                {"text_a": "y", "text_b": "x", "label": "same"},
            ],
            fields,
        )
        assert len(read_sheet(twice, QuestionKind.DUPLICATE).labels) == 1
        clash = _sheet(
            tmp_path / "c.csv",
            [
                {"text_a": "x", "text_b": "y", "label": "y"},
                {"text_a": "x", "text_b": "y", "label": "n"},
            ],
            fields,
        )
        with pytest.raises(ValueError, match="rows 2 and 3: one pair labelled same and different"):
            read_sheet(clash, QuestionKind.DUPLICATE)

    def test_a_label_set_never_loosens_a_rungs_declared_bar(self) -> None:
        shadow = ShadowStanding(
            rung="unknown@1", verdict="yes", recorded=50, probe_labelled=0, probe_agreed=0
        )
        owner = OwnerStanding(
            question="contradiction",
            label_set=LabelSet("unknown@1", "yes", "withhold@1"),
            labelled=43,
            correct=43,
        )
        (line,) = bar_lines([shadow], [owner])
        assert "(write@1): keep watching, 43 of 43 owner labels; 44 more correct admit" in line

    @pytest.mark.asyncio
    async def test_a_set_auditing_another_questions_verdict_is_refused(
        self, db_session: AsyncSession
    ) -> None:
        from particles.store.probe_verdict_store import record_owner_labels

        q = QuestionKind.DUPLICATE
        key = owner_key(q, "x", "y")
        with pytest.raises(ValueError, match="audits is not a duplicate verdict"):
            await record_owner_labels(db_session, q, LabelSet("s", "yes", "write@1"), {key: "same"})
        with pytest.raises(ValueError, match="is not a duplicate verdict"):
            await record_owner_labels(db_session, q, LabelSet("s", "same", "write@1"), {key: "y"})


#: The extractor's stamp on the owner's store: the longest subject a label set
#: has carried (§ Measured).
EPISODE_STAMP = "prompt.episode@b6b4f58649a6~anthropic:claude-sonnet-5-5"


class TestEpisodeLabels:
    """The per-claim episode question takes a one-claim sheet."""

    def test_a_one_claim_sheet_is_read_from_the_top(self, tmp_path: Path) -> None:
        fields = ["n", "id", "stratum", "suggested", "text", "passage", "label"]
        rows = [
            {"text": "All 4434 tests pass.", "label": "yes"},
            {"text": "The register has 489 rows.", "label": "No"},
            {"text": "PR #7 is open.", "label": "session_bound"},
            {"text": "Unlabelled.", "label": ""},
            {"text": "Below the gap.", "label": "yes"},
        ]
        read = read_sheet(_sheet(tmp_path / "s.csv", rows, fields), QuestionKind.EPISODE)
        assert list(read.labels.values()) == ["session_bound", "standing", "session_bound"]
        assert read.stopped_at == 5
        key = owner_claim_key(QuestionKind.EPISODE, "All 4434 tests pass.")
        assert key in read.labels and key[1] == ""

    def test_the_sheet_needs_a_text_column_and_an_episode_label(self, tmp_path: Path) -> None:
        pair = _sheet(tmp_path / "pair.csv", [], ["text_a", "text_b", "label"])
        with pytest.raises(ValueError, match="a text column"):
            read_sheet(pair, QuestionKind.EPISODE)
        odd = _sheet(tmp_path / "odd.csv", [{"text": "x", "label": "same"}], ["text", "label"])
        with pytest.raises(ValueError, match="row 2: not a episode label"):
            read_sheet(odd, QuestionKind.EPISODE)
        twice = _sheet(
            tmp_path / "twice.csv",
            [{"text": "x", "label": "yes"}, {"text": "x", "label": "no"}],
            ["text", "label"],
        )
        with pytest.raises(ValueError, match="one claim labelled"):
            read_sheet(twice, QuestionKind.EPISODE)

    def test_the_two_keys_refuse_the_other_shape(self) -> None:
        with pytest.raises(ValueError, match="one claim"):
            owner_key(QuestionKind.EPISODE, "a", "b")
        with pytest.raises(ValueError, match="a pair"):
            owner_claim_key(QuestionKind.DUPLICATE, "a")

    def test_a_label_set_holds_a_model_readings_stamp(self) -> None:
        label_set = LabelSet(subject=EPISODE_STAMP, audits="session_bound", bar="withhold@1")
        assert len(label_set.tag) > 64
        assert LabelSet.parse(label_set.tag) == label_set
        with pytest.raises(ValueError, match="too long"):
            LabelSet(subject="s" * 120, audits="session_bound", bar="withhold@1")

    def test_fifty_straight_labels_read_admit_on_the_withhold_bar(
        self, cli_db: Path, tmp_path: Path
    ) -> None:
        from particles.api.cli import app

        rows = [{"text": f"Run {i} passed.", "label": "yes"} for i in range(50)]
        rows.append({"text": "Not yet labelled.", "label": ""})
        sheet = _sheet(tmp_path / "s.csv", rows, ["text", "label"])
        args = ["labels", "record", str(sheet), "--question", "episode"]
        args += ["--subject", EPISODE_STAMP, "--audits", "session_bound", "--bar", "withhold@1"]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        assert "50 label(s) read, 50 new row(s) written." in result.output
        assert "0 new row(s) written" in CliRunner().invoke(app, args).output

        standings = CliRunner().invoke(app, ["labels", "standings"])
        assert standings.exit_code == 0, standings.output
        assert (
            f"labels {EPISODE_STAMP} 'session_bound' (withhold@1, episode): admit, "
            "50 of 50 owner labels" in standings.output
        )

    def test_a_sheet_of_several_stamps_needs_its_stratum_named(self, tmp_path: Path) -> None:
        rows = [
            {"stratum": "shape@1", "text": "Run 1 passed.", "label": "yes"},
            {"stratum": "regen.episode@a", "text": "Run 2 passed.", "label": "yes"},
        ]
        sheet = _sheet(tmp_path / "s.csv", rows, ["stratum", "text", "label"])
        with pytest.raises(ValueError, match="holds 2 strata .* name one with --stratum"):
            read_sheet(sheet, QuestionKind.EPISODE)
        one = read_sheet(sheet, QuestionKind.EPISODE, stratum="shape@1")
        assert list(one.labels.values()) == ["session_bound"]

    def test_a_stamp_whose_model_id_holds_a_slash_is_a_subject(self) -> None:
        stamp = "regen.episode@d662cc631bad~openrouter:anthropic/claude-sonnet-5-5"
        label_set = LabelSet(subject=stamp, audits="session_bound", bar="withhold@1")
        assert LabelSet.parse(label_set.tag) == label_set
        for bad in ("/lead", "trail/"):
            with pytest.raises(ValueError, match="label-set part"):
                LabelSet(subject=bad, audits="session_bound", bar="withhold@1")
        with pytest.raises(ValueError, match="label-set part"):
            LabelSet(subject="s", audits="a/b", bar="withhold@1")
