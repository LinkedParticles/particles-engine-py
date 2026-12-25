# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The stitch questions' pure rules and candidate generation (§4)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from particles.core.ladders import (
    ALIAS_COLLISION,
    EXTERNAL_REF_CONFLICT,
    VERBATIM_IDENTIFIER,
    identity_ladder,
    mention_ladder,
)
from particles.core.rung_ladder import CostClass, Ladder, QuestionKind, SubjectVerdict, settle
from particles.core.stitch import (
    IdentityInput,
    MentionInput,
    NameIndex,
    StrandedRegion,
    SubjectSide,
    alias_collision,
    external_ref_conflict,
    fold,
    identity_candidates,
    is_bare_file_name,
    is_identifier_like,
    mention_candidates,
    occurs_on_boundaries,
    select_regions,
    stake_line,
    verbatim_identifier,
)
from particles.store.subject_store import alias_key


def _side(sid: str, *spellings: str, refs: tuple[tuple[str, str], ...] = ()) -> SubjectSide:
    return SubjectSide(subject_id=sid, spellings=spellings, refs=refs)


class TestIdentifierShape:
    @pytest.mark.parametrize(
        "spelling",
        [
            "curation_core",
            "web-ui v2",
            "particles.core",
            "RFC 9110",
            "PyPI",
            "Claude Code",
            "#1778",
        ],
    )
    def test_identifier_like(self, spelling: str) -> None:
        assert is_identifier_like(spelling)

    @pytest.mark.parametrize(
        "spelling", ["release", "the store", "Python", "ab", "pane bundle", "web-ui"]
    )
    def test_common_words_are_not(self, spelling: str) -> None:
        assert not is_identifier_like(spelling)

    @pytest.mark.parametrize("spelling", ["README.md", "config.yaml", "app.py"])
    def test_bare_file_names(self, spelling: str) -> None:
        assert is_bare_file_name(spelling)

    @pytest.mark.parametrize("spelling", ["docs/README.md", "particles/config.py", "v1.2.3"])
    def test_paths_and_versions_are_not_bare_files(self, spelling: str) -> None:
        assert not is_bare_file_name(spelling)

    def test_fold_matches_the_alias_index(self) -> None:
        # The candidate join compares spellings as the stored alias index does.
        for spelling in ("Curation Core", "curation core", "CURATION CORE"):
            assert fold(spelling) == alias_key(spelling)


class TestIdentityRungs:
    def test_shared_identifier_spelling_is_yes(self) -> None:
        item = IdentityInput(
            _side("s", "curation_core"), _side("m", "Curation-Core", "curation_core")
        )
        assert alias_collision(item) is SubjectVerdict.YES

    def test_shared_common_word_abstains(self) -> None:
        item = IdentityInput(_side("s", "Release"), _side("m", "release"))
        assert alias_collision(item) is SubjectVerdict.ABSTAIN

    def test_shared_bare_file_abstains(self) -> None:
        item = IdentityInput(_side("s", "README.md"), _side("m", "readme.md"))
        assert alias_collision(item) is SubjectVerdict.ABSTAIN

    def test_disjoint_ids_in_one_namespace_is_no(self) -> None:
        a = _side("s", "Mercury", refs=(("wikidata", "Q308"),))
        b = _side("m", "Mercury", refs=(("wikidata", "Q925"),))
        assert external_ref_conflict(IdentityInput(a, b)) is SubjectVerdict.NO

    def test_shared_id_or_other_namespace_abstains(self) -> None:
        a = _side("s", "Mercury", refs=(("wikidata", "Q308"),))
        same = _side("m", "Mercury", refs=(("wikidata", "Q308"), ("wikidata", "Q1")))
        other = _side("m", "Mercury", refs=(("numista", "7"),))
        assert external_ref_conflict(IdentityInput(a, same)) is SubjectVerdict.ABSTAIN
        assert external_ref_conflict(IdentityInput(a, other)) is SubjectVerdict.ABSTAIN

    def test_the_ref_conflict_answers_before_the_collision(self) -> None:
        a = _side("s", "web_ui", refs=(("artifact", "x"),))
        b = _side("m", "web_ui", refs=(("artifact", "y"),))
        ladder: Ladder[IdentityInput, SubjectVerdict] = Ladder(
            kind=QuestionKind.SUBJECT_IDENTITY,
            abstain=SubjectVerdict.ABSTAIN,
            rungs=(EXTERNAL_REF_CONFLICT, ALIAS_COLLISION),
        )
        settled = settle(ladder, IdentityInput(a, b))
        # Both rungs are shadow until the owner admits them: each records its
        # verdict, none is returned, and no shadow verdict stops the next rung.
        assert settled.verdict is SubjectVerdict.ABSTAIN
        assert [(s.name, v) for s, v in settled.shadow] == [
            ("external_ref_conflict", SubjectVerdict.NO),
            ("alias_collision", SubjectVerdict.YES),
        ]

    def test_an_admitted_ref_conflict_stops_the_collision(self) -> None:
        a = _side("s", "web_ui", refs=(("artifact", "x"),))
        b = _side("m", "web_ui", refs=(("artifact", "y"),))
        ladder: Ladder[IdentityInput, SubjectVerdict] = Ladder(
            kind=QuestionKind.SUBJECT_IDENTITY,
            abstain=SubjectVerdict.ABSTAIN,
            rungs=(
                replace(EXTERNAL_REF_CONFLICT, shadow=False),
                replace(ALIAS_COLLISION, shadow=False),
            ),
        )
        settled = settle(ladder, IdentityInput(a, b))
        assert settled.verdict is SubjectVerdict.NO
        assert settled.decided_by is not None and settled.decided_by.name == "external_ref_conflict"

    def test_identity_text_changes_with_a_new_alias(self) -> None:
        before = _side("s", "Curation Core")
        after = _side("s", "Curation Core", "curation_core")
        assert before.identity_text == "curation core"
        assert after.identity_text == "curation core | curation_core"


class TestMentionRung:
    def test_identifier_on_word_boundaries_is_yes(self) -> None:
        item = MentionInput(
            "b", "The pane renders what the web_ui does.", _side("m", "web_ui"), "web_ui"
        )
        assert verbatim_identifier(item) is SubjectVerdict.YES

    def test_inside_a_longer_token_abstains(self) -> None:
        assert not occurs_on_boundaries("see web_uix today", "web_ui")
        assert occurs_on_boundaries("see (Web_UI) today", "web_ui")
        item = MentionInput("b", "the release went out", _side("m", "release"), "release")
        assert verbatim_identifier(item) is SubjectVerdict.ABSTAIN

    def test_ladders_list_cheapest_first_and_a_model_rung_last(self) -> None:
        for ladder in (identity_ladder("abc"), mention_ladder("abc")):
            costs = [r.cost for r in ladder.rungs]
            assert costs == sorted(costs)
            assert ladder.rungs[-1].cost is CostClass.MODEL
            assert ladder.rungs[-1].stamp.version == "abc"
        assert (
            VERBATIM_IDENTIFIER.shadow and ALIAS_COLLISION.shadow and EXTERNAL_REF_CONFLICT.shadow
        )


class TestCandidates:
    def test_identity_candidates_join_on_folded_spellings(self) -> None:
        sides = {
            "s1": _side("s1", "Curation Core"),
            "s2": _side("s2", "nothing alike"),
            "m1": _side("m1", "curation core"),
            "m2": _side("m2", "web-ui", "Curation  core"),
        }
        region = StrandedRegion(subjects=("s2", "s1"), beliefs=3)
        found = identity_candidates([region], sides, {"m1", "m2"})
        assert [(k, i.stranded.subject_id, i.main.subject_id) for k, i in found] == [
            ("s1", "s1", "m1"),
            ("s1", "s1", "m2"),
        ]

    def test_scan_prefers_the_longest_spelling(self) -> None:
        index = NameIndex.build([_side("m1", "Claude Code", "Claude"), _side("m2", "Code")])
        found = index.scan("Asked Claude Code (the CLI) about it.")
        assert found == {"m1": "Claude Code", "m2": "Code"}

    def test_short_names_are_not_indexed(self) -> None:
        index = NameIndex.build([_side("m1", "UI")])
        assert index.scan("the UI is fine") == {}

    def test_mention_candidates_skip_linked_subjects(self) -> None:
        sides = {"m1": _side("m1", "web-ui"), "m2": _side("m2", "curation-core")}
        index = NameIndex.build(sides.values())
        region = StrandedRegion(subjects=("s",), beliefs=1, held_by=("h",))
        beliefs = {"s": [("b1", "The web-ui and curation-core agree.", {"s", "m2"})]}
        found = mention_candidates([region], beliefs, index, sides)
        assert [(i.belief_id, i.subject.subject_id, i.matched) for _, i in found] == [
            ("b1", "m1", "web-ui")
        ]


class TestSelection:
    def test_new_regions_largest_first_under_the_cap(self) -> None:
        sizes = {"a": 3, "b": 9, "c": 9, "d": 1}
        assert select_regions(sizes, set(), 2) == ["b", "c"]

    def test_a_carded_region_keeps_its_card_beyond_the_cap(self) -> None:
        sizes = {"a": 3, "b": 9, "c": 9, "d": 1}
        assert select_regions(sizes, {"d"}, 1) == ["b", "d"]

    def test_zero_cap_keeps_only_carded(self) -> None:
        assert select_regions({"a": 3, "b": 2}, {"b"}, 0) == ["b"]

    def test_stake_line(self) -> None:
        line = stake_line(1, 12, "2026-12-15")
        assert line.startswith("This claim alone joins 12 beliefs on 1 subject to the main body")
        assert line.endswith("(graph of 2026-12-15).")
