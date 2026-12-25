# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The pure rules of a written group title: ``core/group_titles.py``.

The answer check, the match rule a stored title is found by, and the choice of
what a title is written from. No store, no model.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from particles.core.group_titles import (
    TITLE_MAX_CHARS,
    BriefClaim,
    StoredTitleKey,
    check_title,
    choose_brief,
    match_titles,
    title_matches,
)

T0 = datetime(2026, 11, 1, tzinfo=UTC)


class TestCheckTitle:
    def test_a_plain_line_is_stored(self) -> None:
        assert check_title("  Observer scope and exposure ", set()) == (
            "Observer scope and exposure",
            "ok",
        )

    @pytest.mark.parametrize(
        ("title", "anchor"),
        [
            ("Obsidian exports and the Particles background", "Particles"),
            ("Particles store files and the dedup pass", "Particles"),
            ("Jeff's standing rules", "Jeff"),
            ("Release process of particles-engine-py", "particles-engine-py"),
            ("What RFC 9110 decided (and why)", "RFC 9110"),
        ],
    )
    def test_an_answer_that_names_the_anchor_is_no_title(self, title: str, anchor: str) -> None:
        assert check_title(title, set(), anchor_name=anchor) == (None, "names the anchor")

    @pytest.mark.parametrize(
        ("title", "anchor"),
        [
            # A common noun in another letter case is not the name.
            ("Retired particles and their successors", "Particles"),
            # Inside a longer identifier the name is another subject's.
            ("Public repos Particles-core-py and Particles-standard", "Particles"),
            ("Store files: Particles.db and its blobs", "Particles"),
            ("Checkouts under /Users/Jeff/src", "Jeff"),
            ("Release process of particles-engine-py", "particles"),
            ("Jeffrey's notes", "Jeff"),
            ("Anything at all", "  "),
        ],
    )
    def test_a_name_inside_another_name_is_not_the_anchor(self, title: str, anchor: str) -> None:
        assert check_title(title, set(), anchor_name=anchor) == (title, "ok")
        # With no anchor given, nothing is compared.
        assert check_title(title, set()) == (title, "ok")

    def test_the_limit_is_eighty_characters(self) -> None:
        assert check_title("x" * TITLE_MAX_CHARS, set())[1] == "ok"
        assert check_title("x" * (TITLE_MAX_CHARS + 1), set()) == (None, "over 80 characters")

    @pytest.mark.parametrize(
        ("answer", "reason"),
        [
            (None, "declined"),
            (12, "not text"),
            ("   ", "empty"),
            ("Two\nlines", "more than one line"),
            ("See https://example.org for more", "carries a URL"),
            ("Docs at www.example.org", "carries a URL"),
            ("**Bold** claims", "carries markup"),
            ("A [link](x) title", "carries markup"),
            ("Uses `code`", "carries markup"),
            ("<b>Markup</b>", "carries markup"),
            ("# A heading", "carries markup"),
            ("An _emphasised_ word", "carries markup"),
        ],
    )
    def test_an_answer_that_fails_is_no_title(self, answer: object, reason: str) -> None:
        assert check_title(answer, set()) == (None, reason)

    def test_an_identifier_is_not_markup(self) -> None:
        # The second trial's scratch check rejected this answer for its
        # underscore; an identifier is not emphasis.
        title = "Security audits pinned to commits, API files and valid_until"
        assert check_title(title, set()) == (title, "ok")
        assert check_title("C* search and snake_case other_names", set())[1] == "ok"

    def test_a_title_another_group_carries_is_refused(self) -> None:
        assert check_title("Release Publishing", {"release publishing"}) == (
            None,
            "repeats another title",
        )


class TestTitleMatches:
    LISTED = ("a", "b", "c", "d")
    MEMBERS = frozenset("abcdef")

    def match(self, group: tuple[str, ...], size: int = 4) -> bool:
        return title_matches(self.LISTED, self.MEMBERS, group, listed_size=size)

    def test_the_same_group_matches(self) -> None:
        assert self.match(("a", "b", "c", "d", "e", "f"))

    def test_one_member_gone_still_matches(self) -> None:
        assert self.match(("a", "b", "c", "e", "f"))

    def test_half_of_the_listed_members_is_not_more_than_half(self) -> None:
        assert not self.match(("a", "b", "e", "f"))

    def test_a_new_core_drops_the_title_though_the_old_core_is_inside(self) -> None:
        # The group merged with a larger one: every listed member is still a
        # member, and the present four most-linked were never in the titled
        # group. The one-way rule would keep the title here; this one does not.
        assert not self.match(("w", "x", "y", "z", "a", "b", "c", "d"))

    def test_an_empty_side_matches_nothing(self) -> None:
        assert not title_matches((), self.MEMBERS, ("a",), listed_size=4)
        assert not self.match(())

    def test_a_group_smaller_than_the_listed_size_is_judged_on_what_it_has(self) -> None:
        assert title_matches(("a", "b"), frozenset("ab"), ("a", "b"), listed_size=12)


class TestMatchTitles:
    def key(self, listed: str, members: str, age_days: int = 0) -> StoredTitleKey:
        return StoredTitleKey(
            listed=tuple(listed),
            members=frozenset(members),
            written_at=T0 - timedelta(days=age_days),
        )

    def test_each_group_takes_the_title_written_for_it(self) -> None:
        stored = [self.key("abc", "abc"), self.key("xyz", "xyz")]
        groups = [("x", "y", "z"), ("a", "b", "c")]
        assert match_titles(stored, groups, listed_size=3) == {0: 1, 1: 0}

    def test_the_newer_of_two_titles_wins(self) -> None:
        stored = [self.key("abc", "abc", age_days=3), self.key("abc", "abcd", age_days=1)]
        assert match_titles(stored, [("a", "b", "c")], listed_size=3) == {0: 1}

    def test_a_title_matches_one_group_at_most(self) -> None:
        stored = [self.key("abc", "abc")]
        groups = [("a", "b", "q"), ("c", "r", "s")]
        assert match_titles(stored, groups, listed_size=3) == {0: 0}

    def test_a_title_of_no_group_is_absent(self) -> None:
        assert match_titles([self.key("abc", "abc")], [("x", "y")], listed_size=3) == {}


def _claim(pid: str, subjects: str, eff: float = 0.5) -> BriefClaim:
    return BriefClaim(
        particle_id=pid,
        content=f"claim  {pid}\nabout {subjects}",
        subject_ids=frozenset(subjects),
        effective_confidence=eff,
    )


class TestChooseBrief:
    def brief(self, **over: object) -> object:
        args: dict[str, object] = {
            "anchor": "A",
            "neighbours": set("bcdx"),
            "claims_of": {
                "b": [
                    _claim("p-anchor", "Ab", 0.99),
                    _claim("p-solo-low", "b", 0.2),
                    _claim("p-solo-high", "b", 0.8),
                    _claim("p-pair", "bc", 0.9),
                ],
                "c": [_claim("p-pair", "bc", 0.9), _claim("p-c", "c", 0.4)],
            },
            "joining": [
                _claim("p-pair", "bc", 0.9),
                _claim("p-three", "bcd", 0.1),
                _claim("p-out", "bx", 0.9),
                _claim("p-cd", "cd", 0.6),
            ],
            "links_inside": {"b": 3, "c": 2},
            "links_total": {"b": 4, "c": 2},
            "listed_size": 2,
            "claims_per_member": 2,
            "joining_claims": 2,
        }
        args.update(over)
        return choose_brief(("b", "c", "d"), **args)  # type: ignore[arg-type]

    def test_a_claim_that_names_the_member_alone_is_preferred(self) -> None:
        brief = self.brief()
        b = brief.listed[0]  # type: ignore[attr-defined]
        # The two claims that name only b come before the more confident ones
        # that also name the anchor or another neighbour.
        assert b.claim_ids == ("p-solo-high", "p-solo-low")

    def test_no_claim_is_quoted_twice(self) -> None:
        brief = self.brief(claims_per_member=4)
        assert brief.listed[0].claim_ids == (  # type: ignore[attr-defined]
            "p-solo-high",
            "p-solo-low",
            "p-anchor",
            "p-pair",
        )
        # The claim c shares with b is already quoted under b.
        assert brief.listed[1].claim_ids == ("p-c",)  # type: ignore[attr-defined]
        assert len(set(brief.basis_particle_ids)) == len(brief.basis_particle_ids)  # type: ignore[attr-defined]

    def test_joining_claims_name_the_most_members_first(self) -> None:
        brief = self.brief()
        # p-out names one member of the group only, so it does not join it,
        # and p-pair is already quoted under c.
        assert brief.joining_ids == ("p-three", "p-cd")  # type: ignore[attr-defined]

    def test_only_the_listed_members_get_claims_and_all_members_are_kept(self) -> None:
        brief = self.brief()
        assert [m.subject_id for m in brief.listed] == ["b", "c"]  # type: ignore[attr-defined]
        assert brief.members == ("b", "c", "d")  # type: ignore[attr-defined]

    def test_a_member_carries_its_links_inside_and_outside_the_group(self) -> None:
        b = self.brief().listed[0]  # type: ignore[attr-defined]
        assert (b.links_inside, b.links_outside) == (3, 1)

    def test_a_claim_is_quoted_on_one_line(self) -> None:
        brief = self.brief()
        assert brief.claims["p-c"] == "claim p-c about c"  # type: ignore[attr-defined]

    def test_the_same_inputs_give_the_same_brief(self) -> None:
        assert self.brief() == self.brief()
