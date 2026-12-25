# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The stitch judges' requests and the parsing of their replies."""

from __future__ import annotations

import pytest

from particles.core.rung_ladder import SubjectVerdict
from particles.core.stitch import IdentityInput, MentionInput, SubjectSide
from particles.ingest.stitch_judge import (
    identity_judge_stamp,
    identity_request,
    mention_judge_stamp,
    mention_request,
    parse_answers,
    run_mention_judge,
)

Y, N, A = SubjectVerdict.YES, SubjectVerdict.NO, SubjectVerdict.ABSTAIN


class TestParse:
    def test_one_verdict_per_item_in_order(self) -> None:
        assert parse_answers('{"q0": "YES", "q1": "no", "q2": "UNSURE"}', 3) == [Y, N, A]

    def test_prose_around_the_object_is_ignored(self) -> None:
        assert parse_answers('Here: {"q1": "YES"} done', 2) == [A, Y]

    @pytest.mark.parametrize("reply", [None, "", "no json", "[1, 2]", "{bad json}"])
    def test_an_unreadable_reply_abstains_on_every_item(self, reply: str | None) -> None:
        assert parse_answers(reply, 2) == [A, A]

    def test_an_out_of_range_or_strange_key_is_dropped(self) -> None:
        assert parse_answers('{"q5": "YES", "x0": "YES", "[q0]": "NO"}', 2) == [N, A]


class TestRequest:
    def test_every_side_is_fenced_with_the_nonce(self) -> None:
        item = IdentityInput(SubjectSide("s", ("A",)), SubjectSide("m", ("A", "B")))
        system, user = identity_request([(item, ["claim a"], ["claim b"])], nonce="N0NCE")
        assert "N0NCE" in system
        assert user.count("N0NCE") >= 4
        assert "Other names: B" in user and "- claim a" in user

    def test_mention_request_names_the_claim_and_subject(self) -> None:
        item = MentionInput("b", "the claim", SubjectSide("t", ("web_ui",)), "web_ui")
        _, user = mention_request([item], nonce="N")
        assert "the claim" in user and "Name: web_ui" in user

    def test_stamps_are_stable_prompt_hashes(self) -> None:
        assert identity_judge_stamp() == identity_judge_stamp()
        assert identity_judge_stamp().name == "identity_judge"
        assert mention_judge_stamp().name == "mention_judge"
        assert identity_judge_stamp().version != mention_judge_stamp().version


@pytest.mark.asyncio
async def test_a_judge_run_parses_the_seams_reply() -> None:
    seen: list[str] = []

    async def call(prompt: str, *, max_tokens: int, system: str | None = None) -> str:
        seen.append(prompt)
        assert system is not None and max_tokens > 0
        return '{"q0": "NO"}'

    item = MentionInput("b", "the claim", SubjectSide("t", ("web_ui",)), "web_ui")
    assert await run_mention_judge([item], call) == [N]
    assert len(seen) == 1
