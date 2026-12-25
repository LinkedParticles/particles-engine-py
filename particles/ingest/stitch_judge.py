# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The stitch ladders' model rungs: ``identity_judge`` and ``mention_judge``.

One prompt per question, one reply format and one parser. A judge reads
stored text (subject names, aliases and beliefs), so its instructions stay in
the system turn and every stored text is fenced (security F3). Each rung's
version is its prompt's hash, so a prompt edit is a new rung that
the owner admits afresh (``consolidation.stitch.judge_admitted``).

The model call is the caller's: :func:`run_identity_judge` and
:func:`run_mention_judge` take it as a parameter, so the caller keeps its test
seam and its breaker.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from particles.core.probe_verdict import prompt_hash
from particles.core.rung_ladder import RungStamp, SubjectVerdict
from particles.core.stitch import IdentityInput, MentionInput, SubjectSide
from particles.llm.breaker import PROBE_MAX_TOKENS
from particles.llm.fencing import data_fence_instruction, fence, make_nonce

__all__ = [
    "IDENTITY_JUDGE",
    "MENTION_JUDGE",
    "JudgeCall",
    "identity_judge_stamp",
    "identity_request",
    "mention_judge_stamp",
    "mention_request",
    "parse_answers",
    "run_identity_judge",
    "run_mention_judge",
]

IDENTITY_JUDGE = "identity_judge"
MENTION_JUDGE = "mention_judge"

#: The reply budget per item, and the floor of a call's.
_TOKENS_PER_ITEM = 24
_MIN_TOKENS = 160

JudgeCall = Callable[..., Awaitable[str | None]]

_IDENTITY_INSTRUCTIONS = (
    "You are curating a knowledge base whose subjects are real-world entities. "
    "The user message holds candidate pairs of subjects, each with a key in "
    "brackets. Each subject shows its name, its other names, and a few claims "
    "filed under it. For each pair, answer whether A and B are the SAME entity:\n"
    "- YES: one entity under two records\n"
    "- NO: two entities. A broad subject beside a more specific one is NO "
    "(a product family and one product in it, an organisation and one of its "
    "teams), and so are two things that merely share a name\n"
    "- UNSURE: you cannot tell\n\n"
    "Return ONLY a JSON object mapping each bracketed key to its answer, e.g. "
    '{"q0": "YES", "q1": "NO"}. No prose.'
)

_MENTION_INSTRUCTIONS = (
    "You are curating a knowledge base whose claims are filed under the "
    "subjects they are about. The user message holds candidate items, each "
    "with a key in brackets: a claim, and a subject with its names. The claim's "
    "text contains one of the subject's names. For each item, answer whether "
    "the claim is ABOUT that subject, so that it should be filed under it too:\n"
    "- YES: the claim says something about this subject\n"
    "- NO: the words name something else, or the subject is incidental\n"
    "- UNSURE: you cannot tell\n\n"
    "Return ONLY a JSON object mapping each bracketed key to its answer, e.g. "
    '{"q0": "YES", "q1": "NO"}. No prose.'
)


def _key(index: int) -> str:
    return f"q{index}"


def _index(key: str) -> int | None:
    text = key.strip().strip("[]").strip().lower()
    if not text.startswith("q") or not text[1:].isdigit():
        return None
    return int(text[1:])


def _subject_text(side: SubjectSide, beliefs: Sequence[str]) -> str:
    lines = [f"Name: {side.name}"]
    others = [s for s in side.spellings[1:] if s.strip()]
    if others:
        lines.append("Other names: " + "; ".join(others))
    for belief in beliefs:
        lines.append(f"- {belief}")
    return "\n".join(lines)


def identity_request(
    items: Sequence[tuple[IdentityInput, Sequence[str], Sequence[str]]],
    *,
    nonce: str | None = None,
) -> tuple[str, str]:
    """``(system, user)`` over pairs, each with a few claims of either subject."""
    nonce = nonce or make_nonce()
    blocks = []
    for i, (item, beliefs_a, beliefs_b) in enumerate(items):
        key = _key(i)
        side_a = fence(_subject_text(item.stranded, beliefs_a), nonce, label=f"{key}_a")
        side_b = fence(_subject_text(item.main, beliefs_b), nonce, label=f"{key}_b")
        blocks.append(f"[{key}]\nA:\n{side_a}\nB:\n{side_b}")
    return f"{_IDENTITY_INSTRUCTIONS}\n\n{data_fence_instruction(nonce)}", "\n\n".join(blocks)


def mention_request(items: Sequence[MentionInput], *, nonce: str | None = None) -> tuple[str, str]:
    """``(system, user)`` over claim and subject items."""
    nonce = nonce or make_nonce()
    blocks = []
    for i, item in enumerate(items):
        key = _key(i)
        blocks.append(
            f"[{key}]\nClaim:\n{fence(item.content, nonce, label=f'{key}_claim')}"
            f"\nSubject:\n{fence(_subject_text(item.subject, ()), nonce, label=f'{key}_subject')}"
        )
    return f"{_MENTION_INSTRUCTIONS}\n\n{data_fence_instruction(nonce)}", "\n\n".join(blocks)


def identity_judge_stamp() -> RungStamp:
    """The identity judge at its prompt's version."""
    placeholder = IdentityInput(
        stranded=SubjectSide("{a}", ("{a}",)), main=SubjectSide("{b}", ("{b}",))
    )
    return RungStamp(
        IDENTITY_JUDGE,
        prompt_hash(*identity_request([(placeholder, (), ())], nonce="{nonce}")),
    )


def mention_judge_stamp() -> RungStamp:
    """The mention judge at its prompt's version."""
    placeholder = MentionInput(
        belief_id="{b}", content="{claim}", subject=SubjectSide("{t}", ("{t}",)), matched="{t}"
    )
    return RungStamp(MENTION_JUDGE, prompt_hash(*mention_request([placeholder], nonce="{nonce}")))


_ANSWERS = {"YES": SubjectVerdict.YES, "NO": SubjectVerdict.NO}


def parse_answers(response: str | None, count: int) -> list[SubjectVerdict]:
    """The reply as one verdict per item, in order; an omitted or unsure item abstains."""
    out = [SubjectVerdict.ABSTAIN] * count
    if not response:
        return out
    text = response.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return out
    try:
        raw: Any = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return out
    if not isinstance(raw, dict):
        return out
    for key, value in raw.items():
        index = _index(str(key))
        verdict = _ANSWERS.get(str(value).strip().upper())
        if index is not None and index < count and verdict is not None:
            out[index] = verdict
    return out


def _max_tokens(count: int) -> int:
    return PROBE_MAX_TOKENS + max(_MIN_TOKENS, _TOKENS_PER_ITEM * count)


async def run_identity_judge(
    items: Sequence[tuple[IdentityInput, Sequence[str], Sequence[str]]], call: JudgeCall
) -> list[SubjectVerdict]:
    """One identity-judge call; a verdict per pair, in order."""
    system, prompt = identity_request(items)
    response = await call(prompt, max_tokens=_max_tokens(len(items)), system=system)
    return parse_answers(response, len(items))


async def run_mention_judge(items: Sequence[MentionInput], call: JudgeCall) -> list[SubjectVerdict]:
    """One mention-judge call; a verdict per item, in order."""
    system, prompt = mention_request(items)
    response = await call(prompt, max_tokens=_max_tokens(len(items)), system=system)
    return parse_answers(response, len(items))
