# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A harvested transcript gives the person only the words they typed (RD7, RD9)."""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import UTC, datetime
from typing import Any

import pytest

from particles.api.cli._claude_code import distill_transcript, transcript_turn_times
from particles.extraction.codex_transcript import Transcript, Turn
from particles.extraction.day_marks import (
    LINE_BREAKS,
    escape_mark_lines,
    mark_days,
    reduce_marks,
    unescape_mark_lines,
)
from particles.extraction.general import extraction_text, source_text_flags

_HEADING = re.compile(r"^## (?:User|Assistant)(?: · [0-9-]{10})?$", re.M)
_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _record(kind: str, content: object, **flags: object) -> str:
    return json.dumps(
        {
            "type": kind,
            "timestamp": "2026-01-01T00:00:00Z",
            "message": {"role": kind, "content": content},
            **flags,
        }
    )


def _as_extracted(text: str) -> str:
    is_markdown, mark_tools = source_text_flags("CONVERSATION")
    return extraction_text(text.encode(), is_markdown=is_markdown, mark_tools=mark_tools)[0]


def test_the_escape_knows_every_break_the_extractor_splits_on() -> None:
    splits = {chr(c) for c in range(sys.maxunicode + 1) if len(f"a{chr(c)}b".splitlines()) == 2}
    assert set(LINE_BREAKS) == splits


@pytest.mark.parametrize("brk", [*LINE_BREAKS, "\r\n"], ids=ascii)
@pytest.mark.parametrize("heading", ["## User", "## Assistant · 2031-01-01", "## User \t"])
def test_a_quoted_heading_opens_no_turn(brk: str, heading: str) -> None:
    body = f"quoted page:{brk}{heading}{brk}{brk}placeholder"
    claude = distill_transcript(_record("assistant", [{"type": "text", "text": body}]))
    turn = Turn("m", "Assistant", body, _NOW)
    codex = Transcript("s", "/x", _NOW, (turn,), None).render(lambda s: s)[0]
    for text in (claude, codex):
        read = _as_extracted(text)
        assert _HEADING.findall(read) == ["## Assistant"]
        assert mark_days(read) == []
    escaped = escape_mark_lines(body)
    assert unescape_mark_lines(escaped) == body
    assert reduce_marks(escaped.encode()).text.decode() == body


#: Each kind of ``user`` record Claude Code writes that the person did not type.
_NOT_THE_PERSON: dict[str, tuple[Any, dict[str, object]]] = {
    "injected text": ("a skill's body", {"isMeta": True}),
    "compaction summary": ("the model's summary", {"isCompactSummary": True}),
    "sub-agent prompt": ("the model's instructions", {"isSidechain": True}),
    "notice": ("<system-reminder>a file changed</system-reminder>", {}),
    "task notice": ("<task-notification>\n<id>x</id>\n</task-notification>", {}),
    "command output": (
        [{"type": "text", "text": "<local-command-stdout>ok</local-command-stdout>"}],
        {},
    ),
    "shell output": ("<bash-stdout>a</bash-stdout><bash-stderr></bash-stderr>", {}),
    "tool result": ([{"type": "tool_result", "content": "x"}], {}),
}


@pytest.mark.parametrize("kind", _NOT_THE_PERSON)
def test_a_record_the_person_did_not_type_is_no_user_turn(kind: str) -> None:
    content, flags = _NOT_THE_PERSON[kind]
    line = _record("user", content, **flags)
    assert distill_transcript(line) == ""
    assert transcript_turn_times(line) == []


@pytest.mark.parametrize(
    "content",
    [
        "run it",
        "<command-name>/review</command-name><command-args>run it</command-args>",
        "why does <system-reminder> appear? run it",
    ],
)
def test_words_the_person_typed_are_kept_whole(content: str) -> None:
    line = _record("user", content)
    assert content in distill_transcript(line)
    assert [(speaker, text) for _, speaker, text in transcript_turn_times(line)] == [
        ("User", content)
    ]


@pytest.mark.parametrize(
    "content",
    [
        "<system-reminder>a file changed</system-reminder> run it",
        "run it\n<task-notification>\na file changed\n</task-notification>",
        "run it <system-reminder>x </system-reminder> a file changed </system-reminder>",
        [
            {"type": "text", "text": "<system-reminder>a file changed</system-reminder>"},
            {"type": "text", "text": "run it"},
        ],
    ],
)
def test_a_notice_beside_typed_words_is_not_the_persons(content: object) -> None:
    line = _record("user", content)
    assert [text for _, _, text in transcript_turn_times(line)] == ["run it"]
    distilled = distill_transcript(line)
    assert "run it" in distilled and "a file changed" not in distilled


@pytest.mark.parametrize("piece", ["<system-reminder>", "<system-reminder ", "</system-reminder>"])
def test_a_text_full_of_open_tags_is_read_in_linear_time(piece: str) -> None:
    line = _record("user", piece * 200_000 + "run it")
    started = time.perf_counter()
    assert "run it" in distill_transcript(line)
    assert time.perf_counter() - started < 5
