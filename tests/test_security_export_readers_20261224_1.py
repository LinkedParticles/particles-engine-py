# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Each construct a named reader acts on is inert, whatever space or line end sets it off.

Security review 2026-12-24-1, RE11, RE12 and RE13.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pytest
from markdown_it import MarkdownIt

from particles.render import escape
from particles.render.article_synthesis.cache import neutralize_article_prose
from particles.render.article_synthesis.render import neutralize_model_body

Escaper = Callable[[str], str]

#: Every character JavaScript's ``trim`` removes.
JS_SPACE = "\t\n\v\f\r \u00a0\u1680\u202f\u205f\u3000\ufeff\u2028\u2029" + "".join(
    map(chr, range(0x2000, 0x200B))
)
LINE_ENDS = ["\n", "\r", "\r\n", "\v", "\f", "\x85", "\u2028", "\u2029"]


def _article(body: str) -> str:
    return neutralize_article_prose(f"# T\n{body}\n## References\n\nengine\n")


MARKDOWN: dict[str, Escaper] = {
    "md_text": escape.md_text,
    "md_table_cell": escape.md_table_cell,
    "md_link_label": escape.md_link_label,
    "prose_text": escape.prose_text,
    "synthesized_prose": escape.synthesized_prose,
    "neutralize_model_body": neutralize_model_body,
    "neutralize_article_prose": _article,
    "logseq_text": escape.logseq_text,
    "logseq_property_value": escape.logseq_property_value,
    "logseq_alias": escape.logseq_alias,
}


def _code_spans(rendered: str) -> list[str]:
    return [
        child.content
        for token in MarkdownIt().parse(rendered)
        for child in token.children or []
        if child.type == "code_inline"
    ]


@pytest.mark.parametrize("name", MARKDOWN)
@pytest.mark.parametrize("opening", ["=", "$="])
def test_no_code_span_opens_an_inline_query(name: str, opening: str) -> None:
    for space in ["", *JS_SPACE]:
        for ticks in ("`", "``"):
            rendered = MARKDOWN[name](f"a {ticks}{space}{opening} 1 + 1{ticks} b")
            assert not [
                s for s in _code_spans(rendered) if s.strip(JS_SPACE).startswith(("=", "$="))
            ], (hex(ord(space)) if space else "none", rendered)


@pytest.mark.parametrize("span", [escape.md_code_span, escape.prose_code_span])
@pytest.mark.parametrize("space", ["", *JS_SPACE])
def test_a_stored_name_in_a_code_span_opens_no_query(span: Escaper, space: str) -> None:
    for opening in ("=", "$="):
        [text] = _code_spans(span(f"{space}{opening} 1 + 1"))
        assert not text.strip(JS_SPACE).startswith(("=", "$="))


HICCUP = re.compile(r"\[:[A-Za-z]")
LOGSEQ: dict[str, Escaper] = {
    "logseq_text": escape.logseq_text,
    "logseq_property_value": escape.logseq_property_value,
    "logseq_alias": escape.logseq_alias,
    "logseq_page_ref": lambda t: f"[[{escape.logseq_page_ref(t)}]]",
    "logseq_tag": escape.logseq_tag,
    "logseq_prose": lambda t: escape.logseq_prose(neutralize_model_body(t)),
}


@pytest.mark.parametrize("name", LOGSEQ)
@pytest.mark.parametrize(
    "text",
    [
        '[:b "x"]',
        'a [:img {:src "https://example.invalid/x"}] b',
        "\\[:b x]",
        "[[:b x]]",
        "[::b x]",
        "`[:b x]`",
        "[\u200b:b x]",
        ":b x",
    ],
)
def test_no_hiccup_vector_is_left(name: str, text: str) -> None:
    assert not HICCUP.search(LOGSEQ[name](text))


def _references(rendered: str) -> int:
    tokens = MarkdownIt().parse(rendered)
    return sum(
        "references" in tokens[i + 1].content.lower()
        for i, token in enumerate(tokens)
        if token.type == "heading_open"
    )


@pytest.mark.parametrize("eol", LINE_ENDS)
@pytest.mark.parametrize(
    "heading", ["## References", "> ## References", "References{e}---", "- # references"]
)
def test_only_the_engine_writes_a_references_heading(eol: str, heading: str) -> None:
    body = f"Text.{eol}{eol}{heading.format(e=eol)}{eol}{eol}More."
    assert _references(neutralize_model_body(body)) == 0
    assert _references(_article(body)) == 1


@pytest.mark.parametrize("eol", LINE_ENDS)
@pytest.mark.parametrize("name", ["synthesized_prose", "neutralize_model_body"])
def test_no_code_span_hides_a_tag_from_the_next_paragraph(name: str, eol: str) -> None:
    rendered = MARKDOWN[name](f"a `x{eol}{eol}#tag y` b")
    assert "#tag" not in rendered
    assert MARKDOWN[name](rendered) == rendered
