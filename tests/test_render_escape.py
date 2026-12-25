# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Each escaping function keeps stored text inert in its own output context.

The functions of :mod:`particles.render.escape` (security review 2026-10-28-1,
O1, O2, O37, O38), each checked by parsing what it writes in its context.
Pure; no store.
"""

from __future__ import annotations

import csv
import io
import re

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from markdown_it import MarkdownIt

from particles.render import escape
from particles.render.escape import (
    anki_deck,
    anki_field,
    identifier,
    logseq_alias,
    logseq_page_ref,
    logseq_property_key,
    logseq_property_value,
    logseq_tag,
    logseq_text,
    md_code_span,
    md_link,
    md_link_label,
    md_table_cell,
    md_text,
    prose_text,
    synthesized_prose,
    wikilink,
    wikilink_target,
    yaml_scalar,
)

# Text with no surrogate code points, which no file the exporters write can hold.
_TEXT = st.text(st.characters(blacklist_categories=("Cs",)), max_size=80)
_MD = MarkdownIt("commonmark").enable("table")


def _blocks(markdown: str) -> list[str]:
    return [t.type for t in _MD.parse(markdown)]


class TestMarkdownText:
    @given(_TEXT)
    @settings(max_examples=300, deadline=None)
    def test_any_text_is_at_most_one_paragraph_with_no_html_or_image(self, text: str) -> None:
        tokens = _MD.parse(md_text(text))
        assert {t.type for t in tokens} <= {"paragraph_open", "paragraph_close", "inline"}
        kinds = {c.type for t in tokens for c in t.children or []}
        assert not kinds & {"html_inline", "image"}, kinds

    @given(_TEXT)
    @settings(max_examples=200, deadline=None)
    def test_any_text_stays_inside_its_list_item(self, text: str) -> None:
        tokens = _MD.parse(f"- {md_text(text)}\n")
        assert [t.type for t in tokens].count("list_item_open") == 1
        assert [t.type for t in tokens].count("bullet_list_open") == 1

    @given(_TEXT)
    @settings(max_examples=200, deadline=None)
    def test_any_text_stays_inside_one_callout(self, text: str) -> None:
        tokens = _MD.parse(f"> [!info] Title\n> {md_text(text)}\n>\n> {md_text(text)}\n")
        assert [t.type for t in tokens].count("blockquote_open") == 1
        inner = {t.type for t in tokens} - {"blockquote_open", "blockquote_close"}
        assert inner <= {"paragraph_open", "paragraph_close", "inline"}, inner

    def test_line_leading_block_markers_read_as_text(self) -> None:
        for text in ("# h", "> q", "- i", "+ i", "* i", "1. i", "2) i", "---", "===", "| a |"):
            assert _blocks(md_text(text)) == ["paragraph_open", "inline", "paragraph_close"], text

    def test_a_wikilink_stays_a_link(self) -> None:
        assert md_text("see [[Home]]") == "see [[Home]]"

    def test_a_callout_header_and_a_block_id_are_escaped(self) -> None:
        assert md_text("[!success] ok").startswith("\\[")
        assert md_text("text ^p-deadbeef").endswith("\\^p-deadbeef")


class TestYamlScalar:
    @given(_TEXT)
    @settings(max_examples=300, deadline=None)
    def test_any_text_round_trips_as_one_key(self, text: str) -> None:
        doc = f"tags:\n  - {yaml_scalar(text)}\nkey: {yaml_scalar(text)}\n"
        assert "\n" not in yaml_scalar(text)
        assert yaml.safe_load(doc) == {"tags": [text], "key": text}

    def test_numbers_and_booleans_keep_their_type(self) -> None:
        assert yaml.safe_load(f"k: {yaml_scalar(0.75)}") == {"k": 0.75}
        assert yaml.safe_load(f"k: {yaml_scalar(12)}") == {"k": 12}
        assert yaml.safe_load(f"k: {yaml_scalar(True)}") == {"k": True}
        assert yaml.safe_load(f"k: {yaml_scalar(float('nan'))}") == {"k": "nan"}

    def test_a_line_break_yaml_alone_reads_is_escaped(self) -> None:
        for ch in ("\x85", " ", " ", "\x7f"):
            assert ch not in yaml_scalar(f"a{ch}b")


class TestTableCell:
    @given(_TEXT)
    @settings(max_examples=200, deadline=None)
    def test_any_text_stays_in_its_own_column(self, text: str) -> None:
        cell = md_table_cell(text) or "x"
        table = f"| a | b |\n|---|---|\n| {cell} | z |\n"
        tokens = _MD.parse(table)
        row = [t.type for t in tokens][[t.type for t in tokens].index("tbody_open") :]
        assert row.count("td_open") == 2, table


class TestLinks:
    def test_a_wikilink_target_cannot_close_the_link_or_point_elsewhere(self) -> None:
        assert wikilink_target("a]] ![[b|c#d^e") == "a)) !((b-c-d-e"
        assert wikilink("x]]", "y]]") == "[[x))|y))]]"

    def test_only_an_http_uri_becomes_a_link_target(self) -> None:
        assert md_link("x", "javascript:x") == "x (javascript:x)"
        link = md_link("x", "https://a.invalid/ ){{b}}")
        assert link == "[x](https://a.invalid/%20%29%7B%7Bb%7D%7D)"

    def test_a_code_span_cannot_be_left(self) -> None:
        assert md_code_span("a`b\nc") == "`a'b c`"


class TestLogseq:
    @given(_TEXT)
    @settings(max_examples=200, deadline=None)
    def test_block_text_and_property_values_hold_no_property_macro_or_break(
        self, text: str
    ) -> None:
        for out in (logseq_text(text), logseq_property_value(text), logseq_alias(text)):
            assert "\n" not in out and "\r" not in out
            assert "::" not in out and "{{" not in out

    def test_an_alias_is_one_alias(self) -> None:
        assert "," not in logseq_alias("Smith, John")

    def test_a_property_key_is_one_key(self) -> None:
        assert logseq_property_key("nmo:hasShape") == "nmo:hasShape"
        assert logseq_property_key("a:: b\nc") == "a:-b-c"

    def test_a_page_ref_and_a_tag_cannot_close_early(self) -> None:
        # Brackets and braces become parentheses, and a run of them one, so
        # the name also holds no ``((uuid))`` block reference (AA32).
        assert logseq_page_ref("a]] {{q}} <i> k:: v") == "a) (q) -i- k: v"
        assert logseq_tag("ml/optimizers") == "#ml/optimizers"
        assert logseq_tag("two words]]") == "#[[two words)]]"


class TestAnki:
    @given(_TEXT, _TEXT)
    @settings(max_examples=200, deadline=None)
    def test_any_fields_make_one_card_of_three_fields(self, front: str, back: str) -> None:
        line = "\t".join((anki_field(front), anki_field(back, line_separator="<br>"), "t"))
        assert "\n" not in line and "\r" not in line
        rows = list(csv.reader(io.StringIO(line), delimiter="\t", quotechar='"'))
        assert len(rows) == 1 and len(rows[0]) == 3, rows

    def test_a_deck_name_adds_no_sub_deck(self) -> None:
        assert anki_deck("a::b\nc") == "a:b c"


class TestEntityForm:
    @given(_TEXT)
    @settings(max_examples=200, deadline=None)
    def test_prose_text_is_one_paragraph_the_backstop_leaves_unchanged(self, text: str) -> None:
        out = prose_text(text)
        assert synthesized_prose(out) == out
        assert {t.type for t in _MD.parse(out)} <= {"paragraph_open", "paragraph_close", "inline"}


def test_an_identifier_keeps_a_uuid_and_drops_markup() -> None:
    assert identifier("0a1b2c3d-4e5f") == "0a1b2c3d-4e5f"
    assert identifier("<img src") == "-img-src"


#: Pieces that make the constructs of RC16 and RC17 likely in a drawn text.
_MARKUP = st.lists(
    st.sampled_from(
        ["`", "``", "\\", ":", "::", "#", "#tag", "[", "]", "(", ")", "{{", "{{c1::", "}}", " "]
        + [
            "[latex]",
            "[/latex]",
            "[$]",
            "[$$]",
            "[sound:",
            "[anki:tts",
            "\\(",
            "\\[",
            "a",
            "key",
            "1",
        ]
    ),
    max_size=14,
).map("".join)


#: Every function that writes stored text where Markdown is read.
_INLINE = {
    "logseq_alias": escape.logseq_alias,
    # Always written inside ``[[…]]``, where a hash is part of the name.
    "logseq_page_ref": lambda text: f"[[{escape.logseq_page_ref(text)}]]",
    "logseq_prose": escape.logseq_prose,
    "logseq_property_value": escape.logseq_property_value,
    "logseq_text": logseq_text,
    "md_link": lambda text: md_link(text, "https://example.org/"),
    "md_link_label": md_link_label,
    "md_table_cell": md_table_cell,
    "md_text": md_text,
    "prose_text": prose_text,
    "synthesized_prose": synthesized_prose,
    "wikilink": lambda text: wikilink(text, text),
    "wikilink_target": wikilink_target,
}


class TestInlineMarkup:
    """Stored text opens no code span, sets no field and adds no tag (RC17)."""

    @given(_MARKUP)
    @settings(max_examples=600, deadline=None)
    def test_the_engines_code_span_after_it_stays_whole(self, text: str) -> None:
        for shown in (md_text(text), logseq_text(text)):
            (inline,) = [t for t in _MD.parse(f"x {shown} `p-12345678` y") if t.type == "inline"]
            spans = [c.content for c in inline.children or [] if c.type == "code_inline"]
            assert spans[-1:] == ["p-12345678"], shown

    @given(_MARKUP)
    @settings(max_examples=600, deadline=None)
    def test_no_field_and_no_tag_is_live(self, text: str) -> None:
        shown = md_text(text)
        assert "::" not in shown
        # Outside code spans, where no app reads a tag, each hash is escaped.
        outside = re.sub(r"(?<![\\`])(`+)(?!`).*?(?<!`)\1(?!`)", "", shown)
        assert not re.search(r"(?:^|\s)#[A-Za-z]", outside), shown

    @pytest.mark.parametrize("name", sorted(_INLINE))
    @given(_MARKUP)
    @settings(
        max_examples=300, deadline=None, suppress_health_check=[HealthCheck.differing_executors]
    )
    def test_every_markdown_function_leaves_no_live_markup(self, name: str, text: str) -> None:
        shown = _INLINE[name](text)
        for line in shown.split("\n"):
            assert "::" not in line, shown
            outside = re.sub(r"(?<![\\`])(`+)(?!`).*?(?<!`)\1(?!`)", "", line)
            outside = re.sub(r"\[\[[^\[\]]*\]\]", "", outside)
            assert not re.search(r"(?:^|\s)#[A-Za-z]", outside), shown
        last = shown.split("\n")[-1]
        tokens = _MD.parse(f"x {last} `p-12345678` y")
        spans = [c.content for t in tokens for c in t.children or [] if c.type == "code_inline"]
        assert spans[-1:] == ["p-12345678"], shown

    @pytest.mark.parametrize("name", sorted(set(_INLINE) - {"logseq_page_ref"}))
    @pytest.mark.parametrize("text", ["a #`x`b", "a #`\\`b", "`` #`\\`a", "a ##`x`"])
    def test_a_hash_before_a_kept_code_span_opens_no_tag(self, name: str, text: str) -> None:
        shown = _INLINE[name](text)
        live = re.sub(r"\\[!-/:-@\[-`{-~]", "", shown)
        assert "#`" not in live, shown

    @pytest.mark.parametrize("name", sorted(set(_INLINE) - {"logseq_page_ref"}))
    @pytest.mark.parametrize("before", ["", " ", "a ", "_", "*", "(", "&", "/", "[[", "é ", "`x`"])
    @pytest.mark.parametrize("backslashes", range(5))
    def test_no_run_of_backslashes_keeps_markup_live(
        self, name: str, before: str, backslashes: int
    ) -> None:
        """Whether a mark is escaped rests on every backslash before it, not the last."""
        for mark in ("#name", "##name", "key:: value", "`"):
            shown = _INLINE[name](f"{before}{chr(92) * backslashes}{mark}")
            assert "::" not in shown
            if name in ("wikilink", "wikilink_target", "md_link_label"):
                # A link's text, where a backslash is not reliably an escape.
                assert not re.search(r"#name|`", shown), shown
                continue
            # Take each escape pair out, as CommonMark reads them: what is left is live.
            live = re.sub(r"\\[!-/:-@\[-`{-~]", "", shown)
            assert "#name" not in live, shown
            assert live.count("`") % 2 == 0, shown

    def test_every_escaper_is_classified(self) -> None:
        """A new function joins ``_INLINE``, or says here why it holds no Markdown."""
        other = {
            # One whole code span, whose text no app reads as markup.
            "md_code_span",
            "prose_code_span",
            # The engine's own tag: a hash is the point, and its name is a page ref.
            "logseq_tag",
            # Not Markdown: YAML, Anki, spreadsheets, bare tokens, plain text.
            "yaml_scalar",
            "anki_deck",
            "anki_field",
            "csv_cell",
            "csv_cell_text",
            "csv_row",
            "identifier",
            "logseq_property_key",
            "with_line_feeds",
            "without_format_chars",
        }
        assert set(_INLINE) | other == set(escape.__all__)
        assert not set(_INLINE) & other

    @given(_MARKUP)
    @settings(max_examples=2000, deadline=None)
    def test_the_entity_form_is_unchanged_by_a_second_pass(self, text: str) -> None:
        for form in (synthesized_prose, prose_text, escape.logseq_prose):
            once = form(text)
            assert form(once) == once

    def test_ordinary_text_is_unchanged(self) -> None:
        for text in (
            "Run `particles lint` and `a # b` at 10:30.",
            "See https://example.org/page#part for item #12.",
            "Uses C# and F# at a ratio of 3:1",
            "See https://example.org/#part and [[#heading]].",
        ):
            assert md_text(text) == text
            assert synthesized_prose(text) == text
        assert md_link_label("https://example.org/#part") == "https://example.org/#part"
        # Logseq reads a number as a tag's name, and Obsidian does not.
        assert logseq_text("item #12") == r"item \#12"


class TestAnkiMarkup:
    """Stored text renders and plays nothing on a card (RC16)."""

    @given(_MARKUP)
    @settings(max_examples=600, deadline=None)
    def test_no_marker_anki_reads_is_left(self, text: str) -> None:
        shown = anki_field(text)
        assert not re.search(
            r"\[/?(?:latex|\${1,2})\]|\[(?:sound|anki):|\\[()\[\]]|\{\{", shown, re.I
        )
