# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Text conversion stays bounded by the document's size (security review RC11)."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from pathlib import Path

import pytest

import particles
from particles.extraction.convert import MAX_EXPANSION, html_to_markdown, off_loop

#: Every directory of the package: it spans two in a published engine checkout,
#: whose Client half comes from the installed core distribution.
_ROOTS = [Path(p) for p in particles.__path__]

_NESTED = {
    "quotes": "<blockquote>a",
    "quoted paragraphs": "<blockquote><p>a",
    "bullets": "<ul><li>a",
    "numbers": "<ol><li>a",
    "quotes in lists": "<ul><li><blockquote>a",
    "preformatted": "<blockquote><pre>a\n",
    "definitions": "<dl><dd>a",
    "tables": "<table><tr><td>a",
}


@pytest.mark.parametrize("markup", _NESTED.values(), ids=_NESTED.keys())
def test_nested_markup_costs_in_proportion_to_its_size(markup: str) -> None:
    def cost(n: int) -> tuple[int, float]:
        html = "<html>" + markup * n
        start = time.process_time()
        out = html_to_markdown(html)
        assert len(out) < MAX_EXPANSION * len(html), "control: the backstop did not cut this"
        assert out.count("a") == n, "no text is lost"
        return len(out), time.process_time() - start

    (small, _), (large, seconds) = cost(1000), cost(4000)
    assert large <= 5 * small
    assert seconds < 10


def test_text_after_many_closed_levels_is_unquoted() -> None:
    html = "<html>" + "<blockquote>" * 30 + "deep" + "</blockquote>" * 30 + "<p>after</p>"
    lines = [line for line in html_to_markdown(html).splitlines() if line.strip()]
    assert lines[-1] == "after"
    assert "deep" in lines[0]


def test_an_ordinary_page_converts_as_html2text_does() -> None:
    import html2text

    html = (
        "<html><h1>T</h1><p>One <b>two</b>.<ul><li>a<ol><li>b</ol><li>c</ul>"
        "<blockquote>q<blockquote>r</blockquote>s</blockquote><pre>x\n y</pre><p>end"
    )
    plain = html2text.HTML2Text()
    plain.ignore_links = plain.ignore_images = True
    plain.body_width = 0
    assert html_to_markdown(html) == plain.handle(html)


@pytest.mark.parametrize("unit", ["<", "<a", "<br", "</p", "<br ", "\n"])
def test_status_text_costs_in_proportion_to_its_size(unit: str) -> None:
    from particles.extraction.mastodon import _html_to_text

    start = time.process_time()
    _html_to_text(unit * 200_000)
    # Quadratic, this takes minutes; linear, a fraction of a second.
    assert time.process_time() - start < 5


async def test_the_loop_serves_while_a_conversion_runs() -> None:
    release = threading.Event()
    task = asyncio.create_task(off_loop(release.wait, 10))
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    assert await task is True


async def test_a_conversion_past_its_limit_is_abandoned() -> None:
    release = threading.Event()
    try:
        with pytest.raises(TimeoutError):
            await off_loop(release.wait, 10, seconds=0.01)
    finally:
        release.set()


async def test_a_conversion_error_reaches_the_caller() -> None:
    with pytest.raises(ValueError, match="invalid literal"):
        await off_loop(int, "x")


def test_one_module_turns_html_into_text() -> None:
    """No other module runs html2text, so none can skip the bound."""
    users = {
        p.name
        for root in _ROOTS
        for p in root.rglob("*.py")
        if re.search(r"^\s*(?:import|from) html2text", p.read_text("utf-8"), re.M)
    }
    assert users == {"convert.py"}


def test_a_long_decimal_keeps_the_form_it_was_given() -> None:
    from rdflib import XSD, Literal

    from particles.extraction.rdf import bounded_decimals

    with bounded_decimals():
        assert str(Literal("1e4000000", datatype=XSD.decimal)) == "1e4000000"
        assert str(Literal("1e-4000000", datatype=XSD.decimal)) == "1e-4000000"
        assert str(Literal("1.50e2", datatype=XSD.decimal)) == "150"
        assert str(Literal("01", datatype=XSD.integer)) == "1"
    assert str(Literal("1e2000", datatype=XSD.decimal)) == "1" + "0" * 2000


def test_no_coroutine_converts_a_document_on_the_event_loop() -> None:
    """A conversion called from ``async`` code goes through ``off_loop`` (RC11)."""
    import ast

    converts = {
        "content_to_text",
        "extraction_text",
        "extractor_view_text",
        "html_to_markdown",
        "decide_partial_keep",
    }
    found, on_loop = 0, []
    sources = [(base, path) for base in _ROOTS for path in sorted(base.rglob("*.py"))]
    for root, path in sources:
        if "cli" in path.relative_to(root).parts:
            continue  # a command serves nobody else while it reads
        for fn in ast.walk(ast.parse(path.read_text("utf-8"))):
            if not isinstance(fn, ast.AsyncFunctionDef):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                name = node.func.id if isinstance(node.func, ast.Name) else ""
                if name in converts:
                    on_loop.append(f"{path.relative_to(root)}:{node.lineno}")
                found += name == "off_loop"
    assert found >= 8, "control: the scan finds the conversions that leave the loop"
    assert on_loop == []
