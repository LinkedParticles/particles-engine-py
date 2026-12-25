# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""The tool menu: what ``tools/list`` says about each tool.

A tool's docstring has two parts. The paragraphs before its first section
header say what the tool is for, which is what an agent reads to choose a
tool. The ``Args:`` and ``Returns:`` blocks are a manual, read only once the
tool is chosen. A client puts every listed description in the model's context
for the whole session, so a tool that is rarely called costs its manual in
every session and repays it in few.

``mcp.bare_tools`` names the tools that are listed by the first part alone.
Their manuals stay one call away, through the ``tool_help`` tool, which is
registered whenever at least one tool is listed bare. The tool functions, their
input schemas and their results are unchanged.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterable
from typing import Any

HELP_TOOL_NAME = "tool_help"

#: Appended to the server instructions when a tool is listed bare.
HELP_INSTRUCTIONS = (
    " Some tools are listed by a short description alone; `tool_help` returns "
    "a tool's argument notes and the shape of its result."
)

_SECTION = re.compile(
    r"^(Args|Arguments|Returns|Raises|Yields|Note|Notes|Example|Examples):[ \t]*$", re.M
)


def split_manual(doc: str) -> tuple[str, str]:
    """Split a tool docstring into its menu text and its manual.

    Args:
        doc: The tool function's docstring, already dedented.

    Returns:
        The text before the first Google-style section header, and the text
        from that header on. The manual is empty when the docstring has no
        section.
    """
    m = _SECTION.search(doc)
    if m is None:
        return doc.strip(), ""
    return doc[: m.start()].strip(), doc[m.start() :].strip()


def bare_description(fn: Callable[..., Any]) -> str | None:
    """The description a bare listing gives ``fn``, or ``None`` to list it whole.

    A tool whose docstring has no manual is listed whole: there is nothing to
    move, and a pointer to ``tool_help`` would be longer than what it saves.
    """
    menu, manual = split_manual(inspect.getdoc(fn) or "")
    if not menu or not manual:
        return None
    return f'{menu}\n\nArguments and result: call {HELP_TOOL_NAME}(name="{fn.__name__}").'


def make_tool_help(fns: Iterable[Callable[..., Any]]) -> Callable[..., Any]:
    """Build the ``tool_help`` tool over the registered tool functions.

    Args:
        fns: Every tool function the server registers, bare or not. A full
            tool's manual is served too, so an agent that asks is answered.

    Returns:
        The async tool function to register.
    """
    docs = {fn.__name__: inspect.getdoc(fn) or "" for fn in fns}

    async def tool_help(name: str) -> str:
        """Return one tool's manual: its argument notes and the shape of its result.

        Call it once before the first call to a tool whose listing ends with
        a pointer here. It reads no store and costs nothing.

        Args:
            name: The tool's name, as ``tools/list`` gives it.

        Returns:
            The tool's full description. For an unknown name, a line naming
            the tools that have one.
        """
        doc = docs.get(name)
        if doc is None:
            return f"No tool named {name!r}. Tools: {', '.join(sorted(docs))}."
        return doc

    return tool_help
