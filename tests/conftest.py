# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest fixtures — the Engine (private monorepo) half.

The Client-pure fixtures live in ``tests/_client_fixtures.py`` and are
re-exported below; both exported trees receive that module verbatim so the two
suites cannot drift (D4). Everything defined *here* touches Engine
modules (``particles.db``, the stores, ``particles.ingest``,
``particles.api.cli``) and therefore rides the Engine repo only.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import pwd
import re
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession

from tests import _source_tree

# Re-exported, not redefined: pytest picks the `pytest_configure` hook and the
# autouse fixtures up off this module's namespace. Keep the list exhaustive —
# a name dropped here silently disables that fixture for the whole suite.
from tests._client_fixtures import (  # noqa: F401
    no_embedding_model,
    no_env_leak,
    no_git_redirect,
    no_live_llm,
    pytest_configure,
    reset_client_state,
    restore_logger_levels,
)
from tests._seam_guard import SeamGuard

_SEAM_GUARD = SeamGuard()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    """Record the ``particles`` functions before any fixture can patch them."""
    _SEAM_GUARD.record()
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(
    item: pytest.Item, nextitem: pytest.Item | None
) -> Generator[None, None, None]:
    """Fail a test whose teardown left a ``particles`` function replaced.

    Runs after every fixture has torn down, so whatever ``monkeypatch``,
    ``unittest.mock.patch`` and the fixtures' own cleanup put back is already
    back. A function still replaced here stays replaced for every later test on
    the worker, so the guard restores it and fails this test, the one that
    leaked it (``tests/_seam_guard.py``). The restore runs even when a
    fixture's own teardown raised, so that error is reported and the leak still
    goes no further.
    """
    try:
        result = yield
    finally:
        leaked = _SEAM_GUARD.restore_leaks()
    if leaked:
        pytest.fail(
            "teardown left these functions replaced (restored now): "
            + ", ".join(leaked)
            + ". Patch a seam through one undo stack: monkeypatch in the fixture"
            " as well as the test, never unittest.mock.patch around a yield.",
            pytrace=False,
        )
    return result


@pytest.fixture(scope="module", autouse=True)
def release_parsed_sources() -> Generator[None, None, None]:
    """Free the static guards' shared parse trees when each test module ends.

    ``tests/_source_tree.py`` shares one parse of each package module among a
    module's guard tests; the trees of the whole package hold about 220 MB, too
    much to keep on every xdist worker for the rest of the session.
    """
    yield
    _source_tree.clear()


@pytest.fixture(autouse=True)
def clear_subject_cache(reset_client_state: None) -> None:  # noqa: F811
    """Engine half of the per-test global reset.

    The Client half — ``reset_config()`` + ``set_client(None)`` — is
    ``reset_client_state`` in ``tests/_client_fixtures.py``; it runs for both
    trees. This fixture adds the Engine-only globals on top, and takes the
    Client half as a parameter so the two halves keep the ordering the single
    pre-split fixture had (config reset first, then the Engine caches). pytest
    resolves fixtures by parameter name, so that parameter shadowing the
    re-exported name above is the idiom rather than a redefinition — hence the
    ``F811`` suppression.
    """
    from particles.ingest.subject_resolver import clear_cache

    # Importing the seam registers its reset hook: the
    # reset_config() in reset_client_state then clears the circuit
    # breaker and the probe-failure counter uniformly — no per-global conftest
    # poking needed.
    from particles.operations import _llm  # noqa: F401

    clear_cache()
    # Reset the CLI output settings context var: it is set by
    # configure_output() and, being a process-global context var, would otherwise
    # leak an explicit --progress/--quiet from one test into the next (e.g. into a
    # heartbeat no-op-off-a-TTY assertion).
    from particles.api.cli._output import _CURRENT, OutputSettings

    _CURRENT.set(OutputSettings())


@pytest.fixture(autouse=True)
def disarm_egress_backstop() -> Generator[None, None, None]:
    """Leave the process-wide no-egress backstop disarmed after every test.

    Every engine request runs the serving checks, which arm the backstop for
    the test's ``network.egress`` (security review 2026-10-25, Q10 and Q46), and
    a test that configures ``none`` would otherwise leave it refusing lookups
    and connects in the tests after it on the same worker.
    """
    yield
    from particles import egress

    egress.disarm_backstop()


@pytest.fixture(autouse=True)
def second_reading_confirms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extraction's second reading of a contradiction confirms by default.

    The ladder tests script the first probe and nothing else; with no key the
    reading would fail, which drops a cross-entry pair's signal. The default
    here is the reading that changes nothing, so those tests keep asserting
    today's outcomes. A test of the reading itself patches
    ``particles.ingest.second_reading._llm_verify_contradiction`` again (or
    ``read_pair``); the census's own calls go through
    ``operations.lint.contradictions`` and are untouched.
    """
    from particles.ingest import second_reading

    async def _confirm(
        a: second_reading.ClaimContext, b: second_reading.ClaimContext
    ) -> second_reading.ProbeVerdict:
        return second_reading.ProbeVerdict(
            usable=True, contradicts=True, description="confirmed (test default)"
        )

    monkeypatch.setattr(second_reading, "_llm_verify_contradiction", _confirm)


@pytest.fixture(autouse=True)
def cached_particles_stay_unchanged() -> Generator[None, None, None]:
    """Fail any test whose code changes a particle the candidate cache shares.

    The cache (:mod:`particles.store.candidate_cache`) hands every reader in a
    process the same ``Particle`` objects, and the extraction pipeline and the
    maintenance passes read through it. A reader that wrote into one would
    change what every later reader is served, and nothing would raise. Each
    cached particle is compared with what it was decoded as, every time the
    cache serves it and again at teardown. It patches by hand rather than through
    ``monkeypatch``: requesting that fixture here would set it up before
    ``no_env_leak`` and so tear it down after, which reports every test's own
    ``monkeypatch.setenv`` as a leak.
    """
    from particles.store import candidate_cache

    decoded: dict[int, tuple[Any, dict[str, Any]]] = {}
    real_entry = candidate_cache._entry
    real_select = candidate_cache._select

    def check(particles: Any) -> None:
        for p in particles:
            kept = decoded.get(id(p))
            if kept is not None and p.model_dump() != kept[1]:
                pytest.fail(f"a reader changed cached particle {p.id} in place")

    def entry(row: Any, rowid: int) -> Any:
        made = real_entry(row, rowid)
        decoded[id(made.particle)] = (made.particle, made.particle.model_dump())
        return made

    def select(state: Any, min_confidence: float, allowed: Any) -> Any:
        check(e.particle for e in state.ordered)
        return real_select(state, min_confidence, allowed)

    candidate_cache._entry = entry  # type: ignore[assignment]
    candidate_cache._select = select  # type: ignore[assignment]
    try:
        yield
    finally:
        candidate_cache._entry = real_entry  # type: ignore[assignment]
        candidate_cache._select = real_select  # type: ignore[assignment]
    check(p for p, _ in decoded.values())


# The engine's bearer-token pair: the key the server expects, and the
# token an HTTP client sends to it.
_ENGINE_BEARER_VARS = ("PARTICLES_API_KEY", "PARTICLES_ENGINE_TOKEN", "PARTICLES_ENGINE_TOKEN_FILE")


@pytest.fixture(autouse=True)
def no_engine_bearer(no_env_leak: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Start every test from an unset engine bearer, whatever the shell exports.

    With ``PARTICLES_API_KEY`` exported, auth stops being the ``dev-key``
    no-op the suite assumes, and every in-process request the tests make
    without a bearer came back 401: 129 failures, and the pre-commit unit
    suite refused every commit. A test that exercises auth sets the variable
    itself, which overrides this. The fixture lives here rather than in
    ``_client_fixtures.py`` because only Engine code (``particles.api``)
    reads either variable.

    It takes ``no_env_leak`` as a parameter to pin the order: pytest sets up
    autouse fixtures alphabetically, which would otherwise instantiate
    ``monkeypatch`` before ``no_env_leak``. ``monkeypatch`` would then undo a
    test's own ``setenv`` only after the leak check had already run, so every
    test that sets a watched variable would be reported as leaking it.
    """
    for name in _ENGINE_BEARER_VARS:
        monkeypatch.delenv(name, raising=False)
    # A token file's value is held for the process; a test that
    # reads one must not hand it to the next.
    from particles.secrets import _forget_engine_token_files

    _forget_engine_token_files()


class _NoWaitLimiter:
    """A rate limiter that never waits, for an authority that never calls out."""

    async def acquire(self) -> None:
        return None


@contextlib.asynccontextmanager
async def _wikidata_unreachable(*_args: Any, **_kwargs: Any) -> AsyncGenerator[Any, None]:
    raise httpx.ConnectError("live Wikidata refused in a unit test")
    yield  # pragma: no cover - unreachable; makes this an async generator


@pytest.fixture(autouse=True)
def no_live_wikidata(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every unit test off the live Wikidata API.

    Subject resolution falls through to the Wikidata authority whenever a name
    is not already in the local store, so any test that extracts or asserts a
    particle without stubbing ``_wikidata_candidates`` used to make real HTTP
    calls. Measured 2026-10-01: 26 tests in five files did, about 70 requests
    per run. Each paid a round trip plus the authority's 2 rps throttle, so the
    three ``normative-rule-file`` cases in test_scope_exemption.py took over
    4 s apiece, and the suite's result depended on Wikidata being up.

    The authority now sees Wikidata as unreachable, which is the path it
    already handles: the search and alias helpers catch the error and return
    nothing, so the subject resolves as a bare local one. The throttle is
    replaced too, because an instantly refused call still waits out the
    limiter first. A test that exercises the authority patches
    ``_wikidata_candidates`` / ``_wikidata_aliases`` or ``particles_client`` itself,
    which overrides this. Tests marked ``integration`` are exempt.
    """
    if request.node.get_closest_marker("integration") is not None:
        return
    from particles.ingest.authorities import wikidata

    monkeypatch.setattr(wikidata, "particles_client", _wikidata_unreachable)
    monkeypatch.setattr(wikidata, "_wikidata_limiter", _NoWaitLimiter)


#: The real ``~/.claude/projects`` of the account running the suite, taken from
#: the password database rather than ``$HOME``: a test that swapped ``HOME``
#: and still reached the real directory is exactly the case to catch.
_REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir
_REAL_CLAUDE_PROJECTS = os.path.join(_REAL_HOME, ".claude", "projects")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_PATH_EVENTS = {"os.mkdir": 1, "os.remove": 1, "os.rmdir": 1, "os.truncate": 1}
_PAIR_EVENTS = {"os.rename", "os.symlink", "os.link"}
#: Writes refused during the running test; ``None`` while no test is running.
_claude_projects_writes: list[str] | None = None
#: The account's installed Claude Code harness configuration: the user settings
#: (the hook commands and their ``env`` pins) and the user-scope MCP
#: registration. What a test reads there depends on the account running the
#: suite, so a test that reads either passes on one machine and fails on the
#: next (``tests/test_engine_keys.py`` failed on the owner's laptop once its
#: hooks pinned engine token files). Each is held by its name and by where it
#: resolves, so a reader that resolved a linked ``~/.claude`` is caught too,
#: without resolving every path the suite opens.
_REAL_CLAUDE_CONFIG = frozenset(
    form
    for path in (
        os.path.join(_REAL_HOME, ".claude", "settings.json"),
        os.path.join(_REAL_HOME, ".claude.json"),
    )
    for form in (path, os.path.realpath(path))
)
#: Where the SDK and this suite live, so a refusal names the reader that opened the file.
_SDK_DIRS = tuple(
    os.path.join(location, "")
    for location in (importlib.util.find_spec("particles").submodule_search_locations or [])  # type: ignore[union-attr]
)
_TESTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")
#: Reads of those files refused during the running test; ``None`` while no test runs.
_claude_config_reads: list[str] | None = None


def _under_real_claude_projects(path: object) -> bool:
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False  # an fd-relative call; nothing here writes that way
    absolute = os.path.abspath(os.fsdecode(path))
    return absolute == _REAL_CLAUDE_PROJECTS or absolute.startswith(_REAL_CLAUDE_PROJECTS + os.sep)


def _opener() -> str:
    """The innermost SDK frame on the stack (``file:line in function``), else the test's own.

    The stack is walked without reading source lines: ``linecache`` would open
    a file per frame from inside the audit hook.
    """
    frames = traceback.StackSummary.extract(traceback.walk_stack(None), lookup_lines=False)
    for roots in (_SDK_DIRS, (_TESTS_DIR,)):
        for frame in frames:  # innermost first
            if frame.filename.startswith(roots) and not frame.filename.endswith("conftest.py"):
                return f"{os.path.basename(frame.filename)}:{frame.lineno} in {frame.name}"
    return "unknown caller"


def _claude_projects_audit_hook(event: str, args: tuple[object, ...]) -> None:
    """Refuse any write under the real ``~/.claude/projects`` while a test runs.

    It also refuses opening the real ``~/.claude/settings.json`` or
    ``~/.claude.json`` at all (``no_real_claude_config_reads``).

    ``open`` covers ``io.open`` and ``os.open`` (both pass the OS flags);
    ``os.rename`` covers ``os.replace`` and so the projection's atomic write.
    """
    if event == "open" and _claude_config_reads is not None:
        target = args[0]
        if (
            isinstance(target, (str, bytes, os.PathLike))
            and os.path.abspath(os.fsdecode(target)) in _REAL_CLAUDE_CONFIG
        ):
            _claude_config_reads.append(f"{os.fsdecode(target)} ({_opener()})")
            raise PermissionError(f"test opened the real Claude Code configuration: {target!r}")
    if _claude_projects_writes is None:
        return
    if event == "open":
        flags = args[2]
        targets = (args[0],) if isinstance(flags, int) and flags & _WRITE_FLAGS else ()
    elif event in _PAIR_EVENTS:
        targets = args[:2]
    elif event in _PATH_EVENTS:
        targets = args[:1]
    else:
        return
    for target in targets:
        if _under_real_claude_projects(target):
            _claude_projects_writes.append(f"{event} {os.fsdecode(target)}")  # type: ignore[arg-type]
            raise PermissionError(f"test wrote under the real {_REAL_CLAUDE_PROJECTS}: {target!r}")


sys.addaudithook(_claude_projects_audit_hook)


#: The options the installed ``claude mcp add`` declares (2.1.301, read
#: statically): these take one value, these are variadic (commander takes every
#: following word up to one that starts with ``-`` and is longer than one
#: character), and these are flags. Any other option is unknown and refused.
_CLAUDE_ADD_ONE_VALUE = frozenset(
    {"-s", "--scope", "-t", "--transport", "--client-id", "--callback-port"}
)
_CLAUDE_ADD_VARIADIC = frozenset({"-e", "--env", "-H", "--header"})
_CLAUDE_ADD_FLAGS = frozenset({"--client-secret", "--xaa", "-h", "--help"})
#: ``claude mcp remove`` declares only ``-s/--scope`` and ``-h``.
_CLAUDE_REMOVE_ONE_VALUE = frozenset({"-s", "--scope"})
_CLAUDE_REMOVE_FLAGS = frozenset({"-h", "--help"})
#: The server names the CLI accepts.
_CLAUDE_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]+")


#: The values ``-s/--scope`` and ``-t/--transport`` take; the CLI refuses any other.
_CLAUDE_SCOPES = frozenset({"local", "user", "project"})
_CLAUDE_TRANSPORTS = frozenset({"stdio", "sse", "http"})
_CLAUDE_CHOICES = {
    "-s": _CLAUDE_SCOPES,
    "--scope": _CLAUDE_SCOPES,
    "-t": _CLAUDE_TRANSPORTS,
    "--transport": _CLAUDE_TRANSPORTS,
}


def _claude_mcp_words(
    rest: list[str],
    *,
    one_value: frozenset[str],
    variadic: frozenset[str] = frozenset(),
    flags: frozenset[str],
    options: dict[str, str] | None = None,
) -> tuple[list[str], list[str]] | None:
    """``(positional, env)`` as commander reads ``rest``, or ``None`` where it refuses it.

    Each one-value option's value lands in ``options`` under its long name
    (``--scope``, ``--transport``), and a value outside the choices the CLI
    declares for it is refused.
    """
    positional: list[str] = []
    env: list[str] = []
    i = 0
    while i < len(rest):
        word = rest[i]
        if word == "--":
            positional += rest[i + 1 :]
            break
        if word in one_value:
            if i + 1 >= len(rest):
                return None
            value = rest[i + 1]
            if word in _CLAUDE_CHOICES and value not in _CLAUDE_CHOICES[word]:
                return None
            if options is not None:
                options[{"-s": "--scope", "-t": "--transport"}.get(word, word)] = value
            i += 2
            continue
        if word in variadic:
            i += 1
            taken = 0
            while i < len(rest) and not (len(rest[i]) > 1 and rest[i].startswith("-")):
                if word in ("-e", "--env"):
                    env.append(rest[i])
                i += 1
                taken += 1
            if taken == 0:
                return None
            continue
        if word in flags:
            i += 1
            continue
        if len(word) > 1 and word.startswith("-"):
            return None  # an option the CLI does not declare
        positional.append(word)
        i += 1
    return positional, env


def _claude_add_scoped(rest: list[str]) -> tuple[str, str] | None:
    """``(scope, name)`` ``claude mcp add <rest>`` registers, or ``None`` where the CLI refuses it.

    Each env entry needs a key before its ``=``, the name must match the CLI's
    ``[A-Za-z0-9_-]+``, and a command must follow it. The scope defaults to
    ``local``, as the CLI's does.
    """
    options: dict[str, str] = {}
    read = _claude_mcp_words(
        rest,
        one_value=_CLAUDE_ADD_ONE_VALUE,
        variadic=_CLAUDE_ADD_VARIADIC,
        flags=_CLAUDE_ADD_FLAGS,
        options=options,
    )
    if read is None:
        return None
    positional, env = read
    if len(positional) < 2 or not _CLAUDE_SERVER_NAME.fullmatch(positional[0]):
        return None
    if not all(entry.partition("=")[0] and "=" in entry for entry in env):
        return None
    return options.get("--scope", "local"), positional[0]


def _claude_add_name(rest: list[str]) -> str | None:
    """The server name ``claude mcp add <rest>`` registers, or ``None`` where the CLI refuses it."""
    scoped = _claude_add_scoped(rest)
    return None if scoped is None else scoped[1]


def _claude_remove_scoped(rest: list[str]) -> tuple[str | None, str] | None:
    """``(scope, name)`` ``claude mcp remove <rest>`` names, or ``None`` where the CLI refuses it.

    The scope is ``None`` when the call names none.
    """
    options: dict[str, str] = {}
    read = _claude_mcp_words(
        rest, one_value=_CLAUDE_REMOVE_ONE_VALUE, flags=_CLAUDE_REMOVE_FLAGS, options=options
    )
    if read is None or len(read[0]) != 1 or read[1]:
        return None
    return options.get("--scope"), read[0][0]


def _registered_servers() -> set[tuple[str, str]]:
    """The ``(scope, name)`` MCP servers in the test's ``~/.claude.json``; never the real account's.

    The ``user`` scope is its top-level ``mcpServers``, the ``local`` scope
    the ``mcpServers`` of its ``projects`` entry for the working directory.
    """
    home = Path.home()
    if os.path.realpath(home) == os.path.realpath(pwd.getpwuid(os.getuid()).pw_dir):
        return set()
    try:
        user = json.loads((home / ".claude.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(user, dict):
        return set()
    found: set[tuple[str, str]] = set()
    servers = user.get("mcpServers")
    if isinstance(servers, dict):
        found |= {("user", name) for name in servers}
    projects = user.get("projects")
    project = projects.get(os.getcwd()) if isinstance(projects, dict) else None
    local = project.get("mcpServers") if isinstance(project, dict) else None
    if isinstance(local, dict):
        found |= {("local", name) for name in local}
    return found


def _write_back_registration(key: tuple[str, str], add_rest: list[str] | None) -> None:
    """Write an accepted ``claude mcp add`` (or, with ``None``, a remove) to ``~/.claude.json``.

    The ``project`` scope (``.mcp.json`` in the working directory) is kept in
    the recorder's registry only, and nothing is written under the real
    account's home.
    """
    scope, name = key
    home = Path.home()
    if scope not in ("user", "local") or os.path.realpath(home) == os.path.realpath(
        pwd.getpwuid(os.getuid()).pw_dir
    ):
        return
    path = home / ".claude.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    holder = (
        data if scope == "user" else data.setdefault("projects", {}).setdefault(os.getcwd(), {})
    )
    servers = holder.setdefault("mcpServers", {})
    if add_rest is None:
        servers.pop(name, None)
    else:
        read = _claude_mcp_words(
            add_rest,
            one_value=_CLAUDE_ADD_ONE_VALUE,
            variadic=_CLAUDE_ADD_VARIADIC,
            flags=_CLAUDE_ADD_FLAGS,
        )
        assert read is not None  # _claude_add_scoped accepted these words
        positional, env = read
        servers[name] = {
            "type": "stdio",
            "command": positional[1],
            "args": positional[2:],
            "env": dict(entry.split("=", 1) for entry in env),
        }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@pytest.fixture(autouse=True)
def no_real_claude_cli(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """No test runs the real ``claude`` CLI.

    ``init claude-code`` registers the MCP server through ``claude mcp``,
    which edits the account's real ``~/.claude.json``. Every call goes to
    this recorder instead. It answers as the installed CLI would: it refuses
    an option the CLI does not declare, a server name outside
    ``[A-Za-z0-9_-]+``, an ``mcp add`` whose variadic ``-e`` swallows the
    server name (security review 2026-10-27-1, E13), a second add of a name
    already registered in that scope, and a remove of a name that is not
    (security review 2026-10-28-1, O68). Servers are keyed by scope and name:
    a ``-s`` value outside ``local``, ``user`` and ``project`` or a ``-t``
    value outside ``stdio``, ``sse`` and ``http`` is refused, a remove under a
    scope the add did not use is refused, and a remove naming no scope is
    refused when the name is in more than one (security review 2026-10-28-2,
    AA59). The registry starts from the test's own ``~/.claude.json``, and
    each add and remove it accepts is written back there as the CLI writes it
    (``user`` in the top-level ``mcpServers``, ``local`` under the working
    directory's ``projects`` entry), so the installer's own reader sees it
    (security review 2026-10-30-1, AB65); never under the real account's home.
    A test that needs the CLI missing patches
    ``particles.api.cli.init._claude_mcp`` itself; the real runner stays
    reachable as the recorder's ``__wrapped__``.
    """
    import particles.api.cli.init as init_mod

    calls: list[list[str]] = []
    registry: set[tuple[str, str]] | None = None
    real = init_mod._claude_mcp

    def _record(argv: list[str]) -> bool:
        nonlocal registry
        calls.append(list(argv))
        if registry is None:
            registry = _registered_servers()
        verb, rest = argv[:2], argv[2:]
        if verb == ["mcp", "add"]:
            added = _claude_add_scoped(rest)
            if added is None or added in registry:
                return False
            registry.add(added)
            _write_back_registration(added, rest)
            return True
        if verb == ["mcp", "remove"]:
            removal = _claude_remove_scoped(rest)
            if removal is None:
                return False
            scope, name = removal
            held = [key for key in registry if key[1] == name and scope in (None, key[0])]
            if len(held) != 1:
                return False
            registry.discard(held[0])
            _write_back_registration(held[0], None)
            return True
        return False

    _record.__wrapped__ = real  # type: ignore[attr-defined]
    monkeypatch.setattr(init_mod, "_claude_mcp", _record)
    return calls


@pytest.fixture(autouse=True)
def no_real_claude_projects_writes() -> Generator[None, None, None]:
    """Fail any test that writes under the real ``~/.claude/projects``.

    Those files are the live agent memory of the account running the suite:
    every Claude Code session in a project loads its ``MEMORY.md`` as facts
    about the user. A test once ran ``particles memory consolidate`` against a
    scratch store with the real ``HOME``, and its synthetic beliefs replaced
    three real memory files. The product now refuses that
    (``_claude_code.projection_refusal``); this is the second line.

    The write is refused before it happens (``PermissionError`` from an audit
    hook), and the test fails at teardown naming it, because the projection
    contains its own failures and would otherwise pass. Integration tests are
    **not** exempt: they are the tier that runs the real cycle. A test that
    needs a harness directory builds a fake one under ``tmp_path`` with a fake
    ``HOME`` (``tests/_claude_projects.py``).
    """
    global _claude_projects_writes
    _claude_projects_writes = []
    try:
        yield
    finally:
        refused, _claude_projects_writes = _claude_projects_writes, None
    if refused:
        pytest.fail(
            "wrote under the real ~/.claude/projects (refused): " + "; ".join(refused),
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def no_real_claude_config_reads() -> Generator[None, None, None]:
    """Fail any test that opens the real ``~/.claude/settings.json`` or ``~/.claude.json``.

    Those files hold the installed hooks and MCP registration of the account
    running the suite, so a test that reads them asserts on that account: the
    doctor's ``engine:`` tests passed in CI and failed on the owner's laptop
    once its hooks pinned engine token files, and every commit there failed
    the gate. The open is refused (``PermissionError`` from the audit hook,
    which the readers meet as an unreadable file), and the test fails at
    teardown naming the path, because those readers degrade quietly. A test
    that reads the harness configuration builds a fake ``HOME`` under
    ``tmp_path`` (``tests/_claude_projects.isolate_claude_code``). Integration
    tests are not exempt.
    """
    global _claude_config_reads
    _claude_config_reads = []
    try:
        yield
    finally:
        refused, _claude_config_reads = _claude_config_reads, None
    if refused:
        pytest.fail(
            "opened the real Claude Code configuration (refused): "
            + "; ".join(sorted(set(refused))),
            pytrace=False,
        )


@pytest_asyncio.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    # Maintained in one place — see particles/_orm_modules.py. Manually
    # listing modules here drifts whenever a new ORM module lands
    # (e.g. synthesis_cache); the central registry is the
    # single source of truth.
    import particles._orm_modules  # noqa: F401
    from particles.db import Base, get_engine, session_scope

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_scope() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    # Dispose the engine while the event loop is still alive. The autouse
    # ``reset_client_state`` fixture calls ``reset_config()`` →
    # ``reset_engine()`` between tests, which only nulls the cached engine —
    # it does not close the aiosqlite Connection. Without this dispose, the
    # Connection becomes unreachable after pytest-asyncio tears the loop
    # down, and aiosqlite's ``__del__`` raises
    # ``RuntimeError: Event loop is closed`` when it tries to schedule
    # cleanup work on the dead loop.
    await engine.dispose()


@pytest_asyncio.fixture(params=["off", "warm"])
async def candidate_cache_mode(
    request: pytest.FixtureRequest, db_session: AsyncSession
) -> AsyncGenerator[str, None]:
    """Run a test twice: with the candidate cache off, and through a warm one.

    The readers of the ACTIVE candidate set (the extraction pipeline, the
    write-time reconciliation seam, the maintenance passes) read through
    :mod:`particles.store.candidate_cache`. A test that takes this fixture pins
    the same expected output both ways. ``off`` is the uncached loader every
    reader ran before. ``warm`` builds the cache before the test writes
    anything, so every row the test seeds arrives through the change journal
    as it would in a long-lived process, and makes the fallback loader raise,
    so a read that skipped the cache fails the test.
    """
    from particles.config import get_config
    from particles.store import candidate_cache
    from particles.store.candidate_cache import cached_rows, load_active_candidates

    if request.param == "off":
        get_config().query.candidate_cache = False
        yield "off"
        assert cached_rows(db_session) is None
        return
    await load_active_candidates(db_session)
    assert cached_rows(db_session) is not None

    async def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a reader went past the warm candidate cache")

    fallback = candidate_cache.get_active_particles_with_embeddings
    candidate_cache.get_active_particles_with_embeddings = refuse  # type: ignore[assignment]
    try:
        yield "warm"
    finally:
        candidate_cache.get_active_particles_with_embeddings = fallback


@pytest_asyncio.fixture
async def file_db_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[AsyncSession, None]:
    """``db_session`` over a file-backed SQLite store, so a second connection sees it.

    For the tests that ask whether another writer could write mid-pass
    (``tests/_write_probe.py``): an in-memory store is private to
    its connection, and the write lock is a no-op there.
    """
    import particles._orm_modules  # noqa: F401
    from particles.config import reset_config
    from particles.db import Base, get_engine, session_scope

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'store.db'}")
    monkeypatch.setenv("PARTICLES_BLOB_DIR", str(tmp_path / "blobs"))
    reset_config()
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        async with session_scope() as session:
            yield session
    finally:
        await engine.dispose()


@pytest.fixture
def cli_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path, None, None]:
    """File-based SQLite for CLI tests.

    CLI commands wrap their async impl in ``asyncio.run(...)``, which spins a
    fresh event loop and opens its own session via ``session_scope()``. With
    ``:memory:`` SQLite, each connection gets its own database — state would
    not survive between CLI invocations within a single test. A file-based
    DB shares state across asyncio.run boundaries.

    ``PARTICLES_CONFIG`` is already overridden at session level by
    ``pytest_configure`` so the dev's local ``./config.yaml`` does not leak
    into any test (CLI or otherwise).
    """
    db_path = tmp_path / "cli.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("PARTICLES_BLOB_DIR", str(tmp_path / "blobs"))

    from particles.config import reset_config

    reset_config()

    async def _create_tables() -> None:
        # Maintained in one place — see particles/_orm_modules.py.
        import particles._orm_modules  # noqa: F401
        from particles.db import Base, get_engine

        engine = get_engine()
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(_create_tables())
    yield db_path

    # Dispose the engine before reset_config() drops the cached pointer.
    # See the matching note on the db_session fixture above — without this
    # the aiosqlite Connection outlives every loop it was bound to and its
    # __del__ raises RuntimeError: Event loop is closed.
    async def _dispose() -> None:
        from particles.db import get_engine

        await get_engine().dispose()

    asyncio.run(_dispose())
    reset_config()
