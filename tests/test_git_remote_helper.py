# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""``git-remote-particles`` end to end: a real git binary against a real engine.

Each test runs the engine in this process on a free loopback port, over a
throwaway file-backed store, and drives ``git clone`` / ``git pull`` /
``git push`` in a temp directory. git finds the helper through a shim on
``PATH`` that runs :func:`particles.git_remote.helper.main` with this
interpreter. The acceptance items are numbered as in the record.

The engine's ``Date`` header reads an hour ahead of the real clock, so every
group of log rows is closed by the time a clone reads it; a held-back group is
tested in ``tests/test_git_remote_replay.py``.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import formatdate
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from particles.core.schema import (
    Confidence,
    CorpusEntry,
    ExtractionStatus,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    Snapshot,
    Subject,
    UncertaintyNature,
    WarcRecordType,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs a git binary")


# ---------------------------------------------------------------------------
# The engine and the store
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class Engine:
    url: str
    requests: list[str] = field(default_factory=list)


def _ahead(app: Any, requests: list[str]) -> Any:
    """Wrap ``app`` so its Date header reads an hour ahead, and count its requests."""

    async def wrapped(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        requests.append(f"{scope['method']} {scope['path']}")

        async def send_with_date(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"date"]
                headers.append((b"date", formatdate(time.time() + 3600, usegmt=True).encode()))
                message = {**message, "headers": headers}
            await send(message)

        await app(scope, receive, send_with_date)

    return wrapped


@pytest.fixture
def engine(cli_db: Path) -> Generator[Engine, None, None]:
    import uvicorn

    from particles.api.app import app

    requests: list[str] = []
    port = _free_port()
    config = uvicorn.Config(
        _ahead(app, requests),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        lifespan="off",
        date_header=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("the test engine did not start")
        time.sleep(0.02)
    try:
        yield Engine(url=f"http://127.0.0.1:{port}", requests=requests)
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _run(coro_fn: Any) -> Any:
    async def go() -> Any:
        from particles.db import get_engine, session_scope

        try:
            async with session_scope() as session:
                result = await coro_fn(session)
                await session.commit()
                return result
        finally:
            await get_engine().dispose()

    return asyncio.run(go())


def add_entry(uri: str) -> str:
    async def go(session: Any) -> str:
        from particles.corpus.store import CorpusEntryRow, SnapshotRow

        entry = CorpusEntry(
            entry_id=str(uuid.uuid4()), source_type="WEB_PAGE", uri_r=uri, deposited_by="test"
        )
        snap = Snapshot(
            snapshot_id=str(uuid.uuid4()),
            captured_at=datetime.now(UTC),
            content_hash="a" * 64,
            extraction_status=ExtractionStatus.COMPLETE,
            warc_record_type=WarcRecordType.RESPONSE,
        )
        session.add(CorpusEntryRow.from_model(entry))
        session.add(SnapshotRow.from_model(snap, entry.entry_id))
        await session.flush()
        return entry.entry_id

    result: str = _run(go)
    return result


def add_subject(name: str) -> str:
    async def go(session: Any) -> str:
        from particles.store.subject_store import insert_subject

        subject = Subject(canonical_name=name, asserted_by="test")
        await insert_subject(session, subject)
        return subject.id

    result: str = _run(go)
    return result


def _belief(
    content: str,
    entries: list[str],
    subjects: list[str],
    asserted_by: str = "agent:extractor",
    supersedes: str | None = None,
) -> Particle:
    return Particle(
        content=content,
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by=asserted_by,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=e) for e in entries
        ],
        subject_ids=subjects,
        supersedes=supersedes,
    )


def learn(entry: str | list[str], *beliefs: tuple[str, list[str]], **kw: Any) -> list[str]:
    """One extraction: insert each (content, subject ids) from ``entry`` in one transaction."""
    entries = entry if isinstance(entry, list) else [entry]

    async def go(session: Any) -> list[str]:
        from particles.store.particle_store import insert_particle

        ids = []
        for content, subjects in beliefs:
            particle = _belief(content, entries, subjects, **kw)
            await insert_particle(session, particle)
            ids.append(particle.id)
        return ids

    result: list[str] = _run(go)
    return result


def retire(pid: str, status: Status, reason: StatusReason) -> None:
    async def go(session: Any) -> None:
        from particles.store.particle_store import update_particle_status

        await update_particle_status(session, pid, status, reason)

    _run(go)


def supersede(pid: str, content: str, subjects: list[str]) -> str:
    """The order ``agent_write.supersede_belief`` writes: retire, then mint the successor."""

    async def go(session: Any) -> str:
        from particles.store.particle_store import insert_particle, update_particle_status

        await update_particle_status(
            session, pid, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )
        successor = _belief(content, [], subjects, asserted_by="operator:jeff", supersedes=pid)
        await insert_particle(session, successor)
        return successor.id

    result: str = _run(go)
    return result


def sql(statement: str, **params: Any) -> None:
    async def go(session: Any) -> None:
        await session.execute(text(statement), params)

    _run(go)


def served_surfaces() -> list[tuple[str, int]]:
    async def go(session: Any) -> list[tuple[str, int]]:
        rows = await session.execute(
            text("SELECT surface, retrieved FROM served_results ORDER BY id")
        )
        return [(r[0], int(r[1])) for r in rows]

    result: list[tuple[str, int]] = _run(go)
    return result


# ---------------------------------------------------------------------------
# git
# ---------------------------------------------------------------------------


@dataclass
class Git:
    root: Path
    env: dict[str, str]

    def __call__(self, *args: str, cwd: Path | None = None, check: bool = True) -> str:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd or self.root,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if check and done.returncode != 0:
            raise AssertionError(f"git {' '.join(args)} failed:\n{done.stderr}")
        return done.stdout if check else done.stdout + done.stderr

    def fails(self, *args: str, cwd: Path | None = None) -> str:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd or self.root,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode != 0, f"git {' '.join(args)} should have failed"
        return done.stderr

    def clone(self, url: str, name: str) -> Path:
        self("clone", "-q", f"particles::{url}", name)
        return self.root / name

    def log(self, repo: Path, *extra: str) -> list[str]:
        out = self("log", "--format=%s", *extra, cwd=repo)
        return out.splitlines()

    def head(self, repo: Path) -> str:
        return self("rev-parse", "HEAD", cwd=repo).strip()


@pytest.fixture
def git(tmp_path: Path) -> Git:
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    shim = shim_dir / "git-remote-particles"
    shim.write_text(
        f"#!{sys.executable}\nfrom particles.git_remote.helper import main\nmain()\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GIT_") and k not in ("PARTICLES_ENGINE_TOKEN",)
    }
    env.update(
        PATH=f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        HOME=str(home),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.test",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.test",
    )
    work = tmp_path / "work"
    work.mkdir()
    return Git(root=work, env=env)


def subject_dir(repo: Path, slug: str) -> Path:
    from particles.git_remote.replay import bucket

    return repo / "subjects" / bucket(slug) / slug


def heading(repo: Path, slug: str) -> str:
    return (subject_dir(repo, slug) / "_subject.md").read_text(encoding="utf-8")


def beliefs(repo: Path, slug: str) -> dict[str, str]:
    """A Subject's belief files at the work tree: full id to claim text."""
    return {
        path.stem: path.read_text(encoding="utf-8").strip()
        for path in sorted(subject_dir(repo, slug).glob("*/*.md"))
    }


def texts(repo: Path, slug: str) -> list[str]:
    return sorted(beliefs(repo, slug).values())


def record_event_with_reason(reason: str, *ids: str) -> str:
    async def go(session: Any) -> str:
        from particles.store.event_store import EventRefKind, OperatorEventType, record_event

        event = await record_event(
            session,
            actor="cli:test",
            event_type=OperatorEventType.PARTICLE_TAGGED,
            reason=reason,
            refs=[(EventRefKind.PARTICLE, pid) for pid in ids],
        )
        return event.event_id

    result: str = _run(go)
    return result


def pull(git: Git, repo: Path) -> None:
    git("pull", "-q", "--ff-only", cwd=repo)


# ---------------------------------------------------------------------------
# Acceptance 1: clone and pull
# ---------------------------------------------------------------------------


def test_clone_then_pull_fast_forwards_by_exactly_the_new_commits(engine: Engine, git: Git) -> None:
    alpha = add_subject("Alpha Centauri")
    entry = add_entry("https://example.test/one")
    first, _second = learn(entry, ("Alpha is a star system.", [alpha]), ("It is near.", [alpha]))

    repo = git.clone(engine.url, "clone")
    assert git.log(repo) == [
        "Learned 2 from https://example.test/one",
        "Created subject alpha-centauri",
    ]
    assert heading(repo, "alpha-centauri") == "# Alpha Centauri\n"
    assert beliefs(repo, "alpha-centauri")[first] == "Alpha is a star system."
    before = git.head(repo)

    beta = add_subject("Beta")
    learn(add_entry("https://example.test/two"), ("Beta is a letter.", [beta]))
    retire(first, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION)
    pull(git, repo)

    new = git.log(repo, f"{before}..HEAD")
    assert new[0] == f"Retired {first} (RETRACTED): EXPLICIT_RETRACTION"
    assert new[1:] == ["Learned 1 from https://example.test/two", "Created subject beta"]
    assert git("merge-base", "--is-ancestor", before, "HEAD", cwd=repo) == ""
    assert first not in beliefs(repo, "alpha-centauri")


def test_an_empty_store_clones_to_an_empty_repository(engine: Engine, git: Git) -> None:
    repo = git.clone(engine.url, "empty")
    assert git("rev-parse", "--verify", "-q", "HEAD", cwd=repo, check=False).strip() == ""


# ---------------------------------------------------------------------------
# Acceptance 2: reproducible
# ---------------------------------------------------------------------------


def test_two_clones_agree_and_a_rename_only_appends(engine: Engine, git: Git) -> None:
    alpha = add_subject("Alpha")
    learn(add_entry("https://example.test/a"), ("A claim.", [alpha]), asserted_by="agent:x y")

    one = git.clone(engine.url, "one")
    two = git.clone(engine.url, "two")
    assert git.head(one) == git.head(two)
    author = git("log", "-1", "--format=%an <%ae> | %cn <%ce>", cwd=one).strip()
    assert (
        author == "agent:x y <agent:x y@particles.invalid> | particles <history@particles.invalid>"
    )

    before = git.head(one)
    sql("UPDATE subjects SET canonical_name = 'Alpha Prime' WHERE id = :id", id=alpha)
    pull(git, one)
    assert git.log(one, f"{before}..HEAD") == ["Renamed alpha: Alpha → Alpha Prime"]
    assert heading(one, "alpha") == "# Alpha Prime\n"
    assert git("show", "--name-only", "--format=", "HEAD", cwd=one).split() == [
        str(subject_dir(one, "alpha").relative_to(one) / "_subject.md")
    ]
    fresh = git.clone(engine.url, "fresh")
    assert git.head(fresh) == git.head(one)
    assert git("rev-list", "--count", f"{before}..HEAD", cwd=fresh).strip() == "1"
    assert git("merge-base", "--is-ancestor", before, "HEAD", cwd=fresh) == ""


def test_a_clone_with_a_bearer_and_one_without_agree_and_carry_no_reason(
    engine: Engine, git: Git, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = add_subject("Alpha")
    (pid,) = learn(add_entry("https://example.test/a"), ("A claim.", [alpha]))
    event = record_event_with_reason("the operator's private words", pid)
    monkeypatch.setenv("PARTICLES_API_KEY", "a-real-engine-key")

    git.env["PARTICLES_ENGINE_TOKEN"] = "a-real-engine-key"
    keyed = git.clone(engine.url, "keyed")
    # Without a key only a keyless engine serves the feed.
    monkeypatch.setenv("PARTICLES_API_KEY", "dev-key")
    del git.env["PARTICLES_ENGINE_TOKEN"]
    bare = git.clone(engine.url, "bare")
    assert git.head(keyed) == git.head(bare)
    for repo in (keyed, bare):
        history = git("log", "--format=%B", cwd=repo)
        assert "private words" not in history
        assert history.startswith(f"PARTICLE_TAGGED\n\nEvent: {event}\nRef: {pid}\n")


# ---------------------------------------------------------------------------
# Acceptance 3: a late fact
# ---------------------------------------------------------------------------


def test_a_late_retired_at_adds_a_commit_with_an_effective_trailer(
    engine: Engine, git: Git
) -> None:
    alpha = add_subject("Alpha")
    (pid,) = learn(add_entry("https://example.test/a"), ("Old claim.", [alpha]))
    retire(pid, Status.SUPERSEDED, StatusReason.SUPERSEDED_BY_REINDEX)
    sql("UPDATE particles SET retired_at = NULL WHERE id = :id", id=pid)
    repo = git.clone(engine.url, "clone")
    before = git.head(repo)

    sql("UPDATE particles SET retired_at = '2026-06-01 00:00:00.000000' WHERE id = :id", id=pid)
    pull(git, repo)
    assert len(git.log(repo, f"{before}..HEAD")) == 1
    body = git("log", "-1", "--format=%B", cwd=repo)
    assert "Effective: 2026-06-01T00:00:00Z" in body
    assert git("merge-base", "--is-ancestor", before, "HEAD", cwd=repo) == ""


# ---------------------------------------------------------------------------
# Acceptance 4: placement
# ---------------------------------------------------------------------------


def test_a_replacement_is_two_adjacent_commits_and_a_dedupe_removes_the_copy(
    engine: Engine, git: Git
) -> None:
    alpha = add_subject("Alpha")
    one, two, three = learn(
        add_entry("https://example.test/a"),
        ("First.", [alpha]),
        ("Second.", [alpha]),
        ("Third.", [alpha]),
    )
    repo = git.clone(engine.url, "clone")
    before = git.head(repo)

    successor = supersede(two, "Second, corrected.", [alpha])
    pull(git, repo)
    assert texts(repo, "alpha") == ["First.", "Second, corrected.", "Third."]
    retire_commit, learn_commit = reversed(git.log(repo, f"{before}..HEAD"))
    assert retire_commit == f"Retired {two} (SUPERSEDED): EXPLICIT_SUPERSESSION"
    assert learn_commit == f"Learned {successor}"
    body = git("log", "-1", "--format=%B", cwd=repo)
    assert f"Supersedes: {two}" in body
    retired_body = git("log", "-1", "--skip=1", "--format=%B", cwd=repo)
    assert "Replaced-by" not in retired_body  # the successor did not exist yet
    removed = git("show", "--name-status", "--format=", "HEAD~1", cwd=repo).split()
    assert removed[0] == "D" and removed[1].endswith(f"/{two[:2]}/{two}.md")
    added = git("show", "--name-status", "--format=", "HEAD", cwd=repo).split()
    assert added[0] == "A" and added[1].endswith(f"/{successor[:2]}/{successor}.md")

    retire(three, Status.SUPERSEDED, StatusReason.DUPLICATE_MERGED)
    pull(git, repo)
    assert texts(repo, "alpha") == ["First.", "Second, corrected."]
    assert git("show", "--name-status", "--format=", "HEAD", cwd=repo).split()[0] == "D"
    del one


def test_the_tree_is_sharded_and_a_belief_is_one_blob_in_two_trees(
    engine: Engine, git: Git
) -> None:
    import re

    from particles.render.escape import md_text

    alpha = add_subject("Alpha")
    beta = add_subject("Beta")
    hostile = "See ![x](https://t.example/a.png) <img src=x>"
    shared, alone = learn(
        add_entry("https://example.test/a"), (hostile, [alpha, beta]), ("Loose.", [])
    )
    repo = git.clone(engine.url, "clone")
    listing = git("ls-tree", "-r", "HEAD", cwd=repo).splitlines()
    paths = {line.split("\t")[1]: line.split()[2] for line in listing}
    a_path = str((subject_dir(repo, "alpha") / shared[:2] / f"{shared}.md").relative_to(repo))
    b_path = str((subject_dir(repo, "beta") / shared[:2] / f"{shared}.md").relative_to(repo))
    assert paths[a_path] == paths[b_path]  # one blob, two trees
    assert f"unlinked/{alone[:2]}/{alone}.md" in paths
    assert (repo / a_path).read_text(encoding="utf-8") == md_text(hostile) + "\n"
    shard = re.compile(
        r"(subjects/[0-9a-f]{2}/[a-z0-9-]+/([0-9a-f]{2}/[0-9a-f-]{36}\.md|_subject\.md)"
        r"|unlinked/[0-9a-f]{2}/[0-9a-f-]{36}\.md)"
    )
    assert all(shard.fullmatch(path) for path in paths), sorted(paths)
    added = git(
        "log",
        "--diff-filter=A",
        "--format=%s",
        "--name-only",
        "--",
        ":(glob)subjects/*/alpha/**",
        cwd=repo,
    )
    assert "Learned 2 from https://example.test/a" in added and a_path in added


def test_a_clone_of_another_format_version_stops_and_keeps_its_branch(
    engine: Engine, git: Git
) -> None:
    import json

    alpha = add_subject("Alpha")
    learn(add_entry("https://example.test/a"), ("A claim.", [alpha]))
    state_file = lambda repo: repo / ".git" / "particles" / "origin" / "state.json"  # noqa: E731
    for name, version in (("none", None), ("older", 1), ("newer", 99)):
        repo = git.clone(engine.url, name)
        pending = state_file(repo).with_name("state.pending.json")
        if pending.exists():  # promote it, as the next fetch would
            pending.replace(state_file(repo))
        raw = json.loads(state_file(repo).read_text(encoding="utf-8"))
        if version is None:
            del raw["format"]
        else:
            raw["format"] = version
        state_file(repo).write_text(json.dumps(raw), encoding="utf-8")
        head = git.head(repo)
        tracking = git("rev-parse", "refs/remotes/origin/main", cwd=repo).strip()
        learn(add_entry(f"https://example.test/{name}"), ("Another claim.", [alpha]))
        err = git.fails("pull", "-q", "--ff-only", cwd=repo)
        assert "history was rewritten" in err and "clone again" in err
        assert git.head(repo) == head
        assert git("rev-parse", "refs/remotes/origin/main", cwd=repo).strip() == tracking


def test_a_retirement_after_its_pointer_names_the_successor(engine: Engine, git: Git) -> None:
    alpha = add_subject("Alpha")
    (old,) = learn(add_entry("https://example.test/a"), ("Old.", [alpha]))

    async def mint_then_retire(session: Any) -> str:
        from particles.store.particle_store import insert_particle, update_particle_status

        new = _belief("New.", [], [alpha], supersedes=old)
        await insert_particle(session, new)
        await update_particle_status(
            session, old, Status.SUPERSEDED, StatusReason.EXPLICIT_SUPERSESSION
        )
        return new.id

    new_id = _run(mint_then_retire)
    repo = git.clone(engine.url, "clone")
    body = git("log", "-1", "--format=%B", cwd=repo)
    assert body.startswith(f"Retired {old} (SUPERSEDED)")
    assert f"Replaced-by: {new_id}" in body
    assert beliefs(repo, "alpha") == {new_id: "New."}


# ---------------------------------------------------------------------------
# Acceptance 5: a hard delete
# ---------------------------------------------------------------------------


def test_a_hard_delete_redacts_every_commit_and_stops_old_clones(engine: Engine, git: Git) -> None:
    from particles.git_remote.replay import bucket

    kept = add_subject("Kept")
    lonely = add_subject("Lonely Subject")
    secret = add_entry("https://example.test/secret-source")
    other = add_entry("https://example.test/other")
    gone, shared = learn([secret], ("Secret claim.", [lonely, kept]), ("Shared claim.", [kept]))
    sql(
        "UPDATE particles SET provenance_json = json_insert(provenance_json, '$[#]', "
        "json_object('type', 'SOURCE', 'corpus_entry_id', :other)) WHERE id = :id",
        other=other,
        id=shared,
    )
    learn(other, ("Other claim.", [kept]))

    old = git.clone(engine.url, "old")
    old_head = git.head(old)
    assert "Secret claim." in git("log", "-p", cwd=old)
    kept_paths = sorted(p.relative_to(old) for p in subject_dir(old, "kept").glob("*/*.md"))

    async def delete(session: Any) -> None:
        from particles.operations.corpus_delete import delete_entry

        await delete_entry(session, secret)

    _run(delete)

    err = git.fails("pull", "-q", "--ff-only", cwd=old)
    assert "rewritten by a hard delete" in err and "clone again" in err
    assert git.head(old) == old_head

    fresh = git.clone(engine.url, "fresh")
    history = git("log", "-p", "--format=%B", cwd=fresh)
    assert "Secret claim." not in history
    assert "secret-source" not in history
    assert "Lonely Subject" not in history and "lonely-subject" not in history
    assert "Learned 1 from [deleted source]" in history  # counts survivors only
    assert "# [deleted subject]" in history
    purged = f"deleted-{lonely.replace('-', '')[:8]}"
    every_path = git("log", "--format=", "--name-only", cwd=fresh).split()
    deleted_file = f"subjects/{bucket(purged)}/{purged}/{gone[:2]}/{gone}.deleted"
    assert deleted_file in every_path
    assert f"{gone}.md" not in " ".join(every_path)
    learned = git("log", "--format=%H", "--grep=^Learned 1 from \\[deleted source\\]", cwd=fresh)
    blob = git("rev-parse", f"{learned.split()[0]}:{deleted_file}", cwd=fresh).strip()
    assert git("cat-file", "-s", blob, cwd=fresh).strip() == "0"  # empty
    assert texts(fresh, "kept") == ["Other claim.", "Shared claim."]
    assert sorted(p.relative_to(fresh) for p in subject_dir(fresh, "kept").glob("*/*.md")) == [
        p for p in kept_paths if gone not in str(p)
    ]

    again = git.clone(engine.url, "again")
    assert git.head(again) == git.head(fresh)


def test_corpus_delete_warns_that_old_clones_keep_the_content(cli_db: Path) -> None:
    from typer.testing import CliRunner

    from particles.api.cli import app

    entry = add_entry("https://example.test/x")
    result = CliRunner().invoke(app, ["corpus", "delete", entry, "--yes"])
    assert result.exit_code == 0, result.output
    assert "git clones made before this delete still hold" in result.output


# ---------------------------------------------------------------------------
# Acceptance 6 and 7: scope, auth, and the URL
# ---------------------------------------------------------------------------


def test_an_observer_project_url_is_refused_before_any_request(engine: Engine, git: Git) -> None:
    err = git.fails("clone", f"particles::{engine.url}?observer_project=repo", "x")
    assert "unscoped view only" in err
    assert engine.requests == []


def test_a_project_bound_key_is_refused(
    engine: Engine, git: Git, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.api import _keys
    from particles.api._keys import Role
    from particles.config import reset_config

    keys = tmp_path / "engine-keys.json"
    monkeypatch.setenv("PARTICLES_API_KEYS_FILE", str(keys))
    reset_config()
    _keys.reset_key_cache()
    try:
        bound, _ = _keys.mint(Role.AGENT, "agent:bound", project="repo")
        git.env["PARTICLES_ENGINE_TOKEN"] = bound
        err = git.fails("clone", f"particles::{engine.url}", "x")
        assert "bound to project 'repo'" in err
        reader, _ = _keys.mint(Role.READER, "reader:all")
        git.env["PARTICLES_ENGINE_TOKEN"] = reader
        add_subject("Alpha")
        git.clone(engine.url, "ok")
    finally:
        _keys.reset_key_cache()
        _keys.forget_key_files()


def test_a_url_with_credentials_is_refused_before_any_request(engine: Engine, git: Git) -> None:
    host = engine.url.removeprefix("http://")
    err = git.fails("clone", f"particles::http://user:secret@{host}", "x")
    assert "carries credentials" in err
    assert engine.requests == []


def test_the_bearer_comes_from_the_environment_or_the_token_file(
    engine: Engine, git: Git, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from particles.config import get_config

    monkeypatch.setenv("PARTICLES_API_KEY", "a-real-engine-key")
    get_config().api.require_auth_for_reads = True
    add_subject("Alpha")
    err = git.fails("clone", f"particles::{engine.url}", "x")
    assert "401" in err

    git.env["PARTICLES_ENGINE_TOKEN"] = "a-real-engine-key"
    git.clone(engine.url, "from-env")

    del git.env["PARTICLES_ENGINE_TOKEN"]
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    token = private / "token"
    token.write_text("a-real-engine-key\n", encoding="utf-8")
    token.chmod(stat.S_IRUSR | stat.S_IWUSR)
    git.env["PARTICLES_ENGINE_TOKEN_FILE"] = str(token)
    git.clone(engine.url, "from-file")


# ---------------------------------------------------------------------------
# Acceptance 8 and 9: read-only, and recorded
# ---------------------------------------------------------------------------


def test_a_push_is_refused(engine: Engine, git: Git) -> None:
    add_subject("Alpha")
    learn(add_entry("https://example.test/a"), ("A claim.", []))
    repo = git.clone(engine.url, "clone")
    (repo / "note.md").write_text("mine\n", encoding="utf-8")
    git("add", "note.md", cwd=repo)
    git("commit", "-q", "-m", "local", cwd=repo)
    err = git.fails("push", "origin", "HEAD:main", cwd=repo)
    assert "read-only" in err


@pytest.fixture
def operator_key(engine: Engine, git: Git, monkeypatch: pytest.MonkeyPatch) -> None:
    """A keyed engine and a clone that holds its key: only a key that can write is recorded."""
    monkeypatch.setenv("PARTICLES_API_KEY", "a-real-engine-key")
    git.env["PARTICLES_ENGINE_TOKEN"] = "a-real-engine-key"


@pytest.mark.usefixtures("operator_key")
def test_a_paged_fetch_makes_the_same_clone(engine: Engine, git: Git, tmp_path: Path) -> None:
    alpha = add_subject("Alpha")
    learn(add_entry("https://example.test/a"), ("One.", [alpha]), ("Two.", [alpha]))
    learn(add_entry("https://example.test/b"), ("Three.", [alpha]))
    git.clone(engine.url, "whole")
    before = served_surfaces()
    # One record-bearing log row per page.
    (tmp_path / "bin" / "git-remote-particles").write_text(
        f"#!{sys.executable}\nimport particles.git_remote.helper as h\nh._PAGE = 1\nh.main()\n",
        encoding="utf-8",
    )
    git.clone(engine.url, "paged")
    reads = [row for row in served_surfaces()[len(before) :] if row[0] == "http:history-records"]
    assert reads == [("http:history-records", 1)] * 3
    assert git.head(git.root / "whole") == git.head(git.root / "paged")


def test_a_keyless_fetch_writes_nothing(engine: Engine, git: Git) -> None:
    """A keyless engine serves reads only (RC6)."""
    learn(add_entry("https://example.test/a"), ("One.", [add_subject("Alpha")]))
    before = served_surfaces()
    git.clone(engine.url, "clone")
    assert served_surfaces() == before


@pytest.mark.usefixtures("operator_key")
def test_a_fetch_records_one_content_read(engine: Engine, git: Git) -> None:
    alpha = add_subject("Alpha")
    learn(add_entry("https://example.test/a"), ("One.", [alpha]), ("Two.", [alpha]))
    before = served_surfaces()
    git.clone(engine.url, "clone")
    reads = [row for row in served_surfaces()[len(before) :] if row[0] == "http:history-records"]
    assert reads == [("http:history-records", 2)]


# ---------------------------------------------------------------------------
# The URL, without git
# ---------------------------------------------------------------------------


def test_fetched_store_content_is_kept_owner_only(engine: Engine, git: Git) -> None:
    entry = add_entry("https://example.test/a")
    learn(entry, ("A claim.", []))
    git("clone", "-q", f"particles::{engine.url}", "c")
    root = git.root / "c" / ".git" / "particles" / "origin"
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    written = [p for p in root.iterdir() if p.name != "marks"]
    assert {p.name for p in written} >= {"state.pending.json", "slugs.json"}
    for path in written:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name


@pytest.mark.parametrize("stored", [True, False])
def test_staged_beliefs_are_promoted_only_once_fast_import_stored_the_head(
    tmp_path: Path, stored: bool
) -> None:
    import json

    from particles.git_remote.helper import BeliefTable, _Files, _write_json, load_state
    from particles.git_remote.replay import Belief, ReplayState

    files = _Files(tmp_path)
    table = BeliefTable(files.beliefs)
    before = ReplayState(beliefs=table, cursor=3, head_mark=3)
    table["a"] = Belief("e1", None, True, ["s1"], True, 1 << 40)
    table.stage()
    table.promote()
    _write_json(files.state, before.to_json(beliefs=False))
    files.marks.write_text(":3 " + "0" * 40 + "\n", encoding="ascii")

    # A fetch changes a belief and adds one, then stages them under head 7.
    table["a"].active = False
    table["b"] = Belief("e2", None, True, [], True, (1 << 40) + 1)
    after = ReplayState(beliefs=table, cursor=7, head_mark=7)
    table.stage()
    _write_json(files.pending, after.to_json(beliefs=False))
    if stored:
        with files.marks.open("a", encoding="ascii") as marks:
            marks.write(":7 " + "1" * 40 + "\n")

    reread = BeliefTable(files.beliefs)
    state = load_state(files, reread)
    assert state is not None
    assert state.head_mark == (7 if stored else 3)
    assert ("b" in reread) is stored
    assert reread["a"].active is not stored
    assert json.loads(files.state.read_text(encoding="utf-8"))["cursor"] == (7 if stored else 3)
    assert not files.pending.exists()


def test_a_belief_id_that_is_not_a_uuid_stops_the_fetch_and_is_named() -> None:
    from particles.git_remote.helper import HelperError, compute_fetch
    from particles.git_remote.replay import Change

    row = Change.from_json(
        {
            "seq": 1,
            "recorded_at": "2026-12-01T12:00:00Z",
            "kind": "asserted",
            "particle_id": "ABC-1",
            "value": {"source_entry_id": None},
        }
    )

    class Engine:
        now = datetime(2100, 1, 1, tzinfo=UTC)

        async def history(self, after: int) -> list[Change]:
            return [row]

        async def records(self, after: int, through: int) -> dict[str, Any]:
            return {"particles": {"ABC-1": "A claim."}, "entries": {}, "events": {}}

    with pytest.raises(HelperError, match="'ABC-1', which is not a canonical UUID"):
        asyncio.run(compute_fetch(Engine(), None))  # type: ignore[arg-type]


class TestParseRemoteUrl:
    def test_keeps_the_store_parameter(self) -> None:
        from particles.git_remote.helper import RemoteTarget, parse_remote_url

        assert parse_remote_url("http://127.0.0.1:8100/?store=other") == RemoteTarget(
            "http://127.0.0.1:8100", "other"
        )
        assert parse_remote_url("https://engine.example.test") == RemoteTarget(
            "https://engine.example.test", None
        )

    @pytest.mark.parametrize(
        ("address", "words"),
        [
            ("http://u:p@127.0.0.1:8100", "carries credentials"),
            ("https://token@engine.example.test", "carries credentials"),
            ("http://engine.example.test", "plain http"),
            ("ftp://127.0.0.1", "http or https"),
            ("http://127.0.0.1:8100?observer_project=x", "unscoped view only"),
            ("http://127.0.0.1:8100?limit=5", "unknown parameter"),
        ],
    )
    def test_refuses(self, address: str, words: str) -> None:
        from particles.git_remote.helper import HelperError, parse_remote_url

        with pytest.raises(HelperError, match=words):
            parse_remote_url(address)
