# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The pure replay from history-log rows to commits (to §4).

Synthetic rows, no store and no git: slugs, grouping and the held-back group,
the sharded tree, blobs streamed once, erasure, the rewrite check, and the
property every clone relies on, that a replay split across fetches makes the
same commits as one replay. Tests write ``p1``, ``p2`` …; :class:`Log` turns
each into a canonical UUID, the only shape a belief's file may be named by.
"""

from __future__ import annotations

import io
import json
import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from particles.git_remote.replay import (
    BLOB_MARK_BASE,
    FORMAT_VERSION,
    GROUP_GAP,
    Change,
    Commit,
    EventInfo,
    MalformedBeliefId,
    ReplayState,
    bucket,
    close_groups,
    erasure_from,
    find_rewrite,
    group_changes,
    replay,
    short_id,
    slugify,
)

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)

#: ``p<n>`` as a canonical UUID whose first two characters are ``<n>`` in hex.
P = {f"p{i}": f"{i:02x}c0ffee-0000-4000-8000-{i:012x}" for i in range(20)}


def _uuid(value: Any) -> Any:
    return P.get(value, value) if isinstance(value, str) else value


def _uuids(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    out = {k: _uuid(v) for k, v in value.items()}
    if "refs" in out:
        out["refs"] = [{**ref, "id": _uuid(ref["id"])} for ref in out["refs"]]
    for key in ("superseded", "survivor"):
        if isinstance(out.get(key), list):
            out[key] = [_uuid(v) for v in out[key]]
    return out


class Log:
    """Builds rows with increasing ``seq`` and a clock that advances one second a row."""

    def __init__(self) -> None:
        self.rows: list[Change] = []
        self.clock = T0

    def add(self, kind: str, *, gap: float = 1.0, **fields: Any) -> Change:
        self.clock += timedelta(seconds=gap)
        value = _uuids(fields.pop("value", None))
        if "particle_id" in fields:
            fields["particle_id"] = _uuid(fields["particle_id"])
        row = Change(
            seq=len(self.rows) + 1, recorded_at=self.clock, kind=kind, value=value, **fields
        )
        self.rows.append(row)
        return row

    def subject(self, sid: str, name: str | None, **kw: Any) -> None:
        self.add("subject_created", subject_id=sid, value={"name": name}, **kw)

    def assert_(
        self,
        pid: str,
        source: str | None,
        subjects: list[str],
        *,
        supersedes: str | None = None,
        born_retired: bool = False,
        **kw: Any,
    ) -> None:
        self.add(
            "asserted",
            particle_id=pid,
            principal="agent:x",
            value={
                "asserted_by": "agent:x",
                "asserted_at": (self.clock + timedelta(seconds=1)).isoformat(),
                "supersedes": supersedes,
                "born_retired": born_retired,
                "source_entry_id": source,
            },
            **kw,
        )
        if born_retired:
            self.add("status_changed", particle_id=pid, gap=0, value={"status": "INCONSISTENCY"})
        for sid in subjects:
            self.add("linked", particle_id=pid, subject_id=sid, gap=0)

    def retire(self, pid: str, reason: str, status: str = "SUPERSEDED", **kw: Any) -> None:
        self.add(
            "status_changed",
            particle_id=pid,
            value={"status": status, "reason": reason, "retired_at": self.clock.isoformat()},
            **kw,
        )


TEXTS = {P[f"p{i}"]: f"Claim {i}." for i in range(20)}
URIS = {"e1": "https://example.test/one", "e2": "https://example.test/two"}


def run(
    rows: list[Change],
    state: ReplayState | None = None,
    *,
    events: dict[str, EventInfo] | None = None,
    now: datetime | None = None,
) -> tuple[ReplayState, list[Commit]]:
    state = state or ReplayState()
    state.erasure = state.erasure.union(erasure_from(rows))

    def source(pid: str) -> str | None:
        belief = state.beliefs.get(pid)
        return belief.source if belief else None

    # A clock far past every row closes every group unless a test sets one.
    clock = now if now is not None else datetime(2100, 1, 1, tzinfo=UTC)
    groups = close_groups(group_changes(rows, source), clock)
    commits = replay(state, groups, texts=TEXTS.get, uris=URIS, events=events or {})
    return state, commits


def files_at(commits: list[Commit]) -> dict[str, str]:
    """The tree after ``commits``, as fast-import would build it: path to text."""
    blobs: dict[int, str] = {}
    tree: dict[str, str] = {}
    for commit in commits:
        for mark, text in commit.blobs.items():
            assert mark not in blobs, "a blob streamed twice"
            blobs[mark] = text
        for path, content in commit.files.items():
            if content is None:
                prefix = path + "/"
                for known in [k for k in tree if k == path or k.startswith(prefix)]:
                    del tree[known]
            else:
                tree[path] = blobs[content] if isinstance(content, int) else content
    return tree


def subject_dir(slug: str) -> str:
    return f"subjects/{bucket(slug)}/{slug}"


def belief_path(slug: str | None, name: str, suffix: str = ".md") -> str:
    pid = P[name]
    parent = "unlinked" if slug is None else subject_dir(slug)
    return f"{parent}/{pid[:2]}/{pid}{suffix}"


def texts_under(tree: dict[str, str], slug: str) -> list[str]:
    """The claim texts in a Subject's directory, by file name."""
    prefix = subject_dir(slug) + "/"
    return sorted(
        text.strip()
        for path, text in tree.items()
        if path.startswith(prefix) and not path.endswith("_subject.md")
    )


def test_slugify_folds_to_ascii_and_never_returns_empty() -> None:
    assert slugify("Alpha Centauri") == "alpha-centauri"
    assert slugify("Café — Ünïcode") == "cafe-unicode"
    assert slugify("!!!") == "subject"
    assert len(slugify("x" * 200)) == 60


def test_a_slug_collision_takes_the_next_suffix_and_a_rename_keeps_the_path() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.subject("s2", "alpha")
    log.add("renamed", subject_id="s1", value={"old": "Alpha", "new": "Omega"})
    state, commits = run(log.rows)
    assert state.slugs == {"s1": "alpha", "s2": "alpha-2"}
    assert [c.message.splitlines()[0] for c in commits][-1] == "Renamed alpha: Alpha → Omega"


def test_one_extraction_is_one_commit_and_a_gap_splits_it() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.assert_("p1", "e1", ["s1"], gap=30)
    log.assert_("p2", "e1", ["s1"])
    log.assert_("p3", "e1", ["s1"], gap=GROUP_GAP.total_seconds() + 1)
    _, commits = run(log.rows)
    assert [c.message.splitlines()[0] for c in commits] == [
        "Created subject alpha",
        "Learned 2 from https://example.test/one",
        "Learned 1 from https://example.test/one",
    ]


def test_an_open_group_is_held_back_until_the_engine_clock_passes_the_gap() -> None:
    log = Log()
    log.assert_("p1", "e1", [])
    log.assert_("p2", "e1", [])
    young = log.clock + GROUP_GAP / 2
    state, commits = run(log.rows, now=young)
    assert commits == [] and state.cursor == 0
    state, commits = run(log.rows, now=log.clock + GROUP_GAP * 2)
    assert len(commits) == 1 and state.cursor == len(log.rows)


def test_an_open_group_is_held_back_when_the_engine_gave_no_clock() -> None:
    log = Log()
    log.assert_("p1", "e1", [])
    log.assert_("p2", "e1", [])
    groups = close_groups(group_changes(log.rows, lambda _pid: None), None)
    assert groups == []


def test_a_belief_never_active_makes_no_commit() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.assert_("p1", None, ["s1"], born_retired=True, gap=30)
    _, commits = run(log.rows)
    assert [c.message.splitlines()[0] for c in commits] == ["Created subject alpha"]


def test_undated_retirements_make_one_commit_counting_shown_beliefs() -> None:
    log = Log()
    log.assert_("p1", None, [])
    log.assert_("p2", None, [], gap=30)
    log.assert_("p3", None, [], born_retired=True, gap=30)
    log.clock += timedelta(seconds=30)
    for pid in ("p1", "p2", "p3"):
        log.add("status_changed", particle_id=pid, gap=0, value={"status": "SUPERSEDED"})
    _, commits = run(log.rows)
    assert commits[-1].message.splitlines()[0] == "Retired, time unknown: 2 beliefs"
    assert commits[-1].files == {belief_path(None, "p1"): None, belief_path(None, "p2"): None}
    assert files_at(commits) == {}


def test_a_replacement_is_a_file_removed_and_a_file_added() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.assert_("p1", "e1", ["s1"], gap=30)
    log.assert_("p2", "e1", ["s1"])
    log.retire("p2", "EXPLICIT_SUPERSESSION", gap=30)
    log.assert_("p4", None, ["s1"], supersedes="p2", gap=0)
    _, commits = run(log.rows)
    retired, learned = commits[-2:]
    assert (
        retired.message.splitlines()[0] == f"Retired {P['p2']} (SUPERSEDED): EXPLICIT_SUPERSESSION"
    )
    assert retired.files == {belief_path("alpha", "p2"): None}
    assert learned.message.splitlines()[0] == f"Learned {P['p4']}"
    assert f"Supersedes: {P['p2']}" in learned.message
    # Asserted, then linked in the same commit: only the linked file is written.
    assert [p for p, c in learned.files.items() if c is not None] == [belief_path("alpha", "p4")]
    assert texts_under(files_at(commits), "alpha") == ["Claim 1.", "Claim 4."]


def test_the_tree_is_sharded_by_slug_bucket_and_id_prefix() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.assert_("p1", "e1", ["s1"], gap=30)
    log.assert_("p2", "e1", [])
    _, commits = run(log.rows)
    tree = files_at(commits)
    assert bucket("alpha") == "be"  # the SHA-1 of "alpha" starts be76331b
    assert tree == {
        "subjects/be/alpha/_subject.md": "# Alpha\n",
        f"subjects/be/alpha/01/{P['p1']}.md": "Claim 1.\n",
        f"unlinked/02/{P['p2']}.md": "Claim 2.\n",
    }


def test_a_belief_text_is_one_blob_streamed_once() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.subject("s2", "Beta")
    log.assert_("p1", "e1", ["s1", "s2"], gap=30)
    log.add("unlinked", particle_id="p1", subject_id="s1", gap=30)
    log.add("linked", particle_id="p1", subject_id="s1", gap=30)
    log.assert_("p2", "e2", ["s2"], gap=30)
    _, commits = run(log.rows)
    streamed = [mark for c in commits for mark in c.blobs]
    assert streamed == [BLOB_MARK_BASE, BLOB_MARK_BASE + 1]
    learned = commits[2]
    assert {p: c for p, c in learned.files.items() if c is not None} == {
        belief_path("alpha", "p1"): BLOB_MARK_BASE,
        belief_path("beta", "p1"): BLOB_MARK_BASE,
    }
    relinked = commits[4]
    assert relinked.blobs == {} and relinked.files == {belief_path("alpha", "p1"): BLOB_MARK_BASE}
    # A commit carries only what it changes: never another belief of the Subject.
    assert list(commits[-1].files) == [belief_path("beta", "p2")]


def test_a_rename_rewrites_only_the_subject_file() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.assert_("p1", "e1", ["s1"], gap=30)
    log.add("renamed", subject_id="s1", value={"old": "Alpha", "new": "Omega"}, gap=30)
    _, commits = run(log.rows)
    assert commits[-1].files == {f"{subject_dir('alpha')}/_subject.md": "# Omega\n"}


def test_a_dedupe_removes_the_copy_and_leaves_the_survivor() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.assert_("p1", "e1", ["s1"], gap=30)
    log.assert_("p2", "e2", ["s1"], gap=30)
    log.retire("p2", "DUPLICATE_MERGED", gap=30)
    _, commits = run(log.rows)
    assert commits[-1].files == {belief_path("alpha", "p2"): None}
    assert texts_under(files_at(commits), "alpha") == ["Claim 1."]


def test_a_subject_merge_moves_files_and_deletes_the_directory() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.subject("s2", "Beta")
    log.assert_("p1", "e1", ["s1"], gap=30)
    log.add("linked", particle_id="p1", subject_id="s2", gap=30)
    log.add("unlinked", particle_id="p1", subject_id="s1", gap=30)
    log.add("subject_deleted", subject_id="s1", gap=30)
    _, commits = run(log.rows)
    assert commits[-1].files == {subject_dir("alpha"): None}
    assert files_at(commits) == {
        f"{subject_dir('beta')}/_subject.md": "# Beta\n",
        belief_path("beta", "p1"): "Claim 1.\n",
    }


def test_a_belief_id_that_is_not_a_uuid_never_reaches_a_path() -> None:
    log = Log()
    log.assert_("P1-not-a-uuid", "e1", [])
    with pytest.raises(MalformedBeliefId) as caught:
        run(log.rows)
    assert caught.value.identifier == "P1-not-a-uuid"


def test_a_promoted_held_claim_streams_the_text_fetched_at_its_assertion() -> None:
    log = Log()
    log.assert_("p1", "e1", [], born_retired=True)
    state, first = run(log.rows)
    assert first == [] and state.unstreamed == {P["p1"]: "Claim 1."}
    resumed = ReplayState.from_json(json.loads(json.dumps(state.to_json())))
    promote = Change(
        seq=99,
        recorded_at=T0 + timedelta(hours=1),
        kind="status_changed",
        particle_id=P["p1"],
        value={"status": "ACTIVE"},
    )
    groups = close_groups(
        group_changes([promote], lambda _pid: None), datetime(2100, 1, 1, tzinfo=UTC)
    )
    commits = replay(resumed, groups, texts={}.get, uris=URIS, events={})
    assert files_at(commits) == {belief_path(None, "p1"): "Claim 1.\n"}
    assert resumed.unstreamed == {}


def test_a_promoted_held_successor_names_its_predecessor() -> None:
    log = Log()
    log.assert_("p1", "e1", [])
    log.assert_("p2", None, [], supersedes="p1", born_retired=True, gap=30)
    log.add("status_changed", particle_id="p2", gap=30, value={"status": "ACTIVE"})
    _, commits = run(log.rows)
    assert commits[-1].message == f"Restored {P['p2']}\n\nSupersedes: {P['p1']}\n"


def test_an_event_commit_is_its_type_with_event_and_ref_trailers() -> None:
    log = Log()
    log.add(
        "operator_event",
        event_id="ev1",
        principal="cli:links",
        value={
            "type": "SUBJECTS_MERGED",
            "refs": [{"kind": "subject", "id": "s1"}, {"kind": "subject", "id": "s2"}],
        },
    )
    _, commits = run(log.rows)
    assert commits[-1].message == "SUBJECTS_MERGED\n\nEvent: ev1\nRef: s1\nRef: s2\n"


def test_replaced_by_reads_events_up_to_the_retirement() -> None:
    log = Log()
    log.assert_("p1", None, [])
    log.assert_("p2", None, [], gap=30)
    log.add(
        "operator_event",
        event_id="ev1",
        principal="cli:links",
        value={"type": "DUPLICATES_MERGED", "refs": [{"kind": "particle", "id": "p1"}]},
        gap=30,
    )
    log.retire("p1", "DUPLICATE_MERGED", gap=30)
    events = {"ev1": EventInfo("DUPLICATES_MERGED", {"superseded": [P["p1"]], "survivor": P["p2"]})}
    _, commits = run(log.rows, events=events)
    assert f"Replaced-by: {P['p2']}" in commits[-1].message
    assert commits[-2].message == f"DUPLICATES_MERGED\n\nEvent: ev1\nRef: {P['p1']}\n"


def test_a_late_fact_carries_an_effective_trailer() -> None:
    log = Log()
    log.assert_("p1", None, [])
    log.add(
        "status_changed",
        particle_id="p1",
        gap=30,
        value={"status": "SUPERSEDED", "reason": "X", "retired_at": "2026-06-01T00:00:00+00:00"},
    )
    _, commits = run(log.rows)
    assert "Effective: 2026-06-01T00:00:00Z" in commits[-1].message
    assert "Effective" not in commits[0].message


def _deleted_history() -> Log:
    log = Log()
    log.subject("s1", "Kept")
    log.subject("s9", None)  # a purged Subject: its name was redacted
    log.assert_("p1", "e1", ["s1", "s9"], gap=30)
    log.assert_("p2", "e1", ["s1"])
    log.assert_("p3", "e2", ["s1"], gap=30)
    log.add("deleted", particle_id="p1", gap=30)
    log.add("unlinked", particle_id="p1", subject_id="s1", gap=0)
    log.add("unlinked", particle_id="p1", subject_id="s9", gap=0)
    log.add("subject_deleted", subject_id="s9", gap=0)
    log.add(
        "operator_event",
        event_id="del",
        gap=0,
        value={
            "type": "CORPUS_ENTRY_DELETED",
            "refs": [{"kind": "corpus_entry", "id": "e1"}, {"kind": "particle", "id": "p1"}],
        },
    )
    return log


def test_erasure_redacts_files_sources_and_purged_subjects() -> None:
    log = _deleted_history()
    _, commits = run(log.rows)
    every = json.dumps(
        [c.message for c in commits]
        + [dict(c.files) for c in commits]
        + [dict(c.blobs) for c in commits]
    )
    assert "Claim 1." not in every and "example.test/one" not in every
    learned = next(c for c in commits if c.message.startswith("Learned"))
    assert learned.message.splitlines()[0] == "Learned 1 from [deleted source]"
    purged = subject_dir("deleted-s9")
    assert purged.startswith(f"subjects/{bucket('deleted-s9')}/")
    assert learned.files[belief_path("deleted-s9", "p1", ".deleted")] == ""
    assert learned.files[belief_path("kept", "p1", ".deleted")] == ""
    tree_before_delete = files_at(commits[:-1])
    assert tree_before_delete[f"{purged}/_subject.md"] == "# [deleted subject]\n"
    assert texts_under(files_at(commits), "kept") == ["Claim 2.", "Claim 3."]
    assert commits[-1].message.splitlines()[0] == "Erased by a hard delete"
    assert not any(path.startswith(purged) for path in files_at(commits))


def test_a_delete_reaching_held_history_is_a_rewrite() -> None:
    log = _deleted_history()
    cut = next(r.seq for r in log.rows if r.kind == "deleted") - 1
    state, _ = run(log.rows[:cut])
    rewrite = find_rewrite(state, log.rows[cut:])
    assert rewrite is not None and rewrite.seq == cut + 1
    assert find_rewrite(ReplayState(), log.rows) is None


def test_a_redacted_subject_is_a_rewrite_only_when_the_caller_found_it() -> None:
    log = Log()
    log.subject("s1", "Lonely")
    state, _ = run(log.rows)
    deleted = Change(seq=9, recorded_at=T0, kind="subject_deleted", subject_id="s1")
    assert find_rewrite(state, [deleted]) is None
    assert find_rewrite(state, [deleted], redacted_subjects=["s1"]) is not None


def test_a_replay_split_across_fetches_makes_the_same_commits() -> None:
    log = Log()
    log.subject("s1", "Alpha")
    log.subject("s2", "Beta")
    log.assert_("p1", "e1", ["s1"], gap=30)
    log.assert_("p2", "e1", ["s1", "s2"])
    log.assert_("p3", "e2", ["s2"], gap=30)
    log.retire("p2", "EXPLICIT_SUPERSESSION", gap=30)
    log.assert_("p4", None, ["s1", "s2"], supersedes="p2", gap=0)
    log.add("renamed", subject_id="s2", value={"old": "Beta", "new": "Gamma"}, gap=30)
    log.add("unlinked", particle_id="p4", subject_id="s1", gap=30)
    whole_state, whole = run(log.rows)
    for cut in range(1, len(log.rows)):
        # A fetch at cut sees the engine clock no later than the last row it read:
        # every later row is recorded at that time or after it.
        state, first = run(log.rows[:cut], now=log.rows[cut - 1].recorded_at)
        resumed = ReplayState.from_json(json.loads(json.dumps(state.to_json())))
        rest = [r for r in log.rows if r.seq > resumed.cursor]
        _, second = run(rest, resumed)
        assert first + second == whole, f"split at {cut}"
    assert whole_state.to_json() == ReplayState.from_json(whole_state.to_json()).to_json()


def test_short_id_is_the_display_form() -> None:
    assert short_id("1a2b3c4d-5e6f-0000-0000-000000000000") == "p-1a2b3c4d"


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("particle_id", "../../etc"),
        ("subject_id", "a/b"),
        ("event_id", "x\nM 100644 inline evil"),
        ("subject_id", ""),
        ("particle_id", 7),
    ],
)
def test_a_malformed_id_from_the_engine_is_refused(field: str, bad: Any) -> None:
    raw = {"seq": 1, "recorded_at": T0.isoformat(), "kind": "asserted", field: bad}
    with pytest.raises(ValueError, match="malformed"):
        Change.from_json(raw)


@pytest.mark.parametrize(
    "value",
    [
        {"source_entry_id": "e/../x"},
        {"supersedes": "p 1"},
        {"refs": [{"kind": "particle", "id": "a\nb"}]},
    ],
)
def test_a_malformed_id_inside_a_row_value_is_refused(value: dict[str, Any]) -> None:
    raw = {"seq": 1, "recorded_at": T0.isoformat(), "kind": "asserted", "value": value}
    with pytest.raises(ValueError, match="malformed"):
        Change.from_json(raw)


def test_a_well_formed_row_is_read() -> None:
    raw = {
        "seq": 1,
        "recorded_at": T0.isoformat(),
        "kind": "asserted",
        "particle_id": "1a2b3c4d-5e6f-0000-0000-000000000000",
        "value": {"source_entry_id": "e1", "refs": [{"kind": "particle", "id": "p1"}]},
    }
    assert Change.from_json(raw).particle_id == raw["particle_id"]


def test_stored_markdown_reaches_a_file_inert(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        TEXTS, P["p1"], "See ![x](https://t.example/a.png) <img src=x> [here](https://t.example)"
    )
    log = Log()
    log.subject("s1", "<b>Alpha</b> ![y](https://t.example/b.png)")
    log.assert_("p1", "e1", ["s1"])
    _state, commits = run(log.rows)
    tree = files_at(commits)
    slug = "b-alpha-b-y-https-t-example-b-png"
    page = tree[f"{subject_dir(slug)}/_subject.md"] + tree[belief_path(slug, "p1")]
    assert "![" not in page.replace("\\![", "")
    assert "<img" not in page.replace("\\<img", "")
    assert "](" not in page.replace("]\\(", "")
    assert "<b>" not in page.replace("\\<b>", "")


# ---------------------------------------------------------------------------
# The pinned format fixture (acceptance 2)
# ---------------------------------------------------------------------------

PINNED = Path(__file__).parent / "fixtures" / "git_remote" / "pinned_log.json"


def _pinned_head(tmp_path: Path) -> str:
    """Replay the pinned log and apply it with a real ``git fast-import``; return HEAD."""
    import subprocess

    from particles.git_remote.helper import write_stream

    fixture = json.loads(PINNED.read_text(encoding="utf-8"))
    rows = [Change.from_json(raw) for raw in fixture["rows"]]
    state = ReplayState()
    state.erasure = erasure_from(rows)
    groups = close_groups(group_changes(rows, lambda _pid: None), datetime(2100, 1, 1, tzinfo=UTC))
    events = {k: EventInfo(v["event_type"], v["lineage"]) for k, v in fixture["events"].items()}
    commits = replay(state, groups, texts=fixture["texts"].get, uris=fixture["uris"], events=events)
    repo = tmp_path / "pinned.git"
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q", "--bare", str(repo)], check=True, env=env)
    stream = io.BytesIO()
    write_stream(stream, "refs/heads/main", commits, tmp_path / "marks", None)
    subprocess.run(
        ["git", "fast-import", "--quiet", "--allow-unsafe-features"],
        cwd=repo,
        input=stream.getvalue(),
        check=True,
        env=env,
    )
    done = subprocess.run(
        ["git", "rev-parse", "refs/heads/main"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return done.stdout.strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs a git binary")
def test_the_pinned_log_replays_to_its_recorded_head(tmp_path: Path) -> None:
    """Any change to commit bytes fails here until the version and the head move together.

    That includes a change made through code the replay shares:
    ``render.escape.md_text`` and ``core/lineage.decide_successors``. To move
    them, bump :data:`FORMAT_VERSION`, set the fixture's ``format`` to it, and
    record the new head.
    """
    fixture = json.loads(PINNED.read_text(encoding="utf-8"))
    assert fixture["format"] == FORMAT_VERSION
    assert _pinned_head(tmp_path) == fixture["head"]
