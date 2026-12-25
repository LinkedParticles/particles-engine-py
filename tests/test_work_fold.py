# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""One Subject per pull request and release; none for a commit, branch or task id.

The pure reading, placement and fold planner (``core/work_fold.py``), the gate's
use of them at extraction, the resolver minting a placed name under its
canonical spelling, a merge carrying a ``work`` ref, and the stored fold with
its anchor, merges, retirements and their undo.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from typer.testing import CliRunner

from particles.api.cli import app
from particles.config import get_config
from particles.core.schema import (
    Confidence,
    ExternalRef,
    Particle,
    Subject,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.core.work_fold import (
    CHANGE_CLASS,
    RELEASE_CLASS,
    Refusal,
    StoredWorkSubject,
    WorkKind,
    WorkPlacement,
    WorkRepository,
    claims_name_other_repository,
    is_suppressible,
    parse_work_id,
    place_work_id,
    plan_work_fold,
)
from particles.extraction.general import CandidateParticle
from particles.extraction.subject_gate import GATED_SUBJECTS_KEY, gate_candidate_subjects
from particles.ingest.artifact_namespace import (
    qualified_contexts,
    register_artifact_namespace,
    register_work_repository,
    work_repository_for,
)
from particles.ingest.subject_resolver import resolve_qualified_subject
from particles.operations.work_fold import build_work_fold_report, commit_lookup, undo_step
from particles.store.event_store import OperatorEventType, list_events
from particles.store.particle_store import ParticleRow, ProvenanceEdgeRow, insert_particle
from particles.store.subject_store import (
    ParticleSubjectRow,
    find_by_external_ref,
    get_subject,
    insert_subject,
    merge_subjects_many,
    plan_subject_merge,
)

REPO = WorkRepository(slug="Org/proj")
SHAS = ["0c0c3e5a" + "1" * 32, "abcdef12" + "2" * 32, "abcdef19" + "3" * 32]
CHECKOUT = WorkRepository(
    slug="Org/proj",
    has_tag={"v1.2.3"}.__contains__,
    has_commit=commit_lookup(SHAS),
    products=frozenset({"proj-engine"}),
)
NS = "proj-key"


@pytest.fixture(autouse=True)
def _default_hooks() -> Iterator[None]:
    register_artifact_namespace(None)
    register_work_repository(None)
    yield
    register_artifact_namespace(None)
    register_work_repository(None)


# --- reading -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "owner", "repo", "bare"),
    [
        ("#992", None, None, True),
        ("PR #992", None, None, True),
        ("PR 992", None, None, True),
        ("pull request #992", None, None, True),
        ("issue #992", None, None, True),
        ("PR-992", None, None, True),
        ("proj#992", None, "proj", False),
        ("proj #992", None, "proj", False),
        ("Org/proj#992", "Org", "proj", False),
        ("https://github.com/Org/proj/pull/992", "Org", "proj", False),
        ("proj/pull/992", None, "proj", False),
    ],
)
def test_change_spellings(name: str, owner: str | None, repo: str | None, bare: bool) -> None:
    work_id = parse_work_id(name)
    assert work_id is not None and work_id.kind is WorkKind.CHANGE
    assert (work_id.owner, work_id.repo, work_id.number, work_id.bare) == (owner, repo, 992, bare)


@pytest.mark.parametrize(
    ("name", "product", "bare"),
    [
        ("v1.2.3", None, True),
        ("1.2.3", None, True),
        ("1.2.3 release", None, False),
        ("version 1.2.3", None, False),
        ("proj 1.2.3", "proj", False),
        ("proj-engine:v1.2.3", "proj-engine", False),
        ("anthropic 2.3.0", "anthropic", False),
    ],
)
def test_release_spellings(name: str, product: str | None, bare: bool) -> None:
    work_id = parse_work_id(name)
    assert work_id is not None and work_id.kind is WorkKind.RELEASE
    assert (work_id.product, work_id.bare) == (product, bare)


def test_commit_branch_and_task_spellings() -> None:
    assert parse_work_id("commit 0c0c3e5a") == parse_work_id("commit 0C0C3E5A")
    commit = parse_work_id("0c0c3e5a")
    assert commit is not None and commit.kind is WorkKind.COMMIT and commit.bare
    assert parse_work_id("deadbeef") is None  # no digit
    assert parse_work_id("1234567") is None  # no hex letter
    branch = parse_work_id("origin/claude/abc1234")
    assert (
        branch is not None and branch.kind is WorkKind.BRANCH and branch.value == "claude/abc1234"
    )
    assert parse_work_id("fix/notes/x.md") is None
    assert parse_work_id("claude/x", branch_prefixes=("feat/",)) is None
    task = parse_work_id("background task bc6w7pia6")
    assert task is not None and task.kind is WorkKind.TASK
    assert parse_work_id("task budget") is None
    assert parse_work_id("PR #992 review") is None
    assert parse_work_id("conflict #17") is not None  # read, then refused by placement


# --- placement ---------------------------------------------------------------


def test_a_change_is_placed_by_what_it_names() -> None:
    expected = WorkPlacement("change:org/proj#992", "Org/proj#992", CHANGE_CLASS)
    for name in ("#992", "proj#992", "org/PROJ#992", "https://github.com/Org/proj/pull/992"):
        work_id = parse_work_id(name)
        assert work_id is not None
        assert place_work_id(work_id, REPO) == expected, name
    # Named with its owner, a change needs no repository at all.
    named = parse_work_id("Someone/else#5")
    assert named is not None
    assert place_work_id(named, None).ref_id == "change:someone/else#5"  # type: ignore[union-attr]


def test_a_change_the_rule_cannot_place_is_refused() -> None:
    bare = parse_work_id("#12")
    word = parse_work_id("conflict #17")
    related = parse_work_id("other#4")
    assert bare is not None and word is not None and related is not None
    assert place_work_id(bare, None) is Refusal.NO_REPOSITORY
    assert place_work_id(word, REPO) is Refusal.UNKNOWN_REPOSITORY
    assert place_work_id(related, REPO, related=["Org/other"]) == WorkPlacement(
        "change:org/other#4", "Org/other#4", CHANGE_CLASS
    )


def test_a_release_needs_its_product_and_its_tag() -> None:
    def read(name: str) -> Any:
        work_id = parse_work_id(name)
        assert work_id is not None
        return work_id

    placed = WorkPlacement("release:org/proj@v1.2.3", "Org/proj@v1.2.3", RELEASE_CLASS)
    assert place_work_id(read("v1.2.3"), CHECKOUT) == placed
    assert place_work_id(read("proj-engine:v1.2.3"), CHECKOUT) == placed
    assert place_work_id(read("v9.9.9"), CHECKOUT) is Refusal.NO_TAG
    assert place_work_id(read("anthropic 1.2.3"), CHECKOUT) is Refusal.OTHER_PRODUCT
    # With no checkout a bare version is refused, a named one is placed.
    assert place_work_id(read("v1.2.3"), REPO) is Refusal.NO_TAGS
    assert place_work_id(read("proj 1.2.3"), REPO) == placed
    assert place_work_id(read("proj 1.2.3"), None) is Refusal.NO_REPOSITORY


def test_only_a_checked_hex_is_a_commit() -> None:
    def read(name: str) -> Any:
        work_id = parse_work_id(name)
        assert work_id is not None
        return work_id

    assert is_suppressible(read("commit 9999999a"), None) is None
    assert is_suppressible(read("0c0c3e5a"), CHECKOUT) is None
    # A particle or record id is a hex string too.
    assert is_suppressible(read("f1213149"), CHECKOUT) is Refusal.NOT_A_COMMIT
    assert is_suppressible(read("0c0c3e5a"), REPO) is Refusal.NOT_A_COMMIT
    # A prefix of two commits names neither.
    assert is_suppressible(read("abcdef1"), CHECKOUT) is Refusal.NOT_A_COMMIT
    assert is_suppressible(read("claude/x-1"), None) is None
    assert is_suppressible(read("task_1e3b6538"), None) is None


def test_claims_that_name_another_repository() -> None:
    assert claims_name_other_repository(
        ["PR #1 in the particles-standard repository is open."], 1, "Org/proj"
    )
    assert claims_name_other_repository(["Merged as Org/core#1."], 1, "Org/proj")
    assert claims_name_other_repository(["core PR #1 shipped"], 1, "Org/proj", ["Org/core"])
    assert not claims_name_other_repository(["PR #1 in the proj repo merged."], 1, "Org/proj")
    assert not claims_name_other_repository(["Org/core#2 merged; #1 too."], 1, "Org/proj")
    # Naming another repository near the number is not saying the number is its.
    assert not claims_name_other_repository(
        ["PR #1 edits publish/overlays/core/ci.yml."], 1, "Org/proj", ["Org/core"]
    )
    assert not claims_name_other_repository(["Still open in issue/PR #1."], 1, "Org/proj")


# --- the fold planner --------------------------------------------------------


def _stored(sid: str, name: str, claims: int = 1, **kw: Any) -> StoredWorkSubject:
    return StoredWorkSubject(
        subject_id=sid, name=name, active_claims=claims, in_namespace=kw.pop("ns", True), **kw
    )


def test_the_planner_groups_spellings_onto_the_densest_subject() -> None:
    plan = plan_work_fold(
        [
            _stored("a", "#992", 2),
            _stored("b", "PR #992", 5),
            _stored("c", "Org/proj#992", 3),
            _stored("d", "PR #1", 1, claim_texts=("PR #1 in the core repository",)),
            _stored("e", "#7", 4, ns=False),
            _stored("f", "Org/proj#7", 1),
        ],
        REPO,
    )
    by_ref = {g.placement.ref_id: g for g in plan.groups}
    assert by_ref["change:org/proj#992"].target_id == "b"
    assert set(by_ref["change:org/proj#992"].source_ids) == {"a", "c"}
    assert by_ref["change:org/proj#992"].anchor
    # The bare #7 said outside the namespace is refused; the named one is a singleton anchor.
    assert by_ref["change:org/proj#7"].source_ids == ()
    reasons = {r.subject_id: r.reason for r in plan.refusals}
    assert reasons == {"d": Refusal.OTHER_REPOSITORY_IN_CLAIMS, "e": Refusal.OUTSIDE_NAMESPACE}
    assert plan.merges == 2


def test_a_subject_that_holds_the_identity_stays_the_target() -> None:
    plan = plan_work_fold(
        [
            _stored("a", "Org/proj#5", 1, work_ref="change:org/proj#5"),
            _stored("b", "PR #5", 9),
        ],
        REPO,
    )
    (group,) = plan.groups
    assert (group.target_id, group.source_ids, group.anchor) == ("a", ("b",), False)
    # Nothing to do once folded.
    assert (
        plan_work_fold([_stored("a", "Org/proj#5", work_ref="change:org/proj#5")], REPO).groups
        == []
    )


def test_retirement_lists_only_what_is_checked_and_in_the_namespace() -> None:
    subjects = [
        _stored("c1", "0c0c3e5a", 1),
        _stored("c2", "f1213149", 1),
        _stored("c3", "commit 7777777a", 1),
        _stored("b1", "claude/x-1", 2),
        _stored("b2", "claude/y-2", 2, ns=False),
        _stored("t1", "task b38xr38ea", 1),
    ]
    assert plan_work_fold(subjects, CHECKOUT).retirements == []
    plan = plan_work_fold(subjects, CHECKOUT, retire=True)
    assert {r.subject_id for r in plan.retirements} == {"c1", "c3", "b1", "t1"}
    reasons = {r.subject_id: r.reason for r in plan.refusals}
    assert reasons == {"c2": Refusal.NOT_A_COMMIT, "b2": Refusal.OUTSIDE_NAMESPACE}


# --- the gate ----------------------------------------------------------------


def _candidate(*subjects: str) -> CandidateParticle:
    return CandidateParticle(
        content="x",
        subjects=list(subjects),
        confidence_value=0.9,
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
    )


def _gate(candidate: CandidateParticle, repository: WorkRepository | None) -> list[tuple[str, str]]:
    cfg = get_config().subject_gate
    return gate_candidate_subjects(
        candidate,
        cli_binaries=cfg.cli_binaries,
        allowlist=cfg.allowlist,
        dispositions=cfg.dispositions,
        namespace_key=NS,
        work_repository=repository,
        related_repositories=cfg.work_ids.related_repositories,
        branch_prefixes=cfg.work_ids.branch_prefixes,
    )


def test_the_gate_qualifies_a_placed_change_and_suppresses_commits_and_branches() -> None:
    candidate = _candidate("#992", "commit 0c0c3e5a", "claude/x-1", "task b38xr38ea", "Python")
    suppressed = _gate(candidate, REPO)
    assert candidate.subjects == ["#992", "Python"]
    assert candidate.qualified_subjects == {"#992": "change_ref"}
    assert candidate.work_refs["#992"].ref_id == "change:org/proj#992"
    assert {cls for _, cls in suppressed} == {"commit_id", "branch_name", "task_id"}
    recorded = {
        e["name"]: e["disposition"] for e in (candidate.properties or {})[GATED_SUBJECTS_KEY]
    }
    assert recorded["#992"] == "qualify" and recorded["claude/x-1"] == "suppress"


def test_what_the_gate_cannot_place_is_left_as_it_was() -> None:
    # No repository: the bare number and the bare hex keep today's behaviour.
    candidate = _candidate("#992", "0c0c3e5", "v1.2.3")
    assert _gate(candidate, None) == []
    assert candidate.subjects == ["#992", "0c0c3e5", "v1.2.3"]
    assert candidate.work_refs == {}
    # Except an eight-hex bare name: it is a particle or corpus-entry id
    # prefix as often as a commit, and neither is a Subject (record_id).
    eight = _candidate("0c0c3e5a")
    assert _gate(eight, None) == [("0c0c3e5a", "record_id")]
    assert eight.subjects == []
    # A name that spells its repository is placed anyway.
    named = _candidate("Org/proj#992")
    _gate(named, None)
    assert named.work_refs["Org/proj#992"].canonical_name == "Org/proj#992"


def test_the_original_gate_ignores_work_ids() -> None:
    candidate = _candidate("#992", "commit 0c0c3e5a")
    assert gate_candidate_subjects(candidate, dispositions=None, namespace_key=NS) == []
    assert candidate.subjects == ["#992", "commit 0c0c3e5a"]


def test_a_commit_class_set_to_qualify_is_left_alone() -> None:
    cfg = get_config().subject_gate
    candidate = _candidate("commit 0c0c3e5a")
    gate_candidate_subjects(
        candidate, dispositions={**cfg.dispositions, "commit_id": "qualify"}, namespace_key=NS
    )
    assert candidate.subjects == ["commit 0c0c3e5a"] and candidate.qualified_subjects == {}


def test_the_configured_repository_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_config().subject_gate.work_ids, "repositories", {NS: "Org/proj"})
    found = work_repository_for(NS)
    assert found is not None and found.slug == "Org/proj" and found.has_tag is None
    assert work_repository_for("other") is None
    register_work_repository(lambda key: CHECKOUT if key == "other" else None)
    assert work_repository_for("other") is CHECKOUT
    assert work_repository_for(NS) is not None


def test_a_placed_name_resolves_without_a_project_key() -> None:
    named = _candidate("Org/proj#992")
    _gate(named, None)
    contexts = qualified_contexts(named, [], None, "CONVERSATION")
    assert contexts["Org/proj#992"].work_ref is not None
    assert contexts["Org/proj#992"].namespace_key == ""


# --- the store ---------------------------------------------------------------


async def _plain(session: Any, name: str, refs: list[ExternalRef] | None = None) -> str:
    subject = Subject(canonical_name=name, external_ids=refs or [], asserted_by="test")
    await insert_subject(session, subject)
    return subject.id


async def _claim(session: Any, content: str, subject_ids: list[str], entry_id: str) -> str:
    particle = Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
        subject_ids=subject_ids,
    )
    await insert_particle(session, particle)
    session.add(ProvenanceEdgeRow(particle_id=particle.id, corpus_entry_id=entry_id))
    await session.flush()
    return particle.id


async def _entry(session: Any, project: str) -> str:
    from particles.corpus.store import CorpusEntryRow

    entry_id = str(uuid.uuid4())
    session.add(
        CorpusEntryRow(
            entry_id=entry_id,
            uri_r=f"claude-code://{entry_id}",
            source_type="CONVERSATION",
            mutability="IMMUTABLE",
            fetch_policy="NEVER",
            created_at=datetime.now(UTC),
            deposited_by="test",
            tags_json=json.dumps([f"project:{project}"]),
        )
    )
    await session.flush()
    return entry_id


async def _links(session: Any, particle_id: str) -> tuple[set[str], list[str]]:
    rows = await session.execute(
        select(ParticleSubjectRow.subject_id).where(ParticleSubjectRow.particle_id == particle_id)
    )
    p_row = await session.get(ParticleRow, particle_id)
    return set(rows.scalars().all()), json.loads(p_row.subject_ids_json)


class TestResolverAndMerge:
    async def test_a_placed_name_mints_under_its_canonical_spelling(self, db_session: Any) -> None:
        candidate = _candidate("#992", "proj#992")
        _gate(candidate, REPO)
        contexts = qualified_contexts(candidate, [f"project:{NS}"], None, "CONVERSATION")
        first = await resolve_qualified_subject(db_session, "#992", contexts["#992"])
        second = await resolve_qualified_subject(db_session, "proj#992", contexts["proj#992"])
        assert first is not None and second is not None and first.id == second.id
        assert first.canonical_name == "Org/proj#992"
        assert first.subject_class == CHANGE_CLASS

    async def test_a_merge_carries_a_work_ref_unless_the_target_is_another_change(
        self, db_session: Any
    ) -> None:
        ref = ExternalRef(namespace="work", id="change:org/proj#1")
        other = ExternalRef(namespace="work", id="change:org/proj#2")
        source = await _plain(db_session, "Org/proj#1", [ref])
        target = await _plain(db_session, "PR #1")
        busy = await _plain(db_session, "Org/proj#2", [other])
        carried = await plan_subject_merge(db_session, [source], target)
        assert carried.sources[0].refs_carried == (ref,)
        withheld = await plan_subject_merge(db_session, [source], busy)
        assert withheld.sources[0].refs_carried == () and withheld.sources[0].refs_withheld == (
            ref,
        )
        merged, _ = await merge_subjects_many(db_session, [source], target)
        assert merged.subject_class == CHANGE_CLASS
        assert ref in merged.external_ids


class TestStoredFold:
    @pytest.fixture(autouse=True)
    def _namespace(self) -> Iterator[None]:
        register_artifact_namespace(
            lambda tags, uri: next(
                (t.removeprefix("project:") for t in tags if t.startswith("project:")), None
            )
        )
        yield

    async def _seed(self, db_session: Any) -> dict[str, str]:
        home = await _entry(db_session, NS)
        away = await _entry(db_session, "elsewhere")
        ids = {
            "bare": await _plain(db_session, "#992"),
            "pr": await _plain(db_session, "PR #992"),
            "named": await _plain(db_session, "Org/proj#992"),
            "away": await _plain(db_session, "#7"),
            "commit": await _plain(db_session, "0c0c3e5a"),
            "particle": await _plain(db_session, "f1213149"),
            "branch": await _plain(db_session, "claude/x-1"),
            "python": await _plain(db_session, "Python"),
        }
        ids["p1"] = await _claim(db_session, "PR #992 merged.", [ids["bare"]], home)
        ids["p2"] = await _claim(db_session, "PR #992 adds X.", [ids["pr"]], home)
        ids["p3"] = await _claim(db_session, "PR #992 adds Y.", [ids["pr"]], home)
        ids["p4"] = await _claim(db_session, "Org/proj#992 is open.", [ids["named"]], home)
        ids["p5"] = await _claim(db_session, "#7 merged.", [ids["away"]], away)
        ids["p6"] = await _claim(
            db_session, "Commit 0c0c3e5a in Python.", [ids["commit"], ids["python"]], home
        )
        ids["p7"] = await _claim(db_session, "Particle f1213149 holds.", [ids["particle"]], home)
        ids["p8"] = await _claim(db_session, "The branch was pushed.", [ids["branch"]], home)
        await db_session.commit()
        return ids

    async def test_dry_run_writes_nothing(self, db_session: Any) -> None:
        ids = await self._seed(db_session)
        report = await build_work_fold_report(db_session, NS, CHECKOUT, retire=True)
        (group,) = [g for g in report.plan.groups if g.source_ids]
        assert group.target_id == ids["pr"]
        assert {r.subject_id for r in report.plan.retirements} == {ids["commit"], ids["branch"]}
        refused = {r.subject_id: r.reason for r in report.plan.refusals}
        assert refused == {
            ids["away"]: Refusal.OUTSIDE_NAMESPACE,
            ids["particle"]: Refusal.NOT_A_COMMIT,
        }
        assert await get_subject(db_session, ids["bare"]) is not None

    async def test_apply_folds_retires_and_every_step_undoes(self, db_session: Any) -> None:
        ids = await self._seed(db_session)
        before = {pid: await _links(db_session, ids[pid]) for pid in ("p1", "p4", "p6", "p8")}
        report = await build_work_fold_report(db_session, NS, CHECKOUT, retire=True, apply=True)
        await db_session.commit()

        folded = await find_by_external_ref(db_session, "work", "change:org/proj#992")
        assert folded is not None and folded.id == ids["pr"]
        assert folded.canonical_name == "Org/proj#992"
        assert {"PR #992", "#992"} <= set(folded.aliases)
        assert await get_subject(db_session, ids["bare"]) is None
        assert (await _links(db_session, ids["p1"]))[0] == {ids["pr"]}
        assert await get_subject(db_session, ids["commit"]) is None
        assert (await _links(db_session, ids["p6"]))[0] == {ids["python"]}
        assert (await _links(db_session, ids["p8"]))[0] == set()
        assert await get_subject(db_session, ids["away"]) is not None

        # Undo every step, newest first, and the store's links are as they were.
        for event_id in reversed(report.applied_events):
            await undo_step(db_session, event_id)
        await db_session.commit()
        for pid, links in before.items():
            got = await _links(db_session, ids[pid])
            assert (got[0], sorted(got[1])) == (links[0], sorted(links[1])), pid
        restored = await get_subject(db_session, ids["pr"])
        assert restored is not None and restored.canonical_name == "PR #992"
        assert restored.external_ids == [] and restored.subject_class is None
        for key in ("bare", "named", "commit", "branch"):
            assert await get_subject(db_session, ids[key]) is not None, key

    async def test_an_undo_twice_and_a_foreign_event_are_refused(self, db_session: Any) -> None:
        await self._seed(db_session)
        report = await build_work_fold_report(db_session, NS, CHECKOUT, retire=True, apply=True)
        deleted = await list_events(db_session, event_type=OperatorEventType.SUBJECT_DELETED)
        assert deleted and deleted[0].payload and "record" in deleted[0].payload
        last = report.applied_events[-1]
        await undo_step(db_session, last)
        with pytest.raises(ValueError, match="already"):
            await undo_step(db_session, last)
        with pytest.raises(ValueError, match="not a step"):
            await undo_step(db_session, "nope")


class TestFoldWorkIdsCLI:
    def test_no_namespace_and_no_checkout_is_refused(self, cli_db: Path) -> None:
        result = CliRunner().invoke(app, ["subjects", "fold-work-ids"])
        assert result.exit_code == 1
        assert "Provide --namespace KEY or --repo DIR" in result.output

    def test_undo_of_an_unknown_event_is_refused(self, cli_db: Path) -> None:
        result = CliRunner().invoke(app, ["subjects", "fold-work-ids", "--undo", "nope"])
        assert result.exit_code == 1
        assert "not a step of the work fold" in result.output

    def test_a_missing_tags_file_is_refused(self, cli_db: Path, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            app,
            ["subjects", "fold-work-ids", "--namespace", NS, "--tags", str(tmp_path / "none")],
        )
        assert result.exit_code == 2
        assert "Cannot read" in result.output

    def test_dry_run_reports_without_a_repository(self, cli_db: Path) -> None:
        result = CliRunner().invoke(app, ["subjects", "fold-work-ids", "--namespace", NS])
        assert result.exit_code == 0, result.output
        assert "repository (none)" in result.output
        assert "Nothing written." in result.output


def test_relink_never_recovers_a_suppressed_work_id() -> None:
    from particles.operations.subject_relink import recover_names

    found = recover_names(
        properties={
            GATED_SUBJECTS_KEY: [
                {"name": "task_1e3b6538", "class": "task_id", "disposition": "suppress"},
                {"name": "subject_store", "class": "snake_case", "disposition": "suppress"},
            ]
        },
        structured_subject=None,
        content="",
        tiers=[1],
        cfg=get_config().subject_gate,
    )
    assert [n.name for n in found] == ["subject_store"]
