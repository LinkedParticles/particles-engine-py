# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""An explicit retraction carries to a verbatim copy in its scope.

The failure this closes: hold keys on content, subjects and
holder, and the subjects of one text vary between extractions, so a word for
word copy of a retracted claim could reach ACTIVE and wait on a curation card
asking whether the copy is "the same claim". The tests pin:

* **the scope table** (§3), every pair, failing closed;
* **the key** (§2): equal text and holder, subjects not compared; a different
  holder is another claim;
* **the order** (§4): an ACTIVE twin, then an open hold, then this rule, then
  judgment-retired twin;
* **the carry** (§4): nothing minted, the source recorded on the retracted
  claim, its status untouched, once per generation;
* **the scope gate end to end** on both write paths, and the extraction note
  (§6).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from particles.core.observer_scope import (
    GLOBAL_SCOPE,
    LAPSED_SCOPE,
    UNATTRIBUTED_MARKER,
    UNATTRIBUTED_SCOPE,
    BeliefScope,
    fold_worktree_key,
    retraction_carries,
)
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status, StatusReason
from particles.ingest.duplicate_suppression import (
    IMPORTED_BY,
    DuplicateIndex,
    Retraction,
    RetractionIndex,
    build_retraction_index,
)
from particles.ingest.routing import Route, route_particle
from particles.store.particle_store import (
    get_particle,
    get_particles_by_status,
    insert_particle,
    update_particle_status,
)
from tests._client_fixtures import stream_via_create
from tests._observer_scope import project_source_tags, source

EMB = [0.1, 0.2, 0.3, 0.4]


def _keyed(*keys: str) -> BeliefScope:
    return BeliefScope(keys=frozenset(keys))


# ---------------------------------------------------------------------------
# §3: the scope table, every pair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("retracted", "copy", "carries"),
    [
        # global retracts everywhere
        (GLOBAL_SCOPE, GLOBAL_SCOPE, True),
        (GLOBAL_SCOPE, _keyed("a"), True),
        (GLOBAL_SCOPE, UNATTRIBUTED_SCOPE, True),
        (BeliefScope(keys=frozenset({"a"}), widened=True), _keyed("b"), True),
        # keyed K covers a copy keyed inside K, and nothing else
        (_keyed("a"), _keyed("a"), True),
        (_keyed("a", "b"), _keyed("a"), True),
        (_keyed("a"), _keyed("a", "b"), False),
        (_keyed("a"), _keyed("b"), False),
        (_keyed("a"), UNATTRIBUTED_SCOPE, False),
        (_keyed("a"), GLOBAL_SCOPE, False),
        (_keyed("a"), BeliefScope(keys=frozenset({"a"}), widened=True), False),
        # unattributed covers unattributed only (ruled 2026-12-07)
        (UNATTRIBUTED_SCOPE, UNATTRIBUTED_SCOPE, True),
        (UNATTRIBUTED_SCOPE, _keyed("a"), False),
        (UNATTRIBUTED_SCOPE, GLOBAL_SCOPE, False),
        (LAPSED_SCOPE, UNATTRIBUTED_SCOPE, True),
    ],
)
def test_scope_table(retracted: BeliefScope, copy: BeliefScope, carries: bool) -> None:
    assert retraction_carries(retracted, copy) is carries


WT = "--claude-worktrees-"


@pytest.mark.parametrize(
    ("key", "folded"),
    [
        ("-Users-jeff-src-repo--claude-worktrees-busy-tharp-fd9ea5", "-Users-jeff-src-repo"),
        ("-Users-jeff-src-repo", "-Users-jeff-src-repo"),
        ("--claude-worktrees-orphan", "--claude-worktrees-orphan"),
    ],
    ids=["worktree", "plain", "nothing-before-the-infix"],
)
def test_a_worktree_key_folds_into_its_repository(key: str, folded: str) -> None:
    assert fold_worktree_key(key, [WT]) == folded


@pytest.mark.parametrize(
    ("retracted", "copy", "carries"),
    [
        # The measured shape (2026-12-07): both sides carry the repository's
        # key beside a different worktree's.
        (_keyed("repo", f"repo{WT}a"), _keyed("repo", f"repo{WT}b"), True),
        (_keyed("repo"), _keyed(f"repo{WT}b"), True),
        (_keyed(f"repo{WT}a"), _keyed("repo"), True),
        (_keyed("repo"), _keyed(f"other{WT}b"), False),
        (_keyed("repo"), _keyed("repo", "other"), False),
    ],
    ids=["two-worktrees", "worktree-copy", "worktree-retraction", "other-repo", "extra-key"],
)
def test_worktrees_count_as_their_repository(
    retracted: BeliefScope, copy: BeliefScope, carries: bool
) -> None:
    """§3 folds a repository's worktrees into it (the owner's ruling, 2026-12-07)."""
    assert retraction_carries(retracted, copy, worktree_infixes=[WT]) is carries


def test_without_infixes_a_worktree_is_a_project_of_its_own() -> None:
    assert not retraction_carries(_keyed("repo", f"repo{WT}a"), _keyed("repo", f"repo{WT}b"))


# ---------------------------------------------------------------------------
# §4: the router's order
# ---------------------------------------------------------------------------


def _particle(
    content: str,
    *,
    status: Status = Status.ACTIVE,
    reason: StatusReason | None = None,
    entry_id: str = "entry-1",
    snapshot_id: str = "snap-1",
    subject_ids: list[str] | None = None,
    properties: dict[str, Any] | None = None,
    asserted_by: str = "general-extractor",
) -> Particle:
    return Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by=asserted_by,
        asserted_at=datetime.now(UTC),
        status=status,
        status_reason=reason,
        subject_ids=subject_ids or [],
        properties=properties,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id=snapshot_id
            )
        ],
    )


CLAIM = "The worktree's git resolves to /usr/bin/git."


def _route(
    candidate: Particle,
    *,
    duplicates: list[Particle] = (),  # type: ignore[assignment]
    retired: list[Particle] = (),  # type: ignore[assignment]
    retraction: Particle | None = None,
    covers: bool = False,
) -> tuple[Route, Particle | None]:
    return route_particle(
        candidate,
        duplicates=DuplicateIndex(duplicates),
        retired_values=DuplicateIndex(retired),
        conflict=None,
        retired_ids=frozenset(),
        retraction=retraction,
        retraction_covers=covers,
    )


def test_a_covered_retraction_carries() -> None:
    retracted = _particle(CLAIM, status=Status.RETRACTED, reason=StatusReason.EXPLICIT_RETRACTION)
    assert _route(_particle(CLAIM), retraction=retracted, covers=True) == (Route.CARRY, retracted)


def test_an_uncovered_retraction_holds_against_the_retracted_claim() -> None:
    retracted = _particle(CLAIM, status=Status.RETRACTED, reason=StatusReason.EXPLICIT_RETRACTION)
    assert _route(_particle(CLAIM), retraction=retracted) == (Route.RETIRED_TWIN, retracted)


def test_an_active_twin_comes_first() -> None:
    live = _particle(CLAIM)
    retracted = _particle(CLAIM, status=Status.RETRACTED, reason=StatusReason.EXPLICIT_RETRACTION)
    route = _route(_particle(CLAIM), duplicates=[live], retraction=retracted, covers=True)
    assert route == (Route.SUPPRESS, live)


def test_an_open_hold_comes_before_the_carry() -> None:
    hold = _particle(CLAIM, status=Status.PROVENANCE_STALE, reason=StatusReason.CONFLICT_PENDING)
    retracted = _particle(CLAIM, status=Status.RETRACTED, reason=StatusReason.EXPLICIT_RETRACTION)
    route = _route(_particle(CLAIM), retired=[hold], retraction=retracted, covers=True)
    assert route == (Route.RETIRED_TWIN, hold)


def test_the_carry_comes_before_a_judgment_retired_twin() -> None:
    superseded = _particle(
        CLAIM, status=Status.SUPERSEDED, reason=StatusReason.EXPLICIT_SUPERSESSION
    )
    retracted = _particle(CLAIM, status=Status.RETRACTED, reason=StatusReason.EXPLICIT_RETRACTION)
    route = _route(_particle(CLAIM), retired=[superseded], retraction=retracted, covers=True)
    assert route == (Route.CARRY, retracted)


# ---------------------------------------------------------------------------
# §1 and §2: the index
# ---------------------------------------------------------------------------


async def _retract(session: Any, particle: Particle, reason: StatusReason) -> Particle:
    await insert_particle(session, particle, EMB)
    status = (
        Status.RETRACTED
        if reason is not StatusReason.EXPLICIT_SUPERSESSION
        else (Status.SUPERSEDED)
    )
    await update_particle_status(session, particle.id, status, reason)
    await session.flush()
    return particle


@pytest.mark.asyncio
async def test_index_matches_text_and_holder_not_subjects(db_session: Any) -> None:
    retracted = await _retract(
        db_session,
        _particle(CLAIM, subject_ids=["subject-developer-dir"]),
        StatusReason.EXPLICIT_RETRACTION,
    )
    index = await build_retraction_index(db_session, [CLAIM])

    found = index.find(_particle(CLAIM, subject_ids=["subject-git", "subject-usr-bin"]))
    assert found is not None and found.particle.id == retracted.id
    reported = _particle(CLAIM, properties={"stance:holder": "the README"})
    assert index.find(reported) is None


@pytest.mark.asyncio
async def test_index_holds_explicit_retractions_only(db_session: Any) -> None:
    await _retract(db_session, _particle(CLAIM), StatusReason.EXPLICIT_SUPERSESSION)
    await _retract(db_session, _particle(CLAIM), StatusReason.SOURCE_RETRACTED)
    index = await build_retraction_index(db_session, [CLAIM])
    assert index.find(_particle(CLAIM)) is None


@pytest.mark.asyncio
async def test_index_leaves_out_a_status_a_bundle_brought(db_session: Any) -> None:
    imported = _particle(
        CLAIM,
        status=Status.RETRACTED,
        reason=StatusReason.EXPLICIT_RETRACTION,
        asserted_by=IMPORTED_BY,
    )
    await insert_particle(db_session, imported, EMB)
    await db_session.flush()
    index = await build_retraction_index(db_session, [CLAIM])
    assert index.find(_particle(CLAIM)) is None


@pytest.mark.asyncio
async def test_the_most_recent_retraction_takes_the_source(db_session: Any) -> None:
    from sqlalchemy import update

    from particles.store.particle_store import ParticleRow

    older = await _retract(db_session, _particle(CLAIM), StatusReason.EXPLICIT_RETRACTION)
    newer = await _retract(db_session, _particle(CLAIM), StatusReason.EXPLICIT_RETRACTION)
    now = datetime.now(UTC)
    for pid, when in ((older.id, now), (newer.id, now + timedelta(days=1))):
        await db_session.execute(
            update(ParticleRow).where(ParticleRow.id == pid).values(retired_at=when)
        )
    await db_session.flush()

    found = (await build_retraction_index(db_session, [CLAIM])).find(_particle(CLAIM))
    assert found is not None and found.particle.id == newer.id


def test_an_ineligible_candidate_finds_nothing() -> None:
    retracted = _particle(CLAIM, status=Status.RETRACTED, reason=StatusReason.EXPLICIT_RETRACTION)
    index = RetractionIndex([Retraction(retracted, GLOBAL_SCOPE)])
    meta = _particle(CLAIM, properties={"extraction:scope": "DOCUMENT_META"})
    assert index.find(_particle(CLAIM)) is not None
    assert index.find(meta) is None


# ---------------------------------------------------------------------------
# §3 and §4 on the assert path (reconcile_and_insert)
# ---------------------------------------------------------------------------


async def _reconcile(session: Any, particle: Particle) -> Particle | None:
    from particles.ingest.pipeline import reconcile_and_insert

    return await reconcile_and_insert(session, particle, embedding=EMB)


async def _retracted_from(session: Any, tags: list[str], name: str) -> Particle:
    entry, snap = await source(session, name, tags)
    retracted = _particle(
        CLAIM, entry_id=entry, snapshot_id=snap, subject_ids=["subject-developer-dir"]
    )
    await _retract(session, retracted, StatusReason.EXPLICIT_RETRACTION)
    await session.commit()
    return retracted


async def _copy_from(session: Any, tags: list[str], name: str) -> tuple[Particle, str]:
    entry, snap = await source(session, name, tags)
    await session.commit()
    return _particle(CLAIM, entry_id=entry, snapshot_id=snap, subject_ids=["subject-git"]), entry


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retracted_tags", "copy_tags"),
    [
        ([], project_source_tags("alpha")),
        (project_source_tags("alpha"), project_source_tags("alpha")),
        ([UNATTRIBUTED_MARKER], [UNATTRIBUTED_MARKER]),
        (
            [*project_source_tags("repo"), "project:repo--claude-worktrees-a"],
            [*project_source_tags("repo"), "project:repo--claude-worktrees-b"],
        ),
    ],
    ids=[
        "global-covers-keyed",
        "keyed-covers-same-key",
        "unattributed-covers-unattributed",
        "repository-covers-its-worktrees",
    ],
)
async def test_a_covered_copy_is_recorded_on_the_retracted_claim(
    db_session: Any, retracted_tags: list[str], copy_tags: list[str]
) -> None:
    retracted = await _retracted_from(db_session, retracted_tags, "retracted-src")
    copy, copy_entry = await _copy_from(db_session, copy_tags, "copy-src")

    returned = await _reconcile(db_session, copy)
    await db_session.commit()

    assert returned is not None and returned.id == retracted.id
    assert await get_particle(db_session, copy.id) is None  # nothing minted
    reloaded = await get_particle(db_session, retracted.id)
    assert reloaded is not None
    assert reloaded.status is Status.RETRACTED
    assert reloaded.status_reason is StatusReason.EXPLICIT_RETRACTION
    assert reloaded.confidence.value == retracted.confidence.value
    assert copy_entry in {r.corpus_entry_id for r in reloaded.provenance}
    assert await get_particles_by_status(db_session, Status.INCONSISTENCY) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retracted_tags", "copy_tags"),
    [
        (project_source_tags("alpha"), project_source_tags("beta")),
        (project_source_tags("alpha"), [UNATTRIBUTED_MARKER]),
        (project_source_tags("alpha"), []),
        ([UNATTRIBUTED_MARKER], project_source_tags("alpha")),
        (project_source_tags("alpha"), ["claude-code", "project:beta--claude-worktrees-b"]),
    ],
    ids=[
        "keyed-other-key",
        "keyed-vs-unattributed",
        "keyed-vs-global",
        "unattributed-vs-keyed",
        "keyed-vs-another-repositorys-worktree",
    ],
)
async def test_an_uncovered_copy_is_held_for_review(
    db_session: Any, retracted_tags: list[str], copy_tags: list[str]
) -> None:
    retracted = await _retracted_from(db_session, retracted_tags, "retracted-src")
    copy, copy_entry = await _copy_from(db_session, copy_tags, "copy-src")

    returned = await _reconcile(db_session, copy)
    await db_session.commit()

    # Held under the text-and-holder key, though the subjects differ (§3).
    assert returned is not None and returned.status is Status.INCONSISTENCY
    held = await get_particle(db_session, copy.id)
    assert held is not None
    assert held.status is Status.PROVENANCE_STALE
    assert held.status_reason is StatusReason.CONFLICT_PENDING
    reloaded = await get_particle(db_session, retracted.id)
    assert reloaded is not None
    assert copy_entry not in {r.corpus_entry_id for r in reloaded.provenance}


@pytest.mark.asyncio
async def test_a_text_already_held_keeps_landing_on_its_hold(db_session: Any) -> None:
    """§4: an open hold comes first, so one review still settles the text."""
    retracted = await _retracted_from(db_session, project_source_tags("alpha"), "retracted-src")
    first, _ = await _copy_from(db_session, project_source_tags("beta"), "beta-src")
    wrapper = await _reconcile(db_session, first)
    await db_session.commit()
    assert wrapper is not None and wrapper.status is Status.INCONSISTENCY

    # A copy the retraction would cover, with the hold's subjects.
    entry, snap = await source(db_session, "alpha-src", project_source_tags("alpha"))
    await db_session.commit()
    second = _particle(CLAIM, entry_id=entry, snapshot_id=snap, subject_ids=["subject-git"])
    returned = await _reconcile(db_session, second)
    await db_session.commit()

    assert returned is not None and returned.id == first.id
    reloaded = await get_particle(db_session, retracted.id)
    assert reloaded is not None
    assert entry not in {r.corpus_entry_id for r in reloaded.provenance}


@pytest.mark.asyncio
async def test_an_uncovered_copy_read_with_other_subjects_lands_on_the_open_hold(
    db_session: Any,
) -> None:
    """§3 and §4: a hold opened under the text key is found under it again, so
    one text outside the retraction's scope waits on one review."""
    await _retracted_from(db_session, project_source_tags("alpha"), "retracted-src")
    first, _ = await _copy_from(db_session, project_source_tags("beta"), "beta-src")
    wrapper = await _reconcile(db_session, first)
    await db_session.commit()
    assert wrapper is not None and wrapper.status is Status.INCONSISTENCY

    entry, snap = await source(db_session, "beta-src-2", project_source_tags("beta"))
    await db_session.commit()
    second = _particle(CLAIM, entry_id=entry, snapshot_id=snap, subject_ids=["subject-usr-bin"])
    returned = await _reconcile(db_session, second)
    await db_session.commit()

    assert returned is not None and returned.id == first.id
    assert len(await get_particles_by_status(db_session, Status.INCONSISTENCY)) == 1
    hold = await get_particle(db_session, first.id)
    assert hold is not None and entry in {r.corpus_entry_id for r in hold.provenance}


@pytest.mark.asyncio
async def test_a_write_that_may_not_carry_is_held(db_session: Any) -> None:
    """A supersede or an import holds a covered copy for review instead (§4)."""
    from particles.ingest.pipeline import apply_reconcile, gather_reconcile

    retracted = await _retracted_from(db_session, [], "retracted-src")
    copy, copy_entry = await _copy_from(db_session, [], "copy-src")

    gathered = await gather_reconcile(db_session, copy, EMB)
    returned = await apply_reconcile(db_session, copy, gathered, carry_retraction=False)
    await db_session.commit()

    assert returned is not None and returned.status is Status.INCONSISTENCY
    reloaded = await get_particle(db_session, retracted.id)
    assert reloaded is not None
    assert copy_entry not in {r.corpus_entry_id for r in reloaded.provenance}


@pytest.mark.asyncio
async def test_a_reported_copy_is_another_claim(db_session: Any) -> None:
    """§2: a claim a document is said to hold is a report, not the claim."""
    await _retracted_from(db_session, [], "retracted-src")
    copy, _ = await _copy_from(db_session, [], "copy-src")
    reported = copy.model_copy(update={"properties": {"stance:holder": "the README"}})

    returned = await _reconcile(db_session, reported)
    await db_session.commit()

    assert returned is not None and returned.id == reported.id
    assert returned.status is Status.ACTIVE


@pytest.mark.asyncio
async def test_one_generation_adds_one_ref(db_session: Any) -> None:
    """§4: the source is appended once per snapshot, as on an ACTIVE twin."""
    retracted = await _retracted_from(db_session, [], "retracted-src")
    copy, copy_entry = await _copy_from(db_session, [], "copy-src")

    await _reconcile(db_session, copy)
    await _reconcile(db_session, copy.model_copy(update={"id": str(uuid.uuid4())}))
    await db_session.commit()

    reloaded = await get_particle(db_session, retracted.id)
    assert reloaded is not None
    assert [r.corpus_entry_id for r in reloaded.provenance].count(copy_entry) == 1


@pytest.mark.asyncio
async def test_the_quarantine_switch_turns_the_carry_off(db_session: Any) -> None:
    from particles.config import get_config

    get_config().extraction.retired_value_quarantine.enabled = False
    await _retracted_from(db_session, [], "retracted-src")
    copy, _ = await _copy_from(db_session, [], "copy-src")

    returned = await _reconcile(db_session, copy)
    assert returned is not None and returned.id == copy.id
    assert returned.status is Status.ACTIVE


# ---------------------------------------------------------------------------
# §4 and §6 through extraction
# ---------------------------------------------------------------------------


def _mock_llm(contents: list[str]) -> MagicMock:
    import anthropic

    payload = MagicMock()
    payload.text = json.dumps(
        [
            {"content": c, "confidence_value": 0.9, "uncertainty_nature": "EPISTEMIC"}
            for c in contents
        ]
    )
    resp = MagicMock()
    resp.content = [payload]
    client = MagicMock(spec=anthropic.Anthropic)
    client.messages = MagicMock()
    client.messages.create = MagicMock(return_value=resp)
    stream_via_create(client)
    return client


async def _deposit(session: Any, tmp_path: Path, name: str, tags: list[str]) -> tuple[str, str]:
    from particles.corpus.deposit import deposit_file

    doc = tmp_path / name
    doc.write_text(f"source text of {name}")
    entry_id, snapshot_id = await deposit_file(session, doc, deposited_by="test", tags=tags)
    await session.commit()
    return entry_id, snapshot_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("copy_tags", "carried"),
    [(project_source_tags("alpha"), True), (project_source_tags("beta"), False)],
    ids=["same-project-carries", "other-project-holds"],
)
async def test_extraction_carries_in_scope_and_holds_outside_it(
    db_session: Any,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    copy_tags: list[str],
    carried: bool,
) -> None:
    from particles import embeddings as ep
    from particles.ingest.pipeline import extract_snapshot
    from particles.llm import set_client

    model = MagicMock()
    model.encode = MagicMock(return_value=np.array([EMB], dtype=np.float32))
    original = ep._embedding_model
    ep.set_embedding_model(model)
    set_client(_mock_llm([CLAIM]))
    try:
        e1, s1 = await _deposit(db_session, tmp_path, "a.md", project_source_tags("alpha"))
        (first,) = await extract_snapshot(db_session, e1, s1)
        await db_session.commit()
        await update_particle_status(
            db_session, first.id, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        await db_session.commit()

        e2, s2 = await _deposit(db_session, tmp_path, "b.md", copy_tags)
        with caplog.at_level(logging.INFO, logger="particles.ingest.pipeline"):
            second = await extract_snapshot(db_session, e2, s2)
        await db_session.commit()

        retracted = await get_particle(db_session, first.id)
        assert retracted is not None and retracted.status is Status.RETRACTED
        entries = {r.corpus_entry_id for r in retracted.provenance}
        active = [
            p
            for p in await get_particles_by_status(db_session, Status.ACTIVE)
            if p.content == CLAIM
        ]
        assert active == []
        if carried:
            assert second == []
            assert entries == {e1, e2}
            assert "RETRACTION_CARRIED: 1 candidate(s)" in caplog.text
        else:
            assert len(second) == 1 and second[0].status is Status.INCONSISTENCY
            assert entries == {e1}
            assert "RETIRED_VALUE_QUARANTINED: 1 candidate(s)" in caplog.text
            assert "RETRACTION_CARRIED" not in caplog.text
    finally:
        set_client(None)
        ep.set_embedding_model(original)


def test_an_agent_write_names_the_retracted_claim_it_landed_on() -> None:
    """§4 on the agent surface: no belief was minted, so the result names the
    retracted claim that recorded the source, under its own verdict."""
    from particles.operations.agent_write import _map_result

    retracted = _particle(CLAIM, status=Status.RETRACTED, reason=StatusReason.EXPLICIT_RETRACTION)
    result = _map_result(str(uuid.uuid4()), retracted)
    assert result.verdict == "RETRACTION_CARRIED"
    assert result.asserted_particle_id == retracted.id
    assert result.status == "RETRACTED"
    assert result.inconsistency_id is None
