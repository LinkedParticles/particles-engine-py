# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The census probes the claims sessions reach first."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.operations.candidate_pairs import CandidatePair, enumerate_candidate_pairs
from particles.operations.lint.contradictions import plan_probes
from particles.store.particle_store import insert_particle


def _p(pid: str, entry: str | None = None) -> Particle:
    return Particle(
        id=pid,
        content=f"Claim {pid}.",
        confidence=Confidence(value=0.8, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="test-agent",
        status=Status.ACTIVE,
        provenance=[ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry or pid)],
    )


def _pair(a: str, b: str, sim: float) -> CandidatePair:
    return CandidatePair(0, sim, _p(a), _p(b))


def _ids(pairs: list[CandidatePair]) -> list[tuple[str, str]]:
    return [(c.a.id, c.b.id) for c in pairs]


# The census's own order: similarity, highest first, among ten pairs.
PAIRS = [_pair(f"a{i}", f"b{i}", 0.99 - i / 100) for i in range(10)]


def test_an_empty_reached_set_or_a_zero_share_keeps_the_order_before() -> None:
    for reached, share in ((frozenset(), 0.5), (frozenset({"a7", "b9"}), 0.0)):
        plan = plan_probes(PAIRS, reached=reached, cap=4, reached_share=share, cross_share=0.2)
        assert plan.pairs == PAIRS[:4]
        assert plan.cross == [False] * 4


def test_the_reached_tier_takes_its_share_highest_similarity_first() -> None:
    reached = frozenset({"a9", "b7", "a8"})
    plan = plan_probes(PAIRS, reached=reached, cap=4, reached_share=0.5, cross_share=0.2)
    # Half the cap to tier R, highest similarity first (7 before 8), then the
    # rest of the cap in the census's order.
    assert _ids(plan.pairs) == [("a7", "b7"), ("a8", "b8"), ("a0", "b0"), ("a1", "b1")]


def test_a_share_the_reached_tier_cannot_fill_goes_to_the_rest() -> None:
    plan = plan_probes(PAIRS, reached=frozenset({"b9"}), cap=4, reached_share=0.75, cross_share=0.2)
    assert _ids(plan.pairs) == [("a9", "b9"), ("a0", "b0"), ("a1", "b1"), ("a2", "b2")]


def test_the_cross_scope_reservation_keeps_its_full_size_tier_r_first() -> None:
    # Pairs 5 to 9 join two projects' claims; 8 is also reached.
    cross = {i: i >= 5 for i in range(10)}
    plan = plan_probes(
        PAIRS,
        reached=frozenset({"a8", "a1"}),
        cap=5,
        reached_share=0.4,
        cross_share=0.4,
        cross=cross,
    )
    # Reservation: round(5 x 0.4) = 2 cross pairs, tier R first (8), then 5.
    # Tier R takes round(5 x 0.4) = 2 of what is left: only 1 remains (pair 1).
    # The rest, 2, go to in-scope pairs in order. Probe order puts tier R
    # first, then in scope, then cross scope.
    assert _ids(plan.pairs) == [
        ("a1", "b1"),
        ("a0", "b0"),
        ("a2", "b2"),
        ("a8", "b8"),
        ("a5", "b5"),
    ]
    assert plan.cross == [False, False, False, True, True]


def test_a_cross_share_no_pair_can_fill_spills_to_the_rest() -> None:
    cross = {i: False for i in range(10)}
    plan = plan_probes(
        PAIRS, reached=frozenset(), cap=3, reached_share=0.5, cross_share=0.5, cross=cross
    )
    assert plan.pairs == PAIRS[:3]


def test_two_reached_claims_are_a_candidate_pair_outside_the_scope() -> None:
    emb = np.asarray([1.0, 0.0], dtype=np.float32)
    candidates = [(_p("x"), emb), (_p("r1"), emb), (_p("r2"), emb)]
    kwargs = {"threshold": 0.5, "linked": {}, "scope": frozenset({"x"})}
    without = enumerate_candidate_pairs(candidates, **kwargs)  # type: ignore[arg-type]
    assert {frozenset((c.a.id, c.b.id)) for c in without} == {
        frozenset(("x", "r1")),
        frozenset(("x", "r2")),
    }
    with_reached = enumerate_candidate_pairs(
        candidates,
        reached=frozenset({"r1", "r2"}),
        **kwargs,  # type: ignore[arg-type]
    )
    both = [c for c in with_reached if {c.a.id, c.b.id} == {"r1", "r2"}]
    assert len(both) == 1 and both[0].tier == 2
    # After every pair the scope admits.
    assert with_reached[-1] is both[0]
    # One reached side is not enough outside the scope.
    one = enumerate_candidate_pairs(
        candidates,
        reached=frozenset({"r1"}),
        **kwargs,  # type: ignore[arg-type]
    )
    assert len(one) == 2


@pytest.mark.asyncio
async def test_the_census_probes_a_reached_pair_first_and_counts_it(db_session: object) -> None:
    """Two old claims sessions read are compared, ahead of the scope's pairs."""
    from particles.operations.lint import ContradictionProbeControl, _check_contradictions
    from particles.operations.lint.contradictions import UNANSWERED, ProbeAnswer

    session = db_session

    def emb(*head: float) -> list[float]:
        return np.array([*head] + [0.0] * (384 - len(head)), dtype=np.float32).tolist()

    new = _p("new-claim")
    near = _p("store-claim")
    r1, r2 = _p("read-one"), _p("read-two")
    for particle, vector in (
        (new, emb(1.0, 0.0)),
        (near, emb(0.9999, 0.0141)),
        (r1, emb(0.0, 0.0, 1.0)),
        (r2, emb(0.0, 0.0, 0.99, 0.141)),
    ):
        await insert_particle(session, particle, embedding=vector)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]

    probed: list[tuple[str, str]] = []

    async def record(content_a: str, content_b: str) -> ProbeAnswer:
        probed.append((content_a, content_b))
        return UNANSWERED

    scope = frozenset({new.id})
    control = ContradictionProbeControl(
        max_probes=1,
        scope_particle_ids=scope,
        reached_particle_ids=frozenset({r1.id, r2.id}),
        reached_share=1.0,
    )
    with patch(
        "particles.operations.lint.contradictions._llm_check_contradiction", side_effect=record
    ):
        await _check_contradictions(session, fix=False, control=control)  # type: ignore[arg-type]
    assert probed == [(r1.content, r2.content)]
    assert (control.candidate_pairs, control.reached_pairs, control.reached_probed) == (2, 1, 1)

    # The ledger first: a reached pair the probe already cleared is not asked
    # again, and the cap goes on down the plan.
    from particles.core.probe_verdict import ProbeKind, verdict_key
    from particles.operations.lint.contradictions import probe_prompt_hash
    from particles.store.probe_verdict_store import record_verdicts

    await record_verdicts(
        session,  # type: ignore[arg-type]
        ProbeKind.CONTRADICTION,
        probe_prompt_hash(),
        {verdict_key(ProbeKind.CONTRADICTION, r1.content, r2.content): False},
        model="test/model",
    )
    await session.commit()  # type: ignore[attr-defined]
    probed.clear()
    control = ContradictionProbeControl(
        max_probes=1,
        scope_particle_ids=scope,
        reached_particle_ids=frozenset({r1.id, r2.id}),
        reached_share=1.0,
    )
    with patch(
        "particles.operations.lint.contradictions._llm_check_contradiction", side_effect=record
    ):
        await _check_contradictions(session, fix=False, control=control)  # type: ignore[arg-type]
    assert probed == [(new.content, near.content)]
    assert (control.previously_cleared, control.reached_pairs) == (1, 0)

    # Without a reached set the old pair is not a candidate at all.
    probed.clear()
    control = ContradictionProbeControl(max_probes=1, scope_particle_ids=scope)
    with patch(
        "particles.operations.lint.contradictions._llm_check_contradiction", side_effect=record
    ):
        await _check_contradictions(session, fix=False, control=control)  # type: ignore[arg-type]
    assert probed == [(new.content, near.content)]
    assert (control.candidate_pairs, control.reached_pairs) == (1, 0)


@pytest.mark.asyncio
async def test_the_census_reads_reach_whatever_the_queue_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner call 2: independent of ``curation.reach.enabled``; off only at share 0."""
    from datetime import datetime

    from particles.config import get_config
    from particles.operations.curation import reach
    from particles.operations.curation.reach import ReachEvidence, census_reached_ids

    windows: list[int] = []

    async def gather(session: object, *, window_days: int, now: datetime | None = None) -> object:
        windows.append(window_days)
        return ReachEvidence(reached=frozenset({"p1"}), recorded=True)

    monkeypatch.setattr(reach, "gather_reach", gather)
    cfg = get_config()
    cfg.curation.reach.enabled = False
    cfg.curation.reach.window_days = 30
    assert await census_reached_ids(None) == frozenset({"p1"})  # type: ignore[arg-type]
    assert windows == [30]
    cfg.audit.reached_probe_share = 0.0
    assert await census_reached_ids(None) is None  # type: ignore[arg-type]
    assert windows == [30]


@pytest.mark.asyncio
async def test_the_rest_of_the_cap_follows_the_census_order_on_a_rescoped_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 3 plans from the census's own order, not from tier R pairs scanned first."""
    from particles.core.observer_scope import BeliefScope
    from particles.operations.lint import contradictions as c_mod

    pairs = [_pair(f"a{i}", f"b{i}", 0.99 - i / 100) for i in range(10)]
    reached = frozenset({"a6", "a7", "a8", "a9"})

    async def engaged(session: object) -> bool:
        return True

    async def scopes(session: object, particles: list[Particle]) -> dict[str, BeliefScope]:
        # Pair 9 joins two projects' claims; every other pair is one project's.
        return {
            p.id: BeliefScope(keys=frozenset({p.id if p.id in ("a9", "b9") else "shared"}))
            for p in particles
        }

    monkeypatch.setattr(c_mod, "lens_may_engage", engaged)
    monkeypatch.setattr(c_mod, "load_scopes", scopes)
    monkeypatch.setattr(c_mod, "_ORDER_CHUNK", 1)
    planned, flags = await c_mod._observer_ordered(
        None,  # type: ignore[arg-type]
        pairs,
        4,
        0.25,
        c_mod.CensusLadder(),
        reached=reached,
        reached_share=0.5,
    )
    # Tier R takes two (6, 7), the census order the next (0, not 8), and the
    # one reserved cross-scope pair is 9.
    assert _ids(planned) == [("a6", "b6"), ("a7", "b7"), ("a0", "b0"), ("a9", "b9")]
    assert flags == [False, False, False, True]


@pytest.mark.asyncio
async def test_uncapped_the_reached_pairs_go_first(db_session: object) -> None:
    """With every pair probed, tier R still leads, so its flags are read first."""
    from particles.operations.lint import ContradictionProbeControl, _check_contradictions
    from particles.operations.lint.contradictions import UNANSWERED, ProbeAnswer

    session = db_session

    def emb(*head: float) -> list[float]:
        return np.array([*head] + [0.0] * (384 - len(head)), dtype=np.float32).tolist()

    a, b, c, d = _p("ua"), _p("ub"), _p("uc"), _p("ud")
    for particle, vector in (
        (a, emb(1.0, 0.0)),
        (b, emb(0.9999, 0.0141)),
        (c, emb(0.0, 0.0, 1.0)),
        (d, emb(0.0, 0.0, 0.99, 0.141)),
    ):
        await insert_particle(session, particle, embedding=vector)  # type: ignore[arg-type]
    await session.commit()  # type: ignore[attr-defined]
    probed: list[tuple[str, str]] = []

    async def record(content_a: str, content_b: str) -> ProbeAnswer:
        probed.append((content_a, content_b))
        return UNANSWERED

    control = ContradictionProbeControl(
        max_probes=10, reached_particle_ids=frozenset({c.id}), reached_share=0.5
    )
    with patch(
        "particles.operations.lint.contradictions._llm_check_contradiction", side_effect=record
    ):
        await _check_contradictions(session, fix=False, control=control)  # type: ignore[arg-type]
    assert probed == [(c.content, d.content), (a.content, b.content)]
