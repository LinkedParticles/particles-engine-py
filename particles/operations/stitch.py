# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The ``stitch`` pass's candidate half (§4).

After the structural half has measured the graph
(:mod:`particles.operations.subject_graph`), :func:`run_candidates` asks two
questions about every stranded region, of every size:

- **``SUBJECT_IDENTITY``**: is a stranded subject one entity with a main-body
  subject that shares a folded spelling with it (the alias index)?
- **``SUBJECT_MENTION``**: does a belief on a stranded subject name a
  main-body subject without linking it? One scan of the region's beliefs
  against the main body's spellings finds the pairs.

The cheap rungs (:mod:`particles.core.ladders`) answer first. Every decision
is written to the probe ledger, keyed by the rung's version and the content
hashes of the two sides (a subject's folded spellings, a belief's content), and
appended only when it differs from the newest for that key. A shadow rung's
verdict is recorded and counted and never returned. The model rungs run only
on what the cheap rungs left undecided, within
``consolidation.stitch.max_judge_calls`` (default 0), and a judge whose stamp
the owner has not admitted (``judge_admitted``) builds no card.

A region with an admitted ``YES`` is a card candidate. Regions carded on the
last run keep their card; up to ``max_cards`` new ones join, largest first.
What the curation pass builds into ``STRANDED_REGION`` cards is written into
tonight's snapshot under ``stitch``.

Nothing here merges, links or retires: the owner's action on a card does that
(:mod:`particles.operations.curation.stitch`). Observer scope is not read.

:func:`write_sheet` draws a rung's seeded labelling sample from the ledger:
the candidates on tonight's store whose newest verdict from the rung is ``YES``.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.ladders import (
    ALIAS_COLLISION,
    EXTERNAL_REF_CONFLICT,
    VERBATIM_IDENTIFIER,
)
from particles.core.probe_verdict import VerdictKey, owner_key
from particles.core.rung_ladder import (
    Ladder,
    QuestionKind,
    Rung,
    RungStamp,
    SubjectVerdict,
    settle,
)
from particles.core.stitch import (
    IdentityInput,
    MentionInput,
    NameIndex,
    StrandedRegion,
    SubjectSide,
    identity_candidates,
    mention_candidates,
    select_regions,
)
from particles.core.subject_graph import SubjectGraph, size_bucket
from particles.ingest.stitch_judge import (
    identity_judge_stamp,
    mention_judge_stamp,
    run_identity_judge,
    run_mention_judge,
)
from particles.llm.breaker import llm_circuit_open
from particles.operations.probe_ledger import remember_rungs
from particles.render.escape import csv_row
from particles.store.particle_store import ParticleRow
from particles.store.probe_verdict_store import newest_rung_verdicts
from particles.store.subject_store import SubjectRow

__all__ = [
    "IDENTITY_RUNGS",
    "MENTION_RUNGS",
    "SHEET_COLUMNS",
    "STITCH_ACTION_KEY",
    "STITCH_CARD_KEY",
    "STITCH_PAYLOAD_KEY",
    "STITCH_RUNG_NAMES",
    "CandidateRun",
    "Candidates",
    "find_candidates",
    "regions_of",
    "run_candidates",
    "stitch_rung_question",
    "stitch_rung_stamp",
    "write_sheet",
]

log = logging.getLogger(__name__)

#: The snapshot payload's key for the candidate half's result.
STITCH_PAYLOAD_KEY = "stitch"
#: The payload key an owner's action on a stitch card carries in its event:
#: ``merge``, ``link`` or ``separate`` (§9).
STITCH_ACTION_KEY = "stitch_action"
#: The payload key naming the card the action was taken on.
STITCH_CARD_KEY = "stitch_card"
#: The cheap rungs of each question, in ladder order.
IDENTITY_RUNGS: tuple[Rung[IdentityInput, SubjectVerdict], ...] = (
    EXTERNAL_REF_CONFLICT,
    ALIAS_COLLISION,
)
MENTION_RUNGS: tuple[Rung[MentionInput, SubjectVerdict], ...] = (VERBATIM_IDENTIFIER,)
#: The beliefs of each subject an identity judge reads.
_JUDGE_BELIEFS = 3
_CHUNK = 500
_FORMAT = 1

Kind = Literal["identity", "mention"]


def regions_of(graph: SubjectGraph) -> list[StrandedRegion]:
    """The graph's stranded regions: every island, then every outermost pendant region."""
    out = [StrandedRegion(subjects=r.subjects, beliefs=r.beliefs) for r in graph.islands]
    out += [
        StrandedRegion(
            subjects=r.subjects,
            beliefs=r.beliefs,
            held_by=(r.held_by,) if r.held_by is not None else (),
        )
        for r in graph.pendant
    ]
    return out


async def _sides(session: AsyncSession, subject_ids: Collection[str]) -> dict[str, SubjectSide]:
    ids = sorted(subject_ids)
    out: dict[str, SubjectSide] = {}
    for i in range(0, len(ids), _CHUNK):
        for sid, name, aliases_raw, refs_raw in (
            await session.execute(
                select(
                    SubjectRow.id,
                    SubjectRow.canonical_name,
                    SubjectRow.aliases_json,
                    SubjectRow.external_ids_json,
                ).where(SubjectRow.id.in_(ids[i : i + _CHUNK]))
            )
        ).all():
            out[sid] = SubjectSide(
                subject_id=sid,
                spellings=(name, *_aliases(aliases_raw)),
                refs=_refs(refs_raw),
            )
    return out


def _aliases(raw: str | None) -> tuple[str, ...]:
    try:
        value = json.loads(raw) if raw else []
    except ValueError:
        return ()
    return tuple(a for a in value if isinstance(a, str)) if isinstance(value, list) else ()


def _refs(raw: str | None) -> tuple[tuple[str, str], ...]:
    try:
        value = json.loads(raw) if raw else []
    except ValueError:
        return ()
    if not isinstance(value, list):
        return ()
    out = []
    for item in value:
        if isinstance(item, dict) and isinstance(item.get("namespace"), str):
            ident = item.get("id")
            if isinstance(ident, str) and ident:
                out.append((item["namespace"], ident))
    return tuple(out)


async def _contents(session: AsyncSession, belief_ids: Collection[str]) -> dict[str, str]:
    ids = sorted(belief_ids)
    out: dict[str, str] = {}
    for i in range(0, len(ids), _CHUNK):
        for pid, content in (
            await session.execute(
                select(ParticleRow.id, ParticleRow.content).where(
                    ParticleRow.id.in_(ids[i : i + _CHUNK])
                )
            )
        ).all():
            out[pid] = content
    return out


@dataclass
class Candidates:
    """Tonight's regions and the two questions' candidates on them."""

    regions: list[StrandedRegion]
    identity: list[tuple[str, IdentityInput]]
    mention: list[tuple[str, MentionInput]]
    sides: dict[str, SubjectSide]
    subject_beliefs: dict[str, list[str]]
    region_beliefs: dict[str, list[str]] = field(default_factory=dict)
    """Each region's beliefs (the holders left out), by key, sorted."""

    @property
    def sizes(self) -> dict[str, int]:
        """Each region's size (its beliefs), by key."""
        return {r.key: r.beliefs for r in self.regions}


async def find_candidates(
    session: AsyncSession, graph: SubjectGraph, in_graph: Mapping[str, Sequence[str]]
) -> Candidates:
    """Gather the subjects and beliefs the questions read, and pair them."""
    regions = regions_of(graph)
    region_of: dict[str, str] = {}
    for region in regions:
        for sid in region.subjects:
            region_of[sid] = region.key
    holders = {b for region in regions for b in region.held_by}

    subject_beliefs: dict[str, list[str]] = defaultdict(list)
    on_region: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for pid, subjects in in_graph.items():
        for sid in subjects:
            subject_beliefs[sid].append(pid)
        if pid in holders or not subjects:
            continue
        keys = {region_of.get(sid) for sid in subjects}
        if len(keys) == 1 and None not in keys:
            key = next(iter(keys))
            assert key is not None
            on_region[key].append((pid, list(subjects)))

    sides = await _sides(session, set(graph.main_body) | set(region_of))
    contents = await _contents(session, [pid for rows in on_region.values() for pid, _ in rows])
    beliefs = {
        key: [(pid, contents[pid], subs) for pid, subs in sorted(rows) if pid in contents]
        for key, rows in on_region.items()
    }
    index = NameIndex.build(sides[sid] for sid in sorted(graph.main_body) if sid in sides)
    return Candidates(
        regions=regions,
        identity=identity_candidates(regions, sides, graph.main_body),
        mention=mention_candidates(regions, beliefs, index, sides),
        sides=sides,
        subject_beliefs=dict(subject_beliefs),
        region_beliefs={key: sorted(pid for pid, _ in rows) for key, rows in on_region.items()},
    )


def _identity_key(item: IdentityInput) -> VerdictKey:
    return owner_key(
        QuestionKind.SUBJECT_IDENTITY, item.stranded.identity_text, item.main.identity_text
    )


def _mention_key(item: MentionInput) -> VerdictKey:
    return owner_key(QuestionKind.SUBJECT_MENTION, item.content, item.subject.identity_text)


def _candidate(kind: Kind, item: IdentityInput | MentionInput, stamp: RungStamp) -> dict[str, Any]:
    if isinstance(item, IdentityInput):
        return {
            "id": f"identity:{item.stranded.subject_id}:{item.main.subject_id}",
            "kind": kind,
            "source": item.stranded.subject_id,
            "source_name": item.stranded.name,
            "target": item.main.subject_id,
            "target_name": item.main.name,
            "rung": str(stamp),
        }
    return {
        "id": f"mention:{item.belief_id}:{item.subject.subject_id}",
        "kind": kind,
        "belief": item.belief_id,
        "target": item.subject.subject_id,
        "target_name": item.subject.name,
        "matched": item.matched,
        "rung": str(stamp),
    }


@dataclass
class CandidateRun:
    """What the candidate half did tonight."""

    identity_candidates: int = 0
    mention_candidates: int = 0
    rows_written: int = 0
    judge_calls: int = 0
    judge_waiting: int = 0
    regions_with_admitted_candidate: int = 0
    cards_built: int = 0
    carded: int = 0
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    verdicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Per rung stamp: whether shadow or admitted, and its verdicts by size bucket."""

    def payload(self, carded: list[dict[str, Any]]) -> dict[str, Any]:
        """The snapshot's ``stitch`` key."""
        return {
            "format": _FORMAT,
            "identity_candidates": self.identity_candidates,
            "mention_candidates": self.mention_candidates,
            "ledger_rows_written": self.rows_written,
            "judge_calls": self.judge_calls,
            "judge_waiting": self.judge_waiting,
            "regions_with_admitted_candidate": self.regions_with_admitted_candidate,
            "cards_built": self.cards_built,
            "verdicts": self.verdicts,
            "candidate_seconds": round(self.seconds, 3),
            "warnings": list(self.warnings),
            "carded": carded,
        }

    def count(self, stamp: RungStamp, *, shadow: bool, verdict: str, bucket: str) -> None:
        entry = self.verdicts.setdefault(str(stamp), {"state": "", "by_bucket": {}})
        entry["state"] = "shadow" if shadow else "admitted"
        by_verdict = entry["by_bucket"].setdefault(verdict, {})
        by_verdict[bucket] = by_verdict.get(bucket, 0) + 1


#: The model call a judge makes: the test seam.
JudgeCallFn = Callable[..., Awaitable[str | None]]


async def _judge_call(prompt: str, *, max_tokens: int, system: str) -> str | None:
    """One judge completion. The test seam."""
    # Deferred import: a test seam. Tests patch
    # ``particles.operations.stitch._judge_call``; tests/AGENTS.md § Mocking strategy.
    from particles.llm.breaker import _llm_call

    return await _llm_call(prompt, max_tokens, system=system, purpose="semantic_lint")


async def run_candidates(
    session: AsyncSession,
    graph: SubjectGraph,
    in_graph: Mapping[str, Sequence[str]],
    *,
    previous_carded: Collection[str] = (),
    judge_calls: int | None = None,
    identity_rungs: tuple[Rung[IdentityInput, SubjectVerdict], ...] | None = None,
    mention_rungs: tuple[Rung[MentionInput, SubjectVerdict], ...] | None = None,
) -> tuple[CandidateRun, list[dict[str, Any]]]:
    """Ask the cheap rungs, then the judges within their cap; choose the carded regions.

    ``judge_calls`` caps the model calls (``None`` reads
    ``consolidation.stitch.max_judge_calls``). ``identity_rungs`` and
    ``mention_rungs`` default to the declared rungs, read at call time; a test
    passes admitted copies. Returns the run's counts and the carded regions,
    largest first.
    """
    identity_rungs = IDENTITY_RUNGS if identity_rungs is None else identity_rungs
    mention_rungs = MENTION_RUNGS if mention_rungs is None else mention_rungs
    begin = time.monotonic()
    cfg = get_config().consolidation.stitch
    run = CandidateRun()
    found = await find_candidates(session, graph, in_graph)
    run.identity_candidates = len(found.identity)
    run.mention_candidates = len(found.mention)
    sizes = found.sizes

    ledger: dict[RungStamp, dict[VerdictKey, str]] = defaultdict(dict)
    shadow_stamps: set[RungStamp] = set()
    admitted: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    undecided_identity: list[tuple[str, IdentityInput]] = []
    undecided_mention: list[tuple[str, MentionInput]] = []

    def note(
        region: str,
        stamp: RungStamp,
        shadow: bool,
        verdict: SubjectVerdict,
        key: VerdictKey,
    ) -> None:
        if verdict is SubjectVerdict.ABSTAIN:
            return
        ledger[stamp][key] = verdict.value
        if shadow:
            shadow_stamps.add(stamp)
        run.count(stamp, shadow=shadow, verdict=verdict.value, bucket=size_bucket(sizes[region]))

    identity_ladder: Ladder[IdentityInput, SubjectVerdict] = Ladder(
        kind=QuestionKind.SUBJECT_IDENTITY, abstain=SubjectVerdict.ABSTAIN, rungs=identity_rungs
    )
    for region, item in found.identity:
        key = _identity_key(item)
        settled = settle(identity_ladder, item)
        for stamp, verdict in settled.shadow:
            note(region, stamp, True, verdict, key)
        for stamp, verdict in settled.trail:
            note(region, stamp, False, verdict, key)
        if settled.verdict is SubjectVerdict.YES and settled.decided_by is not None:
            cand = _candidate("identity", item, settled.decided_by)
            admitted[region].setdefault(cand["id"], cand)
        elif settled.verdict is SubjectVerdict.ABSTAIN:
            undecided_identity.append((region, item))

    mention_ladder: Ladder[MentionInput, SubjectVerdict] = Ladder(
        kind=QuestionKind.SUBJECT_MENTION, abstain=SubjectVerdict.ABSTAIN, rungs=mention_rungs
    )
    for region, mention in found.mention:
        mkey = _mention_key(mention)
        msettled = settle(mention_ladder, mention)
        for stamp, verdict in msettled.shadow:
            note(region, stamp, True, verdict, mkey)
        for stamp, verdict in msettled.trail:
            note(region, stamp, False, verdict, mkey)
        if msettled.verdict is SubjectVerdict.YES and msettled.decided_by is not None:
            cand = _candidate("mention", mention, msettled.decided_by)
            admitted[region].setdefault(cand["id"], cand)
        elif msettled.verdict is SubjectVerdict.ABSTAIN:
            undecided_mention.append((region, mention))

    cap = cfg.max_judge_calls if judge_calls is None else judge_calls
    if cap > 0 and (undecided_identity or undecided_mention):
        await _ask_judges(
            session,
            found,
            undecided_identity,
            undecided_mention,
            cap=cap,
            batch=cfg.judge_batch,
            admitted_stamps=frozenset(cfg.judge_admitted),
            run=run,
            note=note,
            admitted=admitted,
        )
    else:
        run.judge_waiting = len(undecided_identity) + len(undecided_mention) if cap > 0 else 0

    run.rows_written = await remember_rungs(session, ledger, shadow=frozenset(shadow_stamps))

    with_yes = {region: sizes[region] for region, cands in admitted.items() if cands}
    run.regions_with_admitted_candidate = len(with_yes)
    chosen = select_regions(with_yes, previous_carded, cfg.max_cards)
    run.cards_built = sum(1 for key in chosen if key not in previous_carded)
    run.carded = len(chosen)
    by_key = {r.key: r for r in found.regions}
    carded = [
        {
            "key": key,
            "subjects": list(by_key[key].subjects),
            "beliefs": by_key[key].beliefs,
            "held_by": list(by_key[key].held_by),
            "candidates": [admitted[key][cid] for cid in sorted(admitted[key])],
            "belief_ids": _card_beliefs(admitted[key], found.region_beliefs.get(key, [])),
        }
        for key in chosen
    ]
    run.seconds = time.monotonic() - begin
    return run, carded


#: The most of a region's beliefs a card names (its briefs and its leverage).
CARD_BELIEFS = 20


def _card_beliefs(candidates: Mapping[str, Mapping[str, Any]], region: Sequence[str]) -> list[str]:
    """The beliefs a region's card names: its mention candidates' first, then the rest, capped."""
    named = sorted({str(c["belief"]) for c in candidates.values() if c.get("belief")})
    rest = [pid for pid in region if pid not in set(named)]
    return [*named, *rest][:CARD_BELIEFS]


async def _ask_judges(
    session: AsyncSession,
    found: Candidates,
    identity: list[tuple[str, IdentityInput]],
    mention: list[tuple[str, MentionInput]],
    *,
    cap: int,
    batch: int,
    admitted_stamps: frozenset[str],
    run: CandidateRun,
    note: Callable[[str, RungStamp, bool, SubjectVerdict, VerdictKey], None],
    admitted: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """The model rungs, largest regions first, within ``cap`` calls.

    A question the judge already answered for this key at this version is not
    asked again. A failed or refused call answers nothing, and the rest wait.
    """
    from particles.egress import EgressRefused

    sizes = found.sizes
    identity.sort(key=lambda pair: (-sizes[pair[0]], pair[0]))
    mention.sort(key=lambda pair: (-sizes[pair[0]], pair[0]))
    id_stamp, mention_stamp = identity_judge_stamp(), mention_judge_stamp()
    id_admitted = str(id_stamp) in admitted_stamps
    mention_admitted = str(mention_stamp) in admitted_stamps

    def keep(
        kind: Kind,
        region: str,
        item: IdentityInput | MentionInput,
        verdict: SubjectVerdict,
        stamp: RungStamp,
        is_admitted: bool,
        key: VerdictKey,
    ) -> None:
        note(region, stamp, not is_admitted, verdict, key)
        if verdict is SubjectVerdict.YES and is_admitted:
            cand = _candidate(kind, item, stamp)
            admitted[region].setdefault(cand["id"], cand)

    async def known(
        stamp: RungStamp, keys: list[VerdictKey], is_admitted: bool
    ) -> dict[VerdictKey, str]:
        return await newest_rung_verdicts(session, stamp, keys, shadow=not is_admitted)

    id_keys = [_identity_key(item) for _, item in identity]
    id_known = await known(id_stamp, id_keys, id_admitted)
    ask_identity: list[tuple[str, IdentityInput, VerdictKey]] = []
    for (region, item), key in zip(identity, id_keys, strict=True):
        if key in id_known:
            keep(
                "identity", region, item, SubjectVerdict(id_known[key]), id_stamp, id_admitted, key
            )
        else:
            ask_identity.append((region, item, key))
    m_keys = [_mention_key(item) for _, item in mention]
    m_known = await known(mention_stamp, m_keys, mention_admitted)
    ask_mention: list[tuple[str, MentionInput, VerdictKey]] = []
    for (region, mitem), key in zip(mention, m_keys, strict=True):
        if key in m_known:
            keep(
                "mention",
                region,
                mitem,
                SubjectVerdict(m_known[key]),
                mention_stamp,
                mention_admitted,
                key,
            )
        else:
            ask_mention.append((region, mitem, key))

    calls = 0
    asked_identity = 0
    contents: dict[str, str] = {}
    stopped = False
    for start in range(0, len(ask_identity), batch):
        if calls >= cap or stopped:
            break
        chunk = ask_identity[start : start + batch]
        if llm_circuit_open():
            run.warnings.append("The LLM breaker is open; the judges were not asked.")
            stopped = True
            break
        wanted = {
            pid
            for _, item, _ in chunk
            for side in (item.stranded, item.main)
            for pid in sorted(found.subject_beliefs.get(side.subject_id, ()))[:_JUDGE_BELIEFS]
        }
        contents.update(await _contents(session, wanted - set(contents)))

        def few(side: SubjectSide) -> list[str]:
            ids = sorted(found.subject_beliefs.get(side.subject_id, ()))[:_JUDGE_BELIEFS]
            return [contents[pid] for pid in ids if pid in contents]

        try:
            answers = await run_identity_judge(
                [(item, few(item.stranded), few(item.main)) for _, item, _ in chunk], _judge_call
            )
        except EgressRefused:
            run.warnings.append("network.egress refuses the judge's endpoint; nothing asked.")
            stopped = True
            break
        except Exception as exc:  # a judge failure never fails the pass
            run.warnings.append(f"The identity judge call failed ({type(exc).__name__}).")
            log.warning("stitch: identity judge call failed: %s", type(exc).__name__)
            stopped = True
            break
        calls += 1
        asked_identity += len(chunk)
        for (region, item, key), verdict in zip(chunk, answers, strict=True):
            keep("identity", region, item, verdict, id_stamp, id_admitted, key)

    asked_mention = 0
    for start in range(0, len(ask_mention), batch):
        if calls >= cap or stopped:
            break
        mchunk = ask_mention[start : start + batch]
        if llm_circuit_open():
            run.warnings.append("The LLM breaker is open; the judges were not asked.")
            break
        try:
            manswers = await run_mention_judge([m for _, m, _ in mchunk], _judge_call)
        except EgressRefused:
            run.warnings.append("network.egress refuses the judge's endpoint; nothing asked.")
            break
        except Exception as exc:  # a judge failure never fails the pass
            run.warnings.append(f"The mention judge call failed ({type(exc).__name__}).")
            log.warning("stitch: mention judge call failed: %s", type(exc).__name__)
            break
        calls += 1
        asked_mention += len(mchunk)
        for (region, mitem, key), verdict in zip(mchunk, manswers, strict=True):
            keep("mention", region, mitem, verdict, mention_stamp, mention_admitted, key)
    run.judge_calls = calls
    run.judge_waiting = (len(ask_identity) - asked_identity) + (len(ask_mention) - asked_mention)


# ---------------------------------------------------------------------------
# The labelling sheet
# ---------------------------------------------------------------------------

#: The labelling sheet's columns. ``text_a`` and ``text_b`` are what the ledger
#: hashes (a subject's folded spellings, a belief's content), so
#: ``labels record`` keys each label as the rung keyed its verdict.
SHEET_COLUMNS = (
    "n",
    "stratum",
    "region",
    "region_beliefs",
    "first",
    "second",
    "text_a",
    "text_b",
    "label",
)

_QUESTION_OF = {
    EXTERNAL_REF_CONFLICT.name: QuestionKind.SUBJECT_IDENTITY,
    ALIAS_COLLISION.name: QuestionKind.SUBJECT_IDENTITY,
    "identity_judge": QuestionKind.SUBJECT_IDENTITY,
    VERBATIM_IDENTIFIER.name: QuestionKind.SUBJECT_MENTION,
    "mention_judge": QuestionKind.SUBJECT_MENTION,
}

#: Every stitch rung ``labels sheet`` can draw a sheet from.
STITCH_RUNG_NAMES: tuple[str, ...] = tuple(sorted(_QUESTION_OF))


def stitch_rung_question(rung: str) -> QuestionKind | None:
    """The question a stitch rung answers, by its name; ``None`` for any other rung."""
    return _QUESTION_OF.get(rung)


def stitch_rung_stamp(rung: str) -> RungStamp:
    """A stitch rung's current stamp: a judge's version is its prompt's hash."""
    cheap = {r.name: r.stamp for r in IDENTITY_RUNGS} | {r.name: r.stamp for r in MENTION_RUNGS}
    if rung in cheap:
        return cheap[rung]
    if rung == "identity_judge":
        return identity_judge_stamp()
    if rung == "mention_judge":
        return mention_judge_stamp()
    raise ValueError(f"no stitch rung {rung!r}; one of {', '.join(sorted(_QUESTION_OF))}")


async def write_sheet(
    session: AsyncSession,
    path: Path,
    rung: str,
    *,
    size: int = 100,
    seed: int | None = 20261215,
    verdict: str = SubjectVerdict.YES.value,
) -> tuple[QuestionKind, RungStamp, int, int]:
    """Write a seeded random sample of ``rung``'s ``verdict`` answers on tonight's store.

    The pool is every candidate the current graph poses whose newest ledger
    verdict from the rung, at its current version, is ``verdict``, shadow or
    admitted. Returns the question, the rung's stamp, the pool and the rows
    written. Writes nothing to the store.
    """
    from particles.core.subject_graph import analyse
    from particles.operations.subject_graph import gather_graph

    stamp = stitch_rung_stamp(rung)
    question = _QUESTION_OF[rung]
    in_graph = await gather_graph(session)
    graph = analyse(in_graph)
    found = await find_candidates(session, graph, in_graph)
    rows: list[tuple[str, str, str, str, str]] = []
    if question is QuestionKind.SUBJECT_IDENTITY:
        keys = [_identity_key(item) for _, item in found.identity]
        items: Sequence[tuple[str, IdentityInput | MentionInput]] = found.identity
    else:
        keys = [_mention_key(item) for _, item in found.mention]
        items = found.mention
    newest: dict[VerdictKey, str] = {}
    for shadow in (True, False):
        newest.update(await newest_rung_verdicts(session, stamp, keys, shadow=shadow))
    seen: set[VerdictKey] = set()
    for (region, item), key in zip(items, keys, strict=True):
        if newest.get(key) != verdict or key in seen:
            continue
        seen.add(key)
        if isinstance(item, IdentityInput):
            rows.append(
                (
                    region,
                    _display(item.stranded),
                    _display(item.main),
                    item.stranded.identity_text,
                    item.main.identity_text,
                )
            )
        else:
            rows.append(
                (
                    region,
                    item.content,
                    f"{_display(item.subject)} (found as {item.matched!r})",
                    item.content,
                    item.subject.identity_text,
                )
            )
    pool = len(rows)
    rows.sort()
    sample = random.Random(seed).sample(rows, min(size, pool))
    sizes = found.sizes
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(csv_row(SHEET_COLUMNS))
        for n, (region, first, second, text_a, text_b) in enumerate(sample, start=1):
            writer.writerow(
                csv_row(
                    [
                        str(n),
                        str(stamp),
                        region,
                        str(sizes.get(region, 0)),
                        first,
                        second,
                        text_a,
                        text_b,
                        "",
                    ]
                )
            )
    return question, stamp, pool, len(sample)


def _display(side: SubjectSide) -> str:
    others = [s for s in side.spellings[1:] if s.strip()]
    return side.name + (f" (also {'; '.join(others)})" if others else "")
