# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Fold stored work-identifier Subjects, and retire commits, branches and task ids.

The shell around :func:`particles.core.work_fold.plan_work_fold`: gather the
store's Subjects named like a pull request, release, commit, branch or task
id, with their active claim counts and which namespaces their sources belong
to, decide, then apply each step as its own event:

- **anchor**: a group's target gains the ``work`` identity, its canonical
  name and its class (one ``SUBJECT_RECLASSIFIED`` event holding it as it was);
- **merge**: each other spelling merges into the target (one
  ``SUBJECTS_MERGED`` event per source, holding the source as it was);
- **retire**: a commit, branch or task-id Subject is deleted (one
  ``SUBJECT_DELETED`` event holding it as it was and the particles it left).

:func:`undo_step` reverses any one of them from its event alone. The tags and
commits that place a bare release and confirm a bare hex string are the
operator's to supply from a checkout: the store does not know them, and inside
the engine container there is no checkout.
"""

from __future__ import annotations

import bisect
import json
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import ExternalRef
from particles.core.status import Status
from particles.core.work_fold import (
    WORK_REF_NAMESPACE,
    StoredWorkSubject,
    WorkFoldPlan,
    WorkKind,
    WorkRepository,
    parse_work_id,
    plan_work_fold,
)
from particles.corpus.store import CorpusEntryRow
from particles.ingest.artifact_namespace import artifact_namespace_for, work_repository_for
from particles.operations.artifact_fold import ClaimSpan, claim_spans
from particles.store.event_store import EventRefKind, OperatorEventType, get_event, list_events
from particles.store.particle_store import ParticleRow, ProvenanceEdgeRow
from particles.store.subject_store import (
    ParticleSubjectRow,
    SubjectRow,
    anchor_work_subject,
    delete_subject,
    get_subject,
    merge_subjects_many,
    restore_anchored_subject,
    restore_deleted_subject,
    restore_merged_source,
    subject_from_record,
    subject_record,
)

#: The actor every step of the fold, and its undo, records.
FOLD_ACTOR = "subjects-fold-work-ids"

#: How many active claims of a bare change are read for the other-repository refusal.
_CLAIM_TEXTS = 10
_IN_CHUNK = 500


def commit_lookup(shas: Collection[str]) -> WorkRepositoryCommits:
    """A prefix lookup over a checkout's full commit ids."""
    return WorkRepositoryCommits(sorted(s.strip().lower() for s in shas if s.strip()))


@dataclass(frozen=True)
class WorkRepositoryCommits:
    """Answers whether a hex string is the prefix of exactly one known commit."""

    shas: list[str]

    def __call__(self, prefix: str) -> bool:
        prefix = prefix.lower()
        i = bisect.bisect_left(self.shas, prefix)
        if i >= len(self.shas) or not self.shas[i].startswith(prefix):
            return False
        return i + 1 >= len(self.shas) or not self.shas[i + 1].startswith(prefix)


def checkout_repository(
    namespace_key: str,
    *,
    slug: str | None,
    tags: Collection[str] | None,
    commits: Collection[str] | None,
) -> WorkRepository | None:
    """The namespace's repository with what a checkout knows about it.

    ``slug`` overrides the configured repository (a checkout's ``origin``).
    With neither, the namespace has no repository and every bare name is
    refused.
    """
    configured = work_repository_for(namespace_key)
    name = slug or (configured.slug if configured else None)
    if not name:
        return None
    products = configured.products if configured else frozenset()
    tag_set = None if tags is None else frozenset(t.strip() for t in tags if t.strip())
    return WorkRepository(
        slug=name,
        has_tag=None if tag_set is None else tag_set.__contains__,
        has_commit=None if commits is None else commit_lookup(commits),
        products=products
        | frozenset(p.lower() for p in get_config().subject_gate.work_ids.products),
    )


async def _source_namespaces(
    session: AsyncSession, subject_ids: Sequence[str]
) -> dict[str, set[str | None]]:
    """The namespace key of every corpus entry a Subject's claims came from."""
    found: dict[str, set[str | None]] = defaultdict(set)
    ids = list(dict.fromkeys(subject_ids))
    for i in range(0, len(ids), _IN_CHUNK):
        chunk = ids[i : i + _IN_CHUNK]
        rows = await session.execute(
            select(ParticleSubjectRow.subject_id, CorpusEntryRow.tags_json, CorpusEntryRow.uri_r)
            .join(
                ProvenanceEdgeRow, ProvenanceEdgeRow.particle_id == ParticleSubjectRow.particle_id
            )
            .join(CorpusEntryRow, CorpusEntryRow.entry_id == ProvenanceEdgeRow.corpus_entry_id)
            .where(ParticleSubjectRow.subject_id.in_(chunk))
        )
        for sid, tags_json, uri in rows.all():
            found[sid].add(artifact_namespace_for(json.loads(tags_json or "[]"), uri))
    return found


async def _claim_texts(session: AsyncSession, subject_ids: Sequence[str]) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = defaultdict(list)
    ids = list(dict.fromkeys(subject_ids))
    for i in range(0, len(ids), _IN_CHUNK):
        chunk = ids[i : i + _IN_CHUNK]
        rows = await session.execute(
            select(ParticleSubjectRow.subject_id, ParticleRow.content)
            .join(ParticleRow, ParticleRow.id == ParticleSubjectRow.particle_id)
            .where(
                ParticleSubjectRow.subject_id.in_(chunk),
                ParticleRow.status == Status.ACTIVE.value,
            )
        )
        for sid, content in rows.all():
            if len(texts[sid]) < _CLAIM_TEXTS:
                texts[sid].append(content)
    return texts


async def gather_work_subjects(
    session: AsyncSession, namespace_key: str, *, branch_prefixes: Sequence[str]
) -> tuple[list[StoredWorkSubject], dict[str, ClaimSpan]]:
    """Every stored Subject named like a work identifier, as the planner reads it."""
    rows = await session.execute(
        select(SubjectRow.id, SubjectRow.canonical_name, SubjectRow.external_ids_json)
    )
    named: list[tuple[str, str, str | None, bool]] = []
    for sid, name, refs_json in rows.all():
        work_id = parse_work_id(name, branch_prefixes=branch_prefixes)
        if work_id is None:
            continue
        refs: list[dict[str, object]] = json.loads(refs_json)
        work_ref = next(
            (str(r["id"]) for r in refs if r.get("namespace") == WORK_REF_NAMESPACE), None
        )
        bare_change = work_id.kind is WorkKind.CHANGE and work_id.bare
        named.append((sid, name, work_ref, bare_change))
    ids = [sid for sid, *_ in named]
    spans = await claim_spans(session, ids)
    namespaces = await _source_namespaces(session, ids)
    texts = await _claim_texts(session, [sid for sid, _, _, bare in named if bare])
    subjects = [
        StoredWorkSubject(
            subject_id=sid,
            name=name,
            active_claims=spans.get(sid, ClaimSpan()).claims,
            in_namespace=bool(namespaces.get(sid)) and namespaces[sid] == {namespace_key},
            work_ref=work_ref,
            claim_texts=tuple(texts.get(sid, ())),
        )
        for sid, name, work_ref, _ in named
    ]
    return subjects, spans


@dataclass
class WorkFoldReport:
    """A namespace's work fold with the evidence an operator reads it by."""

    namespace_key: str
    repository: str | None
    has_tags: bool
    has_commits: bool
    plan: WorkFoldPlan
    spans: dict[str, ClaimSpan] = field(default_factory=dict)
    applied_events: list[str] = field(default_factory=list)


async def _merge_event_id(session: AsyncSession, source_id: str) -> str | None:
    merged = await list_events(
        session,
        ref_kind=EventRefKind.SUBJECT,
        ref_id=source_id,
        event_type=OperatorEventType.SUBJECTS_MERGED,
        limit=1,
    )
    return merged[0].event_id if merged else None


async def apply_work_fold(
    session: AsyncSession, plan: WorkFoldPlan, *, actor: str = FOLD_ACTOR
) -> list[str]:
    """Anchor, merge and retire, in plan order, one event per step. Caller commits.

    A Subject already gone (merged or deleted meanwhile) is skipped.
    """
    event_ids: list[str] = []
    for group in plan.groups:
        if await get_subject(session, group.target_id) is None:
            continue
        rule = group.placement.subject_class.rpartition(":")[2]
        if group.anchor:
            event_ids.append(
                await anchor_work_subject(
                    session,
                    group.target_id,
                    canonical_name=group.placement.canonical_name,
                    ref=ExternalRef(namespace=WORK_REF_NAMESPACE, id=group.placement.ref_id),
                    subject_class=group.placement.subject_class,
                    actor=actor,
                    extra_payload={"work_rule": rule},
                )
            )
        for source_id in group.source_ids:
            source = await get_subject(session, source_id)
            if source is None:
                continue
            await merge_subjects_many(
                session,
                [source_id],
                group.target_id,
                actor=actor,
                extra_payload={"rule": rule, "source_record": subject_record(source)},
            )
            event_id = await _merge_event_id(session, source_id)
            if event_id:
                event_ids.append(event_id)
    for retirement in plan.retirements:
        if await get_subject(session, retirement.subject_id) is None:
            continue
        await delete_subject(
            session,
            retirement.subject_id,
            actor=actor,
            extra_payload={"rule": "retire", "kind": retirement.kind.value},
        )
        deleted = await list_events(
            session,
            ref_kind=EventRefKind.SUBJECT,
            ref_id=retirement.subject_id,
            event_type=OperatorEventType.SUBJECT_DELETED,
            limit=1,
        )
        if deleted:
            event_ids.append(deleted[0].event_id)
    return event_ids


async def build_work_fold_report(
    session: AsyncSession,
    namespace_key: str,
    repository: WorkRepository | None,
    *,
    retire: bool = False,
    apply: bool = False,
    actor: str = FOLD_ACTOR,
) -> WorkFoldReport:
    """Plan one namespace's work fold, and apply it when asked."""
    cfg = get_config().subject_gate.work_ids
    subjects, spans = await gather_work_subjects(
        session, namespace_key, branch_prefixes=cfg.branch_prefixes
    )
    plan = plan_work_fold(
        subjects,
        repository,
        related=cfg.related_repositories,
        branch_prefixes=cfg.branch_prefixes,
        retire=retire,
    )
    report = WorkFoldReport(
        namespace_key=namespace_key,
        repository=repository.slug if repository else None,
        has_tags=bool(repository and repository.has_tag),
        has_commits=bool(repository and repository.has_commit),
        plan=plan,
        spans=spans,
    )
    if apply:
        report.applied_events = await apply_work_fold(session, plan, actor=actor)
    return report


async def undo_step(session: AsyncSession, event_id: str, *, actor: str = FOLD_ACTOR) -> str:
    """Reverse one anchor, merge or retirement from its event. Caller commits.

    Undo a group's merges before its anchor: an anchor's undo puts back the
    target's name, refs and class and leaves its links alone.

    Returns:
        A one-line account of what was put back.

    Raises:
        ValueError: The event is not a step of this fold, or was undone already.
    """
    event = await get_event(session, event_id)
    if event is None or event.actor != actor:
        raise ValueError(f"Event {event_id} is not a step of the work fold")
    payload = event.payload or {}
    if event.event_type == OperatorEventType.SUBJECTS_MERGED and isinstance(
        payload.get("source_record"), dict
    ):
        source = subject_from_record(payload["source_record"], default_actor=actor)
        moved = await restore_merged_source(
            session,
            source=source,
            target_id=str(payload["target"]),
            particle_ids=[r.ref_id for r in event.refs if r.ref_kind == EventRefKind.PARTICLE],
            keep_on_target=list(payload.get("already_on_target") or []),
            aliases_added=list(payload.get("aliases_added") or []),
            refs_carried=list(payload.get("refs_carried") or []),
            actor=actor,
            payload={"reverses": event_id, "rule": payload.get("rule")},
        )
        return f"recreated {source.canonical_name!r}; {len(moved)} particle link(s) moved back"
    if event.event_type == OperatorEventType.SUBJECT_RECLASSIFIED and isinstance(
        payload.get("previous"), dict
    ):
        subject_id = next(r.ref_id for r in event.refs if r.ref_kind == EventRefKind.SUBJECT)
        await restore_anchored_subject(session, subject_id, payload["previous"], actor=actor)
        return f"restored {payload['previous'].get('canonical_name')!r} as it was"
    if event.event_type == OperatorEventType.SUBJECT_DELETED and isinstance(
        payload.get("record"), dict
    ):
        subject = subject_from_record(payload["record"], default_actor=actor)
        relinked = await restore_deleted_subject(
            session,
            subject=subject,
            particle_ids=[r.ref_id for r in event.refs if r.ref_kind == EventRefKind.PARTICLE],
            actor=actor,
            payload={"reverses": event_id, "rule": "retire"},
            first_placement=(
                payload["first_placement"]
                if isinstance(payload.get("first_placement"), dict)
                else None
            ),
        )
        return f"recreated {subject.canonical_name!r}; {len(relinked)} particle(s) relinked"
    raise ValueError(f"Event {event_id} is not a step of the work fold")
