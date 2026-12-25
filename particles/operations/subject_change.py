# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Change or remove one subject link of a belief in place, and undo it.

The shell around :mod:`particles.core.subject_change`, in the gather / decide /
apply shape. A subject link is an annotation, edited in place with
an operator event, so the belief keeps its id, its confidence, its provenance,
its utility evidence, its relations and its observer scope. A Subject a removal
leaves with no beliefs is kept, and removing the last link returns the belief
to the subjectless queue (the owner's rulings).

- **Gather**, outside the writer lock: the operator guards assign-subject uses,
  the ordered links, the structured subject, and for a name the live authority
  lookups, so no network call holds the lock.
- **Decide**: the pure plan.
- **Apply**, under the lock: the guards and the links read again, the target
  read again, the plan re-run, a compare-and-set write
  (``replace_subject_links``), and one ``PARTICLE_SUBJECT_CHANGED`` event.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from particles.config import get_config
from particles.core.provisional import ResolutionKind
from particles.core.record_id import is_record_id_name
from particles.core.schema import Particle, Subject
from particles.core.subject_change import (
    SubjectChangeConflict,
    SubjectChangePlan,
    SubjectChangeRefused,
    UndoTarget,
    plan_subject_add,
    plan_subject_change,
    plan_undo,
    undo_target_from_change,
    undo_target_from_relink,
)
from particles.extraction.structure import bind_subject_id
from particles.operations.agent_write import _apply_phase, _load_mutable_target
from particles.operations.subject_provisional import operator_touched
from particles.store.event_store import (
    EventRefKind,
    OperatorEvent,
    OperatorEventType,
    get_event,
    list_events,
    record_event,
)
from particles.store.particle_store import set_structured_claim
from particles.store.subject_store import get_subject, replace_subject_links

#: How many of one belief's change events the "already undone" check reads.
#: One belief carries a handful; the bound only keeps a pathological log finite.
_UNDO_SCAN_LIMIT = 10_000


class SubjectChangeResult(BaseModel):
    """What a change-subject write or its Undo did."""

    particle_id: str
    event_id: str
    before: list[str]
    after: list[str]
    removed_subject_id: str | None = None
    added_subject_id: str | None = None
    added_subject_name: str | None = None
    subjectless: bool = False
    undoes: str | None = None


@dataclass(frozen=True)
class _Read:
    """The belief as a write plans against it."""

    target: Particle
    links: list[str]
    structured: str | None


async def _read(session: Any, particle_id: str) -> _Read:
    # The operator guards assign-subject uses: present, ACTIVE, and a
    # HUMAN_REVIEW non-claim refused.
    identity = get_config().mcp.write.asserter_identity
    target = await _load_mutable_target(session, particle_id, identity, operator=True)
    structured = target.structured_claim.subject_id if target.structured_claim else None
    return _Read(target=target, links=list(target.subject_ids), structured=structured)


def _binds(target: Particle, subject: Subject) -> bool:
    """Whether the structured claim's subject term names ``subject``."""
    if target.structured_claim is None:
        return False
    names = [subject.canonical_name, *subject.aliases]
    bound = bind_subject_id(target.structured_claim, names, [subject.id] * len(names))
    return bound.subject_id == subject.id


async def change_subject(
    session: Any,
    *,
    store: str,
    particle_id: str,
    from_subject_id: str,
    to_subject_id: str | None = None,
    to_subject_name: str | None = None,
    remove: bool = False,
    actor: str,
    commit_under_lock: bool = False,
) -> SubjectChangeResult:
    """Swap or remove one subject link of an ACTIVE belief in place.

    Exactly one of ``to_subject_id``, ``to_subject_name`` and ``remove``. A
    name resolves through the standard resolver's operator path, as
    assign-subject's does. ``commit_under_lock`` is assign-subject's: the
    writes commit inside ``store``'s writer lock, which the name's lookups
    never hold, and the guards and links are read again under it. Without it
    the caller owns the transaction.

    Raises:
        SubjectChangeRefused: a bad request or a guard the plan refuses.
        SubjectChangeConflict / SubjectLinksChanged: the links moved since read.
        ValueError: a guard (missing belief, not ACTIVE, HUMAN_REVIEW
            non-claim) or a missing Subject.
    """
    # Deferred import: tests patch ``particles.ingest.subject_resolver``'s
    # functions, as they do for assign-subject (tests/AGENTS.md § Mocking
    # strategy); a module-top binding would freeze them.
    from particles.ingest.subject_resolver import (
        RecordIdSubjectError,
        prefetch_subjects,
        resolve_subject,
    )

    chosen = sum((to_subject_id is not None, to_subject_name is not None, remove))
    if chosen != 1:
        raise SubjectChangeRefused(
            "Provide exactly one of to_subject_id, to_subject_name or remove."
        )
    name = to_subject_name.strip() if to_subject_name is not None else None
    if to_subject_name is not None and not name:
        raise SubjectChangeRefused("to_subject_name must be non-empty.")
    if name is not None and is_record_id_name(name):
        # Refused before the writer lock; ``resolve_subject`` refuses it too.
        raise RecordIdSubjectError(name)

    read = await _read(session, particle_id)
    if to_subject_id is not None and await get_subject(session, to_subject_id) is None:
        raise ValueError(f"Subject {to_subject_id!r} not found.")
    # The plan's own refusals answer before any lookup: no such link, and an id
    # target that is unchanged or already linked. A name's target is checked
    # once it resolves, under the lock.
    plan_subject_change(read.links, read.structured, from_id=from_subject_id, to_id=to_subject_id)
    answers = None
    if name is not None:
        answers = (
            await prefetch_subjects(
                session, [name], particle_content=read.target.content, kind=ResolutionKind.OPERATOR
            )
        ).answers

    async with _apply_phase(session, store, commit_under_lock):
        if commit_under_lock:
            # Under the lock: another writer may have retired the belief or
            # moved its links since they were read.
            fresh = await _read(session, particle_id)
            if fresh.links != read.links:
                raise SubjectChangeConflict(
                    "The belief's subjects changed since they were read; "
                    f"they are now {fresh.links}."
                )
            read = fresh
        target_subject: Subject | None = None
        if to_subject_id is not None:
            # Read the target under the lock: a Subject deleted or merged away
            # since the gather is refused, never linked.
            target_subject = await get_subject(session, to_subject_id)
            if target_subject is None:
                raise ValueError(f"Subject {to_subject_id!r} not found.")
        elif name is not None:
            # The answers replay only the network lookups; the local match runs
            # against the store under the lock, so a Subject another writer
            # created or merged since is found and reused.
            target_subject = await resolve_subject(
                session,
                name,
                asserted_by=actor,
                particle_content=read.target.content,
                answers=answers,
                kind=ResolutionKind.OPERATOR,
            )
        binds = (
            target_subject is not None
            and read.structured == from_subject_id
            and _binds(read.target, target_subject)
        )
        plan = plan_subject_change(
            read.links,
            read.structured,
            from_id=from_subject_id,
            to_id=target_subject.id if target_subject is not None else None,
            binds_new=binds,
        )
        event = await _apply(
            session,
            read,
            plan,
            actor=actor,
            resolved_by="id" if to_subject_id is not None else ("name" if name else None),
            spelled=name,
            undoes=None,
        )
        if to_subject_id is not None:
            # An operator's act addressed to a Subject by id accepts a
            # provisional one for everyone.
            assert target_subject is not None
            await operator_touched(session, target_subject.id, actor=actor, act="change-subject")
    return _result(particle_id, event, plan, target_subject)


async def add_subject_link(
    session: Any,
    *,
    store: str,
    particle_id: str,
    to_subject_id: str,
    actor: str,
    extra_payload: Mapping[str, Any] | None = None,
    commit_under_lock: bool = False,
) -> SubjectChangeResult:
    """Add one subject link to an ACTIVE belief, keeping the rest.

    The stitch card's link: a belief on a stranded subject that names a
    main-body subject gains that link. Recorded as a ``PARTICLE_SUBJECT_CHANGED``
    with ``removed`` empty, so :func:`undo_subject_change` reverses it.
    ``extra_payload`` joins the event's payload (the card it was taken on).

    Raises:
        SubjectChangeRefused: the subject is already linked.
        SubjectChangeConflict: the links moved since read.
        ValueError: a guard on the belief, or a missing Subject.
    """
    read = await _read(session, particle_id)
    plan_subject_add(read.links, read.structured, to_id=to_subject_id)
    async with _apply_phase(session, store, commit_under_lock):
        if commit_under_lock:
            fresh = await _read(session, particle_id)
            if fresh.links != read.links:
                raise SubjectChangeConflict(
                    "The belief's subjects changed since they were read; "
                    f"they are now {fresh.links}."
                )
            read = fresh
        target_subject = await get_subject(session, to_subject_id)
        if target_subject is None:
            raise ValueError(f"Subject {to_subject_id!r} not found.")
        plan = plan_subject_add(read.links, read.structured, to_id=to_subject_id)
        event = await _apply(
            session,
            read,
            plan,
            actor=actor,
            resolved_by="id",
            spelled=None,
            undoes=None,
            extra=extra_payload,
        )
        await operator_touched(session, target_subject.id, actor=actor, act="link-subject")
    return _result(particle_id, event, plan, target_subject)


async def undo_subject_change(
    session: Any,
    *,
    store: str,
    particle_id: str,
    event_id: str,
    actor: str,
    commit_under_lock: bool = False,
) -> SubjectChangeResult:
    """Apply the inverse of one recorded subject write on one belief.

    The event is a ``PARTICLE_SUBJECT_CHANGED`` or a per-belief
    ``SUBJECTS_RELINKED`` (an assign) naming this belief. The inverse applies
    only when the belief's ordered links equal what that write left, and only
    once; it is recorded as a new ``PARTICLE_SUBJECT_CHANGED`` whose ``undoes``
    names the event.

    Raises:
        SubjectChangeRefused: no such event, the wrong belief or kind, a batch
            relink, or an event already undone.
        SubjectChangeConflict: the links moved since that write.
        ValueError: a guard on the belief.
    """
    async with _apply_phase(session, store, commit_under_lock):
        event = await get_event(session, event_id)
        target = _undo_target(event, particle_id)
        if await _already_undone(session, particle_id, event_id):
            raise SubjectChangeRefused(f"Event {event_id!r} has already been undone.")
        read = await _read(session, particle_id)
        plan = plan_undo(target, read.links, read.structured)
        written = await _apply(
            session,
            read,
            plan,
            actor=actor,
            resolved_by=None,
            spelled=None,
            undoes=event_id,
        )
    added = await get_subject(session, plan.added) if plan.added is not None else None
    return _result(particle_id, written, plan, added, undoes=event_id)


def _undo_target(event: OperatorEvent | None, particle_id: str) -> UndoTarget:
    if event is None:
        raise SubjectChangeRefused("No such event.")
    named = {r.ref_id for r in event.refs if r.ref_kind is EventRefKind.PARTICLE}
    if particle_id not in named:
        raise SubjectChangeRefused(f"Event {event.event_id!r} does not name this belief.")
    payload = event.payload or {}
    if event.event_type is OperatorEventType.PARTICLE_SUBJECT_CHANGED:
        return undo_target_from_change(payload)
    if event.event_type is OperatorEventType.SUBJECTS_RELINKED:
        return undo_target_from_relink(payload)
    raise SubjectChangeRefused(
        f"A {event.event_type.value} event is not a subject write this can undo."
    )


async def _already_undone(session: Any, particle_id: str, event_id: str) -> bool:
    # The belief's own change events, through the (ref_kind, ref_id) index.
    events = await list_events(
        session,
        ref_kind=EventRefKind.PARTICLE,
        ref_id=particle_id,
        event_type=OperatorEventType.PARTICLE_SUBJECT_CHANGED,
        limit=_UNDO_SCAN_LIMIT,
    )
    return any((e.payload or {}).get("undoes") == event_id for e in events)


async def _apply(
    session: Any,
    read: _Read,
    plan: SubjectChangePlan,
    *,
    actor: str,
    resolved_by: str | None,
    spelled: str | None,
    undoes: str | None,
    extra: Mapping[str, Any] | None = None,
) -> OperatorEvent:
    """Write a plan and record its event. Does not commit."""
    pid = read.target.id
    await replace_subject_links(session, pid, plan.before, plan.after)
    claim = read.target.structured_claim
    if claim is not None and plan.structured_after != claim.subject_id:
        await set_structured_claim(
            session, pid, claim.model_copy(update={"subject_id": plan.structured_after})
        )
    # Every Subject the write moved, so ``events list --subject`` finds it for each.
    changed = [
        sid for sid in (*plan.before, *plan.after) if (sid in plan.before) != (sid in plan.after)
    ]
    return await record_event(
        session,
        actor=actor,
        event_type=OperatorEventType.PARTICLE_SUBJECT_CHANGED,
        refs=[
            (EventRefKind.PARTICLE, pid),
            *[(EventRefKind.SUBJECT, sid) for sid in changed],
        ],
        payload={
            **(extra or {}),
            "before": list(plan.before),
            "after": list(plan.after),
            "removed": plan.removed,
            "added": plan.added,
            "names": await _names(session, [*plan.before, *plan.after]),
            "resolved_by": resolved_by,
            "spelled": spelled,
            "structured_subject": {
                "before": plan.structured_before,
                "after": plan.structured_after,
            },
            "undoes": undoes,
        },
    )


async def _names(session: Any, ids: Iterable[str]) -> dict[str, str]:
    """Each Subject's canonical name now, so the log reads right after a rename."""
    out: dict[str, str] = {}
    for sid in dict.fromkeys(ids):
        subject = await get_subject(session, sid)
        if subject is not None:
            out[sid] = subject.canonical_name
    return out


def _result(
    particle_id: str,
    event: OperatorEvent,
    plan: SubjectChangePlan,
    added: Subject | None,
    *,
    undoes: str | None = None,
) -> SubjectChangeResult:
    return SubjectChangeResult(
        particle_id=particle_id,
        event_id=event.event_id,
        before=list(plan.before),
        after=list(plan.after),
        removed_subject_id=plan.removed,
        added_subject_id=plan.added,
        added_subject_name=added.canonical_name if added is not None else None,
        subjectless=plan.subjectless,
        undoes=undoes,
    )
