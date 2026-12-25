# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A recovered subject name as a suggestion on the claim's own card.

The store's relink plan (:func:`plan_gated_relink`) recovers, for a
subjectless belief, the file, record, identifier or command its own text or
record names. This module turns that plan into what a curation card shows and
into the one write that accepts it:

- :func:`suggestions_from_plan` reads, for each planned belief, the names the
  plan recovered and whether a project-scoped Subject of each name exists
  already. It writes nothing.
- :func:`orphan_suggestions` plans the store once and reads those for a set
  of subjectless beliefs; :func:`apply_suggestions` puts them on the cards
  that name the beliefs, and :func:`attach_suggestions` does both.
- :func:`accept_suggested_subject` is the ``accept-subject`` gesture: it plans
  that one belief again, refuses when the plan is not what the curator was
  shown, and otherwise links the belief in place through the write
  ``assign-subject`` makes.

Gather / decide / apply: the plan and the comparison with what was
shown run before the writer lock, and both are run again under it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Sequence

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.observer_scope import project_tag
from particles.core.provisional import ResolutionKind
from particles.core.status import Status
from particles.corpus.store import CorpusEntryRow
from particles.ingest.artifact_namespace import namespace_display
from particles.ingest.authorities.registry import RecognizeContext
from particles.ingest.subject_resolver import (
    find_existing_qualified,
    recognizes_qualified,
    resolve_qualified_subject,
)
from particles.operations.subject_relink import (
    RecoveredName,
    RelinkItem,
    RelinkPlan,
    plan_gated_relink,
    relink_subjects,
)

from .cards import (
    CardKind,
    CurationCard,
    SuggestedSubject,
    class_word,
    gestures_with_suggestion,
)

#: The card kinds whose beliefs have no subject, so may carry a suggestion.
_SUBJECTLESS_KINDS = frozenset({CardKind.NO_SUBJECT, CardKind.SUBJECTLESS_SOURCE})

#: What a write is compared on: name, gate class, the project's key.
Shown = tuple[str, str, str]


class SuggestionMoved(ValueError):
    """The belief's suggestion is not the one the curator was shown (HTTP 409).

    ``current`` is what the store would link now: empty when no tier recovers
    a name any more, or the belief has a subject or is no longer ACTIVE.
    """

    def __init__(self, message: str, current: list[SuggestedSubject]) -> None:
        super().__init__(message)
        self.current = current


class SubjectAcceptResult(BaseModel):
    """What an ``accept-subject`` write did.

    ``event_id`` names the recorded per-belief ``SUBJECTS_RELINKED`` event,
    which Undo takes. ``subject_ids`` are the links written, in order, and
    ``subjects`` the suggestions accepted, each with the Subject it resolved
    to.
    """

    particle_id: str
    event_id: str
    subject_ids: list[str]
    subjects: list[SuggestedSubject]


#: How many of a project's local sources a display rule is offered, shortest
#: address first: a file near a project's root says the most about it.
_DISPLAY_URIS = 200


async def _project_uris(session: AsyncSession, namespace_key: str) -> list[str]:
    """Addresses of local-file sources the store holds for one project. Read-only.

    Offered to the Surface's display rule (:func:`namespace_display`), which
    may read the project's name from them; nothing here interprets one.
    """
    tag = json.dumps(project_tag(namespace_key))
    rows = await session.execute(
        select(CorpusEntryRow.uri_r)
        .where(
            CorpusEntryRow.uri_r.like("file://%"),
            CorpusEntryRow.tags_json.contains(tag, autoescape=True),
        )
        .order_by(func.length(CorpusEntryRow.uri_r), CorpusEntryRow.uri_r)
        .limit(_DISPLAY_URIS)
    )
    return [uri for (uri,) in rows if uri]


async def _pairs_for_item(
    session: AsyncSession, item: RelinkItem, displays: dict[str, str] | None = None
) -> list[tuple[RecoveredName, SuggestedSubject]]:
    """Each recovered name an authority recognizes, with what a surface shows for it.

    ``displays`` keeps each project's display form for the length of one
    build, which asks for the same few keys once per belief.
    """
    displays = {} if displays is None else displays
    if item.namespace_key not in displays:
        displays[item.namespace_key] = namespace_display(
            item.namespace_key, await _project_uris(session, item.namespace_key)
        )
    project = displays[item.namespace_key]
    out: list[tuple[RecoveredName, SuggestedSubject]] = []
    for recovered in item.names:
        context = RecognizeContext(
            token_class=recovered.token_class, namespace_key=item.namespace_key
        )
        if not recognizes_qualified(recovered.name, context):
            # No Subject would come of it, so it is not a suggestion.
            continue
        existing = await find_existing_qualified(session, recovered.name, context)
        suggestion = SuggestedSubject(
            name=recovered.name,
            token_class=recovered.token_class,
            class_label=class_word(recovered.token_class),
            project=project,
            namespace_key=item.namespace_key,
            subject_id=existing.id if existing is not None else None,
        )
        out.append((recovered, suggestion))
    return out


async def suggestions_from_plan(
    session: AsyncSession, plan: RelinkPlan, *, only: Collection[str] | None = None
) -> dict[str, list[SuggestedSubject]]:
    """What the plan would link each belief to, by particle id. Read-only.

    ``only`` narrows the result to those beliefs. The existing-Subject lookup
    matches the project-scoped external reference and writes nothing: a name
    with no Subject yet is reported with ``subject_id`` ``None``.
    """
    out: dict[str, list[SuggestedSubject]] = {}
    displays: dict[str, str] = {}
    for item in plan.items:
        if only is not None and item.particle_id not in only:
            continue
        pairs = await _pairs_for_item(session, item, displays)
        if pairs:
            out[item.particle_id] = [suggestion for _, suggestion in pairs]
    return out


_OLD_HEAD = re.compile(r"^\d+ belief\(s\) with no subject from ")
_OLD_NOTE = re.compile(r"; \d+ (?:has|have) a suggested one$")
_NEW_HEAD = re.compile(r"^\d+ suggestions? to confirm(?:; \d+ others? with no subject)?, from ")


def source_diagnostic(card: CurationCard) -> str:
    """A source card's diagnostic for the members it names now (pure).

    With a suggested member: "12 suggestions to confirm; 55 others with no
    subject, from <source>". With none it reads as it did before. The
    source is read back from the diagnostic the card carries, in either form
    or the form an earlier build stored, so a card pruned at serve time counts
    the beliefs it still names.
    """
    source = _NEW_HEAD.sub("", _OLD_HEAD.sub("", _OLD_NOTE.sub("", card.diagnostic)))
    suggested = len(card.suggested_ids())
    if not suggested:
        return f"{len(card.particle_ids)} belief(s) with no subject from {source}"
    others = len(card.particle_ids) - suggested
    head = f"{suggested} suggestion{'' if suggested == 1 else 's'} to confirm"
    if others:
        head += f"; {others} other{'' if others == 1 else 's'} with no subject"
    return f"{head}, from {source}"


async def suggested_among(session: AsyncSession, particle_ids: Collection[str]) -> set[str]:
    """Which of these beliefs the store has a suggestion for now. Read-only.

    Plans those beliefs alone, as the accept does, so the answer
    costs one narrowed read and never the collection.
    """
    if not particle_ids:
        return set()
    plan = await plan_gated_relink(session, particle_ids=list(particle_ids))
    return set(await suggestions_from_plan(session, plan, only=set(particle_ids)))


async def orphan_suggestions(
    session: AsyncSession, particle_ids: Collection[str]
) -> dict[str, list[SuggestedSubject]]:
    """What the relink would link each of these subjectless beliefs to. Read-only.

    Runs the plan once over ``subject_gate.relink_tiers``; a belief with no
    suggestion is absent from the result.
    """
    if not particle_ids:
        return {}
    plan = await plan_gated_relink(session)
    return await suggestions_from_plan(session, plan, only=set(particle_ids))


def apply_suggestions(
    cards: list[CurationCard], suggestions: dict[str, list[SuggestedSubject]]
) -> list[CurationCard]:
    """Record on each subjectless card the suggestions of the beliefs it names (pure).

    A lone ``no_subject`` card whose belief has a suggestion offers
    ``accept-subject`` first; a source card's diagnostic counts the beliefs
    that have one. Edits the cards it is given and returns the
    list.
    """
    if not suggestions:
        return cards
    for card in cards:
        if card.kind not in _SUBJECTLESS_KINDS:
            continue
        own = {pid: suggestions[pid] for pid in card.particle_ids if pid in suggestions}
        if not own:
            continue
        card.suggested_subjects = own
        if card.kind is CardKind.NO_SUBJECT:
            card.suggested_gestures = gestures_with_suggestion()
        else:
            card.diagnostic = source_diagnostic(card)
    return cards


async def attach_suggestions(
    session: AsyncSession, cards: list[CurationCard]
) -> list[CurationCard]:
    """Record on each subjectless card what the relink would link.

    :func:`orphan_suggestions` over the cards' beliefs, then
    :func:`apply_suggestions`. Edits the cards it is given and returns the list.
    """
    orphan_ids = {pid for c in cards if c.kind in _SUBJECTLESS_KINDS for pid in c.particle_ids}
    return apply_suggestions(cards, await orphan_suggestions(session, orphan_ids))


_Pairs = list[tuple[RecoveredName, SuggestedSubject]]


def _shown_set(pairs: Iterable[tuple[RecoveredName, SuggestedSubject]]) -> frozenset[Shown]:
    return frozenset(suggestion.shown for _, suggestion in pairs)


async def _linked_or_retired(session: AsyncSession, particle_id: str) -> bool:
    """True when the belief exists and has a subject or is no longer ACTIVE."""
    from particles.store.particle_store import get_particles_by_ids

    particle = (await get_particles_by_ids(session, [particle_id])).get(particle_id)
    if particle is None:
        return False
    return bool(particle.subject_ids) or particle.status is not Status.ACTIVE


async def _plan_one(session: AsyncSession, particle_id: str) -> RelinkItem | None:
    plan = await plan_gated_relink(session, particle_ids=[particle_id])
    return next((item for item in plan.items if item.particle_id == particle_id), None)


async def accept_suggested_subject(
    session: AsyncSession,
    *,
    store: str,
    particle_id: str,
    shown: Sequence[Shown] | None = None,
    actor: str,
    commit_under_lock: bool = False,
) -> SubjectAcceptResult:
    """Link one subjectless belief to the subjects its suggestion names.

    Plans that one belief from the store, resolves each recovered name through
    the artifact authority, and attaches the Subjects in place with the write
    ``assign-subject`` makes, recording the per-belief ``SUBJECTS_RELINKED``
    event with the accepted names. The belief keeps its id, confidence,
    provenance and utility evidence.

    ``shown`` is what the curator saw, as ``(name, gate class, project key)``
    triples. When it is given and differs, as a set, from what the plan now
    recovers, nothing is written and :class:`SuggestionMoved` carries the
    current suggestion. Whether the Subject exists yet is not compared. With
    ``shown`` ``None`` (the CLI, which plans and writes in one call) the plan
    is linked as it stands.

    ``commit_under_lock`` is assign-subject's: the write commits inside
    ``store``'s writer lock, and the guards and the plan are read again under
    it. Without it the caller owns the transaction.

    Raises:
        SuggestionMoved: ``shown`` no longer matches the plan.
        ValueError: The belief is missing, not ACTIVE, already linked, or has
            no suggestion; or no recovered name resolves.
    """
    # Deferred: agent_write pulls the ingest reconciliation stack, which the
    # collection half that imports this module never needs.
    from particles.operations.agent_write import _apply_phase, _load_assign_target

    identity = get_config().mcp.write.asserter_identity
    wanted = frozenset(shown) if shown is not None else None

    async def gather(expect: frozenset[Shown] | None) -> tuple[RelinkItem, _Pairs]:
        try:
            await _load_assign_target(session, particle_id, identity)
        except ValueError as exc:
            if expect is None or not await _linked_or_retired(session, particle_id):
                # A missing belief, or one no operator may edit: the guard's own refusal.
                raise
            # The belief was linked or retired since the suggestion was read.
            raise SuggestionMoved(str(exc), []) from exc
        item = await _plan_one(session, particle_id)
        pairs = await _pairs_for_item(session, item) if item is not None else []
        if expect is not None and _shown_set(pairs) != expect:
            raise SuggestionMoved(
                "The suggested subject for this belief changed since it was read.",
                [suggestion for _, suggestion in pairs],
            )
        if item is None or not pairs:
            raise ValueError(
                f"Particle {particle_id!r} has no suggested subject; "
                "use assign-subject to choose one."
            )
        return item, pairs

    item, pairs = await gather(wanted)
    async with _apply_phase(session, store, commit_under_lock):
        if commit_under_lock:
            # The guards and the plan again, under the lock: another writer may
            # have linked or retired the belief since they were read.
            item, pairs = await gather(_shown_set(pairs))
        subject_ids: list[str] = []
        accepted: list[SuggestedSubject] = []
        for recovered, suggestion in pairs:
            context = RecognizeContext(
                token_class=recovered.token_class, namespace_key=item.namespace_key
            )
            subject = await resolve_qualified_subject(
                session, recovered.name, context, asserted_by=actor, kind=ResolutionKind.OPERATOR
            )
            if subject is None:  # pragma: no cover - recognized in the gather
                raise ValueError(f"Suggested subject {recovered.name!r} does not resolve.")
            subject_ids.append(subject.id)
            accepted.append(suggestion.model_copy(update={"subject_id": subject.id}))
        recovered_names = [recovered for recovered, _ in pairs]
        relinked = await relink_subjects(
            session,
            particle_id,
            subject_ids,
            actor=actor,
            names=[r.name for r in recovered_names],
            suggested=recovered_names,
        )
    assert relinked.event_id is not None
    return SubjectAcceptResult(
        particle_id=particle_id,
        event_id=relinked.event_id,
        subject_ids=relinked.subjects,
        subjects=accepted,
    )
