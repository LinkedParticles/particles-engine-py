# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Same-subject update supersession — candidacy and the rung 2.5 inputs.

Two things the §6.6 ladder cannot do on its own:

* **Find the pair.** Extraction's own candidate search is per corpus entry and
  gated at ``extraction.similarity_threshold`` (0.80), so "the user lives in
  Denver" from today's session never meets "the user lives in Boston" from last
  week's: they are in different entries, and they score ~0.70 anyway. This
  module adds a second search, keyed on the claim's *about-subject*, across all
  entries, at a subject-scoped floor (:class:`SubjectIndex`,
  :func:`about_subject_name`).
* **Order the pair.** When the probe confirms the contradiction and trust
  cannot tell the sides apart, rung 2.5 prefers the strictly newer claim.
  :func:`update_order` decides whether the pair qualifies and in which
  direction; :func:`particles.core.conflict_resolution.resolve_conflict` applies
  it.

The about-subject is the entity a claim is *about*: the triple's
subject when the claim has one, else its sole subject. A particle's
``subject_ids`` also carry the entities it merely mentions ("moved from Boston
to Denver" names both cities), which must never become keys.

One subject is added to that key: the speaker's, for a claim that opens on a
speaker reference and carries the persona Subject (
:class:`SpeakerKey`). The extractor often leaves the speaker out of a
first-person claim's subjects, so "The user is not going back to Delhi" keyed
on Delhi alone and never met the speaker's earlier claims about Delhi.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import numpy as np

from particles.config import SubjectsConfig
from particles.core.generics import is_generic_claim
from particles.core.observer_scope import project_keys
from particles.core.open_enum import is_unrecognised
from particles.core.reanchor import is_reanchor_restatement
from particles.core.schema import (
    CorpusEntry,
    Particle,
    ProvenanceRefType,
    is_truth_apt,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.stance import stance_holder
from particles.corpus.harvest_marks import is_harness_uri, is_owner_harvest
from particles.corpus.rule_sources import is_rule_source
from particles.embeddings import cosine_similarity
from particles.extraction.components import component_digest
from particles.extraction.general import CandidateParticle
from particles.extraction.journal import SOURCE_TYPE as JOURNAL_SOURCE_TYPE
from particles.extraction.polarity import is_non_asserted
from particles.extraction.scope import is_excluded_document_meta

Embedding = np.ndarray[Any, np.dtype[np.float32]]

#: The asserter-identity prefix of the agent write surface. A claim an
#: agent asserted is never retired by, nor retires, an extracted claim on the
#: strength of a timestamp (condition 4).
MCP_ASSERTER_PREFIX = "mcp:"


@dataclass(frozen=True)
class SpeakerKey:
    """The persona Subject a speaker-anchored claim is also keyed on.

    Built once per pass by the caller that builds the index
    (:func:`~particles.ingest.subject_resolver.load_speaker_key`) and passed in,
    so :func:`particle_subject_ids` stays a pure function of its arguments.
    """

    #: The persona Subject's id.
    subject_id: str
    #: Casefolded speaker references a claim may open on, longest first
    #: (:func:`speaker_forms`).
    forms: tuple[str, ...]
    #: Casefolded names that fold onto the persona in a persona source
    #: (:func:`persona_names`).
    names: frozenset[str]


def speaker_forms(cfg: SubjectsConfig) -> tuple[str, ...]:
    """The speaker references a first-person claim may open on.

    ``persona_canonical_name`` plus each ``persona_openers`` form that is also a
    persona alias, casefolded, longest first so "jeff gage" is tried before
    "jeff". An opener that is not an alias is ignored: the name §1 appends must
    fold onto the persona, or it would mint a Subject of its own. Empty when
    ``persona_openers`` is empty, which turns the rule off.
    """
    if not cfg.persona_openers:
        return ()
    aliases = {a.strip().casefold() for a in cfg.persona_aliases}
    forms = {cfg.persona_canonical_name.strip().casefold()}
    forms |= {o.strip().casefold() for o in cfg.persona_openers if o.strip().casefold() in aliases}
    return tuple(sorted((f for f in forms if f), key=lambda f: (-len(f), f)))


def persona_names(cfg: SubjectsConfig) -> frozenset[str]:
    """Casefolded names the persona fold maps onto the persona Subject."""
    return frozenset(
        {cfg.persona_canonical_name.strip().casefold()}
        | {a.strip().casefold() for a in cfg.persona_aliases}
    )


def speaker_openers_digest(forms: Collection[str]) -> str:
    """A digest of the speaker references in force, for run records.

    The key is derived at read time, so an edit to ``persona_openers`` rekeys
    every stored claim without writing anything. The sweep and the
    consolidation record carry this digest beside their pair counts, so a change
    in pairs can be traced to an opener edit.
    """
    return component_digest(*sorted(forms))


#: The component record name of the attach.
SPEAKER_COMPONENT = "attach.speaker"

#: Source types the attach never runs on. The journal extractor withholds the
#: author on purpose, behind the gate; attaching the
#: persona would cross that gate on its own.
SPEAKER_EXCLUDED_SOURCE_TYPES = frozenset({JOURNAL_SOURCE_TYPE})

_POSSESSIVES = ("'s", "\u2019s")


def speaker_opener(content: str, forms: Iterable[str]) -> str | None:
    """The speaker reference ``content`` opens on, spelled as in ``content``, or ``None``.

    ``forms`` are casefolded (:func:`speaker_forms`). A form matches at the
    start of the claim, case-insensitively, when whitespace or a possessive
    ``'s`` follows it: "The user's flat is in Bandra" opens on "The user",
    while "User accounts are locked" opens on nothing for the form "user", and
    "Sandeep's is near the user's flat" mentions the speaker without opening on
    them.
    """
    text = content.lstrip()
    for form in forms:
        head = text[: len(form)]
        if not form or head.casefold() != form:
            continue
        rest = text[len(form) :]
        if rest[:1].isspace() or (rest[:2] in _POSSESSIVES and not rest[2:3].isalnum()):
            return head
    return None


def attach_speaker(
    candidate: CandidateParticle, forms: Iterable[str], names: Collection[str]
) -> str | None:
    """Append the speaker reference a candidate opens on to its subjects.

    Returns the appended name, or ``None`` when the candidate opens on no
    speaker reference or already lists a name in ``names`` (one that folds onto
    the persona). The appended name is the surface form the claim used, so the
    persona fold, its alias record, ``bind_subject_id`` and the §6.6 precompute
    all see the name the extractor would have emitted. The caller decides that
    the source is a persona source and not a journal.
    """
    if any(n.strip().casefold() in names for n in candidate.subjects):
        return None
    spoken = speaker_opener(candidate.content, forms)
    if spoken is None:
        return None
    candidate.subjects.append(spoken)
    return spoken


def candidate_speaker_name(candidate: CandidateParticle, speaker: SpeakerKey | None) -> str | None:
    """The name a speaker-anchored candidate carries for the persona, or ``None``.

    Speaker-anchored: the claim opens on a speaker reference and one of its
    subject names folds onto the persona. The §6.6 precompute resolves the name
    and keys on it only when it resolves to ``speaker.subject_id``, so a
    candidate is keyed on the persona exactly when the stored claim it becomes
    would be (:func:`particle_subject_ids`).
    """
    if speaker is None or speaker_opener(candidate.content, speaker.forms) is None:
        return None
    return next((n for n in candidate.subjects if n.strip().casefold() in speaker.names), None)


def candidate_subject_names(candidate: CandidateParticle) -> list[str]:
    """The subject name a candidate is paired on — the *about*-subject, or none.

    The triple's subject when it names one of the candidate's subjects (the
    same case-insensitive match :func:`particles.extraction.structure.bind_subject_id`
    applies after resolution), else the candidate's sole subject.

    Candidacy spanned **every** subject a candidate named for one release.
    Its own live run withdrew it, and the correction there
    records the measurement: on a kept store the wider key produced 167
    qualifying pairs, spent the whole probe cap on them and demoted 3, because
    a restatement of the *same* value outranks a genuine old→new pair on
    cosine (0.99 against 0.6–0.8) and the probe answers NO to nearly all of
    them. The list shape is kept — it is the plural the callers were rebuilt
    around, and a re-ranked wider key is the open question — but it
    now carries at most one name.
    """
    names = [n.strip() for n in candidate.subjects if n.strip()]
    if candidate.structured_claim is not None:
        wanted = candidate.structured_claim.subject.value.strip().casefold()
        about = next((n for n in names if n.casefold() == wanted), None)
        if about is not None:
            return [about]
    return names if len(names) == 1 else []


def particle_subject_ids(particle: Particle, *, speaker: SpeakerKey | None) -> list[str]:
    """The subject ids a stored particle is paired on.

    Its about-subject, or none; plus the persona Subject when the claim is
    speaker-anchored, i.e. it opens on a speaker reference and carries the
    persona. ``speaker`` is required so every reader of the key
    decides it explicitly: a caller that forgot it would silently read the
    narrower key, and the write path and the sweep would disagree about a pair.
    Pass ``None`` only where the rule is off.
    """
    if particle.structured_claim is not None and particle.structured_claim.subject_id:
        keys = [particle.structured_claim.subject_id]
    else:
        keys = list(particle.subject_ids) if len(particle.subject_ids) == 1 else []
    if (
        speaker is not None
        and speaker.subject_id in particle.subject_ids
        and speaker.subject_id not in keys
        and speaker_opener(particle.content, speaker.forms) is not None
    ):
        keys.append(speaker.subject_id)
    return keys


def is_reconcilable(particle: Particle) -> bool:
    """Whether a stored particle may be a subject-scoped §6.6 candidate at all.

    The same exclusions the same-entry search applies: truth-apt only,
    no stances (a stance only ever pairs with a same-holder
    stance, which the same-entry search handles), and no DOCUMENT_META or
    non-asserted claims.
    """
    return (
        is_truth_apt(particle)
        and stance_holder(particle) is None
        and not is_excluded_document_meta(particle.properties)
        and not is_non_asserted(particle.properties)
    )


def is_extractor_asserted(particle: Particle) -> bool:
    """True for a machine-extracted claim — neither operator- nor agent-asserted.

    Operator beliefs carry ``HUMAN_REVIEW`` calibration (the guard
    reads the same field); agent writes carry ``AGENT_ASSERTED`` calibration and
    an ``mcp:`` asserter identity; an extracted claim has a SOURCE provenance ref.
    """
    source = particle.confidence.calibration_source
    # An unknown calibration is protected like an operator's: the autonomous
    # rung never retires a claim on a calibration it cannot read.
    if source in (CalibrationSource.HUMAN_REVIEW, CalibrationSource.AGENT_ASSERTED):
        return False
    if is_unrecognised(source):
        return False
    if particle.asserted_by.startswith(MCP_ASSERTER_PREFIX):
        return False
    return any(ref.type is ProvenanceRefType.SOURCE for ref in particle.provenance)


@dataclass
class SubjectIndex:
    """ACTIVE, reconcilable particles grouped by about-subject, with embeddings."""

    by_subject: dict[str, list[tuple[Particle, Embedding]]] = field(default_factory=dict)
    #: Particles retired earlier in the same pass — never offered again.
    retired: set[str] = field(default_factory=set)

    @classmethod
    def build(
        cls,
        pairs: Iterable[tuple[Particle, Embedding | None]],
        *,
        speaker: SpeakerKey | None,
        exclude_ids: Iterable[str] = (),
    ) -> SubjectIndex:
        """Index ``pairs`` (typically every ACTIVE particle with an embedding).

        ``speaker`` is the persona key (see :func:`particle_subject_ids`).
        """
        excluded = set(exclude_ids)
        index = cls()
        for particle, emb in pairs:
            if emb is None or particle.id in excluded or not is_reconcilable(particle):
                continue
            for key in particle_subject_ids(particle, speaker=speaker):
                index.by_subject.setdefault(key, []).append((particle, emb))
        return index

    def candidates(
        self,
        subject_ids: Iterable[str],
        embedding: Embedding,
        *,
        floor: float,
        limit: int,
        skip_ids: Iterable[str] = (),
        generic: bool | None = None,
    ) -> list[Particle]:
        """Most similar particles sharing any of ``subject_ids``, best first.

        ``generic`` is whether the claim being matched is a generic claim
        (:func:`~particles.core.generics.is_generic_claim`), or ``None`` to skip
        the check. A particle of the other kind never enters the pool: a
        generic and an instance claim are not an adjudicable pair.
        """
        skip = set(skip_ids) | self.retired
        seen: dict[str, float] = {}
        pool: dict[str, Particle] = {}
        for subject_id in subject_ids:
            for particle, emb in self.by_subject.get(subject_id, []):
                if particle.id in skip or particle.id in seen:
                    continue
                score = cosine_similarity(embedding, emb)
                if score >= floor:
                    if generic is not None and is_generic_claim(particle.content) != generic:
                        skip.add(particle.id)
                        continue
                    seen[particle.id] = score
                    pool[particle.id] = particle
        best = sorted(seen.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        return [pool[pid] for pid, _ in best]


def _snapshot_of(entry: CorpusEntry | None, snapshot_id: str | None) -> Any:
    if entry is None or not snapshot_id:
        return None
    return next((s for s in entry.snapshots if s.snapshot_id == snapshot_id), None)


def _authority(uri: str | None) -> str | None:
    if not uri or is_harness_uri(uri):
        return None
    return urlparse(uri).netloc or None


def _principal_shared(new_entry: CorpusEntry, new_snap: Any, existing_entry: CorpusEntry) -> bool:
    """Whether two distinct entries already keyed as one lineage name one principal.

    Neither a URL's host nor a local path names who wrote an entry: a host can
    carry many authors' pages, so two unattributed pages of one host are held
    for review, never ordered by the dates they state (security review RC18).
    Two entries count as one lineage only when the snapshots record an author
    (the caller has checked the two match), the entries record contributors
    (likewise matched), or both are memory-file harvests by the owner's own harvesters
    (:func:`~particles.corpus.harvest_marks.is_owner_harvest`). That last test
    reads the recorded depositor, which no other intake may claim, and never a
    tag alone: a deposit route accepts tags from its caller (security review
    N6; 2026-10-24-2, P5).
    """
    if is_harness_uri(new_entry.uri_r) or is_harness_uri(existing_entry.uri_r):
        # A harness namespace is a lineage key within its project, never a
        # publisher. Different harnesses do not join just because both have
        # a netloc spelled "session"; project_lineage_refuses applies below.
        return (
            is_harness_uri(new_entry.uri_r)
            and is_harness_uri(existing_entry.uri_r)
            and urlparse(new_entry.uri_r or "").scheme
            == urlparse(existing_entry.uri_r or "").scheme
        )
    if new_snap.author_id or _contributors_key(new_entry):
        return True
    return is_owner_harvest(new_entry) and is_owner_harvest(existing_entry)


def _rests_on_no_principal(entry: CorpusEntry, snap: Any, other: CorpusEntry) -> bool:
    """Whether a lineage the other keys already joined names nobody who wrote it.

    True for a registered harness transcript (whose URI authority is
    a path segment, not a publisher) and for a local entry with no recorded
    author or contributors, which N6 joins only as an owner harvest. A recorded
    author or contributor list is a principal, and keeps the pair as it was.
    """
    if any(is_harness_uri(e.uri_r) for e in (entry, other)):
        return True
    if _authority(entry.uri_r) is not None:
        return False
    return not (snap.author_id or _contributors_key(entry))


def project_lineage_refuses(
    new_entry: CorpusEntry, new_snap: Any, existing_entry: CorpusEntry
) -> bool:
    """Whether the project-key clause splits two entries the other keys joined.

    True when they are different entries, their shared lineage rests on no
    principal (:func:`_rests_on_no_principal`), and their ``project:`` key sets
    do not intersect; an entry with no key intersects nothing. Called by
    :func:`update_order` after the other keys, and by the read-only census
    (``scripts/census_update_lineage.py``), so the two cannot disagree.
    """
    return (
        new_entry.entry_id != existing_entry.entry_id
        and _rests_on_no_principal(new_entry, new_snap, existing_entry)
        and not (project_keys(new_entry.tags) & project_keys(existing_entry.tags))
    )


def _contributors_key(entry: CorpusEntry) -> tuple[tuple[str, str], ...]:
    # Who and in what role — never *when*: the same contributor acting on two
    # dates is one lineage (ContributorRef.at defaults to the act's time).
    return tuple(sorted((c.id, c.role) for c in entry.contributors or []))


def _as_aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def own_assertion_order(new_particle: Particle, existing: Particle) -> int | None:
    """Rung 2.5 input for the assertion pathway.

    ``+1`` when both claims were asserted by the **same agent identity** and
    the new one is strictly later, else ``None``. An agent revising its own
    earlier belief is what ``particle_supersede`` already lets it do
    explicitly (own-beliefs-only); this is the automatic form and
    grants no further reach. Every other pair — against an extracted claim, an
    operator's, or another agent's — returns ``None`` and keeps failing closed.
    Ordered by ``asserted_at``: an assertion has no source content date.
    """
    agent = CalibrationSource.AGENT_ASSERTED
    if new_particle.confidence.calibration_source is not agent:
        return None
    if existing.confidence.calibration_source is not agent:
        return None
    if not new_particle.asserted_by or new_particle.asserted_by != existing.asserted_by:
        return None
    new_at, old_at = _as_aware(new_particle.asserted_at), _as_aware(existing.asserted_at)
    return 1 if new_at > old_at else None


@dataclass(frozen=True)
class SourceInterval:
    """When an observation was said: no earlier than ``begins``, no later than ``ends``.

    The date rung 2.5 compares. A harness session is written over
    a span, so a claim read from one of its snapshots was said somewhere
    between the session's start and that snapshot's capture. Every other
    source is dated by one instant, and its two ends are equal.
    """

    begins: datetime
    ends: datetime


def observation_interval(entry: CorpusEntry | None, snap: Any) -> SourceInterval | None:
    """The interval a claim read from ``snap`` of ``entry`` was said in, or ``None`` if undated.

    A registered harness transcript (:func:`is_harness_uri`) begins at the
    snapshot's ``content_published_at``, the session's start, and ends at its
    ``captured_at``, which is written once when the snapshot is created. A
    start-of-day content date is earlier than the true start, which can only
    widen the interval. A content date later than the capture describes no
    span, so the observation counts as undated. Any other source is the
    instant of its content date.
    """
    if entry is None or snap is None or snap.content_published_at is None:
        return None
    begins = _as_aware(snap.content_published_at)
    if not is_harness_uri(entry.uri_r):
        return SourceInterval(begins, begins)
    ends = _as_aware(snap.captured_at)
    if begins > ends:
        return None
    return SourceInterval(begins, ends)


def source_interval(
    particle: Particle, entries: Mapping[str, CorpusEntry | None]
) -> SourceInterval | None:
    """The interval of ``particle``'s **latest** observation, over its SOURCE refs (pure).

    Each observation lies inside its own interval, so the latest one happened
    no earlier than the latest beginning and no later than the latest end.
    A ref whose entry is not in ``entries``, or whose snapshot
    is undated, is skipped; ``None`` when none is dated.
    """
    found: list[SourceInterval] = []
    for ref in particle.provenance:
        if ref.type is not ProvenanceRefType.SOURCE:
            continue
        entry = entries.get(ref.corpus_entry_id)
        interval = observation_interval(entry, _snapshot_of(entry, ref.snapshot_id))
        if interval is not None:
            found.append(interval)
    if not found:
        return None
    return SourceInterval(max(i.begins for i in found), max(i.ends for i in found))


async def latest_source_interval(
    session: Any,
    particle: Particle,
    cache: dict[str, CorpusEntry | None] | None = None,
) -> SourceInterval | None:
    """:func:`source_interval` of ``particle``, loading each ref's entry (reads the store).

    A claim restated later keeps its original ref and *gains* another, in that
    later session's corpus entry (folds a re-observation into the
    particle it matches rather than minting a copy). Dating such a particle by
    its first ref makes a value that is current again look stale: measured on a
    rot world, where the update sweep retired a reverted value because its
    first observation predated the value it had replaced. Every
    ref is consulted, each in its own entry.
    """
    from particles.corpus.store import get_entry

    store = cache if cache is not None else {}
    for ref in particle.provenance:
        if ref.type is ProvenanceRefType.SOURCE and ref.corpus_entry_id not in store:
            store[ref.corpus_entry_id] = await get_entry(session, ref.corpus_entry_id)
    return source_interval(particle, store)


async def latest_source_date(
    session: Any,
    particle: Particle,
    cache: dict[str, CorpusEntry | None] | None = None,
) -> datetime | None:
    """The date of ``particle``'s **latest** observation, across every SOURCE ref.

    A claim restated later keeps its original ref and *gains* another, in that
    later session's corpus entry (folds a re-observation into the
    particle it matches rather than minting a copy). Dating such a particle by
    its first ref makes a value that is current again look stale: measured on a
    rot world, where the sweep retired a reverted value because its
    first observation predated the value it had replaced. Every ref is
    consulted, each in its own entry, and the newest wins.

    The re-anchor pass reads this content date. Rung 2.5 orders a pair by
    :func:`latest_source_interval`, which also knows how long a session ran.
    """
    from particles.corpus.store import get_entry

    store = cache if cache is not None else {}
    dates: list[datetime] = []
    for ref in particle.provenance:
        if ref.type is not ProvenanceRefType.SOURCE:
            continue
        if ref.corpus_entry_id not in store:
            store[ref.corpus_entry_id] = await get_entry(session, ref.corpus_entry_id)
        entry = store[ref.corpus_entry_id]
        if entry is None:
            continue
        snap = next((s for s in entry.snapshots if s.snapshot_id == ref.snapshot_id), None)
        if snap is not None and snap.content_published_at is not None:
            dates.append(_as_aware(snap.content_published_at))
    return max(dates) if dates else None


def update_order(
    new_particle: Particle,
    new_entry: CorpusEntry | None,
    new_snapshot_id: str | None,
    existing: Particle,
    existing_entry: CorpusEntry | None,
    existing_snapshot_id: str | None,
    *,
    require_attribution: bool = False,
    new_interval: SourceInterval | None = None,
    existing_interval: SourceInterval | None = None,
) -> int | None:
    """The rung 2.5 input for one confirmed pair: ``+1``, ``-1``, or ``None``.

    ``+1`` when ``new`` is the strictly newer claim, ``-1`` when ``existing`` is,
    and ``None`` whenever the pair does not qualify:

    * either side is operator- or agent-asserted (:func:`is_extractor_asserted`);
    * either side is a restatement the re-anchor pass wrote, which is dated
      history and never an old or a new value (guard 1);
    * the sides are distinguishable to trust — a different URL authority (the
      rule key), source type, snapshot author (the §6.4 AUTHOR tier),
      or contributor attribution. Only the entry itself may differ; a
      CORPUS_ENTRY-tier trust statement that separates two entries is rung 2's
      to act on, which runs first;
    * either side is a rule file (``rule-file``) and the two sides are
      different entries. Every rule file is a ``file://`` Markdown document, so
      the keys above cannot tell the owner's ``CLAUDE.md`` from a cloned
      repository's ``AGENTS.md``, whose authors are not the owner's lineage
      (security review D13). A rule file updates only its own earlier
      snapshots; a later claim from any other entry is held for review;
    * the sides are two different entries that record no author or contributor
      and are not both owner memory-file harvests (a harvester's depositor id
      and a memory-file tag). A local path names no principal, so a cloned vault
      or repository's notes would otherwise be one lineage with the owner's
      memory files, and a self-dated third-party file could retire the owner's
      claim (security review N6). Nor does a host: two pages of one site can be
      two people's, and the date is the page's own statement (RC18). A
      tag alone never counts, since deposit routes take tags from their caller;
    * the sides are two different entries whose shared lineage rests on no
      principal (a harness transcript, or two owner harvests joined only as
      such) and their ``project:`` key sets do not intersect. An entry with no
      key is then one lineage with no other entry. It reads the entries' own
      tags, so it holds on a store that was never rescoped;
    * either side is undated, or neither side's interval begins strictly
      after the other's ends (:class:`SourceInterval`). Two
      instants are apart when they differ, so every source but a harness
      session is ordered as it always was. Two sessions are in order only when
      the newer one began after the snapshot holding the older claim was
      captured: sessions that overlap in time cannot be ordered by their
      starts, and a wrong order retires the current value.
      ``new_interval`` / ``existing_interval`` override the snapshot's own
      interval, which is how a caller supplies the **latest** observation of a
      re-stated claim (:func:`latest_source_interval`) rather than its first;
    * ``require_attribution`` (the ``multi`` regime) and the
      lineage is anonymous — no snapshot author, no contributors, and not two
      owner harvests. In a shared store two unattributed claims cannot be
      assumed to share a principal, so the rung fails closed rather than
      letting one contributor's date retire another's belief. Two owner
      harvests (:func:`~particles.corpus.harvest_marks.is_owner_harvest`) are
      attributed: the reserved harvester depositor names the operator as
      their principal, read here and never stamped. Every other
      clause above still applies to them, the project key among them.

    Rung 2.5 therefore retires a claim only for a newer claim of the same
    principal: the snapshot author or contributor set, else the harvest
    principal, else (``single`` only) the store's one principal.
    """
    if not (is_extractor_asserted(new_particle) and is_extractor_asserted(existing)):
        return None
    if is_reanchor_restatement(new_particle) or is_reanchor_restatement(existing):
        return None
    if new_entry is None or existing_entry is None:
        return None
    new_snap = _snapshot_of(new_entry, new_snapshot_id)
    old_snap = _snapshot_of(existing_entry, existing_snapshot_id)
    if new_snap is None or old_snap is None:
        return None
    same_lineage = (
        _authority(new_entry.uri_r) == _authority(existing_entry.uri_r)
        and new_entry.source_type == existing_entry.source_type
        and new_snap.author_id == old_snap.author_id
        and _contributors_key(new_entry) == _contributors_key(existing_entry)
    )
    if not same_lineage:
        return None
    if new_entry.entry_id != existing_entry.entry_id and (
        is_rule_source(new_entry) or is_rule_source(existing_entry)
    ):
        return None
    if new_entry.entry_id != existing_entry.entry_id and not _principal_shared(
        new_entry, new_snap, existing_entry
    ):
        return None
    if project_lineage_refuses(new_entry, new_snap, existing_entry):
        return None
    if require_attribution and not (
        new_snap.author_id
        or _contributors_key(new_entry)
        or (is_owner_harvest(new_entry) and is_owner_harvest(existing_entry))
    ):
        return None
    new_at = new_interval or observation_interval(new_entry, new_snap)
    old_at = existing_interval or observation_interval(existing_entry, old_snap)
    if new_at is None or old_at is None:
        return None
    if new_at.begins > old_at.ends:
        return 1
    if old_at.begins > new_at.ends:
        return -1
    return None
