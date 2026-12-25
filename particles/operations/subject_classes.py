# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""Subject classes from the Wikidata class cache: the read, the fill, the coverage.

The class of a Wikidata-linked subject is its item's instance-of, read at
read time from ``wikidata_class_cache`` and never written to the subject. This
module is the Engine half around ``core/subject_class.py``:

- :func:`read_subject_classes` returns each subject's stored class, its
  Wikidata class and the effective class, the one read every display reader
  calls (§2, §6);
- :func:`fill_subject_classes` fetches the cache rows that are missing or
  expired and the labels of class items, under a per-run cap (§5); the
  consolidation pass and ``particles subjects fill-classes`` call it;
- :func:`class_coverage` is the before-and-after read of §8.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.core.schema import ExternalRef, Subject
from particles.core.subject_class import (
    WIKIDATA_NAMESPACE,
    CacheState,
    ClassCacheEntry,
    ClassReason,
    SubjectClassReading,
    adopted_qids,
    normalise_qid,
    plan_fetch,
    qid_of_class,
    read_class,
)
from particles.ingest.authorities import wikidata as authority
from particles.store.subject_store import get_subject_classes_and_links, list_linked_subjects
from particles.store.wikidata_cache import get_labels, set_label
from particles.store.wikidata_class_cache import (
    get_class_entries,
    put_class_entry,
    touch_class_entry,
)

#: The key of the fill's block in a ``CONSOLIDATION_RUN`` payload.
SUBJECT_CLASSES_PAYLOAD_KEY = "subject_classes"


def _settings() -> tuple[float, float, int]:
    cfg = get_config().subjects
    return (
        cfg.wikidata_link_suppress_threshold,
        cfg.wikidata_class_ttl_days,
        cfg.wikidata_class_max_items_per_run,
    )


async def read_subject_classes(
    session: AsyncSession, subjects: Iterable[Subject], *, now: datetime | None = None
) -> dict[str, SubjectClassReading]:
    """Each subject's class reading, keyed by subject id.

    One cache lookup for all the subjects' adopted items; no network call.
    """
    floor, ttl_days, _ = _settings()
    subjects = list(subjects)
    qids: set[str] = set()
    for subject in subjects:
        qids |= adopted_qids(subject.external_ids, floor)
    cache = await get_class_entries(session, qids) if qids else {}
    moment = now or datetime.now(UTC)
    return {
        subject.id: read_class(
            subject.subject_class,
            subject.external_ids,
            cache,
            floor=floor,
            ttl_days=ttl_days,
            now=moment,
        )
        for subject in subjects
    }


async def effective_classes(
    session: AsyncSession, subjects: Iterable[Subject]
) -> dict[str, str | None]:
    """Each subject's effective class: the stored one, otherwise the Wikidata one."""
    readings = await read_subject_classes(session, subjects)
    return {sid: reading.effective for sid, reading in readings.items()}


async def with_effective_class(session: AsyncSession, subjects: list[Subject]) -> list[Subject]:
    """Copies of ``subjects`` whose ``subject_class`` is the effective class.

    For a display reader that takes ``Subject`` models (an exporter, a
    renderer). Never for a path that writes or exports the stored
    column: interchange, SHACL, merge and the folds read the stored class.
    """
    classes = await effective_classes(session, subjects)
    return [
        subject
        if classes.get(subject.id) == subject.subject_class
        else subject.model_copy(update={"subject_class": classes.get(subject.id)})
        for subject in subjects
    ]


async def effective_classes_by_id(
    session: AsyncSession, subject_ids: Iterable[str]
) -> dict[str, str | None]:
    """The effective class by subject id; an unknown id is absent."""
    rows = await get_subject_classes_and_links(session, set(subject_ids))
    classed = await effective_class_rows(session, list(rows.values()))
    return dict(zip(rows, classed, strict=True))


async def effective_class_rows(
    session: AsyncSession, rows: Sequence[tuple[str | None, Sequence[ExternalRef]]]
) -> list[str | None]:
    """The effective class of each ``(stored class, links)`` row, in order."""
    floor, ttl_days, _ = _settings()
    qids: set[str] = set()
    for _cls, refs in rows:
        qids |= adopted_qids(refs, floor)
    cache = await get_class_entries(session, qids) if qids else {}
    moment = datetime.now(UTC)
    return [
        read_class(cls, refs, cache, floor=floor, ttl_days=ttl_days, now=moment).effective
        for cls, refs in rows
    ]


async def class_display_names(session: AsyncSession, values: Iterable[str]) -> dict[str, str]:
    """A readable form of each class value: ``wd:Q5`` → ``human (wd:Q5)``.

    A ``wd:`` value with a cached label gains it; every other value is
    returned as it is. Read from the label cache only.
    """
    values = set(values)
    qids = {qid for value in values if (qid := qid_of_class(value)) is not None}
    labels = await get_labels(session, qids) if qids else {}
    shown: dict[str, str] = {}
    for value in values:
        qid = qid_of_class(value)
        label = labels.get(qid) if qid is not None else None
        shown[value] = f"{label} ({value})" if label else value
    return shown


class ClassFillRun(BaseModel):
    """What one class fill did; the counts a run record carries."""

    fetched: int = 0
    unchanged: int = 0
    changed: int = 0
    gone: int = 0
    failed: int = 0
    labels_fetched: int = 0
    left: int = 0

    def payload(self) -> dict[str, int]:
        return self.model_dump()


async def fill_subject_classes(
    session: AsyncSession,
    *,
    cap: int | None = None,
    refresh: bool = False,
    now: datetime | None = None,
) -> ClassFillRun:
    """Fetch the missing and expired class rows and the missing class labels.

    Missing class rows go first, then class items with no label, then expired
    rows oldest fetch first, up to ``cap`` items (the configured
    ``subjects.wikidata_class_max_items_per_run`` when ``None``); the rest is
    counted as left for the next run. ``refresh`` refetches every linked item
    and every class label, whatever its age, under the same cap.

    Raises :class:`~particles.egress.EgressRefused` when the no-egress setting
    refuses Wikidata, before any call. A refused or failed batch keeps its old
    rows and records no miss: it is counted as ``failed``.
    """
    floor, ttl_days, configured_cap = _settings()
    budget = configured_cap if cap is None else cap
    moment = now or datetime.now(UTC)
    linked: set[str] = set()
    for _sid, _cls, refs in await list_linked_subjects(session, WIKIDATA_NAMESPACE):
        linked |= adopted_qids(refs, floor)
    cache = await get_class_entries(session, linked) if linked else {}
    class_items = {
        qid
        for entry in cache.values()
        for value in entry.classes
        if (qid := normalise_qid(value)) is not None
    }
    labelled = await get_labels(session, class_items) if class_items else {}
    label_missing = class_items if refresh else class_items - set(labelled)
    planned_cache = {} if refresh else cache
    to_fetch, labels_to_fetch, _expired, left = plan_fetch(
        linked,
        planned_cache,
        label_missing,
        ttl_days=ttl_days,
        now=moment,
        cap=budget,
    )
    run = ClassFillRun(left=left)
    if not to_fetch and not labels_to_fetch:
        return run
    if to_fetch:
        fetched = await authority.fetch_item_classes(to_fetch)
        for qid in to_fetch:
            entry = fetched.get(qid)
            if entry is None:
                run.failed += 1
                continue
            run.fetched += 1
            _record(run, cache.get(qid), entry)
            old = cache.get(qid)
            if (
                old is not None
                and old.state == entry.state
                and old.revision_id is not None
                and old.revision_id == entry.revision_id
            ):
                await touch_class_entry(session, qid, entry.fetched_at)
            else:
                await put_class_entry(session, entry)
            cache[qid] = entry
    # A class item this run's fetch named for the first time is labelled in
    # the same run, from what the cap has left.
    spare = budget - len(to_fetch) - len(labels_to_fetch)
    if spare > 0 and not refresh:
        fresh = {
            qid
            for entry in cache.values()
            for value in entry.classes
            if (qid := normalise_qid(value)) is not None
        } - class_items
        known = await get_labels(session, fresh) if fresh else {}
        extra = sorted(fresh - set(known))
        labels_to_fetch = labels_to_fetch + extra[:spare]
        run.left += max(len(extra) - spare, 0)
    if labels_to_fetch:
        labels = await authority.fetch_item_labels(labels_to_fetch)
        for qid, label in labels.items():
            await set_label(session, qid, label)
        run.labels_fetched = len(labels)
    return run


def _record(run: ClassFillRun, old: ClassCacheEntry | None, new: ClassCacheEntry) -> None:
    if new.state == CacheState.GONE:
        run.gone += 1
    elif old is None:
        return
    elif old.revision_id is not None and old.revision_id == new.revision_id:
        run.unchanged += 1
    elif (old.classes[:1] if old.state == CacheState.OK else ()) != new.classes[:1]:
        run.changed += 1
    else:
        run.unchanged += 1


def render_class_fill_line(run: ClassFillRun) -> str:
    """One line for a run report: what the class fill fetched and what is left."""
    parts = [f"subject classes: fetched {run.fetched}"]
    for name in ("changed", "gone", "failed"):
        value = getattr(run, name)
        if value:
            parts.append(f"{value} {name}")
    if run.labels_fetched:
        parts.append(f"{run.labels_fetched} class labels")
    if run.left:
        parts.append(f"{run.left} left for the next run")
    return ", ".join(parts)


class ClassCoverage(BaseModel):
    """The class coverage of Wikidata-linked subjects with an ACTIVE claim.

    ``wikidata_classed`` counts subjects with a Wikidata class, whatever their
    stored class; ``internal`` counts those whose Wikidata class is a
    Wikimedia-internal item (a disambiguation page, a list, a category), which
    are signs of a wrong link and not coverage.
    """

    linked: int = 0
    effective_classed: int = 0
    stored_classed: int = 0
    wikidata_classed: int = 0
    unclassed_by_reason: dict[str, int] = {}
    served_expired: int = 0
    internal: int = 0
    gone_links: int = 0
    by_class: dict[str, int] = {}


#: Wikimedia-internal classes: an item that is one of these is a page about
#: pages, never the thing a claim names.
WIKIMEDIA_INTERNAL_CLASSES = frozenset(
    {
        "Q4167410",  # Wikimedia disambiguation page
        "Q13406463",  # Wikimedia list article
        "Q4167836",  # Wikimedia category
        "Q11266439",  # Wikimedia template
        "Q22808320",  # Wikimedia human name disambiguation page
        "Q15407973",  # Wikimedia project page
        "Q17633526",  # Wikinews article
    }
)


async def class_coverage(session: AsyncSession, *, now: datetime | None = None) -> ClassCoverage:
    """How many Wikidata-linked subjects with an ACTIVE claim have a class, and why not."""
    floor, ttl_days, _ = _settings()
    rows = await list_linked_subjects(session, WIKIDATA_NAMESPACE, active_claims_only=True)
    qids: set[str] = set()
    for _sid, _cls, refs in rows:
        qids |= adopted_qids(refs, floor)
    cache = await get_class_entries(session, qids) if qids else {}
    moment = now or datetime.now(UTC)
    coverage = ClassCoverage(linked=len(rows))
    reasons: Counter[str] = Counter()
    by_class: Counter[str] = Counter()
    for _sid, stored, refs in rows:
        reading = read_class(stored, refs, cache, floor=floor, ttl_days=ttl_days, now=moment)
        if reading.stored:
            coverage.stored_classed += 1
        if reading.wikidata_reason == ClassReason.GONE:
            coverage.gone_links += 1
        if reading.wikidata:
            if qid_of_class(reading.wikidata) in WIKIMEDIA_INTERNAL_CLASSES:
                coverage.internal += 1
            else:
                coverage.wikidata_classed += 1
                by_class[reading.wikidata] += 1
            if reading.expired:
                coverage.served_expired += 1
        elif reading.wikidata_reason is not None:
            reasons[reading.wikidata_reason.value] += 1
        effective = reading.effective
        if effective and not (
            reading.origin == "wikidata" and qid_of_class(effective) in WIKIMEDIA_INTERNAL_CLASSES
        ):
            coverage.effective_classed += 1
    coverage.unclassed_by_reason = dict(sorted(reasons.items()))
    coverage.by_class = dict(by_class.most_common())
    return coverage
