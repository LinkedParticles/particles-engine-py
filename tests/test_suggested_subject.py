# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""A recovered subject name is a suggestion on the claim's own card.

The queue builds no batch card: a subjectless belief a relink tier recovers a
name for sits on its source card, or its own, with that name as a suggestion.
``accept-subject`` links what the curator was shown or refuses, and Undo takes
its event.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from sqlalchemy import func, select

from particles.config import get_config
from particles.core.schema import (
    Confidence,
    Mutability,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.status import Status
from particles.corpus.deposit import deposit_text_versioned
from particles.ingest.artifact_namespace import (
    namespace_display,
    register_artifact_namespace,
    register_namespace_display,
)
from particles.ingest.authorities.registry import RecognizeContext
from particles.ingest.subject_resolver import resolve_qualified_subject
from particles.operations.curation import (
    CardKind,
    CurationCard,
    apply_gesture,
    build_curation_queue,
    get_curation_card,
)
from particles.operations.curation.cards import (
    ACCEPT_SUBJECT,
    SuggestedSubject,
    describe_gesture,
    gestures_for,
    suggested_line,
)
from particles.operations.curation.collect import collect_cards
from particles.operations.curation.session import _without_members
from particles.operations.curation.snapshot import BLOB_FORMAT
from particles.operations.curation.suggested import (
    SuggestionMoved,
    accept_suggested_subject,
    source_diagnostic,
)
from particles.operations.subject_change import undo_subject_change
from particles.operations.subject_relink import build_report, plan_gated_relink
from particles.store.curation_snapshot_store import CollectionScope, write_snapshot
from particles.store.event_store import OperatorEventType, get_event, list_events
from particles.store.particle_store import get_particle, insert_particle
from particles.store.subject_store import SubjectRow, get_subject

BASE = datetime(2026, 10, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _defaults() -> Iterator[None]:
    register_artifact_namespace(None)
    register_namespace_display(None)
    get_config().mcp.write.asserter_identity = "mcp:test-agent"
    yield
    register_artifact_namespace(None)
    register_namespace_display(None)


async def _entry(session: Any, name: str, *, project: str | None = "k1") -> str:
    tags = ["claude-code"] + ([f"project:{project}"] if project else [])
    entry_id, _snap, _same = await deposit_text_versioned(
        session,
        text=f"transcript {name}",
        uri_r=f"claude-code://session/{name}",
        source_type="CONVERSATION",
        mutability=Mutability.APPEND_ONLY,
        tags=tags,
    )
    return entry_id


async def _orphan(session: Any, entry_id: str, content: str, minute: int = 0) -> Particle:
    p = Particle(
        content=content,
        confidence=Confidence(value=0.7, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        provenance=[
            ProvenanceRef(type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id=None)
        ],
        asserted_by="general-extractor",
        asserted_at=BASE + timedelta(minutes=minute),
        subject_ids=[],
    )
    await insert_particle(session, p)
    await session.flush()
    return p


async def _subject_count(session: Any) -> int:
    return int((await session.execute(select(func.count()).select_from(SubjectRow))).scalar_one())


def _shown(card: CurationCard, pid: str) -> list[tuple[str, str, str]]:
    return [s.shown for s in card.suggested_subjects[pid]]


class TestCollection:
    @pytest.mark.asyncio
    async def test_no_batch_card_is_built_and_the_orphans_group_by_source(
        self, db_session: Any
    ) -> None:
        entry = await _entry(db_session, "one")
        a = await _orphan(db_session, entry, "`codec.py` is the core of the format.", 0)
        b = await _orphan(db_session, entry, "`record_event` writes one operator event.", 1)
        plain = await _orphan(db_session, entry, "Memory is cross-session by definition.", 2)

        cards = await collect_cards(db_session, semantic=False)
        assert not [c for c in cards if c.kind is CardKind.GATED_SUBJECTS]
        [source] = [c for c in cards if c.kind is CardKind.SUBJECTLESS_SOURCE]
        assert source.particle_ids == [a.id, b.id, plain.id]
        assert set(source.suggested_subjects) == {a.id, b.id}
        [first] = source.suggested_subjects[a.id]
        assert (first.name, first.token_class, first.class_label) == (
            "codec.py",
            "filename",
            "file",
        )
        assert first.project == "k1" and first.subject_id is None
        assert source.suggested_subjects[b.id][0].class_label == "identifier"
        assert source.diagnostic.startswith("2 suggestions to confirm; 1 other with no subject,")
        # The source card keeps its own gestures.
        assert source.suggested_gestures == gestures_for(CardKind.SUBJECTLESS_SOURCE)

    @pytest.mark.asyncio
    async def test_a_lone_orphan_offers_accept_subject_first(self, db_session: Any) -> None:
        with_name = await _orphan(
            db_session, await _entry(db_session, "one"), "`inspect.py` prints the plan."
        )
        without = await _orphan(
            db_session, await _entry(db_session, "two"), "Nothing here names a thing."
        )
        cards = {c.key: c for c in await collect_cards(db_session, semantic=False)}
        suggested = cards[f"no_subject:{with_name.id}"]
        assert suggested.suggested_gestures[0] == ACCEPT_SUBJECT
        assert suggested.suggested_gestures[1:] == gestures_for(CardKind.NO_SUBJECT)
        plain = cards[f"no_subject:{without.id}"]
        assert ACCEPT_SUBJECT not in plain.suggested_gestures and not plain.suggested_subjects

    @pytest.mark.asyncio
    async def test_the_existing_subject_lookup_writes_nothing(self, db_session: Any) -> None:
        entry = await _entry(db_session, "one")
        new = await _orphan(db_session, entry, "`scripts/pregen.py` runs the generators.", 0)
        known = await _orphan(db_session, entry, "`inspect.py` prints the plan.", 1)
        existing = await resolve_qualified_subject(
            db_session, "inspect.py", RecognizeContext(token_class="filename", namespace_key="k1")
        )
        assert existing is not None
        await db_session.flush()
        before = await _subject_count(db_session)

        [source] = [
            c
            for c in await collect_cards(db_session, semantic=False)
            if c.kind is CardKind.SUBJECTLESS_SOURCE
        ]
        assert source.suggested_subjects[new.id][0].subject_id is None
        assert source.suggested_subjects[known.id][0].subject_id == existing.id
        assert await _subject_count(db_session) == before

    @pytest.mark.asyncio
    async def test_an_entry_with_no_project_carries_no_suggestion(self, db_session: Any) -> None:
        entry = await _entry(db_session, "one", project=None)
        await _orphan(db_session, entry, "`codec.py` is the core of the format.", 0)
        await _orphan(db_session, entry, "`inspect.py` prints the plan.", 1)
        cards = await collect_cards(db_session, semantic=False)
        assert all(not c.suggested_subjects for c in cards)

    @pytest.mark.asyncio
    async def test_the_suggested_count_is_the_dry_runs_recoverable(self, db_session: Any) -> None:
        """Acceptance 1: every claim the batch verb would link carries a suggestion."""
        one = await _entry(db_session, "one")
        two = await _entry(db_session, "two")
        await _orphan(db_session, one, "`codec.py` is the core of the format.", 0)
        await _orphan(db_session, one, "`a.py` and `b.py` are two files.", 1)
        await _orphan(db_session, one, "Plain prose with no name.", 2)
        await _orphan(db_session, two, "`particles lint` reports the findings.", 0)

        cards = await collect_cards(db_session, semantic=False)
        suggested = {pid for c in cards for pid in c.suggested_subjects}
        report = build_report(await plan_gated_relink(db_session))
        assert len(suggested) == report.recoverable == 3


class TestBriefs:
    @pytest.mark.asyncio
    async def test_only_the_suggested_members_are_briefed(self, db_session: Any) -> None:
        entry = await _entry(db_session, "one")
        plain = [
            await _orphan(db_session, entry, f"narration number {i} names nothing", i)
            for i in range(6)
        ]
        late = await _orphan(db_session, entry, "`codec.py` is the core of the format.", 6)
        later = await _orphan(db_session, entry, "`particles lint` reports findings.", 7)

        [card] = (
            await build_curation_queue(db_session, semantic=False, kind=CardKind.SUBJECTLESS_SOURCE)
        ).cards
        # The card's members stay in assertion order.
        assert card.particle_ids == [*(p.id for p in plain), late.id, later.id]
        briefed = [b.particle_id for b in card.particles]
        # the queue briefs the suggested members and no other.
        assert briefed == [late.id, later.id]
        assert [s.name for s in card.particles[0].suggested_subjects] == ["codec.py"]
        assert card.particles[1].suggested_subjects[0].class_label == "command"

        full = await get_curation_card(db_session, card.key)
        assert full is not None
        assert [b.particle_id for b in full.particles] == card.particle_ids
        assert full.particles[6].suggested_subjects[0].name == "codec.py"

    def test_the_line_names_no_tier_and_marks_a_new_subject(self) -> None:
        new = SuggestedSubject(
            name="scripts/pregen.py", token_class="filename", class_label="file", project="app"
        )
        assert suggested_line(new) == "Suggested subject: `scripts/pregen.py` (file, in app; new)"
        known = new.model_copy(update={"name": "inspect.py", "subject_id": "s-1"})
        assert suggested_line(known) == "Suggested subject: `inspect.py` (file, in app)"
        record = SuggestedSubject(name="RFC 2119", token_class="reference_code", project="app")
        assert "(record, in app; new)" in suggested_line(record)

    def test_the_gesture_help_is_the_records_hint(self) -> None:
        card = CurationCard.from_key("no_subject:p1")
        assert describe_gesture(card, ACCEPT_SUBJECT, snooze_days=7) == (
            "Attach the suggested subject. Nothing else changes."
        )


class TestAcceptSubject:
    @pytest.mark.asyncio
    async def test_it_links_exactly_the_names_shown_and_undo_restores_no_subject(
        self, db_session: Any
    ) -> None:
        """Acceptance 2, the write and its Undo."""
        orphan = await _orphan(
            db_session, await _entry(db_session, "one"), "`a.py` and `b.py` are two files."
        )
        await db_session.commit()
        card = CurationCard.from_key(f"no_subject:{orphan.id}")
        message = await apply_gesture(db_session, card, ACCEPT_SUBJECT, actor="test")
        assert "`a.py` (file, in k1)" in message and "`b.py` (file, in k1)" in message

        linked = await get_particle(db_session, orphan.id)
        assert linked is not None and linked.status is Status.ACTIVE
        names = []
        for sid in linked.subject_ids:
            subject = await get_subject(db_session, sid)
            assert subject is not None
            names.append(subject.canonical_name)
        assert names == ["a.py", "b.py"]

        [event] = await list_events(db_session, event_type=OperatorEventType.SUBJECTS_RELINKED)
        payload = event.payload or {}
        assert payload["batch"] is False
        assert payload["subject_ids"] == linked.subject_ids
        assert payload["suggested"] == [["a.py", "filename"], ["b.py", "filename"]]

        undone = await undo_subject_change(
            db_session, store="default", particle_id=orphan.id, event_id=event.event_id, actor="t"
        )
        assert undone.subjectless and undone.undoes == event.event_id
        back = await get_particle(db_session, orphan.id)
        assert back is not None and back.subject_ids == []

    @pytest.mark.asyncio
    async def test_a_matching_shown_set_is_written(self, db_session: Any) -> None:
        orphan = await _orphan(
            db_session, await _entry(db_session, "one"), "`codec.py` is the core of the format."
        )
        await db_session.commit()
        result = await accept_suggested_subject(
            db_session,
            store="default",
            particle_id=orphan.id,
            shown=[("codec.py", "filename", "k1")],
            actor="test",
            commit_under_lock=True,
        )
        assert [s.name for s in result.subjects] == ["codec.py"]
        assert result.subjects[0].subject_id == result.subject_ids[0]
        event = await get_event(db_session, result.event_id)
        assert event is not None and event.event_type is OperatorEventType.SUBJECTS_RELINKED

    @pytest.mark.asyncio
    async def test_a_moved_plan_writes_nothing_and_answers_the_current_suggestion(
        self, db_session: Any
    ) -> None:
        """Acceptance 2, the refusal: the tiers were edited between build and request."""
        orphan = await _orphan(
            db_session, await _entry(db_session, "one"), "`codec.py` is the core of the format."
        )
        await db_session.commit()
        [card] = [
            c
            for c in await collect_cards(db_session, semantic=False)
            if c.kind is CardKind.NO_SUBJECT
        ]
        shown = _shown(card, orphan.id)
        get_config().subject_gate.relink_tiers = [1]  # the backtick tier is gone

        with pytest.raises(SuggestionMoved) as refused:
            await apply_gesture(db_session, card, ACCEPT_SUBJECT, shown=shown)
        assert refused.value.current == []
        same = await get_particle(db_session, orphan.id)
        assert same is not None and same.subject_ids == []
        assert await list_events(db_session, event_type=OperatorEventType.SUBJECTS_RELINKED) == []

    @pytest.mark.asyncio
    async def test_a_different_shown_set_is_refused_with_what_the_store_would_link(
        self, db_session: Any
    ) -> None:
        orphan = await _orphan(
            db_session, await _entry(db_session, "one"), "`codec.py` is the core of the format."
        )
        await db_session.commit()
        with pytest.raises(SuggestionMoved) as refused:
            await accept_suggested_subject(
                db_session,
                store="default",
                particle_id=orphan.id,
                shown=[("other.py", "filename", "k1")],
                actor="test",
                commit_under_lock=True,
            )
        assert [s.shown for s in refused.value.current] == [("codec.py", "filename", "k1")]

    @pytest.mark.asyncio
    async def test_whether_the_subject_exists_yet_is_not_compared(self, db_session: Any) -> None:
        orphan = await _orphan(
            db_session, await _entry(db_session, "one"), "`codec.py` is the core of the format."
        )
        # The card said "new"; the Subject was created before the click.
        made = await resolve_qualified_subject(
            db_session, "codec.py", RecognizeContext(token_class="filename", namespace_key="k1")
        )
        assert made is not None
        await db_session.commit()
        result = await accept_suggested_subject(
            db_session,
            store="default",
            particle_id=orphan.id,
            shown=[("codec.py", "filename", "k1")],
            actor="test",
            commit_under_lock=True,
        )
        assert result.subject_ids == [made.id]

    @pytest.mark.asyncio
    async def test_a_claim_linked_since_the_build_is_a_moved_suggestion(
        self, db_session: Any
    ) -> None:
        orphan = await _orphan(
            db_session, await _entry(db_session, "one"), "`codec.py` is the core of the format."
        )
        await db_session.commit()
        shown = [("codec.py", "filename", "k1")]
        card = CurationCard.from_key(f"no_subject:{orphan.id}")
        await apply_gesture(db_session, card, ACCEPT_SUBJECT, shown=shown)
        with pytest.raises(SuggestionMoved) as refused:
            await apply_gesture(db_session, card, ACCEPT_SUBJECT, shown=shown)
        assert refused.value.current == []
        # The CLI form, which shows nothing first, uses the family's refusal.
        with pytest.raises(ValueError, match="already has a subject"):
            await apply_gesture(db_session, card, ACCEPT_SUBJECT)

    @pytest.mark.asyncio
    async def test_the_family_refusals(self, db_session: Any) -> None:
        entry = await _entry(db_session, "one")
        plain = await _orphan(db_session, entry, "Plain prose with no name.")
        await db_session.commit()
        with pytest.raises(ValueError, match="no suggested subject"):
            await apply_gesture(
                db_session, CurationCard.from_key(f"no_subject:{plain.id}"), ACCEPT_SUBJECT
            )
        with pytest.raises(ValueError, match="does not offer gesture"):
            await apply_gesture(
                db_session, CurationCard.from_key(f"stale:{plain.id}"), ACCEPT_SUBJECT
            )
        with pytest.raises(ValueError, match="not found"):
            await apply_gesture(
                db_session, CurationCard.from_key("no_subject:missing"), ACCEPT_SUBJECT
            )


class TestRetiredBatchCard:
    @pytest.mark.asyncio
    async def test_an_older_snapshot_is_served_without_its_batch_card(
        self, db_session: Any
    ) -> None:
        """Acceptance 4: a format-5 collection holding a ``gated_subjects`` card."""
        entry = await _entry(db_session, "one")
        orphan = await _orphan(db_session, entry, "`codec.py` is the core of the format.")
        batch = CurationCard(
            kind=CardKind.GATED_SUBJECTS,
            particle_ids=[orphan.id],
            diagnostic="1 belief(s) with no subject name a file; relink tiers 1, 2, 3 recover them",
            suggested_gestures=["relink", "snooze"],
            leverage=0.9,
        )
        other = CurationCard(
            kind=CardKind.UNCITED_URL,
            corpus_url="https://example.org/a",
            diagnostic="2 distinct source(s) cite this undeposited URL (score 1.00)",
            suggested_gestures=gestures_for(CardKind.UNCITED_URL),
        )
        blob = json.dumps(
            {"format": 5, "cards": [c.model_dump(mode="json") for c in (batch, other)]}
        )
        assert BLOB_FORMAT > 5
        await write_snapshot(
            db_session,
            cards_json=blob,
            card_count=2,
            scope=CollectionScope.STORE,
            per_kind_scope={},
        )
        await db_session.commit()

        served = await build_curation_queue(db_session)
        assert served.source == "snapshot"
        assert [c.kind for c in served.cards] == [CardKind.UNCITED_URL]
        assert served.open_count == 1
        by_kind = await build_curation_queue(db_session, kind=CardKind.GATED_SUBJECTS)
        assert by_kind.cards == []
        assert await get_curation_card(db_session, "gated_subjects") is None

    @pytest.mark.asyncio
    async def test_the_key_still_parses_and_relink_names_the_batch_verb(
        self, db_session: Any
    ) -> None:
        card = CurationCard.from_key("gated_subjects")
        assert card.kind is CardKind.GATED_SUBJECTS
        with pytest.raises(ValueError, match="particles subjects relink-gated"):
            await apply_gesture(db_session, card, "relink")


class TestProjectDisplay:
    def test_the_default_is_the_key(self) -> None:
        assert namespace_display("-Users-me-src-app") == "-Users-me-src-app"

    def test_a_configured_repository_names_the_project(self) -> None:
        get_config().subject_gate.work_ids.repositories = {"-Users-me-src-app": "Owner/app"}
        assert namespace_display("-Users-me-src-app") == "app"

    def test_a_surface_rule_wins_and_none_falls_through(self) -> None:
        register_namespace_display(lambda key, uris: "shown" if key == "k" else None)
        assert namespace_display("k") == "shown"
        assert namespace_display("other") == "other"

    def test_the_claude_code_rule_reads_the_recorded_roots(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.api.cli import _claude_code as cc

        roots = {"one": ["/home/me/src/app"], "two": ["/a/app", "/b/other"], "none": []}
        monkeypatch.setattr(cc, "recorded_project_roots", lambda key: roots[key])
        assert cc.project_display_name("one") == "app"
        assert cc.project_display_name("two") is None
        assert cc.project_display_name("none") is None


class TestReviewFixes:
    """What the pre-PR review found, pinned."""

    @pytest.mark.asyncio
    async def test_an_unknown_belief_is_the_guards_refusal_never_a_moved_suggestion(
        self, db_session: Any
    ) -> None:
        with pytest.raises(ValueError) as refused:
            await accept_suggested_subject(
                db_session,
                store="default",
                particle_id="00000000-0000-4000-8000-00000000dead",
                shown=[("codec.py", "filename", "k1")],
                actor="test",
            )
        assert not isinstance(refused.value, SuggestionMoved)

    @pytest.mark.asyncio
    async def test_the_write_is_compared_on_the_project_key_not_its_display(
        self, db_session: Any
    ) -> None:
        orphan = await _orphan(
            db_session, await _entry(db_session, "one"), "`codec.py` is the core of the format."
        )
        await db_session.commit()
        register_namespace_display(lambda key, uris: "shown-on-the-host")
        [card] = [
            c
            for c in await collect_cards(db_session, semantic=False)
            if c.kind is CardKind.NO_SUBJECT
        ]
        [suggestion] = card.suggested_subjects[orphan.id]
        assert (suggestion.project, suggestion.namespace_key) == ("shown-on-the-host", "k1")
        # Another process words the project differently; the link is the same one.
        register_namespace_display(lambda key, uris: "worded-otherwise")
        result = await accept_suggested_subject(
            db_session,
            store="default",
            particle_id=orphan.id,
            shown=_shown(card, orphan.id),
            actor="test",
        )
        assert len(result.subject_ids) == 1

    def test_a_pruned_source_card_counts_the_suggestions_it_still_names(self) -> None:
        suggestion = SuggestedSubject(
            name="a.py", token_class="filename", project="k", namespace_key="k"
        )
        card = CurationCard(
            kind=CardKind.SUBJECTLESS_SOURCE,
            particle_ids=["p1", "p2", "p3"],
            # The wording a collection stored before carries.
            diagnostic="3 belief(s) with no subject from x; 2 have a suggested one",
            suggested_subjects={"p1": [suggestion], "p2": [suggestion]},
        )
        assert source_diagnostic(card) == (
            "2 suggestions to confirm; 1 other with no subject, from x"
        )
        one = _without_members(card, {"p1"})
        assert one is not None and set(one.suggested_subjects) == {"p2"}
        assert one.diagnostic == "1 suggestion to confirm; 1 other with no subject, from x"
        none = _without_members(card, {"p1", "p2"})
        assert none is not None and none.suggested_subjects == {}
        assert none.diagnostic == "1 belief(s) with no subject from x"
        only = _without_members(card, {"p3"})
        assert only is not None and only.diagnostic == "2 suggestions to confirm, from x"

    @pytest.mark.asyncio
    async def test_a_narrowed_plan_reads_only_the_entries_its_beliefs_cite(
        self, db_session: Any
    ) -> None:
        from particles.corpus.store import list_entry_tag_rows

        mine = await _entry(db_session, "one")
        await _entry(db_session, "two")
        assert len(await list_entry_tag_rows(db_session)) == 2
        assert [row[0] for row in await list_entry_tag_rows(db_session, {mine})] == [mine]
        orphan = await _orphan(db_session, mine, "`codec.py` is the core of the format.")
        plan = await plan_gated_relink(db_session, particle_ids=[orphan.id])
        assert [item.namespace_key for item in plan.items] == ["k1"]

    @pytest.mark.asyncio
    async def test_a_project_is_named_from_a_file_source_the_store_holds(
        self, db_session: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An engine in a container has no recorded root; the store's own sources say the name."""
        from particles.api.cli import _claude_code as cc

        monkeypatch.setattr(cc, "recorded_project_roots", lambda key: [])
        key = "-Users-me-src-my-app"
        uris = ["https://example.org/x", "file:///Users/me/src/my-app/docs/AGENTS.md"]
        assert cc.project_display_name(key, uris) == "my-app"
        assert cc.project_display_name(key, ["file:///Users/me/src/other/AGENTS.md"]) is None
        assert cc.project_display_name(key) is None

        await deposit_text_versioned(
            db_session,
            text="rules",
            uri_r="file:///Users/me/src/my-app/AGENTS.md",
            source_type="DOCUMENT",
            mutability=Mutability.MUTABLE,
            tags=["rule-file", f"project:{key}"],
        )
        entry = await _entry(db_session, "one", project=key)
        orphan = await _orphan(db_session, entry, "`codec.py` is the core of the format.")
        await db_session.commit()
        register_namespace_display(cc.project_display_name)
        [card] = [
            c
            for c in await collect_cards(db_session, semantic=False)
            if c.kind is CardKind.NO_SUBJECT
        ]
        [suggestion] = card.suggested_subjects[orphan.id]
        assert (suggestion.project, suggestion.namespace_key) == ("my-app", key)


class TestSuggestedOnlyCards:
    """A subjectless card shows the claims the store has a suggestion for."""

    @staticmethod
    async def _store(session: Any) -> tuple[str, list[Particle], list[Particle], str, str]:
        """One mixed source card, one source card with no suggestion, two lone cards."""
        mixed = await _entry(session, "mixed")
        plain = [
            await _orphan(session, mixed, f"narration number {i} names nothing", i)
            for i in range(3)
        ]
        named = [
            await _orphan(session, mixed, "`codec.py` is the core of the format.", 3),
            await _orphan(session, mixed, "`particles lint` reports findings.", 4),
        ]
        bare = await _entry(session, "bare")
        for i in range(2):
            await _orphan(session, bare, f"the session did step {i} and nothing else", i)
        lone_named = await _orphan(
            session, await _entry(session, "lone-named"), "`inspect.py` prints the plan."
        )
        lone_plain = await _orphan(
            session, await _entry(session, "lone-plain"), "Nothing here names a thing."
        )
        await session.commit()
        return mixed, plain, named, lone_named.id, lone_plain.id

    @pytest.mark.asyncio
    async def test_the_default_queue_holds_a_card_only_with_a_suggested_member(
        self, db_session: Any
    ) -> None:
        mixed, _plain, _named, lone_named, lone_plain = await self._store(db_session)

        queue = await build_curation_queue(db_session, semantic=False)
        keys = {c.key for c in queue.cards}
        assert keys == {f"subjectless_source:{mixed}", f"no_subject:{lone_named}"}
        assert queue.on_request == {"no_subject": 1, "subjectless_source": 1}
        # The headline counts none of them: open plus the line's N is the total.
        assert queue.open_count == 2

        by_kind = await build_curation_queue(
            db_session, semantic=False, kind=CardKind.SUBJECTLESS_SOURCE
        )
        assert len(by_kind.cards) == 2 and by_kind.on_request == {}
        lone = await build_curation_queue(db_session, semantic=False, kind=CardKind.NO_SUBJECT)
        assert {c.key for c in lone.cards} == {
            f"no_subject:{lone_named}",
            f"no_subject:{lone_plain}",
        }

    @pytest.mark.asyncio
    async def test_the_default_view_briefs_the_suggested_members_and_offers_snooze(
        self, db_session: Any
    ) -> None:
        mixed, plain, named, _a, _b = await self._store(db_session)
        queue = await build_curation_queue(db_session, semantic=False)
        [card] = [c for c in queue.cards if c.kind is CardKind.SUBJECTLESS_SOURCE]

        assert card.particle_ids == [p.id for p in plain + named]  # assertion order
        assert [b.particle_id for b in card.particles] == [p.id for p in named]
        assert all(b.suggested_subjects for b in card.particles)
        assert card.suggested_gestures == ["snooze"]
        assert card.title == "Suggested subjects from one source"
        assert card.question.endswith("Is the suggestion right?")
        assert card.diagnostic == (
            "2 suggestions to confirm; 3 others with no subject, from claude-code://session/mixed"
        )

        # Opened by key, every member is briefed and dismiss is offered.
        full = await get_curation_card(db_session, card.key)
        assert full is not None
        assert [b.particle_id for b in full.particles] == card.particle_ids
        assert full.suggested_gestures == ["dismiss", "snooze"]

        # A card with no suggestion is drawn as before.
        [bare] = [
            c
            for c in (
                await build_curation_queue(
                    db_session, semantic=False, kind=CardKind.SUBJECTLESS_SOURCE
                )
            ).cards
            if not c.suggested_subjects
        ]
        assert bare.title == "Subjectless beliefs from one source"
        assert bare.suggested_gestures == ["dismiss", "snooze"]
        assert len(bare.particles) == 2

    @pytest.mark.asyncio
    async def test_at_most_ten_suggested_members_are_briefed(self, db_session: Any) -> None:
        entry = await _entry(db_session, "many")
        for i in range(12):
            await _orphan(db_session, entry, f"`module_{i}.py` holds step {i}.", i)
        await _orphan(db_session, entry, "narration that names nothing", 12)
        [card] = (await build_curation_queue(db_session, semantic=False)).cards
        assert len(card.suggested_ids()) == 12
        assert [b.particle_id for b in card.particles] == card.suggested_ids()[:10]

    @pytest.mark.asyncio
    async def test_linking_the_last_suggestion_moves_the_card_without_a_rebuild(
        self, db_session: Any
    ) -> None:
        from particles.operations.curation import rebuild_curation_snapshot

        mixed, _plain, named, lone_named, _lone_plain = await self._store(db_session)
        await rebuild_curation_snapshot(db_session, semantic=False)
        key = f"subjectless_source:{mixed}"
        before = await build_curation_queue(db_session, semantic=False)
        assert before.source == "snapshot" and key in {c.key for c in before.cards}

        accept = CurationCard.from_key(f"no_subject:{named[0].id}")
        await apply_gesture(db_session, accept, ACCEPT_SUBJECT, actor="test")
        await db_session.commit()
        one_left = await build_curation_queue(db_session, semantic=False)
        [card] = [c for c in one_left.cards if c.key == key]
        assert [b.particle_id for b in card.particles] == [named[1].id]
        assert card.diagnostic.startswith("1 suggestion to confirm; 3 others with no subject,")
        assert one_left.on_request == before.on_request

        # The last one is retracted: the card leaves the default queue at once.
        retract = CurationCard.from_key(f"no_subject:{named[1].id}")
        await apply_gesture(db_session, retract, "retract", actor="test", reason="wrong")
        await db_session.commit()
        after = await build_curation_queue(db_session, semantic=False)
        assert after.source == "snapshot"
        assert key not in {c.key for c in after.cards}
        assert after.on_request["subjectless_source"] == before.on_request["subjectless_source"] + 1
        assert after.open_count == before.open_count - 1
        # It is still listed by kind and opens by key, drawn as before.
        opened = await get_curation_card(db_session, key)
        assert opened is not None and len(opened.particle_ids) == 3
        assert opened.suggested_gestures == ["dismiss", "snooze"]
        assert opened.title == "Subjectless beliefs from one source"
        assert opened.diagnostic == "3 belief(s) with no subject from claude-code://session/mixed"

        # A lone card's accepted suggestion closes it: nothing is added on request.
        lone = CurationCard.from_key(f"no_subject:{lone_named}")
        await apply_gesture(db_session, lone, ACCEPT_SUBJECT, actor="test")
        await db_session.commit()
        last = await build_curation_queue(db_session, semantic=False)
        assert last.cards == [] and last.on_request == after.on_request

    @pytest.mark.asyncio
    async def test_a_suggestion_whose_belief_was_linked_outside_the_queue_is_not_counted(
        self, db_session: Any
    ) -> None:
        """Status and links are read at serve time, not only the event log."""
        from particles.operations.curation.session import _live_suggestions

        suggestion = SuggestedSubject(
            name="a.py", token_class="filename", project="k", namespace_key="k"
        )
        entry = await _entry(db_session, "one")
        kept = await _orphan(db_session, entry, "`codec.py` is the core of the format.", 0)
        other = await _orphan(db_session, entry, "narration", 1)
        source = CurationCard(
            kind=CardKind.SUBJECTLESS_SOURCE,
            corpus_entry_id=entry,
            particle_ids=[kept.id, "gone", other.id],
            diagnostic="3 belief(s) with no subject from x",
            suggested_subjects={kept.id: [suggestion], "gone": [suggestion]},
        )
        lone_gone = CurationCard(
            kind=CardKind.NO_SUBJECT,
            particle_ids=["gone-too"],
            diagnostic="",
            suggested_subjects={"gone-too": [suggestion]},
        )
        stale = CurationCard(kind=CardKind.STALE, particle_ids=["x"], diagnostic="")
        out = await _live_suggestions(db_session, [source, lone_gone, stale])
        assert [c.kind for c in out] == [CardKind.SUBJECTLESS_SOURCE, CardKind.STALE]
        assert out[0].particle_ids == [kept.id, other.id]
        assert out[0].diagnostic == "1 suggestion to confirm; 1 other with no subject, from x"
        # The cards handed in are not edited.
        assert source.particle_ids == [kept.id, "gone", other.id]

    @pytest.mark.asyncio
    async def test_dismiss_names_only_the_members_with_no_suggestion(self, db_session: Any) -> None:
        from particles.operations.curation.suppression import dismissed_members

        mixed, plain, named, _a, _b = await self._store(db_session)
        key = f"subjectless_source:{mixed}"

        # By key alone, and with every member sent: the suggested ones are never named.
        sent = CurationCard.from_key(key)
        sent.particle_ids = [p.id for p in plain + named]
        # A request that names its members never loads the collection: the
        # write would otherwise run every finder inside its transaction.
        with patch(
            "particles.operations.curation.session._live_card",
            side_effect=AssertionError("the collection was loaded"),
        ):
            message = await apply_gesture(db_session, sent, "dismiss", actor="test")
        await db_session.commit()
        assert message.startswith("Dismissed 3 belief(s) with no suggested subject")
        assert await dismissed_members(db_session) == {p.id for p in plain}

        [card] = [
            c
            for c in (await build_curation_queue(db_session, semantic=False)).cards
            if c.key == key
        ]
        assert card.particle_ids == [p.id for p in named]
        assert card.diagnostic == "2 suggestions to confirm, from claude-code://session/mixed"
        full = await get_curation_card(db_session, key)
        assert full is not None and full.suggested_gestures == ["snooze"]

        # Nothing is left for dismiss to rule on: it is refused, and says why.
        with pytest.raises(ValueError, match="has a suggested subject"):
            await apply_gesture(db_session, CurationCard.from_key(key), "dismiss", actor="test")

    def test_the_on_request_rule_is_read_from_the_card(self) -> None:
        from particles.operations.curation.cards import is_on_request, source_gestures

        suggestion = SuggestedSubject(name="a.py", token_class="filename", project="k")

        def card(kind: CardKind, suggested: dict[str, list[SuggestedSubject]]) -> CurationCard:
            return CurationCard(
                kind=kind, particle_ids=["p1", "p2"], diagnostic="", suggested_subjects=suggested
            )

        assert is_on_request(card(CardKind.DEMOTION, {}))
        assert not is_on_request(card(CardKind.STALE, {}))
        for kind in (CardKind.NO_SUBJECT, CardKind.SUBJECTLESS_SOURCE):
            assert is_on_request(card(kind, {}))
            assert not is_on_request(card(kind, {"p2": [suggestion]}))
            # A suggestion for a belief the card no longer names does not count.
            assert is_on_request(card(kind, {"p9": [suggestion], "p1": []}))

        mixed = card(CardKind.SUBJECTLESS_SOURCE, {"p2": [suggestion]})
        assert mixed.suggested_ids() == ["p2"] and mixed.unsuggested_ids() == ["p1"]
        assert source_gestures(mixed, full=False) == ["snooze"]
        assert source_gestures(mixed, full=True) == ["dismiss", "snooze"]
        every = card(CardKind.SUBJECTLESS_SOURCE, {"p1": [suggestion], "p2": [suggestion]})
        assert source_gestures(every, full=True) == ["snooze"]
        none = card(CardKind.SUBJECTLESS_SOURCE, {})
        assert source_gestures(none, full=False) == ["dismiss", "snooze"]
        assert "no suggested subject can stand" in describe_gesture(mixed, "dismiss", snooze_days=7)
        assert "These beliefs can stand" in describe_gesture(none, "dismiss", snooze_days=7)
