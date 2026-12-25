# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""a claim a session was only told is filed under what told it.

The pure rules and the told ladder, the context manifest a harvest sends, the
store tables, the shared source key, and the write path end to end: a shadow
reading changes nothing, an admitted one marks the claim, skips the
fold and links the verbatim twin.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlalchemy import select

from particles.api.cli._context_manifest import context_manifest, manifest_items
from particles.core.ladders import (
    TOLD_CONTAINED,
    TOLD_ENVIRONMENT,
    TOLD_EXACT,
    told_contained_version,
    told_ladder,
)
from particles.core.probe_verdict import owner_key
from particles.core.rung_ladder import QuestionKind, ToldVerdict, settle
from particles.core.schema import (
    Confidence,
    Particle,
    ProvenanceRef,
    ProvenanceRefType,
    RelationType,
    UncertaintyNature,
)
from particles.core.scoring.confidence import CalibrationSource
from particles.core.scoring.source_key import co_evidential_source_key
from particles.core.status import Status
from particles.core.told import (
    BASIS_KEY,
    TOLD_BY_KEY,
    TOLD_CLASS_KEY,
    TOLD_RULE_KEY,
    TellerClass,
    ToldInput,
    ToldSentence,
    content_tokens,
    environment_locative,
    harness_notices,
    is_told,
    split_sentences,
    told_contained,
    told_exact,
    told_properties,
)
from particles.ingest.duplicate_suppression import DuplicateIndex
from particles.operations.owner_labels import declared_bar
from particles.store.told_store import (
    ContextManifest,
    ContextManifestItem,
    ToldVerdictRecord,
    ToldVerdictRow,
    newest_context_manifest,
    record_context_manifest,
    record_told_verdicts,
    sample_told_verdicts,
)
from tests._client_fixtures import stream_via_create


def _doc(text: str) -> ToldSentence:
    return ToldSentence(text=text, teller_class=TellerClass.DOCUMENT, told_by="entry-doc")


def _particle(
    content: str, *, entry_id: str = "entry-1", props: dict[str, Any] | None = None
) -> Particle:
    return Particle(
        id=str(uuid.uuid4()),
        content=content,
        confidence=Confidence(value=0.9, calibration_source=CalibrationSource.EXTRACTOR_DIRECT),
        uncertainty_nature=UncertaintyNature.EPISTEMIC,
        asserted_by="general-extractor",
        asserted_at=datetime.now(UTC),
        status=Status.ACTIVE,
        properties=props,
        provenance=[
            ProvenanceRef(
                type=ProvenanceRefType.SOURCE, corpus_entry_id=entry_id, snapshot_id="snap-1"
            )
        ],
    )


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


def test_exact_is_the_duplicate_normaliser() -> None:
    assert told_exact("Commits carry a DCO sign-off.", "Commits carry a DCO sign-off")
    assert not told_exact("Commits carry a DCO sign-off.", "Commits carry a GPG signature.")
    assert not told_exact("anything", "   ")


def test_contained_meets_the_floor() -> None:
    sentence = "Always commit with -s so the DCO hook passes on the first attempt."
    assert told_contained("Always commit with -s so the DCO hook passes.", sentence)
    # Under the floor: most of the claim is not in the sentence.
    assert not told_contained(
        "Commit with -s because the release tagger reads the sign-off trailers.", sentence
    )


def test_a_negator_is_content() -> None:
    assert "not" in content_tokens("commits do not need a sign-off")
    assert "n't" in content_tokens("commits don't need a sign-off")
    assert not told_contained("Commits do not need a DCO sign-off.", "Commits need a DCO sign-off.")


def test_the_identifier_guard_compares_whole_identifiers() -> None:
    assert not told_contained(
        "The engine listens on port 8100.", "The engine listens on port 81000."
    )
    assert not told_contained("Install version 1.2 first.", "Install version 1.23 first.")
    assert told_contained("The store is `/a/b/`.", "The store is /a/b.")


def test_the_identifier_guard_refuses_a_different_path_or_number() -> None:
    sentence = "The store lives at /Users/x/particles.db on port 8100."
    assert told_contained("The store lives at /Users/x/particles.db.", sentence)
    assert not told_contained("The store lives at /Users/y/particles.db.", sentence)
    assert not told_contained("The store lives on port 8200.", sentence)


def test_environment_locative() -> None:
    paths = ["/Users/x/src/repo", "/Users/x/src/repo/.claude/worktrees/w"]
    assert environment_locative("The repository is located at /Users/x/src/repo.", paths)
    # Names another path too: not only what the environment said.
    assert not environment_locative(
        "The repository is at /Users/x/src/repo and the store at /data/p.db.", paths
    )
    # No locative phrase.
    assert not environment_locative("Tests in /Users/x/src/repo fail on 3.11.", paths)


def test_harness_notices_come_from_user_turns_only() -> None:
    transcript = (
        "## User\n\nhello\n<system-reminder>The file AGENTS.md was read.</system-reminder>\n\n"
        "## Assistant · 2026-12-15\n\n<system-reminder>not a notice</system-reminder>\n\n"
        "## User · 2026-12-15\n\n"
        "<system-reminder>\nToday's date is 2026-12-15.\n</system-reminder>\n"
    )
    assert harness_notices(transcript) == [
        "The file AGENTS.md was read.",
        "Today's date is 2026-12-15.",
    ]


def test_sentences_drop_list_and_heading_marks() -> None:
    text = "# Rules\n\n- Never push to main. Always open a PR.\n1. Run the gate.\n"
    assert split_sentences(text) == [
        "Rules",
        "Never push to main.",
        "Always open a PR.",
        "Run the gate.",
    ]


def test_properties_round_trip() -> None:
    props = told_properties(_doc("x"), "told-exact@1")
    assert props == {
        BASIS_KEY: "told",
        TOLD_BY_KEY: "entry-doc",
        TOLD_CLASS_KEY: "document",
        TOLD_RULE_KEY: "told-exact@1",
    }
    assert is_told(props)
    assert not is_told(None)
    assert not is_told({BASIS_KEY: "observed"})


# ---------------------------------------------------------------------------
# The ladder
# ---------------------------------------------------------------------------


def test_every_rung_is_pure_shadow_on_the_write_bar() -> None:
    for rung in (TOLD_EXACT, TOLD_CONTAINED, TOLD_ENVIRONMENT):
        assert rung.shadow
        assert rung.bar is not None and rung.bar.name == "write@1"
        assert declared_bar(str(rung.stamp)).name == "write@1"


def test_a_shadow_reading_returns_nothing() -> None:
    item = ToldInput("Never push to main.", _doc("Never push to main."))
    settled = settle(told_ladder(), item)
    assert settled.verdict is ToldVerdict.ABSTAIN
    assert settled.decided_by is None
    assert (TOLD_EXACT.stamp, ToldVerdict.TOLD) in settled.shadow


def test_an_admitted_stamp_decides() -> None:
    item = ToldInput("Never push to main.", _doc("Never push to main."))
    settled = settle(told_ladder(admitted=frozenset({"told-exact@1"})), item)
    assert settled.verdict is ToldVerdict.TOLD
    assert str(settled.decided_by) == "told-exact@1"


def test_the_environment_rung_reads_only_the_environment_item() -> None:
    env = ToldSentence("/r", TellerClass.ENVIRONMENT, "harness:environment")
    settled = settle(told_ladder(), ToldInput("The repo is at /r.", env, ("/r",)))
    stamps = {str(s) for s, v in settled.shadow if v is ToldVerdict.TOLD}
    assert stamps == {"told-environment@1"}


def test_a_changed_floor_is_a_new_version() -> None:
    assert told_contained_version(0.8) == "1"
    assert told_contained_version(0.9) == "1-0.9"
    names = {str(r.stamp) for r in told_ladder(0.9).rungs}
    assert "told-contained@1-0.9" in names


def test_the_owner_key_is_directional() -> None:
    a, b = "the claim", "the told sentence"
    assert owner_key(QuestionKind.TOLD, a, b) != owner_key(QuestionKind.TOLD, b, a)
    assert owner_key(QuestionKind.DUPLICATE, a, b) == owner_key(QuestionKind.DUPLICATE, b, a)


# ---------------------------------------------------------------------------
# The merge key and the fold
# ---------------------------------------------------------------------------


def test_the_source_key_is_the_teller() -> None:
    observed = _particle("x", entry_id="entry-7")
    assert co_evidential_source_key(observed) == "entry-7"
    told = _particle("x", entry_id="entry-7", props={TOLD_BY_KEY: "entry-doc"})
    assert co_evidential_source_key(told) == "entry-doc"


def test_the_three_merge_callers_share_the_key() -> None:
    from particles.operations.lint import contestedness as lint_contested
    from particles.operations.query import contestedness as query_contested
    from particles.operations.query.rank import _first_source_key

    told = _particle("x", props={TOLD_BY_KEY: "harness:environment"})
    assert _first_source_key(told) == "harness:environment"
    assert lint_contested.co_evidential_source_key is co_evidential_source_key
    assert query_contested.co_evidential_source_key is co_evidential_source_key


def test_a_told_claim_is_never_a_suppression_target() -> None:
    told = _particle("Never push to main.", props=told_properties(_doc("x"), "told-exact@1"))
    index = DuplicateIndex([told])
    assert index.find(_particle("Never push to main.")) is None
    # It is the twin an observed restatement is linked to instead.
    assert index.find_told(_particle("Never push to main.")) is told
    observed = _particle("Never push to main.")
    index.add(observed)
    assert index.find(_particle("Never push to main.")) is observed


# ---------------------------------------------------------------------------
# The context manifest
# ---------------------------------------------------------------------------


def _attachment(attachment: dict[str, Any]) -> str:
    return json.dumps({"type": "attachment", "attachment": attachment})


def test_the_manifest_reads_documents_and_environment_and_nothing_private() -> None:
    lines = [
        _attachment(
            {
                "type": "instructions",
                "files": [
                    {"path": "/r/AGENTS.md", "type": "Project", "content": "Rule one."},
                    {"path": "/m/MEMORY.md", "type": "AutoMem", "content": "Memory."},
                ],
            }
        ),
        _attachment(
            {
                "type": "nested_memory",
                "path": "/r/sub/AGENTS.md",
                "content": {"path": "/r/sub/AGENTS.md", "type": "Project", "content": "Sub."},
            }
        ),
        _attachment(
            {
                "type": "environment",
                "snapshot": {"workingDirectory": "/r", "isWorktree": False},
            }
        ),
        _attachment({"type": "session_context", "email": "person@example.com"}),
        json.dumps({"type": "user", "message": {"content": "hi"}}),
        "not json",
    ]
    items = manifest_items("\n".join(lines), lambda _p, text: text.upper())
    env, *docs = items
    assert env.teller_class == "environment" and env.paths == ["/r"]
    assert [(d.label, d.path) for d in docs] == [
        ("instructions:project", "/r/AGENTS.md"),
        ("instructions:automem", "/m/MEMORY.md"),
        ("nested_memory", "/r/sub/AGENTS.md"),
    ]
    # The hash is of the text as the deposit shapes it.
    assert docs[0].sha256 == hashlib.sha256(b"RULE ONE.").hexdigest()
    dumped = json.dumps([i.model_dump() for i in items])
    assert "example.com" not in dumped and "Rule one" not in dumped


def test_no_context_no_manifest() -> None:
    assert context_manifest('{"type": "user"}', "s", lambda _p, t: t) is None


def test_the_manifest_refuses_an_unknown_field() -> None:
    with pytest.raises(ValueError):
        ContextManifestItem.model_validate(
            {"teller_class": "document", "session_context": "person@example.com"}
        )


@pytest.mark.asyncio
async def test_the_newest_manifest_of_a_session_is_read(db_session: Any) -> None:
    first = ContextManifest(
        session_id="s1",
        recorded_at=datetime(2026, 12, 1, tzinfo=UTC),
        items=[ContextManifestItem(teller_class="environment", paths=["/a"])],
    )
    second = first.model_copy(
        update={
            "recorded_at": datetime(2026, 12, 2, tzinfo=UTC),
            "items": [ContextManifestItem(teller_class="environment", paths=["/b"])],
        }
    )
    await record_context_manifest(db_session, first)
    await record_context_manifest(db_session, second, recorded_by="someone-else")
    await db_session.commit()
    newest = await newest_context_manifest(db_session, "s1")
    assert newest is not None and newest.items[0].paths == ["/b"]
    # An unlisted principal's row does not count.
    trusted = await newest_context_manifest(db_session, "s1", recorders=frozenset({"hook"}))
    assert trusted is not None and trusted.items[0].paths == ["/a"]
    assert await newest_context_manifest(db_session, "other") is None


@pytest.mark.asyncio
async def test_the_sheet_draws_distinct_shadow_pairs(db_session: Any) -> None:
    def rec(candidate: str, shadow: bool = True) -> ToldVerdictRecord:
        return ToldVerdictRecord(
            snapshot_id="snap",
            rung="told-exact@1",
            verdict="told",
            shadow=shadow,
            teller_class="document",
            teller_label="instructions:project",
            told_by="entry-doc",
            candidate_text=candidate,
            told_text=candidate,
        )

    await record_told_verdicts(db_session, [rec("a"), rec("a"), rec("b"), rec("c", False)])
    drawn = await sample_told_verdicts(db_session, "told-exact@1", 10, seed=1)
    assert sorted(r.candidate_text for r in drawn) == ["a", "b"]


# ---------------------------------------------------------------------------
# End to end through the extraction pipeline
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


_RULE = "Every commit carries a DCO sign-off line."


async def _seed_session(session: Any, tmp_path: Path) -> tuple[str, str, str, str]:
    """A rule file in the corpus, a manifest naming it, and a session transcript."""
    from particles.core.schema import Mutability
    from particles.corpus.deposit import deposit_text_versioned

    rule_path = tmp_path / "AGENTS.md"
    rule_text = f"# Rules\n\n- {_RULE}\n"
    doc_entry, doc_snap, _ = await deposit_text_versioned(
        session,
        text=rule_text,
        uri_r=rule_path.as_uri(),
        source_type="LOCAL_MARKDOWN",
        mutability=Mutability.MUTABLE,
    )
    await record_context_manifest(
        session,
        ContextManifest(
            session_id="sess-told",
            recorded_at=datetime.now(UTC),
            items=[
                ContextManifestItem(
                    teller_class="document",
                    label="instructions:project",
                    path=str(rule_path),
                    sha256=hashlib.sha256(rule_text.encode()).hexdigest(),
                )
            ],
        ),
    )
    t_entry, t_snap, _ = await deposit_text_versioned(
        session,
        text="## User\n\nwhat are the rules?\n\n## Assistant\n\n" + _RULE + "\n",
        uri_r="claude-code://session/sess-told",
        source_type="CONVERSATION",
        mutability=Mutability.APPEND_ONLY,
        tags=["claude-code", "session:sess-told"],
    )
    await session.commit()
    return doc_entry, doc_snap, t_entry, t_snap


@pytest.fixture
def _embeddings():  # type: ignore[no-untyped-def]
    from particles import embeddings as ep

    model = MagicMock()
    model.encode = MagicMock(return_value=np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32))
    original = ep._embedding_model
    ep.set_embedding_model(model)
    yield
    ep.set_embedding_model(original)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_embeddings")
async def test_a_shadow_reading_records_and_changes_nothing(
    db_session: Any, tmp_path: Path
) -> None:
    from particles.ingest.pipeline import extract_snapshot
    from particles.llm import set_client
    from particles.store.probe_verdict_store import ProbeVerdictRow

    _, _, t_entry, t_snap = await _seed_session(db_session, tmp_path)
    set_client(_mock_llm([_RULE]))
    try:
        written = await extract_snapshot(db_session, t_entry, t_snap)
        await db_session.commit()
    finally:
        set_client(None)
    assert len(written) == 1
    assert not is_told(written[0].properties)
    rows = (await db_session.execute(select(ToldVerdictRow))).scalars().all()
    assert {(r.rung, r.shadow, r.teller_class) for r in rows} >= {
        ("told-exact@1", True, "document")
    }
    ledger = (
        (
            await db_session.execute(
                select(ProbeVerdictRow).where(ProbeVerdictRow.probe_kind == "rung:told-exact")
            )
        )
        .scalars()
        .all()
    )
    key = owner_key(QuestionKind.TOLD, _RULE, _RULE)
    assert [(r.hash_a, r.hash_b, r.rung_verdict, r.shadow) for r in ledger] == [
        (key[0], key[1], "told", True)
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_embeddings")
async def test_an_admitted_reading_marks_skips_the_fold_and_links(
    db_session: Any, tmp_path: Path
) -> None:
    from particles.config import get_config
    from particles.ingest.pipeline import extract_snapshot
    from particles.llm import set_client
    from particles.store.particle_store import get_particle
    from particles.store.relation_store import get_relations_for_particle

    doc_entry, doc_snap, t_entry, t_snap = await _seed_session(db_session, tmp_path)
    set_client(_mock_llm([_RULE]))
    get_config().extraction.told.admitted = ["told-exact@1"]
    try:
        # The rule file's own claim: the observed twin.
        twin = (await extract_snapshot(db_session, doc_entry, doc_snap))[0]
        await db_session.commit()
        written = await extract_snapshot(db_session, t_entry, t_snap)
        await db_session.commit()
    finally:
        set_client(None)
    # Minted in its own right, marked, and keyed by the rule file.
    assert len(written) == 1
    told = written[0]
    assert told.id != twin.id
    props = told.properties or {}
    assert props[BASIS_KEY] == "told"
    assert props[TOLD_BY_KEY] == doc_entry
    assert props[TOLD_CLASS_KEY] == "document"
    assert props[TOLD_RULE_KEY] == "told-exact@1"
    assert co_evidential_source_key(told) == co_evidential_source_key(twin)
    # No fold: the twin's sources are its own.
    stored_twin = await get_particle(db_session, twin.id)
    assert stored_twin is not None
    assert {r.corpus_entry_id for r in stored_twin.provenance} == {doc_entry}
    # One CO_EVIDENTIAL link joins them.
    relations = await get_relations_for_particle(db_session, told.id)
    assert [r.relation_type for r in relations] == [RelationType.CO_EVIDENTIAL]


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


class TestManifestRoute:
    @staticmethod
    def _client(monkeypatch: pytest.MonkeyPatch) -> Any:
        from particles.config import get_config
        from tests._engine_client import keyed_engine_client

        client = keyed_engine_client(monkeypatch)
        get_config().mcp.write.enabled_stores = ["default"]
        return client

    @staticmethod
    def _rows() -> list[Any]:
        import asyncio

        from particles.db import session_scope
        from particles.store.told_store import ContextManifestRow

        async def read() -> list[Any]:
            async with session_scope() as session:
                return list((await session.execute(select(ContextManifestRow))).scalars())

        return asyncio.run(read())

    _BODY = {
        "session_id": "sess-route",
        "recorded_at": "2026-12-15T00:00:00Z",
        "items": [{"teller_class": "environment", "label": "environment", "paths": ["/r"]}],
    }

    def test_appends_and_stamps_the_principal(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        resp = self._client(monkeypatch).post("/session-context-manifests", json=self._BODY)
        assert resp.status_code == 200, resp.text
        assert isinstance(resp.json()["id"], int)
        (row,) = self._rows()
        assert row.session_id == "sess-route"
        assert row.recorded_by  # the key's principal, never the in-process blank
        # The engine's receipt time, not the body's.
        assert row.recorded_at.year >= 2026 and row.recorded_at.month >= 1

    def test_an_unknown_field_is_refused(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        body = {**self._BODY, "items": [{"teller_class": "document", "content": "the file"}]}
        resp = self._client(monkeypatch).post("/session-context-manifests", json=body)
        assert resp.status_code == 422
        assert self._rows() == []

    def test_a_store_that_is_not_write_enabled_refuses(
        self, cli_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from particles.config import get_config

        client = self._client(monkeypatch)
        get_config().mcp.write.enabled_stores = []
        resp = client.post("/session-context-manifests", json=self._BODY)
        assert resp.status_code == 403
        assert self._rows() == []


def test_the_harvest_sends_the_manifest_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from particles.api.cli import hook
    from particles.config import get_config

    monkeypatch.setenv("HOME", str(tmp_path))
    sent: list[ContextManifest] = []

    class _Backend:
        async def record_context_manifest(self, store: str, manifest: ContextManifest) -> None:
            sent.append(manifest)

    monkeypatch.setattr("particles.api.client.get_backend", lambda: _Backend())
    jsonl = _attachment({"type": "environment", "snapshot": {"workingDirectory": str(tmp_path)}})
    asyncio.run(hook._record_context_manifest("default", jsonl, "sess-h"))
    assert [m.session_id for m in sent] == ["sess-h"]

    # Off: nothing is sent.
    get_config().extraction.told.enabled = False
    asyncio.run(hook._record_context_manifest("default", jsonl, "sess-off"))
    assert len(sent) == 1

    # A failing backend never fails the harvest.
    get_config().extraction.told.enabled = True

    class _Broken:
        async def record_context_manifest(self, store: str, manifest: ContextManifest) -> None:
            raise RuntimeError("engine down")

    monkeypatch.setattr("particles.api.client.get_backend", lambda: _Broken())
    asyncio.run(hook._record_context_manifest("default", jsonl, "sess-broken"))


def test_the_gather_counts_reach_the_notes() -> None:
    from particles.ingest.told import told_notes

    notes = told_notes([], 0, 2, {"document:hash": 3, "document:unresolved": 1, "capped": 0})
    assert notes == [
        "TOLD_SHADOW: 2 candidate(s) a shadow told rung reads as told; "
        "recorded for the owner's labels, nothing changed",
        "TOLD_CONTEXT: document:hash 3, document:unresolved 1",
    ]


def _ctx(sentences: list[ToldSentence], admitted: frozenset[str] = frozenset()) -> Any:
    from particles.ingest.told import ToldContext

    ctx = ToldContext(
        sentences=sentences,
        environment_paths=(),
        ladder=told_ladder(admitted=admitted),
        containment=0.8,
    )
    ctx.index()
    return ctx


def test_an_admitted_pair_is_not_hidden_by_an_earlier_shadow_pair() -> None:
    from particles.ingest.told import read_candidate

    claim = "Every commit carries a DCO sign-off line."
    store = ToldSentence(
        "Every commit carries a DCO sign-off line for the hook.",
        TellerClass.STORE,
        "entry-belief",
    )
    doc = _doc(claim)
    reading = read_candidate(_ctx([store, doc], frozenset({"told-exact@1"})), claim)
    assert reading is not None and reading.admitted
    assert reading.sentence is doc
    # In shadow the nearest teller is the one recorded.
    shadow = read_candidate(_ctx([store, doc]), claim)
    assert shadow is not None and not shadow.admitted
    assert shadow.sentence is store


def test_an_import_keeps_the_told_keys_only_as_claims() -> None:
    from particles.interchange.store import _claimed_routing

    forged = _particle(
        "Never push to main.",
        props={**told_properties(_doc("x"), "told-exact@1"), "keep": "me"},
    )
    claimed = _claimed_routing(forged)
    assert claimed is not None
    assert not is_told(claimed)
    assert "extraction:told_by" not in claimed
    assert claimed["keep"] == "me"
    assert any(k.endswith("extraction:told_by") for k in claimed)
    assert _claimed_routing(_particle("Never push to main.")) is None


def test_a_loaded_file_resolves_only_to_an_entry_in_view() -> None:
    import json as _json

    from particles.ingest.told import _in_view

    mine = frozenset({"alpha"})
    assert _in_view(_json.dumps([]), mine)  # a global entry
    assert _in_view(_json.dumps(["project:alpha"]), mine)
    assert not _in_view(_json.dumps(["project:beta"]), mine)
    assert not _in_view(_json.dumps(["claude-code"]), mine)  # unattributed
    assert not _in_view(_json.dumps(["project:alpha"]), frozenset())
