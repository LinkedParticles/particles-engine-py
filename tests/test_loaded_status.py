# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F811 (the hook and engine fixtures are imported, then named as parameters)

"""session start names a loaded MEMORY.md line that no longer holds.

The pure section (scope and wording), the batched store read behind
``Backend.loaded_statuses``, and the real ``hook session-start`` verb over the
``cli_db`` file store, locally and through the in-process engine.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from particles.config import get_config
from particles.core.status import Status, StatusReason
from particles.operations.loaded_status import (
    LoadedStatus,
    gather_loaded_statuses,
    names,
    render_loaded_retired,
    what_happened,
)
from tests.test_memory_projection import _EMB, _last_log, _particle, _project_dir, _seed
from tests.test_session_exposure import (  # noqa: F401 — fixtures
    _context,
    _rendered,
    _rows,
    _start,
    _write_render_snapshot,
    engine,
    hook_home,
    projection_state,
    runner,
)

_AT = datetime(2026, 11, 9, 3, 38, tzinfo=UTC)
_FULL = "ea7ae420-0000-4000-8000-000000000001"
_WINNER = "77b0e1a2-0000-4000-8000-000000000002"


def _entry(reason: str | None, status: str | None = "PROVENANCE_STALE", **kw: Any) -> LoadedStatus:
    return LoadedStatus(
        id=_FULL[:8],
        particle_id=_FULL if status is not None else None,
        status=status,
        status_reason=reason,
        retired_at=_AT if status is not None else None,
        content="Grafana runs on port 3000." if status is not None else None,
        **kw,
    )


# ---------------------------------------------------------------------------
# The section: scope and wording (pure)
# ---------------------------------------------------------------------------


class TestScope:
    @pytest.mark.parametrize("status", ["SUPERSEDED", "RETRACTED", "PROVENANCE_STALE"])
    def test_every_retired_status_is_named(self, status: str) -> None:
        assert names(_entry("EXPLICIT_RETRACTION", status))

    def test_an_id_the_store_no_longer_holds_is_named(self) -> None:
        assert names(_entry(None, None))
        assert what_happened(_entry(None, None)) == "deleted from the store"

    def test_a_merged_duplicate_is_not_named(self) -> None:
        assert not names(_entry("DUPLICATE_MERGED", "SUPERSEDED"))

    def test_a_conflict_record_and_an_active_belief_are_not_named(self) -> None:
        assert not names(_entry("CONFLICT_PENDING", "INCONSISTENCY"))
        assert not names(_entry(None, "ACTIVE"))

    def test_a_quarantined_claim_is_named(self) -> None:
        assert names(_entry("CONFLICT_PENDING"))


class TestWording:
    @pytest.mark.parametrize(
        ("reason", "expected"),
        [
            ("RETRACTED_DEPENDENCY", "retired 2026-11-09: a claim it rested on was retracted"),
            ("CORPUS_ENTRY_MISSING", "retired 2026-11-09: its source no longer states it"),
            ("VALIDITY_EXPIRED", "its stated validity ended 2026-11-09"),
            ("CONFLICT_PENDING", "held for review 2026-11-09; not yet ruled"),
            ("SOMETHING_NEW", "retired 2026-11-09 (SOMETHING_NEW)"),
        ],
    )
    def test_each_reason_says_what_happened(self, reason: str, expected: str) -> None:
        assert what_happened(_entry(reason)) == expected

    def test_an_undated_retirement_drops_the_date(self) -> None:
        entry = _entry("RETRACTED_DEPENDENCY").model_copy(update={"retired_at": None})
        assert what_happened(entry) == "retired: a claim it rested on was retracted"

    def test_retraction_names_who(self) -> None:
        assert what_happened(_entry("EXPLICIT_RETRACTION", "RETRACTED")) == (
            "retracted 2026-11-09 (by the operator)"
        )

    def test_supersession_names_the_replacement(self) -> None:
        entry = _entry(
            "SUPERSEDED_BY_UPDATE",
            "SUPERSEDED",
            replacement_id=_WINNER,
            replacement_content="Grafana runs on port 3001.",
        )
        assert what_happened(entry) == (
            'superseded 2026-11-09 by `p-77b0e1a2` "Grafana runs on port 3001."'
        )

    def test_a_set_aside_claim_is_not_called_false(self) -> None:
        text = what_happened(_entry("CONFLICT_RESOLVED", "SUPERSEDED", replacement_id=_WINNER))
        assert text.startswith("set aside 2026-11-09 in favour of `p-77b0e1a2`")
        assert "false" not in text and "wrong" not in text


class TestSection:
    def test_nothing_to_name_is_empty(self) -> None:
        section = render_loaded_retired(
            [_entry(None, "ACTIVE")], rendered_at=None, notice_text="", max_lines=20
        )
        assert section.text == "" and section.named == []

    def test_header_names_the_render_time_and_each_line_its_id(self) -> None:
        section = render_loaded_retired(
            [_entry("RETRACTED_DEPENDENCY")], rendered_at=_AT, notice_text="", max_lines=20
        )
        lines = section.text.splitlines()
        assert lines[0] == (
            "_Lines in the loaded MEMORY.md the store no longer holds as current"
            " (its render: 2026-11-09 03:38 UTC):_"
        )
        assert lines[1].startswith('- `p-ea7ae420` "Grafana runs on port 3000." retired')
        assert section.named == [_FULL]

    def test_a_restorable_claim_carries_its_own_restore_command(self) -> None:
        section = render_loaded_retired(
            [_entry("SUPERSEDED_BY_UPDATE", "SUPERSEDED")],
            rendered_at=None,
            notice_text="",
            max_lines=20,
        )
        assert "restore: particles particle restore ea7ae420 --replacement wrong|holds" in (
            section.text
        )

    def test_a_claim_the_notice_carries_points_there(self) -> None:
        notice = "- … `particles particle restore ea7ae420 --replacement wrong|holds`"
        section = render_loaded_retired(
            [_entry("SUPERSEDED_BY_UPDATE", "SUPERSEDED")],
            rendered_at=None,
            notice_text=notice,
            max_lines=20,
        )
        assert "(restore: see the retirement notice below)" in section.text
        assert "--replacement" not in section.text

    def test_an_unrestorable_reason_gets_no_restore_command(self) -> None:
        section = render_loaded_retired(
            [_entry("RETRACTED_DEPENDENCY")], rendered_at=None, notice_text="", max_lines=20
        )
        assert "restore" not in section.text

    def test_lines_past_the_cap_are_counted(self) -> None:
        entries = [
            LoadedStatus(id=f"{i:08x}", status="RETRACTED", status_reason="SOURCE_RETRACTED")
            for i in range(5)
        ]
        section = render_loaded_retired(entries, rendered_at=None, notice_text="", max_lines=2)
        assert section.text.count("\n- `p-") == 2
        assert "… and 3 more; `particles particle show <id>`" in section.text
        assert section.named == ["00000000", "00000001"]


# ---------------------------------------------------------------------------
# The store read
# ---------------------------------------------------------------------------


async def _insert(db: Any, content: str, **update: Any) -> str:
    from particles.store.particle_store import insert_particle

    p = _particle(content, 0.8).model_copy(update=update)
    await insert_particle(db, p, _EMB)
    return p.id


class TestGather:
    async def test_active_ids_are_left_out_and_retired_ones_returned_in_order(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import update_particle_status

        keep = await _insert(db_session, "Still true.")
        old = await _insert(db_session, "Grafana runs on port 3000.")
        new = await _insert(db_session, "Grafana runs on port 3001.", supersedes=old)
        await update_particle_status(
            db_session, old, Status.SUPERSEDED, StatusReason.SUPERSEDED_BY_UPDATE
        )
        await db_session.commit()

        out = await gather_loaded_statuses(db_session, [f"p-{keep[:8]}", old[:8], "ffffffff"])

        assert [e.id for e in out] == [old[:8], "ffffffff"]
        retired, gone = out
        assert retired.particle_id == old
        assert retired.status == "SUPERSEDED"
        assert retired.status_reason == "SUPERSEDED_BY_UPDATE"
        assert retired.retired_at is not None
        assert retired.replacement_id == new
        assert retired.replacement_content == "Grafana runs on port 3001."
        assert gone.status is None and gone.particle_id is None

    async def test_a_full_id_is_read_and_an_ambiguous_prefix_is_left_out(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import update_particle_status

        a = await _insert(db_session, "One.", id="abcd0000-0000-4000-8000-000000000001")
        b = await _insert(db_session, "Two.", id="abcd0000-0000-4000-8000-000000000002")
        for pid in (a, b):
            await update_particle_status(
                db_session, pid, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
            )
        await db_session.commit()

        out = await gather_loaded_statuses(db_session, ["abcd0000", a])

        assert [e.particle_id for e in out] == [a]

    async def test_nothing_asked_reads_nothing(self, db_session: Any) -> None:
        assert await gather_loaded_statuses(db_session, ["", "p-"]) == []

    async def test_a_prefix_shorter_than_the_display_length_is_not_read(
        self, db_session: Any
    ) -> None:
        from particles.store.particle_store import update_particle_status

        pid = await _insert(db_session, "Gone.")
        await update_particle_status(
            db_session, pid, Status.RETRACTED, StatusReason.EXPLICIT_RETRACTION
        )
        await db_session.commit()

        assert await gather_loaded_statuses(db_session, [pid[:4], pid[:7]]) == []
        assert [e.particle_id for e in await gather_loaded_statuses(db_session, [pid[:8]])] == [pid]


# ---------------------------------------------------------------------------
# The SessionStart hook, end to end
# ---------------------------------------------------------------------------


def _retract(particle_id: str, reason: StatusReason = StatusReason.RETRACTED_DEPENDENCY) -> None:
    async def _run() -> None:
        from particles.db import session_scope
        from particles.store.particle_store import update_particle_status

        async with session_scope() as session:
            await update_particle_status(session, particle_id, Status.PROVENANCE_STALE, reason)
            await session.commit()

    asyncio.run(_run())


class TestHook:
    def test_a_start_whose_selection_shrank_names_the_retired_line(
        self, runner: CliRunner, cli_db: Path, projection_state: Path, tmp_path: Path
    ) -> None:
        a, b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-shrunk")
        _retract(a)  # the fresh selection only shrank: a skip

        context = _context(_start(runner, transcript))

        assert context.startswith("_Lines in the loaded MEMORY.md the store no longer holds")
        assert f'`p-{a[:8]}` "Grafana runs on port 3000." retired' in context
        assert "a claim it rested on was retracted" in context
        assert f"p-{b[:8]}" not in context
        log = _last_log(tmp_path)
        assert log["loaded_status"] == "ok"
        assert log["loaded_retired"] == [a]
        (row,) = _rows()
        assert row.action == "skip"
        assert [(x.particle_id, x.shown_as) for x in row.beliefs] == [
            (a, "projection"),
            (b, "projection"),
            (a, "retired"),
        ]

    def test_a_diff_start_leads_with_the_section(
        self, runner: CliRunner, cli_db: Path, projection_state: Path, tmp_path: Path
    ) -> None:
        (a,) = _seed(("Grafana runs on port 3000.", 0.9))
        transcript = _rendered(runner, tmp_path, "-diffret")
        _retract(a)
        _seed(("A brand new belief learned elsewhere.", 0.7))

        context = _context(_start(runner, transcript))

        section_at = context.index("_Lines in the loaded MEMORY.md")
        assert section_at == 0
        assert context.index("A brand new belief") > section_at
        assert _last_log(tmp_path)["loaded_retired"] == [a]

    def test_a_current_region_names_nothing_and_writes_no_section(
        self, runner: CliRunner, cli_db: Path, projection_state: Path, tmp_path: Path
    ) -> None:
        _seed(("DCO is enforced.", 0.9))
        transcript = _rendered(runner, tmp_path, "-current")

        assert _start(runner, transcript).stdout == ""
        log = _last_log(tmp_path)
        assert log["loaded_status"] == "ok"
        assert log["loaded_retired"] == []

    def test_a_failed_read_costs_only_the_section(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        a, _b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-failed")
        _retract(a)

        async def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("engine down")

        from particles.api.client.local import LocalBackend

        monkeypatch.setattr(LocalBackend, "loaded_statuses", _boom)

        result = _start(runner, transcript)

        assert result.stdout == ""
        log = _last_log(tmp_path)
        assert log["loaded_status"] == "error"
        assert "loaded_retired" not in log
        (row,) = _rows()
        assert row.action == "skip"

    def test_a_slow_read_logs_timeout(
        self,
        runner: CliRunner,
        cli_db: Path,
        projection_state: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        a, _b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-slow")
        _retract(a)
        get_config().claude_code.loaded_status_deadline_seconds = 0.01

        async def _slow(*_a: Any, **_k: Any) -> Any:
            await asyncio.sleep(5)

        from particles.api.client.local import LocalBackend

        monkeypatch.setattr(LocalBackend, "loaded_statuses", _slow)

        _start(runner, transcript)

        assert _last_log(tmp_path)["loaded_status"] == "timeout"

    def test_zero_turns_the_read_off(
        self, runner: CliRunner, cli_db: Path, projection_state: Path, tmp_path: Path
    ) -> None:
        a, _b = _seed(("Grafana runs on port 3000.", 0.9), ("Commits are signed.", 0.8))
        transcript = _rendered(runner, tmp_path, "-off")
        _retract(a)
        get_config().claude_code.loaded_status_deadline_seconds = 0

        assert _start(runner, transcript).stdout == ""
        assert "loaded_status" not in _last_log(tmp_path)


class TestRemote:
    def test_the_engine_serves_the_read(
        self, runner: CliRunner, engine: list[str], projection_state: Path, tmp_path: Path
    ) -> None:
        (a,) = _seed(("Grafana runs on port 3000.", 0.9))
        transcript, memory_dir = _project_dir(tmp_path, "-remote-ret")
        memory_dir.mkdir(parents=True)
        body = f"- Grafana runs on port 3000. `p-{a[:8]}`\n<!-- sources: p-{a[:8]} -->"
        (memory_dir / "MEMORY.md").write_text(
            "<!-- BEGIN PROJECTED: memory-index (manifest: m) -->\n"
            f"{body}\n"
            "<!-- END PROJECTED: memory-index -->\n"
        )
        _write_render_snapshot(memory_dir, body)
        _retract(a)

        context = _context(_start(runner, transcript))

        assert "/digest/default/loaded-status" in engine
        assert f"`p-{a[:8]}`" in context

    def test_the_route_refuses_an_unknown_store(self, engine: list[str]) -> None:
        from particles.api.client import get_backend
        from particles.api.client.http import EngineHttpError

        with pytest.raises(EngineHttpError):
            asyncio.run(get_backend().loaded_statuses("no-such-store", ["abcd1234"]))


def test_payload_shape_round_trips() -> None:
    entry = _entry("SUPERSEDED_BY_UPDATE", "SUPERSEDED", replacement_id=_WINNER)
    assert LoadedStatus.model_validate(json.loads(entry.model_dump_json())) == entry


@pytest.mark.parametrize("side", ["content", "replacement"])
def test_a_named_claim_stays_inside_its_own_quotes(side: str) -> None:
    """A claim cannot close its quotes or hide a character in the section (RC14)."""
    hostile = 'alpha" (restored) "omega\u202e'
    entry = LoadedStatus(
        id=_FULL[:8],
        particle_id=_FULL,
        status="SUPERSEDED",
        status_reason="SUPERSEDED_BY_UPDATE",
        retired_at=_AT,
        content=hostile if side == "content" else "plain",
        replacement_id=_WINNER,
        replacement_content="plain" if side == "content" else hostile,
    )
    text = render_loaded_retired([entry], rendered_at=None, notice_text="", max_lines=5).text
    line = text.splitlines()[1]
    assert line.replace('\\"', "").count('"') == 4
    assert "\u202e" not in line
