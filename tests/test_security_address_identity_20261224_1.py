# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""A network address is one source, whoever else serves its bytes.

Security review 2026-12-24-1, RE7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from particles.core.schema import FetchPolicy, Mutability, SourceType, WarcRecordType
from particles.corpus import deposit as dep
from particles.corpus.store import get_entry

BODY = "The bridge opens in May.\n"
FIRST, SECOND = "https://mirror.example/a", "https://publisher.example/a"


@pytest.fixture(autouse=True)
def served(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake(_client: Any, url: str, *_a: Any, **_k: Any) -> httpx.Response:
        return httpx.Response(
            200,
            content=BODY.encode(),
            headers={"content-type": "text/plain"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(dep, "get_capped", fake)
    monkeypatch.setattr("particles.url_safety.validate_fetch_url", lambda url: None)


async def _by_url(session: Any, url: str) -> str:
    return (await dep.deposit_url(session, url, deposited_by="operator"))[0]


async def _by_write(session: Any, url: str) -> str:
    """The seam every importer's deposit ends in."""
    raw = BODY.encode()
    digest = dep.sha256(raw)
    entry_id, _ = await dep.write_entry_and_snapshot(
        session,
        uri_r=url,
        source_type=SourceType.WEB_PAGE,
        mutability=Mutability.MUTABLE,
        fetch_policy=FetchPolicy.LAZY,
        content=raw,
        content_hash=digest,
        archive_path=dep.save_blob(raw, digest),
        deposited_by="operator",
        tags=[],
        warc_record_type=WarcRecordType.RESPONSE,
    )
    return entry_id


async def _by_text(session: Any, _tmp: Path) -> str:
    return (await dep.deposit_text(session, BODY, deposited_by="operator"))[0]


async def _by_file(session: Any, tmp: Path) -> str:
    path = tmp / "copy.txt"
    path.write_text(BODY, encoding="utf-8")
    return (await dep.deposit_file(session, path, deposited_by="operator"))[0]


@pytest.mark.parametrize("confined", [False, True])
@pytest.mark.parametrize("deposit", [_by_url, _by_write])
async def test_two_addresses_are_two_entries(db_session: Any, deposit: Any, confined: bool) -> None:
    import contextlib

    with dep.own_entries_only_for("operator") if confined else contextlib.nullcontext():
        ids = [await deposit(db_session, url) for url in (FIRST, SECOND, FIRST, SECOND)]
    assert ids[:2] == ids[2:] and ids[0] != ids[1]
    for entry_id, url in zip(ids[:2], (FIRST, SECOND), strict=True):
        entry = await get_entry(db_session, entry_id)
        assert entry is not None and entry.uri_r == url


@pytest.mark.parametrize("web_first", [True, False])
@pytest.mark.parametrize("confined", [False, True])
@pytest.mark.parametrize("local", [_by_text, _by_file])
async def test_a_local_copy_and_a_page_are_two_entries(
    db_session: Any, tmp_path: Path, local: Any, web_first: bool, confined: bool
) -> None:
    import contextlib

    with dep.own_entries_only_for("operator") if confined else contextlib.nullcontext():
        if web_first:
            page = await _by_url(db_session, FIRST)
            copy = await local(db_session, tmp_path)
        else:
            copy = await local(db_session, tmp_path)
            page = await _by_url(db_session, FIRST)
        assert copy != page
        # A repeat finds its own entry; the page beside it does not hide it.
        assert await local(db_session, tmp_path) == copy
        assert await _by_url(db_session, FIRST) == page


async def test_a_moved_file_still_joins_its_entry(db_session: Any, tmp_path: Path) -> None:
    first = await _by_file(db_session, tmp_path)
    moved = tmp_path / "moved.txt"
    (tmp_path / "copy.txt").rename(moved)
    second, _ = await dep.deposit_file(db_session, moved, deposited_by="operator")
    assert second == first
