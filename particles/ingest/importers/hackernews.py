# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Hacker News importer (Engine layer; moved from particles.extraction.hackernews).

Accepts ``news.ycombinator.com/item?id=N`` and the raw Firebase API URL
``hacker-news.firebaseio.com/v0/item/N.json``. Walks the comment tree via the
public Firebase API and stores the assembled JSON blob (story + comments) as a
single corpus entry of source type ``HACKERNEWS_THREAD``. The Client-safe
parsing helpers and constants stay in ``particles.extraction.hackernews``.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from particles.config import get_config
from particles.corpus.fetch import FetchedSource
from particles.extraction.hackernews import (
    SOURCE_TYPE,
    _fetch_thread,
    _get_story,
    _parse_item_id,
)
from particles.ingest.importers._author import author_id_for

log = logging.getLogger(__name__)


class HackerNewsImporter:
    """Fetch an HN thread via the Firebase API and store it as HACKERNEWS_THREAD."""

    # HN stories with a ``url`` field are link-shaped — the
    # primary URL is the substance, the HN page is title + score +
    # comments. Ask-HN / text-only / Tell-HN have no ``url`` and
    # ``primary_url`` returns None for them.
    DEFAULT_FOLLOW_POST_LINKS: bool = True
    DEFAULT_FOLLOW_COMMENT_LINKS: bool = False

    def accepts_url(self, url: str) -> bool:
        return _parse_item_id(url) is not None

    def primary_url(self, content: bytes) -> str | None:
        """Return the HN story's external URL, or None for Ask-HN / text posts.

        HN's Firebase API gives stories an optional ``url`` field; we
        cache that under ``story.url`` in the importer-shaped JSON
        blob. Ask-HN and Tell-HN (and any text-only submission) omit
        the field entirely.
        """
        try:
            data = json.loads(content)
        except (ValueError, RecursionError):
            # RecursionError: a body nested past the decoder's depth
            # (security review 2026-10-30, AB17).
            return None
        story = _get_story(data)
        if not story:
            return None
        url = story.get("url")
        if not isinstance(url, str) or not url:
            return None
        return url

    async def refetch(self, uri_r: str) -> FetchedSource:
        """Fetch the thread again for ``particles corpus refresh``.

        The URI-R is the HN item page, while the stored blob is the story and
        comment tree assembled from the Firebase API.
        """
        item_id = _parse_item_id(uri_r)
        if item_id is None:
            raise ValueError(f"Not a recognised Hacker News URL: {uri_r}")
        return _read_payload(await _fetch_payload(item_id))

    async def deposit(
        self,
        session: AsyncSession,
        url: str,
        deposited_by: str,
        tags: list[str],
    ) -> tuple[str, str]:
        from particles.core.schema import FetchPolicy, Mutability, WarcRecordType
        from particles.corpus.deposit import save_blob, sha256, write_entry_and_snapshot

        item_id = _parse_item_id(url)
        if item_id is None:
            raise ValueError(f"Not a recognised Hacker News URL: {url}")

        # Canonical URL is the human-facing item URL — operators searching
        # the corpus by URL paste from their browser, not from the API.
        canonical = f"https://news.ycombinator.com/item?id={item_id}"
        payload = await _fetch_payload(item_id)
        fetched = _read_payload(payload)
        content = fetched.content
        content_hash = sha256(content)
        archive_path = save_blob(content, content_hash)

        log.info(
            "Deposited Hacker News thread %s (%d bytes, author=%s, published=%s, comments=%d)",
            canonical,
            len(content),
            fetched.author_id,
            fetched.content_published_at,
            len(payload["comments"]),
        )
        return await write_entry_and_snapshot(
            session=session,
            uri_r=canonical,
            source_type=SOURCE_TYPE,
            mutability=Mutability.MUTABLE,
            fetch_policy=FetchPolicy.LAZY,
            content=content,
            content_hash=content_hash,
            archive_path=archive_path,
            deposited_by=deposited_by,
            tags=tags,
            warc_record_type=WarcRecordType.RESPONSE,
            author_id=fetched.author_id,
            content_published_at=fetched.content_published_at,
        )


async def _fetch_payload(item_id: int) -> dict[str, Any]:
    """The story and its comment tree, capped at ``hackernews.max_comments``."""
    from particles.http import particles_client

    async with particles_client() as client:
        return await _fetch_thread(client, item_id, get_config().hackernews.max_comments)


def _read_payload(payload: dict[str, Any]) -> FetchedSource:
    """The stored bytes, with the story's author and time."""
    story = payload["story"]
    author_id = author_id_for("hn", story.get("by"))
    published: datetime | None = None
    ts = story.get("time")
    if isinstance(ts, (int, float)):
        published = datetime.fromtimestamp(float(ts), tz=UTC)
    return FetchedSource(_serialise(payload), author_id, published)


def _serialise(payload: dict[str, Any]) -> bytes:
    """Key-sorted bytes, so an unchanged thread re-fetches to the same hash."""
    return json.dumps(payload, sort_keys=True).encode("utf-8")
