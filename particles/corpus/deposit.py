# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""§9.1 Deposit operation — write a source to the corpus.

Deposit is intentionally trivial and carries no extraction cost.
Any agent or user can deposit at any time without schema knowledge.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import mimetypes
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import yaml
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from particles import egress
from particles.config import get_config, resolve_store_adjacent_path
from particles.core import bounded_yaml
from particles.core.observer_scope import (
    REFERENCE_MARKER,
    classify_entry,
    project_keys,
    project_tag,
)
from particles.core.schema import (
    CorpusEntry,
    ExtractionStatus,
    FetchPolicy,
    Mutability,
    Snapshot,
    SourceType,
    WarcRecordType,
)
from particles.corpus.blob_io import BlobRefused, read_blob, write_blob
from particles.corpus.deposit_role import stamp_entry, stamp_entry_id
from particles.corpus.harvest_marks import (
    HARNESS_SOURCES,
    HARVEST_DEPOSITORS,
    REFRESH_MASKED_TAGS,
    RULE_FILE_TAG,
    strip_reserved_tags,
)
from particles.corpus.local_read import read_local_file, within
from particles.corpus.metering import PendingExtractionsFull, meter_deposit
from particles.corpus.origin import (
    claim_named_entry,
    entry_origin,
    foreign_origin,
    stamp_new_entry,
)
from particles.corpus.store import (
    CorpusEntryRow,
    SnapshotRow,
    add_entry_tags,
    get_entry_by_content_hash,
    get_entry_by_uri,
    get_latest_snapshot,
    get_own_entry_by_content_hash,
    get_snapshot,
    is_network_address,
    list_snapshots_for_entry,
)
from particles.db import _open_sqlite_transaction, write_transaction
from particles.extraction.general import sniff_image_media_type
from particles.extraction.rdf import RDF_CONTENT_TYPES, RDF_SUFFIXES
from particles.http import get_capped, particles_client, withhold_service_credentials
from particles.observability import traced
from particles.url_safety import is_network_uri

log = logging.getLogger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")

#: True inside :func:`writes_committed_under_lock` and outside any write unit.
_LOCK_EACH_WRITE: ContextVar[bool] = ContextVar("particles_deposit_lock_each_write", default=False)


@contextlib.contextmanager
def writes_committed_under_lock() -> Iterator[None]:
    """Commit each write unit of a deposit under the store's writer lock.

    For a caller that holds no writer lock across a deposit that fetches (the
    HTTP URL route): the fetches run unlocked, and each write unit (an entry
    and its snapshot, a follow edge, the mention reconciliation) takes the
    lock and commits before releasing it, so the lock is never held across a
    fetch (security review 2026-10-25-2, R4). Outside the block a deposit
    writes on the caller's session and the caller commits, as before.
    """
    token = _LOCK_EACH_WRITE.set(True)
    try:
        yield
    finally:
        _LOCK_EACH_WRITE.reset(token)


@contextlib.asynccontextmanager
async def _write_unit(session: AsyncSession) -> AsyncIterator[None]:
    """One write unit: under :func:`writes_committed_under_lock`, locked and committed."""
    if not _LOCK_EACH_WRITE.get():
        yield
        return
    # A unit nested in another (a follow's entry inside its edge) joins it: the
    # writer lock is not re-entrant.
    token = _LOCK_EACH_WRITE.set(False)
    try:
        async with write_transaction(session):
            yield
    finally:
        _LOCK_EACH_WRITE.reset(token)


def _in_write_unit(fn: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """Run ``fn``, whose ``session`` argument is first or named, as one write unit."""

    @functools.wraps(fn)
    async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        session = kwargs.get("session", args[0] if args else None)
        assert isinstance(session, AsyncSession)
        async with _write_unit(session):
            return await fn(*args, **kwargs)

    return wrapper


# A blob is content-addressed by its SHA-256 hex digest. Every internal caller
# passes an internally-computed digest, but ``content_hash`` is interpolated
# straight into the on-disk path (``hash[:2]/hash``); a future "fetch blob by
# hash" caller passing attacker-controlled input could otherwise traverse out of
# the blob store. Validate the charset up front (defence-in-depth; a real digest
# always passes, so this is non-breaking).
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def blob_path(content_hash: str, *, blob_dir: Path | None = None) -> Path:
    """Resolved on-disk location for a content-addressed blob.

    ``<blob_dir>/<hh>/<hash>``, where ``blob_dir`` is resolved store-adjacent
    per policy. Public because the layout is the shared contract between the
    writer here and the readers that audit it — ``blob_health`` and
    ``blob_fsck`` must look exactly where extraction will look, not at a second
    guess at the same rule.

    ``blob_dir``, when given, replaces the configured directory: the audit of a
    store copy (``db backup``) looks in the copy's own blob directory.

    Raises:
        ValueError: If ``content_hash`` is not a 64-char lowercase hex digest.
    """
    if not _SHA256_HEX_RE.match(content_hash):
        raise ValueError(
            f"content_hash must be a 64-char lowercase SHA-256 hex digest, got {content_hash!r}"
        )
    # Store-adjacent: a relative blob_dir anchors to the store, not to cwd—
    # otherwise an absolute DATABASE_URL plus the relative default
    # scatters blobs across whichever directory each process ran in.
    if blob_dir is None:
        blob_dir = resolve_store_adjacent_path(get_config().storage.blob_dir)
    return blob_dir / content_hash[:2] / content_hash


def save_blob(content: bytes, content_hash: str) -> str:
    """Write bytes to the content-addressed blob store; return the file path.

    The write never follows a symlink out of the blob directory (security
    review 2026-10-25, Q4; :mod:`particles.corpus.blob_io`).

    Raises:
        BlobRefused: a symlink or non-regular file on the blob's path.
    """
    path = blob_path(content_hash)
    return str(write_blob(path.parent.parent, content_hash, content))


def sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest of data."""
    return hashlib.sha256(data).hexdigest()


#: The ``content_hash`` of an ``ABSENT`` record: the SHA-256 of the empty body.
#: Content-hash lookups read ``RESPONSE`` rows only, so it
#: never deduplicates an empty file.
EMPTY_BODY_SHA256 = sha256(b"")


def _detect_source_type(
    uri_r: str | None,
    content_type: str | None,
    path: Path | None,
) -> SourceType:
    if path is not None:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return SourceType.PDF
        if suffix in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
            # standalone image → vision extraction.
            return SourceType.IMAGE
        if suffix == ".csv":
            return SourceType.CSV
        if suffix in (".md", ".markdown"):
            return SourceType.LOCAL_MARKDOWN
        if suffix == ".py":
            # a lone .py routes to the symbol-aware extractor too,
            # not just the bulk `import project` verb.
            return SourceType.PYTHON_SOURCE
        if suffix in RDF_SUFFIXES:
            # one source type for every RDF syntax. Note ``.json`` is
            # deliberately absent — a bare .json is contended (taxonomy /
            # trust-lens definitions) and this SDK's own interchange
            # bundles carry an @context, so an @context shape sniff would
            # hijack a store export into the RDF path. `.jsonld` or an explicit
            # --source-type is the contract.
            return SourceType.RDF_GRAPH
    if content_type:
        # Checked before the generic families below: `application/ld+json`
        # would otherwise never be reached by a JSON-shaped fallback.
        if any(ct in content_type for ct in RDF_CONTENT_TYPES):
            return SourceType.RDF_GRAPH
        if "pdf" in content_type:
            return SourceType.PDF
        if content_type.startswith("image/"):
            return SourceType.IMAGE
        if "csv" in content_type or "spreadsheet" in content_type:
            return SourceType.CSV
    if uri_r and any(uri_r.startswith(p) for p in ("http://", "https://")):
        return SourceType.WEB_PAGE
    return SourceType.LOCAL_FILE


# The largest file whose JSON shape is sniffed for a self-declared source type.
# A policy document (taxonomy, trust lens, vocabulary) is a hand-authored file
# far below this; a larger one is an ordinary file unless the operator names its
# type. Parsing builds the whole document at many bytes per input byte, and the
# HTTP upload route sniffs every agent upload (security review 2026-10-30-2, AC2).
_SNIFF_MAX_BYTES = 1024 * 1024


def _sniffed_json(content: bytes) -> Any:
    """``content`` parsed as JSON for a type sniff, or ``None`` when it is not sniffable.

    Over ``_SNIFF_MAX_BYTES``, malformed, or nested past the decoder's depth
    (``RecursionError``), the content is an ordinary file, never an error.
    """
    if len(content) > _SNIFF_MAX_BYTES:
        return None
    try:
        return json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return None


def _taxonomy_shape(data: Any) -> bool:
    """Whether sniffed JSON is shaped as a TaxonomyDefinition.

    Detection is shape-only: top-level object with ``name``, ``version``,
    and a ``tags`` list. The full Pydantic validation happens later in
    the TaxonomyExtractor — bad JSON that passes this check still produces
    an extraction failure, not a wrong source-type stamp.
    """
    return (
        isinstance(data, dict)
        and isinstance(data.get("name"), str)
        and isinstance(data.get("version"), str)
        and isinstance(data.get("tags"), list)
    )


def _trust_lens_shape(data: Any) -> bool:
    """Whether sniffed JSON declares itself a TrustLensDefinition.

    Detection keys on the explicit ``"kind"`` sentinel the artifact carries;
    full Pydantic validation happens later in the TrustLensExtractor.
    """
    return isinstance(data, dict) and data.get("kind") == "TrustLensDefinition"


def _vocabulary_shape(data: Any) -> bool:
    """Whether sniffed JSON declares itself a vocabulary document.

    Detection keys on the JSON-LD ``@type`` the document carries; full
    validation happens when the vocabulary sink materialises it. Checked before
    the RDF suffixes, so a ``.jsonld`` vocabulary is not read as an RDF graph.
    """
    if not isinstance(data, dict):
        return False
    types = data.get("@type")
    if isinstance(types, str):
        types = [types]
    return isinstance(types, list) and "ppx:VocabularyDocument" in types


# Leading Markdown heading / list / block-quote markers stripped before a line
# is tested as a standalone date (so `# 2026-03-15` and `- 2026-03-15` match).
_LEADING_MARKER_RE = re.compile(r"^[\s>#*\-+]+")
# An optional `Date:` / `Dated -` label prefix on the date line.
_DATE_LABEL_RE = re.compile(r"^dated?\s*[:\-]\s*", re.IGNORECASE)


def _parse_date_line(line: str) -> datetime | None:
    """A line that is *wholly* a date → its midnight-UTC datetime, else ``None``.

    Strips leading Markdown heading / list / block-quote markers and an optional
    ``Date:`` label, then attempts to parse the remainder **wholly** against
    ``deposit_date.formats``. A date sitting inside prose does not match —
    ``strptime`` rejects trailing text — which keeps false positives near zero.

    This is the boundary primitive shared leading-date capture
    (:func:`_detect_leading_date`, which applies it to the first few lines) and
    the date-line splitter (:func:`split_file_by_date`, which applies it
    to every line). Sharing one primitive keeps the two date behaviours from
    drifting. It is pure (no store) and ungated by ``detect_leading_date`` — that
    config flag governs auto-detection on the normal deposit path, not this test.
    """
    candidate = _LEADING_MARKER_RE.sub("", line.strip())
    candidate = _DATE_LABEL_RE.sub("", candidate).strip()
    if not candidate:
        return None
    for fmt in get_config().deposit_date.formats:
        try:
            parsed = datetime.strptime(candidate, fmt)
        except ValueError:
            continue
        return parsed.replace(tzinfo=UTC)
    return None


# A Markdown heading line (``#`` to ``######`` then a space).
_HEADING_RE = re.compile(r"^\s*#{1,6}\s")
# A candidate date token: a run of digits and date separators, bounded by
# non-digits. Whether it is a date is decided by parsing it against
# ``deposit_date.formats``, so the pattern only proposes.
_DATE_TOKEN_RE = re.compile(r"(?<!\d)\d[\d./\-]*\d(?!\d)")


def stated_date_line(line: str) -> datetime | None:
    """The date a line states, as midnight UTC, else ``None``.

    A line states a date when it is wholly a date (:func:`_parse_date_line`)
    or when it is a Markdown heading holding **exactly one** token
    that parses wholly against ``deposit_date.formats``
    (``# Session 11 (2026-10-08): work trip``). A heading with two dates, a
    first line that is not a heading, and a date in body prose state none.

    Pure. The splitter keeps :func:`_parse_date_line` alone, so its
    boundaries stay whole-line dates.
    """
    whole = _parse_date_line(line)
    if whole is not None:
        return whole
    if not _HEADING_RE.match(line):
        return None
    dates: list[datetime] = []
    for token in _DATE_TOKEN_RE.findall(line):
        for fmt in get_config().deposit_date.formats:
            try:
                dates.append(datetime.strptime(token, fmt).replace(tzinfo=UTC))
            except ValueError:
                continue
            break
    return dates[0] if len(dates) == 1 else None


def _detect_leading_date(content: bytes) -> datetime | None:
    """Return a date parsed from a standalone leading line of text content.

    Scans the first ``deposit_date.leading_date_scan_lines`` non-blank lines and
    returns the first :func:`_parse_date_line` hit as a midnight-UTC datetime, or
    ``None`` when leading-date detection is disabled, the content is not UTF-8
    text, or no line matches.
    """
    cfg = get_config().deposit_date
    if not cfg.detect_leading_date:
        return None
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return None

    scanned = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        scanned += 1
        if scanned > cfg.leading_date_scan_lines:
            break
        parsed = _parse_date_line(line)
        if parsed is not None:
            return parsed
    return None


def _segment_by_date_lines(text: str) -> list[tuple[datetime | None, str]]:
    """Segment ``text`` at standalone date-line boundaries.

    A **section** is a date line plus every following line up to (but excluding)
    the next date line; the date-line text is kept inside the section so it is
    self-describing. Any non-whitespace content *before* the first date line is
    returned as a leading **preamble** section with date ``None`` (a
    whitespace-only preamble is dropped, so leading blank lines do not become an
    empty entry). Only the first section can be dateless; every later section
    opens on a date line.

    Returns a list of ``(section_date, section_text)`` pairs in file order. A
    file with no date line yields a single ``(None, text)`` pair, which the
    caller treats as "not multi-entry."
    """
    sections: list[tuple[datetime | None, list[str]]] = []
    current_date: datetime | None = None
    current_lines: list[str] = []
    for raw in text.splitlines(keepends=True):
        parsed = _parse_date_line(raw.rstrip("\r\n"))
        if parsed is not None:
            if current_lines:
                sections.append((current_date, current_lines))
            current_date = parsed
            current_lines = [raw]
        else:
            current_lines.append(raw)
    if current_lines:
        sections.append((current_date, current_lines))

    joined = [(d, "".join(lines)) for d, lines in sections]
    # Drop a whitespace-only leading preamble (date None) — only the first
    # section can be dateless, so this checks index 0 alone.
    if joined and joined[0][0] is None and not joined[0][1].strip():
        joined = joined[1:]
    return joined


def _resolve_source_type(path: Path, content: bytes, override: str | None) -> str:
    """Resolve a local-file ``source_type`` (override › self-declared JSON › mime).

    Shared by :func:`deposit_file` and the splitter so every section of
    a split file inherits the same whole-file source-type detection.
    """
    if override is not None:
        return override
    # magic-byte image detection is authoritative — a PNG/JPEG is an
    # image regardless of file extension (or its absence).
    if sniff_image_media_type(content) is not None:
        return SourceType.IMAGE
    suffix = path.suffix.lower()
    if suffix in (".json", ".jsonld"):
        # Parsed once, within _SNIFF_MAX_BYTES, for all three shapes (AC2).
        data = _sniffed_json(content)
        if suffix == ".json" and _trust_lens_shape(data):
            return SourceType.TRUST_LENS_DEFINITION
        if _vocabulary_shape(data):
            return SourceType.VOCABULARY_DOCUMENT
        if suffix == ".json" and _taxonomy_shape(data):
            return SourceType.TAXONOMY_DEFINITION
    mime, _ = mimetypes.guess_type(str(path))
    return _detect_source_type(None, mime, path)


def resolve_upload_source_type(path: Path) -> str:
    """The ``source_type`` :func:`deposit_file` would record for ``path`` with no override.

    The engine's HTTP route reads it for an agent key, which may not name a type
    and may not deposit one of the policy types a file can self-declare
    (rule 4). Only the first ``_SNIFF_MAX_BYTES + 1`` bytes are read:
    the image sniff needs the magic bytes, and a longer file is too large for the
    JSON sniff, so the prefix resolves exactly as the whole file would. Blocking
    I/O: an async caller runs it in a worker thread.
    """
    with path.open("rb") as fh:
        prefix = fh.read(_SNIFF_MAX_BYTES + 1)
    return _resolve_source_type(path, prefix, None)


def _resolve_content_published_at(
    path: Path, content: bytes, override: datetime | None
) -> datetime | None:
    """Resolve ``content_published_at`` for a local-file deposit.

    Precedence, highest wins: an explicit operator ``override`` (the CLI
    ``--date``) › a leading date line in the content › the file mtime (when
    ``deposit_date.mtime_fallback`` is on). Returns ``None`` when none applies —
    today's behavior, so an undated deposit is unchanged.
    """
    if override is not None:
        return override
    # A date the file states about itself, or its mtime, is the file author's
    # to set. Neither may claim a moment after the deposit: a future date would
    # order the file after every later observation (security review N6).
    now = datetime.now(UTC)
    leading = _detect_leading_date(content)
    if leading is not None:
        return min(leading, now)
    if get_config().deposit_date.mtime_fallback:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        return min(datetime.fromtimestamp(mtime, tz=UTC), now)
    return None


@traced("deposit")
async def deposit_file(
    session: AsyncSession,
    path: Path,
    deposited_by: str = "operator",
    mutability: Mutability | None = None,
    fetch_policy: FetchPolicy | None = None,
    source_type: str | None = None,
    tags: list[str] | None = None,
    content_date: datetime | None = None,
    out_unchanged: list[bool] | None = None,
    identify_by_path: bool = False,
    walked_root: Path | None = None,
    untrusted_caller: bool = False,
) -> tuple[str, str]:
    """Deposit a local file into the corpus.

    Source type is auto-detected from file extension. Deduplication is by
    SHA-256 content hash; re-depositing the same file returns the existing entry
    and, when its bytes match the entry's latest snapshot, adds no snapshot and
    queues no extraction (see :func:`write_entry_and_snapshot`).

    ``content_published_at`` is captured at deposit time so an
    archival document is not stamped with the import date. Precedence (highest
    wins): an explicit ``content_date`` (the CLI ``--date``) › a leading date
    line in the content › the file mtime (see ``deposit_date`` config).
    ``deposit_vault`` routes through here, so vault files get the leading-date /
    mtime capture too (without the per-file ``--date`` override).

    Args:
        path: Absolute or relative path to the file.
        deposited_by: Agent ID recorded on the corpus entry.
        source_type: Override auto-detected source type.
        content_date: Explicit authorship date; overrides auto-detection.
        out_unchanged: When supplied, receives one bool: ``True`` when the
            deposit was skipped as unchanged.
        identify_by_path: Identify the file by its path alone, never attaching
            it to another path's entry by content hash. The vault walk passes
            it, so two notes with identical bytes are two sources;
            every other caller keeps content-hash dedup.
        walked_root: The folder a directory walk found ``path`` in. Given, the
            file is read without following a symlink and must resolve under
            this root, so a link planted in a vault or captures folder, or a
            parent swapped after the walk, deposits nothing (security review
            N24). An operator naming one file leaves it ``None``, and a link
            they name is followed.
        untrusted_caller: ``deposited_by`` is a string the caller chose (the
            HTTP upload route), so a content-hash match may not join or retype
            an entry the engine enrolled from its own disk (security review
            P19; see :func:`write_entry_and_snapshot`).

    The read refuses a pipe, a device, and a file over ``local_files.max_bytes``
    with :class:`~particles.corpus.local_read.LocalReadRefused`, an ``OSError``.

    Returns:
        Tuple of (entry_id, snapshot_id).
    """
    content = read_local_file(
        path,
        follow_symlinks=walked_root is None,
        max_bytes=get_config().local_files.max_bytes,
        allowed=within(walked_root) if walked_root is not None else None,
    ).content
    content_hash = sha256(content)
    archive_path = save_blob(content, content_hash)
    content_published_at = _resolve_content_published_at(path, content, content_date)

    source_type = _resolve_source_type(path, content, source_type)

    if mutability is None:
        mutability = Mutability.STABLE
    if fetch_policy is None:
        fetch_policy = FetchPolicy.NEVER

    return await write_entry_and_snapshot(
        session=session,
        uri_r=path.resolve().as_uri(),  # file:///abs/path for display & dedup
        source_type=source_type,
        mutability=mutability,
        fetch_policy=fetch_policy,
        content=content,
        content_hash=content_hash,
        archive_path=archive_path,
        deposited_by=deposited_by,
        tags=tags or [],
        warc_record_type=WarcRecordType.RESPONSE,
        content_published_at=content_published_at,
        content_date_explicit=content_date is not None,
        out_unchanged=out_unchanged,
        identified_by_uri=identify_by_path,
        untrusted_caller=untrusted_caller,
    )


async def split_file_by_date(
    session: AsyncSession,
    path: Path,
    deposited_by: str = "operator",
    mutability: Mutability | None = None,
    fetch_policy: FetchPolicy | None = None,
    source_type: str | None = None,
    tags: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Deposit a multi-entry local file as N corpus entries, split at date lines.

    Segments ``path`` at standalone date-line boundaries
    (:func:`_segment_by_date_lines`) and writes **one corpus entry per dated
    section**, each carrying its own ``content_published_at`` — closing the silent
    date loss that one-file-one-entry deposit suffers on a journal / changelog /
    daily-log that concatenates many dated entries. The mechanism is genre-neutral
    (a date on its own line starts a new record); the personal journal is the
    motivating instance, not a genre silo.

    Each section flows through the same :func:`write_entry_and_snapshot` as an
    ordinary deposit, so downstream extraction (including the ``--journal``
    extractor), date extraction and over-length chunking, §6.6
    reconciliation, and the NARRATIVE post-pass all apply per-section unchanged.

    - **content_published_at** is the section's parsed date; the leading
      **preamble** (any non-whitespace content before the first date line) carries
      no date-line date and falls through remaining precedence (file
      mtime, then ``None``) — undated content stays undated.
    - **uri_r** is the source file URI plus a synthetic ``#entry-<n>`` fragment
      (1-based ordinal over the emitted sections), giving each section a
      human-readable identity tied to its source file.
    - **Dedup** is the existing two-tier ``write_entry_and_snapshot`` check
      (URI-R then content hash), so re-depositing an unchanged file is idempotent.
    - **source_type** is inherited from the whole-file detection / override, so a
      ``--journal`` split yields N JOURNAL entries.

    **No-op guard.** When the file yields fewer than two sections (no date line,
    or only a preamble), this falls back to the normal single-entry
    :func:`deposit_file` — so ``--split-by-date`` on a file that is not actually
    multi-entry is harmless.

    Args:
        session: Active SQLAlchemy async session.
        path: Local file to split; must be UTF-8-decodable (binary blobs cannot
            be line-split).
        deposited_by: Agent ID stamped on every section's corpus entry.
        source_type: Override the auto-detected whole-file source type.
        tags: Optional tag list applied to every section.

    Returns:
        List of ``(entry_id, snapshot_id)`` tuples, one per emitted section, in
        file order.

    Raises:
        ValueError: If ``path`` is not UTF-8-decodable.
        LocalReadRefused: If ``path`` is not a regular file or is over
            ``local_files.max_bytes`` (security review 2026-10-26-1, W63).
    """
    content = read_local_file(
        path, follow_symlinks=True, max_bytes=get_config().local_files.max_bytes
    ).content
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"--split-by-date requires UTF-8 text content; {path} is not decodable "
            "(binary sources like PDFs cannot be line-split)."
        ) from exc

    sections = _segment_by_date_lines(text)
    if len(sections) < 2:
        # Not actually multi-entry → ordinary single-entry deposit (which still
        # captures the leading date). Harmless opt-in no-op.
        entry_id, snapshot_id = await deposit_file(
            session,
            path,
            deposited_by=deposited_by,
            mutability=mutability,
            fetch_policy=fetch_policy,
            source_type=source_type,
            tags=tags,
        )
        return [(entry_id, snapshot_id)]

    resolved_source_type = _resolve_source_type(path, content, source_type)
    if mutability is None:
        mutability = Mutability.STABLE
    if fetch_policy is None:
        fetch_policy = FetchPolicy.NEVER

    base_uri = path.resolve().as_uri()
    results: list[tuple[str, str]] = []
    for ordinal, (section_date, section_text) in enumerate(sections, start=1):
        section_bytes = section_text.encode("utf-8")
        section_hash = sha256(section_bytes)
        archive_path = save_blob(section_bytes, section_hash)
        if section_date is not None:
            content_published_at: datetime | None = section_date
        else:
            # Preamble: no date line → fallback (mtime, then None).
            content_published_at = _resolve_content_published_at(path, section_bytes, None)
        entry_id, snapshot_id = await write_entry_and_snapshot(
            session=session,
            uri_r=f"{base_uri}#entry-{ordinal}",
            source_type=resolved_source_type,
            mutability=mutability,
            fetch_policy=fetch_policy,
            content=section_bytes,
            content_hash=section_hash,
            archive_path=archive_path,
            deposited_by=deposited_by,
            tags=tags or [],
            warc_record_type=WarcRecordType.RESPONSE,
            content_published_at=content_published_at,
        )
        results.append((entry_id, snapshot_id))
    log.info("Split %s into %d dated corpus entries", path, len(results))
    return results


def _iter_tree(
    root: Path,
    suffixes: set[str],
    skip_part: Callable[[str], bool],
) -> list[Path]:
    """Walk ``root`` recursively; return files matching ``suffixes``.

    The shared recursive-deposit skeleton: recurse → ``is_file`` → suffix
    filter → deterministic sort, with the **ignore predicate injected** rather
    than hardcoded. ``skip_part`` is called on each path component *relative to
    ``root``*; a path is dropped if any of its components matches. Keying on the
    relative path means the user's home-directory components (``.config`` in
    ``~/.config/foo/vault``) never cause every file to be skipped.

    ``suffixes`` is matched case-insensitively against ``path.suffix.lower()``.
    Two ignore policies ride this one walker: ``deposit_vault``'s Obsidian rule
    (skip ``_``/``.`` components) and ``deposit_project``'s source-tree rule
    (skip dot-dirs + configured build/cache dirs, but **keep** underscore module
    files like ``__init__.py`` / ``_shared.py``).

    A symlinked file is skipped and logged, never followed (security review
    N24): a link in the tree would otherwise deposit any file the user can
    read, and a target inside the tree is walked at its own path anyway.
    """
    results: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            log.warning("Skipping symlink %s: a walk does not follow links", path)
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        rel = path.relative_to(root)
        if any(skip_part(part) for part in rel.parts):
            continue
        results.append(path)
    results.sort()
    return results


#: The suffixes the vault walk deposits.
VAULT_SUFFIXES = frozenset({".md", ".markdown"})

#: The ledger every exporter run writes into its output folder.
#: A vault directory holding one is the store's own rendering of itself.
EXPORT_LEDGER_NAME = ".particles-export.json"


@dataclass(frozen=True)
class VaultWalk:
    """One walk of a vault root: what it found, and whether it saw everything."""

    files: list[Path]
    """The notes the walk lists, sorted."""
    export_dirs: list[Path]
    """Directories skipped because they hold :data:`EXPORT_LEDGER_NAME`."""
    errors: list[str]
    """OS errors met while enumerating. A walk with any records no absence (§3.2)."""

    @property
    def complete(self) -> bool:
        return not self.errors


def vault_part_ignored(part: str) -> bool:
    """The Obsidian ignore rule for one path component: ``_`` and ``.`` prefixes."""
    return part.startswith(("_", "."))


def walk_vault(vault_dir: Path) -> VaultWalk:
    """Walk ``vault_dir`` under the vault ignore policy, recording any enumeration error.

    Skips any path component starting with ``_`` or ``.`` relative to the root
    (Obsidian's ``.obsidian/`` settings dir, ``.trash/``, ``_attachments/``),
    and every directory holding the export ledger, so a vault that contains a
    ``particles export obsidian`` folder never deposits the store's rendering of
    itself as the owner's notes. Symlinks are not followed: a
    symlinked directory is not entered, and a symlinked note is skipped and
    logged (security review D25), since it would deposit whatever it points at.
    A note linked from inside the vault is still walked at its own path.

    Unlike ``Path.rglob``, which silently skips a subdirectory it may not read,
    every OS error is recorded: a walk that missed part of the vault must not
    be read as having seen every note.
    """
    errors: list[str] = []
    files: list[Path] = []
    export_dirs: list[Path] = []

    def _record(exc: OSError) -> None:
        errors.append(f"{exc.filename or vault_dir}: {exc.strerror or exc}")

    for dirpath, dirnames, filenames in os.walk(vault_dir, onerror=_record):
        here = Path(dirpath)
        rel_parts = here.relative_to(vault_dir).parts
        if any(vault_part_ignored(part) for part in rel_parts):
            dirnames[:] = []
            continue
        if EXPORT_LEDGER_NAME in filenames:
            export_dirs.append(here)
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if not vault_part_ignored(d)]
        for name in filenames:
            path = here / name
            if vault_part_ignored(name) or path.suffix.lower() not in VAULT_SUFFIXES:
                continue
            if path.is_symlink():
                log.warning("import vault: skipping symlink %s; a walk does not follow links", path)
                continue
            if not path.is_file():
                continue
            files.append(path)
    files.sort()
    export_dirs.sort()
    return VaultWalk(files=files, export_dirs=export_dirs, errors=errors)


def iter_vault_files(vault_dir: Path) -> list[Path]:
    """The Markdown files ``import vault`` would deposit (ignore policy).

    The **shared walk seam**: :func:`deposit_vault` (the local path) and the
    remote ``import vault`` path (a client tree-walk that loops
    ``backend.deposit_file``) both call this, so the Obsidian ignore policy and
    the export-folder skip never drift between the two.
    """
    return walk_vault(vault_dir).files


def iter_project_files(project_dir: Path, extensions: set[str] | None = None) -> list[Path]:
    """The source files ``import project`` would deposit (ignore policy).

    The **shared walk seam**: :func:`deposit_project` (the local path) and the
    remote ``import project`` path both call this, so the suffix set
    (``import_project.extensions``, or the ``extensions`` override) and the
    ignore-dir policy (``import_project.ignore_dirs``, plus dot-prefixed
    components) never drift between the two.
    """
    cfg = get_config().import_project
    if extensions is not None:
        suffixes = {(e if e.startswith(".") else f".{e}").lower() for e in extensions}
    else:
        suffixes = {e.lower() for e in cfg.extensions}
    ignore_dirs = set(cfg.ignore_dirs)
    return _iter_tree(project_dir, suffixes, lambda p: _skip_source_part(p, ignore_dirs))


async def deposit_vault(
    session: AsyncSession,
    vault_dir: Path,
    deposited_by: str = "operator",
    tags: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
    out_unchanged: list[bool] | None = None,
    mutability: Mutability = Mutability.MUTABLE,
    files: list[Path] | None = None,
    unreadable: list[Path] | None = None,
) -> list[tuple[str, str]]:
    """Deposit every Markdown file under ``vault_dir`` as ``LOCAL_MARKDOWN``.

    Recursively walks ``vault_dir`` for ``.md`` / ``.markdown`` files,
    skipping any path component starting with ``_`` or ``.`` (so Obsidian's
    ``.obsidian/`` settings, ``_attachments/`` scaffolds, and similar
    metadata-only paths are not deposited as content). Each file is routed
    through :func:`deposit_file`, which means existing ``content_hash``
    deduplication applies: re-running on the same vault creates no duplicate
    corpus entries, and a note whose bytes are unchanged gets no new snapshot,
    so a re-import queues extraction only for notes that changed.

    Each note is deposited ``mutability`` (``MUTABLE`` by default; a vault is a
    collection the owner keeps rewriting) / ``NEVER``, and identified by its
    path alone. Recording absences and reclassifying older
    ``STABLE`` entries is ``operations.vault_import``'s, which calls this.

    Honors the spec promise that operators with existing Obsidian
    vaults can onboard to Particles via one command, then `extract` + `lint`
    against the resulting corpus without rebuilding their notes.

    Args:
        session: Active SQLAlchemy async session.
        vault_dir: Vault root directory; walked recursively.
        deposited_by: Agent ID stamped on every corpus entry.
        tags: Optional tag list applied to every deposited entry.
        progress: Optional callback invoked once per file, before deposit,
            with a ``"[i/N] path/to/file.md"``-style message. Mirrors the
            progress shape used by ``particles reindex --verbose``.
        out_unchanged: When supplied, receives one bool per deposited file,
            parallel to the returned list: ``True`` for a file skipped as
            unchanged.
        mutability: The class each new entry is deposited with.
        files: The walk's listing, when the caller already walked the root.
        unreadable: When supplied, a note that cannot be read is appended here
            and skipped instead of failing the walk; the vault import counts it
            present.

    Returns:
        List of ``(entry_id, snapshot_id)`` tuples in deposit order; empty
        if ``vault_dir`` contains no Markdown files.
    """
    if not vault_dir.exists() or not vault_dir.is_dir():
        raise ValueError(f"Vault directory not found: {vault_dir}")

    if files is None:
        files = iter_vault_files(vault_dir)
    if not files:
        if progress is not None:
            progress(f"No .md files found under {vault_dir}")
        return []

    results: list[tuple[str, str]] = []
    total = len(files)
    for i, path in enumerate(files, start=1):
        if progress is not None:
            try:
                rel = path.relative_to(vault_dir)
            except ValueError:
                rel = path
            progress(f"[{i}/{total}] depositing {rel}")
        try:
            entry_id, snapshot_id = await deposit_file(
                session,
                path,
                deposited_by=deposited_by,
                source_type=SourceType.LOCAL_MARKDOWN,
                mutability=mutability,
                fetch_policy=FetchPolicy.NEVER,
                tags=tags or [],
                out_unchanged=out_unchanged,
                identify_by_path=True,
                walked_root=vault_dir,
            )
        except OSError as exc:
            if unreadable is None:
                raise
            log.warning("import vault: cannot read %s (%s); skipped", path, exc)
            unreadable.append(path)
            continue
        results.append((entry_id, snapshot_id))
    return results


async def record_absence(session: AsyncSession, *, entry_id: str, refers_to: str | None) -> str:
    """Append an ``ABSENT`` record to ``entry_id``; return its snapshot id.

    The observation that the source was looked for and not found: no blob, no
    ``archive_path``, ``refers_to`` the entry's last ``RESPONSE``, the
    empty-body digest as its ``content_hash`` (which no content-hash lookup
    matches), written ``PENDING`` because it owes the retirement. The earlier
    snapshots and their blobs are untouched. Flushes; the caller commits.
    """
    snap = Snapshot(
        captured_at=datetime.now(UTC),
        content_hash=EMPTY_BODY_SHA256,
        warc_record_type=WarcRecordType.ABSENT,
        archive_path=None,
        refers_to=refers_to,
        extraction_status=ExtractionStatus.PENDING,
    )
    session.add(SnapshotRow.from_model(snap, entry_id=entry_id))
    await session.flush()
    log.info("Recorded absence %s on entry %s", snap.snapshot_id[:8], entry_id[:8])
    return snap.snapshot_id


def _iter_clipper_markdown(captures_dir: Path) -> list[Path]:
    """Walk ``captures_dir`` for ``.md`` / ``.markdown`` captures.

    Uses the **vault ignore policy** (skip any path component starting with ``_``
    or ``.``) — a Clipper captures folder is an Obsidian vault folder, so
    ``.obsidian/`` settings and ``_attachments/`` scaffold must be skipped — over
    the shared :func:`_iter_tree` skeleton. Identical to
    :func:`iter_vault_files`; named separately so the two intakes' ignore
    policies can diverge without entangling them.
    """
    return _iter_tree(captures_dir, {".md", ".markdown"}, lambda p: p.startswith(("_", ".")))


# Characters of a capture the frontmatter split reads for its header: the 8 KiB
# head the supersession and extractor frontmatter reads use.
_FRONTMATTER_HEAD_CHARS = 8192


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split a leading ``--- … ---`` YAML frontmatter block from the body.

    Returns ``(frontmatter_dict, body)``. When the text does not open with a
    frontmatter fence, the block does not close, or the YAML does not parse to a
    mapping, returns ``({}, text)`` — frontmatter is **trusted input that must
    degrade gracefully** (§ Consequences): a malformed header never
    raises, so one bad capture cannot abort a whole folder scan. The body keeps
    its original bytes minus the stripped header, so the extractor sees the
    article, not the YAML. Aliases count toward a node budget linear in the
    header, so a short header cannot expand into a large value (security
    review 2026-10-26-1, W7). The closing fence must end within the first
    ``_FRONTMATTER_HEAD_CHARS`` characters, as the supersession and extractor
    reads require, so a capture's header costs no more to parse than theirs
    (security review 2026-10-27-1, G18).
    """
    if not text.startswith("---"):
        return {}, text
    # The opening fence is the first line; it must be exactly `---` (allowing a
    # trailing CR). Anything else (e.g. a `***` horizontal rule) is not a fence.
    lines = text[:_FRONTMATTER_HEAD_CHARS].splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        return {}, text
    # Find the closing fence. A last line the head cut short is not one.
    if not lines[-1].endswith(("\n", "\r")) and len(text) > _FRONTMATTER_HEAD_CHARS:
        lines.pop()
    for idx in range(1, len(lines)):
        if lines[idx].rstrip("\r\n") == "---":
            header_text = "".join(lines[1:idx])
            body = text[sum(len(line) for line in lines[: idx + 1]) :]
            try:
                parsed = bounded_yaml.load(header_text)
            except yaml.YAMLError:
                return {}, text
            if not isinstance(parsed, dict):
                return {}, text
            return parsed, body
    # No closing fence → not a frontmatter block.
    return {}, text


def _first_frontmatter_value(frontmatter: dict[str, Any], keys: list[str]) -> Any:
    """Return the first present, non-empty value among ``keys`` (in order)."""
    for key in keys:
        value = frontmatter.get(key)
        if value is not None and value != "":
            return value
    return None


def _frontmatter_tags(frontmatter: dict[str, Any], keys: list[str]) -> list[str]:
    """Collect tag values from ``keys`` — a list value extends, a scalar appends."""
    tags: list[str] = []
    for key in keys:
        value = frontmatter.get(key)
        if value is None:
            continue
        if isinstance(value, list):
            tags.extend(str(t).strip() for t in value if str(t).strip())
        else:
            stripped = str(value).strip()
            if stripped:
                tags.append(stripped)
    return tags


def _strip_url_fragment(url: str) -> str:
    """Strip the ``#fragment`` from a URL (mirrors ``deposit_url``)."""
    from urllib.parse import urlsplit, urlunsplit

    split = urlsplit(url)
    if split.fragment:
        return urlunsplit(split._replace(fragment=""))
    return url


def _parse_frontmatter_date(value: Any) -> datetime | None:
    """Parse a frontmatter date value against ``deposit_date.formats``.

    A ``date`` / ``datetime`` (YAML parses ``published: 2026-05-12`` to a
    ``date``) is normalised to midnight UTC; a string is matched **wholly**
    against the configured formats. Returns ``None`` on no match — the caller
    then falls through remaining precedence.
    """
    from datetime import date as _date

    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, _date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate:
        return None
    for fmt in get_config().deposit_date.formats:
        try:
            parsed = datetime.strptime(candidate, fmt)
        except ValueError:
            continue
        return parsed.replace(tzinfo=UTC)
    return None


#: The depositor id the web-capture intakes stamp by default: ``particles import
#: web-clipper`` and the daemon's captures watcher.
WEB_CLIPPER_DEPOSITOR = "web-clipper"

#: The depositors whose entries hold a capture: a file a third party may have
#: written, whose frontmatter named the URL the entry is keyed on. A deposit by
#: any other depositor never joins such an entry (security review 2026-10-25-2,
#: R13). A capture run under another ``--deposited-by`` is that operator's
#: choice of identity, and joins as theirs.
CAPTURE_DEPOSITORS = frozenset({WEB_CLIPPER_DEPOSITOR})


async def deposit_web_clipper(
    session: AsyncSession,
    captures_dir: Path,
    deposited_by: str = WEB_CLIPPER_DEPOSITOR,
    tags: list[str] | None = None,
    content_date: datetime | None = None,
    progress: Callable[[str], None] | None = None,
    skipped: list[Path] | None = None,
) -> list[tuple[str, str]]:
    """Deposit a folder of frontmatter-Markdown captures as ``WEB_PAGE`` entries.

    The general frontmatter-Markdown intake, with the Obsidian Web Clipper as the
    first configured profile (``web_clipper`` config). Recursively
    walks ``captures_dir`` for ``.md`` / ``.markdown`` files (skipping ``_`` / ``.``
    components, the vault ignore policy), and for each capture:

    * parses the leading ``--- … ---`` YAML frontmatter (degrading gracefully to a
      plain ``LOCAL_MARKDOWN`` body deposit when the header is absent / malformed);
    * maps the configured ``url_keys`` → ``uri_r`` (fragment-stripped, **not**
      fetched — the local bytes are the record of what was seen), ``date_keys`` →
      ``content_published_at`` (below an explicit ``content_date``), and
      ``tag_keys`` → entry tags merged with the run-wide ``tags``;
    * deposits the **frontmatter-stripped body** as the entry's bytes, stamped
      ``WEB_PAGE`` (the configured ``source_type``), so the entry is trustable,
      decayable, and queryable as the web page it clipped — everything
      ``import vault`` discards.

    Reuses :func:`write_entry_and_snapshot`'s two-tier dedup wholesale: the body
    bytes are hashed (frontmatter stripped), so re-clips that differ only in
    clip-time metadata collapse to one entry, and a page clipped twice (same
    ``source:``) collapses on its ``uri_r`` rather than two ``file://`` paths.
    Both tiers join only ``deposited_by``'s own entries: a capture is a file a
    third party may have written, so one whose ``source:`` names a URL another
    depositor's entry holds is deposited as a plain local file, and a body
    matching another depositor's snapshot gets an entry of its own (security
    review P21; security review 2026-10-25-1, Q20). The reverse order holds
    too: a later deposit of a captured URL by another depositor never joins the
    capture's entry, which gives up the URL (:func:`write_entry_and_snapshot`;
    security review 2026-10-25-2, R13).
    One-shot scan; the watching daemon is deferred.

    Args:
        session: Active SQLAlchemy async session.
        captures_dir: Captures root directory; walked recursively.
        deposited_by: Agent ID stamped on every corpus entry (default
            ``"web-clipper"``).
        tags: Optional run-wide tag list, merged with each capture's
            frontmatter tags (per-file ∪ run-wide).
        content_date: Explicit operator authorship date (the CLI ``--date``);
            overrides the frontmatter ``published`` date for every capture.
        progress: Optional callback invoked once per file, before deposit, with a
            ``"[i/N] depositing path"``-style message (mirrors ``deposit_vault``).
        out_unchanged: As for :func:`deposit_vault`: one bool per file, ``True``
            for a file skipped as unchanged.
        skipped: Optional list that receives each capture the scan skipped
            because its read was refused or failed; the other captures are
            still deposited.

    Returns:
        List of ``(entry_id, snapshot_id)`` tuples in deposit order; empty if
        ``captures_dir`` contains no Markdown captures.

    A capture that cannot be read or deposited (a hard link, a refused read, a
    deposit confinement refuses, any other error its deposit raises) is logged
    and skipped, its writes rolled back to a savepoint, and the scan goes on
    (security review 2026-10-27-1, G17; 2026-10-28-1, O4).

    Raises:
        ValueError: If ``captures_dir`` does not exist or is not a directory.
    """
    if not captures_dir.exists() or not captures_dir.is_dir():
        raise ValueError(f"Captures directory not found: {captures_dir}")

    files = _iter_clipper_markdown(captures_dir)
    if not files:
        if progress is not None:
            progress(f"No .md captures found under {captures_dir}")
        return []

    run_tags = tags or []

    results: list[tuple[str, str]] = []
    total = len(files)
    for i, path in enumerate(files, start=1):
        if progress is not None:
            try:
                rel: Path | str = path.relative_to(captures_dir)
            except ValueError:
                rel = path
            progress(f"[{i}/{total}] depositing {rel}")

        # Each capture deposits under its own savepoint, and one that cannot be
        # read or deposited (a hard link, a header that cannot be built, a
        # refusal, a store error) is logged and skipped with its writes rolled
        # back, so one capture never aborts the scan or the daemon's tick
        # (security review 2026-10-27-1, G17; 2026-10-28-1, O4). Cancellation
        # is not an ``Exception`` and still ends the scan. The savepoint nests
        # in a real transaction, so a scan under a plain session (``import
        # web-clipper``) that fails after a capture keeps nothing (security
        # review 2026-10-28-2, AA56).
        try:
            await _open_sqlite_transaction(session)
            async with session.begin_nested():
                deposited = await _deposit_capture(
                    session,
                    path,
                    captures_dir=captures_dir,
                    deposited_by=deposited_by,
                    run_tags=run_tags,
                    content_date=content_date,
                )
        except Exception as exc:
            log.warning("web-clipper: skipped %s: %s: %s", path, type(exc).__name__, exc)
            if skipped is not None:
                skipped.append(path)
            continue
        results.append(deposited)
    return results


async def _deposit_capture(
    session: AsyncSession,
    path: Path,
    *,
    captures_dir: Path,
    deposited_by: str,
    run_tags: list[str],
    content_date: datetime | None,
) -> tuple[str, str]:
    """Deposit one web capture for :func:`deposit_web_clipper`; ``(entry_id, snapshot_id)``."""
    cfg = get_config().web_clipper
    raw = read_local_file(
        path,
        max_bytes=get_config().local_files.max_bytes,
        allowed=within(captures_dir),
    ).content
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # A non-UTF-8 capture cannot carry frontmatter; deposit it verbatim
        # through the ordinary local-file path so the scan never aborts.
        entry_id, snapshot_id = await deposit_file(
            session,
            path,
            deposited_by=deposited_by,
            tags=run_tags,
            content_date=content_date,
            walked_root=captures_dir,
        )
        return entry_id, snapshot_id

    frontmatter, body = _split_frontmatter(text)

    uri_r_value = _first_frontmatter_value(frontmatter, cfg.url_keys)
    if not frontmatter or not isinstance(uri_r_value, str):
        # No parseable frontmatter, or no source URL (a string) → fall back to a plain
        # LOCAL_MARKDOWN body deposit (§ Consequences): the capture
        # still onboards, just without the restored provenance. file:// uri_r
        # via deposit_file; the leading-date / mtime path still runs.
        entry_id, snapshot_id = await deposit_file(
            session,
            path,
            deposited_by=deposited_by,
            source_type=SourceType.LOCAL_MARKDOWN,
            tags=run_tags,
            content_date=content_date,
            walked_root=captures_dir,
        )
        return entry_id, snapshot_id

    uri_r = _strip_url_fragment(uri_r_value)
    if not is_network_uri(uri_r):
        # The source names the entry the capture joins. A capture is a
        # third party's file, so a file:// (or any non-web) source could
        # pick an entry the engine enrolled from its own disk and append to
        # it (security review P21); such a capture onboards as a plain
        # local file instead.
        log.info(
            "web-clipper: %s names a non-web source %r; deposited as a local file",
            path,
            uri_r,
        )
        entry_id, snapshot_id = await deposit_file(
            session,
            path,
            deposited_by=deposited_by,
            source_type=SourceType.LOCAL_MARKDOWN,
            tags=run_tags,
            content_date=content_date,
            walked_root=captures_dir,
        )
        return entry_id, snapshot_id

    # An http(s) source joins the entry that already holds that URL, so a
    # capture naming a URL another depositor deposited would append to (and
    # retype) their entry. Such a capture onboards as a plain local file
    # instead (security review 2026-10-25-1, Q20).
    joined = await get_entry_by_uri(session, uri_r)
    if joined is not None and joined.deposited_by != deposited_by:
        log.info(
            "web-clipper: %s names %r, which another depositor's entry holds; "
            "deposited as a local file",
            path,
            uri_r,
        )
        entry_id, snapshot_id = await deposit_file(
            session,
            path,
            deposited_by=deposited_by,
            source_type=SourceType.LOCAL_MARKDOWN,
            tags=run_tags,
            content_date=content_date,
            walked_root=captures_dir,
        )
        return entry_id, snapshot_id

    # precedence: explicit --date wins; else the frontmatter date.
    if content_date is not None:
        content_published_at: datetime | None = content_date
    else:
        content_published_at = _parse_frontmatter_date(
            _first_frontmatter_value(frontmatter, cfg.date_keys)
        )
        # The capture states its own date, so it may not claim a moment
        # after the deposit (the N6 rule; security review P21).
        if content_published_at is not None:
            content_published_at = min(content_published_at, datetime.now(UTC))

    # Per-file frontmatter tags ∪ run-wide --tags, order-stable + de-duped.
    # A capture's frontmatter is the page's to write, so it never carries a
    # harvester's tag into the entry (security review 2026-10-24-2, P5).
    merged_tags: list[str] = []
    captured_tags = strip_reserved_tags(_frontmatter_tags(frontmatter, cfg.tag_keys))
    for tag in (*captured_tags, *run_tags):
        if tag not in merged_tags:
            merged_tags.append(tag)

    content = body.encode("utf-8")
    content_hash = sha256(content)
    archive_path = save_blob(content, content_hash)

    entry_id, snapshot_id = await write_entry_and_snapshot(
        session=session,
        uri_r=uri_r,
        source_type=cfg.source_type,
        mutability=Mutability.STABLE,
        fetch_policy=FetchPolicy.NEVER,
        content=content,
        content_hash=content_hash,
        archive_path=archive_path,
        deposited_by=deposited_by,
        tags=merged_tags,
        warc_record_type=WarcRecordType.RESPONSE,
        content_published_at=content_published_at,
        # A content-hash match joins only this depositor's own entry: a
        # capture's body could otherwise reproduce an older snapshot of
        # another depositor's page and append it as a revert (Q20).
        own_entries_only=True,
    )
    return entry_id, snapshot_id


def _skip_source_part(part: str, ignore_dirs: set[str]) -> bool:
    """Ignore predicate for a source tree.

    Skips a path component that starts with ``.`` (``.git``, ``.venv``,
    ``.mypy_cache``) or is in the configured ``ignore_dirs`` set
    (``__pycache__``, ``node_modules``, ``build``, ``dist``, …). Crucially it
    does **not** skip underscore-prefixed module files — a Python package's real
    source includes ``__init__.py`` / ``_shared.py`` / ``_logging.py``, which the
    vault walker's blanket ``_``-component skip would silently drop. This
    asymmetry is the substantive design point.
    """
    return part.startswith(".") or part in ignore_dirs


async def deposit_project(
    session: AsyncSession,
    project_dir: Path,
    deposited_by: str = "operator",
    tags: list[str] | None = None,
    extensions: set[str] | None = None,
    progress: Callable[[str], None] | None = None,
    out_unchanged: list[bool] | None = None,
) -> list[tuple[str, str]]:
    """Deposit every source file under ``project_dir`` as ``PYTHON_SOURCE``.

    The recursive multi-file structured-source deposit: walks ``project_dir``
    for files matching the configured extension set (``import_project.extensions``,
    default ``[".py"]``), skipping dot-prefixed components and the configured
    build/cache directories (``import_project.ignore_dirs``) — but **keeping**
    underscore-prefixed module files (``__init__.py`` / ``_shared.py``). Each
    matched file is routed through :func:`deposit_file` with an explicit
    ``source_type=PYTHON_SOURCE`` (mirroring how :func:`deposit_vault` passes
    ``LOCAL_MARKDOWN``), so ``content_hash`` deduplication, content-date
    capture, and the per-file ``(entry_id, snapshot_id)`` return list all come
    for free. Re-running on the same tree is idempotent — editing one file and
    re-running appends a snapshot only to that file's entry.

    Python is the first registered glob instance (general
    multi-file structured-source deposit, not a Python silo); a future language
    is a new ``(extensions → source_type)`` pairing plus its own extractor.

    Args:
        session: Active SQLAlchemy async session.
        project_dir: Project root directory; walked recursively.
        deposited_by: Agent ID stamped on every corpus entry.
        tags: Optional tag list applied to every deposited entry.
        extensions: Per-invocation override of the deposited file suffixes
            (the ``--ext`` CLI flag). ``None`` uses ``import_project.extensions``.
            Compared case-insensitively; entries are normalised to a leading dot.
        progress: Optional callback invoked once per file, before deposit, with a
            ``"[i/N] depositing path"``-style message (mirrors ``deposit_vault``).

    Returns:
        List of ``(entry_id, snapshot_id)`` tuples in deposit order; empty if
        ``project_dir`` contains no matching source files.

    Raises:
        ValueError: If ``project_dir`` does not exist or is not a directory.
    """
    if not project_dir.exists() or not project_dir.is_dir():
        raise ValueError(f"Project directory not found: {project_dir}")

    files = iter_project_files(project_dir, extensions)
    if not files:
        if progress is not None:
            progress(f"No matching source files found under {project_dir}")
        return []

    results: list[tuple[str, str]] = []
    total = len(files)
    for i, path in enumerate(files, start=1):
        if progress is not None:
            try:
                rel = path.relative_to(project_dir)
            except ValueError:
                rel = path
            progress(f"[{i}/{total}] depositing {rel}")
        entry_id, snapshot_id = await deposit_file(
            session,
            path,
            deposited_by=deposited_by,
            source_type=SourceType.PYTHON_SOURCE,
            tags=tags or [],
            out_unchanged=out_unchanged,
            walked_root=project_dir,
        )
        results.append((entry_id, snapshot_id))
    return results


@traced("deposit")
async def deposit_url(
    session: AsyncSession,
    url: str,
    deposited_by: str = "operator",
    mutability: Mutability | None = None,
    fetch_policy: FetchPolicy | None = None,
    source_type: str | None = None,
    tags: list[str] | None = None,
    follow_post_links: bool | None = None,
    follow_comment_links: bool | None = None,
    out_follow_targets: list[tuple[str, str, str]] | None = None,
    out_unchanged: list[bool] | None = None,
    out_follow_refused: list[str] | None = None,
) -> tuple[str, str]:
    """Fetch a URL and deposit it into the corpus.

    Domain-specific importers (Wikidata, Numista, …) are tried first via the
    plugin registry. Falls back to a generic HTTP fetch for
    any URL not claimed by a registered importer.

    URL fragments (``#anchor``) are stripped before any importer lookup,
    fetch, or storage. HTTP servers never receive the fragment (it's
    client-side anchor navigation), so it carries no signal for
    extraction; keeping it in ``uri_r`` would just create spurious
    one-corpus-entry-per-anchor noise for operators who paste a
    section link.

    ``follow_post_links`` and ``follow_comment_links``: when
    the matched importer participates in deposit-time follow, the
    primary URL is fetched as a secondary corpus entry and a row is
    written to ``corpus_follow_edges`` recording the relationship.
    ``None`` (the default) consults the importer's
    ``DEFAULT_FOLLOW_POST_LINKS`` / ``DEFAULT_FOLLOW_COMMENT_LINKS``
    constants. Explicit True / False overrides the importer default.
    The recursive follow call hardcodes both flags to False, which is the
    depth-1 cap.

    ``out_follow_targets`` (optional): when supplied, each
    successful follow appends ``(entry_id, snapshot_id, uri_r)`` for
    the secondary corpus entry. Operator-facing surface (the CLI uses
    this to print the follow result so operators see both entries),
    not API-load-bearing.

    ``out_follow_refused`` (optional): receives each primary URL the follow
    did not deposit because another principal's entry holds it under
    :func:`own_entries_only_for`, or because the depositing key's pending
    extraction is full, so the depositing caller can tell a
    refused follow from a made one (security review 2026-10-28-1, O80).

    ``out_unchanged`` (optional): receives ``True`` when the generic
    fetch path found the entry's latest snapshot already holding these bytes and
    wrote nothing. An importer-routed deposit is deduplicated by the same seam,
    but the importer protocol returns IDs only, so nothing is appended for it.

    Returns (entry_id, snapshot_id) for the **primary** deposit. Follow
    targets surface via ``out_follow_targets``.
    """
    from urllib.parse import urlsplit, urlunsplit

    from particles.url_safety import validate_fetch_url

    split = urlsplit(url)
    if split.fragment:
        log.info("Stripped fragment '#%s' from deposit URL", split.fragment)
        url = urlunsplit(split._replace(fragment=""))

    validate_fetch_url(url)  # SSRF guard — rejects loopback, RFC1918, link-local, etc.

    # comment-link following is reserved-but-deferred.
    # Honour the flag's presence (don't silently drop it) but no-op the
    # behaviour with a one-time warning so operators see their intent
    # was acknowledged.
    if follow_comment_links:
        log.warning(
            "--follow-comment-links was passed but comment-link following is "
            "deferred (§ Deferred). Proceeding without comment-link "
            "follow."
        )

    if source_type is None:
        # defer: cycle break — `ingest` (the importer registry's package) imports
        # `corpus.deposit`/`corpus.store` at module top, so a top-level import here
        # would close a genuine corpus↔ingest cycle. The corpus→ingest edge exists
        # only because the corpus-writing ImporterPlugin role moved into
        # `ingest/importers/`. See root AGENTS.md § Code conventions → Deferred
        # imports (case 1: cycle break).
        from particles.ingest.importers.registry import get_importers

        importers = get_importers()
        log.debug("deposit_url: trying %d importers for %s", len(importers), url)
        for importer in importers:
            if importer.accepts_url(url):
                log.debug("deposit_url: matched %s", type(importer).__name__)
                if importer_route_kind(importer) == "statement":
                    # An importer of the operator's own writing:
                    # its entries are standing memory, never reference.
                    tags = [tag for tag in tags or [] if tag != REFERENCE_MARKER]
                entry_id, snapshot_id = await importer.deposit(
                    session, url, deposited_by, tags or []
                )
                # follow the primary URL of link-shaped posts.
                # Each importer that opts in defines a ``primary_url``
                # method; importers without the method don't participate.
                await _maybe_follow_primary_url(
                    session,
                    importer,
                    entry_id=entry_id,
                    snapshot_id=snapshot_id,
                    deposited_by=deposited_by,
                    tags=tags or [],
                    follow_post_links=follow_post_links,
                    out_follow_targets=out_follow_targets,
                    out_follow_refused=out_follow_refused,
                )
                await _reconcile_mentions_for_deposit(session, url=url, entry_id=entry_id)
                return entry_id, snapshot_id
        log.debug("deposit_url: no importer matched; falling back to generic fetch")

    async with particles_client() as client:
        resp = await get_capped(client, url)
    if resp.status_code == 403:
        raise ValueError(
            f"403 Forbidden: the server refused the request for {url!r}. "
            "The site may require authentication or block automated access. "
            "Try downloading the page manually and using 'particles deposit <file>' instead."
        )
    resp.raise_for_status()

    content = resp.content
    content_hash = sha256(content)
    archive_path = save_blob(content, content_hash)
    content_type = resp.headers.get("content-type", "")

    if source_type is None:
        source_type = _detect_source_type(url, content_type, None)
    if mutability is None:
        mutability = Mutability.MUTABLE if "text/html" in content_type else Mutability.STABLE
    if fetch_policy is None:
        fetch_policy = FetchPolicy.LAZY if "text/html" in content_type else FetchPolicy.NEVER

    entry_id, snapshot_id = await write_entry_and_snapshot(
        session=session,
        uri_r=url,
        source_type=source_type,
        mutability=mutability,
        fetch_policy=fetch_policy,
        content=content,
        content_hash=content_hash,
        archive_path=archive_path,
        deposited_by=deposited_by,
        tags=tags or [],
        warc_record_type=WarcRecordType.RESPONSE,
        etag=resp.headers.get("etag"),
        last_modified=_parse_last_modified(resp.headers.get("last-modified")),
        out_unchanged=out_unchanged,
    )
    await _reconcile_mentions_for_deposit(session, url=url, entry_id=entry_id)
    return entry_id, snapshot_id


def importer_route_kind(importer: Any) -> str:
    """``"statement"`` or ``"document"``: what kind of route an importer is.

    An importer declares ``ROUTE_KIND = "statement"`` when it brings in the
    operator's own writing, whose entries stay global; one that declares
    nothing brings in material read, and a deposit through it that names no
    project is marked ``scope:reference`` by the route that called it.
    """
    kind = getattr(importer, "ROUTE_KIND", "document")
    return "statement" if kind == "statement" else "document"


@contextlib.asynccontextmanager
async def _follow_unit(session: AsyncSession) -> AsyncIterator[None]:
    """Run a follow's nested deposit so a failure leaves none of its writes behind.

    Under :func:`writes_committed_under_lock` each of the nested deposit's write
    units commits or rolls back on its own, and holding a savepoint across the
    fetch would hold the writer lock with it. Otherwise its writes share the
    caller's transaction, so they run under a savepoint that a failed follow
    rolls back.
    """
    if _LOCK_EACH_WRITE.get():
        yield
        return
    async with session.begin_nested():
        yield


async def _maybe_follow_primary_url(
    session: AsyncSession,
    importer: Any,
    *,
    entry_id: str,
    snapshot_id: str,
    deposited_by: str,
    tags: list[str],
    follow_post_links: bool | None,
    out_follow_targets: list[tuple[str, str, str]] | None = None,
    out_follow_refused: list[str] | None = None,
) -> None:
    """Depth-1 follow of a link-shaped post's primary URL.

    Called after the matched importer's ``deposit()`` returns. Looks up
    the importer's ``primary_url`` method (None if absent — the
    importer doesn't participate in following), resolves the follow
    policy from ``follow_post_links`` + the importer's
    ``DEFAULT_FOLLOW_POST_LINKS``, and recursively deposits the primary
    URL when the policy says so. The recursive call hardcodes both
    follow flags to False — the depth-1 cap.

    Records the relationship in ``corpus_follow_edges`` on success.
    Paywall / 403 / fetch failures on the follow log a warning but do
    not propagate — the primary deposit stays valid, the post's
    extraction still runs, and no edge is written.
    """
    primary_url_fn = getattr(importer, "primary_url", None)
    if primary_url_fn is None:
        return

    # Resolve the effective follow policy. Operator-explicit value
    # (True or False) wins; otherwise consult the importer's default.
    if follow_post_links is None:
        effective = bool(getattr(importer, "DEFAULT_FOLLOW_POST_LINKS", False))
    else:
        effective = follow_post_links
    if not effective:
        return

    # Load the deposited blob via its content_hash so the importer's
    # parser can read what it just wrote. Cheap on a single-user PKM;
    # avoids changing the ImporterPlugin protocol to return content.
    from particles.corpus.store import get_entry

    entry = await get_entry(session, entry_id)
    if entry is None:
        return
    snap = next((s for s in entry.snapshots if s.snapshot_id == snapshot_id), None)
    if snap is None:
        return
    try:
        content = load_blob(snap.content_hash)
    except FileNotFoundError:
        log.warning(
            "Follow skipped for %s — blob %s not found on disk",
            entry_id[:8],
            snap.content_hash[:12],
        )
        return

    # The importer's parser is deterministic — wrap broadly because
    # importer authors don't always exhaustively validate input shape
    # and we don't want a malformed blob to fail the primary deposit.
    try:
        target_url = primary_url_fn(content)
    except Exception as exc:
        log.warning("primary_url parser raised on %s: %s", entry_id[:8], exc)
        return
    if not target_url:
        log.info("No primary URL found for %s; follow skipped", entry_id[:8])
        return

    if not egress.allows_url(target_url):
        # A policy, not a failure: the primary deposit stands and
        # the refused target is named, so the operator can deposit a saved copy.
        log.warning(
            "Follow skipped for %s: network.egress does not allow %s; primary deposit unaffected",
            entry_id[:8],
            target_url,
        )
        return

    log.info("Following primary URL of %s: %s", entry_id[:8], target_url)
    try:
        # Hardcode depth-1: the recursive call cannot itself trigger
        # further follows. The source's author chose the
        # target, so it is fetched without the operator's service credentials
        # (security review 2026-11-17-1, RA1).
        with withhold_service_credentials("a followed link"):
            async with _follow_unit(session):
                target_entry_id, target_snap_id = await deposit_url(
                    session,
                    target_url,
                    deposited_by=deposited_by,
                    tags=tags,
                    follow_post_links=False,
                    follow_comment_links=False,
                )
    except (ForeignEntryRefused, PendingExtractionsFull) as exc:
        # A confinement refusal, not a fetch failure: the target is another
        # principal's entry (security review 2026-10-27-1, G59, G73), or the
        # depositing key's pending extraction is full. Nothing
        # the nested deposit wrote survives.
        log.warning(
            "Follow refused for %s (via %s): %s Primary deposit unaffected.",
            target_url,
            entry_id[:8],
            exc,
        )
        if out_follow_refused is not None:
            out_follow_refused.append(target_url)
        return
    except Exception as exc:
        log.warning(
            "Follow failed for %s (via %s): %s; primary deposit unaffected",
            target_url,
            entry_id[:8],
            exc,
        )
        return

    # Record the relationship. add_follow_edge is idempotent on
    # (via, target, link_type) so re-deposits don't create duplicates.
    from particles.corpus.follow_edges import LINK_TYPE_POST, add_follow_edge

    async with _write_unit(session):
        await add_follow_edge(
            session,
            via_entry_id=entry_id,
            target_entry_id=target_entry_id,
            link_type=LINK_TYPE_POST,
        )
    log.info("Recorded follow edge: %s → %s (POST_LINK)", entry_id[:8], target_entry_id[:8])

    if out_follow_targets is not None:
        out_follow_targets.append((target_entry_id, target_snap_id, target_url))


async def _reconcile_mentions_for_deposit(
    session: AsyncSession, *, url: str, entry_id: str
) -> None:
    """Bind prior undeposited mentions of a freshly-deposited URL.

    When a URL that other sources had only *cited* is finally deposited, its
    ``url_mentions`` rows reconcile to the new entry and each citing source
    gains a ``COMMENT_LINK`` follow edge — closing the
    suggestion → deposit loop and finally using the reserved sentinel. Best-
    effort: a database failure is logged with its traceback and never fails
    the deposit; any other exception is a defect and propagates.

    Under :func:`own_entries_only_for` only the mentions recorded from the
    depositor's own entries reconcile, so a confined deposit neither rebinds
    another principal's mentions nor adds a follow edge from another
    principal's entry (security review 2026-10-26-1, N2).
    """
    from particles.corpus.follow_edges import LINK_TYPE_COMMENT, add_follow_edge
    from particles.store.url_mention_store import reconcile_url_to_entry
    from particles.url_canonical import canonicalize_url

    canon = canonicalize_url(url)
    if canon is None:
        return
    confined_to = _own_entries_depositor.get()
    source_depositors = None if confined_to is None else _owners_of(confined_to)
    try:
        async with _write_unit(session):
            vias = await reconcile_url_to_entry(
                session,
                canonical_url=canon,
                target_entry_id=entry_id,
                source_depositors=source_depositors,
            )
            for via in vias:
                if via == entry_id:
                    continue  # an entry that cited its own URL doesn't self-link
                await add_follow_edge(
                    session,
                    via_entry_id=via,
                    target_entry_id=entry_id,
                    link_type=LINK_TYPE_COMMENT,
                )
        if vias:
            log.info(
                "Reconciled %d prior mention(s) of %s → entry %s (COMMENT_LINK)",
                len(vias),
                canon,
                entry_id[:8],
            )
    except SQLAlchemyError:
        log.warning("URL-mention reconciliation failed for entry %s", entry_id[:8], exc_info=True)


@traced("deposit")
async def deposit_text(
    session: AsyncSession,
    text: str,
    deposited_by: str = "operator",
    source_type: str = SourceType.CONVERSATION,
    tags: list[str] | None = None,
    author_id: str | None = None,
    out_unchanged: list[bool] | None = None,
    own_entries_only: bool = False,
) -> tuple[str, str]:
    """Deposit raw text (e.g. a conversation transcript).

    ``author_id`` records the principal the content is attributed to. For an
    agent assertion this is the server-bound asserter identity, which
    the §6.4 AUTHOR trust tier keys on (so agent-asserted beliefs rank below
    operator content). Text with no URI-R is matched by content hash, so the
    same text deposited twice returns the first deposit's IDs and writes nothing;
    ``out_unchanged`` receives ``True`` in that case. Returns
    (entry_id, snapshot_id).

    ``own_entries_only`` restricts that match to an entry ``deposited_by``
    deposited under the same scope tags. Every agent deposit passes it, so an
    agent's text that reproduces another principal's bytes gets an entry of its
    own rather than that entry's attribution and trust (security review
    2026-10-24, N29).
    """
    content = text.encode("utf-8")
    content_hash = sha256(content)
    archive_path = save_blob(content, content_hash)

    return await write_entry_and_snapshot(
        session=session,
        uri_r=None,
        source_type=source_type,
        mutability=Mutability.STABLE,
        fetch_policy=FetchPolicy.NEVER,
        content=content,
        content_hash=content_hash,
        archive_path=archive_path,
        deposited_by=deposited_by,
        tags=tags or [],
        warc_record_type=WarcRecordType.RESPONSE,
        author_id=author_id,
        out_unchanged=out_unchanged,
        own_entries_only=own_entries_only,
    )


async def deposit_text_versioned(
    session: AsyncSession,
    *,
    text: str,
    uri_r: str,
    source_type: str,
    mutability: Mutability,
    tags: list[str] | None = None,
    deposited_by: str = "operator",
    content_published_at: datetime | None = None,
    fetch_policy: FetchPolicy | None = None,
) -> tuple[str, str, bool]:
    """Deposit text under a stable URI-R identity, as a no-op when unchanged.

    The Claude Code harvest hook re-deposits the same logical source repeatedly
    (a session transcript at every SessionEnd; a memory file whenever the agent
    edits it). Identity is the caller-supplied ``uri_r`` — every harvest of the
    same source lands on **one corpus entry** — and an unchanged re-deposit is
    detected up front: when the entry's latest snapshot already carries this
    content hash, nothing is written and the existing IDs are returned with
    ``unchanged=True``. A changed re-deposit appends a snapshot under the
    entry's mutability semantics (``APPEND_ONLY`` → the pipeline delta-extracts
    the tail, existing particles stay ACTIVE; ``MUTABLE`` → the prior
    snapshot's particles go PROVENANCE_STALE and the new snapshot is fully
    re-extracted).

    ``fetch_policy`` defaults to ``NEVER``, keeping every
    pre-0207 call site unchanged. An explicit value is **reconciled onto an
    existing entry even when the content is unchanged**: an entry's policy is
    not its content, and a rule file's normal state is "unchanged", so a
    reconciliation that only ran on the changed path would never enrol the
    common case. A prior promise was that the harvest paths would opt into
    ``LAZY``; this parameter is how they do it. Passing nothing never mutates a
    stored policy.

    Under :func:`own_entries_only_for` an entry another principal holds is
    refused before anything is reconciled onto it, unchanged bytes included,
    and an entry a web capture holds gives up its URL here as it does in
    :func:`write_entry_and_snapshot` (security review 2026-10-26-1, W2, W26).
    An enrolment that opts an entry into ``LAZY`` also gives it the request's
    masking tags (:data:`REFRESH_MASKED_TAGS`), so an entry another depositor
    created at the path is masked when the refresh re-reads it (W21).

    Returns ``(entry_id, snapshot_id, unchanged)``; does not commit — the
    caller owns the transaction.
    """
    content = text.encode("utf-8")
    content_hash = sha256(content)

    existing = await get_entry_by_uri(session, uri_r)
    if existing is not None:
        _refuse_foreign_entry(existing, uri_r)
        if _foreign_capture_entry(existing, deposited_by=deposited_by):
            await _release_capture_uri(session, existing, deposited_by=deposited_by)
            existing = None
    if existing is not None:
        # Before anything is reconciled onto it: another host's file is never
        # written, and an entry with no origin takes this deposit's.
        await claim_named_entry(session, existing.entry_id, uri_r)
        await _reconcile_fetch_policy(session, existing, fetch_policy)
        await _reconcile_project_keys(session, existing, tags)
        if fetch_policy is FetchPolicy.LAZY:
            await _reconcile_masked_tags(session, existing, tags)
        snapshots = await list_snapshots_for_entry(session, existing.entry_id)
        if snapshots:
            latest = max(snapshots, key=lambda s: s.captured_at)
            if latest.content_hash == content_hash:
                return existing.entry_id, latest.snapshot_id, True

    archive_path = save_blob(content, content_hash)
    entry_id, snapshot_id = await write_entry_and_snapshot(
        session=session,
        uri_r=uri_r,
        source_type=source_type,
        mutability=mutability,
        fetch_policy=fetch_policy if fetch_policy is not None else FetchPolicy.NEVER,
        content=content,
        content_hash=content_hash,
        archive_path=archive_path,
        deposited_by=deposited_by,
        tags=tags or [],
        warc_record_type=WarcRecordType.RESPONSE,
        content_published_at=content_published_at,
    )
    return entry_id, snapshot_id, False


def _identified_by_uri_alone(
    mutability: Mutability, tags: list[str] | None, *, by_path: bool = False
) -> bool:
    """Whether a deposit must never attach to another URI's entry by content hash.

    A keyed ``MUTABLE`` source is one project's living file. Two projects'
    byte-identical files are two sources: sharing an entry would give an edit
    in one project both projects' keys, and let the unchanged project's next
    re-deposit match an *old* snapshot of the shared entry. Duplicate
    suppression folds their identical claims into one particle with two refs
    instead, which is the right shape for one belief with two
    sources. Keyless deposits keep
    content-hash dedup — a file moved on disk is still one source — except a
    vault note, which the walk identifies by its path (``by_path``):
    two template copies are two notes.
    """
    return by_path or (mutability == Mutability.MUTABLE and bool(project_keys(tags)))


def _keyed_deposit_onto_global_entry(existing: CorpusEntry, tags: list[str] | None) -> bool:
    if not project_keys(tags):
        return False
    harness_tags = get_config().observer_scope.harness_tags
    return classify_entry(existing.tags, harness_tags).everywhere


def _foreign_capture_entry(existing: CorpusEntry, *, deposited_by: str) -> bool:
    """Whether ``existing`` holds a web capture another depositor must not join (R13).

    A capture's entry is keyed on the URL its frontmatter named, and its tags
    and depositor are the capture's. A deposit of that URL by anyone else is a
    different observation of the page and is never appended to it.
    """
    return existing.deposited_by in CAPTURE_DEPOSITORS and existing.deposited_by != deposited_by


async def _release_capture_uri(
    session: AsyncSession, existing: CorpusEntry, *, deposited_by: str
) -> None:
    """Clear a capture entry's URI-R so a deposit by another depositor can hold the URL (R13).

    The entry keeps its snapshots, tags and depositor; only the URL it took
    from a capture's frontmatter is released, the same identity a capture gets
    when it names a URL another depositor already holds (Q20). The release is
    a change to another depositor's entry, so it is recorded as a
    ``CORPUS_ENTRY_URI_RELEASED`` event naming the entry, the URL and the
    depositor that now holds it (security review 2026-10-26-1, W26). A deposit
    confined to its own entries never reaches here: :func:`_refuse_foreign_entry`
    refuses it first.
    """
    row = await session.get(CorpusEntryRow, existing.entry_id)
    if row is None:
        return
    released = row.uri_r
    log.warning(
        "Entry %s held %s on a web capture's say-so; the URL now belongs to the new "
        "deposit and the capture's entry keeps no URI-R",
        existing.entry_id,
        released,
    )
    row.uri_r = None
    await session.flush()
    # Deferred: corpus -> store is a pinned cycle-break seam (AGENTS.md § Deferred imports, case 1).
    from particles.store.event_store import EventRefKind, OperatorEventType, record_event

    await record_event(
        session,
        actor="deposit",
        event_type=OperatorEventType.CORPUS_ENTRY_URI_RELEASED,
        refs=[(EventRefKind.CORPUS_ENTRY, existing.entry_id)],
        payload={"uri_r": released, "released_to": deposited_by},
    )


def _refuse_foreign_entry(existing: CorpusEntry, uri_r: str | None) -> None:
    """Raise :class:`ForeignEntryRefused` when a confined deposit's URI names another's entry.

    Runs before anything touches ``existing``: the capture release, the policy
    and project-key reconciles, and the unchanged-bytes return (
    rule 3; security review 2026-10-26-1, W2, W3, W52). Outside
    :func:`own_entries_only_for` it does nothing.
    """
    confined_to = _own_entries_depositor.get()
    if confined_to is not None and not _owns(confined_to, existing):
        raise ForeignEntryRefused(
            f"{uri_r} is held by an entry {existing.deposited_by!r} deposited; this key "
            f"deposits as {confined_to!r} and may not write another principal's entry. "
            "An operator key may append to it."
        )


async def _reconcile_masked_tags(
    session: AsyncSession, existing: CorpusEntry, tags: list[str] | None
) -> None:
    """Give an entry a ``LAZY`` enrolment adopts the request's masking tags (W21).

    The local refresh masks credentials only in an entry tagged ``rule-file``
    or ``memory-file`` (:data:`REFRESH_MASKED_TAGS`). An entry another
    depositor created at the path first keeps its own tags, so without this
    the refresh would archive the file's later bytes unmasked. Only those tags
    are added: neither changes the entry's observer scope.
    """
    missing = sorted((REFRESH_MASKED_TAGS & set(tags or [])) - set(existing.tags or []))
    if not missing:
        return
    await add_entry_tags(session, existing.entry_id, missing)
    log.info("Added masking tag(s) %s to entry %s on LAZY enrolment", missing, existing.entry_id)


def _foreign_local_entry(
    existing: CorpusEntry,
    *,
    deposited_by: str,
    source_type: str,
    untrusted_caller: bool,
    origin: str | None = None,
) -> bool:
    """Whether a content-hash match onto ``existing`` must not be joined (security review P19, P21).

    A ``file://`` entry names a file on the engine's disk. A deposit by another
    depositor whose bytes happen to match it (an HTTP upload of a public
    ``AGENTS.md``, a web capture with a rule file's body) would otherwise append
    to that entry and retype it, so it gets an entry of its own. A caller whose
    ``deposited_by`` is a free string (``untrusted_caller``, the HTTP upload
    route) may not join a ``LAZY`` one, which the engine re-reads from its own
    disk, or retype one, even under a matching name.

    Nor does a deposit join a ``file://`` entry of another host (``origin``,
    the entry's stored origin): two hosts' byte-identical files
    are two sources.
    """
    if not (existing.uri_r or "").startswith("file://"):
        return False
    if existing.deposited_by != deposited_by or foreign_origin(origin):
        return True
    return untrusted_caller and (
        existing.fetch_policy is FetchPolicy.LAZY or existing.source_type != source_type
    )


async def _reconcile_project_keys(
    session: AsyncSession,
    existing: CorpusEntry,
    tags: list[str] | None,
) -> None:
    """Add a re-deposit's project keys to an entry that is already attributed.

    Entry tags are otherwise written once, when the row is created, which
    froze an entry's project at whoever deposited it first: a transcript the
    audit stamped with nothing stayed keyless when the hook later saw the same
    session, and a document observed in a second project never recorded it.

    **Additive, and only among attributed entries.** A key is added when the
    entry is already keyed or is a keyless harness deposit. It is never added
    to a *global* entry — a hand deposit, a web page — because that would take
    an operator's deposit out of view for every other project; narrowing is an
    operator's act, not a side effect of someone re-depositing the same bytes.
    Nothing is ever removed. Each key added is recorded as an
    ``OBSERVER_SCOPE_KEY_ASSIGNED`` event with actor ``deposit``,
    so a reconcile is as visible in the event log as an operator's ``--assign``.
    """
    incoming = project_keys(tags)
    if not incoming:
        return
    harness_tags = get_config().observer_scope.harness_tags
    # A reference entry is global on every question surface.
    if classify_entry(existing.tags, harness_tags).everywhere:
        return
    missing = sorted(incoming - project_keys(existing.tags))
    if not missing:
        return
    # Deferred: corpus -> store is a pinned cycle-break seam (AGENTS.md § Deferred imports, case 1).
    from particles.store.event_store import EventRefKind, OperatorEventType, record_event

    await add_entry_tags(session, existing.entry_id, [project_tag(key) for key in missing])
    for key in missing:
        await record_event(
            session,
            actor="deposit",
            event_type=OperatorEventType.OBSERVER_SCOPE_KEY_ASSIGNED,
            refs=[(EventRefKind.CORPUS_ENTRY, existing.entry_id)],
            payload={"assigned": key},
        )
    log.info("Added project key(s) %s to entry %s", missing, existing.entry_id)


async def _reconcile_fetch_policy(
    session: AsyncSession,
    existing: CorpusEntry,
    requested: FetchPolicy | None,
) -> None:
    """Bring an existing entry's ``fetch_policy`` in line with an explicit request.

    ``write_entry_and_snapshot`` only sets the policy when it creates the entry
    row, so a re-deposit of a known URI-R would otherwise keep whatever policy
    the first deposit chose. The opposite is needed: an entry the
    harvest owns must be able to *enrol* in the refresh loop on a
    later run, including when the file has not changed at all.

    A ``None`` request is silence, not ``NEVER`` — it leaves the stored value
    alone.
    """
    if requested is None or existing.fetch_policy == requested:
        return
    row = await session.get(CorpusEntryRow, existing.entry_id)
    if row is None:
        return
    row.fetch_policy = requested.value
    await session.flush()
    log.info(
        "Updated fetch_policy for entry %s: %s → %s",
        existing.entry_id,
        existing.fetch_policy.value,
        requested.value,
    )


async def _unchanged_snapshot_id(
    session: AsyncSession,
    existing: CorpusEntry,
    content_hash: str,
    source_type: str,
    explicit_date: datetime | None,
) -> str | None:
    """The snapshot an unchanged re-deposit returns, or ``None`` when it must snapshot.

    Compared against the entry's **latest** snapshot only: bytes that match an
    older generation but not the newest are a real change (a revert) and get a
    snapshot of their own, so a ``MUTABLE`` entry's current generation still
    tracks the source. ``explicit_date`` is an operator-supplied authorship
    date; when it differs from the stored one the deposit is a re-dating and
    snapshots. A date derived from the bytes or the file mtime never counts, so
    a touched but unedited file stays unchanged.
    """
    if existing.source_type != source_type:
        return None
    latest = await get_latest_snapshot(session, existing.entry_id)
    if latest is None or latest.content_hash != content_hash:
        return None
    # An ABSENT latest record matches no deposit: its digest is the empty
    # body's, so without this a restored empty note would be skipped.
    if latest.warc_record_type == WarcRecordType.ABSENT:
        return None
    # The fetch ladder writes each REVISIT against the then-latest snapshot, which
    # may itself be a REVISIT, so walk the chain to the record that has the blob.
    snap: Snapshot | None = latest
    seen: set[str] = set()
    while (
        snap is not None
        and snap.warc_record_type == WarcRecordType.REVISIT
        and snap.refers_to
        and snap.snapshot_id not in seen
    ):
        seen.add(snap.snapshot_id)
        snap = await get_snapshot(session, snap.refers_to)
    holder = snap if snap is not None else latest
    if explicit_date is not None and _as_utc(holder.content_published_at) != _as_utc(explicit_date):
        return None
    return holder.snapshot_id


def _as_utc(value: datetime | None) -> datetime | None:
    """SQLite hands datetimes back naive; compare them as UTC."""
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=UTC)


def not_after(value: datetime | None, now: datetime) -> datetime | None:
    """``value``, or ``now`` when ``value`` is later (naive values read as UTC).

    No source may date itself after its deposit: a future date would order it
    after every later observation of the same lineage (security review N6;
    2026-10-24-2, P5). The clamp sits on the one write every deposit path takes,
    so a caller-declared date (an HTTP ``content_date`` or
    ``content_published_at``, a capture's frontmatter date, a split-by-date
    section heading, the CLI ``--date``) is held to it like a leading date line.
    """
    aware = _as_utc(value)
    if aware is not None and aware > now:
        return now
    return value


class ForeignEntryRefused(Exception):
    """A deposit under :func:`own_entries_only_for` would have written another principal's entry."""


#: The depositor whose deposits in the current scope may touch only its own
#: entries (:func:`own_entries_only_for`), or ``None``.
_own_entries_depositor: ContextVar[str | None] = ContextVar(
    "particles_own_entries_depositor", default=None
)


@contextlib.contextmanager
def own_entries_only_for(depositor: str) -> Iterator[None]:
    """Confine every deposit in this scope to ``depositor``'s own entries (rule 3).

    The engine's HTTP routes wrap an agent key's deposit in it, whatever path
    the deposit takes (the generic fetch, a domain importer, the text and file
    routes), since every one of them ends in :func:`write_entry_and_snapshot`:

    - a content-hash match takes only an entry ``depositor`` deposited, as
      ``own_entries_only`` does, so a match onto anyone else's entry yields a
      new entry of the agent's own;
    - a URI-R match onto another depositor's entry raises
      :class:`ForeignEntryRefused`, because a URI names one entry and the agent
      may not append to, retype or re-key another principal's. The route
      answers 409.

    The two harvester depositors count as one owner: the first-run audit
    deposits a memory file and the SessionEnd harvest later enrols the same
    entry, which keeps ``audit`` as its depositor.

    A confined principal chose what its deposit fetches, so the scope also
    withholds the operator's service credentials (``GITHUB_API_KEY``,
    ``NUMISTA_API_KEY``): the deposit reads only what the principal could read
    without them (security review 2026-11-17-1, RA1).
    """
    token = _own_entries_depositor.set(depositor)
    try:
        with withhold_service_credentials(f"a deposit confined to {depositor!r}"):
            yield
    finally:
        _own_entries_depositor.reset(token)


def _owners_of(depositor: str) -> frozenset[str]:
    return HARVEST_DEPOSITORS if depositor in HARVEST_DEPOSITORS else frozenset({depositor})


#: The local rule-file intake's depositors (``rules sync``, ``init claude-code``),
#: whose rule-file entries a harvester's push continues.
_RULE_INTAKE_DEPOSITORS = frozenset({"rule-sync", "init"})


def _owns(depositor: str, existing: CorpusEntry) -> bool:
    """Whether a confined deposit by ``depositor`` may write ``existing`` (rule 3).

    The harvester depositors count as one owner, and for a ``rule-file`` entry
    also count the local intake that first deposited it: a client's push of
    its rule files continues the entries its own `rules sync` made before the
    store moved. The route has already checked that the path
    lies under the key's rule roots.
    """
    if existing.deposited_by in _owners_of(depositor):
        return True
    return (
        depositor in HARVEST_DEPOSITORS
        and existing.deposited_by in _RULE_INTAKE_DEPOSITORS
        and RULE_FILE_TAG in (existing.tags or [])
    )


@_in_write_unit
async def write_entry_and_snapshot(
    session: AsyncSession,
    uri_r: str | None,
    source_type: str,
    mutability: Mutability,
    fetch_policy: FetchPolicy,
    content: bytes,
    content_hash: str,
    archive_path: str,
    deposited_by: str,
    tags: list[str],
    warc_record_type: WarcRecordType,
    etag: str | None = None,
    last_modified: datetime | None = None,
    author_id: str | None = None,
    content_published_at: datetime | None = None,
    content_date_explicit: bool = False,
    out_unchanged: list[bool] | None = None,
    identified_by_uri: bool = False,
    own_entries_only: bool = False,
    untrusted_caller: bool = False,
) -> tuple[str, str]:
    """Core deposit logic: check for existing entry, create/update, return IDs.

    **An unchanged re-deposit writes no snapshot**. When the matched
    entry's latest snapshot already carries ``content_hash`` and the entry's
    ``source_type`` is the one requested, the deposit returns the existing
    ``(entry_id, snapshot_id)`` and adds nothing, so no extraction work is
    queued. The returned snapshot is the one holding the bytes: a REVISIT's
    ``refers_to`` rather than the blob-less REVISIT itself. Changed content, or
    a changed ``source_type`` (the re-deposit-as-a-more-specific-type case
    below), appends a ``PENDING`` snapshot exactly as before. So does an
    operator's explicit authorship date (``content_date_explicit``, the CLI
    ``--date``) that differs from the stored one: re-depositing with ``--date``
    and then reindexing is the documented way to re-date an archival entry.
    Re-extracting an unchanged source on purpose is
    ``particles reindex --entry-ids``.

    ``out_unchanged`` (optional): when supplied, one bool is appended per call,
    ``True`` when the deposit was skipped as unchanged. The return shape stays
    a 2-tuple, so the many existing callers that unpack it are unaffected.

    ``identified_by_uri``: match the entry by ``uri_r`` alone and never by
    content hash (the vault walk's path identity).

    ``own_entries_only``: match by content hash only an entry ``deposited_by``
    deposited under the same scope tags and source type (an agent deposit; see
    :func:`deposit_text`). The matched entry's tags then already equal the
    incoming ones, so no project key is reconciled onto it, and its type is
    never changed.

    A content-hash match never joins another depositor's ``file://`` entry, and
    with ``untrusted_caller`` (an HTTP upload, whose ``deposited_by`` the caller
    chose) never joins a ``LAZY`` one or retypes one either
    (:func:`_foreign_local_entry`; security review P19, P21).

    A content-hash match never involves a network address on either side: a page
    is identified by its address alone, and its bytes served elsewhere, or
    deposited from a file, are another source (security review 2026-12-24-1,
    RE7).

    Neither tier joins a web capture's entry for another depositor
    (:data:`CAPTURE_DEPOSITORS`). A URI-R match releases the URL from the
    capture's entry, which keeps its snapshots, tags and depositor under no
    URI-R, and this deposit gets an entry of its own under the URL (security
    review 2026-10-25-2, R13).
    """
    content_published_at = not_after(content_published_at, datetime.now(UTC))
    # Check for existing entry: URI-R first, then content hash (deduplicates same
    # file deposited from different paths or re-deposited after a move) — except
    # for a keyed MUTABLE deposit, which is one project's own file.
    existing: CorpusEntry | None = None
    if uri_r:
        existing = await get_entry_by_uri(session, uri_r)
        if existing is not None:
            # A confined deposit is refused before the capture release, which
            # would change another principal's entry (security review
            # 2026-10-26-1, W52).
            _refuse_foreign_entry(existing, uri_r)
        if existing is not None and _foreign_capture_entry(existing, deposited_by=deposited_by):
            # The URL was named by a capture's frontmatter, which a third party
            # may have written; joining it would hand this deposit the capture's
            # depositor, tags and policy. The capture's entry keeps its
            # snapshots and gives up the URL, so the URL belongs to whoever
            # deposits it, in either order (security review 2026-10-25-2, R13).
            await _release_capture_uri(session, existing, deposited_by=deposited_by)
            existing = None
        if existing is not None:
            # Another host's file is never written; an unstamped one is adopted
            # (§5.2).
            await claim_named_entry(session, existing.entry_id, uri_r)
    if _own_entries_depositor.get() is not None:
        own_entries_only = True
    # A network address is one source, whoever serves the same bytes elsewhere: a
    # deposit from one joins no other entry, and no other deposit joins its
    # entry (security review 2026-12-24-1, RE7). Sharing one would record the
    # first address and trust for both, and let one site's edit retire what the
    # other still states.
    if (
        existing is None
        and not is_network_address(uri_r)
        and not _identified_by_uri_alone(mutability, tags, by_path=identified_by_uri)
    ):
        if own_entries_only:
            existing = await get_own_entry_by_content_hash(
                session, content_hash, deposited_by=deposited_by, scope_tags=tags
            )
            if existing is not None and existing.source_type != source_type:
                # An agent's deposit never retypes even its own entry: a
                # CONVERSATION entry retyped by an upload of the same bytes
                # would leave the agent-memory trust domain its beliefs rank
                # in (security review 2026-10-26-1, W35, Q32).
                existing = None
        else:
            # A generic deposit cannot reuse a Codex session as its source.
            existing = await get_entry_by_content_hash(
                session,
                content_hash,
                exclude_depositor=HARNESS_SOURCES["codex"].depositor,
                exclude_network=True,
            )
        if existing is not None and _keyed_deposit_onto_global_entry(existing, tags):
            # A project's deposit must not ride an operator's global entry into
            # view for every project just because the bytes match:
            # it gets an entry of its own, carrying its own key.
            existing = None
        if existing is not None and (
            _foreign_local_entry(
                existing,
                deposited_by=deposited_by,
                source_type=source_type,
                untrusted_caller=untrusted_caller,
                origin=await entry_origin(session, existing.entry_id),
            )
            or _foreign_capture_entry(existing, deposited_by=deposited_by)
        ):
            log.info(
                "Deposit matches local entry %s by content hash, but that entry is not this "
                "depositor's; depositing a new entry",
                existing.entry_id,
            )
            existing = None
        if existing is not None:
            log.info(
                "Deposit matched existing entry %s by content hash (skipping duplicate)",
                existing.entry_id,
            )
    if existing is not None:
        await _reconcile_project_keys(session, existing, tags)
        reused = await _unchanged_snapshot_id(
            session,
            existing,
            content_hash,
            source_type,
            content_published_at if content_date_explicit else None,
        )
        if reused is not None:
            log.info(
                "Deposit unchanged for entry %s (latest snapshot has this content hash); "
                "no new snapshot",
                existing.entry_id,
            )
            if out_unchanged is not None:
                out_unchanged.append(True)
            return existing.entry_id, reused
    # a metered agent key's deposit that stores a new snapshot is
    # counted against its cap here, inside the write unit, and its own
    # unmarked entry is marked; a deduplicated deposit returned above.
    metered_principal = await meter_deposit(session, existing.entry_id if existing else None)
    if out_unchanged is not None:
        out_unchanged.append(False)

    now = datetime.now(UTC)

    snap = Snapshot(
        captured_at=now,
        content_hash=content_hash,
        etag=etag,
        last_modified=last_modified,
        warc_record_type=warc_record_type,
        archive_path=archive_path,
        extraction_status=ExtractionStatus.PENDING,
        author_id=author_id,
        content_published_at=content_published_at,
    )
    snap_row = SnapshotRow.from_model(
        snap,
        entry_id=existing.entry_id if existing else "TBD",
    )

    if existing:
        snap_row.entry_id = existing.entry_id
        session.add(snap_row)
        # An agent route's new snapshot makes the entry an agent's.
        await stamp_entry_id(session, existing.entry_id)
        # If the new source_type is more specific than the existing one, update it.
        # This handles re-depositing a WEB_PAGE URL as WIKIDATA_API after the
        # domain-aware extractor is added. A confined deposit keeps the type, as
        # its content-hash match does: the type an agent's server answers with
        # would otherwise choose the entry's trust and extraction (security
        # review 2026-10-27-1, G58).
        if existing.source_type != source_type and own_entries_only:
            log.info(
                "Kept source_type %s for entry %s; a confined deposit does not retype it to %s",
                existing.source_type,
                existing.entry_id,
                source_type,
            )
        elif existing.source_type != source_type:
            row = await session.get(CorpusEntryRow, existing.entry_id)
            if row is not None:
                row.source_type = source_type
                log.info(
                    "Updated source_type for entry %s: %s → %s",
                    existing.entry_id,
                    existing.source_type,
                    source_type,
                )
        await session.flush()
        log.info("Added snapshot %s to existing entry %s", snap.snapshot_id, existing.entry_id)
        resolved_entry_id = existing.entry_id
    else:
        entry = CorpusEntry(
            uri_r=uri_r,
            source_type=source_type,
            mutability=mutability,
            fetch_policy=fetch_policy,
            created_at=now,
            deposited_by=deposited_by,
            tags=tags,
        )
        entry_row = CorpusEntryRow.from_model(entry)
        stamp_new_entry(entry_row)
        stamp_entry(entry_row)
        entry_row.metered_principal = metered_principal
        snap_row.entry_id = entry.entry_id
        session.add(entry_row)
        session.add(snap_row)
        await session.flush()
        log.info("Deposited new entry %s (snapshot %s)", entry.entry_id, snap.snapshot_id)
        resolved_entry_id = entry.entry_id

    # cap. 2: capture this document's supersession relation via the
    # genre adapter (the ADR adapter reads `supersedes:` / `superseded_by:`
    # frontmatter). A no-op for every non-genre source — the §6.6 rung-1.5 prior
    # follows the stamped relation transitively at reconciliation time. Stamped
    # in the re-deposit branch too, so an edited `supersedes:` is picked up.
    if get_config().document_supersession.enabled:
        from particles.corpus.supersession import (
            document_relation_for_content,
            set_document_relation,
        )

        relation = document_relation_for_content(content)
        if relation is not None:
            await set_document_relation(session, resolved_entry_id, relation)

    return resolved_entry_id, snap.snapshot_id


def blob_exists(content_hash: str) -> bool:
    """Cheap presence probe for a content-addressed blob — no read, no raise.

    Lets planners (reindex ``--dry-run`` / the upfront work plan) flag a
    snapshot whose extraction would fail with ``FileNotFoundError`` before
    any LLM spend. A malformed hash reports absent rather than raising.
    """
    try:
        return blob_path(content_hash).exists()
    except ValueError:
        return False


def blob_size(content_hash: str) -> int | None:
    """A blob's size in bytes, or ``None`` when it is absent — no read, no raise.

    The reindex work plan prices a re-extraction from it. A
    malformed hash reports absent, as :func:`blob_exists` does.
    """
    try:
        return blob_path(content_hash).stat().st_size
    except (ValueError, OSError):
        return None


def load_blob(content_hash: str) -> bytes:
    """Retrieve raw content from the blob store by SHA-256 hash.

    The read never follows a symlink, and returns only bytes that hash to
    ``content_hash`` (security review 2026-10-25, Q4; see
    :mod:`particles.corpus.blob_io`).

    Raises:
        FileNotFoundError: If no blob exists for the given hash, or the one
            there is refused (:class:`~particles.corpus.blob_io.BlobRefused`).
    """
    path = blob_path(content_hash)
    try:
        return read_blob(path.parent.parent, content_hash)
    except BlobRefused:
        raise
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Blob not found for hash {content_hash}") from exc


def _parse_last_modified(value: str | None) -> datetime | None:
    if not value:
        return None
    from email.utils import parsedate_to_datetime

    try:
        return parsedate_to_datetime(value)
    except Exception:
        return None
