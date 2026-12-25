# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""GitHub importer (Engine layer; moved from particles.extraction.github.importer).

``GitHubImporter`` is the single entry point for repo, gist, and Pages URLs.
It dispatches on URL pattern and writes blobs in the format
the matching extractor expects. The importer-only HTTP helpers
(``_fetch_last_commit_meta``, ``_fetch_gist_comments``, ``_clone_gist_files``,
``_parse_link_next``) move with the importer — none are referenced by the
Client-layer extractors. The shared URL/auth/HTTP helpers stay in
``particles.extraction.github._shared``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import stat
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import quote, unquote, urlsplit

from particles.config import get_config
from particles.corpus.fetch import FetchedSource
from particles.extraction.github._shared import (
    _GIST_RE,
    _PAGES_RE,
    _RAW_RE,
    _REPO_BLOB_RE,
    _REPO_ROOT_RE,
    GITHUB_API_BASE,
    SOURCE_TYPE_GIST,
    SOURCE_TYPE_PAGES,
    SOURCE_TYPE_REPO,
    _api_headers,
    _date_from_path,
    _github_get,
    _normalize_raw_url,
    _parse_gist_url,
    _parse_iso_utc,
    _parse_pages_url,
    _parse_repo_url,
    _raise_for_github_error,
)
from particles.http import (
    OtherHostAnswered,
    require_same_host,
    service_credential,
    service_credentials_withheld,
)
from particles.ingest.importers._author import author_id_for
from particles.url_safety import (
    Resolver,
    format_connect_pin,
    isolated_git_env,
    resolve_and_pin,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

log = logging.getLogger(__name__)


class _Fetched(NamedTuple):
    """One fetch's bytes plus the attribution the deposit stamps on the entry."""

    content: bytes
    author_id: str | None
    content_published_at: datetime | None
    detail: str


class GitHubImporter:
    """Single importer for GitHub repos, gists, and Pages."""

    def accepts_url(self, url: str) -> bool:
        return bool(
            _PAGES_RE.match(url)
            or _GIST_RE.match(url)
            or _RAW_RE.match(url)
            or _REPO_BLOB_RE.match(url)
            or _REPO_ROOT_RE.match(url)
        )

    async def refetch(self, uri_r: str) -> FetchedSource:
        """Fetch the entry again for ``particles corpus refresh``.

        A repo file and a gist are stored as the GitHub API serves them (a
        decoded file body; the gist JSON with its comments embedded), not as
        the page the URI-R names, so a refresh fetches the way the deposit did.
        """
        _source_type, _uri_r, fetched = await self._fetch(uri_r)
        return FetchedSource(fetched.content, fetched.author_id, fetched.content_published_at)

    async def deposit(
        self,
        session: AsyncSession,
        url: str,
        deposited_by: str,
        tags: list[str],
    ) -> tuple[str, str]:
        from particles.core.schema import FetchPolicy, Mutability, WarcRecordType
        from particles.corpus.deposit import save_blob, sha256, write_entry_and_snapshot

        source_type, canonical, fetched = await self._fetch(url)
        content = fetched.content
        content_hash = sha256(content)
        archive_path = save_blob(content, content_hash)
        log.info(
            "Deposited GitHub %s (%d bytes, author=%s, published=%s)",
            fetched.detail,
            len(content),
            fetched.author_id,
            fetched.content_published_at,
        )
        return await write_entry_and_snapshot(
            session=session,
            uri_r=canonical,
            source_type=source_type,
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

    async def _fetch(self, url: str) -> tuple[str, str, _Fetched]:
        """Classify ``url`` and fetch it: ``(source_type, uri_r, fetched)``."""
        log.debug("GitHubImporter: parsing %s", url)
        withheld = service_credentials_withheld()
        if withheld is not None:
            log.debug("GitHubImporter: GITHUB_API_KEY withheld (%s)", withheld)
        else:
            auth_present = service_credential("github") is not None
            log.debug("GitHubImporter: GITHUB_API_KEY %s", "set" if auth_present else "not set")
        # Pages first — it's the only pattern on a *.github.io host.
        pages = _parse_pages_url(url)
        if pages is not None:
            username, path = pages
            log.debug("GitHubImporter: classified as PAGES (user=%s)", username)
            return SOURCE_TYPE_PAGES, url, await _fetch_pages(url, username, path)
        gist = _parse_gist_url(url)
        if gist is not None:
            log.debug("GitHubImporter: classified as GIST (id=%s)", gist[1])
            return SOURCE_TYPE_GIST, url, await _fetch_gist(url, gist[1])
        canonical = _normalize_raw_url(url)
        parsed = _parse_repo_url(canonical)
        if parsed is not None:
            owner, repo, branch, file_path = parsed
            log.debug(
                "GitHubImporter: classified as REPO (owner=%s, repo=%s, branch=%s, path=%s)",
                owner,
                repo,
                branch,
                file_path,
            )
            return SOURCE_TYPE_REPO, canonical, await _fetch_repo(owner, repo, branch, file_path)
        raise ValueError(f"URL not recognised by GitHubImporter: {url}")


# -- repo -------------------------------------------------------------------


async def _fetch_repo(owner: str, repo: str, branch: str | None, path: str | None) -> _Fetched:
    from particles.http import particles_client

    async with particles_client(extra_headers=_api_headers()) as client:
        if path is None:
            api_url = _repo_api_url(owner, repo, "readme")
        else:
            api_url = _repo_api_url(owner, repo, "contents", path)
            if branch:
                api_url = f"{api_url}?ref={_ref_param(branch)}"
        resp = await _github_get(client, api_url)
        require_same_host(resp, api_url)
        _raise_for_github_error(resp, api_url)
        api_data: dict[str, Any] = resp.json()

        encoding = str(api_data.get("encoding") or "base64")
        content_b64 = str(api_data.get("content") or "")
        if encoding == "base64":
            content = base64.b64decode(content_b64) if content_b64 else b""
        else:
            content = content_b64.encode("utf-8", errors="replace")

        actual_path = str(api_data.get("path") or path or "README")

        # Everything about the author is asked of the repository GitHub says
        # served the file, never of the one the address names: a renamed or
        # transferred repository's old address names another (RC12).
        served = _parse_repo_url(str(api_data.get("html_url") or ""))
        s_owner, s_repo = served[:2] if served else (owner, repo)
        author_id, content_published_at = await _fetch_last_commit_meta(
            client, s_owner, s_repo, actual_path, branch
        )
        if served is None:
            author_id = None
        elif author_id is None and await _is_own_branch(client, s_owner, s_repo, branch):
            author_id = author_id_for("github", s_owner)
    return _Fetched(content, author_id, content_published_at, f"repo {owner}/{repo}/{actual_path}")


# -- gist -------------------------------------------------------------------


async def _fetch_gist(url: str, gist_id: str) -> _Fetched:
    from particles.http import TransientHttpError, get_with_retry, particles_client

    api_url = f"{GITHUB_API_BASE}/gists/{gist_id}"
    # Try the REST API first. Large gists trip an internal serialization
    # limit on GitHub's side and return a stable cached 502 — when that
    # happens we clone the gist's git repo (anonymous, public-only) and
    # synthesize a gist-shaped JSON blob so the extractor is unchanged.
    try:
        async with particles_client(extra_headers=_api_headers()) as client:
            resp = await get_with_retry(client, api_url, label="GitHub API")
            require_same_host(resp, api_url)
            _raise_for_github_error(resp, api_url)
            data: dict[str, Any] = resp.json()
            comments = await _fetch_gist_comments(client, gist_id)
    except TransientHttpError as exc:
        log.warning(
            "GitHub gist API exhausted retries for %s; falling back to git clone: %s",
            gist_id,
            exc,
        )
        return await _fetch_gist_via_git(gist_id)

    login = ((data.get("owner") or {}) if isinstance(data.get("owner"), dict) else {}).get("login")
    author_id = author_id_for("github", login)
    content_published_at = _parse_iso_utc(data.get("updated_at") or data.get("created_at"))

    # Embed comments in the stored envelope so extraction is reproducible
    # from the snapshot blob alone (no second API call at extract time).
    data["comments"] = comments
    content = json.dumps(data, sort_keys=True).encode()
    return _Fetched(
        content, author_id, content_published_at, f"gist {gist_id} ({len(comments)} comments)"
    )


async def _fetch_gist_via_git(gist_id: str) -> _Fetched:
    """Fallback for gists too large for the REST API.

    Gists are real git repos hosted at ``https://gist.github.com/{id}.git``.
    Public gists clone anonymously over HTTPS without a token. We
    synthesize a JSON envelope shaped like the REST API response so
    ``GitHubGistExtractor`` needs no changes — losing ``description``, the
    owner and precise ``created_at`` (we approximate ``updated_at`` with the
    last-commit committer date).

    The owner is left out because nothing here vouches for it: the clone
    addresses the gist by id alone, so the login in the URL can be anyone's
    (RC12).

    Comments are still fetched via the REST API (a separate endpoint that
    works even when ``/gists/{id}`` returns a stable 5xx for large blobs).
    """
    from particles.http import particles_client

    files, last_commit_iso = await _clone_gist_files(gist_id)

    async with particles_client(extra_headers=_api_headers()) as client:
        comments = await _fetch_gist_comments(client, gist_id)

    envelope = {
        "id": gist_id,
        "description": "",
        "owner": None,
        "files": files,
        "comments": comments,
        "created_at": last_commit_iso,
        "updated_at": last_commit_iso,
        "_fallback": "git-clone",
    }
    content = json.dumps(envelope, sort_keys=True).encode()
    return _Fetched(
        content,
        None,
        _parse_iso_utc(last_commit_iso),
        f"gist {gist_id} via git fallback ({len(files)} files, {len(comments)} comments)",
    )


# -- pages ------------------------------------------------------------------


async def _fetch_pages(url: str, username: str, path: str) -> _Fetched:
    from email.utils import parsedate_to_datetime

    from particles.http import particles_client

    async with particles_client() as client:
        resp = await _github_get(client, url)
    _raise_for_github_error(resp, url)
    content = resp.content

    content_published_at = _date_from_path(path)
    if content_published_at is None:
        lm = resp.headers.get("Last-Modified")
        if lm:
            try:
                parsed = parsedate_to_datetime(lm)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                content_published_at = parsed
            except (TypeError, ValueError):
                content_published_at = None
    # GitHub vouches for the account only where ``<username>.github.io`` itself
    # served the page. A custom domain is reached by a redirect, and whoever
    # holds it now need not be the account (RD2, RD5).
    try:
        require_same_host(resp, url)
        author_id = author_id_for("github", username)
    except OtherHostAnswered as exc:
        log.info("No author recorded for %s: %s", url, exc)
        author_id = None
    return _Fetched(content, author_id, content_published_at, f"Pages {url}")


# ---------------------------------------------------------------------------
# Importer-only HTTP fetchers
# ---------------------------------------------------------------------------


def _vouched_commit_author(commit: dict[str, Any]) -> str | None:
    """The commit's author login, when GitHub verified that this account wrote it.

    A commit's author is an email address anyone can type, and GitHub shows the
    account it belongs to. A verified signature proves the committer only, so
    the author counts when it is that same account, or when GitHub made the
    commit itself (``web-flow``) for the author who was signed in (RC12).
    """

    def login(role: str) -> str | None:
        block = commit.get(role)
        value = block.get("login") if isinstance(block, dict) else None
        return value if isinstance(value, str) else None

    detail = commit.get("commit")
    verification = detail.get("verification") if isinstance(detail, dict) else None
    if not isinstance(verification, dict) or verification.get("verified") is not True:
        return None
    author = login("author")
    return author if author and login("committer") in (author, "web-flow") else None


def _repo_api_url(owner: str, repo: str, *rest: str) -> str:
    """The API address of something in one repository, and never in another.

    The HTTP client collapses ``..`` segments, so a path taken from an address
    could otherwise name a different repository from the one the author checks
    ask about (RC12). Each part is decoded once, checked, and quoted.

    Raises:
        ValueError: When a segment is empty, ``.`` or ``..``, or the owner or
            repository holds a slash.
    """
    segments = [unquote(owner), unquote(repo)]
    if any("/" in s for s in segments):
        raise ValueError(f"Not a GitHub repository: {owner}/{repo}")
    segments += [s for part in rest for s in unquote(part).split("/")]
    if any(s in ("", ".", "..") for s in segments):
        raise ValueError(f"Not a path in a GitHub repository: {'/'.join(segments)}")
    return f"{GITHUB_API_BASE}/repos/" + "/".join(quote(s, safe="") for s in segments)


def _ref_param(branch: str) -> str:
    """A URL's ref as one query value, so it cannot add parameters of its own."""
    return quote(unquote(branch), safe="")


async def _is_own_branch(client: Any, owner: str, repo: str, branch: str | None) -> bool:
    """Whether the ref is a branch of the repository, which only its writers can move.

    GitHub also serves a fork's commits, by commit id, and a pull request's
    under the parent repository's address, so any other ref says nothing about
    the owner (RC12). No ref is the default branch. A failed lookup is a no.
    """
    if branch is None:
        return True
    if unquote(branch) in (".", ".."):
        return False
    url = f"{_repo_api_url(owner, repo, 'branches')}/{_ref_param(branch)}"
    try:
        resp = await _github_get(client, url)
        require_same_host(resp, url)
        found = resp.json() if resp.status_code == 200 else None
    except Exception as exc:  # noqa: BLE001 (best-effort metadata, never a failed deposit)
        log.warning("branches API call failed for %s/%s: %s", owner, repo, exc)
        return False
    return isinstance(found, dict) and found.get("name") == unquote(branch)


async def _fetch_last_commit_meta(
    client: Any,
    owner: str,
    repo: str,
    path: str,
    branch: str | None,
) -> tuple[str | None, datetime | None]:
    """Return (author_id, committer_date) from the latest commit touching path.

    The author is ``None`` unless GitHub vouches for it (:func:`_vouched_commit_author`).
    """
    commits_url = f"{_repo_api_url(owner, repo, 'commits')}?path={quote(path)}&per_page=1"
    if branch:
        commits_url = f"{commits_url}&sha={_ref_param(branch)}"
    try:
        resp = await _github_get(client, commits_url)
        require_same_host(resp, commits_url)
    except Exception as exc:
        # Best-effort metadata; never block the deposit if this fails.
        log.warning("commits API call failed for %s/%s: %s", owner, repo, exc)
        return None, None
    if resp.status_code != 200:
        return None, None
    commits = resp.json()
    if not isinstance(commits, list) or not commits:
        return None, None
    first = commits[0]
    author_id = author_id_for("github", _vouched_commit_author(first))
    commit_block = first.get("commit") or {}
    committer = commit_block.get("committer") if isinstance(commit_block, dict) else None
    date_str = committer.get("date") if isinstance(committer, dict) else None
    return author_id, _parse_iso_utc(date_str if isinstance(date_str, str) else None)


_LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel="next"')


def _parse_link_next(link_header: str | None) -> str | None:
    """Return the URL marked ``rel="next"`` in a GitHub Link header, or None.

    GitHub paginated endpoints return a header like
    ``<...?page=2>; rel="next", <...?page=10>; rel="last"``; this picks
    out just the ``next`` URL for clean iteration. Returns None when
    there is no next page (i.e. we're on the last one).
    """
    if not link_header:
        return None
    m = _LINK_NEXT_RE.search(link_header)
    return m.group(1) if m else None


async def _fetch_gist_comments(client: Any, gist_id: str) -> list[dict[str, Any]]:
    """Fetch a gist's comments via the GitHub REST API, paginating until done.

    Pagination follows the ``Link: …; rel="next"`` header until no
    next-link is present. A configurable ceiling
    ``github.gist_max_comments`` remains as an abuse-stop for
    mis-authenticated runs; set it to 0 to disable the cap.

    Best-effort: a failure on any page logs a warning and returns what we
    have so far. Comments are not load-bearing for the gist body, so a
    failure here must never block the deposit.

    Each item retains GitHub's shape: ``{"user": {"login": ...}, "body": ...,
    "created_at": ..., "updated_at": ...}``. We pass the API response through
    nearly unchanged so reindex can re-derive the rendered text.
    """
    cap = get_config().github.gist_max_comments
    out: list[dict[str, Any]] = []
    url: str | None = f"{GITHUB_API_BASE}/gists/{gist_id}/comments?per_page=100"
    while url is not None:
        try:
            resp = await _github_get(client, url)
            require_same_host(resp, url)
        except Exception as exc:
            log.warning("gist comments fetch failed for %s at %s: %s", gist_id, url, exc)
            break
        if resp.status_code != 200:
            log.info(
                "gist comments fetch returned HTTP %d for %s at %s; stopping",
                resp.status_code,
                gist_id,
                url,
            )
            break
        raw = resp.json()
        if not isinstance(raw, list):
            break
        for c in raw:
            if not isinstance(c, dict):
                continue
            user = c.get("user") if isinstance(c.get("user"), dict) else {}
            login = (user or {}).get("login", "")
            body = c.get("body", "")
            if not isinstance(login, str) or not isinstance(body, str):
                continue
            out.append(
                {
                    "user": {"login": login},
                    "body": body,
                    "created_at": c.get("created_at"),
                    "updated_at": c.get("updated_at"),
                }
            )
            if cap and len(out) >= cap:
                log.info(
                    "gist comments fetch hit cap %d for %s; raise "
                    "github.gist_max_comments to fetch more",
                    cap,
                    gist_id,
                )
                return out
        link_header = resp.headers.get("Link") if hasattr(resp, "headers") else None
        url = _parse_link_next(link_header)
        if url is not None and not _same_api_origin(url):
            # The client carries the GITHUB_API_KEY bearer as a default header,
            # and a next link is a fresh request, not a redirect, so httpx's
            # cross-origin header strip never runs (D45).
            log.warning(
                "gist comments for %s: refusing a next page off the GitHub API host (%s)",
                gist_id,
                url,
            )
            break
    return out


def _same_api_origin(url: str) -> bool:
    """True iff ``url`` has the scheme, host and port of ``GITHUB_API_BASE``."""
    want = urlsplit(GITHUB_API_BASE)
    got = urlsplit(url)
    return (got.scheme.lower(), got.hostname, got.port) == (
        want.scheme.lower(),
        want.hostname,
        want.port,
    )


_GIST_CLONE_HOST = "gist.github.com"


async def _clone_gist_files(
    gist_id: str,
    *,
    resolve: Resolver | None = None,
) -> tuple[dict[str, dict[str, str]], str | None]:
    """Shallow-clone a public gist and return its file contents + last-commit ISO date.

    Returns a mapping shaped like the GitHub gist API's ``files`` field
    (``{filename: {"content": "<utf-8 text>"}}``) plus the last commit's
    ISO-8601 committer date (or ``None`` if git log returned nothing).

    ``resolve`` is the injectable resolver seam; ``None`` uses real
    DNS. Unit tests stub it so no test touches the network.

    Raises:
        UnsafeUrlError: fail-closed, if the clone host does not resolve or
            resolves to a private/reserved address — before git is spawned.
    """
    clone_url = f"https://{_GIST_CLONE_HOST}/{gist_id}.git"

    # Pin the clone's connection to addresses vetted in *this* process, so the
    # validated address is the connected address — the git-side
    # equivalent of `curl --resolve`, and of the validating transport for httpx.
    # git verifies the certificate against the real hostname regardless, so the
    # pin adds no downgrade. Known asymmetry: git silently ignores unknown
    # `http.*` config, so on a libcurl without CURLOPT_RESOLVE the pin becomes a
    # no-op rather than an error (accepted — it degrades to exactly the host-pin
    # + https-only + no-redirect posture that preceded this, never below it;
    # runtime verification deferred).
    pin = format_connect_pin(
        _GIST_CLONE_HOST, 443, resolve_and_pin(_GIST_CLONE_HOST, resolve=resolve)
    )

    with (
        tempfile.TemporaryDirectory(prefix="particles-gist-") as tmpdir,
        tempfile.TemporaryDirectory(prefix="particles-gist-home-") as git_home,
    ):
        # The clone runs under no system or global git config and an empty
        # HOME (N13, SECURITY_REVIEW_20261024-1): a filter driver the operator
        # configured (a stock ``git lfs install`` defines one) would otherwise
        # run for any path the cloned ``.gitattributes`` assigns it, and
        # git-lfs fetches from wherever a committed ``.lfsconfig`` says,
        # outside the pin below and ``network.egress``. Only https is allowed,
        # so no redirect can downgrade the transport, and every inherited
        # ``GIT_*`` variable is dropped: from a hook, GIT_INDEX_FILE makes the
        # clone overwrite the outer repository's index, and GIT_DIR points the
        # ``log`` below at it.
        git_env = isolated_git_env(os.environ, home=git_home)
        try:
            proc = await asyncio.create_subprocess_exec(
                "git",
                "-c",
                f"http.curloptResolve={pin}",
                # A gist is a git repository, so it can hold a mode-120000
                # symlink entry. Checked out as plain files, a link becomes a
                # file holding its target path and never reaches outside the
                # clone (D7, SECURITY_REVIEW_20261023-1). ``_read_clone_files``
                # refuses links as well, for a git that ignores this setting.
                "-c",
                "core.symlinks=false",
                "-c",
                "http.followRedirects=false",
                "clone",
                "--depth=1",
                "--quiet",
                clone_url,
                tmpdir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=git_env,
            )
        except FileNotFoundError as exc:
            raise ValueError(
                "git binary not found; required for the gist fallback. "
                "Install git or use a smaller gist that the REST API can serve."
            ) from exc
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise ValueError(
                f"git clone failed for gist {gist_id}: "
                f"{stderr.decode(errors='replace')[:200].strip()}"
            )

        # Last commit's committer date — best approximation of updated_at
        ts_proc = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            tmpdir,
            "log",
            "-1",
            "--format=%cI",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=git_env,
        )
        ts_stdout, _ = await ts_proc.communicate()
        last_commit_iso: str | None = ts_stdout.decode().strip() or None

        files = _read_clone_files(Path(tmpdir), max_bytes=get_config().http.max_bytes)

    return files, last_commit_iso


def _read_clone_files(root: Path, *, max_bytes: int) -> dict[str, dict[str, str]]:
    """Read the top-level regular files of a cloned tree, gist-API shaped.

    Only regular files whose real path lies inside ``root`` are read. A
    symlink, a directory or any other entry is skipped, and the open refuses a
    link with ``O_NOFOLLOW``, so a link planted in the cloned repository can
    never pull a local file into the corpus (D7, SECURITY_REVIEW_20261023-1).
    The bytes read are capped at ``max_bytes`` per file and in total, matching
    the cap on a fetched HTTP body.

    Raises:
        ValueError: if one file, or all files together, exceed ``max_bytes``.
    """
    files: dict[str, dict[str, str]] = {}
    real_root = root.resolve()
    total = 0
    for entry in sorted(root.iterdir()):
        if entry.name == ".git":
            continue
        st = entry.lstat()
        if not stat.S_ISREG(st.st_mode):
            if stat.S_ISLNK(st.st_mode):
                log.warning("gist clone: skipping symlink %r", entry.name)
            continue
        if not entry.resolve().is_relative_to(real_root):
            log.warning("gist clone: skipping %r, which resolves outside the clone", entry.name)
            continue
        fd = os.open(entry, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as fh:
            raw = fh.read(max_bytes - total + 1)
        total += len(raw)
        if total > max_bytes:
            raise ValueError(
                f"gist clone exceeds the {max_bytes}-byte cap (http.max_bytes) at {entry.name!r}"
            )
        try:
            body = raw.decode("utf-8")
        except UnicodeDecodeError:
            body = raw.decode("utf-8", errors="replace")
        files[entry.name] = {"content": body}
    return files
