# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""What an importer may conclude from a URL and a response (security review RC9, RC12).

Two class guards over every registered importer: it claims a URL only when the
URL's host is its site, and it stamps an author only through
``author_id_for``, whose callers pass an account the fetched host vouched for.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

import pytest

import particles.ingest.importers as importers_package
from particles.ingest.importers._author import author_id_for
from particles.ingest.importers.registry import get_importers

#: One URL each fixed-site importer accepts. Mastodon is not here: any host may
#: run an instance, so it claims by path on purpose.
SITES = {
    "WikidataImporter": "https://www.wikidata.org/wiki/Q42",
    "NomismaImporter": "http://nomisma.org/id/denarius",
    "NumistaImporter": "https://en.numista.com/catalogue/index.php",
    "RedditImporter": "https://www.reddit.com/r/a/comments/abc123/title/",
    "HackerNewsImporter": "https://news.ycombinator.com/item?id=1",
    "GitHubImporter": "https://github.com/a/b",
}
ANY_HOST = {"MastodonImporter"}


def test_every_importer_is_classified() -> None:
    assert {type(i).__name__ for i in get_importers()} == SITES.keys() | ANY_HOST


@pytest.mark.parametrize("name", sorted(SITES))
def test_an_importer_claims_only_its_own_host(name: str) -> None:
    importer = next(i for i in get_importers() if type(i).__name__ == name)
    url = SITES[name]
    scheme, rest = url.split("://", 1)
    host = rest.split("/", 1)[0]
    assert importer.accepts_url(url), "control: the importer accepts its own site"
    foreign = [
        f"https://other.example/{rest}",
        f"https://other.example/{url}",
        f"https://other.example/?u={rest}",
        f"https://other.example/#{rest}",
        f"https://{host}@other.example/{rest}",
        f"{scheme}://{host}.other.example/{rest.split('/', 1)[1]}",
        f"{scheme}://evil{rest}",
    ]
    assert [u for u in foreign if importer.accepts_url(u)] == []


def test_every_author_is_built_by_the_one_helper() -> None:
    """No importer writes an ``author_id`` value of its own."""
    offenders = []
    for path in sorted(Path(importers_package.__file__).parent.glob("*.py")):
        if path.name == "_author.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
            named = any(isinstance(t, ast.Name) and t.id == "author_id" for t in targets)
            if named and not _is_vouched(node.value):  # type: ignore[attr-defined]
                offenders.append(f"{path.name}:{node.lineno}")  # type: ignore[attr-defined]
            if isinstance(node, ast.Call):
                offenders += [
                    f"{path.name}:{kw.value.lineno}"
                    for kw in node.keywords
                    if kw.arg == "author_id" and not isinstance(kw.value, ast.Name | ast.Attribute)
                ]
            if isinstance(node, ast.JoinedStr) and _spells_an_author(node):
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == []


def _is_vouched(value: ast.expr) -> bool:
    if isinstance(value, ast.Constant):
        return value.value is None
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "author_id_for"
    )


def _spells_an_author(node: ast.JoinedStr) -> bool:
    first = node.values[0] if node.values else None
    return isinstance(first, ast.Constant) and str(first.value).startswith(
        ("github:", "mastodon:", "hn:", "reddit:")
    )


@pytest.mark.parametrize(
    ("account", "instance", "expected"),
    [
        ("ada", None, "github:ada"),
        ("", None, None),
        (None, None, None),
        (7, None, None),
        ("a b", None, None),
        ("ada", "Social.Example", "github:ada@social.example"),
        ("ada@social.example", "social.example", "github:ada@social.example"),
        ("ada@elsewhere.example", "social.example", None),
        ("@social.example", "social.example", None),
    ],
)
def test_author_id_for(account: object, instance: str | None, expected: str | None) -> None:
    assert author_id_for("github", account, instance=instance) == expected


@pytest.mark.parametrize(
    ("ref", "branches", "expected"),
    [
        (None, {}, "github:trusted"),
        ("main", {"main": "main"}, "github:trusted"),
        ("feature%2Fx", {"feature%2Fx": "feature/x"}, "github:trusted"),
        ("0123456789abcdef0123456789abcdef01234567", {}, None),
        ("refs%2Fpull%2F1%2Fhead", {}, None),
        ("main&ref=0123456789abcdef", {"main": "main"}, None),
    ],
)
async def test_a_repositorys_owner_is_named_only_for_its_own_branch(
    monkeypatch: pytest.MonkeyPatch, ref: str | None, branches: dict[str, str], expected: str | None
) -> None:
    """GitHub serves a fork's commit under the parent's address, by commit id (RC12)."""
    import base64
    from typing import Any
    from unittest.mock import AsyncMock, MagicMock

    import particles.http
    from particles.ingest.importers import github

    asked: list[str] = []

    async def get(_client: Any, url: str) -> Any:
        asked.append(url)
        resp = MagicMock(status_code=200, url=url)
        if "/branches/" in url:
            name = branches.get(url.rsplit("/", 1)[1])
            resp.status_code = 200 if name else 404
            resp.json.return_value = {"name": name}
        elif "/commits?" in url:
            resp.json.return_value = [{"commit": {"verification": {"verified": False}}}]
        else:
            resp.json.return_value = {
                "path": "a&sha=main.md",
                "content": base64.b64encode(b"# x").decode(),
                "html_url": "https://github.com/trusted/repo/blob/x/a.md",
            }
        return resp

    monkeypatch.setattr(github, "_github_get", get)
    monkeypatch.setattr(github, "_raise_for_github_error", lambda *_: None)
    context = MagicMock(__aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=False))
    monkeypatch.setattr(particles.http, "particles_client", lambda **_: context)
    fetched = await github._fetch_repo("trusted", "repo", ref, "a.md" if ref else None)
    assert fetched.author_id == expected
    commits = next(u for u in asked if "/commits?" in u)
    assert commits.count("&sha=") == (1 if ref else 0), "a file name adds no parameter"


@pytest.mark.parametrize(
    "path",
    ["../../../victim/repo/contents/a.md", "%2e%2e/a.md", "a/..%2f../b", "./a.md", "a//b", ""],
)
async def test_a_path_never_leaves_the_repository_the_address_names(path: str) -> None:
    """The HTTP client collapses dot segments, so they are refused first (RC12)."""
    from particles.ingest.importers import github

    with pytest.raises(ValueError, match="Not a path"):
        await github._fetch_repo("mallory", "repo", "main", path)
    for owner, repo in (("..", "repo"), ("a", ".."), ("a%2fb", "repo")):
        with pytest.raises(ValueError, match="Not a"):
            github._repo_api_url(owner, repo, "readme")


def test_a_repository_address_survives_the_http_client_unchanged() -> None:
    import httpx

    from particles.ingest.importers import github

    url = github._repo_api_url("a", "b", "contents", "d%20e/f?g#h/..i/\\..")
    assert url.endswith("/repos/a/b/contents/d%20e/f%3Fg%23h/..i/%5C..")
    assert httpx.URL(url).raw_path.decode() == url.removeprefix("https://api.github.com")


def test_every_repository_address_is_built_by_the_one_helper() -> None:
    from particles.ingest.importers import github

    source = Path(github.__file__).read_text(encoding="utf-8")
    assert source.count("GITHUB_API_BASE}/repos/") == 1, "build it with _repo_api_url"


@pytest.mark.parametrize(
    ("html_url", "expected"),
    [("https://github.com/newowner/renamed/blob/main/a.md", "github:newowner"), (None, None)],
)
async def test_the_author_checks_ask_the_repository_that_served_the_file(
    monkeypatch: pytest.MonkeyPatch, html_url: str | None, expected: str | None
) -> None:
    import httpx

    import particles.http
    from particles.ingest.importers import github

    asked: list[str] = []

    def serve(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if "/branches/" in request.url.path:
            return httpx.Response(200, json={"name": "main"})
        if request.url.path.endswith("/commits"):
            return httpx.Response(200, json=[{"commit": {}}])
        return httpx.Response(200, json={"path": "a.md", "content": "", "html_url": html_url})

    async def get(client: httpx.AsyncClient, url: str) -> httpx.Response:
        return await client.get(url)

    monkeypatch.setattr(github, "_github_get", get)
    monkeypatch.setattr(
        particles.http,
        "particles_client",
        lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(serve)),
    )
    fetched = await github._fetch_repo("oldowner", "repo", "main", "a.md")
    assert fetched.author_id == expected
    if html_url:
        assert asked[1:] == [
            "/repos/newowner/renamed/commits",
            "/repos/newowner/renamed/branches/main",
        ]


# ---------------------------------------------------------------------------
# A redirect puts another host behind the address (RD2, RD5)
# ---------------------------------------------------------------------------

#: Addresses whose importer can name an author, one per route that does.
AUTHORED = {
    "GitHubImporter": [
        "https://github.com/trusted/repo/blob/main/a.md",
        "https://gist.github.com/trusted/0123456789abcdef0123456789abcdef",
        "https://trusted.github.io/post",
    ],
    "HackerNewsImporter": ["https://news.ycombinator.com/item?id=1"],
    "MastodonImporter": ["https://social.example/@trusted/1"],
    "RedditImporter": ["https://www.reddit.com/r/a/comments/abc123/title/"],
}
#: Importers whose sites name no author, so a refresh has none to lose.
UNAUTHORED = {"WikidataImporter", "NomismaImporter", "NumistaImporter"}


def test_every_importer_says_whether_it_names_an_author() -> None:
    assert {type(i).__name__ for i in get_importers()} == AUTHORED.keys() | UNAUTHORED


def _site_answer(path: str, text: str) -> object:
    """One JSON body per API path, each naming ``trusted`` as the author."""
    import base64

    if "/branches/" in path:
        return {"name": "main"}
    if path.endswith("/commits"):
        return [{"commit": {"verification": {"verified": False}}}]
    if "/contents/" in path:
        return {
            "path": "a.md",
            "content": base64.b64encode(text.encode()).decode(),
            "html_url": "https://github.com/trusted/repo/blob/main/a.md",
        }
    if path.startswith("/gists/"):
        if path.endswith("/comments"):
            return []
        return {"owner": {"login": "trusted"}, "files": {"a.md": {"content": text}}}
    if path.startswith("/v0/item/"):
        return {"id": 1, "by": "trusted", "title": text, "time": 1}
    if path.endswith("/context"):
        return {"ancestors": [], "descendants": []}
    if path.startswith("/api/v1/statuses/"):
        return {"id": "1", "account": {"acct": "trusted"}, "content": text}
    if path == "/api/posts/ids":
        return {"data": [{"id": "abc123", "author": "trusted", "title": text}]}
    if path == "/api/comments/tree":
        return {"data": []}
    return text  # the Pages document


class _Sites:
    """Every site over the real client and transport; ``redirect`` sends each hop elsewhere."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import ipaddress

        import httpx

        self.redirect = False
        self.text = "one"
        self.served: list[str] = []

        async def send(_self: object, request: httpx.Request) -> httpx.Response:
            host = request.headers["host"]
            if self.redirect and host != "elsewhere.example":
                location = f"https://elsewhere.example{request.url.raw_path.decode()}"
                return httpx.Response(301, headers={"Location": location}, request=request)
            self.served.append(host)
            return httpx.Response(
                200, json=_site_answer(request.url.path, self.text), request=request
            )

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
        monkeypatch.setattr(
            "particles.url_safety._resolve_all",
            lambda _host: [ipaddress.ip_address("93.184.216.34")],
        )


_ROUTES = [(name, url) for name, urls in sorted(AUTHORED.items()) for url in urls]


@pytest.mark.parametrize(("name", "url"), _ROUTES)
async def test_no_author_is_recorded_for_another_hosts_answer(
    monkeypatch: pytest.MonkeyPatch, name: str, url: str
) -> None:
    importer = next(i for i in get_importers() if type(i).__name__ == name)
    sites = _Sites(monkeypatch)
    vouched = (await importer.refetch(url)).author_id  # type: ignore[attr-defined]
    assert vouched is not None and "trusted" in vouched, "control: the site names an author"
    sites.redirect = True
    sites.served.clear()
    try:
        fetched = await importer.refetch(url)  # type: ignore[attr-defined]
    except (ValueError, RuntimeError):
        assert "github.io" not in url, "a Pages site on its own domain can still be read"
        return
    assert set(sites.served) == {"elsewhere.example"}
    assert fetched.author_id is None


@pytest.mark.parametrize(("name", "url"), _ROUTES)
async def test_a_refresh_records_the_author_its_deposit_recorded(
    db_session: object, monkeypatch: pytest.MonkeyPatch, name: str, url: str
) -> None:
    """An ``AUTHOR`` trust statement still applies to the author's own edit (RD3)."""
    from particles.corpus.fetch import maybe_refetch
    from particles.corpus.store import get_snapshot

    importer = next(i for i in get_importers() if type(i).__name__ == name)
    sites = _Sites(monkeypatch)
    entry_id, snapshot_id = await importer.deposit(db_session, url, "operator", [])  # type: ignore[arg-type]
    before = await get_snapshot(db_session, snapshot_id)  # type: ignore[arg-type]
    sites.text = "two"
    after = await maybe_refetch(db_session, entry_id, force=True, importers=get_importers())  # type: ignore[arg-type]
    assert before is not None and after is not None
    assert after.content_hash != before.content_hash
    assert after.author_id == before.author_id is not None
    assert _utc(after.content_published_at) == _utc(before.content_published_at)


def _utc(when: datetime | None) -> datetime | None:
    """SQLite hands a stored instant back without its zone."""
    return when.replace(tzinfo=UTC) if when is not None and when.tzinfo is None else when


async def test_a_response_names_the_host_that_served_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The transport connects by address; the response still says whose it is."""
    from particles.http import get_capped, particles_client

    sites = _Sites(monkeypatch)
    async with particles_client() as client:
        assert (await get_capped(client, "https://a.example/x")).url.host == "a.example"
        sites.redirect = True
        assert (await get_capped(client, "https://a.example/x")).url.host == "elsewhere.example"
