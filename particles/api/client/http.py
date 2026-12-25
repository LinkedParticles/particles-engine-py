# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""``HttpBackend`` — the remote backend.

Each method issues an HTTP/JSON request to the FastAPI engine over the
OpenAPI contract and parses the response back into the *same* core Pydantic
models the local backend returns. It is **store-free**: it never opens a
session or imports ``operations`` — the engine runs that code server-side.

Connection settings come from ``config.engine`` (``base_url`` / ``timeout_seconds``);
the bearer token is a secret read via ``particles.http.engine_token_for``
(omitted when unset, for a loopback dev engine running the dev-key skip).

Display-only extras the thin endpoints do not return (deposit follow-targets,
extract page-stats / carry-forward) come back empty here — a graceful
degradation whose extras the local backend still populates.
"""

from __future__ import annotations

import io
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

import httpx

from particles.api.client.base import (
    AcceptOutcome,
    AliasOutcome,
    BlobResult,
    CodexCaptureEvidence,
    DepositOutcome,
    DismissOutcome,
    ExtractOutcome,
    MergedSource,
    MergeOutcome,
    NotYetRemoteError,
    ParticleDetail,
    RetractOutcome,
    SplitOutcome,
    SubjectDetail,
    TextDepositOutcome,
)
from particles.config import get_config
from particles.core.schema import (
    ContestedBadge,
    CorpusEntry,
    FetchPolicy,
    GraphData,
    GraphMembersChoice,
    GraphPartKind,
    GraphViewChoice,
    LintReport,
    Particle,
    ParticleRelation,
    QualityReport,
    QueryRequest,
    QueryResponse,
    ResolutionAction,
    ReviewParticle,
    SourceTrustStatement,
    Subject,
    SuggestMode,
    SuggestReport,
    TaxonomyDefinition,
)
from particles.http import egress_client, engine_token_for
from particles.secrets import engine_token_file_path
from particles.store.subject_provisional import SubjectView
from particles.url_safety import is_cleartext_remote, is_network_uri, shown_url

if TYPE_CHECKING:
    from particles.operations.agent_write import AgentWriteResult
    from particles.operations.curation import CardKind, CurationCard, CurationQueueResult
    from particles.operations.deposit_suggest import DepositSuggestReport
    from particles.operations.digest import RenderedDigest
    from particles.operations.loaded_status import LoadedStatus
    from particles.operations.projection import DocManifest
    from particles.operations.projection.memory_region import MemoryRegion
    from particles.operations.source_passage import SourcePassage
    from particles.store.event_store import OperatorEvent
    from particles.store.session_exposure_store import ServedResult, SessionExposure
    from particles.store.told_store import ContextManifest

log = logging.getLogger(__name__)


@cache
def _warn_plaintext_token_once(base_url: str) -> None:
    """Emit a loud one-time warning for a bearer token over non-loopback ``http://`` (F18).

    ``lru_cache`` makes the warning fire at most once per distinct ``base_url``
    for the process lifetime. The documented remote-engine setup tunnels
    ``http://`` over Tailscale / SSH, so loopback ``http://`` is legitimate and
    stays silent — the caller only invokes this for the non-loopback plaintext
    case.
    """
    log.warning(
        "Engine bearer token is being sent over an unencrypted connection to %s. "
        "The token is exposed to anyone on the network path. Use https://, or "
        "tunnel http:// over loopback (Tailscale / SSH) so the token only "
        "traverses an encrypted hop.",
        shown_url(base_url),
    )


def _check_plaintext_token(base_url: str, *, has_token: bool, allow: bool) -> None:
    """Refuse to send a bearer over an unencrypted, non-loopback ``http://`` URL (F18).

    No-op unless a token is present, the scheme is not ``https``, and the host
    is not loopback: the documented loopback and tunnel deployments use
    ``http://`` to ``127.0.0.1`` and stay silent. Otherwise it raises
    :class:`PlaintextTokenRefused` before any request is made, unless the
    operator set ``engine.allow_plaintext_token``, in which case it warns once
    and lets the token through (the June review's F18 fix only
    warned).
    """
    if not has_token or not is_cleartext_remote(base_url):
        return
    if allow:
        _warn_plaintext_token_once(base_url)
        return
    raise PlaintextTokenRefused(
        f"Refusing to send the engine token to {shown_url(base_url)} over "
        "unencrypted http://. "
        "Use https://, or reach the engine through a loopback hop (an SSH or "
        "Tailscale forward to http://127.0.0.1). To send it anyway on a network "
        "you trust end to end, set engine.allow_plaintext_token: true."
    )


def _detail(response: httpx.Response) -> str:
    """Best-effort engine error message — the ``{"detail": …}`` envelope or the body."""
    try:
        body = response.json()
    except ValueError:
        return response.text.strip() or response.reason_phrase
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])
    return str(body)


class EngineHttpError(RuntimeError):
    """A non-2xx response from the remote engine, carrying the engine's detail.

    ``status_code`` is the response's status when the error came from one, so a
    caller can tell a refusal of one item (a 4xx) from "not now" (a 429, a 5xx).
    It is ``None`` for an error raised before or without a response.
    """

    status_code: int | None = None


class PlaintextTokenRefused(EngineHttpError):
    """The client refused to send the engine bearer over non-loopback ``http://``.

    Raised before any request. A subclass of
    :class:`EngineHttpError` so the CLI's one ``except EngineHttpError`` prints
    it as an operator-facing error rather than a traceback.
    """


class EngineRefusedError(EngineHttpError):
    """The engine answered 503: it refuses this caller outright, whatever is sent.

    A keyless engine refuses every write, and a keyless engine
    refuses every request from a non-loopback caller. Neither is
    about one item, so a batch that meets it stops instead of skipping each
    remaining item with the same message.
    """


def _http_error(response: httpx.Response, path: str) -> EngineHttpError:
    """The error for a non-2xx engine response, typed for a 503 refusal."""
    message = f"{response.status_code} from {path}: {_detail(response)}"
    if response.status_code == 401 and (token_file := engine_token_file_path()) is not None:
        # The token file is read once per process: a long-lived
        # MCP server keeps a revoked key until it restarts, so say so.
        message += (
            f". This process read its key from {token_file} when it started; a rewritten "
            "token file takes effect when the process restarts (for the MCP server, "
            "reconnect it or start a new session)"
        )
    error = EngineRefusedError(message) if response.status_code == 503 else EngineHttpError(message)
    error.status_code = response.status_code
    return error


class EngineUnreachableError(EngineHttpError):
    """The remote engine could not be reached at all — no response was received.

    Distinct from a plain :class:`EngineHttpError` (a non-2xx *response*): here
    the connection was refused, timed out, or DNS-failed, so the engine is down,
    the SSH tunnel is closed, or ``engine.base_url`` points somewhere wrong.
    Uncaught, the underlying ``httpx.TransportError`` dumps a raw stack trace
    whose message ("All connection attempts failed") names nothing actionable;
    this carries a message that names ``base_url`` and what to check. Subclasses
    ``EngineHttpError`` so a single ``except EngineHttpError`` (in the CLI
    ``run()`` helper and the ``links`` verb) covers both "couldn't talk to the
    engine" cases uniformly.
    """


def _digest_params(project: str | None, since: datetime | None) -> dict[str, str] | None:
    """A digest request's query: the observer, and where the retirement window opens."""
    params: dict[str, str] = {}
    if project is not None:
        params["project"] = project
    if since is not None:
        params["retired_since"] = since.isoformat()
    return params or None


def _seg(value: str) -> str:
    """One caller-supplied id as a single, percent-encoded URL path segment.

    An id reaches a request path from an MCP tool argument or a CLI argument, so
    it is untrusted: unencoded, ``/`` and ``#`` re-shape the path, and httpx
    resolves ``..`` before sending, so ``../corpus/<id>/retract#`` would aim an
    agent's tag at an operator route. ``quote(..., safe="")`` encodes every
    reserved character; the dot segments it leaves alone are refused outright.
    """
    if value in ("", ".", ".."):
        raise ValueError(f"Not a valid id: {value!r}")
    return quote(value, safe="")


class HttpBackend:
    """Remote backend: HTTP/JSON to the FastAPI engine, parsed into shared models."""

    remote = True

    def __init__(self, token: str | None = None, base_url: str | None = None) -> None:
        # A caller checking one particular key against one particular engine
        # (the installer probing each key it pins) passes both;
        # everyone else reads the configured engine and the process's key.
        self._token = token
        self._base_url = base_url

    async def health(self) -> str:
        body = await self._get("/health")
        return str(body["version"])

    async def probe_health(self) -> httpx.Response:
        """``GET /health`` with its status left to the caller (``hook doctor``).

        Raises :class:`EngineUnreachableError` when no response arrives and
        :class:`PlaintextTokenRefused` before sending, as every request does.
        """
        return await self._request("GET", "/health")

    async def probe_digest(self, store: str) -> httpx.Response:
        """``GET /digest/{store}`` with its status left to the caller (``hook doctor``).

        The digest route always takes the bearer (or the dev-key bounds), so
        its status says whether this client's token is accepted.
        """
        return await self._request("GET", f"/digest/{_seg(store)}")

    async def probe_tuning(self) -> httpx.Response:
        """``GET /config/tuning`` with its status left to the caller (``hook doctor``).

        An engine older than the route answers 404, which the doctor reports
        as not compared rather than as a failure.
        """
        return await self._request("GET", "/config/tuning")

    @asynccontextmanager
    async def _client(self) -> AsyncIterator[httpx.AsyncClient]:
        engine = get_config().engine
        base_url = self._base_url or engine.base_url
        if not base_url:
            # The factory only builds HttpBackend when base_url is set; this
            # guards a direct instantiation with a misconfigured environment.
            raise RuntimeError("HttpBackend requires engine.base_url to be configured.")
        token = self._token if self._token is not None else engine_token_for(base_url)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        _check_plaintext_token(base_url, has_token=bool(token), allow=engine.allow_plaintext_token)
        async with egress_client(
            purpose="remote engine",
            base_url=base_url,
            timeout=engine.timeout_seconds,
            headers=headers,
        ) as client:
            yield client

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Issue one request to the engine, translating an unreachable engine.

        A refused connection, timeout, or DNS failure (the engine isn't running,
        the SSH tunnel is closed, ``engine.base_url`` is wrong) reaches us as an
        ``httpx.TransportError`` — no response was received. Uncaught, that dumps
        a stack trace ending in ``ConnectError: All connection attempts failed``,
        which tells the operator nothing. Translate it to an
        :class:`EngineUnreachableError` that names ``base_url`` and what to check.
        Non-2xx *responses* are the callers' concern (they carry the engine's
        detail via :func:`_detail`); this only covers the no-response case.

        ``httpx``'s ``get``/``post``/``delete`` shortcuts variously forbid a body
        or fix the verb, so every helper routes through ``client.request`` here.
        """
        try:
            async with self._client() as client:
                return await client.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            base_url = get_config().engine.base_url
            # A dropped connection can carry no text (a ReadError from a closed
            # tunnel), and others end in a period of their own.
            cause = str(exc).strip().rstrip(".") or type(exc).__name__
            raise EngineUnreachableError(
                f"Could not reach the Particles engine at {shown_url(base_url or '')}: "
                f"{cause}. "
                f"Check that the engine is running and reachable — e.g. your SSH "
                f"tunnel is open and the engine is serving — or unset "
                f"engine.base_url to use the local store."
            ) from exc

    async def _post(
        self, path: str, payload: dict[str, Any], params: dict[str, Any] | None = None
    ) -> Any:
        resp = await self._request("POST", path, json=payload, params=params)
        if resp.status_code >= 400:
            raise _http_error(resp, path)
        return resp.json()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = await self._request("GET", path, params=params)
        if resp.status_code >= 400:
            raise _http_error(resp, path)
        return resp.json()

    async def _delete(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        resp = await self._request("DELETE", path, json=payload)
        if resp.status_code >= 400:
            raise _http_error(resp, path)
        return resp.json()

    async def _get_optional(self, path: str) -> Any | None:
        """GET that maps a 404 to ``None`` — for the ``show`` reads.

        The local ``get_*`` functions return ``None`` for an absent record; the
        engine 404s. This translates the 404 back to ``None`` so both backends
        return the same shape and the verb renders the same not-found message.
        """
        resp = await self._request("GET", path)
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise _http_error(resp, path)
        return resp.json()

    async def deposit_url(
        self,
        url: str,
        *,
        deposited_by: str,
        source_type: str | None,
        tags: list[str],
        follow_post_links: bool | None,
        follow_comment_links: bool | None,
        standing: bool = False,
    ) -> DepositOutcome:
        body = await self._post(
            "/corpus/deposit/url",
            {
                "url": url,
                "deposited_by": deposited_by,
                "source_type": source_type,
                "tags": tags,
                "follow_post_links": follow_post_links,
                "follow_comment_links": follow_comment_links,
                "standing": standing,
            },
        )
        return DepositOutcome(
            entry_id=body["entry_id"],
            snapshot_id=body["snapshot_id"],
            unchanged=bool(body.get("unchanged", False)),
        )

    async def deposit_file(
        self,
        path: Path,
        *,
        deposited_by: str,
        source_type: str | None,
        tags: list[str],
        content_date: datetime | None,
        mutability: str | None = None,
        fetch_policy: str | None = None,
        content: bytes | None = None,
        standing: bool = False,
        statement: bool = False,
    ) -> DepositOutcome:
        """Upload one file to ``POST /corpus/deposit/file``.

        ``content``, when given, is uploaded under ``path``'s name and the path
        is not opened: the caller has already read the file through
        :func:`~particles.corpus.local_read.read_local_file` with its own
        containment rule, so a name swapped for a symlink or a hard link after
        that read cannot change what is sent (security review 2026-10-25-1,
        Q25). Without it the operator-named path is opened and uploaded.
        """
        # a remote deposit uploads the *bytes*; the engine writes them
        # to a temp path and records that as the URI-R. There is no durable local
        # file for the refresh ladder to re-stat, so opting one in would record a
        # promise the engine cannot keep. Refuse rather than silently ignore.
        if mutability is not None or fetch_policy is not None:
            raise EngineHttpError(
                "--mutability / --fetch-policy are local-mode only: a remote engine "
                "receives the uploaded bytes, not your file, so it cannot re-read the "
                "path later. Run the deposit against a local store."
            )
        data: dict[str, Any] = {"deposited_by": deposited_by, "tags": tags}
        if standing:
            data["standing"] = "true"
        if statement:
            # The remote ``import vault`` arm: the operator's
            # own writing, which the engine neither marks nor unmarks.
            data["statement"] = "true"
        if source_type is not None:
            data["source_type"] = source_type
        if content_date is not None:
            data["content_date"] = content_date.isoformat()
        with io.BytesIO(content) if content is not None else path.open("rb") as fh:
            resp = await self._request(
                "POST",
                "/corpus/deposit/file",
                files={"file": (path.name, fh)},
                data=data,
            )
        if resp.status_code >= 400:
            raise _http_error(resp, "/corpus/deposit/file")
        body = resp.json()
        return DepositOutcome(
            entry_id=body["entry_id"],
            snapshot_id=body["snapshot_id"],
            unchanged=bool(body.get("unchanged", False)),
        )

    async def deposit_file_split(
        self,
        path: Path,
        *,
        deposited_by: str,
        source_type: str | None,
        tags: list[str],
        standing: bool = False,
    ) -> list[DepositOutcome]:
        # The /corpus/deposit/file endpoint returns one entry; there is no
        # multi-entry split endpoint yet. Refuse rather than silently depositing
        # the file whole (which would drop every entry's date but the first).
        raise NotYetRemoteError(
            "`deposit --split-by-date` is not available against a remote engine "
            "yet: the engine has no multi-entry split "
            "endpoint. Run it on the engine host directly, or unset "
            "engine.base_url to split against the local store."
        )

    async def extract(self, entry_id: str, snapshot_id: str, *, agent_id: str) -> ExtractOutcome:
        body = await self._post(
            "/extract",
            {"entry_id": entry_id, "snapshot_id": snapshot_id, "agent_id": agent_id},
        )
        particles = [Particle.model_validate(p) for p in body]
        # page_stats / carry_forward_ids are local-only display extras.
        return ExtractOutcome(entry_id=entry_id, particles=particles)

    async def query(self, request: QueryRequest) -> QueryResponse:
        body = await self._post("/query", request.model_dump(mode="json"))
        return QueryResponse.model_validate(body)

    async def graph(
        self,
        *,
        subject_id: str | None = None,
        query: str | None = None,
        inconsistency_id: str | None = None,
        manifest: str | None = None,
        section: str | None = None,
        hops: int = 1,
        history: bool = False,
        as_of: datetime | None = None,
        max_nodes: int | None = None,
        store: str = "default",
        observer_project: str | None = None,
        view: GraphViewChoice = "subjects",
        part: str | None = None,
        part_kind: GraphPartKind | None = None,
        members: GraphMembersChoice = "listed",
        depth: int = 1,
    ) -> GraphData:
        if subject_id is not None:
            scope = "subject"
        elif inconsistency_id is not None:
            scope = "inconsistency"
        elif manifest is not None:
            scope = "projection"
        else:
            scope = "query"
        params: dict[str, Any] = {
            "scope": scope,
            "hops": hops,
            "history": history,
            "store": store,
        }
        if subject_id is not None:
            params["subject_id"] = subject_id
        if query is not None:
            params["q"] = query
        if inconsistency_id is not None:
            params["inconsistency_id"] = inconsistency_id
        if manifest is not None:
            params["manifest"] = manifest
        if section is not None:
            params["section"] = section
        if as_of is not None:
            params["as_of"] = as_of.isoformat()
        if max_nodes is not None:
            params["max_nodes"] = max_nodes
        if observer_project is not None:
            params["observer_project"] = observer_project
        if view != "subjects":
            params["view"] = view
        if part is not None:
            params["part"] = part
        if part_kind is not None:
            params["part_kind"] = part_kind
        if members != "listed":
            params["members"] = members
        if depth != 1:
            params["depth"] = depth
        body = await self._get("/graph", params)
        return GraphData.model_validate(body)

    async def lint(
        self,
        *,
        fix: bool,
        semantic: bool,
        low_coverage_threshold: int,
        verify: bool = True,
        on_verify_plan: Callable[[int, float | None], None] | None = None,
    ) -> LintReport:
        # ``on_verify_plan`` cannot cross the wire: the engine reports the
        # planned readings in ``contradiction_check`` with the result.
        body = await self._post(
            "/lint",
            {
                "fix": fix,
                "semantic": semantic,
                "low_coverage_threshold": low_coverage_threshold,
                "verify": verify,
            },
        )
        return LintReport.model_validate(body)

    async def review_list(self) -> list[Particle]:
        body = await self._get("/review")
        return [Particle.model_validate(p) for p in body]

    async def review_resolve(
        self,
        particle_id: str,
        action: ResolutionAction,
        reviewer_id: str,
        domain: str,
        note: str | None,
    ) -> ReviewParticle:
        body = await self._post(
            f"/review/{_seg(particle_id)}",
            {
                "action": action.value,
                "reviewer_id": reviewer_id,
                "domain": domain,
                "note": note,
            },
        )
        return ReviewParticle.model_validate(body)

    async def quality(self) -> QualityReport:
        body = await self._get("/quality")
        return QualityReport.model_validate(body)

    async def curation_queue(
        self,
        *,
        limit: int | None,
        kind: CardKind | None,
        semantic: bool,
        no_snapshot: bool,
        dormant: bool = False,
        session_bound: bool = False,
    ) -> CurationQueueResult:
        from particles.operations.curation import CurationQueueResult

        # ``semantic`` is always sent: the route defaults an absent value to the
        # engine's ``curation.semantic``, and the CLI flag means "off" when unset.
        params: dict[str, Any] = {"semantic": semantic, "no_snapshot": no_snapshot}
        if limit is not None:
            params["limit"] = limit
        if kind is not None:
            params["kind"] = kind.value
        if dormant:
            # Sent only when asked for, so an engine older than the parameter
            # still serves the default queue.
            params["dormant"] = True
        if session_bound:
            params["session_bound"] = True
        body = dict(await self._get("/curation", params=params))
        if session_bound and "session_bound" not in body:
            # An engine older than the parameter ignores it and serves the
            # default queue, which must not be shown as the session-bound list.
            raise EngineHttpError(
                "The engine does not list the claims left out of the subject cards; "
                "upgrade the engine, or run against a local store."
            )
        degraded = bool(body.pop("semantic_skipped", False))
        return CurationQueueResult.model_validate(
            {**body, "semantic": semantic, "semantic_degraded": degraded}
        )

    async def curation_card(self, key: str) -> CurationCard | None:
        from particles.operations.curation import CurationCard

        body = await self._get_optional(f"/curation/cards/{_seg(key)}")
        return CurationCard.model_validate(body) if body is not None else None

    async def curation_rebuild(self, *, semantic: bool) -> None:
        await self._post("/curation/rebuild", {}, params={"semantic": semantic})

    async def reindex(
        self,
        *,
        entry_ids: list[str] | None,
        extractor_version: str | None,
        extractor_id: str | None,
        include_failed: bool,
        provider_model: str | None = None,
        progress: Callable[[str], None] | None = None,
        dry_run: bool = False,
        on_plan: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        only_changed_components: bool = False,
        include_schema_stale: bool = False,
    ) -> dict[str, object]:
        # progress/on_plan/on_status are local-stderr streams with no HTTP
        # analogue; ignored here. The plan still comes back in the response body.
        if only_changed_components:
            # POST /reindex has no such field; route or refuse, never
            # silently widen.
            raise NotYetRemoteError(
                "--only-changed-components is not available against a remote engine yet "
                ": POST /reindex does not accept it. Run it on the engine host."
            )
        body = await self._post(
            "/reindex",
            {
                "entry_ids": entry_ids,
                "extractor_version": extractor_version,
                "extractor_id": extractor_id,
                "include_failed": include_failed,
                "provider_model": provider_model,
                "include_schema_stale": include_schema_stale,
                "dry_run": dry_run,
            },
        )
        return dict(body)

    # ------------------------------------------------------------------
    # Operator-verb surface — thin mirrors of the §5 + corpus
    # parity endpoints, parsed back into the same shared models LocalBackend
    # returns. The engine takes full IDs, except GET /particles/{id} and its
    # /source, which resolve an unambiguous prefix and the p- display form.
    # ------------------------------------------------------------------

    async def particle_show(self, particle_id: str) -> Particle | None:
        body = await self._get_optional(f"/particles/{_seg(particle_id)}")
        return Particle.model_validate(body) if body is not None else None

    async def subjects_list(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        order: Literal["name", "degree"] = "name",
    ) -> list[Subject]:
        params: dict[str, Any] = {"offset": offset}
        if limit is not None:
            params["limit"] = limit
        # Only sent when non-default, so an older engine (pre-`order`) keeps
        # working — FastAPI would ignore the unknown param anyway, but the
        # request should transcribe intent, not defaults.
        if order != "name":
            params["order"] = order
        body = await self._get("/subjects", params=params)
        return [SubjectView.model_validate(s) for s in body]

    async def subjects_search(
        self, query: str, *, limit: int | None = None, offset: int = 0
    ) -> list[Subject]:
        params: dict[str, Any] = {"q": query, "offset": offset}
        if limit is not None:
            params["limit"] = limit
        body = await self._get("/subjects/search", params=params)
        return [SubjectView.model_validate(s) for s in body]

    async def subject_show(self, subject_id: str, *, by_name: bool = False) -> Subject | None:
        if by_name:
            return await self._lookup_subject(subject_id)
        return await self._subject_by_id(subject_id)

    async def _subject_by_id(self, subject_id: str) -> SubjectView | None:
        """``GET /subjects/{id}``: a 404 is ``None``, and a 400 (an ID prefix
        several Subjects share) is the local backend's ``ValueError``."""
        path = f"/subjects/{_seg(subject_id)}"
        resp = await self._request("GET", path)
        if resp.status_code == 404:
            return None
        if resp.status_code == 400:
            raise ValueError(_detail(resp))
        if resp.status_code >= 400:
            raise _http_error(resp, path)
        return SubjectView.model_validate(resp.json())

    async def _lookup_subject(self, ref: str) -> SubjectView | None:
        """The engine's ID, ID-prefix, name or alias lookup.

        ``ref`` rides the query string, so a name holding ``/`` reaches the
        engine whole. A 409 is the engine refusing an ambiguous reference, and
        is raised as the local backend's ``ValueError`` with the candidates the
        engine named, so the verb prints one message across both transports.
        """
        path = "/subjects/lookup"
        resp = await self._request("GET", path, params={"ref": ref})
        if resp.status_code == 409:
            raise ValueError(_detail(resp))
        if resp.status_code == 404:
            # An engine older than the lookup route reads ``lookup`` as an ID and
            # 404s, so try the ID route it does serve before calling it a miss.
            # No ID holds ``/``, and the engine decodes ``%2F`` back into a path
            # separator, so such a reference would reach a different route.
            ident = ref.strip()
            if ident in ("", ".", "..") or "/" in ident:
                return None
            return await self._subject_by_id(ident)
        if resp.status_code >= 400:
            raise _http_error(resp, path)
        return SubjectView.model_validate(resp.json())

    async def corpus_show(self, entry_id: str) -> CorpusEntry | None:
        body = await self._get_optional(f"/corpus/{_seg(entry_id)}")
        return CorpusEntry.model_validate(body) if body is not None else None

    async def corpus_blob(self, selector: str) -> BlobResult | None:
        resp = await self._request("GET", f"/corpus/blob/{_seg(selector)}")
        if resp.status_code == 404:
            return None
        if resp.status_code == 400:
            # Ambiguous prefix — mirror the local backend's ValueError so the
            # CLI renders one friendly message across both transports.
            raise ValueError(_detail(resp))
        if resp.status_code >= 400:
            raise EngineHttpError(
                f"{resp.status_code} from /corpus/blob/{selector}: {_detail(resp)}"
            )
        return BlobResult(
            content=resp.content,
            snapshot_id=resp.headers.get("X-Snapshot-Id", ""),
            content_hash=resp.headers.get("X-Content-Hash", ""),
        )

    async def particle_source(self, particle_id: str) -> SourcePassage | None:
        from particles.operations.source_passage import SourcePassage

        body = await self._get_optional(f"/particles/{_seg(particle_id)}/source")
        return SourcePassage.model_validate(body) if body is not None else None

    # ------------------------------------------------------------------
    # MCP-read surface — thin GETs against the engine's read
    # endpoints. Store-only enrichment (subject names, provenance URIs) degrades
    # gracefully here, the same way the CLI's reads do in remote mode.
    # ------------------------------------------------------------------

    async def inconsistency_backrefs(self) -> dict[str, str]:
        body = await self._get("/particles/contested")
        return {str(k): str(v) for k, v in body.items()}

    async def contested_badges(self, particle_ids: list[str]) -> list[ContestedBadge | None]:
        if not particle_ids:
            return []
        body = await self._post("/particles/contested-badges", {"particle_ids": particle_ids})
        badges = {str(k): ContestedBadge.model_validate(v) for k, v in body.items()}
        return [badges.get(pid) for pid in particle_ids]

    async def particle_detail(self, particle_id: str) -> ParticleDetail:
        body = await self._get_optional(f"/particles/{_seg(particle_id)}")
        if body is None:
            raise ValueError(f"Particle {particle_id!r} not found.")
        particle = Particle.model_validate(body)
        # Subject names and provenance URIs need store reads the engine GET does
        # not return — local-only enrichment (graceful degradation).
        provenance = [
            {
                "type": ref.type.value,
                "corpus_entry_id": ref.corpus_entry_id,
                "uri_r": None,
                "source_type": None,
                "snapshot_id": ref.snapshot_id,
            }
            for ref in particle.provenance
        ]
        return ParticleDetail(particle=particle, subjects=[], provenance=provenance)

    async def particles_list(
        self,
        *,
        status: str | None,
        subject_id: str | None,
        limit: int,
        offset: int,
        observer_project: str | None = None,
    ) -> list[Particle]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status is not None:
            params["status"] = status
        if subject_id is not None:
            params["subject_id"] = subject_id
        if observer_project is not None:
            params["observer_project"] = observer_project
        body = await self._get("/particles", params=params)
        return [Particle.model_validate(p) for p in body]

    async def particles_by_fingerprint(
        self, fingerprint: str, *, limit: int, observer_project: str | None = None
    ) -> list[Particle]:
        params: dict[str, Any] = {"fingerprint": fingerprint, "limit": limit}
        if observer_project is not None:
            params["observer_project"] = observer_project
        body = await self._get("/particles/search", params=params)
        return [Particle.model_validate(p) for p in body]

    async def subject_detail(self, subject_id: str, *, particle_id_limit: int) -> SubjectDetail:
        # The reference resolves as the local backend's does (``lookup_subject``),
        # and the particle IDs are read by the ID it resolved to, so a prefix or
        # a name lists the Subject's particles rather than none.
        subject = await self._lookup_subject(subject_id)
        if subject is None:
            raise ValueError(f"Subject {subject_id!r} not found.")
        ids_body = await self._get(
            f"/subjects/{_seg(subject.id)}/particle-ids", params={"limit": particle_id_limit}
        )
        return SubjectDetail(
            subject=subject,
            particle_ids=list(ids_body["particle_ids"]),
            particle_count=int(ids_body["particle_count"]),
        )

    async def list_taxonomies(
        self, *, limit: int | None = None, offset: int = 0
    ) -> list[TaxonomyDefinition]:
        params: dict[str, Any] = {"offset": offset}
        if limit is not None:
            params["limit"] = limit
        body = await self._get("/taxonomies", params=params)
        return [TaxonomyDefinition.model_validate(t) for t in body]

    async def list_corpus_entries(
        self, *, limit: int, source_type: str | None
    ) -> list[CorpusEntry]:
        params: dict[str, Any] = {"limit": limit}
        if source_type is not None:
            params["source_type"] = source_type
        body = await self._get("/corpus", params=params)
        return [CorpusEntry.model_validate(e) for e in body]

    async def digest(
        self, store: str, project: str | None = None, retired_since: datetime | None = None
    ) -> str:
        # The engine evaluates the observer against ITS entry tags.
        body = await self._get(
            f"/digest/{_seg(store)}", params=_digest_params(project, retired_since)
        )
        return str(body["markdown"])

    async def retirement_notice(
        self, store: str, project: str | None = None, since: datetime | None = None
    ) -> str:
        body = await self._get(
            f"/digest/{_seg(store)}/retirements", params=_digest_params(project, since)
        )
        return str(body["markdown"])

    async def loaded_statuses(self, store: str, ids: list[str]) -> list[LoadedStatus]:
        from particles.operations.loaded_status import LoadedStatus

        if not ids:
            return []
        body = await self._post(f"/digest/{_seg(store)}/loaded-status", {"particle_ids": ids})
        return [LoadedStatus.model_validate(item) for item in body]

    async def digest_located(
        self,
        store: str,
        project: str | None = None,
        retired_since: datetime | None = None,
        *,
        strict_scope: bool = False,
    ) -> RenderedDigest:
        from particles.operations.digest import RenderedDigest

        params = _digest_params(project, retired_since) or {}
        if strict_scope:
            params["strict_scope"] = "true"
        body = await self._get(f"/digest/{_seg(store)}", params=params)
        # An engine that predates the line ids sends no ``lines``; the model defaults them.
        return RenderedDigest.model_validate(body)

    async def memory_region(
        self,
        store: str,
        *,
        manifest: DocManifest,
        base_dir: Path,
        observer_project: str | None,
        exclude_source_tags: list[str],
        fold_targets: list[str],
    ) -> MemoryRegion:
        # The engine renders from the client's manifest and answers the fold
        # verdicts; the memory directory never leaves the client.
        # ``base_dir`` is a client path the engine cannot read, so this client
        # reads each file section under the local render's containment rules
        # and sends its text, before any request. Sending client
        # content rides the harness's one opt-in for it.
        from particles.operations.projection.memory_region import (
            ClientFileSectionError,
            MemoryRegion,
            body_hash,
            has_client_file_section,
            read_block_texts,
        )

        blocks: dict[str, str] = {}
        if has_client_file_section(manifest):
            if not get_config().claude_code.harvest.allow_remote:
                raise ClientFileSectionError(
                    "the memory manifest includes a file section, whose text is sent to a "
                    "remote engine only when claude_code.harvest.allow_remote is set "
                    ""
                )
            blocks = read_block_texts(manifest, base_dir)
        body = await self._post(
            f"/memory/projection/{_seg(store)}",
            {
                "manifest": manifest.model_dump(mode="json"),
                "observer_project": observer_project,
                "exclude_source_tags": exclude_source_tags,
                "fold_targets": fold_targets,
                "blocks": blocks,
            },
        )
        region = MemoryRegion(
            body=body["body"],
            content_hash=body["content_hash"],
            fold_verdicts=dict(body.get("fold_verdicts") or {}),
        )
        if body_hash(region.body) != region.content_hash:
            raise EngineHttpError(
                f"/memory/projection/{store} returned a body that does not match its hash"
            )
        return region

    async def record_session_exposure(self, store: str, exposure: SessionExposure) -> None:
        # The row lands in the store the digest was read from.
        await self._post(
            "/session-exposures", exposure.model_dump(mode="json"), params={"store": store}
        )

    async def record_context_manifest(self, store: str, manifest: ContextManifest) -> None:
        # The row lands in the store the transcript was deposited to.
        await self._post(
            "/session-context-manifests",
            manifest.model_dump(mode="json"),
            params={"store": store},
        )

    async def record_served_result(self, store: str, served: ServedResult) -> None:
        # The row lands in the store the read was made from.
        await self._post("/served-results", served.model_dump(mode="json"), params={"store": store})

    async def events_list(
        self,
        *,
        particle: str | None,
        subject: str | None,
        entry: str | None,
        event_type: str | None,
        limit: int,
        principal: str | None = None,
        key: str | None = None,
    ) -> list[OperatorEvent]:
        from particles.store.event_store import OperatorEvent

        params: dict[str, Any] = {"limit": limit}
        if particle is not None:
            params["particle"] = particle
        if subject is not None:
            params["subject"] = subject
        if entry is not None:
            params["entry"] = entry
        if event_type is not None:
            params["type"] = event_type
        if principal is not None:
            params["principal"] = principal
        if key is not None:
            params["key"] = key
        body = await self._get("/events", params=params)
        return [OperatorEvent.model_validate(e) for e in body]

    async def whoami(self) -> dict[str, Any]:
        """The engine's view of this client's key (``GET /auth/whoami``)."""
        body = await self._get("/auth/whoami")
        return dict(body)

    async def event_show(self, event_id: str) -> OperatorEvent | None:
        from particles.store.event_store import OperatorEvent

        body = await self._get_optional(f"/events/{_seg(event_id)}")
        return OperatorEvent.model_validate(body) if body is not None else None

    async def trust_set(
        self,
        *,
        scope: str,
        pattern: str,
        score: float | None,
        modifier: float | None,
        rationale: str | None,
    ) -> None:
        await self._post(
            "/trust/rules",
            {
                "scope": scope,
                "pattern": pattern,
                "score": score,
                "modifier": modifier,
                "rationale": rationale,
            },
        )

    async def trust_statement_set(self, statement: SourceTrustStatement) -> int:
        body = await self._post(
            "/trust/statements",
            {
                "domain": statement.domain,
                "source_ref_type": statement.source_ref.type.value,
                "source_ref_value": statement.source_ref.value,
                "trust_rank": statement.trust_rank,
                "basis": statement.basis,
            },
        )
        return int(body["cascade_resolved"])

    async def subject_accept(self, subject_id: str) -> AcceptOutcome:
        resp = await self._request("POST", f"/subjects/{_seg(subject_id)}/accept")
        if resp.status_code == 404:
            raise ValueError(f"Subject {subject_id!r} not found.")
        if resp.status_code >= 400:
            raise _http_error(resp, f"/subjects/{subject_id}/accept")
        body = resp.json()
        return AcceptOutcome(
            subject=SubjectView.model_validate(body["subject"]), accepted=bool(body["accepted"])
        )

    async def subject_alias(self, subject_id: str, aliases: list[str]) -> AliasOutcome:
        body = await self._post(f"/subjects/{_seg(subject_id)}/aliases", {"aliases": aliases})
        return AliasOutcome(
            subject=Subject.model_validate(body["subject"]), added=list(body["added"])
        )

    async def subject_merge(
        self, source_ids: list[str], target_id: str, *, dry_run: bool = False
    ) -> MergeOutcome:
        body = await self._post(
            "/subjects/merge",
            {"source_ids": source_ids, "target_id": target_id, "dry_run": dry_run},
        )
        return MergeOutcome(
            subject=Subject.model_validate(body["subject"]),
            aliases_added=list(body["aliases_added"]),
            particles_relinked=int(body["particles_relinked"]),
            sources=[
                MergedSource(
                    subject_id=str(s["subject_id"]),
                    canonical_name=str(s["canonical_name"]),
                    particles_relinked=int(s["particles_relinked"]),
                    refs_carried=[str(r) for r in s.get("refs_carried", [])],
                    refs_withheld=[str(r) for r in s.get("refs_withheld", [])],
                )
                for s in body.get("sources", [])
            ],
            dry_run=bool(body.get("dry_run", False)),
        )

    async def subject_split(
        self,
        *,
        source_id: str,
        particle_ids: list[str],
        new_name: str | None,
        new_external_id: str | None,
        dry_run: bool,
    ) -> SplitOutcome:
        if dry_run:
            # POST /subjects/{id}/split always commits; there is no dry-run
            # query. Refuse rather than silently performing a real split.
            raise NotYetRemoteError(
                "`subjects split --dry-run` is not available against a remote "
                "engine yet: the split endpoint has no "
                "dry-run. Run it on the engine host, or drop --dry-run to "
                "perform the split."
            )
        body = await self._post(
            f"/subjects/{_seg(source_id)}/split",
            {
                "particle_ids": particle_ids,
                "new_name": new_name,
                "new_external_id": new_external_id,
            },
        )
        return SplitOutcome(
            new_subject=Subject.model_validate(body["new_subject"]),
            relinked_particle_ids=list(body["relinked_particle_ids"]),
            not_bound_particle_ids=list(body["not_bound_particle_ids"]),
        )

    async def links_add(
        self,
        particle_a: str,
        particle_b: str,
        *,
        relation_type: str,
        confidence: float,
    ) -> ParticleRelation:
        body = await self._post(
            "/links",
            {
                "particle_a": particle_a,
                "particle_b": particle_b,
                "relation_type": relation_type,
                "confidence": confidence,
            },
        )
        return ParticleRelation.model_validate(body)

    async def links_remove(self, particle_a: str, particle_b: str, *, relation_type: str) -> bool:
        body = await self._delete(
            "/links",
            {"particle_a": particle_a, "particle_b": particle_b, "relation_type": relation_type},
        )
        return bool(body["deleted"])

    async def particle_tag(self, particle_id: str, tags: list[str]) -> list[str]:
        body = await self._post(f"/particles/{_seg(particle_id)}/tags", {"tags": tags})
        return list(body["tags"])

    async def particle_untag(self, particle_id: str, tags: list[str]) -> list[str]:
        body = await self._delete(f"/particles/{_seg(particle_id)}/tags", {"tags": tags})
        return list(body["tags"])

    async def corpus_retract(
        self, entry_id: str, *, reason: str | None, dry_run: bool
    ) -> RetractOutcome:
        body = await self._post(
            f"/corpus/{_seg(entry_id)}/retract", {"reason": reason, "dry_run": dry_run}
        )
        return RetractOutcome(
            entry_id=body["entry_id"],
            dry_run=bool(body["dry_run"]),
            retracted_ids=list(body["retracted_ids"]),
            skipped=dict(body["skipped"]),
        )

    async def links_suggest(
        self,
        *,
        subject_id: str | None,
        threshold: float | None,
        mode: SuggestMode,
        confirmed: bool,
    ) -> SuggestReport:
        body = await self._post(
            "/links/suggest",
            {
                "subject_id": subject_id,
                "threshold": threshold,
                "mode": mode.value,
                "confirmed": confirmed,
            },
        )
        return SuggestReport.model_validate(body)

    async def corpus_links_suggest(
        self, *, limit: int | None, min_sources: int | None
    ) -> DepositSuggestReport:
        from particles.operations.deposit_suggest import DepositSuggestReport

        body = await self._post(
            "/corpus/links/suggest", {"limit": limit, "min_sources": min_sources}
        )
        return DepositSuggestReport.model_validate(body)

    async def corpus_links_dismiss(self, *, url: str, snooze_days: int | None) -> DismissOutcome:
        body = await self._post("/corpus/links/dismiss", {"url": url, "snooze_days": snooze_days})
        return DismissOutcome(
            canonical_url=body["canonical_url"],
            suppressed_until=datetime.fromisoformat(body["suppressed_until"]),
        )

    # ------------------------------------------------------------------
    # Agent belief-write surface — POST to the engine belief-write
    # endpoints, which run §6.6 reconciliation + construction server-side and
    # govern write-enablement themselves (§5). ``store`` rides the ``store``
    # query parameter, and the engine writes that store.
    # ------------------------------------------------------------------

    async def particle_assert(
        self,
        *,
        content: str,
        subject_names: list[str],
        confidence: float,
        source_excerpt: str | None,
        corpus_entry_id: str | None,
        uncertainty_nature: str,
        tags: list[str] | None,
        store: str,
        project_key: str | None = None,
    ) -> AgentWriteResult:
        from particles.operations.agent_write import AgentWriteResult

        body = await self._post(
            "/particles/assert",
            {
                "content": content,
                "subject_names": subject_names,
                "confidence": confidence,
                "source_excerpt": source_excerpt,
                "corpus_entry_id": corpus_entry_id,
                "uncertainty_nature": uncertainty_nature,
                "tags": tags,
                "project_key": project_key,
            },
            params={"store": store},
        )
        return AgentWriteResult.model_validate(body)

    async def particle_supersede(
        self,
        *,
        supersedes_id: str,
        content: str,
        subject_names: list[str],
        confidence: float,
        source_excerpt: str | None,
        corpus_entry_id: str | None,
        uncertainty_nature: str,
        tags: list[str] | None,
        store: str,
        reason: str | None = None,
        project_key: str | None = None,
    ) -> AgentWriteResult:
        from particles.operations.agent_write import AgentWriteResult

        body = await self._post(
            "/particles/supersede",
            {
                "supersedes_id": supersedes_id,
                "content": content,
                "subject_names": subject_names,
                "confidence": confidence,
                "source_excerpt": source_excerpt,
                "corpus_entry_id": corpus_entry_id,
                "uncertainty_nature": uncertainty_nature,
                "tags": tags,
                "reason": reason,
                "project_key": project_key,
            },
            params={"store": store},
        )
        return AgentWriteResult.model_validate(body)

    async def particle_retract(
        self, *, particle_id: str, reason: str, store: str, project_key: str | None = None
    ) -> None:
        await self._post(
            "/particles/retract",
            {"particle_id": particle_id, "reason": reason, "project_key": project_key},
            params={"store": store},
        )

    async def agent_links_add(
        self,
        particle_a: str,
        particle_b: str,
        *,
        relation_type: str,
        store: str,
        project_key: str | None = None,
    ) -> ParticleRelation:
        body = await self._post(
            "/particles/link",
            {
                "particle_a": particle_a,
                "particle_b": particle_b,
                "relation_type": relation_type,
                "project_key": project_key,
            },
            params={"store": store},
        )
        return ParticleRelation.model_validate(body)

    async def agent_links_remove(
        self,
        particle_a: str,
        particle_b: str,
        *,
        relation_type: str,
        store: str,
        project_key: str | None = None,
    ) -> bool:
        body = await self._post(
            "/particles/unlink",
            {
                "particle_a": particle_a,
                "particle_b": particle_b,
                "relation_type": relation_type,
                "project_key": project_key,
            },
            params={"store": store},
        )
        return bool(body["deleted"])

    async def agent_particle_tag(
        self, particle_id: str, tags: list[str], *, store: str, project_key: str | None = None
    ) -> list[str]:
        body = await self._post(
            "/particles/tag",
            {"particle_id": particle_id, "tags": tags, "project_key": project_key},
            params={"store": store},
        )
        return list(body["tags"])

    async def agent_particle_untag(
        self, particle_id: str, tags: list[str], *, store: str, project_key: str | None = None
    ) -> list[str]:
        body = await self._post(
            "/particles/untag",
            {"particle_id": particle_id, "tags": tags, "project_key": project_key},
            params={"store": store},
        )
        return list(body["tags"])

    async def deposit_text(
        self,
        *,
        text: str,
        tags: list[str] | None,
        store: str,
        deposited_by: str | None = None,
        source_type: str | None = None,
        project_key: str | None = None,
        standing: bool = False,
    ) -> tuple[str, str]:
        if deposited_by is None:
            # Agent path: the engine's own agent deposit route stamps the
            # identity and the scope tags and deduplicates only onto the agent's
            # own same-scope entries, exactly as the local path does. The generic
            # corpus deposit matched any principal's entry and rescoped it
            # (security review 2026-10-24-2, P28).
            body = await self._post(
                "/particles/deposit",
                {"text": text, "tags": tags, "project_key": project_key},
                params={"store": store},
            )
            return body["entry_id"], body["snapshot_id"]
        # An explicit deposited_by is the operator path, which
        # attributes to that principal on both axes through the corpus endpoint.
        body = await self._post(
            "/corpus/deposit/text",
            {
                "text": text,
                "source_type": source_type or "CONVERSATION",
                "deposited_by": deposited_by,
                "tags": tags or [],
                "author_id": deposited_by,
                "standing": standing,
            },
            params={"store": store},
        )
        return body["entry_id"], body["snapshot_id"]

    async def deposit_text_at_uri(
        self,
        *,
        text: str,
        uri_r: str,
        source_type: str,
        mutability: str,
        tags: list[str],
        deposited_by: str,
        content_published_at: datetime | None,
        store: str,
        fetch_policy: str | None = None,
        codex_capture: CodexCaptureEvidence | None = None,
    ) -> TextDepositOutcome:
        if codex_capture is not None:
            body = await self._post(
                "/corpus/deposit/text",
                {
                    "uri_r": uri_r,
                    "source_type": source_type,
                    "mutability": mutability,
                    "fetch_policy": fetch_policy,
                    "codex_capture": {**codex_capture, "text": text},
                },
                params={"store": store},
            )
            return TextDepositOutcome(
                entry_id=body["entry_id"],
                snapshot_id=body["snapshot_id"],
                unchanged=bool(body.get("unchanged", False)),
            )
        # The harvest deposit rides the same generic corpus deposit
        # endpoint; ``uri_r`` switches the engine handler onto the versioned
        # path (one entry per logical source, unchanged re-deposit skipped).
        #
        # A remote engine cannot re-read a file on this host, and refuses LAZY on
        # a non-http(s) URI-R (security review 2026-10-23, D2). The harvest's
        # own SessionEnd re-deposit keeps such a file current, so send NEVER,
        # which also withdraws an enrolment an older client made.
        if fetch_policy == FetchPolicy.LAZY.value and not is_network_uri(uri_r):
            fetch_policy = FetchPolicy.NEVER.value
        body = await self._post(
            "/corpus/deposit/text",
            {
                "text": text,
                "uri_r": uri_r,
                "source_type": source_type,
                "mutability": mutability,
                "fetch_policy": fetch_policy,
                "deposited_by": deposited_by,
                "tags": tags,
                "content_published_at": (
                    content_published_at.isoformat() if content_published_at else None
                ),
            },
            params={"store": store},
        )
        return TextDepositOutcome(
            entry_id=body["entry_id"],
            snapshot_id=body["snapshot_id"],
            unchanged=bool(body.get("unchanged", False)),
        )

    async def codex_capture_proof(
        self,
        store: str,
        session_id: str,
        *,
        home_path: str,
        home_id: str,
        boundary: tuple[int, int] | None = None,
    ) -> dict[str, Any] | None:
        """Read a committed Codex capture head or exact fork-boundary proof."""
        from urllib.parse import quote

        path = f"/corpus/codex-capture/{_seg(session_id)}"
        params: dict[str, Any] = {"store": store}
        if boundary is not None:
            params.update(byte_offset=boundary[0], ordinal=boundary[1])
        response = await self._request(
            "GET",
            path,
            params=params,
            headers={
                "X-Particles-Codex-Home": quote(home_path),
                "X-Particles-Codex-Home-Id": home_id,
            },
        )
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise _http_error(response, path)
        result: dict[str, Any] = response.json()
        return result
