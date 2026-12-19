"""FastAPI gateway: proxy requests by model-id to the right worker.

The gateway is the user-facing process (port 8000 by default). Workers
live on internal ports (9001+). The gateway:
  1. Routes requests via state.director.acquire(model_id, manifest=...).
     The director may load the model on demand if it isn't currently
     loaded (lazy load), evict an idle model under memory pressure, or
     short-circuit 503 if the requested model exceeds device capacity.
  2. Extracts `model` from each request (body for POST, query for GET)
  3. Forwards the request to the hosting worker, streaming the response
  4. Aggregates /v1/models and /health across all workers
  5. Mounts /v1/admin/* with bearer-token auth

Every inference request takes a director refcount for its worker port
(`try_acquire_loaded` for a resident model, else `acquire`); the port comes
from the director, never from `state.workers`. Release fires exactly once on completion, for buffered and
streaming responses alike. `/v1/models` and `/health` fan out to the
running workers in `state.workers`.

Proxy routing is modality-agnostic: any request with a `model` field
routes to the worker hosting that model, regardless of URL path. This
means future modalities (/v1/embeddings, /v1/audio/transcriptions, ...)
work without gateway changes.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import contextlib
import contextvars
import difflib
import functools
import importlib
import json
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Awaitable, Callable

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from starlette.formparsers import MultiPartParser
from starlette.requests import ClientDisconnect as StarletteClientDisconnect

if TYPE_CHECKING:
    from muse.cli_impl.load_director import PoolSnapshot

# Imported at module-top so tests can patch
# `muse.cli_impl.gateway.get_manifest` / `._read_catalog` to inject
# manifests or a catalog snapshot without touching state on disk.
# `_read_catalog` backs the /v1/models listing of enabled-but-unloaded
# models; it is mtime-cached so per-request reads are cheap.
from muse import __version__
from muse.core import config
from muse.core.capabilities import (
    ModelFacts,
    ModelState,
    UnknownFilter,
    build_document,
    model_facts,
    node_name,
    server_block,
)
from muse.core.catalog_store import read_catalog_snapshot as _read_catalog
from muse.core.catalog import CatalogError, get_manifest, is_enabled, known_models
from muse.core.discovery import (
    concurrency_ceilings,
    disconnect_cancellable_paths,
    light_hooks,
    modality_discovery,
    model_optional_paths,
    strict_request_parsers,
)
from muse.core.disconnect import ClientDisconnected, unless_disconnected
from muse.core.errors import gateway_error, operation_error_response
from muse.core.model_notes import operator_notes
from muse.core.provenance import ModelRevision, lookup_revision, model_revision, revision_headers
from muse.core.server import (
    _format_loaded_at,
    app_base_url,
    app_route_path,
    build_model_entry,
    scope_route_path,
)

# Bare name (not `from muse.observability import recorder`) so tests can
# monkeypatch `muse.cli_impl.gateway.record` directly. `record` is itself
# fire-and-forget (see muse.observability.recorder), but the call site in
# `_route_via_director` still wraps it in try/except: telemetry must never
# break request forwarding, even if a future change to `record` regresses
# that guarantee.
from muse.observability.dashboard import build_dashboard_router
from muse.observability.log_tickets import LogTicketStore
from muse.observability.recorder import record
from muse.observability.status import Candidate
from muse.observability.traces import (
    begin_request_trace,
    note_queued_ms,
    reset_request_trace,
)

# Module-top (no import cycle: supervisor imports gateway only lazily).
# `revalidate_servability` re-checks a stale boot unservable stamp against
# the live catalog; `backfill_manifest_memory` sizes the load from the
# catalog when the manifest declares no memory_gb. Both are on the request
# hot path, so importing per-request would pay a needless cost.
from muse.cli_impl.serve_util import worker_ssl_context
from muse.cli_impl.supervisor import (
    _director_capacity_knobs,
    backfill_manifest_memory,
    revalidate_servability,
    servability_capacity,
)

# OperationError lives at module-top because `_route_via_director` must
# trap director.acquire() failures; importing inside a hot-path function
# pays a re-import cost on every request even though Python caches the
# module object.
from muse.admin.auth import is_trusted_lan_request
from muse.core.auth import classify_endpoint, load_policy
from muse.admin.operations import OperationError

# Request-queueing primitives (spec 2026-07-08). Module-top because the
# request path constructs a deadline + gate slot on every request; queueing.py
# imports only stdlib + config (no ML deps), so this is safe on the CLI import
# path.
from muse.cli_impl.queueing import BATCH_STEP_SCOPE_KEY, QueueFull, QueueTimeout
from muse.cli_impl.worker_identity import ACCESS_HEADER, access_token

logger = logging.getLogger(__name__)

_MB = 1024 * 1024
_MAX_BUFFERED_WORKER_RESPONSE_BYTES = 1 * _MB
_WORKER_RESPONSE_CHUNK_BYTES = 64 * 1024
_MAX_MODEL_ID_CHARS = 512
_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-connection",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    # Internal supervisor<->worker readiness/control header: never leak to callers.
    "x-muse-worker-nonce",
    "x-muse-worker-generation",
    ACCESS_HEADER.lower(),
})


_DEFAULT_WORKER_TIMEOUT = httpx.Timeout(
    connect=10.0, read=None, write=60.0, pool=None,
)
_LOAD_EXECUTOR_MAX_WORKERS = 8


def _worker_client(timeout: float | httpx.Timeout | None) -> httpx.AsyncClient:
    """Connect directly to loopback with request-local HTTP state."""
    effective = _DEFAULT_WORKER_TIMEOUT if timeout is None else timeout
    return httpx.AsyncClient(
        timeout=effective, trust_env=False, verify=worker_ssl_context(),
    )


class RequestBodyLimitMiddleware:
    """Bound and replay every inbound HTTP body before route dispatch.

    Enforcement at the ASGI boundary covers explicit admin, aggregation,
    dashboard, and future routes as well as the catch-all inference proxy.
    Release each chunk as the downstream app consumes it. Only the body
    reader needs to join the chunks into a contiguous buffer.
    """

    _MIN_BLOCK = 16 * 1024

    def __init__(self, app: Any, *, limit: int, budget: int | None = None,
                 timeout: float = 60.0, admission: Callable | None = None) -> None:
        if isinstance(limit, bool) or type(limit) is not int or limit <= 0:
            raise ValueError("request body limit must be a positive integer")
        self.app = app
        self.limit = limit
        self.budget = budget if budget is not None else 4 * limit
        self.timeout = timeout
        self.admission = admission
        self.used = 0
        self.lock = threading.Lock()

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if self.admission is not None:
            denied = self.admission(scope)
            if denied is not None:
                await denied(scope, receive, send)
                return

        async def reject(status: int, code: str, message: str) -> None:
            await gateway_error(status, code, message)(scope, receive, send)

        too_large = f"request body exceeds the configured {self.limit} byte limit"
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await reject(400, "invalid_request", "invalid Content-Length")
                    return
                if declared > self.limit:
                    await reject(413, "request_too_large", too_large)
                    return

        # Reserve each chunk before retaining it and release chunks as the
        # downstream app consumes them. Keep the reservation until dispatch ends.
        chunks: deque[bytes | bytearray] = deque()
        retained = 0

        async def read_body() -> dict | Response | None:
            nonlocal retained
            while True:
                message = await receive()
                if message.get("type") != "http.request":
                    return message
                chunk = message.get("body", b"")
                if not isinstance(chunk, bytes):
                    chunk = bytes(chunk)
                size = len(chunk)
                if retained + size > self.limit:
                    return gateway_error(413, "request_too_large", too_large)
                if size:
                    with self.lock:
                        if self.used + size > self.budget:
                            return gateway_error(503, "upload_capacity", "gateway upload buffer is full")
                        self.used += size
                        retained += size
                    if chunks and size < self._MIN_BLOCK and len(chunks[-1]) < self._MIN_BLOCK:
                        tail = chunks[-1]
                        if isinstance(tail, bytes):
                            tail = chunks[-1] = bytearray(tail)
                        tail.extend(chunk)
                    else:
                        chunks.append(chunk)
                if not message.get("more_body", False):
                    return None

        try:
            try:
                terminal = await asyncio.wait_for(read_body(), self.timeout)
            except asyncio.TimeoutError:
                await reject(408, "upload_timeout", "request body upload timed out")
                return
            if isinstance(terminal, Response):
                await terminal(scope, receive, send)
                return

            replayed = False

            async def replay_receive() -> dict:
                nonlocal replayed
                if replayed:
                    return await receive()
                if terminal is not None:
                    replayed = True
                    return terminal
                chunk = chunks.popleft() if chunks else b""
                if isinstance(chunk, bytearray):
                    chunk = bytes(chunk)
                replayed = not chunks
                return {"type": "http.request", "body": chunk, "more_body": not replayed}

            await self.app(scope, replay_receive, send)
        finally:
            chunks.clear()
            with self.lock:
                self.used -= retained


def _filter_capabilities_for_principal(doc: dict, principal: Any) -> dict:
    """Scope /v1/capabilities and /llms.txt to the caller's allowed endpoint set.

    Universal, anonymous, and invalid callers keep the public view (with
    private options already omitted when inference is not granted). Valid
    non-universal scoped tokens see only modalities, routes, models, and links
    they may use. A templated route is kept when the scope reaches any path
    under it (``principal.may_use``), since the caller can call some of it.
    """
    if principal is None or getattr(principal, "kind", None) not in ("token", "derived"):
        return doc
    if callable(getattr(principal, "is_universal", None)) and principal.is_universal():
        return doc
    filtered_modalities = []
    allowed_tags: set[str] = set()
    for mod in doc.get("modalities") or ():
        tag = mod.get("modality")
        routes = [
            r for r in (mod.get("routes") or ())
            if principal.may_use(
                classify_endpoint(
                    str(r.get("method") or "POST"),
                    str(r.get("path") or "/"),
                    modality=tag,
                )
            )
        ]
        if routes:
            mod_copy = dict(mod)
            mod_copy["routes"] = routes
            filtered_modalities.append(mod_copy)
            if isinstance(tag, str):
                allowed_tags.add(tag)
    doc["modalities"] = filtered_modalities
    doc["models"] = [
        m for m in (doc.get("models") or ())
        if m.get("modality") in allowed_tags
    ]
    links = doc.get("server", {}).get("links")
    if isinstance(links, dict):
        kept_links = {}
        for key, url in links.items():
            if not isinstance(url, str):
                continue
            path = url.split("?", 1)[0]
            method = "POST" if key in ("submit", "auth_derive") else "GET"
            ep = classify_endpoint(method, path)
            if ep.group == "discovery" or principal.may_use(ep):
                kept_links[key] = url
        doc["server"]["links"] = kept_links
    return doc


class ShutdownCancellationMiddleware:
    """Suppress only shutdown-driven HTTP task cancellation.

    Uvicorn may cancel handlers after its graceful-shutdown deadline.  Once
    the supervisor's stop event is set, that cancellation is expected control
    flow rather than an ASGI application failure.  Before response start we
    make a best-effort OpenAI-shaped 503; after start we simply let the
    connection close.  Client-disconnect cancellation while the server is
    otherwise running still propagates unchanged.
    """

    def __init__(self, app: Any, *, stop_event: Any) -> None:
        self.app = app
        self.stop_event = stop_event

    def _server_is_stopping(self) -> bool:
        is_set = getattr(self.stop_event, "is_set", None)
        return bool(callable(is_set) and is_set() is True)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def tracking_send(message: dict) -> None:
            nonlocal response_started
            await send(message)
            if message.get("type") == "http.response.start":
                response_started = True

        try:
            await self.app(scope, receive, tracking_send)
        except asyncio.CancelledError:
            if not self._server_is_stopping():
                raise
            if response_started:
                return
            response = gateway_error(
                503,
                "server_shutting_down",
                "request cancelled because the server is shutting down",
            )
            try:
                await response(scope, receive, send)
            except asyncio.CancelledError:
                # The transport may already be gone, or Uvicorn may issue a
                # second cancellation. Shutdown remains clean either way.
                return
            except Exception:  # noqa: BLE001
                return


class _OwnedStreamingResponse(StreamingResponse):
    """StreamingResponse whose ASGI call owns an idempotent async cleanup.

    A normal generator ``finally`` is insufficient when sending
    ``http.response.start`` fails before the first ``__anext__``.  The outer
    response lifecycle always runs this callback; the relay generator invokes
    the same callback for direct-iteration tests and early iterator close.
    """

    def __init__(
        self,
        *args: Any,
        cleanup: Callable[[], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        self._cleanup = cleanup
        super().__init__(*args, **kwargs)

    def add_cleanup(self, cleanup: Callable[[], Awaitable[None]]) -> None:
        """Run an additional owner cleanup after the stream settles."""
        previous = self._cleanup

        async def _combined_cleanup() -> None:
            try:
                await previous()
            finally:
                await cleanup()

        self._cleanup = _combined_cleanup

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._cleanup()


def _valid_model_id(value: Any) -> bool:
    """Return whether a routing key is a bounded, printable string."""
    return bool(
        isinstance(value, str)
        and value.strip()
        and len(value) <= _MAX_MODEL_ID_CHARS
        and not any(ord(char) < 32 or ord(char) == 127 for char in value)
    )


async def _prefetch_worker_response(
    response: httpx.Response,
    *,
    limit: int = _MAX_BUFFERED_WORKER_RESPONSE_BYTES,
) -> tuple[bytes | None, list[bytes], Any | None]:
    """Buffer a small worker response, or hand off a bounded prefix.

    ``httpx.Response.aread()`` has no byte ceiling.  A worker returning a
    large image, audio file, or malformed endless response could therefore
    make the gateway retain the entire body for every concurrent request.
    Read raw bytes in fixed-size chunks instead.  Bodies at or below ``limit``
    preserve the existing buffered ``Response`` path; larger bodies return a
    prefix plus the still-open iterator so the caller can relay the remainder
    with ``StreamingResponse``.

    Raw bytes are intentional: content-encoding headers are forwarded, so the
    gateway must not transparently decompress and then forward a stale header.
    """
    if limit <= 0:
        raise ValueError("worker response buffer limit must be positive")

    iterator = response.aiter_raw(
        chunk_size=_WORKER_RESPONSE_CHUNK_BYTES,
    ).__aiter__()
    chunks: list[bytes] = []
    total = 0
    while True:
        try:
            chunk = await iterator.__anext__()
        except StopAsyncIteration:
            return b"".join(chunks), [], None
        if not chunk:
            continue
        chunks.append(chunk)
        total += len(chunk)
        if total > limit:
            return None, chunks, iterator


def _proxy_headers(
    headers: Any,
    *,
    exclude: frozenset[str] = frozenset(),
) -> list[tuple[bytes, bytes]]:
    """Copy end-to-end headers, removing RFC hop-by-hop fields.

    In addition to the standard fixed names, HTTP/1.1 lets a sender nominate
    extension hop-by-hop headers through ``Connection``.  Forwarding either
    class through the gateway can leak connection-local state or confuse the
    next server/client in the chain. Raw pairs are retained so repeatable
    end-to-end fields (especially multiple ``Set-Cookie`` values) never collapse
    through a dict/``Headers.items()`` conversion.
    """
    raw = getattr(headers, "raw", None)
    if isinstance(raw, (list, tuple)):
        pairs = [(bytes(key), bytes(value)) for key, value in raw]
    else:
        pairs = [
            (
                str(key).encode("latin-1"),
                str(value).encode("latin-1"),
            )
            for key, value in headers.items()
        ]

    blocked = {
        name.lower().encode("ascii")
        for name in (_HOP_BY_HOP_HEADERS | exclude)
    }
    for key, value in pairs:
        if key.lower() != b"connection":
            continue
        blocked.update(
            token.strip().lower()
            for token in value.split(b",")
            if token.strip()
        )
    return [
        (key, value)
        for key, value in pairs
        if key.lower() not in blocked
    ]


def _install_response_headers(
    response: Response,
    headers: list[tuple[bytes, bytes]],
) -> Response:
    """Install raw forwarded pairs without losing generated safe headers."""
    forwarded_names = {key.lower() for key, _value in headers}
    generated = [
        (key, value)
        for key, value in response.raw_headers
        if key.lower() not in forwarded_names
    ]
    response.raw_headers = [*generated, *headers]
    return response


@dataclass(frozen=True)
class WorkerRoute:
    """One entry in the gateway's routing table.

    A worker may host multiple models; each gets its own WorkerRoute
    pointing at the same worker_url.
    """
    model_id: str
    worker_url: str
    worker_access: str | None = field(default=None, repr=False)


def _access_for_port(state, port: int) -> str | None:
    with state.lock:
        for spec in state.workers:
            if spec.port == port and spec.status == "running" and spec.worker_nonce:
                return access_token(spec.worker_nonce)
    return None


class _RoutingFormParser(MultiPartParser):
    """Read routing fields without spooling a second copy of each upload.

    Starlette still handles boundaries, field limits and ordering, including
    a file named "model" shadowing a previous text field. The proxy forwards
    the original body. If Starlette changes its part representation, fall
    back to parsing the file normally.
    """

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        part = getattr(self, "_current_part", None)
        if getattr(part, "file", None) is None:
            super().on_part_data(data, start, end)


async def extract_model_from_request(request: Any) -> Any:
    """Extract the `model` field from a request.

    - POST or PATCH with JSON body: body["model"]
    - POST with multipart/form-data body: form["model"]
      (used by /v1/audio/transcriptions, /v1/audio/translations, and
      future multipart endpoints like /v1/images/edits.)
    - GET / DELETE: query_params["model"]
    - Anything else: None

    Returns None (not raises) on missing/invalid. The caller decides
    what "no model specified" means (400, or fall back to default).
    """
    if request.method in ("GET", "DELETE"):
        return request.query_params.get("model")

    if request.method in ("POST", "PATCH"):
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            try:
                body_bytes = await request.body()
                body = json.loads(body_bytes)
                if not isinstance(body, dict):
                    return None
                return body.get("model")
            except (json.JSONDecodeError, ValueError):
                return None
        if content_type.partition(";")[0].strip() == "multipart/form-data":
            form = None
            try:
                # Cache the original bytes for _forward before parsing.
                await request.body()
                form = await _RoutingFormParser(request.headers, request.stream()).parse()
                model = form.get("model")
                # form values are strings or UploadFile; only the
                # string value is a valid model id.
                return model if isinstance(model, str) else None
            except Exception:  # noqa: BLE001
                return None
            finally:
                if form is not None:
                    try:
                        await form.close()
                    except Exception:  # noqa: BLE001
                        logger.debug("failed to close parsed multipart form", exc_info=True)

    return None


def _resolve_default_model(modality: str) -> str | None:
    """First ENABLED catalog model whose modality matches `modality`.

    Backs the gateway's MODEL_OPTIONAL_PATHS seam (see `proxy` below):
    a request to a path like /v1/translate that omits `model` resolves
    here instead of 400ing model_required. Iterates `known_models()` in
    its discovery order (bundled scripts first, in glob-sorted order,
    then persisted resolver entries), so a bundled default (e.g. m2m100
    for text/translation) wins on a fresh install. `is_enabled` returns
    False both for a genuinely catalog-disabled model AND for a bundled
    script that was never pulled (no catalog.json entry at all), so an
    unpulled bundled model is correctly skipped rather than treated as
    servable.
    """
    for candidate_id, entry in known_models().items():
        if entry.modality == modality and is_enabled(candidate_id):
            return candidate_id
    return None


def build_gateway(
    timeout: float | httpx.Timeout | None = _DEFAULT_WORKER_TIMEOUT,
    *,
    state: "object",
    aggregation_timeout: float | None = None,
    max_request_body_bytes: int | None = None,
) -> FastAPI:
    """Build the gateway FastAPI app over a SupervisorState.

    Inference requests route through `state.director` (lazy load, memory
    pressure eviction, admission). The aggregated endpoints re-derive the worker
    set per request from `state.workers`, filtered to status=='running',
    under the state's lock.

    `aggregation_timeout` bounds the per-worker httpx client used by the
    /v1/models and /health fan-out (NOT the per-request forward timeout,
    which stays `timeout`). Defaults to `None`, which resolves through
    `muse.core.config` (`server.aggregation_timeout_seconds` /
    `MUSE_AGGREGATION_TIMEOUT_SECONDS`, itself defaulting to 5.0) so an
    explicit caller-supplied value always wins and an unconfigured
    deployment sees the exact same 5.0s behavior as before this knob
    existed.

    The app exposes:

      - aggregated /v1/models, /health (registered first so the catch-all
        proxy below doesn't shadow them)
      - admin /v1/admin/* (registered before the proxy so admin paths win;
        each admin route requires Authorization: Bearer <MUSE_ADMIN_TOKEN>)
      - catch-all /{full_path:path} that forwards by `model` field to the
        worker hosting that model.
    """
    load_executor = ThreadPoolExecutor(
        max_workers=_LOAD_EXECUTOR_MAX_WORKERS,
        thread_name_prefix="muse-load",
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI):
        # Lifecycle: when uvicorn shuts the gateway down, drain any
        # outstanding admin job threads (pull subprocesses are SIGTERM'd
        # via JobStore.shutdown's join loop).
        try:
            yield
        finally:
            # Signal shutdown while Uvicorn's event loop is still alive.
            # Cold loads run in the dedicated load executor; their readiness
            # waits consume this event and unwind cleanly. Without this early
            # signal, Ctrl+C can appear to finish Uvicorn while the supervisor
            # stays hidden for a whole readiness wait.
            state.stop_event.set()
            try:
                load_executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:  # noqa: BLE001
                logger.warning("load executor shutdown failed: %s", e)
            if state is not None and getattr(state, "load_executor", None) is load_executor:
                state.load_executor = None
            runner = getattr(_app.state, "submit_runner", None)
            if runner is not None:
                try:
                    await runner.shutdown()
                except Exception as e:  # noqa: BLE001
                    logger.warning("submit runner shutdown failed: %s", e)
            try:
                from muse.admin.jobs import get_default_store
                get_default_store().shutdown(timeout=5.0)
            except Exception as e:  # noqa: BLE001
                logger.warning("admin job-store shutdown failed: %s", e)

    app = FastAPI(title="Muse Gateway", version=__version__, lifespan=_lifespan)
    app.state.routes_state = state
    app.state.load_executor = load_executor
    if state is not None:
        state.load_executor = load_executor
    app.state.timeout = _DEFAULT_WORKER_TIMEOUT if timeout is None else timeout
    app.state.max_request_body_bytes = (
        max_request_body_bytes
        if max_request_body_bytes is not None
        else int(config.get("server.max_request_body_mb")) * _MB
    )
    if (
        isinstance(app.state.max_request_body_bytes, bool)
        or type(app.state.max_request_body_bytes) is not int
        or app.state.max_request_body_bytes <= 0
    ):
        raise ValueError("max_request_body_bytes must be a positive integer")
    # Modality packages cannot change at runtime, so read this seam once.
    app.state.disconnect_cancellable_paths = disconnect_cancellable_paths()
    app.state.aggregation_timeout = (
        aggregation_timeout if aggregation_timeout is not None
        else config.get("server.aggregation_timeout_seconds")
    )

    def _routes_now() -> dict[str, WorkerRoute]:
        """The running workers, by model id, built fresh from state.workers.

        A worker that becomes ready after gateway boot is aggregated on the
        next request.
        """
        out: dict[str, WorkerRoute] = {}
        with state.lock:
            for spec in state.workers:
                if getattr(spec, "status", None) != "running":
                    continue
                url = f"http://127.0.0.1:{spec.port}"
                token = access_token(spec.worker_nonce) if spec.worker_nonce else None
                for m in spec.models:
                    out[m] = WorkerRoute(model_id=m, worker_url=url, worker_access=token)
        return out

    app.state.routes_now = _routes_now

    @app.get("/v1/models")
    async def list_models():
        cur = app.state.routes_now()
        workers = {r.worker_url: r.worker_access for r in cur.values()}
        aggregated: list[dict] = []
        async with _worker_client(app.state.aggregation_timeout) as client:
            async def _one(url: str, token: str | None) -> list[dict]:
                try:
                    headers = {ACCESS_HEADER: token} if token else {}
                    r = await client.get(f"{url}/v1/models", headers=headers)
                    if r.status_code != 200:
                        return []
                    body = r.json()
                    if not isinstance(body, dict):
                        return []
                    data = body.get("data", [])
                    if not isinstance(data, list):
                        return []
                    return [item for item in data if isinstance(item, dict)]
                except Exception as e:  # noqa: BLE001
                    # Broad on purpose: a worker is untrusted input once it
                    # answers at all. httpx.HTTPError covers transport
                    # failures (down / timeout); a 200 response with a
                    # non-JSON or non-dict body raises ValueError /
                    # AttributeError out of r.json() / .get(), which must
                    # degrade this ONE worker's contribution to "nothing"
                    # rather than propagate through gather() and 500 the
                    # whole aggregated endpoint for every client.
                    logger.warning(
                        "worker %s unreachable or returned invalid data: %s",
                        url, e,
                    )
                    return []
            results = await asyncio.gather(
                *[_one(url, token) for url, token in workers.items()], return_exceptions=True,
            )
        for items in results:
            # _one() already catches everything it can; return_exceptions=True
            # is belt-and-suspenders so a future gap in _one degrades this one
            # worker instead of 500ing the endpoint.
            if isinstance(items, BaseException):
                logger.warning("worker aggregation task failed: %s", items)
                continue
            aggregated.extend(items)

        # Fill last_loaded_at on resident entries. Workers
        # self-report it as null (they run outside a supervisor and have
        # no director); the gateway owns the load timestamps via
        # state.director.loaded[id].loaded_at, so we join them in here
        # before appending the unloaded rows.
        state = app.state.routes_state
        if state is not None:
            # Also advertise enabled-but-unloaded catalog models so
            # /v1/models reflects the catalog, not just resident workers.
            # The loaded workers above are authoritative for loaded=True;
            # every enabled catalog row not already present is appended
            # with loaded=False + its live unservable_reason (if any).
            # Revision lookups, servability checks and manifest reads are
            # blocking (provenance stats, capacity probes, weights walks),
            # so they run off the event loop.
            def enrich() -> list[dict]:
                _enrich_loaded_at(state, aggregated)
                return aggregated + _unloaded_catalog_entries(state, aggregated)

            aggregated = await asyncio.to_thread(enrich)
        return {"object": "list", "data": aggregated}

    @app.get("/health")
    async def health():
        cur = app.state.routes_now()
        worker_urls = {r.worker_url for r in cur.values()}
        modalities: set[str] = set()
        models: set[str] = set()
        any_down = False
        async with _worker_client(app.state.aggregation_timeout) as client:
            async def _one(url: str) -> dict | None:
                try:
                    r = await client.get(f"{url}/health")
                    if r.status_code != 200:
                        return None
                    body = r.json()
                    return body if isinstance(body, dict) else None
                except Exception as e:  # noqa: BLE001
                    # See the matching comment in list_models: a 200 with a
                    # non-JSON body must degrade this worker to "down", not
                    # 500 the whole /health aggregation.
                    logger.warning(
                        "worker %s unreachable or returned invalid data: %s",
                        url, e,
                    )
                    return None
            results = await asyncio.gather(
                *[_one(u) for u in worker_urls], return_exceptions=True,
            )
        state = app.state.routes_state
        for body in results:
            if body is None or isinstance(body, BaseException):
                # With a supervisor, the monitor's verdict below decides
                # (one missed poll is not an outage); a static gateway has
                # only this poll to go on.
                if state is None:
                    any_down = True
                continue
            raw_modalities = body.get("modalities", [])
            raw_models = body.get("models", [])
            if isinstance(raw_modalities, list):
                modalities.update(
                    value for value in raw_modalities if isinstance(value, str)
                )
            if isinstance(raw_models, list):
                models.update(
                    value for value in raw_models if isinstance(value, str)
                )
        # A worker is down once the monitor has given up on it or has
        # counted its threshold of failures, whatever its status: a crashed
        # process is set to the threshold but keeps status "running" through
        # backoff, spawn and wait_for_ready. A single failed check is not an
        # outage.
        if state is not None:
            from muse.cli_impl.supervisor import _FAILURE_THRESHOLD

            with state.lock:
                if any(
                    getattr(spec, "status", None) == "dead"
                    or getattr(spec, "failure_count", 0) >= _FAILURE_THRESHOLD
                    for spec in state.workers
                ):
                    any_down = True
        # Also report enabled-but-unloaded catalog models so the
        # serviceable surface matches /v1/models: a request naming one of
        # these triggers an on-demand load.
        if state is not None:
            already = [{"id": m} for m in models]
            unloaded = await asyncio.to_thread(
                _unloaded_catalog_entries, state, already,
            )
            for entry in unloaded:
                models.add(entry["id"])
                if entry.get("modality"):
                    modalities.add(entry["modality"])
        return {
            "status": "degraded" if any_down else "ok",
            "modalities": sorted(modalities),
            "models": sorted(models),
        }

    from muse.cli_impl.agent_routes import GATEWAY_PATHS, gateway_auth, gateway_links, install_agent_routes

    async def capabilities_document(
        request: Request,
        *,
        modality: str | None = None,
        model: str | None = None,
        q: str | None = None,
        loaded: bool | None = None,
        include_options: bool = True,
    ) -> dict:
        """The capabilities document for this request's base URL.

        Gathered off the event loop: the catalog read, servability checks
        and telemetry query are blocking. Never loads or acquires a model.
        Raises UnknownFilter for an unknown `modality` / `model`.
        """
        principal = getattr(request.state, "auth_principal", None)
        if principal is None:
            principal = load_policy().authenticate(
                request.headers.get("authorization"),
                trusted_lan=is_trusted_lan_request(request),
            )
        can_read_voices = principal.allows(
            classify_endpoint("GET", "/v1/audio/speech/voices", modality="audio/speech")
        )
        doc = await asyncio.to_thread(
            _capabilities_document,
            app.state.routes_state, app.state.routes_now,
            app_base_url(request), modality, model,
            q=q,
            loaded=loaded,
            include_options=include_options and can_read_voices,
        )
        doc["server"]["links"] = gateway_links(request)
        doc["server"]["auth"] = gateway_auth(request)
        return _filter_capabilities_for_principal(doc, principal)

    app.state.capabilities_document = capabilities_document

    # Admin routes mounted BEFORE the catch-all so /v1/admin/* paths
    # win the dispatch even though the proxy below would also match
    # them. Auth is enforced on every admin route via the Depends in
    # build_admin_router, so an anonymous /v1/admin/* request returns
    # 503 (no token configured) or 401/403 (token mismatch) before
    # touching any worker. Importing inside build_gateway keeps the
    # admin module out of the import path of muse.cli_impl.worker
    # (which loads inside per-model venvs that may not have fastapi
    # extras installed).
    from muse.admin.errors import install_admin_error_handler
    from muse.admin.routes import build_admin_router
    app.include_router(build_admin_router())
    # Unwrap the admin auth dependency's OpenAI-shaped HTTPException
    # details so /v1/admin/* auth errors emit a bare {"error": {...}}
    # envelope, matching the route-level admin errors instead of the
    # default {"detail": {"error": {...}}} double-wrap.
    install_admin_error_handler(app)

    # Dashboard router (/dashboard shell + gated /v1/telemetry/* JSON+SSE
    # endpoints), gated on telemetry.enabled (a global off-switch). The
    # /dashboard HTML shell itself never touches state; only the gated data
    # endpoints do.
    tickets = None
    app.state.dashboard_enabled = bool(config.get("telemetry.enabled"))
    if app.state.dashboard_enabled:
        tickets = LogTicketStore(config.get("telemetry.log_ticket_ttl_seconds"))
        app.include_router(
            build_dashboard_router(
                state,
                inventory=lambda: _status_catalog(state),
                tickets=tickets,
            )
        )

    from muse.cli_impl.auth_routes import build_auth_router
    app.include_router(build_auth_router())

    install_agent_routes(app, capabilities=capabilities_document)

    # Single unified admission check backed by muse.core.auth's finite-universe
    # Boolean set algebra: every route (admin, telemetry, submit, auth,
    # inference, discovery) reduces to one `principal.allows(endpoint)` test.
    def admission(scope: dict) -> Response | None:
        # A /v1/submit batch step was authorized against the submitting
        # principal at submission. The mark is an ASGI scope key that only
        # the in-process dispatcher sets; no HTTP header can produce it.
        if scope.get(BATCH_STEP_SCOPE_KEY) is True:
            return None
        request = Request(scope)
        # Authorize the path the router will match. `request.url` is rebuilt
        # from request headers and must never decide what a request is.
        route_path = scope_route_path(scope)
        # Short-lived SSE log-stream ticket bypass (EventSource cannot set headers).
        follow_q = (request.query_params.get("follow") or "").lower() in {"1", "true", "yes"}
        accept_sse = "text/event-stream" in (request.headers.get("accept") or "").lower()
        if (
            request.method == "GET"
            and route_path.startswith("/v1/telemetry/logs/")
            and (follow_q or accept_sse)
            and tickets
            and tickets.validate(request.query_params.get("ticket"))
        ):
            return None

        policy = load_policy()
        ep = classify_endpoint(request.method, route_path, routed=True)
        decision = policy.authorize(
            ep,
            request.headers.get("authorization"),
            trusted_lan=is_trusted_lan_request(request),
        )
        scope.setdefault("state", {})["auth_principal"] = decision.principal
        # Public discovery endpoints remain readable by any caller (with scoped
        # tokens receiving a capabilities/llms.txt view filtered to their set).
        # Open-to-anonymous inference endpoints also accept unrecognized dummy
        # Bearer headers (as sent by OpenAI SDK clients).
        if policy.anonymous_scope.matches(ep) and (
            ep.group == "discovery" or decision.principal.kind == "invalid"
        ):
            return None
        # Any non-invalid caller may self-inspect via GET /v1/auth/whoami.
        if (
            ep.method == "GET"
            and ep.path == "/v1/auth/whoami"
            and decision.principal.kind != "invalid"
        ):
            return None
        # With telemetry switched off its routes are not mounted: answer 404
        # here rather than ask for a token to a surface that does not exist.
        # The request ends here, so nothing passes on unauthorized.
        if ep.group == "telemetry" and not app.state.dashboard_enabled:
            return gateway_error(404, "not_found", "Unknown gateway operation")
        if not decision.allowed:
            return gateway_error(
                decision.status,
                decision.code or "insufficient_scope",
                decision.message or "Forbidden",
            )
        return None

    app.add_middleware(
        RequestBodyLimitMiddleware,
        limit=app.state.max_request_body_bytes,
        budget=int(config.get("server.upload_budget_mb")) * _MB,
        timeout=float(config.get("server.upload_timeout_seconds")),
        admission=admission,
    )
    stop_event = getattr(state, "stop_event", None)
    if callable(getattr(stop_event, "is_set", None)):
        # Added after the body limiter so it is the outermost user middleware
        # and covers body reads, queue waits, route dispatch, and response-body
        # iteration rather than only selected awaits inside the proxy route.
        app.add_middleware(
            ShutdownCancellationMiddleware,
            stop_event=stop_event,
        )
    # Batch/DAG submission (/v1/submit*). Steps are authorized against the
    # submitting principal at submission; each ready step is then sent
    # in-process to this app as an ordinary request carrying the batch mark.
    from muse.cli_impl.submit import (
        SubmitRunner,
        build_submit_router,
        make_asgi_dispatcher,
    )
    submit_runner = SubmitRunner(dispatch_fn=make_asgi_dispatcher(app))
    app.state.submit_runner = submit_runner
    if state is not None:
        state.submit_runner = submit_runner
    app.include_router(build_submit_router(submit_runner))

    # Light routes (muse.core.light): model-free routes a modality exports
    # beside its router, answered here from disk ahead of the catch-all, so
    # they never acquire, spawn or cold-load. Left out of the gateway's own
    # schema: merge_openapi adds them from the modality schemas, with their
    # DISCOVERY descriptions.
    from muse.cli_impl.light_catalog import GatewayLightCatalog
    light_catalog = GatewayLightCatalog(
        state, app.state.timeout, app.state.disconnect_cancellable_paths)
    for tag, hooks in light_hooks().items():
        if hooks.build_light_router is not None:
            app.include_router(
                hooks.build_light_router(light_catalog), include_in_schema=False)

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.api_route(
        "/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
        include_in_schema=False,
    )
    async def proxy(request: Request, full_path: str):
        # The aggregated endpoints (/v1/models, /health) are explicit routes
        # registered BEFORE this catch-all, so they win via FastAPI's
        # registration order.

        # A model ID on a stale diagnostic or admin URL is a filter, not
        # permission to start a worker. Explicit gateway routes matched above.
        route_path = "/" + full_path
        if route_path.rstrip("/") in GATEWAY_PATHS or route_path.startswith(("/v1/admin/", "/v1/telemetry/", "/v1/auth/", "/v1/submit/")):
            return gateway_error(404, "not_found", "Unknown gateway operation")
        # Validate against discovered modality routes BEFORE model extraction
        # and BEFORE director.acquire(): unknown paths must 404 (not 400
        # model_required, which tricks agents into retrying a bogus URL with a
        # model and triggering a cold load just for the worker to 404).
        route_modality, allowed_methods = _match_modality_route(request.method, route_path)
        if route_modality is None:
            if allowed_methods:
                allow = ", ".join(sorted(allowed_methods))
                return gateway_error(
                    405,
                    "method_not_allowed",
                    f"Method {request.method} is not allowed on {route_path}; use {allow}.",
                    headers={"Allow": allow},
                )
            return gateway_error(
                404,
                "not_found",
                _unknown_route_message(request.method, route_path),
            )
        # RequestBodyLimitMiddleware already bounded (and replays) the body.
        body = await request.body()

        # A modality may declare a strict parser for its paths (decision's
        # /v1/systemone). It runs on the raw body BEFORE model selection, so
        # a malformed, oversized or duplicate-`model` body is rejected before
        # any catalog lookup or cold load, and routing uses the parser's
        # `.model` rather than the lenient read below.
        # Match modality declarations against the route inside the gateway.
        # request.url.path can also contain a parent application's mount path.
        strict = (
            strict_request_parsers().get(route_path)
            if request.method == "POST" else None
        )
        if strict is not None:
            rejected, model_id = _strict_model(strict, body)
            if rejected is not None:
                return rejected
        else:
            model_id = await extract_model_from_request(request)
        if model_id is not None and not _valid_model_id(model_id):
            return gateway_error(
                400,
                "invalid_model",
                "`model` must be a non-empty string of at most "
                f"{_MAX_MODEL_ID_CHARS} characters without control characters",
            )
        if model_id is None:
            # MODEL_OPTIONAL_PATHS seam (spec 2026-07-09): a modality
            # package may declare paths where `model` is optional (e.g.
            # text_translation's /v1/translate, /translate, /languages --
            # LibreTranslate clients never send a model field). Any OTHER
            # path with no model keeps today's 400 model_required exactly.
            tag = model_optional_paths().get(route_path)
            if tag is None:
                return gateway_error(
                    400, "model_required",
                    "request is missing a `model` field (required for gateway routing)",
                )
            default_id = _resolve_default_model(tag)
            if default_id is None:
                return gateway_error(
                    503, "no_default_model",
                    f"no enabled model of modality {tag!r} is available to "
                    f"serve {request.url.path!r}; pull and enable one, or "
                    f"pass an explicit `model` field",
                )
            logger.debug(
                "gateway: resolved default model %r (modality %r) for %r",
                default_id, tag, request.url.path,
            )
            model_id = default_id

        # Lazy load: director.acquire returns the worker port (cold load,
        # pressure eviction and singleton-load coordination included) and the
        # forward releases it on completion.
        return await _route_via_director(
            request, full_path, model_id, app.state.routes_state,
            app.state.timeout,
            cancellable_paths=app.state.disconnect_cancellable_paths,
        )

    return app


def _director_loaded(director: Any) -> "dict | None":
    """A copy of ``director.loaded`` taken under its lock (briefly).

    None when there is no real loaded map: no director, or a loose test
    double whose ``loaded`` is not a dict.
    """
    loaded = getattr(director, "loaded", None)
    if not isinstance(loaded, dict):
        return None
    lock = getattr(director, "lock", None)
    if lock is None:
        return dict(loaded)
    with lock:
        return dict(loaded)


def _enrich_loaded_at(state: Any, aggregated: list[dict]) -> None:
    """Fill last_loaded_at on resident /v1/models entries, in place.

    Per-model workers self-report last_loaded_at=None because they run
    outside a supervisor and own no LoadDirector. The gateway holds the
    load timestamps in state.director.loaded[id].loaded_at (monotonic
    seconds), so it joins them onto the worker-reported rows here.

    Best-effort and non-fatal: a missing director, a non-dict `loaded`
    (e.g. a bare MagicMock in tests), or any read failure leaves the
    entries untouched. Entries that already carry a non-null
    last_loaded_at are never overwritten.
    """
    for entry in aggregated:
        if entry.get("revision") is None and isinstance(entry.get("id"), str):
            entry["revision"] = lookup_revision(entry["id"]).revision
    try:
        loaded = _director_loaded(getattr(state, "director", None))
    except Exception as e:  # noqa: BLE001
        logger.warning("/v1/models: loaded_at join failed: %s", e)
        return
    if loaded is None:
        return
    snap = {mid: getattr(e, "loaded_at", None) for mid, e in loaded.items()}
    for entry in aggregated:
        if entry.get("last_loaded_at") is not None:
            continue
        mono = snap.get(entry.get("id"))
        if mono is None:
            continue
        entry["last_loaded_at"] = _format_loaded_at({"loaded_at": mono})


def _safe_stored_manifest(entry: Any) -> dict:
    """The descriptive strings of a catalog entry's stored manifest.

    Fallback when `get_manifest` rejects invalid legacy/operator metadata:
    keep only safe descriptive strings, never unvalidated capabilities.
    """
    stored = entry.get("manifest") if isinstance(entry, dict) else None
    if not isinstance(stored, dict):
        return {}
    return {
        key: stored[key]
        for key in ("modality", "description", "license", "hf_repo")
        if isinstance(stored.get(key), str)
    }


# Static ModelFacts per model id, valid for one catalog file version.
_capabilities_cache: dict[str, ModelFacts] = {}
_capabilities_cache_key: tuple | None = None
_capabilities_cache_lock = threading.Lock()


def _reset_capabilities_cache() -> None:
    global _capabilities_cache, _capabilities_cache_key
    with _capabilities_cache_lock:
        _capabilities_cache = {}
        _capabilities_cache_key = None


def _catalog_file_key() -> tuple | None:
    from muse.core import catalog_store
    try:
        path = catalog_store._catalog_path()
        return catalog_store._catalog_file_key(path, path.lstat())
    except OSError:
        return None


def _listing_metadata(model_id: str, catalog: dict) -> tuple[dict, ModelRevision]:
    """Resolve the public manifest and revision from one listing snapshot."""
    entry = catalog.get(model_id)
    try:
        manifest = get_manifest(model_id)
        source = manifest
    except Exception as e:  # noqa: BLE001
        if not isinstance(e, (CatalogError, KeyError)):
            logger.warning("listing manifest for %s failed: %s", model_id, e)
        # Preserve lookup_revision's fallback for adapter bases and
        # stored commits without publishing unvalidated capabilities.
        source = entry.get("manifest") if isinstance(entry, dict) else None
        manifest = _safe_stored_manifest(entry)
    if not isinstance(manifest, dict):
        manifest = {}
    if isinstance(entry, dict):
        try:
            return manifest, model_revision(model_id, entry, source or {}, catalog)
        except (TypeError, ValueError):
            pass
    return manifest, ModelRevision(model_id, None, (), None)


def _sized_listing(model_id: str, catalog: dict, device: str) -> tuple[dict, ModelRevision, float | None]:
    """Share the cold sizing ladder across discovery and the live status probe."""
    manifest, revision = _listing_metadata(model_id, catalog)
    caps = manifest.get("capabilities")
    memory_gb = caps.get("memory_gb") if isinstance(caps, dict) else None
    try:
        # The director's own sizing ladder (declared, probe, weights on
        # disk). Placement is not resolved: it can touch the GPU and does
        # not change the size.
        sized = backfill_manifest_memory(
            manifest, model_id, supervisor_device=device, resolve_placement=False,
            catalog=catalog,
        )
        memory_gb = (sized.get("capabilities") or {}).get("memory_gb", memory_gb)
    except Exception as e:  # noqa: BLE001
        logger.warning("/v1/capabilities: sizing %s failed: %s", model_id, e)
    return manifest, revision, memory_gb


def _status_catalog(state: Any) -> dict[str, Candidate]:
    key = _catalog_file_key()
    # No stable file version means there is nothing safe to cache.
    default_idle = getattr(getattr(state, "idle_sweeper", None), "default_idle_timeout_seconds",
                           config.get("server.idle_timeout_seconds"))
    return _status_candidates(key if key is not None else object(), state.device, default_idle)


@functools.lru_cache(maxsize=1)
def _status_candidates(version: object, device: str, default_idle: float | None) -> dict[str, Candidate]:
    """Only cache immutable catalog fields. Do not start a native interpreter for a hint."""
    from muse.cli_impl.idle_sweeper import idle_timeout
    from muse.core.placement import effective_device, is_native_gguf

    result = {}
    catalog = _read_catalog()
    for mid, entry in catalog.items():
        if not isinstance(entry, dict) or not entry.get("enabled", True):
            continue
        manifest, _, memory = _sized_listing(mid, catalog, device)
        caps = manifest.get("capabilities") or {}
        target = effective_device(entry.get("device_override"), caps.get("device"), device)
        if is_native_gguf(manifest):
            layers = entry.get("gpu_layers_override", caps.get("n_gpu_layers"))
            if layers == 0:
                target = "cpu"
            elif target == "auto":
                target = None  # Native offload depends on the installed build.
        result[mid] = Candidate(
            manifest.get("modality") or entry.get("modality", ""), target, memory,
            idle_timeout(manifest, default_idle),
            _effective_max_concurrency(manifest),
        )
    return result


def _capability_facts(model_id: str, catalog: dict, device: str) -> ModelFacts:
    """Static facts for one model. Best-effort: bad metadata degrades."""
    entry = catalog.get(model_id)
    entry = entry if isinstance(entry, dict) else {}
    manifest, revision, memory_gb = _sized_listing(model_id, catalog, device)
    stored = entry.get("manifest")
    fallback_modality = (
        stored.get("modality") if isinstance(stored, dict) else None
    ) or entry.get("modality")
    return model_facts(
        model_id, manifest,
        revision=revision,
        memory_gb=memory_gb,
        modality=fallback_modality if isinstance(fallback_modality, str) else None,
    )


def _capabilities_document(
    state: Any,
    routes_now: Callable[[], dict],
    base_url: str,
    modality: str | None,
    model: str | None,
    *,
    q: str | None = None,
    loaded: bool | None = None,
    include_options: bool = True,
) -> dict:
    """Gather facts and live state, then build the document (blocking).

    Lists enabled catalog models plus resident ones (mirroring /v1/models).
    Static facts are cached per catalog file version; live state is read
    fresh. Never acquires from the director or loads a model.
    """
    global _capabilities_cache, _capabilities_cache_key
    key = _catalog_file_key()
    try:
        catalog = _read_catalog()
    except Exception as e:  # noqa: BLE001
        logger.warning("/v1/capabilities: catalog read failed: %s", e)
        catalog = {}
    if not isinstance(catalog, Mapping):
        catalog = {}
    director = getattr(state, "director", None) if state is not None else None
    loaded_meta: dict[str, tuple[str | None, float | None]] = {}
    in_flight_loads: list[str] = []
    pools = {}
    if director is not None:
        dlock = getattr(director, "lock", None)
        ctx = dlock if hasattr(dlock, "__enter__") else contextlib.nullcontext()
        with ctx:
            from muse.cli_impl.load_director import LoadDirector

            if isinstance(director, LoadDirector):
                pools = {p: director.pool_snapshot(p) for p in ("cpu", *director.gpu_pools)}
            for mid, ent in (getattr(director, "loaded", None) or {}).items():
                loaded_meta[mid] = (
                    getattr(ent, "pool", None),
                    getattr(ent, "memory_gb", None),
                )
            in_flight_loads = sorted(
                str(k) for k in (getattr(director, "in_flight_loads", None) or {})
            )

    resident = set(loaded_meta)
    try:
        resident.update(routes_now())
    except Exception as e:  # noqa: BLE001
        logger.warning("/v1/capabilities: route snapshot failed: %s", e)
    ids = [
        mid for mid, entry in catalog.items()
        if mid in resident or (isinstance(entry, dict) and entry.get("enabled", True))
    ]
    ids += sorted(resident - set(ids))
    if model is not None:
        if model not in ids:
            raise UnknownFilter(f"unknown model {model!r}")
        ids = [model]

    with _capabilities_cache_lock:
        if key is None or key != _capabilities_cache_key:
            _capabilities_cache = {}
            _capabilities_cache_key = key
        cached = dict(_capabilities_cache)
    device = getattr(state, "device", "auto") if state is not None else "auto"
    fresh = {
        mid: _capability_facts(mid, catalog, device)
        for mid in ids if mid not in cached
    }
    if fresh and key is not None:
        with _capabilities_cache_lock:
            if _capabilities_cache_key == key:
                _capabilities_cache.update(fresh)

    cold: dict = {}
    store = getattr(state, "telemetry_store", None)
    if store is not None:
        try:
            cold = store.last_cold_load_seconds()
        except Exception as e:  # noqa: BLE001
            logger.warning("/v1/capabilities: cold-load query failed: %s", e)
    gate = getattr(state, "concurrency_gate", None)
    depths: dict | None = None
    if gate is not None:
        try:
            depths = gate.depths()
        except Exception as e:  # noqa: BLE001
            logger.warning("/v1/capabilities: queue depths failed: %s", e)
        if not isinstance(depths, dict):
            depths = None  # unknown is never rendered as 0

    pairs: list[tuple[ModelFacts, ModelState]] = []
    capacity = None
    for mid in ids:
        facts_obj = cached.get(mid) or fresh[mid]
        if model is None and modality is not None and facts_obj.modality != modality:
            continue
        is_loaded = mid in resident
        reason = None
        if not is_loaded and state is not None:
            try:
                if capacity is None:
                    capacity = servability_capacity(state)
                reason = revalidate_servability(state, mid, capacity=capacity, catalog=catalog)
            except Exception as e:  # noqa: BLE001
                logger.warning("/v1/capabilities: servability of %s failed: %s", mid, e)
                reason = getattr(state, "unservable_reasons", {}).get(mid)
        seconds = cold.get(mid) if isinstance(cold, dict) else None
        cat_entry = catalog.get(mid) if isinstance(catalog.get(mid), dict) else {}
        l_pool, charged = loaded_meta.get(mid, (None, None))
        if isinstance(charged, (float, int)) and charged != facts_obj.memory_gb:
            # The cached manifest describes the next cold load. A resident
            # model can already be charged a different amount by the director.
            facts_obj = replace(facts_obj, memory_gb=charged)
        pool_hint = l_pool
        if not pool_hint:
            dev_ov = cat_entry.get("device_override") or facts_obj.capabilities.get("device")
            if dev_ov in ("cpu", "cuda", "mps"):
                pool_hint = str(dev_ov)
        pairs.append((facts_obj, ModelState(
            loaded=is_loaded,
            last_cold_load_seconds=float(seconds) if isinstance(seconds, (int, float)) else None,
            queue_depth=None if depths is None else int(depths.get(mid, 0)),
            unservable_reason=reason,
            pool=pool_hint,
        )))

    if not include_options and (modality is not None or model is not None):
        selected = {f.id for f, _ in pairs}
        in_flight_loads = [mid for mid in in_flight_loads if mid in selected]
    logistics = _build_server_logistics(
        pools=pools,
        loaded_meta=loaded_meta,
        depths=depths,
        in_flight_loads=in_flight_loads,
        eviction_policy=getattr(director, "eviction_policy", None),
    )
    doc = build_document(
        server=server_block(
            version=__version__,
            node=node_name(state),
            base_url=base_url,
            logistics=logistics,
            providers=_pull_providers(),
        ),
        discovery=modality_discovery(),
        models=pairs,
        modality=modality,
        model=model,
        q=q,
        loaded=loaded,
        options=_model_options([facts for facts, _ in pairs]) if include_options else {},
    )

    notes = operator_notes()
    from muse.observability.profiles import load_profiles, profile_for_model
    all_profiles = load_profiles()
    for entry in doc["models"]:
        if note := notes.get(entry["id"]):
            entry["operator_note"] = note
        if prof := profile_for_model(entry["id"], entry.get("pool"), all_profiles=all_profiles):
            entry["profile"] = prof
            if (
                entry.get("last_cold_load_seconds") is None
                and prof.get("pool") == entry.get("pool") and not prof.get("stale")
                and isinstance(prof.get("cold_load_ms"), (int, float))
            ):
                entry["last_cold_load_seconds"] = round(prof["cold_load_ms"] / 1000.0, 2)
    return doc


def _pull_providers() -> list[dict] | None:
    """Installed pull providers for the capabilities document (cached)."""
    global _PULL_PROVIDERS
    if _PULL_PROVIDERS is None:
        try:
            from muse.core.resolvers import builtin_providers

            _PULL_PROVIDERS = builtin_providers()
        except Exception:  # noqa: BLE001 - discovery must never fail on this
            logger.warning("could not list pull providers", exc_info=True)
            _PULL_PROVIDERS = []
    return _PULL_PROVIDERS or None


_PULL_PROVIDERS: list[dict] | None = None


def _build_server_logistics(
    *,
    pools: dict[str, PoolSnapshot],
    loaded_meta: dict[str, tuple[str | None, float | None]],
    depths: dict | None,
    in_flight_loads: list[str],
    eviction_policy: str | None = None,
) -> dict[str, Any]:
    """Snapshot live VRAM/RAM headroom, warm models, and scheduling knobs."""
    from muse.core import memory_probe

    gpu_total = memory_probe.gpu_total_gb()
    gpu_free = memory_probe.gpu_free_gb()
    ram_free = memory_probe.cpu_free_gb()
    out: dict[str, Any] = {
        "device": "cuda" if gpu_total is not None else "cpu",
        "warm_models": [
            {
                "id": mid,
                "pool": pool or "unknown",
                "memory_gb": round(float(mem_gb), 2) if isinstance(mem_gb, (int, float)) else None,
                "queue_depth": None if depths is None else int(depths.get(mid, 0)),
            }
            for mid, (pool, mem_gb) in sorted(loaded_meta.items())
        ],
        "in_flight_loads": list(in_flight_loads),
        "idle_timeout_seconds": float(config.get("server.idle_timeout_seconds") or 0.0),
        "colocate_workers": bool(config.get("server.colocate_workers")),
        "eviction_policy": (
            eviction_policy if isinstance(eviction_policy, str)
            else config.get("server.eviction_policy")
        ),
    }
    if gpu_total is not None:
        out["vram_total_gb"] = round(float(gpu_total), 2)
    # Each NVIDIA card muse uses, with the loaded models on it. The vram_*
    # fields describe the first card ("cuda" or "cuda:0").
    out["gpus"] = memory_probe.gpu_report({m: p for m, (p, _) in loaded_meta.items()})
    first_gpu = next((p for p in pools if p != "cpu"), "cuda")
    for label, pool, device, free in (
        ("ram", "cpu", "cpu", ram_free), ("vram", first_gpu, "gpu", gpu_free),
    ):
        usage = pools.get(pool)
        if usage is None:
            # A standalone gateway may have no director.
            budget = config.get(f"server.{device}_budget_gb")
            headroom = float(config.get(f"server.{device}_headroom_gb"))
            remaining = budget
            reserved = 0.0
        else:
            budget = usage.budget_gb
            headroom = usage.headroom_gb
            remaining = usage.remaining_gb
            reserved = usage.reserved_gb
        if budget is not None:
            out[f"{label}_budget_gb"] = budget
        if free is not None:
            out[f"{label}_free_gb"] = round(free, 2)
            out[f"{label}_usable_gb"] = round(max(0.0, free - headroom), 2)
        available = memory_probe.available_capacity_gb(
            live_free_gb=free, budget_gb=remaining, headroom_gb=headroom,
        )
        if available is not None:
            out[f"{label}_headroom_gb"] = headroom
            out[f"{label}_loadable_gb"] = round(max(0.0, available - reserved), 2)
    return out


def _model_options(facts: list[ModelFacts]) -> dict[str, dict]:
    """{model id: named options} from each modality's ``model_options`` hook
    (muse.core.light), e.g. a saved-voice model's voices. Blocking (reads
    disk); never loads a model. A failing hook is logged and leaves that
    model without options."""
    try:
        hooks = light_hooks()
    except Exception as e:  # noqa: BLE001
        logger.warning("/v1/capabilities: light hooks failed: %s", e)
        return {}
    out: dict[str, dict] = {}
    for f in facts:
        hook = getattr(hooks.get(f.modality), "model_options", None)
        if hook is None:
            continue
        try:
            opts = hook(f.id, f.capabilities)
        except Exception as e:  # noqa: BLE001
            logger.warning("/v1/capabilities: options for %s failed: %s", f.id, e)
            continue
        if isinstance(opts, dict) and opts:
            out[f.id] = opts
    return out


def _unloaded_catalog_entries(state: Any, loaded: list[dict]) -> list[dict]:
    """Build /v1/models entries for enabled-but-unloaded catalog models.

    `loaded` is the entries already aggregated from resident workers; their
    ids are skipped. Returns one entry per enabled catalog row that isn't
    already loaded, marked loaded=False with a freshly revalidated
    `unservable_reason` (if any). Missing environments remain visible.
    Best-effort: a catalog read failure
    yields no extra entries rather than failing the endpoint.
    """
    loaded_ids = {e.get("id") for e in loaded}
    try:
        catalog = _read_catalog()
    except Exception as e:  # noqa: BLE001
        logger.warning("/v1/models: catalog read failed: %s", e)
        return []
    out: list[dict] = []
    capacity = None
    for model_id, entry in catalog.items():
        if model_id in loaded_ids:
            continue
        if not entry.get("enabled", True):
            continue
        if capacity is None:
            # One live reading for the whole listing (psutil + NVML).
            capacity = servability_capacity(state)
        reason = revalidate_servability(state, model_id, capacity=capacity, catalog=catalog)
        manifest, revision = _listing_metadata(model_id, catalog)
        modality = manifest.get("modality") or entry.get("modality", "")
        if not isinstance(modality, str):
            modality = ""
        out.append(build_model_entry(
            model_id, modality, manifest,
            loaded=False, last_loaded_at=None,
            unservable_reason=reason,
            revision=revision.revision,
        ))
    return out


def _cold_model_needs_servability_check(director: Any, model_id: str) -> bool:
    """Whether a real director has no resident entry for ``model_id``.

    Boot validation cannot see models pulled or materially edited after the
    supervisor starts.  Cold requests therefore re-check permanent fit even
    when no old stamp exists.  Loose test doubles expose a fabricated
    ``loaded`` mock; only a concrete dict opts into this additional path.
    """
    loaded = _director_loaded(director)
    return loaded is not None and model_id not in loaded


_manifest_preparations: dict[tuple, asyncio.Task] = {}
# model id -> (key, (manifest, revision headers)) for resident models; the
# key carries that model's serialized catalog row so a catalog write for an
# unrelated model (such as another model's cold-load peak writeback) never
# invalidates hot models.
_hot_preparations: dict[str, tuple[tuple, tuple[dict, list]]] = {}


def _catalog_row_key(catalog_entry: Any) -> str | None:
    if not isinstance(catalog_entry, Mapping):
        return None
    try:
        return json.dumps(catalog_entry, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return None


async def _prepare_director_manifest(
    state: Any, model_id: str, catalog_entry: dict | None, *, check_servability: bool,
) -> tuple[str | None, dict]:
    """Share one off-loop placement check; request cancellation owns no child."""
    requested = state.device
    key = (
        asyncio.get_running_loop(), id(state), id(state.director), model_id, requested,
        json.dumps(catalog_entry, sort_keys=True),
        tuple(sorted(_director_capacity_knobs(state.director).items())),
        check_servability,
    )

    def prepare() -> tuple[str | None, dict]:
        if check_servability:
            reason = revalidate_servability(state, model_id)
            if reason is not None:
                return reason, {}
        manifest = get_manifest(model_id)
        from muse.core.placement import is_native_gguf
        if (
            is_native_gguf(manifest)
            and isinstance(getattr(state.director, "loaded", None), dict)
            and not _cold_model_needs_servability_check(state.director, model_id)
        ):
            return None, backfill_manifest_memory(
                manifest, model_id, supervisor_device=requested, resolve_placement=False,
            )
        return None, backfill_manifest_memory(manifest, model_id, supervisor_device=requested)

    pending = _manifest_preparations.get(key)
    if pending is None:
        pending = asyncio.create_task(asyncio.to_thread(prepare))
        _manifest_preparations[key] = pending

        def finished(task: asyncio.Task) -> None:
            _manifest_preparations.pop(key, None)
            # Retrieve an orphaned exception if every HTTP waiter disconnected.
            if not task.cancelled():
                task.exception()

        pending.add_done_callback(finished)
    return await asyncio.shield(pending)


def _start_vram_tracking(state: Any, request_id: str) -> Any | None:
    vram_tracker = getattr(state, "telemetry_vram_tracker", None)
    if vram_tracker is None:
        return None
    try:
        vram_tracker.begin(request_id)
        return vram_tracker
    except Exception:  # noqa: BLE001
        logger.warning("request VRAM tracking failed to start", exc_info=True)
        return None


def _finish_vram_tracking(tracker: Any, request_id: str) -> float | None:
    if tracker is None:
        return None
    try:
        return tracker.finish(request_id)
    except Exception:  # noqa: BLE001
        logger.warning("request VRAM tracking failed to finish", exc_info=True)
        return None


def _snapshot_trace_pool_and_solo_gpu(
    state: Any, model_id: str, pool: str | None,
) -> tuple[str | None, bool]:
    """Capture resolved pool and solo-GPU occupancy under ``director.lock``."""
    director = getattr(state, "director", None)
    if director is None:
        return pool, False
    solo_gpu = False
    dlock = getattr(director, "lock", None)
    with (dlock if dlock is not None else contextlib.nullcontext()):
        loaded_map = getattr(director, "loaded", None)
        if not isinstance(loaded_map, Mapping):
            return pool, False
        if not pool and model_id in loaded_map:
            pool = getattr(loaded_map[model_id], "pool", None)
        if str(pool or "").startswith("cuda"):  # alone on its card
            loaded_cuda = [
                mid for mid, ent in loaded_map.items()
                if getattr(ent, "pool", None) == pool
            ]
            solo_gpu = loaded_cuda == [model_id]
    return pool, solo_gpu


async def _route_via_director(
    request: Request,
    full_path: str,
    model_id: str,
    state: Any,
    timeout: float | httpx.Timeout | None,
    *,
    cancellable_paths: frozenset[str] = frozenset(),
) -> Response:
    """Own one end-to-end telemetry trace around director routing.

    `cancellable_paths` is the CANCEL_ON_DISCONNECT_PATHS set, computed once
    by build_gateway.
    """
    persist = config.get("telemetry.enabled")
    modality = _modality_from_path(full_path)
    trace, trace_token = begin_request_trace(model_id, modality)
    response: Response | None = None
    raised_status: int | None = None
    finished = False
    deferred = False
    vram_tracker = _start_vram_tracking(state, trace.request_id) if persist else None

    def _finish_trace() -> None:
        nonlocal finished
        if finished or not persist:
            return
        finished = True
        peak_vram_gb = _finish_vram_tracking(vram_tracker, trace.request_id)
        is_stream = isinstance(response, StreamingResponse)
        trace.finish_forward(force=is_stream)
        fields = trace.record_fields(
            status=(
                getattr(response, "status_code", None)
                if response is not None else raised_status
            ),
            stream=is_stream,
            peak_vram_gb=peak_vram_gb,
        )
        pool, solo_gpu = _snapshot_trace_pool_and_solo_gpu(
            state, model_id, fields.get("pool"),
        )
        if pool and not fields.get("pool"):
            fields["pool"] = pool
        logger.debug(
            "request=%(request_id)s model=%(model_id)s status=%(status)s cold=%(cold)s "
            "queue=%(queued_ms).1fms load=%(load_ms).1fms total=%(latency_ms).1fms",
            fields,
        )
        # Durable model-profile updates run off the event loop via the
        # telemetry recorder's background flush consumer (R6 / runtime-3),
        # receiving `solo_gpu` as a transient event field.
        try:
            record("request", **fields, solo_gpu=solo_gpu)
        except Exception:  # noqa: BLE001
            logger.warning("telemetry record('request') failed", exc_info=True)

    try:
        response = await _route_via_director_inner(
            request, full_path, model_id, state, timeout,
            trace=trace, cancellable_paths=cancellable_paths,
        )
        if isinstance(response, _OwnedStreamingResponse):
            async def _finish_stream_trace() -> None:
                _finish_trace()

            response.add_cleanup(_finish_stream_trace)
            deferred = True
        return response
    except asyncio.CancelledError:
        raised_status = 499
        raise
    except BaseException:
        raised_status = 500
        raise
    finally:
        if not deferred:
            _finish_trace()
        reset_request_trace(trace_token)


async def _route_via_director_inner(
    request: Request,
    full_path: str,
    model_id: str,
    state: Any,
    timeout: float | httpx.Timeout | None,
    *,
    trace: Any,
    cancellable_paths: frozenset[str] = frozenset(),
) -> Response:
    """Director-driven request routing for lazy load.

    Order of operations:

      1. Re-check permanent servability when the boot snapshot carries an
         unservable stamp OR the model is cold (it may have been pulled or
         edited after boot). If unservable, return 503 without calling the
         director; transient pressure is not stamped and proceeds to the
         director's admission/eviction path.
      2. Resolve the manifest via `muse.core.catalog.get_manifest`. The
         director's load + eviction decisions read `capabilities.memory_gb`
         and `capabilities.device` from this dict. KeyError (model not in
         catalog) -> 404 model_not_found. CatalogError (catalog.json is
         corrupt and no last-known-good cache exists) -> 503
         catalog_unavailable, so a corrupt catalog degrades to a clean
         OpenAI-shaped error instead of an uncaught 500.
         A resident model with no stamp reuses the manifest and revision
         headers cached for the current catalog version (the hot path).
      3. Take a concurrency-gate slot, then the refcount: a resident model
         via `director.try_acquire_loaded` on the loop, else
         `state.director.acquire(model_id, manifest=...)` off the loop,
         coalesced per model, inside the capacity wait. It may block on
         cold load + eviction. An `OperationError` (the director's
         user-facing failure type, e.g. model_too_large_for_device) maps to
         its HTTP status; any other exception becomes 503
         model_load_failed.
      4. On a successful acquire, forward the request to the returned port.
         The release call MUST fire on completion regardless of outcome.
         Buffered responses release before returning. Streaming responses
         release at end-of-iteration (NOT at first-chunk dispatch), with an
         outer response-lifecycle callback covering a downstream send failure
         before the relay generator is first advanced.
    """
    # Explicit model ids obey the same catalog activation flag as default
    # resolution.  Historically only optional-model routing called
    # is_enabled(), so a disabled model could still cold-load by name.
    try:
        catalog_entry = _read_catalog().get(model_id)
    except CatalogError as exc:
        return gateway_error(
            503,
            "catalog_unavailable",
            f"model catalog is unavailable: {exc}",
        )
    if (
        isinstance(catalog_entry, dict)
        and not bool(catalog_entry.get("enabled", True))
    ):
        return gateway_error(
            409,
            "model_disabled",
            f"model {model_id!r} is disabled; enable it before requesting it",
        )

    # Ensure the request body has been consumed and cached on Starlette Request
    # instances before `unless_disconnected` starts reading `request.receive()`.
    # `proxy()` already reads the body; direct callers (such as light routes
    # or unit tests) may not have yet.
    if isinstance(request, Request) and not hasattr(request, "_body"):
        try:
            await request.body()
        except StarletteClientDisconnect:
            return gateway_error(499, "client_disconnected", "the client disconnected")

    # 1. Permanent-servability short-circuit (BEFORE acquire). The boot-time
    # validate_catalog_at_boot snapshot can go stale: a `muse models probe`
    # (or weights landing on disk) that arrives after boot makes a
    # previously-unsizable model sizable, while manifest, placement, or
    # budget changes can alter its permanent fit. When a stamp exists,
    # re-derive the full verdict for THIS one model against the LIVE catalog
    # and current capacity ceiling, so those changes take effect without a
    # supervisor restart. revalidate_servability clears the stamp (returns
    # None) only when the model is sizable AND fits; a genuine "exceeds
    # device capacity" stamp is RETAINED, so an impossible-to-fit model 503s
    # here and never reaches the director's eviction loop (which would
    # otherwise evict the whole idle working set before 503'ing). Reading +
    # mutating the dict happens under state.lock inside revalidate_servability.
    # A cold model with no stamp is checked too: it may have been pulled or
    # grown after boot and could otherwise wipe the idle working set before
    # the director discovered that it exceeds physical capacity.
    with state.lock:
        unservable_reason = state.unservable_reasons.get(model_id)
    needs_servability_check = (
        unservable_reason is not None
        or _cold_model_needs_servability_check(state.director, model_id)
    )

    gate = state.concurrency_gate
    batch_step = request.scope.get(BATCH_STEP_SCOPE_KEY) is True
    queue_budget = config.get("server.queue_timeout_seconds") or 0.0
    limits = not batch_step

    slot_taken = False
    slot_released = False
    director_acquired = False
    released = False

    def _release_slot() -> None:
        # Exactly-once slot release, shared by pre-forward cancellation/error
        # branches and `_release` (the forward leg). release_slot is itself
        # threadsafe (schedules on the gate's captured loop when off-loop) and
        # over-release-safe, so the flag is belt-and-suspenders. Release only
        # when acquire_slot actually took a slot (#332): re-deriving the cap
        # here would desync if server.default_max_concurrency changed live.
        nonlocal slot_released
        if slot_released or not slot_taken:
            return
        slot_released = True
        gate.release_slot(model_id)

    def _release() -> None:
        # Each step is guarded separately so a raising director.release can
        # never strand the gate slot (or vice versa).
        nonlocal released
        if released:
            return
        released = True
        if director_acquired:
            try:
                state.director.release(model_id)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "director.release(%r) raised", model_id, exc_info=True,
                )
        try:
            _release_slot()
        except Exception:  # noqa: BLE001
            logger.warning("gate release failed", exc_info=True)

    async def _prepare_and_acquire() -> (
        Response | tuple[int, dict, list[tuple[bytes, bytes]], int | None, float | None]
    ):
        nonlocal slot_taken, director_acquired
        # Hot fast path (a resident model with no stamp): the manifest the
        # director would size from and the revision headers are cached per
        # model catalog row, so a hot request does no thread hops for them
        # even when another model's peak writeback rewrites catalog.json,
        # and the refcount is taken on the loop by try_acquire_loaded below.
        # Loose test doubles (no real `loaded` dict) always take the full path.
        hot = (
            not needs_servability_check
            and isinstance(getattr(state.director, "loaded", None), dict)
        )
        hot_key = None
        prepared = None
        if hot:
            hot_key = (
                _catalog_row_key(catalog_entry), id(state), id(state.director),
                state.device,
                tuple(sorted(_director_capacity_knobs(state.director).items())),
            )
            cached = _hot_preparations.get(model_id)
            if cached is not None and cached[0] == hot_key:
                prepared = cached[1]
        if prepared is not None:
            manifest, rev_headers = prepared
        else:
            # Native placement can require a bounded interpreter query. Keep
            # both validation and backfill off-loop, with one task per
            # model/configuration so concurrent HTTP waiters do not occupy one
            # executor thread each.
            local_unservable = None
            try:
                local_unservable, manifest = await _prepare_director_manifest(
                    state, model_id, catalog_entry,
                    check_servability=needs_servability_check,
                )
            except KeyError:
                return gateway_error(
                    404, "model_not_found",
                    f"model {model_id!r} is not in the catalog",
                )
            except CatalogError as exc:
                logger.error(
                    "manifest preparation for %r failed: catalog is unavailable: %s",
                    model_id, exc,
                )
                return gateway_error(
                    503,
                    "catalog_unavailable",
                    f"model catalog is unavailable: {exc}",
                )
            except RuntimeError as exc:
                local_unservable = str(exc)
            if local_unservable is not None:
                return gateway_error(
                    503,
                    "model_unservable",
                    f"model {model_id!r} cannot be served: {local_unservable}",
                )

            # Resolve the revision BEFORE taking a gate slot or director
            # refcount: a cancel during this await must not leak either.
            rev_headers = revision_headers(
                await asyncio.to_thread(lookup_revision, model_id)
            )
            if hot and hot_key is not None and hot_key[0] is not None:
                _hot_preparations[model_id] = (hot_key, (manifest, rev_headers))

        # Reject route/model modality mismatches BEFORE taking a gate slot or
        # acquiring/cold-loading a worker (which would otherwise evict warm GPU
        # models just for the worker to return 404).
        route_modality, _ = _match_modality_route(request.method, "/" + full_path)
        model_modality = manifest.get("modality") if isinstance(manifest, dict) else None
        if (
            route_modality
            and isinstance(model_modality, str)
            and model_modality
            and model_modality != route_modality
        ):
            return gateway_error(
                400,
                "modality_mismatch",
                _modality_mismatch_message(
                    model_id, model_modality, route_modality,
                    request.method, "/" + full_path,
                ),
            )

        # 3. Queueing (spec 2026-07-08). ONE deadline covers the concurrency-gate
        # wait + the capacity wait + all retries. queue_timeout_seconds == 0
        # degrades to today's no-wait behavior: an occupied slot / capacity 503
        # surfaces immediately. Per the spec, queued_ms measures ONLY time parked
        # in gate/capacity/coalescing waits -- NOT the successful director.acquire
        # cold-load span that follows. Each wait attributes its elapsed ms in a
        # finally block so timeouts and cancellations record real queue time too.
        #
        # A /v1/submit batch step (BATCH_STEP_SCOPE_KEY, set in the ASGI scope by
        # the in-process dispatcher only) is admitted, bounded work: it waits
        # without a deadline, is never refused by the flood guard, and uses a cap
        # of 1 on a model that declares none, so a batch's steps wait here in
        # view of the queue rather than inside the worker's inference lock.
        queue_t0 = time.monotonic()
        deadline = None if batch_step else queue_t0 + max(0.0, float(queue_budget))
        cap = _effective_max_concurrency(manifest)
        if batch_step and not cap:
            cap = 1

        # 3a. Concurrency gate: take one per-model slot (no-op when cap is
        # None/<=0). QueueFull when the per-model queue is already at
        # server.max_queue_depth; QueueTimeout when no slot frees within budget.
        # gate_wait_seconds is measured tightly around this one await so it
        # never picks up any of the cold-load time that follows (see the
        # capacity-wait measurement below for the matching discipline).
        gate_wait_t0 = time.monotonic()
        try:
            slot_taken = await gate.acquire_slot(
                model_id, cap, deadline=deadline,
                max_queue_depth=_effective_max_queue_depth(manifest), limits=limits,
            )
        except QueueTimeout:
            # Report the ACTUAL elapsed wait, not the configured budget: an
            # early fast-fail would otherwise claim "waited 300s".
            return _queue_timeout_error(
                model_id, time.monotonic() - queue_t0, gate.depth(model_id),
                "a slot on", max_concurrency=cap,
            )
        except QueueFull as exc:
            return _queue_full_error(
                exc, f"queue for model {model_id!r} is full (depth {exc.depth})",
            )
        finally:
            if trace is not None:
                trace.add_queued_ms((time.monotonic() - gate_wait_t0) * 1000.0)

        # 3b. Acquire, OFF the event loop and COALESCED per model, wrapped in a
        # bounded capacity wait. director.acquire may block for tens of seconds on
        # a cold load; running it synchronously would freeze the single gateway
        # event loop. _acquire_coalesced elects ONE loader per cold model
        # (#319). _acquire_with_capacity_wait parks on a retryable capacity 503
        # until a release/eviction fires capacity_notifier or the deadline lapses.
        fast_port = state.director.try_acquire_loaded(model_id) if hot else None
        raw_mem = (
            (manifest.get("capabilities") or {}).get("memory_gb")
            if isinstance(manifest, dict) else None
        )
        required_gb = (
            float(raw_mem)
            if isinstance(raw_mem, (int, float)) and not isinstance(raw_mem, bool)
            else None
        )
        priority = _parse_priority_header(request.headers.get("x-muse-priority"))
        try:
            if fast_port is not None:
                worker_port = fast_port
            else:
                worker_port, _ = await _acquire_with_capacity_wait(
                    lambda: _acquire_coalesced(state, model_id, manifest, limits=limits),
                    state.capacity_notifier, deadline=deadline, model_id=model_id,
                    waiter=lambda: gate.capacity_waiter(
                        model_id, _effective_max_queue_depth(manifest), limits=limits),
                    required_gb=required_gb,
                    priority=priority,
                )
        except QueueFull as exc:
            _release_slot()
            return _queue_full_error(exc, str(exc))
        except QueueTimeout as exc:
            _release_slot()
            return _queue_timeout_error(
                model_id, time.monotonic() - queue_t0, gate.depth(model_id),
                "capacity for", cause=exc.cause,
            )
        except OperationError as exc:
            _release_slot()
            return operation_error_response(exc)
        except Exception:  # noqa: BLE001
            # A non-OperationError out of director.acquire (e.g. a pynvml
            # hiccup inside _decide) must not surface as a raw 500 to the
            # request that happened to elect the LOADER role, while same-model
            # WAITERS on the identical failure get a mapped 503 via
            # _acquire_coalesced's mapless-failure branch. Release the slot,
            # log the real exception, and return the SAME status + code waiters
            # see so loader and waiters degrade identically.
            _release_slot()
            logger.error(
                "director.acquire(%r) raised an unexpected error",
                model_id, exc_info=True,
            )
            return gateway_error(
                503, "model_load_failed",
                f"load of {model_id!r} failed",
            )
        except BaseException:
            # Includes cancellation: the off-loop callback releases any refcount
            # acquired after this coroutine is cancelled, and
            # ShutdownCancellationMiddleware turns a shutdown-driven cancel into
            # a clean 503.
            _release_slot()
            raise

        director_acquired = True
        return worker_port, manifest, rev_headers, cap, deadline

    # Cancel abandoned requests on client disconnect during pre-forward stages
    # ONLY (prepare, concurrency gate, capacity wait, cold-load). Once this
    # await finishes, its disconnect watcher is already cancelled before
    # `_forward` begins, so `_forward` never nests a second watcher and
    # non-cancellable GPU workers keep their refcount until completion.
    try:
        outcome = await unless_disconnected(request, _prepare_and_acquire())
    except ClientDisconnected:
        _release()
        return gateway_error(499, "client_disconnected", "the client disconnected")
    except BaseException:
        _release()
        raise

    if isinstance(outcome, Response):
        _release()
        return outcome

    worker_port, manifest, rev_headers, cap, deadline = outcome

    # 4. Forward. `_release` returns the director refcount and the gate slot;
    # `_forward` runs it exactly once from its cleanup: before a buffered
    # response returns, when a streamed response ends, or on any failure
    # (cancellation included) before a response exists.

    target_url = f"http://127.0.0.1:{worker_port}/{full_path}"
    cancel_on_disconnect = bool(cancellable_paths) and (
        app_route_path(request).rstrip("/") in cancellable_paths
    )
    if trace is not None:
        # Capture the actual pool while this request still holds its model.
        with getattr(state.director, "lock", contextlib.nullcontext()):
            entry = getattr(state.director, "loaded", {}).get(model_id)
            trace.pool = getattr(entry, "pool", None)
        trace.mark_forward_start()
    try:
        response = await _forward(
            request, target_url, timeout,
            release=_release,
            worker_access=_access_for_port(state, worker_port),
            extra_headers=rev_headers,
            cancel_on_disconnect=cancel_on_disconnect,
        )
    except ClientDisconnected:
        # Nobody receives this response; it is recorded as a 499 below.
        response = gateway_error(499, "client_disconnected", "the client disconnected")
    except httpx.TimeoutException:
        return gateway_error(
            504, "worker_timeout",
            f"worker for model {model_id!r} timed out",
        )
    except httpx.TransportError:
        return gateway_error(
            502, "worker_unavailable",
            f"worker for model {model_id!r} is unavailable",
        )
    if trace is not None and not isinstance(response, StreamingResponse):
        trace.finish_forward()

    # OOM recovery: if a worker returned a buffered `503 cuda_oom` (after
    # flushing its own CUDA cache), try evicting one idle sibling CUDA model
    # and replaying the request once. Only buffered responses reach here (SSE
    # streams cannot be replayed safely).
    if _is_cuda_oom_response(response) and hasattr(state.director, "evict_one_idle_sibling"):
        evicted = await asyncio.to_thread(
            state.director.evict_one_idle_sibling, model_id, pool="cuda",
        )
        if evicted is not None:
            logger.info(
                "retrying %s after evicting idle sibling %r following cuda_oom",
                model_id, evicted,
            )
            retry_slot_taken = False
            try:
                retry_slot_taken = await gate.acquire_slot(
                    model_id, cap, deadline=deadline,
                    max_queue_depth=_effective_max_queue_depth(manifest), limits=limits,
                )
            except (QueueTimeout, QueueFull):
                return response
            try:
                retry_port = await _acquire_off_loop(state, model_id, manifest)
            except asyncio.CancelledError:
                if retry_slot_taken:
                    gate.release_slot(model_id)
                raise
            except Exception:  # noqa: BLE001
                if retry_slot_taken:
                    gate.release_slot(model_id)
                return response
            retry_released = False

            def _release_retry() -> None:
                nonlocal retry_released
                if retry_released:
                    return
                retry_released = True
                try:
                    state.director.release(model_id)
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "director.release(%r) raised on OOM retry",
                        model_id, exc_info=True,
                    )
                if retry_slot_taken:
                    try:
                        gate.release_slot(model_id)
                    except Exception:  # noqa: BLE001
                        logger.warning("gate release failed on OOM retry", exc_info=True)

            retry_url = f"http://127.0.0.1:{retry_port}/{full_path}"
            try:
                response = await _forward(
                    request, retry_url, timeout,
                    release=_release_retry,
                    worker_access=_access_for_port(state, retry_port),
                    extra_headers=rev_headers,
                    cancel_on_disconnect=cancel_on_disconnect,
                )
            except ClientDisconnected:
                response = gateway_error(499, "client_disconnected", "the client disconnected")
            except httpx.TimeoutException:
                return gateway_error(
                    504, "worker_timeout",
                    f"worker for model {model_id!r} timed out",
                )
            except httpx.TransportError:
                return gateway_error(
                    502, "worker_unavailable",
                    f"worker for model {model_id!r} is unavailable",
                )
            if trace is not None and not isinstance(response, StreamingResponse):
                trace.finish_forward()
    _attach_metering_headers(
        response,
        model_id=model_id,
        modality=(
            str(manifest.get("modality") or "")
            if isinstance(manifest, dict) and manifest.get("modality")
            else _modality_from_path(full_path)
        ),
        trace=trace,
    )
    return response


def _attach_metering_headers(
    response: Response,
    *,
    model_id: str,
    modality: str,
    trace: Any,
) -> None:
    """Attach lightweight modality-agnostic metering headers for external gateways.

    Lets a separate billing/API-key gateway meter cost by ``(modality, model,
    forward_ms)`` without parsing individual modality payloads or charging users
    for cold-load wait.
    """
    is_stream = isinstance(response, StreamingResponse)
    response.headers["X-Muse-Model"] = model_id
    response.headers["X-Muse-Modality"] = modality
    if trace is not None:
        snap = trace.snapshot()
        response.headers["X-Muse-Request-Id"] = str(snap["request_id"])
        response.headers["X-Muse-Cold"] = "true" if snap["cold"] else "false"
        response.headers["X-Muse-Load-Ms"] = f"{float(snap['load_ms']):.1f}"
        if is_stream:
            response.headers["X-Muse-Stream"] = "true"
        else:
            response.headers["X-Muse-Forward-Ms"] = f"{float(snap['forward_ms']):.1f}"


def _is_cuda_oom_response(response: Response) -> bool:
    """Return True if ``response`` is a buffered 503 with error.code == 'cuda_oom'."""
    if isinstance(response, StreamingResponse) or response.status_code != 503:
        return False
    raw = getattr(response, "body", None)
    if not raw:
        return False
    try:
        payload = json.loads(raw)
    except Exception:  # noqa: BLE001
        return False
    err = payload.get("error") if isinstance(payload, dict) else None
    return isinstance(err, dict) and err.get("code") == "cuda_oom"


@functools.lru_cache(maxsize=256)
def _compile_route_pattern(template: str) -> re.Pattern[str]:
    regex = "^" + re.sub(r"\\\{[^/]+\\\}", r"[^/]+", re.escape(template)) + "$"
    return re.compile(regex)


def _match_modality_route(method: str, route_path: str) -> tuple[str | None, set[str]]:
    """Match ``(method, route_path)`` against discovered modality routes.

    Returns ``(modality_tag, allowed_methods)``:
      - ``(tag, {methods})`` when both path and method match a declared route.
      - ``(None, {methods})`` when the path matches but the method does not (405).
      - ``(None, set())`` when no discovered modality declares the path (404).
    """
    m_upper = method.upper()
    disc = modality_discovery()
    matched_tag: str | None = None
    allowed: set[str] = set()
    for tag, meta in disc.items():
        if not isinstance(meta, dict):
            continue
        for route in meta.get("routes") or ():
            if not isinstance(route, dict):
                continue
            r_path = route.get("path")
            r_method = str(route.get("method") or "").upper()
            if not isinstance(r_path, str) or not r_method:
                continue
            hit = (
                route_path == r_path
                if "{" not in r_path
                else _compile_route_pattern(r_path).match(route_path) is not None
            )
            if hit:
                allowed.add(r_method)
                if r_method == m_upper and matched_tag is None:
                    matched_tag = tag
    return matched_tag, allowed


def _unknown_route_message(method: str, route_path: str) -> str:
    """Build an agent-friendly 404 message with closest-route suggestions."""
    disc = modality_discovery()
    candidates: list[str] = []
    seen: set[str] = set()
    for meta in disc.values():
        if not isinstance(meta, dict):
            continue
        for route in meta.get("routes") or ():
            r_path = route.get("path") if isinstance(route, dict) else None
            if isinstance(r_path, str) and r_path not in seen:
                seen.add(r_path)
                candidates.append(r_path)
    close = difflib.get_close_matches(route_path, candidates, n=3, cutoff=0.55)
    if close:
        suggestion = ", ".join(close)
        return (
            f"Unknown route '{method.upper()} {route_path}'. "
            f"Did you mean {suggestion}? "
            f"See /llms.txt or /v1/capabilities for available routes."
        )
    return (
        f"Unknown route '{method.upper()} {route_path}'. "
        f"See /llms.txt or /v1/capabilities for available routes."
    )


def _modality_mismatch_message(
    model_id: str,
    model_modality: str,
    route_modality: str,
    method: str,
    route_path: str,
) -> str:
    """Build an agent-friendly 400 error naming the model's real routes."""
    meta = modality_discovery().get(model_modality) or {}
    routes = [
        f"{str(r.get('method', '')).upper()} {r.get('path', '')}"
        for r in (meta.get("routes") or ())
        if isinstance(r, dict) and r.get("path")
    ]
    route_hint = f" (use: {', '.join(routes[:4])})" if routes else ""
    return (
        f"Model {model_id!r} has modality {model_modality!r}{route_hint}, "
        f"not {route_modality!r} (required by {method.upper()} {route_path})."
    )


def _modality_from_path(full_path: str) -> str:
    """Derive a modality label from the request path, structurally.

    `full_path` has no leading slash (e.g. "v1/chat/completions",
    "v1/images/generations", "v1/embeddings"). Strips a leading "v1/" if
    present, then keeps the first two remaining segments (or the one
    segment if that's all there is) as the label, e.g. "chat/completions",
    "images/generations", "embeddings". Deliberately NOT a hardcoded
    per-route lookup table: new routes get a sensible label for free.
    """
    path = full_path.split("?", 1)[0].strip("/")
    parts = path.split("/") if path else []
    if parts and parts[0] == "v1":
        parts = parts[1:]
    return "/".join(parts[:2]) if parts else "unknown"


@functools.lru_cache(maxsize=None)
def _load_strict_parser(target: str) -> Callable[[bytes], Any]:
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


def _strict_model(target: str, body: bytes) -> tuple[Response | None, Any]:
    """(error response, None) or (None, model id) from a strict parser."""
    try:
        parser = _load_strict_parser(target)
    except Exception:  # noqa: BLE001
        logger.error("strict request parser %s is unavailable", target, exc_info=True)
        return gateway_error(
            500, "internal_error", "request parser unavailable; see server logs",
        ), None
    try:
        parsed = parser(body)
    except Exception as exc:  # noqa: BLE001
        status, code, message = (
            getattr(exc, "status", None), getattr(exc, "code", None),
            getattr(exc, "message", None),
        )
        if isinstance(status, int) and 400 <= status < 500 and isinstance(code, str) \
                and isinstance(message, str):
            return gateway_error(status, code, message), None
        logger.error("strict request parser %s failed", target, exc_info=True)
        return gateway_error(
            500, "internal_error", "request parsing failed; see server logs",
        ), None
    return None, getattr(parsed, "model", None)


def _modality_ceiling(manifest: dict) -> dict[str, int]:
    """The modality's CONCURRENCY_CEILING (empty when it declares none)."""
    return concurrency_ceilings().get((manifest or {}).get("modality"), {})


def _effective_max_concurrency(manifest: dict) -> int | None:
    """Per-model concurrency cap: capabilities.max_concurrency, else the
    config default, else None (unlimited). Lenient: junk values -> next tier.

    Resolution (spec 2026-07-08):
      1. manifest capabilities.max_concurrency (model author's declared cap)
      2. server.default_max_concurrency (env MUSE_DEFAULT_MAX_CONCURRENCY)
      3. None -> unlimited (the gate no-ops, today's behavior)
    A non-positive or non-int value at any tier falls through to the next.

    The result is then clamped to the modality's CONCURRENCY_CEILING, a
    hard bound no manifest, catalog edit or global setting can raise.
    """
    ceiling = _modality_ceiling(manifest).get("max_concurrency")
    cap = _configured_max_concurrency(manifest)
    if ceiling is None:
        return cap
    return ceiling if cap is None else min(cap, ceiling)


def _effective_max_queue_depth(manifest: dict) -> int | None:
    """The modality's queue-depth ceiling, if any (the gate combines it
    with server.max_queue_depth, taking the smaller positive value)."""
    return _modality_ceiling(manifest).get("max_queue_depth")


def _configured_max_concurrency(manifest: dict) -> int | None:
    caps = (manifest or {}).get("capabilities") or {}
    declared = caps.get("max_concurrency")
    if declared is not None:
        try:
            n = int(declared)
            if n > 0:
                return n
        except (TypeError, ValueError):
            pass
    # The registry guarantees an int >= 0; 0 means unlimited.
    return config.get("server.default_max_concurrency") or None


def _queue_full_error(exc: QueueFull, message: str) -> Response:
    """``queue_full`` with the depth that was refused and the limit it hit."""
    return gateway_error(
        503, "queue_full", message, queue_depth=exc.depth, queue_limit=exc.limit,
    )


def _queue_timeout_error(
    model_id: str, waited: float, depth: int, what: str, *,
    cause: Exception | None = None, max_concurrency: int | None = None,
) -> Response:
    """``queue_timeout`` with how long the request waited, the queue it was
    in and, after a capacity wait, the last refusal it parked on (its code as
    ``blocked_by`` plus its facts and measured retry time, if any)."""
    message = f"waited {waited:.0f}s for {what} model {model_id!r} (queue depth {depth})"
    facts: dict[str, Any] = {}
    retry_after = None
    if isinstance(cause, OperationError):
        message += f"; last refusal {cause.code}: {cause.message}"
        facts = {**cause.details, "blocked_by": cause.code}
        if cause.retry_at is not None and cause.retry_at > time.monotonic():
            retry_after = cause.retry_at - time.monotonic()
    return gateway_error(
        503, "queue_timeout", message, retry_after=retry_after,
        waited_seconds=round(waited, 1), queue_depth=depth,
        queue_timeout_seconds=config.get("server.queue_timeout_seconds"),
        max_concurrency=max_concurrency, **facts,
    )


def _parse_priority_header(raw: str | None) -> int:
    if not raw:
        return 0
    try:
        val = int(raw.strip())
    except ValueError:
        return 0
    return max(-10, min(10, val))


async def _acquire_with_capacity_wait(
    acquire_once,
    notifier,
    *,
    deadline: float | None,
    model_id: str,
    waiter=contextlib.nullcontext,
    required_gb: float | None = None,
    priority: int = 0,
) -> tuple[int, float]:
    """Retry one acquire attempt around capacity waits (spec 2026-07-08).

    `acquire_once` is a zero-arg async callable (the coalesced acquire).
    Each attempt arms a waiter `(model_id, required_gb, priority)` with the
    CapacityNotifier BEFORE trying, so no wakeup is missed; wakeups prefer
    resident and zero-eviction co-resident models (with aging for competing
    evictors). `deadline` None (a batch step) waits without a limit.
    """
    waited_seconds = 0.0
    while True:
        handle = notifier.arm_waiter(
            model_id, required_gb=required_gb, priority=priority)
        try:
            port = await acquire_once()
            return port, waited_seconds
        except OperationError as exc:
            if not getattr(exc, "retryable", False):
                raise
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise  # zero-budget: surface today's immediate 503
            wait_t0 = time.monotonic()
            try:
                with waiter():
                    await handle.wait(timeout=remaining)
            except asyncio.TimeoutError:
                raise QueueTimeout(model_id, cause=exc) from None
            finally:
                elapsed = time.monotonic() - wait_t0
                waited_seconds += elapsed
                note_queued_ms(elapsed * 1000.0)
        finally:
            handle.close()


async def _acquire_off_loop(state, model_id, manifest, *, on_settle=None) -> int:
    """Run director.acquire OFF the event loop, cancellation-safe.

    Shared by the coalescing loader and by each waiter's own re-acquire.
    Returns the worker port; propagates OperationError on a director failure.
    `on_settle`, if given, is attached as a done-callback to the acquire
    future so the loader can settle its coalescing gate ALWAYS -- even if the
    loader coroutine is cancelled, shield keeps the acquire (and thus the
    callback) alive, so waiters never hang.
    """
    director = state.director
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    call = functools.partial(ctx.run, director.acquire, model_id, manifest=manifest)
    executor = getattr(state, "load_executor", None)
    acquire_future = asyncio.ensure_future(loop.run_in_executor(executor, call))
    if on_settle is not None:
        acquire_future.add_done_callback(on_settle)
    try:
        return await asyncio.shield(acquire_future)
    except asyncio.CancelledError:
        # Cancelled (client disconnect / timeout) while the load ran in its
        # detached thread. shield kept it running; if it SUCCEEDS it bumped
        # refcount, so release once it settles or the model is pinned forever.
        def _release_if_acquired(fut: "asyncio.Future") -> None:
            if not fut.cancelled() and fut.exception() is None:
                try:
                    director.release(model_id)
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "release after cancelled acquire failed for %r",
                        model_id, exc_info=True,
                    )
        acquire_future.add_done_callback(_release_if_acquired)
        raise


async def _acquire_coalesced(state, model_id, manifest, *, limits: bool = True) -> int:
    """Coalesce concurrent cold acquires of the SAME model (#319).

    The loader election is await-free (a dict get + set on the one event-loop
    thread), so a plain dict needs no lock and there is no two-loader TOCTOU.
    At most ONE thread parks per model-load; same-model waiters park on the
    loop (await a shared Future), not in the ThreadPoolExecutor.
    """
    gates = state.cold_load_gates
    gate = gates.get(model_id)
    if gate is None:
        # LOADER: create + store the gate BEFORE any await (atomic election),
        # then run the one off-loop load. _settle owns the gate lifecycle.
        loop = asyncio.get_running_loop()
        gate = loop.create_future()
        gates[model_id] = gate

        def _settle(acq_fut: "asyncio.Future") -> None:
            # Runs on the loop thread when the load settles. Compare-and-remove
            # (only this Future's owner deletes its entry, so a re-elected
            # loader's gate is never clobbered). The loader's exception (None
            # on success) is the gate's RESULT, never set_exception, so zero
            # waiters means no "exception never retrieved" noise. A cancelled
            # load counts as an unmapped failure.
            if gates.get(model_id) is gate:
                del gates[model_id]
            if gate.done():
                return
            if acq_fut.cancelled():
                gate.set_result(asyncio.CancelledError())
            else:
                gate.set_result(acq_fut.exception())

        return await _acquire_off_loop(state, model_id, manifest, on_settle=_settle)

    # WAITER: await the shared gate WITHOUT a thread. shield so cancelling THIS
    # waiter cannot cancel the shared gate and poison the whole group.
    wait_t0 = time.monotonic()
    try:
        with state.concurrency_gate.capacity_waiter(
                model_id, _effective_max_queue_depth(manifest), limits=limits):
            await asyncio.shield(gate)
    finally:
        note_queued_ms((time.monotonic() - wait_t0) * 1000.0)
    failure = gate.result()
    if failure is not None:
        # Propagate the loader's failure; do NOT re-acquire. A retry herd would
        # re-park N-1 threads -- the exact #319 pathology. A mapped failure is
        # rebuilt per waiter (concurrent waiters never share one exception
        # object) with the loader's status, code, message and `retryable`, so
        # a transient capacity 503 still capacity-waits instead of failing
        # fast. A rare UNMAPPED one (director.acquire raised a
        # non-OperationError, e.g. a pynvml hiccup in _decide) becomes a
        # generic 503 so waiters still fail-fast without re-dispatching a
        # thundering herd of cold acquires.
        if isinstance(failure, OperationError):
            raise OperationError(
                failure.code, failure.message,
                status=failure.status, retryable=failure.retryable,
                details=failure.details, retry_at=failure.retry_at,
            )
        raise OperationError(
            "model_load_failed",
            f"load of {model_id!r} failed",
            status=503,
        )
    # Success: take our OWN refcount via a full acquire. This re-decides
    # hot-or-cold -- the model may have been evicted between the loader's
    # commit and now; the director's own singleton collapse handles a genuine
    # reload. The hot case is a sub-ms refcount bump.
    return await _acquire_off_loop(state, model_id, manifest)


async def _forward(
    request: Request,
    target_url: str,
    timeout: float | httpx.Timeout | None,
    *,
    release: "Callable[[], None]",
    worker_access: str | None = None,
    cancel_on_disconnect: bool = False,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> Response:
    """Forward a request to target_url and relay the worker's response.

    SSE responses relay immediately. Other bodies are prefetched up to a fixed
    memory ceiling: small bodies return as a buffered Response, larger ones
    continue through a StreamingResponse after the bounded prefix. The httpx
    client and stream stay open for the life of a streamed response, so
    chunks dispatch as the worker produces them.

    `release` (the director refcount + concurrency-gate slot, from
    `_route_via_director`) runs exactly once, from one idempotent cleanup that also exits the
    upstream stream and closes the client, in that order. Release goes first
    and is synchronous, so neither a failing close step nor a second
    cancellation landing during an await can skip it, and its own exception
    is logged rather than propagated. Cleanup runs:

      - before a buffered response is returned;
      - when a streamed response ends: full iteration, iteration failure,
        early iterator close, or a downstream send failure before the first
        chunk (the outer `_OwnedStreamingResponse` lifecycle). Releasing at
        stream close, not first chunk, keeps the model non-evictable until
        the response is actually finished;
      - on any failure (BaseException, so cancellation included) while
        reading the request body, opening the worker stream, or prefetching
        the response, after which the original exception is re-raised.
        Connect/timeout errors therefore reach the caller unchanged, before
        any response has started.

    `cancel_on_disconnect` (paths a modality lists in
    CANCEL_ON_DISCONNECT_PATHS): if the client disconnects while the worker
    is still producing its response headers, close the worker connection,
    release, and raise ClientDisconnected.
    """
    client: httpx.AsyncClient | None = None
    stream_ctx: Any = None
    stream_entered = False
    cleaned_up = False

    async def cleanup() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        try:
            release()
        except Exception:  # noqa: BLE001
            logger.warning(
                "release callback raised during forward cleanup",
                exc_info=True,
            )
        if stream_entered:
            try:
                await stream_ctx.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "stream_ctx.__aexit__ raised during forward cleanup",
                    exc_info=True,
                )
        if client is not None:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                logger.warning(
                    "AsyncClient.aclose() raised during forward cleanup",
                    exc_info=True,
                )

    try:
        # The body read comes after the caller took its refcount. The
        # gateway proxy has normally cached it already; if not, the read can
        # fail on a client disconnect, so it sits inside the cleanup guard.
        body = await request.body()
        client = _worker_client(timeout)
        headers = _proxy_headers(
            request.headers,
            exclude=frozenset({"host", "content-length", "authorization", "cookie"}),
        )
        if worker_access:
            headers.append((ACCESS_HEADER.lower().encode(), worker_access.encode()))
        stream_ctx = client.stream(
            method=request.method,
            url=target_url,
            headers=headers,
            content=body,
            params=dict(request.query_params),
        )
        opening = stream_ctx.__aenter__()
        response = await (
            unless_disconnected(request, opening) if cancel_on_disconnect else opening
        )
        stream_entered = True

        content_type = str(response.headers.get("content-type", "") or "")
        resp_headers = _proxy_headers(
            response.headers,
            exclude=frozenset({"content-length"}),
        )
        if extra_headers:
            # Gateway-owned values replace same-named worker headers.
            own = {k.lower() for k, _v in extra_headers}
            resp_headers = [
                (k, v) for k, v in resp_headers if k.lower() not in own
            ] + list(extra_headers)
        if "text/event-stream" in content_type.lower():
            content, prefix, iterator = None, [], response.aiter_raw()
        else:
            content, prefix, iterator = await _prefetch_worker_response(response)

        if content is not None:
            await cleanup()
            return _install_response_headers(
                Response(content=content, status_code=response.status_code),
                resp_headers,
            )

        async def relay():
            try:
                for chunk in prefix:
                    yield chunk
                async for chunk in iterator:
                    yield chunk
            finally:
                await cleanup()

        return _install_response_headers(
            _OwnedStreamingResponse(
                relay(),
                cleanup=cleanup,
                status_code=response.status_code,
                media_type=content_type,
            ),
            resp_headers,
        )
    except BaseException:
        await cleanup()
        raise
