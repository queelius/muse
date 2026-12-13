"""Dashboard router: telemetry JSON endpoints + SSE log stream + HTML shell.

Wire surface:
  GET /dashboard                         -- HTMLResponse, UN-GATED shell.
  GET /status                            -- gated JSON snapshot.
  GET /snapshot.sqlite                   -- gated recent SQLite export.
  GET /v1/telemetry/series               -- gated JSON time series.
  GET /v1/telemetry/report               -- gated cold/hot request summary.
  GET /v1/telemetry/traces               -- gated recent request traces.
  GET /v1/telemetry/logs                 -- bounded JSON worker log snapshot.
  POST /v1/telemetry/logs-ticket         -- gated (header) ticket mint.
  GET /v1/telemetry/logs/{model_id}      -- gated (ticket OR header) SSE log tail.

`/dashboard` is intentionally un-gated: it is a static shell that prompts
the browser for a token and stores it in sessionStorage before hitting
any of the gated data endpoints. Gating those endpoints (not the shell)
means the page always loads, even with no token configured yet, so the
operator can see the prompt instead of a blank 503.

The page reads bounded log snapshots. Streaming clients can authenticate
with a bearer header or a short-lived ticket from POST /v1/telemetry/logs-ticket.

`state` is a duck-typed namespace (see muse.cli_impl.supervisor's
SupervisorState in production, or a SimpleNamespace in tests) exposing:
  state.telemetry_store  -- a TelemetryStore
  state.log_hub          -- a LogHub
  state.director.loaded  -- dict[str, LoadEntry-like] (refcount summed
                            into the status response's active request count,
                            which excludes requests waiting on a cold
                            load or a capacity wait)
  state.director.in_flight_loads -- cold loads in progress
  state.concurrency_gate (optional) -- a ConcurrencyGate (queue depths)
  state.node_url / state.node_id (optional) -- a stable node identifier
"""
from __future__ import annotations

import asyncio
import contextlib
import math
import queue
import time

from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from muse.admin.auth import _err
from muse.core import config
from muse.observability.dashboard_auth import check_dashboard_token, require_dashboard_auth
from muse.observability.dashboard_html import DASHBOARD_HTML
from muse.observability.events import decode_evicted_models
from muse.observability.log_tickets import LogTicketStore
from muse.observability.snapshot import MEDIA, SnapshotCache, export
from muse.observability.status import Inventory, capture

# Roughly 60 buckets across any requested window.
_TARGET_BUCKET_COUNT = 60
_SSE_POLL_INTERVAL_SECONDS = 0.25


async def _stream_model_logs(hub, model_id: str, request: Request):
    """Yield past + live log lines for one model as SSE-shaped dicts.

    `hub.subscribe_with_snapshot` subscribes and snapshots the buffered
    history under one lock, so no line falls between the history and the
    live queue (nor appears in both). The history is drained first, then
    the queue is polled for new lines until the client disconnects.
    Polling (rather than a blocking `queue.Queue.get`) keeps this on the
    event loop with no extra thread; the `asyncio.sleep` between drains
    is the only per-iteration cost. `hub.unsubscribe` runs in a `finally`
    so a disconnect, a cancellation, or an exception in the loop body all
    still release the subscription -- no subscriber leak.

    Extracted to module scope (rather than nested in the route) so it is
    directly unit-testable with a fake `request.is_disconnected()`,
    without going through the ASGI transport (which fully drains an
    unbounded async generator before returning, i.e. would hang forever
    on a stream with no natural end).
    """
    history, q = hub.subscribe_with_snapshot(model_id)
    try:
        for line in history:
            yield {"data": line}
        while True:
            if await request.is_disconnected():
                break
            try:
                while True:
                    line = q.get_nowait()
                    yield {"data": line}
            except queue.Empty:
                pass
            await asyncio.sleep(_SSE_POLL_INTERVAL_SECONDS)
    finally:
        hub.unsubscribe(model_id, q)


def _since_ts_for_window(window: float) -> float:
    if not math.isfinite(window) or window <= 0:
        raise _err(
            400,
            "invalid_window",
            "Telemetry window must be a positive finite number of seconds",
        )
    return time.time() - window


def _worker_log_key(state, model_id: str) -> str:
    """Resolve colocated models to the single stdout stream for their process."""
    with getattr(state, "lock", contextlib.nullcontext()):
        for worker in getattr(state, "workers", ()):
            if model_id in worker.models:
                return getattr(worker, "log_key", None) or worker.models[0]
    return model_id


def build_dashboard_router(
    state,
    *,
    inventory: Inventory = dict,
    tickets: LogTicketStore | None = None,
) -> APIRouter:
    router = APIRouter()
    if tickets is None:
        tickets = LogTicketStore(config.get("telemetry.log_ticket_ttl_seconds"))

    @router.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML)

    def build_snapshot() -> bytes:
        return export(state.telemetry_store.path, capture(state, inventory, recent=0))

    cache = SnapshotCache(build_snapshot)

    @router.get(
        "/snapshot.sqlite", dependencies=[Depends(require_dashboard_auth)],
        response_class=Response,
        responses={200: {"content": {MEDIA: {"schema": {"type": "string", "format": "binary"}}}},
                   304: {"description": "Snapshot unchanged"}},
    )
    def snapshot(request: Request) -> Response:
        """Cached SQLite file with model state, 24h of events and 1h of samples. Query locally."""
        if request.query_params:
            raise _err(400, "invalid_request", "Snapshot has a fixed window")
        return cache.download(request.headers.get("if-none-match"))

    @router.get("/status", dependencies=[Depends(require_dashboard_auth)])
    def status(
        response: Response,
        recent: int = Query(5, ge=0, le=50, description="Latest events excluding resource samples"),
        model: str | None = Query(None, description="Scope models and events. Pool and activity totals remain global."),
    ) -> dict:
        """Live model and pool inventory. Memory in GiB. Capacity waits are excluded."""
        response.headers["Cache-Control"] = "no-store"
        if state is None or state.telemetry_store is None or state.director is None:
            raise _err(503, "telemetry_unavailable", "The supervisor has no telemetry store")
        result = capture(state, inventory, recent=recent, model=model)
        if model is not None and not result["models"]:
            raise _err(404, "not_found", "Unknown model")
        return result

    @router.get(
        "/v1/telemetry/series",
        dependencies=[Depends(require_dashboard_auth)],
    )
    def series(metric: str = Query(...), window: float = Query(3600)) -> dict:
        since_ts = _since_ts_for_window(window)
        bucket_seconds = max(window / _TARGET_BUCKET_COUNT, 1)
        try:
            return state.telemetry_store.series(metric, since_ts, bucket_seconds)
        except ValueError:
            raise _err(400, "invalid_metric", "Unknown telemetry metric")

    @router.get(
        "/v1/telemetry/report",
        dependencies=[Depends(require_dashboard_auth)],
    )
    def report(window: float = Query(86400)) -> dict:
        rows = state.telemetry_store.request_report(
            since_ts=_since_ts_for_window(window),
        )
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
        return {"window": window, "rows": rows}

    @router.get(
        "/v1/telemetry/traces",
        dependencies=[Depends(require_dashboard_auth)],
    )
    def traces(
        response: Response,
        window: float = Query(86400),
        limit: int = Query(100, ge=1, le=1000),
        model_id: str | None = Query(default=None),
        modality: str | None = Query(default=None),
        request_id: str | None = Query(default=None),
        errors_only: bool = Query(False, description="Only recorded HTTP statuses of 400 or above"),
    ) -> dict:
        """Filter completed traces before limiting. Match X-Muse-Request-Id exactly."""
        response.headers["Cache-Control"] = "no-store"
        rows = state.telemetry_store.recent_requests(
            since_ts=_since_ts_for_window(window),
            limit=limit,
            model_id=model_id,
            modality=modality,
            request_id=request_id,
            errors_only=errors_only,
        )
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
            if row.get("cold") is not None:
                row["cold"] = bool(row["cold"])
        return {"window": window, "rows": rows}

    @router.get("/v1/telemetry/logs", dependencies=[Depends(require_dashboard_auth)])
    def log_snapshot(
        response: Response,
        model_id: str = Query(min_length=1),
        limit: int = Query(50, ge=1, le=500),
    ) -> dict:
        """Read the newest buffered worker lines, oldest first. Colocated models share output."""
        key = _worker_log_key(state, model_id)
        lines = state.log_hub.snapshot(key)
        response.headers["Cache-Control"] = "no-store"
        return {
            "model_id": model_id,
            "log_key": key,
            "lines": lines[-limit:],
            "truncated": len(lines) > limit,
        }

    @router.post(
        "/v1/telemetry/logs-ticket",
        dependencies=[Depends(require_dashboard_auth)],
    )
    def mint_logs_ticket() -> dict:
        ticket, expires_in = tickets.mint()
        return {"ticket": ticket, "expires_in": expires_in}

    @router.get("/v1/telemetry/logs/{model_id}")
    async def logs(
        model_id: str,
        request: Request,
        ticket: str | None = Query(default=None),
        authorization: str | None = Header(default=None),
    ) -> EventSourceResponse:
        # This route cannot use require_dashboard_auth as a dependency:
        # EventSource clients cannot set an Authorization header, so they
        # authenticate via a short-lived ticket instead. A valid ticket is
        # accepted outright; otherwise fall back to the header check (for
        # curl-style clients), which raises the usual 503/401/403.
        # ?access_token=<admin-token> is intentionally NOT accepted here.
        if not (ticket and tickets.validate(ticket)):
            check_dashboard_token(authorization, request=request)
        key = _worker_log_key(state, model_id)
        return EventSourceResponse(_stream_model_logs(state.log_hub, key, request))

    return router

