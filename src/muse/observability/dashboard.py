"""Dashboard router: telemetry JSON endpoints + SSE log stream + HTML shell.

Wire surface:
  GET /dashboard                         -- HTMLResponse, UN-GATED shell.
  GET /v1/telemetry/summary              -- gated JSON snapshot.
  GET /v1/telemetry/series               -- gated JSON time series.
  GET /v1/telemetry/report               -- gated cold/hot request summary.
  GET /v1/telemetry/traces               -- gated recent request traces.
  POST /v1/telemetry/logs-ticket         -- gated (header) ticket mint.
  GET /v1/telemetry/logs/{model_id}      -- gated (ticket OR header) SSE log tail.

`/dashboard` is intentionally un-gated: it is a static shell that prompts
the browser for a token and stores it in sessionStorage before hitting
any of the gated data endpoints. Gating those endpoints (not the shell)
means the page always loads, even with no token configured yet, so the
operator can see the prompt instead of a blank 503.

The SSE logs endpoint is a special case: `EventSource` cannot set a
custom Authorization header, so it cannot use `require_dashboard_auth`
as a dependency. Instead the dashboard JS first mints a short-lived
ticket via the header-gated `POST /v1/telemetry/logs-ticket`, then opens
the `EventSource` with that ticket in the query string (and mints a new
one when the browser closes the stream, e.g. a reconnect after the
ticket's TTL). The logs route
itself checks the ticket (or, for curl-style clients, an Authorization
header) inline before opening the stream. The admin token itself never
rides a URL.

`state` is a duck-typed namespace (see muse.cli_impl.supervisor's
SupervisorState in production, or a SimpleNamespace in tests) exposing:
  state.telemetry_store  -- a TelemetryStore
  state.log_hub          -- a LogHub
  state.director.loaded  -- dict[str, LoadEntry-like] (refcount summed
                            into the summary's in-flight request count,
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
import socket
import time

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from muse.admin.auth import _err, is_trusted_lan_request
from muse.core import config
from muse.observability.dashboard_auth import check_dashboard_token, require_dashboard_auth
from muse.observability.dashboard_html import DASHBOARD_HTML
from muse.observability.events import decode_evicted_models
from muse.observability.log_tickets import LogTicketStore
from muse.observability.recorder import get_recorder

# Roughly 60 buckets across any requested window.
_TARGET_BUCKET_COUNT = 60
_SSE_POLL_INTERVAL_SECONDS = 0.25


def _node_id(state) -> str:
    node = getattr(state, "node_url", None)
    if node:
        return node
    node = getattr(state, "node_id", None)
    if node:
        return node
    return socket.gethostname()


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


def _refcount(entry) -> int:
    """A LoadEntry's live refcount, 0 when absent or malformed."""
    value = getattr(entry, "refcount", 0)
    return value if type(value) is int and value > 0 else 0


def _loaded_entry_dict(model_id: str, entry, queue_depth: int | None = None) -> dict:
    """Project a LoadEntry into the wire shape.

    `queue_depth` (spec 2026-07-08 Task 4) is passed in by the caller
    (already resolved from the gateway's ConcurrencyGate, or 0 when no
    gate is bound) rather than read off `entry`, since queue depth is a
    property of the model's concurrency gate, not of the LoadEntry.
    """
    out = {
        "model_id": model_id,
        "pool": entry.pool,
        "gb": entry.memory_gb,
        "last_used": entry.last_touched_at,
        "queue_depth": queue_depth,
    }
    if getattr(entry, "pinned", False):
        out["pinned"] = True
    return out


def _since_ts_for_window(window: float) -> float:
    if not math.isfinite(window) or window <= 0:
        raise _err(
            400,
            "invalid_window",
            "Telemetry window must be a positive finite number of seconds",
        )
    return time.time() - window


def build_dashboard_router(state, *, tickets: LogTicketStore | None = None) -> APIRouter:
    router = APIRouter()
    if tickets is None:
        tickets = LogTicketStore(config.get("telemetry.log_ticket_ttl_seconds"))

    @router.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML)

    @router.get(
        "/v1/telemetry/summary",
        dependencies=[Depends(require_dashboard_auth)],
    )
    def summary(request: Request) -> dict:
        director = state.director
        gate = getattr(state, "concurrency_gate", None)
        depths = gate.depths() if gate is not None else {}
        director_lock = getattr(director, "lock", None)
        lock_context = (
            director_lock
            if hasattr(director_lock, "__enter__")
            else contextlib.nullcontext()
        )
        with lock_context:
            loaded = [
                _loaded_entry_dict(
                    model_id,
                    entry,
                    queue_depth=depths.get(model_id, 0),
                )
                for model_id, entry in director.loaded.items()
            ]
            # Requests between director.acquire and release each hold one
            # refcount on a loaded model (warmup holds none).
            holding = sum(
                _refcount(entry) for entry in director.loaded.values()
            )
            in_flight_loads = len(getattr(director, "in_flight_loads", {}) or {})
        loaded_ids = {entry["model_id"] for entry in loaded}
        # #331: waiters parked on a model during its own cold start are in
        # the gate but NOT in director.loaded -- exactly when the queue is
        # deepest. Surface them separately so the pressure is visible.
        queued = [
            {"model_id": model_id, "queue_depth": depth}
            for model_id, depth in sorted(depths.items())
            if depth > 0 and model_id not in loaded_ids
        ]
        # `in_flight` is in-flight REQUESTS at this gateway: requests holding
        # a model (refcounts) plus requests parked on a concurrency gate
        # (which take their refcount only after the gate admits them). It
        # excludes requests waiting on a cold load or a capacity wait.
        # `in_flight_loads` counts cold loads.
        samples = state.telemetry_store.samples(since_ts=0, limit=1)
        latest_sample = samples[-1] if samples else None
        store_status = state.telemetry_store.status()
        return {
            "node": _node_id(state),
            "loaded": loaded,
            "queued": queued,
            "in_flight": holding + sum(depths.values()),
            "in_flight_loads": in_flight_loads,
            "dropped_events": get_recorder().dropped,
            "resources": latest_sample,
            "event_counts": store_status["counts"],
            "auth_required": bool(config.get("telemetry.require_auth"))
            and not is_trusted_lan_request(request),
        }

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
        window: float = Query(86400),
        limit: int = Query(100, ge=1, le=1000),
        model_id: str | None = Query(default=None),
        modality: str | None = Query(default=None),
    ) -> dict:
        rows = state.telemetry_store.recent_requests(
            since_ts=_since_ts_for_window(window),
            limit=limit,
            model_id=model_id,
            modality=modality,
        )
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
            if row.get("cold") is not None:
                row["cold"] = bool(row["cold"])
        return {"window": window, "rows": rows}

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
        return EventSourceResponse(_stream_model_logs(state.log_hub, model_id, request))

    return router

