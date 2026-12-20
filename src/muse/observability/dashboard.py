"""Dashboard router: unified observability JSON/SSE endpoints + HTML shell.

Wire surface (projected 1-to-1 with `muse status` and `muse telemetry *` via
`muse.observability.spec`):
  GET  /dashboard                       -- HTMLResponse, UN-GATED shell.
  GET  /dashboard/{asset}               -- UN-GATED stylesheet, script, theme list.
  GET  /dashboard/themes/{theme}        -- UN-GATED theme stylesheet.
  GET  /status                          -- gated live inventory (pools, workers, models, recent).
  GET  /snapshot.sqlite                 -- gated recent SQLite export.
  GET  /v1/telemetry/report             -- gated cold/hot request report.
  GET  /v1/telemetry/traces             -- gated recent request traces.
  GET  /v1/telemetry/series             -- gated bucketed time series.
  GET  /v1/telemetry/logs/{model}       -- gated JSON log snapshot or SSE tail (`?follow=true`).
  POST /v1/telemetry/logs-ticket        -- gated (header) short-lived ticket for browser EventSource.

`/dashboard` is intentionally un-gated: it is a static shell that prompts
the browser for a token and stores it in sessionStorage before hitting
any of the gated data endpoints.

`state` is a duck-typed namespace (see muse.cli_impl.supervisor's
SupervisorState in production, or a SimpleNamespace in tests) exposing:
  state.telemetry_store  -- a TelemetryStore
  state.log_hub          -- a LogHub
  state.director.loaded  -- dict[str, LoadEntry-like]
  state.director.in_flight_loads -- cold loads in progress
  state.concurrency_gate (optional) -- a ConcurrencyGate (queue depths)
  state.node_url / state.node_id (optional) -- a stable node identifier
"""
from __future__ import annotations

import asyncio
import contextlib
import queue
import time

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from muse.admin.auth import _err
from muse.core import config
from muse.core.auth_middleware import require_admitted_principal
from muse.observability.events import decode_evicted_models
from muse.observability.log_tickets import LogTicketStore
from muse.observability.profiles import load_profiles
from muse.observability.snapshot import MEDIA, SnapshotCache, export
from muse.observability.spec import (
    STATUS_OP,
    TELEMETRY_LOGS_OP,
    TELEMETRY_PROFILES_OP,
    TELEMETRY_REPORT_OP,
    TELEMETRY_SERIES_OP,
    TELEMETRY_SNAPSHOT_OP,
    TELEMETRY_TRACES_OP,
    parse_duration,
)
from muse.observability.status import Inventory, capture
from muse.observability.web_assets import Asset, dashboard_assets

# Roughly 60 buckets across any requested window.
_TARGET_BUCKET_COUNT = 60
_SSE_POLL_INTERVAL_SECONDS = 0.25

# The dashboard shell has no inline script or style and loads only its own
# files, so it can carry a strict policy: same-origin scripts, styles and
# requests only, no framing and no referrer.
_SHELL_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


async def _stream_model_logs(hub, model_id: str, request: Request):
    """Yield past + live log lines for one model as SSE-shaped dicts."""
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


def _window_seconds(window: str | float) -> float:
    try:
        return parse_duration(window)
    except ValueError as exc:
        raise _err(400, "invalid_window", str(exc)) from exc


def _worker_log_key(state, model_id: str) -> str:
    """Resolve colocated models to the single stdout stream for their process."""
    with getattr(state, "lock", contextlib.nullcontext()):
        for worker in getattr(state, "workers", ()):
            if model_id in worker.models:
                return getattr(worker, "log_key", None) or worker.models[0]
    return model_id


def _wants_sse(request: Request, follow: bool) -> bool:
    if follow:
        return True
    accept = (request.headers.get("accept") or "").lower()
    return "text/event-stream" in accept


def build_dashboard_router(
    state,
    *,
    inventory: Inventory = dict,
    tickets: LogTicketStore | None = None,
) -> APIRouter:
    router = APIRouter()
    if tickets is None:
        tickets = LogTicketStore(config.get("telemetry.log_ticket_ttl_seconds"))
    router.tickets = tickets  # type: ignore[attr-defined]

    assets = dashboard_assets()

    def serve(asset: Asset | None) -> Response:
        if asset is None:
            raise _err(404, "not_found", "Unknown dashboard file")
        return Response(
            asset.body,
            media_type=asset.media_type,
            headers=_SHELL_HEADERS,
        )

    @router.get("/dashboard", response_class=HTMLResponse, tags=["Observability"])
    def dashboard() -> Response:
        return serve(assets.index)

    @router.get("/dashboard/themes/{theme}", include_in_schema=False)
    def dashboard_theme(theme: str) -> Response:
        return serve(assets.themes.get(theme))

    @router.get("/dashboard/{asset}", include_in_schema=False)
    def dashboard_file(asset: str) -> Response:
        return serve(assets.files.get(asset))

    def build_snapshot() -> bytes:
        return export(state.telemetry_store.path, capture(state, inventory, recent=0))

    cache = SnapshotCache(build_snapshot)

    @router.get(
        TELEMETRY_SNAPSHOT_OP.path,
        operation_id=TELEMETRY_SNAPSHOT_OP.operation_id,
        tags=["Observability"],
        summary=TELEMETRY_SNAPSHOT_OP.summary,
        dependencies=[Depends(require_admitted_principal)],
        response_class=Response,
        responses={
            200: {"content": {MEDIA: {"schema": {"type": "string", "format": "binary"}}}},
            304: {"description": "Snapshot unchanged"},
        },
    )
    def snapshot(request: Request) -> Response:
        """Cached SQLite file with model state, 24h of events and 1h of samples. Query locally."""
        if request.query_params:
            raise _err(400, "invalid_request", "Snapshot has a fixed window")
        return cache.download(request.headers.get("if-none-match"))

    @router.get(
        STATUS_OP.path,
        operation_id=STATUS_OP.operation_id,
        tags=["Observability"],
        summary=STATUS_OP.summary,
        dependencies=[Depends(require_admitted_principal)],
    )
    def status(
        response: Response,
        recent: int = Query(
            STATUS_OP.param("recent").default,
            ge=STATUS_OP.param("recent").minimum,
            le=STATUS_OP.param("recent").maximum,
            description=STATUS_OP.param("recent").description,
        ),
        model: str | None = Query(
            STATUS_OP.param("model").default,
            description=STATUS_OP.param("model").description,
        ),
    ) -> dict:
        """Live model, worker, and pool inventory. Memory in GiB. Capacity waits are excluded."""
        response.headers["Cache-Control"] = "no-store"
        if state is None or state.telemetry_store is None or state.director is None:
            raise _err(503, "telemetry_unavailable", "The supervisor has no telemetry store")
        result = capture(state, inventory, recent=recent, model=model)
        if model is not None and not result["models"]:
            raise _err(404, "not_found", "Unknown model")
        return result

    @router.get(
        TELEMETRY_SERIES_OP.path,
        operation_id=TELEMETRY_SERIES_OP.operation_id,
        tags=["Observability"],
        summary=TELEMETRY_SERIES_OP.summary,
        dependencies=[Depends(require_admitted_principal)],
    )
    def series(
        metric: str = Query(
            TELEMETRY_SERIES_OP.param("metric").default,
            description=TELEMETRY_SERIES_OP.param("metric").description,
        ),
        window: str = Query(
            TELEMETRY_SERIES_OP.param("window").default,
            description=TELEMETRY_SERIES_OP.param("window").description,
        ),
    ) -> dict:
        seconds = _window_seconds(window)
        since_ts = time.time() - seconds
        bucket_seconds = max(seconds / _TARGET_BUCKET_COUNT, 1.0)
        try:
            data = state.telemetry_store.series(metric, since_ts, bucket_seconds)
        except ValueError:
            raise _err(400, "invalid_metric", "Unknown telemetry metric")
        return {"window_seconds": seconds, **data}

    @router.get(
        TELEMETRY_REPORT_OP.path,
        operation_id=TELEMETRY_REPORT_OP.operation_id,
        tags=["Observability"],
        summary=TELEMETRY_REPORT_OP.summary,
        dependencies=[Depends(require_admitted_principal)],
    )
    def report(
        window: str = Query(
            TELEMETRY_REPORT_OP.param("window").default,
            description=TELEMETRY_REPORT_OP.param("window").description,
        ),
    ) -> dict:
        seconds = _window_seconds(window)
        rows = state.telemetry_store.request_report(since_ts=time.time() - seconds)
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
        return {"window_seconds": seconds, "rows": rows}

    @router.get(
        TELEMETRY_TRACES_OP.path,
        operation_id=TELEMETRY_TRACES_OP.operation_id,
        tags=["Observability"],
        summary=TELEMETRY_TRACES_OP.summary,
        dependencies=[Depends(require_admitted_principal)],
    )
    def traces(
        response: Response,
        window: str = Query(
            TELEMETRY_TRACES_OP.param("window").default,
            description=TELEMETRY_TRACES_OP.param("window").description,
        ),
        limit: int = Query(
            TELEMETRY_TRACES_OP.param("limit").default,
            ge=TELEMETRY_TRACES_OP.param("limit").minimum,
            le=TELEMETRY_TRACES_OP.param("limit").maximum,
            description=TELEMETRY_TRACES_OP.param("limit").description,
        ),
        model: str | None = Query(
            TELEMETRY_TRACES_OP.param("model").default,
            description=TELEMETRY_TRACES_OP.param("model").description,
        ),
        modality: str | None = Query(
            TELEMETRY_TRACES_OP.param("modality").default,
            description=TELEMETRY_TRACES_OP.param("modality").description,
        ),
        request_id: str | None = Query(
            TELEMETRY_TRACES_OP.param("request_id").default,
            description=TELEMETRY_TRACES_OP.param("request_id").description,
        ),
        errors_only: bool = Query(
            TELEMETRY_TRACES_OP.param("errors_only").default,
            description=TELEMETRY_TRACES_OP.param("errors_only").description,
        ),
    ) -> dict:
        """Filter completed traces before limiting. Match X-Muse-Request-Id exactly."""
        response.headers["Cache-Control"] = "no-store"
        seconds = _window_seconds(window)
        rows = state.telemetry_store.recent_requests(
            since_ts=time.time() - seconds,
            limit=limit,
            model_id=model,
            modality=modality,
            request_id=request_id,
            errors_only=errors_only,
        )
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
            if row.get("cold") is not None:
                row["cold"] = bool(row["cold"])
        return {"window_seconds": seconds, "rows": rows}

    @router.get(
        TELEMETRY_PROFILES_OP.path,
        operation_id=TELEMETRY_PROFILES_OP.operation_id,
        tags=["Observability"],
        summary=TELEMETRY_PROFILES_OP.summary,
        dependencies=[Depends(require_admitted_principal)],
    )
    def profiles(
        response: Response,
        model: str | None = Query(
            TELEMETRY_PROFILES_OP.param("model").default,
            description=TELEMETRY_PROFILES_OP.param("model").description,
        ),
    ) -> dict:
        """Durable per-model, per-pool cold/hot latency and VRAM profiles."""
        response.headers["Cache-Control"] = "no-store"
        return {"profiles": load_profiles(model=model)}

    @router.post(
        "/v1/telemetry/logs-ticket",
        operation_id="telemetry_logs_ticket",
        tags=["Observability"],
        summary="Mint a short-lived ticket for browser EventSource log streaming",
        dependencies=[Depends(require_admitted_principal)],
    )
    def mint_logs_ticket(request: Request) -> dict:
        principal = require_admitted_principal(request)
        ticket, expires_in = tickets.mint(principal)
        return {"ticket": ticket, "expires_in": expires_in}

    @router.get(
        TELEMETRY_LOGS_OP.path,
        operation_id=TELEMETRY_LOGS_OP.operation_id,
        tags=["Observability"],
        summary=TELEMETRY_LOGS_OP.summary,
        dependencies=[Depends(require_admitted_principal)],
    )
    async def logs(
        model: str,
        request: Request,
        limit: int = Query(
            TELEMETRY_LOGS_OP.param("limit").default,
            ge=TELEMETRY_LOGS_OP.param("limit").minimum,
            le=TELEMETRY_LOGS_OP.param("limit").maximum,
            description=TELEMETRY_LOGS_OP.param("limit").description,
        ),
        follow: bool = Query(
            TELEMETRY_LOGS_OP.param("follow").default,
            description=TELEMETRY_LOGS_OP.param("follow").description,
        ),
        ticket: str | None = Query(default=None),
    ):
        """Read buffered worker log lines (JSON) or stream live lines (SSE with follow=true)."""
        del ticket  # Validated and bound to request.state.auth_principal at admission.
        streaming = _wants_sse(request, follow)
        if streaming:
            key = _worker_log_key(state, model)
            return EventSourceResponse(_stream_model_logs(state.log_hub, key, request))

        key = _worker_log_key(state, model)
        lines = state.log_hub.snapshot(key)
        return JSONResponse(
            content={
                "model": model,
                "log_key": key,
                "lines": lines[-limit:],
                "truncated": len(lines) > limit,
            },
            headers={"Cache-Control": "no-store"},
        )

    return router

