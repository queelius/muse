"""Private Billing & Expiring API-Key Gateway for Muse.

A deliberately small, standalone FastAPI service that sits in front of a pure
Muse inference server. Zero imports from ``muse`` — it speaks standard HTTP
and reads Muse's ``X-Muse-*`` metering headers to charge accurate compute cost.

Run locally:
    cd examples/billing_gateway
    MUSE_UPSTREAM_URL=http://127.0.0.1:8000 uvicorn app:app --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

import collections
import os
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Allow running directly via `uvicorn app:app` from inside examples/billing_gateway/
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ledger import ApiKeyRecord, GatewayLedger, microcents_to_usd
from pricing import compute_cost_microcents, pricing_table

_HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "x-muse-worker-nonce",
})


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "type": "gateway_error"}},
    )


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, sep, token = authorization.partition(" ")
    if not sep or scheme.lower() != "bearer":
        return None
    return token.strip() or None


class _SlidingRateLimiter:
    """In-memory per-key 60-second sliding window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, collections.deque[float]] = {}

    def allow(self, key_id: str, rpm: int) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits.setdefault(key_id, collections.deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= rpm:
                return False
            q.append(now)
            return True


class CreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    budget_usd: float = Field(5.0, ge=0.0, le=100_000.0)
    expires_in_hours: float | None = Field(
        None, gt=0.0, description="Optional lifetime in hours from now.",
    )
    expires_at: float | None = Field(
        None, description="Optional explicit Unix timestamp expiry.",
    )
    allowed_modalities: list[str] | None = Field(
        None, description="Optional allowlist of Muse modalities (e.g. ['text/extract', 'document/parse']).",
    )
    rate_limit_rpm: int = Field(60, ge=1, le=6000)


class TopupRequest(BaseModel):
    amount_usd: float = Field(..., gt=0.0, le=100_000.0)


def create_gateway_app(
    *,
    upstream_url: str | None = None,
    upstream_inference_token: str | None = None,
    admin_token: str | None = None,
    db_path: str | Path | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    upstream = (
        upstream_url
        or os.environ.get("MUSE_UPSTREAM_URL")
        or "http://127.0.0.1:8000"
    ).rstrip("/")
    upstream_token = (
        upstream_inference_token
        if upstream_inference_token is not None
        else os.environ.get("MUSE_UPSTREAM_INFERENCE_TOKEN", "")
    ).strip()
    gw_admin_token = (
        admin_token
        if admin_token is not None
        else os.environ.get("GATEWAY_ADMIN_TOKEN", "")
    ).strip()
    ledger = GatewayLedger(
        db_path or os.environ.get("GATEWAY_DB_PATH") or "~/.muse-gateway/gateway.db"
    )
    limiter = _SlidingRateLimiter()
    client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
    owns_client = http_client is None

    app = FastAPI(title="Muse Billing Gateway", version="0.1.0")
    app.state.ledger = ledger

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        if owns_client:
            await client.aclose()
        ledger.close()

    def _require_admin(request: Request, authorization: str | None) -> JSONResponse | None:
        if not gw_admin_token:
            host = getattr(getattr(request, "client", None), "host", "")
            if host in ("127.0.0.1", "::1", "testclient"):
                return None
            return _err(
                503,
                "gateway_admin_disabled",
                "Set GATEWAY_ADMIN_TOKEN to access gateway admin remotely",
            )
        presented = _extract_bearer(authorization)
        if not presented:
            return _err(401, "missing_admin_token", "Authorization: Bearer <admin-token> required")
        if not secrets.compare_digest(presented.encode(), gw_admin_token.encode()):
            return _err(403, "invalid_admin_token", "Invalid gateway admin token")
        return None

    def _authenticate_key(authorization: str | None) -> tuple[ApiKeyRecord | None, JSONResponse | None]:
        raw = _extract_bearer(authorization)
        if not raw:
            return None, _err(401, "missing_api_key", "Authorization: Bearer sk-muse-... required")
        rec = ledger.authenticate(raw)
        if rec is None:
            return None, _err(401, "invalid_api_key", "Unknown API key")
        if rec.revoked:
            return None, _err(401, "key_revoked", "API key has been revoked")
        if rec.expires_at is not None and time.time() >= rec.expires_at:
            return None, _err(401, "key_expired", "API key has expired")
        return rec, None

    # ---- Public & self-service gateway routes ----

    @app.get("/gateway/health")
    async def gw_health() -> dict[str, Any]:
        return {"status": "ok", "upstream": upstream}

    @app.get("/gateway/pricing")
    async def gw_pricing() -> dict[str, Any]:
        return {"currency": "USD", "pricing": pricing_table()}

    @app.get("/gateway/me")
    async def gw_me(authorization: str | None = Header(default=None)):
        rec, err = _authenticate_key(authorization)
        if err is not None:
            return err
        assert rec is not None
        return {
            "key": rec.to_public_dict(),
            "recent_usage": ledger.recent_usage(key_id=rec.key_id, limit=25),
        }

    # ---- Admin key management routes ----

    @app.post("/gateway/admin/keys")
    async def create_key(
        req: CreateKeyRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        err = _require_admin(request, authorization)
        if err is not None:
            return err
        exp = req.expires_at
        if exp is None and req.expires_in_hours is not None:
            exp = time.time() + float(req.expires_in_hours) * 3600.0
        rec, raw_key = ledger.create_key(
            name=req.name,
            budget_usd=req.budget_usd,
            expires_at=exp,
            allowed_modalities=req.allowed_modalities,
            rate_limit_rpm=req.rate_limit_rpm,
        )
        out = rec.to_public_dict()
        out["api_key"] = raw_key
        out["note"] = "Save api_key now; it will not be shown again."
        return JSONResponse(status_code=201, content=out)

    @app.get("/gateway/admin/keys")
    async def list_keys(
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        err = _require_admin(request, authorization)
        if err is not None:
            return err
        return {"keys": [k.to_public_dict() for k in ledger.list_keys()]}

    @app.post("/gateway/admin/keys/{key_id}/topup")
    async def topup_key(
        key_id: str,
        req: TopupRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        err = _require_admin(request, authorization)
        if err is not None:
            return err
        try:
            rec = ledger.topup(key_id, req.amount_usd)
        except KeyError as exc:
            return _err(404, "key_not_found", str(exc))
        return rec.to_public_dict()

    @app.post("/gateway/admin/keys/{key_id}/revoke")
    async def revoke_key(
        key_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        err = _require_admin(request, authorization)
        if err is not None:
            return err
        try:
            rec = ledger.revoke(key_id)
        except KeyError as exc:
            return _err(404, "key_not_found", str(exc))
        return rec.to_public_dict()

    @app.get("/gateway/admin/usage")
    async def list_usage(
        request: Request,
        key_id: str | None = None,
        limit: int = 50,
        authorization: str | None = Header(default=None),
    ):
        err = _require_admin(request, authorization)
        if err is not None:
            return err
        return {"usage": ledger.recent_usage(key_id=key_id, limit=limit)}

    # ---- Metered Muse inference proxy ----

    @app.api_route(
        "/v1/{subpath:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    )
    async def metered_proxy(request: Request, subpath: str):
        # Never expose Muse's internal admin or telemetry routes through the tenant gateway.
        norm = subpath.lstrip("/")
        if norm.startswith("admin/") or norm == "admin" or norm.startswith("telemetry/") or norm == "telemetry":
            return _err(403, "forbidden", "Admin and telemetry endpoints are not exposed via the billing gateway")

        rec, err = _authenticate_key(request.headers.get("authorization"))
        if err is not None:
            return err
        assert rec is not None

        # Read-only discovery routes (/v1/models, /v1/capabilities) don't charge credits.
        is_discovery = request.method == "GET" and norm in ("models", "capabilities")
        if not is_discovery:
            if not limiter.allow(rec.key_id, rec.rate_limit_rpm):
                return _err(429, "rate_limit_exceeded", f"Rate limit of {rec.rate_limit_rpm} req/min exceeded")
            if rec.balance_microcents <= 0:
                return _err(402, "insufficient_balance", "API key balance depleted; top up credits to continue")

        target_url = f"{upstream}/v1/{norm}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _HOP_BY_HOP and k.lower() != "authorization"
        }
        if upstream_token:
            fwd_headers["Authorization"] = f"Bearer {upstream_token}"

        body = await request.body()
        t0 = time.monotonic()
        try:
            upstream_req = client.build_request(
                request.method,
                target_url,
                headers=fwd_headers,
                content=body if body else None,
            )
            upstream_resp = await client.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            return _err(502, "upstream_unavailable", f"Could not reach Muse upstream: {exc}")

        muse_modality = upstream_resp.headers.get("x-muse-modality", "unknown")
        muse_model = upstream_resp.headers.get("x-muse-model", "unknown")
        muse_req_id = upstream_resp.headers.get("x-muse-request-id")
        muse_cold = upstream_resp.headers.get("x-muse-cold", "").lower() == "true"
        try:
            muse_load_ms = float(upstream_resp.headers.get("x-muse-load-ms", "0") or 0.0)
        except ValueError:
            muse_load_ms = 0.0
        is_stream = upstream_resp.headers.get("x-muse-stream", "").lower() == "true"

        if (
            not is_discovery
            and rec.allowed_modalities
            and muse_modality != "unknown"
            and muse_modality not in rec.allowed_modalities
        ):
            await upstream_resp.aclose()
            return _err(
                403,
                "modality_not_allowed",
                f"API key is not authorized for modality {muse_modality!r}",
            )

        out_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() not in _HOP_BY_HOP
        }

        if is_stream:
            stream_t0 = time.monotonic()

            async def _gen():
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    if not is_discovery:
                        fwd_ms = (time.monotonic() - stream_t0) * 1000.0
                        cost_mc = compute_cost_microcents(
                            modality=muse_modality,
                            status_code=upstream_resp.status_code,
                            forward_ms=fwd_ms,
                        )
                        ledger.debit_and_record(
                            key_id=rec.key_id,
                            request_id=muse_req_id,
                            path=f"/v1/{norm}",
                            modality=muse_modality,
                            model=muse_model,
                            status_code=upstream_resp.status_code,
                            forward_ms=fwd_ms,
                            load_ms=muse_load_ms,
                            cold=muse_cold,
                            cost_microcents=cost_mc,
                        )

            return StreamingResponse(
                _gen(),
                status_code=upstream_resp.status_code,
                headers=out_headers,
                media_type=upstream_resp.headers.get("content-type"),
            )

        raw_content = await upstream_resp.aread()
        await upstream_resp.aclose()

        if not is_discovery:
            raw_fwd = upstream_resp.headers.get("x-muse-forward-ms")
            if raw_fwd is not None:
                try:
                    fwd_ms = float(raw_fwd)
                except ValueError:
                    fwd_ms = max(0.0, (time.monotonic() - t0) * 1000.0 - muse_load_ms)
            else:
                fwd_ms = max(0.0, (time.monotonic() - t0) * 1000.0 - muse_load_ms)
            cost_mc = compute_cost_microcents(
                modality=muse_modality,
                status_code=upstream_resp.status_code,
                forward_ms=fwd_ms,
            )
            new_bal_mc = ledger.debit_and_record(
                key_id=rec.key_id,
                request_id=muse_req_id,
                path=f"/v1/{norm}",
                modality=muse_modality,
                model=muse_model,
                status_code=upstream_resp.status_code,
                forward_ms=fwd_ms,
                load_ms=muse_load_ms,
                cold=muse_cold,
                cost_microcents=cost_mc,
            )
            out_headers["X-Gateway-Cost-Usd"] = f"{microcents_to_usd(cost_mc):.6f}"
            out_headers["X-Gateway-Balance-Usd"] = f"{microcents_to_usd(new_bal_mc):.6f}"

        return Response(
            content=raw_content,
            status_code=upstream_resp.status_code,
            headers=out_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    return app


app = create_gateway_app()
