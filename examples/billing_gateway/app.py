"""Private Billing & Expiring API-Key Gateway for Muse.

A deliberately small, standalone FastAPI service that sits in front of a pure
Muse inference server. Zero imports from ``muse`` — it speaks standard HTTP
and reads Muse's ``X-Muse-*`` metering headers to charge accurate compute cost.

Run locally:
    cd examples/billing_gateway
    MUSE_UPSTREAM_URL=http://127.0.0.1:8000 uvicorn app:app --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

import ipaddress
import math
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Allow running directly via `uvicorn app:app` from inside examples/billing_gateway/
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import anyio
import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from ledger import AdmissionDenied, ApiKeyRecord, GatewayLedger, microcents_to_usd
from pricing import affordable_seconds, compute_cost_microcents, pricing_table
from pydantic import BaseModel, Field
from routing import RouteDiscovery, ScopeError, canonical_path, is_discovery
from transport import AdmissionMiddleware, SettledStream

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


def _timing(value: str | None) -> float:
    try:
        ms = float(value or 0)
    except ValueError:
        return 0.0
    return ms if math.isfinite(ms) and 0 <= ms < 1e12 else 0.0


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


_PROXY_HEADERS = ("x-forwarded-for", "forwarded", "cf-connecting-ip", "x-real-ip")


def _is_trusted_peer(request: Request, trusted_cidrs: str) -> bool:
    for hdr in _PROXY_HEADERS:
        if hdr in request.headers:
            return False
    host = getattr(getattr(request, "client", None), "host", "") or ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    for part in trusted_cidrs.split(","):
        cidr = part.strip()
        if not cidr:
            continue
        try:
            net = ipaddress.ip_network(cidr, strict=False)
        except ValueError:
            continue
        if ip.version == net.version and ip in net:
            return True
    return False


def create_gateway_app(
    *,
    upstream_url: str | None = None,
    upstream_inference_token: str | None = None,
    admin_token: str | None = None,
    trusted_cidrs: str | None = None,
    db_path: str | Path | None = None,
    http_client: httpx.AsyncClient | None = None,
    max_body_bytes: int = 16 * 1024 * 1024,
    max_concurrent_requests: int = 8,
    upload_seconds: float = 30.0,
    max_request_seconds: float = 300.0,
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
    gw_trusted_cidrs = (
        trusted_cidrs
        if trusted_cidrs is not None
        else os.environ.get("GATEWAY_TRUSTED_CIDRS", "127.0.0.0/8,::1/128")
    ).strip()
    ledger = GatewayLedger(
        db_path or os.environ.get("GATEWAY_DB_PATH") or "~/.muse-gateway/gateway.db"
    )
    client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0), trust_env=False)
    owns_client = http_client is None
    origin = httpx.URL(upstream)
    if (
        origin.scheme not in ("http", "https") or not origin.host
        or origin.userinfo or origin.query or origin.fragment
    ):
        raise ValueError("MUSE_UPSTREAM_URL must be an HTTP(S) origin with an optional path prefix")
    if any(type(n) is not int or n <= 0 for n in (max_body_bytes, max_concurrent_requests)):
        raise ValueError("gateway body and concurrency limits must be positive integers")
    if any(not math.isfinite(n) or n <= 0 for n in (upload_seconds, max_request_seconds)):
        raise ValueError("gateway time limits must be positive finite seconds")
    auth_headers = {"Authorization": f"Bearer {upstream_token}"} if upstream_token else {}

    def destination(path: str, query: bytes = b"") -> httpx.URL:
        return origin.copy_with(path=origin.path.rstrip("/") + path, query=query or None)

    discovery = RouteDiscovery(client, destination("/v1/capabilities"), auth_headers)

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()
            ledger.close()

    app = FastAPI(title="Muse Billing Gateway", version="0.1.0", lifespan=lifespan)
    app.state.ledger = ledger

    def _require_admin(request: Request, authorization: str | None) -> JSONResponse | None:
        if gw_trusted_cidrs and _is_trusted_peer(request, gw_trusted_cidrs):
            return None
        if not gw_admin_token:
            return _err(
                503,
                "gateway_admin_disabled",
                "Set GATEWAY_ADMIN_TOKEN or GATEWAY_TRUSTED_CIDRS to access gateway admin remotely",
            )
        presented = _extract_bearer(authorization)
        if not presented:
            return _err(401, "missing_admin_token", "Authorization: Bearer <admin-token> required")
        if not secrets.compare_digest(presented.encode(), gw_admin_token.encode()):
            return _err(403, "invalid_admin_token", "Invalid gateway admin token")
        return None

    app.add_middleware(AdmissionMiddleware, admin_check=_require_admin,
                       max_body=max_body_bytes, concurrency=max_concurrent_requests,
                       upload_seconds=upload_seconds)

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

    @app.get("/", response_class=HTMLResponse)
    async def gw_console() -> HTMLResponse:
        return HTMLResponse(_GATEWAY_CONSOLE_HTML)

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
        if exp is not None and not math.isfinite(exp):
            return _err(422, "invalid_expiry", "Expiry must be a finite Unix timestamp")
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
        path = canonical_path(request.scope["raw_path"])
        if path is None or path != request.url.path:
            return _err(403, "forbidden", "Endpoint is outside the tenant API")
        rec, err = _authenticate_key(request.headers.get("authorization"))
        if err is not None:
            return err
        assert rec is not None
        try:
            with anyio.fail_after(10):
                catalog = await discovery.catalog()
        except (httpx.HTTPError, ValueError, TypeError, KeyError, TimeoutError):
            return _err(503, "routes_unavailable", "Muse route discovery is unavailable")
        if is_discovery(request.method, path):
            try:
                return catalog.tenant_document(
                    path,
                    rec.allowed_modalities,
                    request.query_params.get("modality"),
                    request.query_params.get("model"),
                )
            except ScopeError as exc:
                return _err(exc.status, exc.code, str(exc))
        route = catalog.match(request.method, path)
        if route is None:
            return _err(403, "forbidden", "Endpoint is outside the tenant API")
        if rec.allowed_modalities is not None and route.modality not in rec.allowed_modalities:
            return _err(403, "modality_not_allowed", "Key is outside this route's modality scope")
        if rec.balance_microcents <= 0:
            return _err(402, "insufficient_balance", "API key balance depleted")

        body = await request.body()
        if rec.allowed_modalities is not None:
            try:
                await catalog.check_selectors(route, request, body)
            except ScopeError as exc:
                return _err(exc.status, exc.code, str(exc))

        modality = route.modality
        seconds = max_request_seconds
        try:
            # Reserve at least one billable clock tick. A smaller balance cannot
            # pay for a request. Unused credit becomes available at settlement.
            base = compute_cost_microcents(modality=modality, status_code=200, forward_ms=0)
            maximum = compute_cost_microcents(
                modality=modality, status_code=200, forward_ms=seconds * 1000
            )
            reservation = ledger.reserve(
                rec.key_id, minimum=base + 1, maximum=maximum, lifetime=seconds + 30
            )
        except AdmissionDenied as exc:
            return _err(exc.status, exc.code, str(exc))
        seconds = min(seconds, affordable_seconds(modality, reservation.credit))

        deadline = time.monotonic() + seconds
        upstream_resp = None
        request_id = None
        model = "unknown"
        status = 499
        load_ms = forward_ms = 0.0
        cold = streaming = handed_off = False
        accepted_status = None
        upstream_wait_ms = 0.0

        async def finalize(delivery_status: int | None = None):
            # Billing describes work accepted by Muse. A subsequent client
            # disconnect or transport failure is recorded independently.
            ms = forward_ms + upstream_wait_ms
            cost = compute_cost_microcents(
                modality=modality, status_code=accepted_status or 502, forward_ms=ms
            )
            try:
                return ledger.settle(
                    reservation,
                    request_id=request_id,
                    path=path,
                    modality=modality,
                    model=model,
                    status_code=delivery_status or status,
                    forward_ms=ms,
                    load_ms=load_ms,
                    cold=cold,
                    cost_microcents=cost,
                )
            finally:
                if upstream_resp is not None:
                    await upstream_resp.aclose()

        finalized = False
        try:
            with anyio.fail_after(seconds):
                headers = {
                    k: v
                    for k, v in request.headers.items()
                    if k in ("accept", "accept-encoding", "content-type", "content-encoding")
                }
                upstream_req = client.build_request(
                    request.method,
                    destination(path, request.scope["query_string"]),
                    headers={**headers, **auth_headers},
                    content=body,
                )
                upstream_req.headers.pop("cookie", None)
                upstream_resp = await client.send(upstream_req, stream=True, follow_redirects=False)
                h = upstream_resp.headers
                model = h.get("x-muse-model", "unknown")
                request_id = h.get("x-muse-request-id")
                cold = h.get("x-muse-cold", "").lower() == "true"
                load_ms = _timing(h.get("x-muse-load-ms"))
                forward_ms = _timing(h.get("x-muse-forward-ms"))
                reported = h.get("x-muse-modality")
                if reported is not None and reported != modality:
                    status = 502
                    return _err(
                        502,
                        "upstream_modality_mismatch",
                        "Muse returned inconsistent metering data",
                    )
                accepted_status = upstream_resp.status_code
                streaming = (
                    h.get("x-muse-stream", "").lower() == "true"
                    or h.get("content-type", "").partition(";")[0].strip().lower()
                    == "text/event-stream"
                )
                blocked = (
                    _HOP_BY_HOP
                    | {"set-cookie", "trailer"}
                    | {name.strip().lower() for name in h.get("connection", "").split(",")}
                )
                out_headers = {
                    k: v
                    for k, v in h.items()
                    if k not in blocked and not k.startswith("x-gateway-")
                }
                # Preserve Content-Encoding by relaying the wire representation.
                chunks = upstream_resp.aiter_raw()
                prefix = bytearray()
                if not streaming:
                    async for chunk in chunks:
                        prefix.extend(chunk)
                        if len(prefix) > 1024 * 1024:
                            break
                    else:
                        status = upstream_resp.status_code
                        amounts = await finalize()
                        finalized = True
                        if amounts is not None:
                            out_headers["X-Gateway-Cost-Usd"] = (
                                f"{microcents_to_usd(amounts[0]):.6f}"
                            )
                            out_headers["X-Gateway-Balance-Usd"] = (
                                f"{microcents_to_usd(amounts[1]):.6f}"
                            )
                        return Response(
                            content=bytes(prefix), status_code=status, headers=out_headers
                        )
                status = upstream_resp.status_code

                async def relay():
                    nonlocal upstream_wait_ms
                    if prefix:
                        yield bytes(prefix)
                    while True:
                        start = time.monotonic()
                        try:
                            chunk = await anext(chunks)
                        except StopAsyncIteration:
                            return
                        finally:
                            if streaming:
                                upstream_wait_ms += (time.monotonic() - start) * 1000
                        yield chunk

                response = SettledStream(
                    relay(),
                    finalize=finalize,
                    deadline=deadline,
                    status_code=status,
                    headers=out_headers,
                )
                handed_off = True
                return response
        except TimeoutError:
            status = 504
            return _err(status, "upstream_timeout", "Request exceeded its prepaid time limit")
        except httpx.HTTPError:
            status = 502
            return _err(status, "upstream_unavailable", "Could not read the Muse response")
        finally:
            if not handed_off and not finalized:
                with anyio.CancelScope(shield=True):
                    await finalize()

    return app


_GATEWAY_CONSOLE_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Muse Billing Gateway</title>
<style>
:root { --bg:#0b0e13; --panel:#111720; --panel2:#151d28; --line:#263242;
  --text:#e8edf4; --muted:#8998aa; --cyan:#55d9d0; --gold:#f6bd60; --green:#7bd88f; --red:#ff6b6b; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace; }
header { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:16px 24px;
  border-bottom:1px solid var(--line); background:#0d121a; flex-wrap:wrap; }
h1 { margin:0; font:600 18px system-ui,sans-serif; }
h2 { margin:0 0 10px; font:600 14px system-ui,sans-serif; }
main { max-width:1320px; margin:auto; padding:20px 24px 40px; }
.grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px; }
.row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:10px; }
input,button,textarea { color:var(--text); background:var(--panel2); border:1px solid var(--line);
  border-radius:7px; padding:7px 10px; font:inherit; }
button { cursor:pointer; } button:hover { border-color:var(--cyan); }
button.primary { background:#12343a; border-color:var(--cyan); color:var(--cyan); font-weight:600; }
button.sm { padding:4px 8px; font-size:11px; } button.danger:hover { border-color:var(--red); color:var(--red); }
.hint { color:var(--muted); font-size:11px; }
.secret { display:none; padding:10px; border:1px solid var(--green); border-radius:8px; background:#0e2217;
  margin-bottom:10px; word-break:break-all; }
.secret.show { display:block; }
table { width:100%; border-collapse:collapse; font-size:12px; }
th,td { padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }
th { color:var(--muted); font-size:10px; text-transform:uppercase; }
.scroll { overflow:auto; max-height:360px; }
.ok { color:var(--green); } .bad { color:var(--red); } .gold { color:var(--gold); }
pre { margin:0; background:#080a0e; border:1px solid var(--line); border-radius:7px; padding:10px;
  font-size:12px; overflow:auto; max-height:240px; white-space:pre-wrap; }
@media (max-width:900px) { .grid { grid-template-columns:1fr; } }
</style></head><body>
<header>
  <div><h1>Muse Billing Gateway</h1><div class="hint" id="gw-info">connecting...</div></div>
  <div class="row" style="margin:0">
    <input id="adm-tok" type="password" placeholder="Admin token (if remote)">
    <button id="refresh" class="primary">Refresh</button>
  </div>
</header>
<main>
  <div id="new-key-box" class="secret"></div>
  <div class="grid">
    <section class="panel">
      <h2>Mint Expiring API Key</h2>
      <div class="row">
        <input id="k-name" placeholder="Name (e.g. demo-user)" value="demo-user" style="flex:1">
        <input id="k-budget" type="number" step="0.1" value="1.00" style="width:110px" title="Budget USD">
        <input id="k-hours" type="number" step="1" value="24" style="width:100px" title="Expires in hours">
        <input id="k-rpm" type="number" step="1" value="60" style="width:90px" title="Rate limit RPM">
      </div>
      <div class="row">
        <input id="k-mods" placeholder="Allowed modalities CSV (blank = all)" style="flex:1">
        <button id="k-mint" class="primary">Create Key</button>
      </div>
      <div class="hint">Fields: name, budget USD, expiry hours, RPM cap, optional modality allowlist.</div>
    </section>
    <section class="panel">
      <h2>Test Metered Call</h2>
      <div class="row">
        <input id="t-key" placeholder="sk-muse-..." style="flex:1">
        <input id="t-path" value="/v1/text/redact" style="width:180px">
      </div>
      <div class="row">
        <textarea id="t-body" rows="3" style="width:100%">{"text": "Dr. Jane Smith emailed jane@example.com from Boston."}</textarea>
      </div>
      <div class="row">
        <button id="t-run" class="primary">Send Metered Request</button>
        <span id="t-meta" class="hint"></span>
      </div>
      <pre id="t-out">Mint a key and run a request to see live X-Gateway-Cost-Usd &amp; X-Gateway-Balance-Usd metering.</pre>
    </section>
  </div>
  <section class="panel" style="margin-bottom:14px">
    <h2>API Keys</h2>
    <div class="scroll"><table><thead><tr><th>ID</th><th>Name</th><th>Prefix</th><th>Balance</th><th>Spent</th><th>Status</th><th>Actions</th></tr></thead>
    <tbody id="keys-body"><tr><td colspan="7" class="hint">Loading...</td></tr></tbody></table></div>
  </section>
  <section class="panel">
    <h2>Recent Metered Usage</h2>
    <div class="scroll"><table><thead><tr><th>Time</th><th>Key</th><th>Modality</th><th>Model</th><th>Status</th><th>Forward</th><th>Cost</th><th>Balance After</th></tr></thead>
    <tbody id="usage-body"><tr><td colspan="8" class="hint">Loading...</td></tr></tbody></table></div>
  </section>
</main>
<script>(function(){"use strict";
function el(id){return document.getElementById(id);}
function admHeaders(extra){var h=extra?Object.assign({},extra):{};var t=(el("adm-tok").value||"").trim();
if(t)h["Authorization"]="Bearer "+t;return h;}
function api(p,opts){opts=opts||{};opts.headers=admHeaders(opts.headers);
return fetch(p,opts).then(function(r){return r.json().then(function(d){if(!r.ok)throw new Error((d.error&&d.error.message)||("HTTP "+r.status));return d;});});}
function cell(tr,value,css){var td=tr.insertCell();td.textContent=String(value);if(css)td.className=css;return td;}
function message(tb,columns,text,css){tb.replaceChildren();cell(tb.insertRow(),text,css).colSpan=columns;}
function refresh(){
fetch("/gateway/health").then(function(r){return r.json();}).then(function(h){el("gw-info").textContent="upstream: "+h.upstream;}).catch(function(){});
api("/gateway/admin/keys").then(function(d){
var tb=el("keys-body");tb.replaceChildren();var ks=d.keys||[];
if(!ks.length){message(tb,7,"No keys minted yet.","hint");return;}
ks.forEach(function(k){var tr=document.createElement("tr");
var st=k.revoked?"revoked":(k.expired?"expired":(k.active?"active":"depleted"));
cell(tr,k.key_id);cell(tr,k.name);cell(tr,k.key_prefix);cell(tr,"$"+k.balance_usd.toFixed(6));
cell(tr,"$"+k.spent_usd.toFixed(6));cell(tr,st,st==="active"?"ok":"bad");var td=tr.insertCell();
var bTop=document.createElement("button");bTop.className="sm";bTop.textContent="+$5";
bTop.onclick=function(){api("/gateway/admin/keys/"+k.key_id+"/topup",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({amount_usd:5})}).then(refresh);};
var bRev=document.createElement("button");bRev.className="sm danger";bRev.textContent="Revoke";bRev.style.marginLeft="6px";
bRev.onclick=function(){api("/gateway/admin/keys/"+k.key_id+"/revoke",{method:"POST"}).then(refresh);};
td.appendChild(bTop);td.appendChild(bRev);tb.appendChild(tr);});
}).catch(function(e){message(el("keys-body"),7,e.message,"bad");});
api("/gateway/admin/usage?limit=50").then(function(d){
var tb=el("usage-body");tb.replaceChildren();var rows=d.usage||[];
if(!rows.length){message(tb,8,"No metered requests yet.","hint");return;}
rows.forEach(function(u){var tr=document.createElement("tr");
cell(tr,new Date(u.created_at*1000).toLocaleTimeString());cell(tr,u.key_id);cell(tr,u.modality);cell(tr,u.model);
cell(tr,u.status_code);cell(tr,u.forward_ms+" ms");cell(tr,"$"+u.cost_usd.toFixed(6),"gold");
cell(tr,"$"+u.balance_after_usd.toFixed(6));tb.appendChild(tr);});
}).catch(function(){});}
el("k-mint").onclick=function(){
var mods=(el("k-mods").value||"").split(",").map(function(s){return s.trim();}).filter(Boolean);
var payload={name:el("k-name").value||"demo",budget_usd:Number(el("k-budget").value)||1,
expires_in_hours:Number(el("k-hours").value)||null,rate_limit_rpm:Number(el("k-rpm").value)||60,
allowed_modalities:mods.length?mods:null};
api("/gateway/admin/keys",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)}).then(function(k){
var box=el("new-key-box");box.textContent="New API key (shown once): "+k.api_key;box.classList.add("show");
el("t-key").value=k.api_key;refresh();}).catch(function(e){alert(e.message);});};
el("t-run").onclick=function(){
var key=(el("t-key").value||"").trim(), path=el("t-path").value||"/v1/text/redact";
var target=new URL(path,location.origin);
if(target.origin!==location.origin||!target.pathname.startsWith("/v1/")){el("t-meta").textContent="Choose a local /v1/ route";return;}
el("t-meta").textContent="running...";
fetch(target,{method:"POST",redirect:"error",headers:{"Authorization":"Bearer "+key,"Content-Type":"application/json"},body:el("t-body").value})
.then(function(r){var cost=r.headers.get("x-gateway-cost-usd"),bal=r.headers.get("x-gateway-balance-usd");
el("t-meta").textContent="HTTP "+r.status+(cost?" | cost $"+cost+" | balance $"+bal:"");
return r.text();}).then(function(txt){el("t-out").textContent=txt;refresh();})
.catch(function(e){el("t-meta").textContent="error";el("t-out").textContent=e.message;});};
el("refresh").onclick=refresh;refresh();
})();</script></body></html>"""


app = create_gateway_app()
