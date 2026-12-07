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
import ipaddress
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
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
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


_PROXY_HEADERS = ("x-forwarded-for", "forwarded", "cf-connecting-ip", "x-real-ip")


def _is_trusted_peer(request: Request, trusted_cidrs: str) -> bool:
    for hdr in _PROXY_HEADERS:
        if request.headers.get(hdr):
            return False
    host = getattr(getattr(request, "client", None), "host", "") or ""
    if host == "testclient":
        return True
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
function refresh(){
fetch("/gateway/health").then(function(r){return r.json();}).then(function(h){el("gw-info").textContent="upstream: "+h.upstream;}).catch(function(){});
api("/gateway/admin/keys").then(function(d){
var tb=el("keys-body");tb.innerHTML="";var ks=d.keys||[];
if(!ks.length){tb.innerHTML='<tr><td colspan="7" class="hint">No keys minted yet.</td></tr>';return;}
ks.forEach(function(k){var tr=document.createElement("tr");
var st=k.revoked?"revoked":(k.expired?"expired":(k.active?"active":"depleted"));
tr.innerHTML="<td>"+k.key_id+"</td><td>"+k.name+"</td><td>"+k.key_prefix+"</td><td>$"+k.balance_usd.toFixed(6)+
"</td><td>$"+k.spent_usd.toFixed(6)+"</td><td class='"+(st==="active"?"ok":"bad")+"'>"+st+"</td><td></td>";
var td=tr.lastChild;
var bTop=document.createElement("button");bTop.className="sm";bTop.textContent="+$5";
bTop.onclick=function(){api("/gateway/admin/keys/"+k.key_id+"/topup",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({amount_usd:5})}).then(refresh);};
var bRev=document.createElement("button");bRev.className="sm danger";bRev.textContent="Revoke";bRev.style.marginLeft="6px";
bRev.onclick=function(){api("/gateway/admin/keys/"+k.key_id+"/revoke",{method:"POST"}).then(refresh);};
td.appendChild(bTop);td.appendChild(bRev);tb.appendChild(tr);});
}).catch(function(e){el("keys-body").innerHTML='<tr><td colspan="7" class="bad">'+e.message+'</td></tr>';});
api("/gateway/admin/usage?limit=50").then(function(d){
var tb=el("usage-body");tb.innerHTML="";var rows=d.usage||[];
if(!rows.length){tb.innerHTML='<tr><td colspan="8" class="hint">No metered requests yet.</td></tr>';return;}
rows.forEach(function(u){var tr=document.createElement("tr");
tr.innerHTML="<td>"+new Date(u.created_at*1000).toLocaleTimeString()+"</td><td>"+u.key_id+"</td><td>"+u.modality+
"</td><td>"+u.model+"</td><td>"+u.status_code+"</td><td>"+u.forward_ms+" ms</td><td class='gold'>$"+u.cost_usd.toFixed(6)+
"</td><td>$"+u.balance_after_usd.toFixed(6)+"</td>";tb.appendChild(tr);});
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
el("t-meta").textContent="running...";
fetch(path,{method:"POST",headers:{"Authorization":"Bearer "+key,"Content-Type":"application/json"},body:el("t-body").value})
.then(function(r){var cost=r.headers.get("x-gateway-cost-usd"),bal=r.headers.get("x-gateway-balance-usd");
el("t-meta").textContent="HTTP "+r.status+(cost?" | cost $"+cost+" | balance $"+bal:"");
return r.text();}).then(function(txt){el("t-out").textContent=txt;refresh();})
.catch(function(e){el("t-meta").textContent="error";el("t-out").textContent=e.message;});};
el("refresh").onclick=refresh;refresh();
})();</script></body></html>"""


app = create_gateway_app()
