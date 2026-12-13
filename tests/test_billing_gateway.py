"""Unit tests for the standalone Muse Billing & Expiring API-Key Gateway."""
from __future__ import annotations

import gzip
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient

_GW_DIR = str(Path(__file__).resolve().parents[1] / "examples" / "billing_gateway")
if _GW_DIR not in sys.path:
    sys.path.insert(0, _GW_DIR)

from app import create_gateway_app


def _make_fake_muse_upstream() -> FastAPI:
    up = FastAPI()

    @up.get("/v1/capabilities")
    async def capabilities():
        return {"models": [{"id": "gliner-multi-pii", "modality": "text/extract"}],
                "modalities": [{"modality": "text/extract", "routes": [
                    {"method": "POST", "path": path, "request_content_type": "application/json"}
                    for path in ("/v1/text/redact", "/v1/fail")
                ]}]}

    @up.post("/v1/text/redact")
    async def redact():
        return JSONResponse(
            content={"redacted_text": "[PERSON]"},
            headers={
                "X-Muse-Request-Id": "req-abc",
                "X-Muse-Model": "gliner-multi-pii",
                "X-Muse-Modality": "text/extract",
                "X-Muse-Cold": "true",
                "X-Muse-Load-Ms": "2500.0",
                "X-Muse-Forward-Ms": "250.0",
                "X-Muse-Worker-Nonce": "internal-secret-nonce",
            },
        )

    @up.post("/v1/fail")
    async def fail():
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "boom"}},
            headers={
                "X-Muse-Model": "m",
                "X-Muse-Modality": "text/extract",
                "X-Muse-Forward-Ms": "500.0",
            },
        )

    return up


def _make_gateway(tmp_path: Path, upstream: FastAPI | None = None, **limits) -> TestClient:
    upstream = upstream or _make_fake_muse_upstream()
    transport = httpx.ASGITransport(app=upstream)
    async_client = httpx.AsyncClient(transport=transport, base_url="http://muse.internal")
    gw = create_gateway_app(
        upstream_url="http://muse.internal",
        admin_token="gw-adm",
        db_path=tmp_path / "gw.db",
        http_client=async_client,
        **limits,
    )
    return TestClient(gw)


def test_full_key_lifecycle_metering_expiry_depletion_and_isolation(tmp_path: Path) -> None:
    client = _make_gateway(tmp_path)
    adm = {"Authorization": "Bearer gw-adm"}

    # 0. Root serves the self-contained Billing Console HTML.
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Muse Billing Gateway" in r_root.text
    assert r_root.text.isascii()

    # 1. Mint a tiny $0.0006 key (enough for 1 text/extract call, depleted after!)
    r_mint = client.post(
        "/gateway/admin/keys",
        headers=adm,
        json={"name": "alice", "budget_usd": 0.0006, "expires_in_hours": 1.0, "rate_limit_rpm": 10},
    )
    assert r_mint.status_code == 201
    minted = r_mint.json()
    key_id = minted["key_id"]
    api_key = minted["api_key"]
    assert api_key.startswith("sk-muse-")
    user_hdr = {"Authorization": f"Bearer {api_key}"}

    # 2. Tenant cannot touch Muse's admin or telemetry endpoints through the gateway.
    assert client.get("/v1/admin/workers", headers=user_hdr).status_code == 403
    assert client.get("/v1/telemetry/traces", headers=user_hdr).status_code == 403
    assert client.get("/status", headers=user_hdr).status_code == 404

    # 3. Call /v1/text/redact -> billed ONLY on forward_ms (250ms), NOT load_ms (2500ms).
    # text/extract: $0.0005 base + $0.0004 * 0.25s = $0.0006 exactly!
    r1 = client.post("/v1/text/redact", headers=user_hdr, json={"text": "Alice"})
    assert r1.status_code == 200
    assert r1.json()["redacted_text"] == "[PERSON]"
    assert float(r1.headers["X-Gateway-Cost-Usd"]) == 0.0006
    assert float(r1.headers["X-Gateway-Balance-Usd"]) == 0.0
    assert "x-muse-worker-nonce" not in {k.lower() for k in r1.headers}

    # 4. Next call gets 402 Payment Required because balance is depleted.
    r2 = client.post("/v1/text/redact", headers=user_hdr, json={"text": "Bob"})
    assert r2.status_code == 402
    assert r2.json()["error"]["code"] == "insufficient_balance"

    # 5. Top up $1.00 -> calls succeed again; 500 upstream error costs $0.00.
    r_top = client.post(
        f"/gateway/admin/keys/{key_id}/topup",
        headers=adm,
        json={"amount_usd": 1.0},
    )
    assert r_top.status_code == 200
    assert r_top.json()["balance_usd"] == 1.0

    r_err = client.post("/v1/fail", headers=user_hdr)
    assert r_err.status_code == 500
    assert float(r_err.headers["X-Gateway-Cost-Usd"]) == 0.0
    assert float(r_err.headers["X-Gateway-Balance-Usd"]) == 1.0

    # 6. /gateway/me shows balance + usage ledger.
    me = client.get("/gateway/me", headers=user_hdr)
    assert me.status_code == 200
    assert me.json()["key"]["balance_usd"] == 1.0
    assert len(me.json()["recent_usage"]) == 2

    # 7. Revoke key -> 401 key_revoked.
    assert client.post(f"/gateway/admin/keys/{key_id}/revoke", headers=adm).status_code == 200
    r_rev = client.post("/v1/text/redact", headers=user_hdr, json={"text": "Eve"})
    assert r_rev.status_code == 401
    assert r_rev.json()["error"]["code"] == "key_revoked"

    # 8. Expired key -> 401 key_expired.
    r_exp_mint = client.post(
        "/gateway/admin/keys",
        headers=adm,
        json={"name": "expired-user", "budget_usd": 5.0, "expires_at": time.time() - 10.0},
    )
    exp_key = r_exp_mint.json()["api_key"]
    r_exp = client.post(
        "/v1/text/redact",
        headers={"Authorization": f"Bearer {exp_key}"},
        json={"text": "hi"},
    )
    assert r_exp.status_code == 401
    assert r_exp.json()["error"]["code"] == "key_expired"


def _key(client, **overrides):
    response = client.post(
        "/gateway/admin/keys",
        headers={"Authorization": "Bearer gw-adm"},
        json={"name": "test", "budget_usd": 1, **overrides},
    )
    assert response.status_code == 201
    return {"Authorization": "Bearer " + response.json()["api_key"]}


def test_scope_authorized_before_handler_and_canonical_path(tmp_path):
    up = _make_fake_muse_upstream()
    calls = []

    @up.middleware("http")
    async def count(request, call_next):
        calls.append((request.method, request.url.path))
        return await call_next(request)

    with _make_gateway(tmp_path, up) as client:
        assert client.post("/gateway/admin/keys", json={"name": "local"}).status_code == 401
        scoped = _key(client, allowed_modalities=["text/extract"])
        empty = _key(client, allowed_modalities=[])
        for path, headers, body in [
            ("/v1/text/redact", empty, {}),
            ("/v1/text/redact", scoped, {"model": "unlisted"}),
            ("/v1/text/unlisted", scoped, {}),
            ("/v1/text//redact", scoped, {}),
        ]:
            assert client.post(path, headers=headers, json=body).status_code == 403
        assert client.get("/v1/text/redact", headers=scoped).status_code == 403
        assert calls == [("GET", "/v1/capabilities")]
        assert (
            client.post(
                "/v1/text/redact", headers=scoped, json={"model": "gliner-multi-pii"}
            ).status_code
            == 200
        )


def test_encoded_response_and_bounded_upload(tmp_path):
    up = FastAPI()
    calls = []

    @up.get("/v1/capabilities")
    async def capabilities():
        return {
            "models": [],
            "modalities": [
                {"modality": "text/extract", "routes": [{"method": "POST", "path": "/v1/summary"}]}
            ],
        }

    @up.post("/v1/summary")
    async def summary():
        calls.append(True)
        return Response(
            content=gzip.compress(b"example result"), headers={"content-encoding": "gzip"}
        )

    # The body cap also covers administrative payloads; create the key in the fixture ledger.
    with _make_gateway(tmp_path, up, max_body_bytes=8) as client:
        _, key = client.app.state.ledger.create_key(name="wire", budget_usd=1)
        headers = {"authorization": "Bearer " + key}
        assert client.post("/v1/summary", headers=headers, content=b"a" * 9).status_code == 413
        assert (
            client.post(
                "/v1/summary", headers=headers, content=iter([b"12345", b"6789"])
            ).status_code
            == 413
        )
        assert not calls
        result = client.post("/v1/summary", headers=headers)
        assert result.content == b"example result"
        assert result.headers["content-encoding"] == "gzip"
        # The upstream supplied no timing. Only the base charge applies.
        assert result.headers["x-gateway-cost-usd"] == "0.000500"


def test_sqlite_holds_across_connections_and_idempotent_settlement(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ledger import AdmissionDenied, GatewayLedger

    first, second = [GatewayLedger(tmp_path / "ledger.db") for _ in range(2)]
    try:
        rec, _ = first.create_key(name="concurrent", budget_usd=0.001)
        with pytest.raises(KeyError):
            first.topup("absent", 1)
        with pytest.raises(KeyError):
            first.revoke("absent")
        barrier = Barrier(2)

        def reserve(store):
            barrier.wait(timeout=5)
            try:
                return store.reserve(rec.key_id, minimum=600, maximum=1000, lifetime=60)
            except AdmissionDenied as exc:
                assert exc.status == 402
                return None

        with ThreadPoolExecutor(2) as pool:
            holds = [hold for hold in pool.map(reserve, [first, second]) if hold]
        assert len(holds) == 1
        fields = {
            "request_id": "request",
            "path": "/v1/summary",
            "modality": "text/extract",
            "model": "fixture",
            "status_code": 200,
            "forward_ms": 5,
            "load_ms": 0,
            "cold": False,
            "cost_microcents": 1200,
        }
        assert second.settle(holds[0], **fields) == (1000, 0)
        assert first.settle(holds[0], **fields) == (1000, 0)
        assert len(first.recent_usage()) == 1
        assert first.get_key(rec.key_id).spent_microcents == 1000
    finally:
        first.close()
        second.close()


@pytest.mark.asyncio
async def test_interrupted_stream_preserves_confirmed_compute_and_releases_unused_credit(tmp_path):
    import asyncio

    from starlette.requests import ClientDisconnect

    class EventStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b"data: hello\n\n"

        async def aclose(self):
            self.closed = True

    events = EventStream()

    def upstream(req):
        if req.url.path == "/v1/capabilities":
            return httpx.Response(
                200,
                json={
                    "models": [],
                    "modalities": [
                        {
                            "modality": "text/extract",
                            "routes": [{"method": "GET", "path": "/v1/events"}],
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            stream=events,
            headers={
                "Content-Type": "text/event-stream",
                "x-muse-forward-ms": "250",
                "x-muse-load-ms": "2500",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        gw = create_gateway_app(
            upstream_url="http://fixture", db_path=tmp_path / "gw.db", http_client=client
        )
        async with gw.router.lifespan_context(gw):
            rec, key = gw.state.ledger.create_key(name="stream", budget_usd=0.001)
            scope = {
                "type": "http",
                "asgi": {"spec_version": "2.4"},
                "method": "GET",
                "scheme": "http",
                "path": "/v1/events",
                "raw_path": b"/v1/events",
                "query_string": b"",
                "server": ("fixture", 80),
                "client": ("test", 1),
                "headers": [(b"authorization", ("Bearer " + key).encode())],
            }

            async def receive():
                return {"type": "http.request", "body": b""}

            async def send(_):
                raise OSError("closed")

            with pytest.raises((ClientDisconnect, OSError)):
                await asyncio.wait_for(gw(scope, receive, send), timeout=2)
            usage = gw.state.ledger.recent_usage()
            assert len(usage) == 1
            assert usage[0]["status_code"] == 499 and usage[0]["cost_usd"] == 0.0006
            assert events.closed
            assert (
                gw.state.ledger.reserve(rec.key_id, minimum=400, maximum=1000, lifetime=60).credit
                == 400
            )


def test_console_renders_names_and_errors_as_text(tmp_path):
    with _make_gateway(tmp_path) as client:
        name = "<sample>some text</sample>"
        headers = {"authorization": "Bearer gw-adm"}
        assert (
            client.post("/gateway/admin/keys", headers=headers, json={"name": name}).status_code
            == 201
        )
        assert client.get("/gateway/admin/keys", headers=headers).json()["keys"][0]["name"] == name
        page = client.get("/").text
        assert "innerHTML" not in page
        assert "td.textContent=String(value)" in page and "cell(tr,k.name)" in page
        assert "cell(tr,u.model)" in page


def test_discovery_projects_tenant_scope_before_applying_filters(tmp_path):
    up = FastAPI()

    @up.get("/v1/capabilities")
    async def capabilities():
        return {
            "server": {"logistics": {"warm_models": ["speech-private"]}},
            "models": [
                {
                    "id": "speech-private",
                    "modality": "audio/speech",
                    "options": {"voice": "clip-private"},
                },
                {"id": "reader", "modality": "text/extract", "notes": "operator-private"},
            ],
            "modalities": [
                {"modality": tag, "routes": [{"method": "POST", "path": "/v1/" + tag}]}
                for tag in ("audio/speech", "text/extract")
            ],
        }

    with _make_gateway(tmp_path, up) as client:
        unrestricted = _key(client)
        reader = _key(client, allowed_modalities=["text/extract"])
        empty = _key(client, allowed_modalities=[])
        for path in ("/v1/capabilities", "/v1/models"):
            for key, ids in [
                (unrestricted, ["speech-private", "reader"]),
                (reader, ["reader"]),
                (empty, []),
            ]:
                r = client.get(path, headers=key)
                assert r.status_code == 200
                assert "clip-private" not in r.text and "operator-private" not in r.text
                rows = r.json()["models" if path.endswith("capabilities") else "data"]
                assert [m["id"] for m in rows] == ids
                if key != unrestricted:
                    assert "speech-private" not in r.text and "audio/speech" not in r.text
            for filters in ({"modality": "audio/speech"}, {"model": "speech-private"}):
                assert client.get(path, params=filters, headers=reader).status_code == 404
            accepted = client.get(path, params={"model": "reader"}, headers=reader)
            assert accepted.status_code == 200 and "speech-private" not in accepted.text


@pytest.mark.asyncio
async def test_unconfirmed_timeout_and_process_admission_recover(tmp_path):
    import asyncio

    entered = asyncio.Event()
    wait = asyncio.Event()
    up = FastAPI()

    @up.get("/v1/capabilities")
    async def capabilities():
        return {
            "models": [],
            "modalities": [
                {"modality": "text/extract", "routes": [{"method": "GET", "path": "/v1/count"}]}
            ],
        }

    @up.get("/v1/count")
    async def count():
        entered.set()
        await wait.wait()
        return {"count": 1}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=up)) as internal:
        gw = create_gateway_app(
            upstream_url="http://fixture",
            db_path=tmp_path / "gateway.db",
            http_client=internal,
            max_concurrent_requests=1,
            max_request_seconds=0.2,
        )
        async with (
            gw.router.lifespan_context(gw),
            httpx.AsyncClient(
                base_url="http://billing", transport=httpx.ASGITransport(app=gw)
            ) as tenant,
        ):
            rec, raw = gw.state.ledger.create_key(name="clock", budget_usd=1)
            auth = {"Authorization": "Bearer " + raw}
            first = asyncio.create_task(tenant.get("/v1/count", headers=auth))
            await asyncio.wait_for(entered.wait(), 2)
            assert (await tenant.get("/v1/count", headers=auth)).status_code == 503
            assert (await first).status_code == 504
            assert gw.state.ledger.get_key(rec.key_id).spent_microcents == 0
            wait.set()
            assert (await tenant.get("/v1/count", headers=auth)).status_code == 200


@pytest.mark.asyncio
async def test_scoped_tenant_uses_real_muse_discovery_and_voice_router(tmp_path, monkeypatch):
    """Keep the standalone tenant proxy compatible with Muse's actual route metadata."""
    from muse.cli_impl.gateway import build_gateway
    from muse.cli_impl.supervisor import SupervisorState
    from muse.core import config
    from muse.core.catalog import _write_catalog

    monkeypatch.setenv("MUSE_HOME", str(tmp_path / "muse"))
    monkeypatch.setenv("MUSE_INFERENCE_TOKEN", "fixture-shared-token")
    monkeypatch.setenv("MUSE_ADMIN_TRUSTED_CIDRS", "")
    config.reset_config()
    model_id = "fixture-speech"
    _write_catalog(
        {
            model_id: {
                "enabled": True,
                "python_path": sys.executable,
                "manifest": {
                    "model_id": model_id,
                    "modality": "audio/speech",
                    "hf_repo": "fixture/speech",
                    "backend_path": "fixture:Speech",
                    "capabilities": {
                        "supports_saved_voices": True,
                        "device": "cpu",
                        "memory_gb": 0.1,
                    },
                },
            }
        }
    )
    muse = build_gateway(state=SupervisorState(workers=[], device="cpu"))
    seen = []

    async def observe(request):
        seen.append((request.method, request.url.path))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=muse), event_hooks={"request": [observe]}
    ) as internal:
        gateway = create_gateway_app(
            upstream_url="http://fixture",
            upstream_inference_token="fixture-shared-token",
            http_client=internal,
            db_path=tmp_path / "tenant.db",
        )
        async with (
            gateway.router.lifespan_context(gateway),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway),
                base_url="http://tenant",
            ) as tenant,
        ):
            _, key = gateway.state.ledger.create_key(
                name="voice-reader", budget_usd=1, allowed_modalities=["audio/speech"]
            )
            auth = {"Authorization": "Bearer " + key}
            doc = await tenant.get("/v1/capabilities", headers=auth)
            assert doc.status_code == 200, doc.text
            modalities = doc.json()["modalities"]
            assert [m["modality"] for m in modalities] == ["audio/speech"]
            assert any(
                r["method"] == "GET" and r["path"] == "/v1/audio/speech/voices/{name}"
                for r in modalities[0]["routes"]
            )
            response = await tenant.get(
                "/v1/audio/speech/voices/narrator", params={"model": model_id}, headers=auth
            )
            assert response.status_code == 200, response.text
            assert response.json()["name"] == "narrator"
            assert response.headers["x-gateway-cost-usd"] == "0.001000"
            denied = await tenant.post("/v1/text/redact", headers=auth, json={"text": "fixture"})
            assert (
                denied.status_code == 403
                and denied.json()["error"]["code"] == "modality_not_allowed"
            )
            unsupported = await tenant.put(
                "/v1/audio/speech/voices/narrator", headers=auth, json={}
            )
            assert unsupported.status_code == 403
            assert seen == [
                ("GET", "/v1/capabilities"),
                ("GET", "/v1/audio/speech/voices/narrator"),
            ]
