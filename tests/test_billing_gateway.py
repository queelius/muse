"""Unit tests for the standalone Muse Billing & Expiring API-Key Gateway."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

_GW_DIR = str(Path(__file__).resolve().parents[1] / "examples" / "billing_gateway")
if _GW_DIR not in sys.path:
    sys.path.insert(0, _GW_DIR)

from app import create_gateway_app  # noqa: E402


def _make_fake_muse_upstream() -> FastAPI:
    up = FastAPI()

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


def _make_gateway(tmp_path: Path) -> TestClient:
    upstream = _make_fake_muse_upstream()
    transport = httpx.ASGITransport(app=upstream)
    async_client = httpx.AsyncClient(transport=transport, base_url="http://muse.internal")
    gw = create_gateway_app(
        upstream_url="http://muse.internal",
        admin_token="gw-adm",
        db_path=tmp_path / "gw.db",
        http_client=async_client,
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
    assert client.get("/v1/telemetry/summary", headers=user_hdr).status_code == 403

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
