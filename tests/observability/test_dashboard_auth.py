"""Tests for telemetry/dashboard admission via AuthAdmissionMiddleware (Design S3)."""
from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from muse.core import config
from muse.core.auth import reset_policy_cache
from muse.core.auth_middleware import AuthAdmissionMiddleware, require_admitted_principal


@pytest.fixture(autouse=True)
def _isolate_operator_config(tmp_path, monkeypatch):
    """Auth tests must not inherit the developer's real Muse token."""
    monkeypatch.setenv("MUSE_CONFIG", str(tmp_path / "absent-config.yaml"))
    config.reset_config()
    reset_policy_cache()
    yield
    config.reset_config()
    reset_policy_cache()


@pytest.fixture
def client():
    app = FastAPI()
    app.add_middleware(AuthAdmissionMiddleware)

    @app.get("/v1/telemetry/report", dependencies=[Depends(require_admitted_principal)])
    def report():
        return {"ok": True}

    return TestClient(app, raise_server_exceptions=False)


class TestDashboardAdmission:
    def test_no_token_configured_returns_503_dashboard_closed(self, client, monkeypatch):
        monkeypatch.delenv("MUSE_ADMIN_TOKEN", raising=False)
        config.reset_config()
        r = client.get("/v1/telemetry/report")
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "dashboard_closed"
        assert r.json()["error"]["retryable"] is False

    def test_token_set_no_header_returns_401_missing_token(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_ADMIN_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"

    def test_token_set_malformed_header_returns_401(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_ADMIN_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report", headers={"Authorization": "secret123"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"

    def test_token_set_wrong_bearer_returns_403_invalid_token(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_ADMIN_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report", headers={"Authorization": "Bearer wrongtoken"})
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "invalid_token"

    def test_token_set_correct_bearer_and_lowercase_scheme_pass(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_ADMIN_TOKEN", "secret123")
        config.reset_config()
        for scheme in ("Bearer", "bearer", "BEARER"):
            r = client.get("/v1/telemetry/report", headers={"Authorization": f"{scheme} secret123"})
            assert r.status_code == 200
            assert r.json() == {"ok": True}

    def test_query_param_access_token_is_rejected(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_ADMIN_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report?access_token=secret123")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"

    def test_auth_can_be_explicitly_disabled(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_TELEMETRY_REQUIRE_AUTH", "false")
        monkeypatch.delenv("MUSE_ADMIN_TOKEN", raising=False)
        config.reset_config()
        r = client.get("/v1/telemetry/report")
        assert r.status_code == 200
        assert r.json() == {"ok": True}


def test_trusted_cidrs_allows_direct_lan_and_rejects_proxied_or_external(monkeypatch):
    from types import SimpleNamespace

    from muse.admin.auth import is_trusted_lan_request

    monkeypatch.setenv("MUSE_ADMIN_TOKEN", "secret123")
    monkeypatch.setenv("MUSE_ADMIN_TRUSTED_CIDRS", "127.0.0.0/8,::1/128,192.168.0.0/16")
    config.reset_config()

    def _req(host: str, headers: dict[str, str] | None = None):
        return SimpleNamespace(
            client=SimpleNamespace(host=host),
            headers=headers or {},
        )

    assert is_trusted_lan_request(_req("192.168.0.42")) is True
    assert is_trusted_lan_request(_req("::ffff:192.168.0.42")) is True
    assert is_trusted_lan_request(_req("127.0.0.1")) is True
    assert is_trusted_lan_request(_req("203.0.113.9")) is False

    app = FastAPI()
    app.add_middleware(AuthAdmissionMiddleware)

    @app.get("/v1/telemetry/report", dependencies=[Depends(require_admitted_principal)])
    def report():
        return {"ok": True}

    @app.get("/v1/admin/jobs", dependencies=[Depends(require_admitted_principal)])
    def jobs():
        return {"ok": True}

    lan_client = TestClient(app, client=("192.168.0.42", 1234))
    assert lan_client.get("/v1/telemetry/report").status_code == 200
    assert lan_client.get("/v1/admin/jobs").status_code == 200

    ext_client = TestClient(app, client=("203.0.113.9", 1234))
    assert ext_client.get("/v1/telemetry/report").status_code == 401
    assert ext_client.get("/v1/admin/jobs").status_code == 401

    for hdr in ("x-forwarded-for", "forwarded", "cf-connecting-ip", "x-real-ip"):
        assert is_trusted_lan_request(_req("127.0.0.1", headers={hdr: "203.0.113.9"})) is False
        assert lan_client.get("/v1/admin/jobs", headers={hdr: "203.0.113.9"}).status_code == 401
