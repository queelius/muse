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
    monkeypatch.delenv("MUSE_TOKEN", raising=False)
    monkeypatch.delenv("MUSE_ANONYMOUS_SCOPE", raising=False)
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

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/dashboard")
    def dashboard():
        return {"shell": True}

    @app.get("/dashboard/themes/{theme}")
    def theme(theme: str):
        return {"theme": theme}

    return TestClient(app, raise_server_exceptions=False)


class TestDashboardAdmission:
    def test_no_token_configured_returns_503_dashboard_closed(self, client):
        r = client.get("/v1/telemetry/report")
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "dashboard_closed"
        assert r.json()["error"]["retryable"] is False

    def test_public_shell_and_health_stay_open_when_anonymous_is_none(self, client):
        assert client.get("/health").status_code == 200
        assert client.get("/dashboard").status_code == 200
        assert client.get("/dashboard/themes/dark.css").status_code == 200

    def test_token_set_no_header_returns_401_missing_token(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"

    def test_token_set_malformed_header_returns_401(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report", headers={"Authorization": "secret123"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"

    def test_token_set_wrong_bearer_returns_403_invalid_token(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report", headers={"Authorization": "Bearer wrongtoken"})
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "invalid_token"

    def test_token_set_correct_bearer_and_lowercase_scheme_pass(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_TOKEN", "secret123")
        config.reset_config()
        for scheme in ("Bearer", "bearer", "BEARER"):
            r = client.get("/v1/telemetry/report", headers={"Authorization": f"{scheme} secret123"})
            assert r.status_code == 200
            assert r.json() == {"ok": True}

    def test_query_param_access_token_is_rejected(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_TOKEN", "secret123")
        config.reset_config()
        r = client.get("/v1/telemetry/report?access_token=secret123")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"

    def test_anonymous_scope_can_open_telemetry_explicitly(self, client, monkeypatch):
        monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "telemetry")
        config.reset_config()
        r = client.get("/v1/telemetry/report")
        assert r.status_code == 200
        assert r.json() == {"ok": True}
