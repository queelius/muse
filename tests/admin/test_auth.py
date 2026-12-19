"""Tests for admin admission (Design S3) and fastapi-free check_bearer."""
from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from muse.admin.auth import ADMIN_TOKEN_ENV
from muse.admin.errors import install_admin_error_handler
from muse.core import config
from muse.core.auth import classify_endpoint, load_policy, reset_policy_cache
from muse.core.auth_middleware import AuthAdmissionMiddleware, require_admitted_principal


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Never let auth tests read the operator's real Muse configuration."""
    monkeypatch.setenv("MUSE_CONFIG", str(tmp_path / "absent-config.yaml"))
    config.reset_config()
    reset_policy_cache()
    try:
        yield
    finally:
        config.reset_config()
        reset_policy_cache()


@pytest.fixture
def app():
    app = FastAPI()
    app.add_middleware(AuthAdmissionMiddleware)

    @app.get("/v1/admin/jobs", dependencies=[Depends(require_admitted_principal)])
    def protected():
        return {"ok": True}

    install_admin_error_handler(app)
    return app


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


class TestAdminAdmission:
    def test_no_token_configured_returns_503(self, client, monkeypatch):
        monkeypatch.delenv(ADMIN_TOKEN_ENV, raising=False)
        r = client.get("/v1/admin/jobs")
        assert r.status_code == 503
        body = r.json()
        assert body["error"]["code"] == "admin_disabled"
        assert body["error"]["type"] == "server_error"
        assert body["error"]["retryable"] is False

    def test_no_token_configured_even_with_bearer_returns_503(self, client, monkeypatch):
        monkeypatch.delenv(ADMIN_TOKEN_ENV, raising=False)
        r = client.get("/v1/admin/jobs", headers={"Authorization": "Bearer anything"})
        assert r.status_code == 503

    def test_token_set_no_header_returns_401(self, client, monkeypatch):
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "secret")
        r = client.get("/v1/admin/jobs")
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"
        assert r.json()["error"]["type"] == "invalid_request_error"

    def test_token_set_malformed_header_returns_401(self, client, monkeypatch):
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "secret")
        r = client.get("/v1/admin/jobs", headers={"Authorization": "Token secret"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "missing_token"

    def test_token_set_wrong_bearer_returns_403_without_echoing_secret(self, client, monkeypatch):
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "ultra-secret-12345")
        r = client.get("/v1/admin/jobs", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "invalid_token"
        assert "ultra-secret-12345" not in r.text

    def test_token_set_correct_bearer_and_trailing_newline_pass(self, client, monkeypatch):
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "secret\n")
        r = client.get("/v1/admin/jobs", headers={"Authorization": "Bearer secret"})
        assert r.status_code == 200
        assert r.json() == {"ok": True}

    def test_whitespace_only_token_treated_as_disabled(self, client, monkeypatch):
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "   ")
        r = client.get("/v1/admin/jobs", headers={"Authorization": "Bearer    "})
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "admin_disabled"

    def test_non_ascii_bearer_and_env_token_return_403_not_500(self, monkeypatch):
        ep = classify_endpoint("GET", "/v1/admin/jobs")
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "secret")
        decision = load_policy().authorize(ep, "Bearer café")
        assert (decision.status, decision.code) == (403, "invalid_token")

        monkeypatch.setenv(ADMIN_TOKEN_ENV, "sécret")
        decision2 = load_policy().authorize(ep, "Bearer wrong")
        assert (decision2.status, decision2.code) == (403, "invalid_token")

    def test_token_uses_constant_time_compare(self, client, monkeypatch):
        from muse.core import auth as auth_mod

        monkeypatch.setenv(ADMIN_TOKEN_ENV, "secret-correct")
        calls: list[tuple[bytes, bytes]] = []
        original = auth_mod.secrets.compare_digest

        def spy(a, b):
            calls.append((a, b))
            return original(a, b)

        monkeypatch.setattr(auth_mod.secrets, "compare_digest", spy)
        r = client.get("/v1/admin/jobs", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 403
        assert calls
        assert all(
            isinstance(a, bytes) and isinstance(b, bytes) and a.startswith(b"sha256:")
            for a, b in calls
        )

    def test_admin_token_from_config_file_unlocks(self, client, tmp_path, monkeypatch):
        monkeypatch.delenv(ADMIN_TOKEN_ENV, raising=False)
        config_file = tmp_path / "config.yaml"
        config_file.write_text("admin:\n  token: sekret\n")
        monkeypatch.setenv("MUSE_CONFIG", str(config_file))
        config.reset_config()

        assert client.get("/v1/admin/jobs", headers={"Authorization": "Bearer sekret"}).status_code == 200
        assert client.get("/v1/admin/jobs", headers={"Authorization": "Bearer wrong"}).status_code == 403

        blank_file = tmp_path / "blank.yaml"
        blank_file.write_text("admin:\n  token:\n")
        monkeypatch.setenv("MUSE_CONFIG", str(blank_file))
        config.reset_config()
        r = client.get("/v1/admin/jobs", headers={"Authorization": "Bearer anything"})
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "admin_disabled"

    def test_route_fails_closed_without_admission_middleware(self, monkeypatch):
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "secret")
        unwrapped = FastAPI()

        @unwrapped.get("/v1/admin/jobs", dependencies=[Depends(require_admitted_principal)])
        def protected():
            return {"ok": True}

        install_admin_error_handler(unwrapped)
        r = TestClient(unwrapped).get("/v1/admin/jobs", headers={"Authorization": "Bearer secret"})
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "insufficient_scope"


class TestCheckBearer:
    """The shared, fastapi-free bearer check used by MCP HTTP transport."""

    @pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER", "bEaReR"])
    def test_scheme_is_case_insensitive(self, client, monkeypatch, scheme):
        monkeypatch.setenv(ADMIN_TOKEN_ENV, "secret")
        r = client.get("/v1/admin/jobs", headers={"Authorization": f"{scheme} secret"})
        assert r.status_code == 200

    def test_pure_helper_raises_typed_errors(self):
        from muse.admin.auth import BearerAuthError, check_bearer

        kwargs = dict(closed_code="c", closed_message="closed", invalid_message="bad")
        cases = [
            ("  \n", "Bearer x", 503, "c"),
            ("tok", None, 401, "missing_token"),
            ("tok", "Basic tok", 401, "missing_token"),
            ("tok", "Bearertok", 401, "missing_token"),
            ("tok", "Bearer nope", 403, "invalid_token"),
        ]
        for expected, header, status, code in cases:
            with pytest.raises(BearerAuthError) as exc:
                check_bearer(header, expected=expected, **kwargs)
            assert (exc.value.status, exc.value.code) == (status, code)
        assert check_bearer("bearer tok", expected="tok\n", **kwargs) is None

    def test_pure_helper_imports_without_fastapi(self):
        import subprocess
        import sys

        code = (
            "import sys; sys.modules['fastapi'] = None\n"
            "from muse.admin.auth import check_bearer\n"
            "check_bearer('Bearer t', expected='t', closed_code='c',"
            " closed_message='m', invalid_message='i')\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
