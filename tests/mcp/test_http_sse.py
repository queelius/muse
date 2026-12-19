"""Tests for muse.mcp.server HTTP+SSE mode.

Smoke-test that build_http_app builds a Starlette app with the /mcp
mount in place. Also covers the bearer-token auth middleware added in
v0.45.6.
"""
from __future__ import annotations

import asyncio

import pytest
from starlette.testclient import TestClient

from muse.mcp.client import MuseClient
from muse.mcp.server import MCPServer


pytest.importorskip(
    "mcp.server.streamable_http_manager",
    reason="mcp SDK without streamable HTTP support",
)
pytest.importorskip("uvicorn")
pytest.importorskip("starlette")


@pytest.fixture
def server(monkeypatch):
    monkeypatch.delenv("MUSE_SERVER", raising=False)
    monkeypatch.delenv("MUSE_ADMIN_TOKEN", raising=False)
    client = MuseClient(server_url="http://test.example.com", admin_token="t")
    return MCPServer(client=client)


class TestBuildHttpApp:
    def test_build_returns_starlette_app(self, server):
        app = server.build_http_app(admin_token="test-token")
        from starlette.applications import Starlette
        assert isinstance(app, Starlette)

    def test_route_mount_at_mcp(self, server):
        app = server.build_http_app(admin_token="test-token")
        # Starlette routes are reachable via app.routes
        paths = [getattr(r, "path", None) for r in app.routes]
        assert "/mcp" in paths

    def test_filter_admin_propagates_to_app(self, server):  # noqa: ARG002
        client = MuseClient(server_url="http://x")
        srv = MCPServer(client=client, filter_kind="admin")
        app = srv.build_http_app(admin_token="test-token")
        from starlette.applications import Starlette
        assert isinstance(app, Starlette)


class TestRunHttpGracefulShutdown:
    """run_http must build its uvicorn.Config with a BOUNDED
    timeout_graceful_shutdown so `muse mcp --http` releases its port on
    Ctrl-C instead of hanging forever on a lingering SSE connection (the
    same port-binding bug fixed for `muse serve` / `muse _worker`)."""

    def test_config_has_bounded_graceful_shutdown(self, server, monkeypatch):
        import uvicorn

        from muse.cli_impl.serve_util import shutdown_grace_seconds

        captured = {}

        class _FakeServer:
            def __init__(self, config):
                self.config = config

            async def serve(self):
                return None

        def _spy_config(app, **kwargs):
            captured.update(kwargs)
            return object()

        monkeypatch.setattr(uvicorn, "Config", _spy_config)
        monkeypatch.setattr(uvicorn, "Server", _FakeServer)

        asyncio.run(
            server.run_http(host="127.0.0.1", port=8099, admin_token="test-token")
        )

        assert captured.get("timeout_graceful_shutdown") == shutdown_grace_seconds()
        assert captured["timeout_graceful_shutdown"] is not None


class TestHttpAuth:
    """Bearer-token middleware for the MCP HTTP transport."""

    @pytest.fixture
    def mcp_server(self, monkeypatch):
        monkeypatch.delenv("MUSE_ADMIN_TOKEN", raising=False)
        client = MuseClient(server_url="http://unused.example.com")
        return MCPServer(client=client)

    @pytest.mark.parametrize("token", [None, "", "   \n"])
    def test_no_token_configured_refuses_startup(self, mcp_server, monkeypatch, token):
        """HTTP mode refuses to start without a configured token."""
        monkeypatch.delenv("MUSE_ADMIN_TOKEN", raising=False)
        with pytest.raises(RuntimeError, match="requires an admin token"):
            mcp_server.build_http_app(admin_token=token)
        with pytest.raises(RuntimeError, match="requires an admin token"):
            asyncio.run(mcp_server.run_http(host="127.0.0.1", port=8099, admin_token=token))

    def test_missing_token_header_returns_401(self, mcp_server):
        """When a token is configured, missing Authorization header -> 401."""
        app = mcp_server.build_http_app(admin_token="super-secret")
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            resp = client.get("/mcp")
        assert resp.status_code == 401
        body = resp.json()
        assert body["error"]["code"] == "missing_token"

    def test_wrong_token_returns_403(self, mcp_server):
        """Wrong bearer token -> 403."""
        app = mcp_server.build_http_app(admin_token="correct-token")
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            resp = client.get("/mcp", headers={"Authorization": "Bearer wrong-token"})
        assert resp.status_code == 403
        body = resp.json()
        assert body["error"]["code"] == "invalid_token"

    def test_non_ascii_bearer_returns_403_not_500(self, mcp_server):
        app = mcp_server.build_http_app(admin_token="correct-token")
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            resp = client.get("/mcp", headers={b"authorization": b"Bearer caf\xe9"})
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "invalid_token"

    def test_bearer_scheme_is_case_insensitive(self, mcp_server):
        """The shared muse.admin.auth.check_bearer matches the scheme
        case-insensitively (RFC 7235), like the admin API."""
        app = mcp_server.build_http_app(admin_token="correct-token")
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            resp = client.get("/mcp", headers={"Authorization": "bearer correct-token"})
        assert resp.status_code not in (401, 403, 421)

    def test_uses_the_shared_bearer_check(self, mcp_server, monkeypatch):
        import muse.admin.auth as admin_auth

        calls = []
        real = admin_auth.check_bearer

        def spy(*a, **kw):
            calls.append(kw.get("expected"))
            return real(*a, **kw)

        monkeypatch.setattr(admin_auth, "check_bearer", spy)
        app = mcp_server.build_http_app(admin_token="correct-token")
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            client.get("/mcp", headers={"Authorization": "Bearer wrong"})
        assert calls == ["correct-token"]

    def test_configured_token_is_trimmed_like_admin_auth(self, mcp_server):
        app = mcp_server.build_http_app(admin_token=" correct-token\n")
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            resp = client.get("/mcp", headers={"Authorization": "Bearer correct-token"})
        assert resp.status_code not in (401, 403, 421, 500)

    def test_correct_token_passes_through(self, mcp_server):
        """Correct bearer token passes the middleware (MCP layer responds)."""
        token = "my-valid-token"
        app = mcp_server.build_http_app(admin_token=token)
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            resp = client.get(
                "/mcp", headers={"Authorization": f"Bearer {token}"},
            )
        # Middleware passed; Starlette/MCP may 4xx for a bad MCP GET,
        # but must NOT be 401, 403, or 421.
        assert resp.status_code not in (401, 403, 421)

    def test_token_from_env_var(self, mcp_server, monkeypatch):
        """MUSE_ADMIN_TOKEN env var is honored when no explicit token is passed."""
        monkeypatch.setenv("MUSE_ADMIN_TOKEN", "env-token")
        app = mcp_server.build_http_app()  # no explicit token
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            # No header -> 401
            resp = client.get("/mcp")
        assert resp.status_code == 401

    def test_token_never_echoed_in_error_body(self, mcp_server):
        """The configured token must never appear in any error response body."""
        secret_token = "very-secret-abc123"
        app = mcp_server.build_http_app(admin_token=secret_token)
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            resp1 = client.get("/mcp")  # missing header -> 401
            resp2 = client.get(
                "/mcp", headers={"Authorization": "Bearer wrong"},
            )  # wrong token -> 403
        for resp in (resp1, resp2):
            assert secret_token not in resp.text, (
                f"token leaked in {resp.status_code} response body"
            )


class TestHttpTransportSecurity:
    """DNS-rebinding Host/Origin validation on the MCP HTTP session manager."""

    @pytest.fixture
    def mcp_server(self, monkeypatch):
        monkeypatch.delenv("MUSE_ADMIN_TOKEN", raising=False)
        client = MuseClient(server_url="http://unused.example.com")
        return MCPServer(client=client)

    def test_rejects_untrusted_host_and_origin(self, mcp_server):
        token = "sec-token"
        app = mcp_server.build_http_app(admin_token=token)
        headers = {"Authorization": f"Bearer {token}"}
        with TestClient(app, base_url="http://127.0.0.1:8088", raise_server_exceptions=False) as client:
            bad_host = client.get("/mcp/", headers={**headers, "Host": "evil.example"})
            bad_origin = client.get(
                "/mcp/",
                headers={**headers, "Origin": "http://evil.example"},
            )
            good_loopback = client.get(
                "/mcp/",
                headers={**headers, "Origin": "http://localhost:3000"},
            )
        assert bad_host.status_code == 421
        assert bad_origin.status_code == 403
        assert good_loopback.status_code not in (401, 403, 421)

    def test_configured_host_allowlisted_but_wildcard_bind_is_not(self, mcp_server):
        token = "sec-token"
        headers = {"Authorization": f"Bearer {token}"}

        custom_app = mcp_server.build_http_app(admin_token=token, host="muse.internal")
        with TestClient(custom_app, base_url="http://muse.internal:8088", raise_server_exceptions=False) as client:
            allowed = client.get("/mcp/", headers=headers)
            rejected = client.get("/mcp/", headers={**headers, "Host": "evil.example:8088"})
        assert allowed.status_code not in (401, 403, 421)
        assert rejected.status_code == 421

        wildcard_app = mcp_server.build_http_app(admin_token=token, host="0.0.0.0")
        with TestClient(wildcard_app, base_url="http://0.0.0.0:8088", raise_server_exceptions=False) as client:
            wildcard_host = client.get("/mcp/", headers=headers)
        assert wildcard_host.status_code == 421
