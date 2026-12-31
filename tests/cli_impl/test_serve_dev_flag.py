"""Unit tests for `muse serve --dev` no-auth local development mode."""
from __future__ import annotations

import os
from pathlib import Path

import click
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from muse.cli import _is_loopback_host, app
from muse.core import auth, config
from muse.core.auth_middleware import AuthAdmissionMiddleware


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.delenv("MUSE_CONFIG", raising=False)
    monkeypatch.delenv("MUSE_HOST", raising=False)
    monkeypatch.delenv("MUSE_PORT", raising=False)
    monkeypatch.delenv("MUSE_TOKEN", raising=False)
    monkeypatch.delenv("MUSE_ANONYMOUS_SCOPE", raising=False)
    monkeypatch.delenv("MUSE_AUTH_DB", raising=False)
    monkeypatch.delenv("MUSE_AUTH_TOKENS_FILE", raising=False)
    config.reset_config()
    auth.reset_policy_cache()
    yield
    config.reset_config()
    auth.reset_policy_cache()


def _make_admission_client() -> TestClient:
    """Build a minimal FastAPI app protected by the real AuthAdmissionMiddleware."""
    test_app = FastAPI()
    test_app.add_middleware(AuthAdmissionMiddleware)

    @test_app.get("/llms.txt")
    def _llms():
        return {"surface": "discovery"}

    @test_app.get("/status")
    def _status():
        return {"surface": "telemetry"}

    @test_app.post("/v1/audio/speech")
    def _speech():
        return {"surface": "inference"}

    @test_app.get("/v1/admin/config")
    def _admin_config():
        return {"surface": "admin"}

    return TestClient(test_app)


def test_serve_dev_sets_anonymous_scope_universal_without_mutating_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = tmp_path / "config.yaml"
    original_cfg = "auth:\n  anonymous_scope: none\n"
    cfg_file.write_text(original_cfg, encoding="utf-8")
    cfg_file.chmod(0o600)

    # Also verify --dev beats tokens.yaml anonymous restriction without touching it.
    tokens_file = tmp_path / "tokens.yaml"
    original_tokens = "anonymous: discovery\n"
    tokens_file.write_text(original_tokens, encoding="utf-8")
    tokens_file.chmod(0o600)

    observed: dict[str, object] = {}

    def _fake_run_serve(*, host: str, port: int, device: str) -> int:
        observed["host"] = host
        observed["port"] = port
        observed["scope_before_reset"] = config.get("auth.anonymous_scope")
        observed["source"] = config.source("auth.anonymous_scope")

        # Simulate admin `config show` calling reset_config() mid-process.
        config.reset_config()
        observed["scope_after_reset"] = config.get("auth.anonymous_scope")

        policy = auth.load_policy()
        observed["is_universal"] = policy.anonymous_scope.is_universal()

        client = _make_admission_client()
        observed["statuses"] = {
            "discovery": client.get("/llms.txt").status_code,
            "telemetry": client.get("/status").status_code,
            "inference": client.post("/v1/audio/speech").status_code,
            "admin": client.get("/v1/admin/config").status_code,
        }
        return 0

    monkeypatch.setattr("muse.cli_impl.serve.run_serve", _fake_run_serve)

    result = CliRunner().invoke(app, ["serve", "--dev"])
    assert result.exit_code == 0, result.output

    assert observed["host"] == "127.0.0.1"
    assert observed["port"] == 6873
    assert observed["scope_before_reset"] == "*"
    assert observed["scope_after_reset"] == "*"
    assert observed["source"] == "override"
    assert observed["is_universal"] is True
    assert observed["statuses"] == {
        "discovery": 200,
        "telemetry": 200,
        "inference": 200,
        "admin": 200,
    }

    # On-disk config.yaml, tokens.yaml, and process env must be untouched.
    assert cfg_file.read_text(encoding="utf-8") == original_cfg
    assert tokens_file.read_text(encoding="utf-8") == original_tokens
    assert "MUSE_ANONYMOUS_SCOPE" not in os.environ

    # Process override is cleanly restored when serve exits.
    assert config.get("auth.anonymous_scope") == "none"
    assert not auth.load_policy().anonymous_scope.is_universal()


def test_serve_dev_does_not_create_config_yaml_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = tmp_path / "config.yaml"
    assert not cfg_file.exists()

    monkeypatch.setattr("muse.cli_impl.serve.run_serve", lambda **kw: 0)

    result = CliRunner().invoke(app, ["serve", "--dev"])
    assert result.exit_code == 0, result.output
    assert not cfg_file.exists()


def test_serve_without_dev_remains_closed_by_default(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    observed: dict[str, object] = {}

    def _fake_run_serve(*, host: str, port: int, device: str) -> int:
        observed["host"] = host
        observed["port"] = port
        observed["scope"] = config.get("auth.anonymous_scope")
        policy = auth.load_policy()
        observed["is_empty"] = policy.anonymous_scope.is_empty()

        client = _make_admission_client()
        observed["statuses"] = {
            "discovery": client.get("/llms.txt").status_code,
            "telemetry": client.get("/status").status_code,
            "inference": client.post("/v1/audio/speech").status_code,
            "admin": client.get("/v1/admin/config").status_code,
        }
        return 0

    monkeypatch.setattr("muse.cli_impl.serve.run_serve", _fake_run_serve)

    with caplog.at_level("WARNING", logger="muse"):
        result = CliRunner().invoke(app, ["serve"])
    assert result.exit_code == 0, result.output

    assert observed["host"] == "127.0.0.1"
    assert observed["port"] == 6873
    assert observed["scope"] == "none"
    assert observed["is_empty"] is True
    assert observed["statuses"] == {
        "discovery": 503,
        "telemetry": 503,
        "inference": 503,
        "admin": 503,
    }
    assert any("no configured tokens" in rec.message for rec in caplog.records)
    assert not any("--dev mode enabled" in rec.message for rec in caplog.records)


def test_serve_dev_logs_warning_banner_on_loopback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("muse.cli_impl.serve.run_serve", lambda **kw: 0)

    with caplog.at_level("WARNING", logger="muse"):
        result = CliRunner().invoke(app, ["serve", "--dev"])
    assert result.exit_code == 0, result.output

    messages = "\n".join(rec.message for rec in caplog.records)
    assert "--dev mode enabled" in messages
    assert "auth.anonymous_scope=*" in messages
    assert "127.0.0.1:6873" in messages
    assert "NON-LOOPBACK" not in messages
    assert "no configured tokens" not in messages


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.50", "example.local"])
def test_serve_dev_logs_extra_loud_warning_on_non_loopback(
    host: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("muse.cli_impl.serve.run_serve", lambda **kw: 0)

    with caplog.at_level("WARNING", logger="muse"):
        result = CliRunner().invoke(app, ["serve", "--dev", "--host", host])
    assert result.exit_code == 0, result.output

    messages = "\n".join(rec.message for rec in caplog.records)
    assert "DANGER" in messages
    assert "NON-LOOPBACK" in messages
    assert "auth.anonymous_scope=*" in messages
    assert f"{host}:6873" in messages


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("::1", True),
        ("[::1]", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("api.localhost", True),
        ("0.0.0.0", False),
        ("::", False),
        ("[::]", False),
        ("192.168.0.238", False),
        ("example.com", False),
    ],
)
def test_is_loopback_host(host: str, expected: bool) -> None:
    assert _is_loopback_host(host) is expected


def test_serve_cli_help_documents_dev_flag() -> None:
    result = CliRunner().invoke(app, ["serve", "--help"])
    assert result.exit_code == 0, result.output
    # GitHub Actions makes Typer color its help, which splits option names.
    output = click.unstyle(result.output)
    assert "--dev" in output
    assert "auth.anonymous_scope=*" in output
