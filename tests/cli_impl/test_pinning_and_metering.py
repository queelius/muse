"""Tests for X-Muse-* metering headers and server.inference_token."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from muse.cli_impl.gateway import _attach_metering_headers, build_gateway
from muse.core import config
from muse.observability.traces import RequestTrace


@pytest.fixture(autouse=True)
def _isolate_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.setenv("MUSE_CONFIG", str(tmp_path / "absent.yaml"))
    monkeypatch.delenv("MUSE_INFERENCE_TOKEN", raising=False)
    monkeypatch.delenv("MUSE_ADMIN_TRUSTED_CIDRS", raising=False)
    config.reset_config()
    yield
    config.reset_config()


def test_attach_metering_headers_buffered_and_streaming() -> None:
    trace = RequestTrace(request_id="req123", model_id="gliner-multi-pii", modality="text/extract")
    trace.note_load("gliner-multi-pii", 1.25)
    trace.mark_forward_start(100.0)
    trace.finish_forward(100.342)

    resp = JSONResponse({"ok": True})
    _attach_metering_headers(
        resp, model_id="gliner-multi-pii", modality="text/extract", trace=trace,
    )
    assert resp.headers["X-Muse-Request-Id"] == "req123"
    assert resp.headers["X-Muse-Model"] == "gliner-multi-pii"
    assert resp.headers["X-Muse-Modality"] == "text/extract"
    assert resp.headers["X-Muse-Cold"] == "true"
    assert resp.headers["X-Muse-Load-Ms"] == "1250.0"
    assert resp.headers["X-Muse-Forward-Ms"] == "342.0"
    assert "X-Muse-Stream" not in resp.headers

    stream = StreamingResponse(iter([b"chunk"]))
    _attach_metering_headers(
        stream, model_id="qwen", modality="chat/completion", trace=trace,
    )
    assert stream.headers["X-Muse-Stream"] == "true"
    assert "X-Muse-Forward-Ms" not in stream.headers


def test_inference_token_guards_proxy_when_set(monkeypatch) -> None:
    monkeypatch.setenv("MUSE_INFERENCE_TOKEN", "gw-secret-42")
    monkeypatch.setenv("MUSE_TELEMETRY_ENABLED", "false")
    config.reset_config()

    state = SimpleNamespace(
        workers=[],
        device="cpu",
        director=None,
        unservable={},
        concurrency_gate=None,
        lock=SimpleNamespace(__enter__=lambda s: s, __exit__=lambda s, *a: None),
        stop_event=None,
    )
    app = build_gateway(state=state)
    client = TestClient(app)

    # Missing bearer -> 401
    r1 = client.post("/v1/text/extract", json={"text": "hi"})
    assert r1.status_code == 401
    assert r1.json()["error"]["code"] == "missing_token"

    # Wrong bearer -> 403
    r2 = client.post(
        "/v1/text/extract",
        json={"text": "hi"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert r2.status_code == 403
    assert r2.json()["error"]["code"] == "invalid_token"

    # Correct bearer passes auth gate (reaches normal model routing, here 503 no_default_model)
    r3 = client.post(
        "/v1/text/extract",
        json={"text": "hi"},
        headers={"Authorization": "Bearer gw-secret-42"},
    )
    assert r3.status_code == 503
    assert r3.json()["error"]["code"] == "no_default_model"
