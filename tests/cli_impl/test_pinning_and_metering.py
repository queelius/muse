"""Tests for model pinning, X-Muse-* metering headers, and server.inference_token."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from muse.cli_impl.gateway import _attach_metering_headers, build_gateway
from muse.cli_impl.idle_sweeper import IdleSweeper
from muse.cli_impl.load_director import LoadDirector, LoadEntry
from muse.core import config
from muse.core.catalog import _write_catalog, is_pinned, set_pinned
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


def test_catalog_pin_and_unpin() -> None:
    _write_catalog({"m1": {"modality": "text/extract", "enabled": True}})
    assert is_pinned("m1") is False
    set_pinned("m1", True)
    assert is_pinned("m1") is True
    set_pinned("m1", False)
    assert is_pinned("m1") is False
    with pytest.raises(KeyError):
        set_pinned("missing", True)


def test_director_and_sweeper_never_evict_pinned_model() -> None:
    disabled: list[str] = []
    # 8 GB free total, 1 GB GPU headroom -> 7 GB available; pinned model uses 4 GB.
    # Incoming model needs 6 GB; pinned model MUST NOT be evicted -> 503.
    probe = SimpleNamespace(gpu_free_gb=lambda: 2.0, cpu_free_gb=lambda: 8.0)
    director = LoadDirector(
        enable_fn=lambda mid: 9001,
        disable_fn=lambda mid: disabled.append(mid),
        memory_probe=probe,
        gpu_headroom_gb=1.0,
        cpu_headroom_gb=1.0,
    )
    old_ts = time.monotonic() - 3600.0
    director.loaded["pinned-m"] = LoadEntry(
        model_id="pinned-m",
        worker_port=9001,
        memory_gb=4.0,
        refcount=0,
        last_touched_at=old_ts,
        loaded_at=old_ts,
        pool="cuda",
        pinned=True,
    )
    director.loaded["unpinned-m"] = LoadEntry(
        model_id="unpinned-m",
        worker_port=9002,
        memory_gb=2.0,
        refcount=0,
        last_touched_at=old_ts + 10.0,  # newer than pinned-m, but unpinned!
        loaded_at=old_ts + 10.0,
        pool="cuda",
        pinned=False,
    )

    # 1. IdleSweeper must skip pinned-m and evict only unpinned-m.
    sweeper = IdleSweeper(
        director=director,
        catalog_lookup=lambda mid: {"capabilities": {"idle_timeout_seconds": 60}},
        default_idle_timeout_seconds=60.0,
    )
    evicted = sweeper.tick()
    assert evicted == ["unpinned-m"]
    assert "pinned-m" in director.loaded
    assert "unpinned-m" not in director.loaded

    # 2. OOM-recovery sibling eviction must skip pinned-m.
    assert director.evict_one_idle_sibling("other", pool="cuda") is None
    assert "pinned-m" in director.loaded

    # 3. Direct begin_idle_eviction refuses pinned-m.
    claim = director.begin_idle_eviction(
        "pinned-m",
        expected_entry=director.loaded["pinned-m"],
        idle_before=time.monotonic(),
        reason="idle_timeout:60s",
    )
    assert claim is None

    # 4. Pressure eviction refuses pinned-m and raises 503 instead of kicking it out.
    from muse.admin.operations import OperationError

    with pytest.raises(OperationError) as exc_info:
        director.acquire(
            "big-model",
            manifest={"capabilities": {"device": "cuda", "memory_gb": 5.0}},
        )
    assert exc_info.value.status == 503
    assert "pinned-m" in director.loaded
    assert "pinned-m" not in disabled

    # 5. Live unpin allows subsequent idle eviction cleanly.
    assert director.set_pinned("pinned-m", False) is True
    assert sweeper.tick() == ["pinned-m"]
    assert "pinned-m" not in director.loaded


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
