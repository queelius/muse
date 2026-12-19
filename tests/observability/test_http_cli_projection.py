"""Tests for 1-to-1 HTTP <-> OpenAPI <-> CLI observability projection."""
from __future__ import annotations

import json
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from typer.main import get_group
from typer.testing import CliRunner

from muse.cli import app as cli_app
from muse.core import config
from muse.observability.dashboard import build_dashboard_router
from muse.observability.events import event_to_row
from muse.observability.logs import LogHub
from muse.observability.spec import OBSERVABILITY_OPS
from muse.observability.store import TelemetryStore


def _make_app(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "telemetry")
    config.reset_config()
    store = TelemetryStore(tmp_path / "telemetry.db")
    now = time.time()
    store.insert_many([
        event_to_row(
            "request", now - 60,
            request_id="req-1", model_id="kokoro-82m", modality="audio/speech",
            cold=True, latency_ms=1200.0, load_ms=900.0, forward_ms=250.0,
            queued_ms=50.0, peak_vram_gb=1.8, status=200,
        ),
        event_to_row(
            "request", now - 30,
            request_id="req-2", model_id="kokoro-82m", modality="audio/speech",
            cold=False, latency_ms=200.0, load_ms=0.0, forward_ms=190.0,
            queued_ms=10.0, peak_vram_gb=1.9, status=500,
        ),
        event_to_row(
            "sample", now - 10,
            free_ram_gb=16.0, free_vram_gb=10.0, gpu_used_gb=2.0,
            loaded_count=1, in_flight_count=0,
        ),
    ])
    hub = LogHub()
    hub.append("kokoro-82m", "worker booted")
    hub.append("kokoro-82m", "model ready")
    state = SimpleNamespace(
        telemetry_store=store,
        log_hub=hub,
        director=SimpleNamespace(loaded={}, in_flight_loads=set(), eviction_policy="lru"),
        workers=[
            SimpleNamespace(
                port=9001, models=["kokoro-82m"], process=SimpleNamespace(pid=4321),
                last_spawn_at=time.monotonic() - 12.0, restart_count=0, status="running",
            ),
        ],
        node_id="frodo",
    )
    from muse.core.auth_middleware import AuthAdmissionMiddleware

    app = FastAPI()
    router = build_dashboard_router(state)
    app.add_middleware(AuthAdmissionMiddleware, tickets=router.tickets)
    app.include_router(router)
    return app, store


def test_openapi_matches_spec_and_cli_one_to_one(tmp_path, monkeypatch):
    """Every OperationSpec in OBSERVABILITY_OPS matches FastAPI OpenAPI and Typer CLI 1-to-1."""
    app, store = _make_app(tmp_path, monkeypatch)
    try:
        schema = app.openapi()
        root_group = get_group(cli_app)
        telemetry_group = root_group.commands["telemetry"]

        for op in OBSERVABILITY_OPS:
            path_item = schema["paths"].get(op.path)
            assert path_item is not None, f"missing OpenAPI path {op.path}"
            operation = path_item.get(op.method.lower())
            assert operation is not None, f"missing {op.method} on {op.path}"
            assert operation["operationId"] == op.operation_id

            # Browser-only ticket/header params are intentionally omitted from CLI spec.
            openapi_params = {
                p["name"]
                for p in operation.get("parameters", [])
                if p.get("in") in ("path", "query") and p["name"] != "ticket"
            }
            spec_params = {p.name for p in op.params}
            assert openapi_params == spec_params, (
                f"OpenAPI vs spec drift on {op.operation_id}: {openapi_params} != {spec_params}"
            )

            # Check corresponding CLI command exposes every spec param.
            if op.cli_path == ("status",):
                cmd = root_group.commands["status"]
            else:
                cmd = telemetry_group.commands[op.cli_path[1]]
            cli_param_names = {p.name for p in cmd.params}
            assert spec_params <= cli_param_names, (
                f"CLI vs spec drift on {op.operation_id}: missing {spec_params - cli_param_names}"
            )
    finally:
        store.close()


def test_projected_cli_roundtrips_against_live_http(tmp_path, monkeypatch):
    app, store = _make_app(tmp_path, monkeypatch)
    runner = CliRunner()
    transport = httpx.ASGITransport(app=app)
    real_client = httpx.Client

    # Route projected CLI httpx calls through an ASGI TestClient.
    def _PatchedClient(*args, **kwargs):
        return TestClient(app, base_url="http://frodo:8000")

    try:
        with patch("httpx.Client", _PatchedClient):
            # 1. muse status --json
            r = runner.invoke(cli_app, ["status", "--server", "http://frodo:8000", "--json"])
            assert r.exit_code == 0, r.output
            status_body = json.loads(r.output)
            assert status_body["node"] == "frodo"
            assert status_body["workers"][0]["pid"] == 4321

            # 2. muse telemetry report --window 24h --json
            r = runner.invoke(
                cli_app,
                ["telemetry", "report", "--window", "24h", "--server", "http://frodo:8000", "--json"],
            )
            assert r.exit_code == 0, r.output
            rep = json.loads(r.output)
            assert rep["window_seconds"] == 86400.0
            assert rep["rows"][0]["model_id"] == "kokoro-82m"

            # 3. muse telemetry traces --errors-only --model kokoro-82m --json
            r = runner.invoke(
                cli_app,
                [
                    "telemetry", "traces",
                    "--window", "1h", "--model", "kokoro-82m", "--errors-only",
                    "--server", "http://frodo:8000", "--json",
                ],
            )
            assert r.exit_code == 0, r.output
            tr = json.loads(r.output)
            assert [row["request_id"] for row in tr["rows"]] == ["req-2"]

            # 4. muse telemetry series --metric vram --window 1h
            r = runner.invoke(
                cli_app,
                ["telemetry", "series", "--metric", "vram", "--window", "1h", "--server", "http://frodo:8000"],
            )
            assert r.exit_code == 0, r.output
            assert "metric: vram" in r.output
            header = next(ln for ln in r.output.splitlines() if ln.startswith("t "))
            assert header.split() == ["t", "avg", "free", "used", "peak"]
            assert " UTC" in r.output or "-" in r.output.splitlines()[-1].split()[0]

            # 5. muse telemetry logs kokoro-82m --limit 1 --json
            r = runner.invoke(
                cli_app,
                ["telemetry", "logs", "kokoro-82m", "--limit", "1", "--server", "http://frodo:8000", "--json"],
            )
            assert r.exit_code == 0, r.output
            lg = json.loads(r.output)
            assert lg == {
                "model": "kokoro-82m",
                "log_key": "kokoro-82m",
                "lines": ["model ready"],
                "truncated": True,
            }

            # 6. muse telemetry snapshot <out.sqlite>
            snap_out = tmp_path / "out.sqlite"
            r = runner.invoke(
                cli_app,
                ["telemetry", "snapshot", str(snap_out), "--server", "http://frodo:8000"],
            )
            assert r.exit_code == 0, r.output
            assert snap_out.is_file()
            with sqlite3.connect(snap_out) as db:
                assert db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        store.close()
        _ = (transport, real_client)


def test_projected_cli_offline_fallback_matches_http_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    now = time.time()
    with TelemetryStore(tmp_path / "telemetry.db") as store:
        store.insert_many([event_to_row(
            "request", now - 20,
            request_id="offline-1", model_id="kokoro-82m", modality="audio/speech",
            cold=False, latency_ms=150.0, status=200,
        )])
    runner = CliRunner()
    r = runner.invoke(cli_app, ["telemetry", "report", "--window", "2h", "--offline", "--json"])
    assert r.exit_code == 0, r.output
    body = json.loads(r.output)
    assert body["window_seconds"] == 7200.0
    assert body["rows"][0]["model_id"] == "kokoro-82m"

    r = runner.invoke(cli_app, ["telemetry", "traces", "--request-id", "offline-1", "--offline", "--json"])
    assert r.exit_code == 0, r.output
    traces = json.loads(r.output)
    assert [row["request_id"] for row in traces["rows"]] == ["offline-1"]


def test_durable_profiles_persist_sync_and_project_to_cli(tmp_path, monkeypatch):
    from muse.observability.profiles import (
        load_profiles,
        record_probe_profile,
        record_request_observation,
        sync_profiles_from_sources,
    )

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()

    # Probe seeds baseline; live observations enrich with hot p50/p95 and solo VRAM.
    record_probe_profile(
        "qwen3-tts-0.6b-base",
        pool="cuda",
        load_seconds=16.4,
        weights_bytes=int(1.71 * (1024 ** 3)),
        peak_bytes=int(2.42 * (1024 ** 3)),
    )
    record_request_observation(
        model_id="qwen3-tts-0.6b-base",
        pool="cuda",
        status=200,
        cold=True,
        load_ms=62837.0,
        latency_ms=65453.0,
        peak_vram_gb=2.94,
        solo_gpu=True,
    )
    for ms in (637.0, 1033.0, 1406.0):
        record_request_observation(
            model_id="qwen3-tts-0.6b-base",
            pool="cuda",
            status=200,
            cold=False,
            forward_ms=ms,
            latency_ms=ms + 10.0,
            peak_vram_gb=2.94,
            solo_gpu=True,
        )

    profs = load_profiles(model="qwen3-tts-0.6b-base")
    cuda = profs["qwen3-tts-0.6b-base"]["cuda"]
    assert cuda["cold_load_ms"] == 62837.0
    assert cuda["hot_p50_ms"] == 1033.0
    assert cuda["actual_vram_gb"] == 2.94
    assert cuda["hot_samples"] == 3

    # Sync from telemetry.db preserves existing profiles and merges additional models.
    now = time.time()
    with TelemetryStore(tmp_path / "telemetry.db") as store:
        store.insert_many([
            event_to_row(
                "request", now - 10, request_id="r1", model_id="qwen3-asr-1.7b",
                modality="audio/transcription", pool="cuda", cold=False,
                forward_ms=2095.0, latency_ms=2106.0, peak_vram_gb=6.94, status=200,
            ),
        ])
        synced = sync_profiles_from_sources(catalog={}, telemetry_store=store)
    assert "qwen3-tts-0.6b-base" in synced
    assert synced["qwen3-asr-1.7b"]["cuda"]["hot_p50_ms"] == 2095.0

    # Projected CLI reads durable profiles cleanly offline.
    runner = CliRunner()
    r = runner.invoke(cli_app, ["telemetry", "profiles", "--offline", "--json"])
    assert r.exit_code == 0, r.output
    cli_profs = json.loads(r.output)["profiles"]
    assert "qwen3-tts-0.6b-base" in cli_profs
    assert "qwen3-asr-1.7b" in cli_profs
