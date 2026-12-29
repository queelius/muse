"""Tests for Task 10: gateway request-telemetry recording + dashboard mount.

Two things land here:

  1. Every forwarded request (director-driven path) records one
     `request` telemetry event via `muse.cli_impl.gateway.record`, timed
     around the forward, with the modality derived structurally from
     the request path (no hardcoded per-route lookup table).
  2. `build_gateway` mounts the dashboard router
     (`GET /dashboard` -> 200) whenever `telemetry.enabled` is true AND
     a SupervisorState is passed; the legacy static-routes mode
     (state=None) has no supervisor to serve telemetry from, so it is
     not mounted there.

Reuses the existing director-path test harness from test_gateway_lazy.py
(`_make_state_with_director`, `_patch_get_manifest`, `_wire_async_client_json`)
rather than inventing a new one.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from muse.cli_impl.gateway import build_gateway
from muse.core import config
from muse.core.auth import reset_policy_cache
from tests.cli_impl.test_gateway_lazy import (
    _make_state_with_director,
    _manifest,
    _patch_get_manifest,
    _wire_async_client_json,
)

_CHAT_MANIFEST = _manifest(modality="chat/completion")


@pytest.fixture(autouse=True)
def _reset_gateway_config():
    config.reset_config()
    yield
    config.reset_config()


def _capture_records(monkeypatch) -> list[tuple[str, dict]]:
    captured: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "muse.cli_impl.gateway.record",
        lambda event_type, **fields: captured.append((event_type, fields)),
    )
    return captured


class TestRequestTelemetry:
    def test_forwarded_request_records_one_request_event(self, monkeypatch):
        captured = _capture_records(monkeypatch)
        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state))

        with _patch_get_manifest(manifest=_CHAT_MANIFEST), \
             patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_cls:
            _wire_async_client_json(mock_cls, response_status=200)
            r = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": []},
            )

        assert r.status_code == 200
        request_events = [c for c in captured if c[0] == "request"]
        assert len(request_events) == 1
        _, fields = request_events[0]
        assert fields["model_id"] == "fake-model"
        assert isinstance(fields["latency_ms"], (int, float))
        assert fields["latency_ms"] >= 0
        assert fields["status"] == r.status_code
        assert fields["stream"] is False
        assert fields["modality"] == "chat/completions"
        assert isinstance(fields["queued_ms"], float)
        assert isinstance(fields["request_id"], str) and fields["request_id"]
        assert fields["cold"] is False
        assert fields["latency_ms"] >= fields["forward_ms"]
        assert fields["load_ms"] == 0.0
        assert fields["evicted_models"] == "[]"

    def test_streamed_request_records_stream_true(self, monkeypatch):
        captured: list[tuple[str, dict]] = []
        monkeypatch.setattr(
            "muse.cli_impl.gateway.record",
            lambda event_type, **fields: captured.append((event_type, fields)),
        )
        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state))

        with _patch_get_manifest(manifest=_CHAT_MANIFEST), \
             patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_cls:
            mock_client = _wire_async_client_json(
                mock_cls, response_content_type="text/event-stream",
            )
            response = mock_client.stream.return_value.__aenter__.return_value

            async def aiter_raw():
                yield b"data: hi\n\n"

            response.aiter_raw = aiter_raw
            r = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": [], "stream": True},
            )

        assert r.status_code == 200
        assert r.content == b"data: hi\n\n"
        [(kind, fields)] = captured
        assert kind == "request"
        assert fields["stream"] is True
        assert fields["status"] == 200
        assert {"model_id", "modality", "latency_ms", "queued_ms"} <= fields.keys()
        state.director.release.assert_called_once_with("fake-model")

    def test_record_failure_never_breaks_the_forward(self, monkeypatch):
        """record() raising must not propagate: telemetry is fire-and-forget."""
        def _boom(event_type: str, **fields) -> None:
            raise RuntimeError("telemetry backend exploded")

        monkeypatch.setattr("muse.cli_impl.gateway.record", _boom)

        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state))

        with _patch_get_manifest(), \
             patch("muse.cli_impl.gateway.httpx.AsyncClient") as mock_cls:
            _wire_async_client_json(mock_cls, response_status=200)
            r = client.post(
                "/v1/audio/speech",
                json={"input": "hi", "model": "fake-model"},
            )

        assert r.status_code == 200

    def test_cold_annotation_crosses_asyncio_to_thread_context(self, monkeypatch, caplog):
        from muse.observability.traces import note_model_eviction, note_model_load

        caplog.set_level("DEBUG", logger="muse.cli_impl.gateway")
        captured = _capture_records(monkeypatch)
        state = _make_state_with_director(acquire_port=9001)

        def acquire(model_id, *, manifest):
            # gateway invokes this through asyncio.to_thread; ContextVar
            # propagation is what links these notes to the outer request.
            note_model_eviction("old-model")
            note_model_load(model_id, 0.5)
            return 9001

        state.director.acquire.side_effect = acquire
        client = TestClient(build_gateway(state=state))
        with _patch_get_manifest(), patch(
            "muse.cli_impl.gateway.httpx.AsyncClient"
        ) as mock_cls:
            _wire_async_client_json(mock_cls, response_status=200)
            response = client.post(
                "/v1/audio/speech",
                json={"input": "private speech content", "model": "fake-model"},
            )

        assert response.status_code == 200
        fields = [fields for event, fields in captured if event == "request"][0]
        assert fields["cold"] is True
        assert fields["load_ms"] == 500.0
        assert fields["evicted_models"] == '["old-model"]'
        assert "model=fake-model" in caplog.text
        assert "load=500.0ms" in caplog.text
        assert fields["request_id"] in caplog.text
        assert "private speech content" not in caplog.text

    def test_stream_trace_finishes_after_the_response_body(self, monkeypatch):
        captured = _capture_records(monkeypatch)
        chunks_seen = []
        finish_at = []
        state = _make_state_with_director(acquire_port=9001)

        class Tracker:
            def begin(self, request_id):
                self.request_id = request_id

            def finish(self, request_id):
                assert request_id == self.request_id
                finish_at.append(len(chunks_seen))
                return 5.5

        state.telemetry_vram_tracker = Tracker()
        client = TestClient(build_gateway(state=state))
        chunks = [b"data: one\n\n", b"event: done\ndata: \n\n"]
        with _patch_get_manifest(manifest=_CHAT_MANIFEST), patch(
            "muse.cli_impl.gateway.httpx.AsyncClient"
        ) as mock_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.headers = {"content-type": "text/event-stream"}

            async def aiter_raw():
                for chunk in chunks:
                    chunks_seen.append(chunk)
                    yield chunk

            mock_response.aiter_raw = aiter_raw
            stream_ctx = MagicMock()
            stream_ctx.__aenter__ = AsyncMock(return_value=mock_response)
            stream_ctx.__aexit__ = AsyncMock(return_value=None)
            mock_client.stream.return_value = stream_ctx
            mock_cls.return_value = mock_client

            response = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": [], "stream": True},
            )

        assert response.status_code == 200
        assert finish_at == [len(chunks)]
        fields = [fields for event, fields in captured if event == "request"][0]
        assert fields["stream"] is True
        assert fields["peak_vram_gb"] == 5.5

    def test_multi_gpu_solo_card_profile_uses_own_card_vram_not_sum(self, monkeypatch, tmp_path):
        """High #4: solo model on cuda:1 records cuda:1's VRAM, not cuda:0+cuda:1."""
        from muse.cli_impl.load_director import LoadEntry
        from muse.observability.profiles import load_profiles, record_request_observations
        from muse.observability.sampler import VramTracker

        captured = _capture_records(monkeypatch)
        state = _make_state_with_director(acquire_port=9002)
        state.director.loaded = {
            "model-a": LoadEntry(
                model_id="model-a", worker_port=9001, memory_gb=18.0,
                refcount=0, last_touched_at=0.0, loaded_at=0.0, pool="cuda:0",
            ),
            "fake-model": LoadEntry(
                model_id="fake-model", worker_port=9002, memory_gb=4.0,
                refcount=0, last_touched_at=0.0, loaded_at=0.0, pool="cuda:1",
            ),
        }
        tracker = VramTracker()
        state.telemetry_vram_tracker = tracker

        # Simulate a sampler tick occurring during the request (cuda:0=18GB, cuda:1=4GB, sum=22GB).
        orig_begin = tracker.begin

        def begin_and_sample(request_id):
            orig_begin(request_id)
            tracker.observe(22.0, per_pool={"cuda:0": 18.0, "cuda:1": 4.0})

        monkeypatch.setattr(tracker, "begin", begin_and_sample)

        client = TestClient(build_gateway(state=state))
        with _patch_get_manifest(manifest=_CHAT_MANIFEST), patch(
            "muse.cli_impl.gateway.httpx.AsyncClient"
        ) as mock_cls:
            _wire_async_client_json(mock_cls, response_status=200)
            response = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": []},
            )

        assert response.status_code == 200
        req_fields = [fields for event, fields in captured if event == "request"][0]
        assert req_fields["pool"] == "cuda:1"
        assert req_fields["solo_gpu"] is True
        assert req_fields["peak_vram_gb"] == 4.0

        prof_path = tmp_path / "model-profiles.json"
        record_request_observations([{"type": "request", **req_fields}], path=prof_path)
        prof = load_profiles(path=prof_path)["fake-model"]["cuda"]
        assert prof["actual_vram_gb"] == 4.0
        assert prof["peak_vram_gb"] == 4.0

    def test_disabled_telemetry_still_meters_without_sampling_or_recording(self, monkeypatch):
        monkeypatch.setenv("MUSE_TELEMETRY_ENABLED", "false")
        config.reset_config()
        captured = _capture_records(monkeypatch)
        monkeypatch.setattr("muse.cli_impl.gateway._start_vram_tracking",
                            lambda *_: pytest.fail("unexpected sampling"))
        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state))
        with _patch_get_manifest(manifest=_CHAT_MANIFEST), patch(
            "muse.cli_impl.gateway.httpx.AsyncClient"
        ) as mock_cls:
            _wire_async_client_json(mock_cls, response_status=200)
            response = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": []},
            )
        assert response.status_code == 200

        assert not captured
        assert float(response.headers["X-Muse-Forward-Ms"]) >= 0

    def test_worker_timeout_records_forward_ms(self, monkeypatch):
        import time
        import httpx

        captured = _capture_records(monkeypatch)
        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state))

        with _patch_get_manifest(manifest=_CHAT_MANIFEST), patch(
            "muse.cli_impl.gateway.httpx.AsyncClient"
        ) as mock_cls:
            mock_client = MagicMock()
            mock_client.aclose = AsyncMock()
            stream_ctx = MagicMock()

            async def _slow_timeout():
                time.sleep(0.02)
                raise httpx.ReadTimeout("worker timed out")

            stream_ctx.__aenter__ = AsyncMock(side_effect=_slow_timeout)
            mock_client.stream.return_value = stream_ctx
            mock_cls.return_value = mock_client

            response = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": []},
            )

        assert response.status_code == 504
        fields = [fields for event, fields in captured if event == "request"][0]
        assert fields["status"] == 504
        assert fields["forward_ms"] >= 15.0

    def test_queue_timeout_records_queued_ms(self, monkeypatch):
        import asyncio
        from muse.cli_impl.queueing import QueueTimeout

        captured = _capture_records(monkeypatch)
        state = _make_state_with_director(acquire_port=9001)

        async def _slow_queue_timeout(_model_id, _cap, *, deadline, **_kwargs):
            await asyncio.sleep(0.02)
            raise QueueTimeout("fake-model")

        state.concurrency_gate.acquire_slot = _slow_queue_timeout
        client = TestClient(build_gateway(state=state))

        with _patch_get_manifest(manifest=_CHAT_MANIFEST):
            response = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": []},
            )

        assert response.status_code == 503
        fields = [fields for event, fields in captured if event == "request"][0]
        assert fields["status"] == 503
        assert fields["error_code"] == "queue_timeout"
        assert fields["queued_ms"] >= 15.0
        assert fields["forward_ms"] == 0.0

    def test_failed_requests_record_structured_error_codes(self, monkeypatch):
        """Gateway and worker structured error envelopes persist error_code."""
        captured = _capture_records(monkeypatch)
        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state))

        # 1. Gateway 404 model_not_found
        with patch("muse.cli_impl.gateway.get_manifest", side_effect=KeyError("missing")):
            r = client.post("/v1/chat/completions", json={"model": "missing", "messages": []})
        assert r.status_code == 404
        assert captured[-1][1]["status"] == 404
        assert captured[-1][1]["error_code"] == "model_not_found"

        # 2. Gateway 503 model_load_failed (unmapped director failure)
        state.director.acquire.side_effect = RuntimeError("unexpected load crash")
        with _patch_get_manifest(manifest=_CHAT_MANIFEST):
            r = client.post("/v1/chat/completions", json={"model": "fake-model", "messages": []})
        assert r.status_code == 503
        assert captured[-1][1]["status"] == 503
        assert captured[-1][1]["error_code"] == "model_load_failed"
        state.director.acquire.side_effect = None

        # 3. Worker-forwarded 503 cuda_oom, 422 invalid_request, 500 internal_error,
        #    and FastAPI-wrapped {"detail": {"error": {"code": ...}}}
        import json as _json

        worker_cases = [
            (503, {"error": {"code": "cuda_oom", "message": "GPU OOM secret=abc"}}, "cuda_oom"),
            (422, {"error": {"code": "invalid_request", "message": "bad field"}}, "invalid_request"),
            (500, {"error": {"code": "internal_error", "message": "boom"}}, "internal_error"),
            (404, {"detail": {"error": {"code": "model_not_found", "message": "gone"}}}, "model_not_found"),
            (200, {"error": {"code": "ignored_on_2xx"}, "ok": True}, None),
        ]
        for status_code, body, expected_code in worker_cases:
            raw_body = _json.dumps(body).encode()
            with _patch_get_manifest(manifest=_CHAT_MANIFEST), patch(
                "muse.cli_impl.gateway.httpx.AsyncClient"
            ) as mock_cls:
                mock_client = _wire_async_client_json(
                    mock_cls,
                    response_status=status_code,
                    response_body=raw_body,
                )
                mock_resp = mock_client.stream.return_value.__aenter__.return_value

                async def _aiter_raw(chunk_size=None, _payload=raw_body):
                    yield _payload

                mock_resp.aiter_raw = _aiter_raw
                r = client.post(
                    "/v1/chat/completions",
                    json={"model": "fake-model", "messages": []},
                )
            assert r.status_code == status_code
            assert r.json() == body
            assert captured[-1][1]["status"] == status_code
            assert captured[-1][1]["error_code"] == expected_code

    def test_error_code_extraction_skips_streaming_large_and_secret_payloads(self):
        import json as _json
        from fastapi.responses import Response, StreamingResponse
        from muse.cli_impl.gateway import _extract_error_code

        # Non-int / mock statuses degrade safely instead of raising TypeError.
        assert _extract_error_code(MagicMock(), MagicMock()) is None
        assert _extract_error_code(MagicMock(), True) is None

        # Streaming responses are never read or buffered.
        async def _never_read():
            raise AssertionError("stream must not be iterated")
            yield b""

        stream_resp = StreamingResponse(_never_read(), status_code=500, media_type="application/json")
        assert _extract_error_code(stream_resp, 500) is None

        # Oversized buffered error bodies are skipped.
        big_body = _json.dumps({"error": {"code": "cuda_oom", "pad": "x" * 70000}}).encode()
        big_resp = Response(content=big_body, status_code=503, media_type="application/json")
        assert _extract_error_code(big_resp, 503) is None

        # Non-JSON and compressed bodies are skipped.
        html_resp = Response(
            content=b'{"error":{"code":"cuda_oom"}}', status_code=503, media_type="text/html",
        )
        assert _extract_error_code(html_resp, 503) is None
        gz_resp = Response(
            content=b'{"error":{"code":"cuda_oom"}}',
            status_code=503,
            media_type="application/json",
            headers={"Content-Encoding": "gzip"},
        )
        assert _extract_error_code(gz_resp, 503) is None

        # Secret/free-text values in error.code are rejected by sanitizer.
        for bad_code in (
            "Bearer sk-live-secret-token",
            "line1\nline2",
            "a" * 65,
            "123_starts_with_digit",
            "",
            42,
        ):
            bad_resp = Response(
                content=_json.dumps({"error": {"code": bad_code, "message": "secret"}}).encode(),
                status_code=500,
                media_type="application/json",
            )
            assert _extract_error_code(bad_resp, 500) is None

    def test_cancelled_request_records_client_disconnected_error_code(self, monkeypatch):
        import asyncio
        from muse.cli_impl.gateway import _route_via_director

        captured = _capture_records(monkeypatch)
        state = _make_state_with_director(acquire_port=9001)

        async def _cancel(*_a, **_kw):
            raise asyncio.CancelledError()

        monkeypatch.setattr("muse.cli_impl.gateway._route_via_director_inner", _cancel)

        async def _run():
            with pytest.raises(asyncio.CancelledError):
                await _route_via_director(
                    MagicMock(), "v1/chat/completions", "fake-model", state, None,
                )

        asyncio.run(_run())
        assert len(captured) == 1
        assert captured[0][1]["status"] == 499
        assert captured[0][1]["error_code"] == "client_disconnected"

    def test_coalesced_cold_load_waiter_records_queued_ms(self, monkeypatch):
        import asyncio
        from muse.cli_impl.gateway import _acquire_coalesced
        from muse.observability.traces import begin_request_trace, reset_request_trace

        state = _make_state_with_director(acquire_port=9001)

        async def _run():
            loop = asyncio.get_running_loop()
            gate = loop.create_future()
            state.cold_load_gates["fake-model"] = gate

            async def _release_gate():
                await asyncio.sleep(0.02)
                gate.set_result(None)

            trace, token = begin_request_trace("fake-model", "chat/completions")
            try:
                releaser = asyncio.create_task(_release_gate())
                port = await _acquire_coalesced(
                    state, "fake-model", {"model_id": "fake-model"},
                )
                await releaser
                return port, trace.snapshot()
            finally:
                reset_request_trace(token)

        port, snap = asyncio.run(_run())
        assert port == 9001
        assert snap["queued_ms"] >= 15.0

    def test_request_path_defers_profile_writes_and_captures_solo_gpu(self, monkeypatch):
        import types

        captured = _capture_records(monkeypatch)
        monkeypatch.setattr(
            "muse.observability.profiles.record_request_observation",
            lambda **_kw: pytest.fail("profile write must not run on request event loop"),
        )
        monkeypatch.setattr(
            "muse.observability.profiles._atomic_write_cache",
            lambda *_a, **_kw: pytest.fail("profile disk I/O must not run on request event loop"),
        )

        # Solo model on cuda -> solo_gpu=True
        state = _make_state_with_director(acquire_port=9001)
        state.director.loaded = {"fake-model": types.SimpleNamespace(pool="cuda")}
        state.director.try_acquire_loaded.return_value = 9001
        client = TestClient(build_gateway(state=state))
        with _patch_get_manifest(manifest=_CHAT_MANIFEST), patch(
            "muse.cli_impl.gateway.httpx.AsyncClient"
        ) as mock_cls:
            _wire_async_client_json(mock_cls, response_status=200)
            r1 = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": []},
            )
        assert r1.status_code == 200
        assert captured[-1][1]["pool"] == "cuda"
        assert captured[-1][1]["solo_gpu"] is True

        # Co-resident sibling on same cuda pool -> solo_gpu=False
        state.director.loaded["sibling"] = types.SimpleNamespace(pool="cuda")
        with _patch_get_manifest(manifest=_CHAT_MANIFEST), patch(
            "muse.cli_impl.gateway.httpx.AsyncClient"
        ) as mock_cls:
            _wire_async_client_json(mock_cls, response_status=200)
            r2 = client.post(
                "/v1/chat/completions",
                json={"model": "fake-model", "messages": []},
            )
        assert r2.status_code == 200
        assert captured[-1][1]["solo_gpu"] is False


class TestDashboardMount:
    def test_dashboard_mounted_when_telemetry_enabled_and_state_present(self):
        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state))

        r = client.get("/dashboard")
        assert r.status_code == 200

    def test_dashboard_absent_when_telemetry_disabled(self, monkeypatch):
        monkeypatch.setenv("MUSE_TELEMETRY_ENABLED", "false")
        config.reset_config()
        state = _make_state_with_director(acquire_port=9001)
        client = TestClient(build_gateway(state=state), raise_server_exceptions=False)

        r = client.get("/dashboard")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "not_found"


def test_disabled_status_and_snapshot_never_trigger_a_model_load(monkeypatch):
    monkeypatch.setenv("MUSE_TELEMETRY_ENABLED", "false")
    config.reset_config()
    state = _make_state_with_director(acquire_port=9001)
    client = TestClient(build_gateway(state=state))
    for path in ("/status", "/snapshot.sqlite", "/dashboard", "/v1/telemetry/traces"):
        assert client.get(path, params={"model": "fake-model"}).status_code == 404
    state.director.acquire.assert_not_called()


@pytest.fixture(autouse=True)
def _open_for_gateway_telemetry_tests(monkeypatch):
    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "discovery | inference | batches")


def test_disabled_telemetry_routes_are_404_for_every_caller_and_method(monkeypatch):
    """With telemetry off, each telemetry route of the auth universe is simply
    absent: 404 whatever the method or credential, and never a model load."""
    from muse.core.auth import endpoint_universe

    monkeypatch.setenv("MUSE_TELEMETRY_ENABLED", "false")
    monkeypatch.setenv("MUSE_TOKEN", "admin-secret")
    config.reset_config()
    state = _make_state_with_director(acquire_port=9001)
    client = TestClient(build_gateway(state=state))

    paths = sorted({
        ep.path.replace("{model}", "fake-model")
        for ep in endpoint_universe() if ep.group == "telemetry"
    })
    assert "/status" in paths and "/v1/telemetry/logs/fake-model" in paths
    paths += ["/v1/telemetry", "/v1/telemetry/unlisted"]
    credentials = ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer admin-secret"})
    for path in paths:
        for method in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            for headers in credentials:
                r = client.request(method, path, params={"model": "fake-model"}, headers=headers)
                assert r.status_code == 404, (method, path, headers, r.text)
    state.director.acquire.assert_not_called()


def _closed_gateway(monkeypatch, tmp_path):
    """A gateway where an anonymous caller may do nothing at all."""
    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "none")
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.setenv("MUSE_TOKEN", "admin-secret")
    config.reset_config()
    reset_policy_cache()
    state = _make_state_with_director(acquire_port=9001)
    return state, build_gateway(state=state)


@pytest.mark.parametrize("telemetry", ["true", "false"])
def test_admission_authorizes_the_routed_path_not_the_rebuilt_url(monkeypatch, tmp_path, telemetry):
    """`request.url` is assembled from request headers. Whatever it claims,
    the request is classified by the path the router matches."""
    from starlette.datastructures import URL
    from starlette.requests import HTTPConnection

    monkeypatch.setenv("MUSE_TELEMETRY_ENABLED", telemetry)
    state, app = _closed_gateway(monkeypatch, tmp_path)
    client = TestClient(app)
    body = {"model": "fake-model", "input": "hi"}
    assert client.post("/v1/audio/speech", json=body).status_code == 401

    # A URL that names a public or switched-off route must not carry an
    # inference request past the check.
    for claimed in ("/status", "/health", "/v1/telemetry/report", "/llms.txt"):
        monkeypatch.setattr(
            HTTPConnection, "url", property(lambda self, c=claimed: URL(f"http://testserver{c}")),
        )
        r = client.post("/v1/audio/speech", json=body)
        assert r.status_code == 401, (claimed, r.text)
        assert r.json()["error"]["code"] == "missing_token"
    state.director.acquire.assert_not_called()


def test_admission_classifies_by_the_in_app_path_under_a_mount(monkeypatch, tmp_path):
    from starlette.applications import Starlette
    from starlette.routing import Mount

    state, app = _closed_gateway(monkeypatch, tmp_path)
    direct = TestClient(app)
    mounted = TestClient(Starlette(routes=[Mount("/muse", app=app)]))
    for method, path in (
        ("GET", "/v1/admin/unlisted"),
        ("POST", "/v1/admin/models/fake-model/disable"),
        ("GET", "/status"),
        ("POST", "/v1/audio/speech"),
    ):
        a = direct.request(method, path)
        b = mounted.request(method, "/muse" + path)
        assert (b.status_code, b.json()["error"]["code"]) == (401, "missing_token"), (method, path)
        assert (a.status_code, a.json()) == (b.status_code, b.json())
    ok = mounted.get("/muse/v1/admin/unlisted", headers={"Authorization": "Bearer admin-secret"})
    assert ok.status_code == 404
    state.director.acquire.assert_not_called()


def test_admission_sees_the_routed_path_literally(monkeypatch, tmp_path):
    """`%3F` and `%20` decode into the routed path and are NOT stripped as a
    query string: a token for `GET /v1/models` must not grant `/v1/models%3Fx=1`."""
    from muse.core.auth import hash_token

    (tmp_path / "tokens.yaml").write_text(
        "anonymous: none\ntrusted: none\ntokens:\n"
        f"  - name: models-only\n    sha256: {hash_token('models-secret')}\n"
        "    scope: GET /v1/models\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    reset_policy_cache()
    state = _make_state_with_director(acquire_port=9001)
    client = TestClient(build_gateway(state=state))
    headers = {"Authorization": "Bearer models-secret"}

    assert client.get("/v1/models", headers=headers).status_code not in (401, 403)
    assert client.get("/v1/models?x=1", headers=headers).status_code not in (401, 403)
    for other in ("/v1/models%3Fx=1", "/v1/models%20", "/v1/models%3F"):
        r = client.get(other, headers=headers)
        assert r.status_code == 403, (other, r.text)
        assert r.json()["error"]["code"] == "insufficient_scope"
