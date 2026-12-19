"""Tests for `/v1/batches`: batch shape, dependencies, file hand-off, cancel,
and how batch steps enter the gateway's one shared queue."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from typing import Any
from unittest.mock import patch

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response
import httpx
import pytest

from muse.admin.operations import OperationError
from muse.cli_impl.queueing import BATCH_STEP_SCOPE_KEY
from muse.cli_impl.batches import (
    INLINE_JSON_MAX_BYTES,
    DispatchRequest,
    DispatchResult,
    BatchRunner,
    build_batches_router,
    make_asgi_dispatcher,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _any_route(_step) -> None:
    """Route check stand-in for runner-only tests."""


def _runner(dispatch, **kwargs) -> BatchRunner:
    return BatchRunner(dispatch_fn=dispatch, check_route=_any_route, **kwargs)


async def _wait_until(predicate, *, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.005)


def _make_app(runner: BatchRunner) -> FastAPI:
    from muse.core.auth_middleware import AuthAdmissionMiddleware

    app = FastAPI()
    app.add_middleware(AuthAdmissionMiddleware)
    app.include_router(build_batches_router(runner))
    return app


def _client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


def _ok(body: bytes = b"{}") -> DispatchResult:
    return DispatchResult(200, "application/json", body)


# ---------------------------------------------------------------------------
# 1. Submission rejects a malformed batch at once
# ---------------------------------------------------------------------------

class TestSubmissionValidation:
    async def test_shape_dependencies_and_limits(self):
        runner = _runner(lambda _r: asyncio.sleep(0), max_steps=3)
        app = _make_app(runner)
        try:
            async with _client(app) as c:
                async def code(steps) -> tuple[int, str]:
                    r = await c.post("/v1/batches", json={"steps": steps})
                    return r.status_code, r.json()["error"]["code"]

                p = "/v1/audio/speech"
                assert await code([{"id": "a", "path": p, "depends_on": ["missing"]}]) == (400, "invalid_dependency")
                assert await code([{"id": "a", "path": p, "depends_on": ["a"]}]) == (400, "invalid_dependency")
                assert await code([
                    {"id": "a", "path": p, "depends_on": ["b"]},
                    {"id": "b", "path": p, "depends_on": ["a"]},
                ]) == (400, "invalid_dependency")
                assert await code([
                    {"id": "a", "path": p, "files": {"f": {"from_step": "b"}}},
                    {"id": "b", "path": p, "depends_on": ["a"]},
                ]) == (400, "invalid_dependency")
                assert await code([{"id": "dup", "path": p}, {"id": "dup", "path": p}]) == (400, "duplicate_step_id")
                assert await code([{"id": "../evil", "path": p}]) == (400, "invalid_step_id")
                assert await code([{"path": p}] * 4) == (400, "too_many_steps")
                assert await code([]) == (400, "invalid_request")
                assert await code([{"path": "v1/no-slash"}]) == (400, "invalid_path")
                assert await code([{"path": p, "priority": "high"}]) == (400, "invalid_request")

                r = await c.post("/v1/batches", content=b"not json")
                assert r.status_code == 400
            assert runner.summary()["active_batches"] == 0
        finally:
            await runner.shutdown()

    async def test_route_checked_against_the_gateway_route_table(self):
        dispatched: list[DispatchRequest] = []

        async def dispatch(req):
            dispatched.append(req)
            return _ok()

        runner = BatchRunner(dispatch_fn=dispatch)  # real gateway route check
        app = _make_app(runner)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/batches", json={
                    "steps": [{"path": "/v1/audio/spech", "body": {"model": "kokoro-82m"}}],
                })
                assert r.status_code == 404
                assert r.json()["error"]["code"] == "not_found"
                assert "/v1/audio/speech" in r.json()["error"]["message"]

                r = await c.post("/v1/batches", json={
                    "steps": [{"method": "GET", "path": "/v1/audio/speech"}],
                })
                assert r.status_code == 405
                assert "POST" in r.headers.get("allow", "")

                # Control-plane paths are not inference routes.
                for path in ("/v1/batches", "/v1/batches/abc", "/v1/admin/workers",
                             "/v1/telemetry/report", "/health"):
                    r = await c.post("/v1/batches", json={
                        "steps": [{"path": path, "body": {}}],
                    })
                    assert r.status_code == 404, path

                # One bad step rejects the whole batch.
                r = await c.post("/v1/batches", json={"steps": [
                    {"id": "ok", "path": "/v1/audio/speech", "body": {"model": "x"}},
                    {"id": "bad", "path": "/v1/nope"},
                ]})
                assert r.status_code == 404
            assert dispatched == []
        finally:
            await runner.shutdown()

    async def test_model_errors_surface_as_step_failure(self):
        async def dispatch(req):
            body = {"error": {"code": "model_not_found", "message": "no such model"}}
            return DispatchResult(404, "application/json", json.dumps(body).encode())

        runner = _runner(dispatch)
        try:
            batch = await runner.submit({"steps": [
                {"path": "/v1/audio/speech", "body": {"model": "ghost"}},
            ]})
            await _wait_until(lambda: batch.is_terminal)
            step = batch.steps[0]
            assert step.state == "failed"
            assert step.status_code == 404
            assert step.error == "model_not_found: no such model"
            assert batch.state == "failed"
        finally:
            await runner.shutdown()


# ---------------------------------------------------------------------------
# 2. Ready steps are sent at once; dependents when their dependencies succeed
# ---------------------------------------------------------------------------

class TestDispatch:
    async def test_ready_steps_dispatched_immediately_with_priority_header(self):
        seen: list[DispatchRequest] = []
        release = asyncio.Event()

        async def dispatch(req):
            seen.append(req)
            await release.wait()
            return _ok()

        runner = _runner(dispatch)
        try:
            # 20 ready steps for one model: no private cap holds any back.
            steps = [
                {"id": f"s{i}", "path": "/v1/audio/speech",
                 "body": {"model": "m"}, "priority": i % 3}
                for i in range(20)
            ]
            steps.append({"id": "after", "path": "/v1/audio/speech",
                          "body": {"model": "m"}, "depends_on": ["s0"]})
            batch = await runner.submit({"steps": steps})
            await _wait_until(lambda: len(seen) == 20)
            assert {r.step_id for r in seen} == {f"s{i}" for i in range(20)}
            for r in seen:
                i = int(r.step_id[1:])
                assert r.headers["X-Muse-Priority"] == str(i % 3)
            assert batch.steps_by_id["after"].state == "queued"
            assert runner.summary() == {
                "active_batches": 1, "queued_steps": 1, "running_steps": 20,
            }
            release.set()
            await _wait_until(lambda: batch.is_terminal)
            assert batch.state == "done"
            assert [r.step_id for r in seen][-1] == "after"
        finally:
            await runner.shutdown()

    async def test_dependent_gets_binary_output_via_asgi_dispatcher(self):
        downstream = FastAPI()
        received: dict[str, Any] = {}
        marks: list[tuple[str, Any, str | None]] = []

        @downstream.post("/v1/audio/speech")
        async def synth(request: Request):
            payload = await request.json()
            marks.append(("tts", request.scope.get(BATCH_STEP_SCOPE_KEY),
                          request.headers.get("x-muse-priority")))
            return Response(content=f"WAV:{payload['input']}".encode(), media_type="audio/wav")

        @downstream.post("/v1/audio/transcriptions")
        async def transcribe(
            request: Request,
            model: str = Form(...),
            language: str = Form("en"),
            file: UploadFile = File(...),
        ):
            marks.append(("asr", request.scope.get(BATCH_STEP_SCOPE_KEY),
                          request.headers.get("x-muse-priority")))
            data = await file.read()
            received.update({
                "model": model, "language": language, "filename": file.filename,
                "content_type": file.content_type, "bytes": data,
            })
            return JSONResponse({"text": data.decode(), "lang": language})

        runner = BatchRunner(
            dispatch_fn=make_asgi_dispatcher(downstream), check_route=_any_route,
        )
        app = _make_app(runner)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/batches", json={"steps": [
                    {"id": "tts", "path": "/v1/audio/speech", "priority": 3,
                     "body": {"model": "kokoro-82m", "input": "hello world"}},
                    {"id": "asr", "path": "/v1/audio/transcriptions",
                     "body": {"model": "whisper-tiny", "language": "en"},
                     "files": {"file": {"from_step": "tts", "filename": "clip.wav"}}},
                ]})
                assert r.status_code == 202
                batch_id = r.json()["batch_id"]
                assert r.json()["steps"][1]["depends_on"] == ["tts"]
                assert r.json()["steps"][1]["state"] == "queued"
                assert "queued_ms" not in r.json()["steps"][0]

                await _wait_until(lambda: runner.get_batch(batch_id).is_terminal)
                status = (await c.get(f"/v1/batches/{batch_id}")).json()
                assert status["state"] == "done"
                by_id = {s["id"]: s for s in status["steps"]}
                wav = b"WAV:hello world"
                assert by_id["tts"]["content_type"] == "audio/wav"
                assert by_id["tts"]["result"] is None
                assert by_id["tts"]["output_sha256"] == hashlib.sha256(wav).hexdigest()
                assert by_id["asr"]["result"] == {"text": "WAV:hello world", "lang": "en"}
                assert received == {
                    "model": "whisper-tiny", "language": "en", "filename": "clip.wav",
                    "content_type": "audio/wav", "bytes": wav,
                }
                # Dependency order, the scope mark, and the priority header.
                assert marks == [("tts", True, "3"), ("asr", True, "0")]

                raw = await c.get(by_id["tts"]["output_url"])
                assert raw.content == wav
                assert raw.headers["content-type"].startswith("audio/wav")
        finally:
            await runner.shutdown()

    async def test_dependency_failure_skips_dependents_transitively(self):
        async def dispatch(req):
            if req.step_id == "root":
                body = {"error": {"code": "boom", "message": "worker crashed"}}
                return DispatchResult(500, "application/json", json.dumps(body).encode())
            return _ok(b'{"ok": true}')

        runner = _runner(dispatch)
        app = _make_app(runner)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/batches", json={"steps": [
                    {"id": "root", "path": "/v1/audio/speech", "body": {"model": "m1"}},
                    {"id": "mid", "path": "/v1/audio/speech", "depends_on": ["root"]},
                    {"id": "leaf", "path": "/v1/audio/speech", "depends_on": ["mid"]},
                    {"id": "independent", "path": "/v1/audio/speech"},
                ]})
                batch_id = r.json()["batch_id"]
                await _wait_until(lambda: runner.get_batch(batch_id).is_terminal)
                body = (await c.get(f"/v1/batches/{batch_id}")).json()
                assert body["state"] == "partial"
                assert body["counts"] == {
                    "total": 4, "queued": 0, "running": 0, "done": 1,
                    "failed": 1, "skipped": 2, "cancelled": 0,
                }
                by_id = {s["id"]: s for s in body["steps"]}
                assert "worker crashed" in by_id["root"]["error"]
                assert "root" in by_id["mid"]["error"]
                assert "mid" in by_id["leaf"]["error"]
                r_out = await c.get(f"/v1/batches/{batch_id}/steps/root/output")
                assert r_out.status_code == 409
                assert r_out.json()["error"]["code"] == "step_not_ready"
        finally:
            await runner.shutdown()


# ---------------------------------------------------------------------------
# 3. Cancel, results, memory bounds
# ---------------------------------------------------------------------------

class TestLifecycle:
    async def test_cancel_stops_sent_and_waiting_steps(self):
        started = asyncio.Event()
        stopped: list[str] = []

        async def dispatch(req):
            started.set()
            try:
                await asyncio.Event().wait()  # parked forever
            except asyncio.CancelledError:
                stopped.append(req.step_id)
                raise
            return _ok()

        runner = _runner(dispatch)
        app = _make_app(runner)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/batches", json={"steps": [
                    {"id": "s1", "path": "/v1/audio/speech"},
                    {"id": "s2", "path": "/v1/audio/speech", "depends_on": ["s1"]},
                ]})
                batch_id = r.json()["batch_id"]
                await asyncio.wait_for(started.wait(), 1.0)
                r_del = await c.delete(f"/v1/batches/{batch_id}")
                assert r_del.status_code == 200
                assert r_del.json()["state"] == "cancelled"
                assert [s["state"] for s in r_del.json()["steps"]] == ["cancelled", "cancelled"]
                await _wait_until(lambda: stopped == ["s1"])
                assert runner._step_tasks == {}
                assert runner.get_batch(batch_id).finished_at is not None
        finally:
            await runner.shutdown()

    async def test_artifact_cap_evicts_oldest_finished_batch_returns_410(self):
        clock = FakeClock(500.0)

        async def dispatch(req):
            return DispatchResult(200, "application/octet-stream", (req.step_id.encode() * 20)[:60])

        runner = _runner(dispatch, max_artifact_bytes=100, clock=clock)
        app = _make_app(runner)
        try:
            async with _client(app) as c:
                b1 = (await c.post("/v1/batches", json={"steps": [{"id": "old", "path": "/v1/audio/speech"}]})).json()["batch_id"]
                await _wait_until(lambda: runner.get_batch(b1).is_terminal)
                assert (await c.get(f"/v1/batches/{b1}/steps/old/output")).status_code == 200
                clock.advance(5.0)
                b2 = (await c.post("/v1/batches", json={"steps": [{"id": "new", "path": "/v1/audio/speech"}]})).json()["batch_id"]
                await _wait_until(lambda: runner.get_batch(b2).is_terminal)
                r_evicted = await c.get(f"/v1/batches/{b1}/steps/old/output")
                assert r_evicted.status_code == 410
                meta = (await c.get(f"/v1/batches/{b1}")).json()["steps"][0]
                assert meta["output_evicted"] is True and meta["output_url"] is None
                assert len((await c.get(f"/v1/batches/{b2}/steps/new/output")).content) == 60
        finally:
            await runner.shutdown()

    async def test_upstream_output_needed_downstream_is_not_evicted(self):
        allow_gate = asyncio.Event()
        seen: list[bytes] = []

        async def dispatch(req):
            if req.step_id == "s1":
                return DispatchResult(200, "audio/wav", b"A" * 80)
            if req.step_id == "gate":
                await allow_gate.wait()
                return _ok()
            if req.step_id == "s2":
                seen.append(req.files["file"][1])
                return _ok()
            return DispatchResult(200, "application/octet-stream", b"B" * 80)

        runner = _runner(dispatch, max_artifact_bytes=100)
        try:
            dag = await runner.submit({"steps": [
                {"id": "s1", "path": "/v1/audio/speech"},
                {"id": "gate", "path": "/v1/audio/speech"},
                {"id": "s2", "path": "/v1/audio/transcriptions", "depends_on": ["gate"],
                 "files": {"file": {"from_step": "s1"}}},
            ]})
            await _wait_until(lambda: dag.steps_by_id["s1"].state == "done")
            other = await runner.submit({"steps": [{"id": "other", "path": "/v1/audio/speech"}]})
            await _wait_until(lambda: other.is_terminal)
            assert other.steps_by_id["other"].output_evicted is True
            assert dag.steps_by_id["s1"].output_evicted is False
            allow_gate.set()
            await _wait_until(lambda: dag.is_terminal)
            assert dag.state == "done" and seen == [b"A" * 80]
        finally:
            await runner.shutdown()

    async def test_large_json_not_inlined_listing_and_reaping(self):
        clock = FakeClock(10.0)
        large = json.dumps({"pad": "x" * (INLINE_JSON_MAX_BYTES + 100)}).encode()

        async def dispatch(req):
            return _ok(large if req.step_id == "big" else b'{"small": 1}')

        runner = _runner(dispatch, retention_seconds=60.0, clock=clock)
        app = _make_app(runner)
        try:
            async with _client(app) as c:
                b1 = (await c.post("/v1/batches", json={"steps": [{"id": "big", "path": "/v1/audio/speech"}]})).json()["batch_id"]
                await _wait_until(lambda: runner.get_batch(b1).is_terminal)
                step = (await c.get(f"/v1/batches/{b1}")).json()["steps"][0]
                assert step["result"] is None and step["output_bytes"] == len(large)
                clock.advance(1.0)
                r2 = await c.post("/v1/batches", json={"steps": [{"path": "/v1/audio/speech"}]})
                b2 = r2.json()["batch_id"]
                assert r2.json()["steps"][0]["id"] == "step-1"
                await _wait_until(lambda: runner.get_batch(b2).is_terminal)
                listing = (await c.get("/v1/batches")).json()
                assert [b["batch_id"] for b in listing["data"]] == [b2, b1]
                assert listing["queued_steps"] == 0 and listing["running_steps"] == 0
                clock.advance(65.0)
                assert (await c.get("/v1/batches")).json()["data"] == []
                assert (await c.get(f"/v1/batches/{b1}")).status_code == 404
        finally:
            await runner.shutdown()

    async def test_max_batches_and_shutdown(self):
        block = asyncio.Event()

        async def dispatch(req):
            if (req.body or {}).get("hold"):
                await block.wait()
            return _ok()

        runner = _runner(dispatch, max_batches=2)
        held = [
            await runner.submit({"steps": [{"path": "/v1/audio/speech", "body": {"hold": True}}]})
            for _ in range(2)
        ]
        with pytest.raises(Exception) as exc:
            await runner.submit({"steps": [{"path": "/v1/audio/speech"}]})
        assert getattr(exc.value, "code", None) == "too_many_batches"
        await runner.shutdown()
        assert all(b.state == "cancelled" for b in held)
        assert runner.summary() == {"active_batches": 0, "queued_steps": 0, "running_steps": 0}
        with pytest.raises(Exception) as exc:
            await runner.submit({"steps": [{"path": "/v1/audio/speech"}]})
        assert getattr(exc.value, "code", None) == "server_shutting_down"


# ---------------------------------------------------------------------------
# 4. Batch steps in the real gateway: one shared queue
# ---------------------------------------------------------------------------

def _gateway_state(acquire):
    from unittest.mock import MagicMock
    from muse.cli_impl.supervisor import SupervisorState

    state = SupervisorState(workers=[], device="cpu")
    director = MagicMock()
    director.acquire.side_effect = acquire
    state.director = director
    return state


def _manifest() -> dict:
    return {"model_id": "fake-model", "modality": "audio/speech",
            "capabilities": {"memory_gb": 0.5, "device": "cpu"}}


def _worker_client():
    """A stand-in for the gateway's httpx client to a worker: always 200."""
    from unittest.mock import AsyncMock, MagicMock

    client = MagicMock()
    client.aclose = AsyncMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.headers = {"content-type": "application/json"}
    resp.aread = AsyncMock(return_value=b'{"ok": true}')
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=resp)
    ctx.__aexit__ = AsyncMock(return_value=None)
    client.stream = MagicMock(return_value=ctx)
    return client


def _parked(state) -> list[tuple[str, int]]:
    notifier = state.capacity_notifier
    with notifier._mutex:
        return sorted((h.model_id, h.priority) for h in notifier._waiters.values())


class _Capacity:
    """director.acquire that answers a retryable 503 until a model is allowed."""

    def __init__(self) -> None:
        self.allowed: set[str] = set()
        self.served: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, model_id, *, manifest):
        with self.lock:
            if model_id not in self.allowed:
                raise OperationError("pressure", "busy", status=503, retryable=True)
            self.served.append(model_id)
        return 9001


@pytest.fixture
def gateway_env(monkeypatch):
    from muse.core import config

    monkeypatch.setenv("MUSE_QUEUE_TIMEOUT_SECONDS", "0.1")
    monkeypatch.setenv("MUSE_MAX_QUEUE_DEPTH", "1")
    config.reset_config()
    with patch("muse.cli_impl.gateway.get_manifest", return_value=_manifest()), \
         patch("muse.cli_impl.gateway._worker_client", side_effect=lambda _t: _worker_client()):
        yield
    config.reset_config()


class TestGatewaySharedQueue:
    async def test_batch_step_exempt_from_wait_limit_and_flood_guard_but_not_headers(
        self, gateway_env,
    ):
        from muse.cli_impl.gateway import build_gateway

        capacity = _Capacity()
        state = _gateway_state(capacity)
        app = build_gateway(state=state)
        runner = app.state.batch_runner
        try:
            batch = await runner.submit({"steps": [
                {"path": "/v1/audio/speech", "body": {"model": "fake-model", "input": "x"}},
            ]})
            await _wait_until(lambda: _parked(state) == [("fake-model", 0)])
            # Well past the 0.1 s wait limit, the step is still waiting.
            await asyncio.sleep(0.3)
            assert batch.steps[0].state == "running"
            assert state.concurrency_gate.depths() == {"fake-model": 1}

            async with _client(app) as c:
                # The parked batch step does not count toward the depth a
                # direct request is checked against, so the direct request
                # is admitted to the queue. It then hits the 0.1 s wait
                # limit, whatever headers it sends: no header grants the
                # batch exemption.
                for headers in ({}, {BATCH_STEP_SCOPE_KEY: "true"},
                                {"X-Muse-Batch-Step": "1", "X-Muse-Internal-Submit": "x"}):
                    r = await c.post("/v1/audio/speech", headers=headers,
                                     json={"model": "fake-model", "input": "y"})
                    assert r.status_code == 503
                    assert r.json()["error"]["code"] == "queue_timeout"

            capacity.allowed.add("fake-model")
            state.capacity_notifier.notify(loaded_models=["fake-model"])
            await _wait_until(lambda: batch.is_terminal)
            assert batch.state == "done"
            assert state.concurrency_gate.depths() == {}
        finally:
            await runner.shutdown()

    async def test_step_failure_keeps_the_gateway_error_object(self, gateway_env):
        """A step refused by the gateway keeps the envelope's error object
        verbatim, identical to what a direct request receives."""
        from muse.cli_impl.gateway import build_gateway

        def too_large(model_id, *, manifest):
            raise OperationError(
                "model_too_large_for_device", "cannot fit", status=503,
                details={"pool": "cuda:0", "required_gb": 40.0, "capacity_gb": 24.0},
            )

        app = build_gateway(state=_gateway_state(too_large))
        runner = app.state.batch_runner
        try:
            async with _client(app) as c:
                direct = await c.post("/v1/audio/speech",
                                      json={"model": "fake-model", "input": "x"})
            batch = await runner.submit({"steps": [
                {"path": "/v1/audio/speech", "body": {"model": "fake-model", "input": "x"}},
            ]})
            await _wait_until(lambda: batch.is_terminal)
            step = batch.steps[0].to_dict()
            assert step["state"] == "failed"
            assert step["error_detail"] == direct.json()["error"]
            assert step["error_detail"]["retryable"] is False
            assert step["error_detail"]["required_gb"] == 40.0
            assert step["error"] == "model_too_large_for_device: cannot fit"
        finally:
            await runner.shutdown()

    async def test_external_header_gets_no_wait_exemption(self, gateway_env, monkeypatch):
        from muse.cli_impl.gateway import build_gateway

        monkeypatch.setenv("MUSE_MAX_QUEUE_DEPTH", "0")
        state = _gateway_state(_Capacity())
        app = build_gateway(state=state)
        async with _client(app) as c:
            r = await c.post(
                "/v1/audio/speech",
                headers={BATCH_STEP_SCOPE_KEY: "true", "X-Muse-Priority": "10"},
                json={"model": "fake-model", "input": "y"},
            )
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "queue_timeout"
        await app.state.batch_runner.shutdown()

    async def test_batch_step_and_direct_request_share_one_queue(
        self, gateway_env, monkeypatch,
    ):
        from muse.cli_impl.gateway import build_gateway

        monkeypatch.setenv("MUSE_QUEUE_TIMEOUT_SECONDS", "30")
        monkeypatch.setenv("MUSE_MAX_QUEUE_DEPTH", "0")
        capacity = _Capacity()
        state = _gateway_state(capacity)
        app = build_gateway(state=state)
        runner = app.state.batch_runner
        try:
            async with _client(app) as c:
                # The direct request parks first, at priority 0.
                direct = asyncio.create_task(c.post(
                    "/v1/audio/speech", json={"model": "model-b", "input": "y"}))
                await _wait_until(lambda: _parked(state) == [("model-b", 0)])
                # The batch step parks in the same notifier, carrying its priority.
                batch = await runner.submit({"steps": [
                    {"path": "/v1/audio/speech", "priority": 9,
                     "body": {"model": "model-a", "input": "x"}},
                ]})
                await _wait_until(
                    lambda: _parked(state) == [("model-a", 9), ("model-b", 0)])

                # Broadcast wakes both waiters: model-a is admitted while
                # model-b re-checks capacity and stays parked cleanly.
                capacity.allowed.add("model-a")
                state.capacity_notifier.notify(loaded_models=[], free_gb=0.0)
                await _wait_until(lambda: batch.is_terminal)
                await _wait_until(lambda: _parked(state) == [("model-b", 0)])
                assert capacity.served == ["model-a"]

                capacity.allowed.add("model-b")
                state.capacity_notifier.notify(loaded_models=[], free_gb=0.0)
                assert (await direct).status_code == 200
                assert capacity.served == ["model-a", "model-b"]
        finally:
            await runner.shutdown()

    async def test_cancel_while_step_parked_in_shared_queue(self, gateway_env):
        from muse.cli_impl.gateway import build_gateway

        state = _gateway_state(_Capacity())
        app = build_gateway(state=state)
        runner = app.state.batch_runner
        try:
            async with _client(app) as c:
                r = await c.post("/v1/batches", json={"steps": [
                    {"id": "a", "path": "/v1/audio/speech",
                     "body": {"model": "fake-model", "input": "x"}},
                    {"id": "b", "path": "/v1/audio/speech",
                     "body": {"model": "fake-model", "input": "x"}, "depends_on": ["a"]},
                ]})
                assert r.status_code == 202, r.text
                batch_id = r.json()["batch_id"]
                await _wait_until(lambda: _parked(state) == [("fake-model", 0)])
                r_del = await c.delete(f"/v1/batches/{batch_id}")
                assert r_del.json()["state"] == "cancelled"
            await _wait_until(lambda: runner._step_tasks == {})
            await _wait_until(lambda: _parked(state) == [])
            assert state.concurrency_gate.depths() == {}
            assert state.concurrency_gate._entered == {}
        finally:
            await runner.shutdown()


@pytest.fixture(autouse=True)
def _open_for_batch_tests(monkeypatch):
    from muse.core import config
    from muse.core.auth import reset_policy_cache

    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "discovery | inference | batches")
    config.reset_config()
    reset_policy_cache()
    yield
    config.reset_config()
    reset_policy_cache()


class TestGatewaySubmitWiring:
    def test_gateway_exposes_submit_in_discovery_openapi_status_and_enforces_auth(
        self, monkeypatch, tmp_path,
    ):
        from fastapi.testclient import TestClient
        from muse.cli_impl.gateway import build_gateway
        from muse.core import config
        from muse.observability.store import TelemetryStore
        from tests.cli_impl.test_gateway_lazy import _make_state_with_director

        monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "*")
        config.reset_config()
        store = TelemetryStore(tmp_path / "telemetry.db")
        try:
            state = _make_state_with_director(acquire_port=9001)
            state.telemetry_store = store
            app = build_gateway(state=state)
            with TestClient(app) as client:
                assert client.get("/").json()["batches"] == "/v1/batches"
                caps = client.get("/v1/capabilities").json()
                assert caps["server"]["links"]["batches"] == "/v1/batches"
                assert "POST /v1/batches" in client.get("/llms.txt").text

                paths = client.get("/openapi.json").json()["paths"]
                assert "post" in paths["/v1/batches"]
                assert "get" in paths["/v1/batches"]
                assert "get" in paths["/v1/batches/{batch_id}"]
                assert "delete" in paths["/v1/batches/{batch_id}"]
                assert "get" in paths["/v1/batches/{batch_id}/steps/{step_id}/output"]

                st_resp = client.get("/status")
                assert st_resp.status_code == 200, st_resp.text
                assert st_resp.json()["batches"] == {
                    "active_batches": 0, "queued_steps": 0, "running_steps": 0,
                }

                monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "none")
                monkeypatch.setenv("MUSE_TOKEN", "secret-token")
                config.reset_config()
                assert client.get("/v1/batches").status_code == 401
                r_auth = client.get(
                    "/v1/batches", headers={"Authorization": "Bearer secret-token"},
                )
                assert r_auth.status_code == 200
                assert r_auth.json()["object"] == "list"
        finally:
            config.reset_config()


class TestBatchStepHardening:
    @pytest.mark.asyncio
    async def test_step_output_exceeding_cap_fails_cleanly_and_skips_dependents(self):
        async def dispatch(req: DispatchRequest) -> DispatchResult:
            return DispatchResult(
                status_code=200,
                content_type="application/octet-stream",
                body=b"x" * 1024,
            )

        runner = _runner(dispatch, max_step_output_bytes=256)
        try:
            batch = await runner.submit({
                "steps": [
                    {"id": "big", "path": "/v1/audio/speech", "body": {"input": "hi"}},
                    {
                        "id": "after",
                        "path": "/v1/audio/transcriptions",
                        "files": {"file": {"from_step": "big"}},
                    },
                ],
            })
            await _wait_until(lambda: batch.is_terminal)
            big = batch.steps_by_id["big"]
            after = batch.steps_by_id["after"]
            assert big.state == "failed"
            assert big.output_data is None
            assert big.output_bytes == 1024
            assert big.error_detail is not None
            assert big.error_detail["code"] == "step_output_too_large"
            assert runner._total_artifact_bytes == 0
            assert after.state == "skipped"
        finally:
            await runner.shutdown()

    @pytest.mark.asyncio
    async def test_batch_does_not_store_or_forward_caller_auth_header(self):
        from fastapi.testclient import TestClient

        seen_headers: list[dict[str, str]] = []

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            seen_headers.append(dict(req.headers or {}))
            return DispatchResult(status_code=200, content_type="application/json", body=b"{}")

        runner = _runner(dispatch)
        app = _make_app(runner)
        try:
            with TestClient(app) as client:
                r = client.post(
                    "/v1/batches",
                    headers={"Authorization": "Bearer top-secret-token"},
                    json={"steps": [{"id": "s1", "path": "/v1/audio/speech", "body": {}}]},
                )
                assert r.status_code == 202
                batch = runner.get_batch(r.json()["batch_id"])
                assert not hasattr(batch, "_auth_header")
            await _wait_until(lambda: batch.is_terminal)
            assert seen_headers
            assert "authorization" not in {k.lower() for k in seen_headers[0]}
        finally:
            await runner.shutdown()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_path",
        [
            "/v1/audio/speech/voices/narrator%2Faudio",
            "/v1/audio/speech/voices/narrator%2faudio",
            "/v1/audio/speech/voices/%2e%2e/speech",
            "/v1//audio/speech",
            "/v1/audio/./speech",
            "/v1/audio\\speech",
            "/v1/audio/speech\x00",
        ],
    )
    async def test_percent_encoded_and_non_canonical_paths_rejected_before_auth(
        self, bad_path: str,
    ):
        from muse.core.auth import Principal, parse_scope

        dispatched: list[DispatchRequest] = []

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            dispatched.append(req)
            return _ok()

        runner = BatchRunner(dispatch_fn=dispatch)
        limited_principal = Principal(
            id="tok_voice_meta",
            name="voice-meta",
            kind="token",
            scope=parse_scope("batches | GET /v1/audio/speech/voices/{name}"),
        )
        try:
            with pytest.raises(Exception) as exc:
                await runner.submit(
                    {"steps": [{"id": "s1", "method": "GET", "path": bad_path}]},
                    principal=limited_principal,
                )
            assert getattr(exc.value, "status", None) == 400
            assert getattr(exc.value, "code", None) == "invalid_path"
            assert dispatched == []
        finally:
            await runner.shutdown()

    @pytest.mark.asyncio
    async def test_asgi_dispatcher_asserts_scope_path_matches_request_path(self):
        downstream = FastAPI()

        @downstream.get("/v1/audio/speech/voices/{name}/audio")
        async def voice_audio(name: str):
            return {"voice": name}

        dispatch = make_asgi_dispatcher(downstream)
        with pytest.raises(AssertionError, match="path mismatch"):
            await dispatch(
                DispatchRequest(
                    method="GET",
                    path="/v1/audio/speech/voices/narrator%2Faudio",
                )
            )

    @pytest.mark.asyncio
    async def test_streaming_step_output_cap_aborts_early_and_unwinds_cleanup(self):
        from starlette.responses import StreamingResponse

        downstream = FastAPI()
        chunks_yielded = 0
        cleanup_ran = False

        class _TrackedStreamingResponse(StreamingResponse):
            async def __call__(self, scope, receive, send):
                nonlocal cleanup_ran
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    cleanup_ran = True

        @downstream.post("/v1/chat/completions")
        async def stream_large():
            async def gen():
                nonlocal chunks_yielded
                for _ in range(100):
                    chunks_yielded += 1
                    yield b"x" * 100
            return _TrackedStreamingResponse(gen(), media_type="text/event-stream")

        @downstream.post("/v1/audio/speech")
        async def declared_large():
            return Response(content=b"a" * 512, status_code=200, media_type="audio/wav")

        @downstream.post("/v1/images/generations")
        async def huge_error():
            async def gen():
                for _ in range(20):
                    yield b"E" * 100
            return StreamingResponse(gen(), status_code=500, media_type="text/plain")

        runner = BatchRunner(
            dispatch_fn=make_asgi_dispatcher(downstream, max_step_output_bytes=256),
            check_route=_any_route,
            max_step_output_bytes=256,
        )
        try:
            batch = await runner.submit({
                "steps": [
                    {"id": "stream", "path": "/v1/chat/completions", "body": {}},
                    {"id": "declared", "path": "/v1/audio/speech", "body": {}},
                    {"id": "err500", "path": "/v1/images/generations", "body": {}},
                ],
            })
            await _wait_until(lambda: batch.is_terminal)
            assert cleanup_ran is True
            # Generator aborted as soon as cumulative bytes exceeded 256 (3 chunks of 100),
            # never buffering all 100 chunks.
            assert chunks_yielded <= 4
            for sid in ("stream", "declared", "err500"):
                step = batch.steps_by_id[sid]
                assert step.state == "failed"
                assert step.output_data is None
                assert step.error_detail is not None
                assert step.error_detail["code"] == "step_output_too_large"
            assert runner._total_artifact_bytes == 0
        finally:
            await runner.shutdown()

    @pytest.mark.asyncio
    async def test_pinned_files_artifacts_cannot_exceed_max_artifact_bytes(self):
        allow_gate = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            if req.step_id == "gate":
                await allow_gate.wait()
                return _ok(b"{}")
            return DispatchResult(200, "application/octet-stream", b"B" * 60)

        runner = _runner(dispatch, max_artifact_bytes=100)
        try:
            batch = await runner.submit({
                "steps": [
                    {"id": "u1", "path": "/v1/audio/speech"},
                    {"id": "u2", "path": "/v1/audio/speech"},
                    {"id": "u3", "path": "/v1/audio/speech"},
                    {"id": "gate", "path": "/v1/audio/speech"},
                    {
                        "id": "sink",
                        "path": "/v1/audio/transcriptions",
                        "depends_on": ["gate"],
                        "files": {
                            "f1": {"from_step": "u1"},
                            "f2": {"from_step": "u2"},
                            "f3": {"from_step": "u3"},
                        },
                    },
                ],
            })
            await _wait_until(
                lambda: all(
                    batch.steps_by_id[s].state == "done" for s in ("u1", "u2", "u3")
                )
            )
            assert runner._total_artifact_bytes <= 100
            evicted = [
                s for s in ("u1", "u2", "u3") if batch.steps_by_id[s].output_evicted
            ]
            assert len(evicted) >= 2

            allow_gate.set()
            await _wait_until(lambda: batch.is_terminal)
            assert batch.steps_by_id["sink"].state == "failed"
            assert "evicted" in (batch.steps_by_id["sink"].error or "")
        finally:
            await runner.shutdown()

    @pytest.mark.asyncio
    async def test_cancel_vs_completion_race_keeps_step_cancelled(self):
        dispatched = asyncio.Event()
        release = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            dispatched.set()
            await release.wait()
            return DispatchResult(200, "application/json", b'{"ok": true}')

        runner = _runner(dispatch)
        try:
            batch = await runner.submit({
                "steps": [{"id": "race", "path": "/v1/audio/speech"}],
            })
            await dispatched.wait()
            # Resume dispatch so _run_step is scheduled to resume with a result,
            # then immediately mark cancelled before _run_step gets its next turn.
            release.set()
            runner.cancel_batch(batch.batch_id)
            await _wait_until(lambda: runner._step_tasks == {})
            assert batch.steps_by_id["race"].state == "cancelled"
            assert batch.steps_by_id["race"].output_data is None
            assert batch.state == "cancelled"
            assert runner._total_artifact_bytes == 0
        finally:
            await runner.shutdown()

    def test_build_batches_router_fails_closed_without_admission_middleware(self):
        from fastapi.testclient import TestClient

        runner = _runner(lambda _r: asyncio.sleep(0))
        bare = FastAPI()
        bare.include_router(build_batches_router(runner))
        with TestClient(bare) as client:
            r_get = client.get("/v1/batches")
            assert r_get.status_code == 403
            r_post = client.post(
                "/v1/batches",
                json={"steps": [{"path": "/v1/audio/speech"}]},
            )
            assert r_post.status_code == 403

    @pytest.mark.asyncio
    async def test_consumed_running_step_unpins_upstream_and_scheduled_step_keeps_inputs(self):
        s1_started = asyncio.Event()
        s1_release = asyncio.Event()
        u2_release = asyncio.Event()
        received_files: dict[str, bytes] = {}

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            if req.step_id == "u1":
                return DispatchResult(200, "application/octet-stream", b"A" * 60)
            if req.step_id == "s1":
                received_files["s1"] = req.files["f"][1]
                s1_started.set()
                await s1_release.wait()
                return _ok(b'{"step": "s1"}')
            if req.step_id == "u2":
                await u2_release.wait()
                return DispatchResult(200, "application/octet-stream", b"B" * 60)
            if req.step_id == "s2":
                received_files["s2"] = req.files["f"][1]
                return _ok(b'{"step": "s2"}')
            raise AssertionError(f"unexpected step {req.step_id}")

        runner = _runner(dispatch, max_artifact_bytes=100)
        try:
            batch = await runner.submit({
                "steps": [
                    {"id": "u1", "path": "/v1/audio/speech"},
                    {
                        "id": "s1",
                        "path": "/v1/audio/transcriptions",
                        "files": {"f": {"from_step": "u1"}},
                    },
                    {"id": "u2", "path": "/v1/audio/speech"},
                    {
                        "id": "s2",
                        "path": "/v1/audio/transcriptions",
                        "files": {"f": {"from_step": "u2"}},
                    },
                ],
            })
            # Wait until s1 is running (has already consumed u1).
            await s1_started.wait()
            assert "u1" not in batch.referenced_upstream_steps()

            # Let u2 finish (60 + 60 = 120 > 100 cap): Tier 2 evicts already-consumed u1,
            # while s2 (just scheduled by _advance before _enforce_artifact_cap) still
            # receives u2's intact bytes!
            u2_release.set()
            await _wait_until(lambda: batch.steps_by_id["s2"].state == "done")
            assert batch.steps_by_id["u1"].output_evicted is True
            assert received_files["s2"] == b"B" * 60
            assert runner._total_artifact_bytes <= 100

            s1_release.set()
            await _wait_until(lambda: batch.is_terminal)
            assert batch.state == "done"
            assert received_files["s1"] == b"A" * 60
        finally:
            await runner.shutdown()

    @pytest.mark.asyncio
    async def test_bounded_send_content_length_trip_skips_server_error_handler(self):
        from fastapi.responses import Response

        downstream = FastAPI()
        exception_handler_calls = 0

        @downstream.exception_handler(Exception)
        async def _on_unhandled(_request, _exc):
            nonlocal exception_handler_calls
            exception_handler_calls += 1
            return Response(content=b"500", status_code=500)

        @downstream.post("/v1/audio/speech")
        async def declared_large():
            return Response(content=b"z" * 512, status_code=200, media_type="audio/wav")

        runner = BatchRunner(
            dispatch_fn=make_asgi_dispatcher(downstream, max_step_output_bytes=256),
            check_route=_any_route,
            max_step_output_bytes=256,
        )
        try:
            batch = await runner.submit({
                "steps": [{"id": "big", "path": "/v1/audio/speech", "body": {}}],
            })
            await _wait_until(lambda: batch.is_terminal)
            step = batch.steps_by_id["big"]
            assert step.state == "failed"
            assert step.error_detail is not None
            assert step.error_detail["code"] == "step_output_too_large"
            assert exception_handler_calls == 0
        finally:
            await runner.shutdown()

