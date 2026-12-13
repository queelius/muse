"""Unit tests for the async locality-scheduled batch/DAG submission engine."""
from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response
import httpx
import pytest

from muse.cli_impl.submit import (
    INLINE_JSON_MAX_BYTES,
    DispatchRequest,
    DispatchResult,
    ModelPlacement,
    StepInput,
    SubmitScheduler,
    build_submit_router,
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


class FakeGpuRuntime:
    """Simulates a GPU/CPU pool with explicit load tracking & LRU eviction."""

    def __init__(
        self,
        *,
        vram_gb: float = 8.0,
        ram_gb: float = 32.0,
        models: dict[str, tuple[str, float]] | None = None,
        initial_loaded: list[str] | None = None,
    ) -> None:
        self.vram_gb = vram_gb
        self.ram_gb = ram_gb
        self.models: dict[str, tuple[str, float]] = dict(models or {})
        self.loaded: list[str] = list(initial_loaded or [])
        self.load_events: list[str] = []
        self.evict_events: list[str] = []

    def free_gb(self, pool: str) -> float:
        cap = self.vram_gb if pool == "cuda" else self.ram_gb
        used = sum(
            self.models[m][1]
            for m in self.loaded
            if m in self.models and self.models[m][0] == pool
        )
        return max(0.0, cap - used)

    def snapshot(self):
        return (
            set(self.loaded),
            {"cuda": self.free_gb("cuda"), "cpu": self.free_gb("cpu")},
            lambda m: ModelPlacement(*self.models.get(m, ("cuda", 6.0))),
        )

    def ensure_loaded(self, model_id: str) -> None:
        if model_id in self.loaded:
            # Refresh LRU order
            self.loaded.remove(model_id)
            self.loaded.append(model_id)
            return
        pool, need = self.models.get(model_id, ("cuda", 6.0))
        while self.free_gb(pool) < need:
            victim = next(
                (m for m in self.loaded if self.models.get(m, ("cuda", 0.0))[0] == pool),
                None,
            )
            if victim is None:
                break
            self.loaded.remove(victim)
            self.evict_events.append(victim)
        self.loaded.append(model_id)
        self.load_events.append(model_id)


def _passthrough_validator(step: StepInput) -> str | None:
    if isinstance(step.body, dict) and "model" in step.body:
        return step.body["model"]
    if isinstance(step.query, dict) and "model" in step.query:
        return step.query["model"]
    return None


async def _wait_until(predicate, *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.005)


def _make_app(scheduler: SubmitScheduler) -> FastAPI:
    app = FastAPI()
    app.include_router(build_submit_router(scheduler))
    return app


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


# ---------------------------------------------------------------------------
# 1. Upfront validation (atomic, real gateway route & catalog checks)
# ---------------------------------------------------------------------------

class TestUpfrontValidation:
    @pytest.fixture
    def patched_catalog(self, monkeypatch):
        from muse.cli_impl import gateway

        catalog = {
            "kokoro-82m": {"enabled": True, "modality": "audio/speech"},
            "qwen-chat": {"enabled": True, "modality": "chat/completion"},
            "disabled-tts": {"enabled": False, "modality": "audio/speech"},
            "m2m100": {"enabled": True, "modality": "text/translation"},
        }
        manifests = {
            "kokoro-82m": {"model_id": "kokoro-82m", "modality": "audio/speech"},
            "qwen-chat": {"model_id": "qwen-chat", "modality": "chat/completion"},
            "disabled-tts": {"model_id": "disabled-tts", "modality": "audio/speech"},
            "m2m100": {"model_id": "m2m100", "modality": "text/translation"},
        }

        monkeypatch.setattr(gateway, "_read_catalog", lambda: catalog)
        monkeypatch.setattr(
            gateway,
            "get_manifest",
            lambda mid: manifests[mid] if mid in manifests else (_ for _ in ()).throw(KeyError(mid)),
        )
        monkeypatch.setattr(
            gateway,
            "_resolve_default_model",
            lambda mod: next(
                (k for k, v in catalog.items() if v["modality"] == mod and v["enabled"]),
                None,
            ),
        )
        return catalog

    async def test_unknown_route_404_with_suggestion(self, patched_catalog):
        dispatched: list[DispatchRequest] = []

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            dispatched.append(req)
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(dispatch_fn=dispatch)
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/spech", "body": {"model": "kokoro-82m"}}],
                })
            assert r.status_code == 404
            err = r.json()["error"]
            assert err["code"] == "not_found"
            assert "/v1/audio/speech" in err["message"]
            assert dispatched == []
        finally:
            await sched.shutdown()

    async def test_wrong_method_405_with_allow_header(self, patched_catalog):
        sched = SubmitScheduler(dispatch_fn=lambda _r: asyncio.sleep(0))
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/submit", json={
                    "steps": [{"method": "GET", "path": "/v1/audio/speech", "query": {"model": "kokoro-82m"}}],
                })
            assert r.status_code == 405
            assert r.json()["error"]["code"] == "method_not_allowed"
            assert "POST" in r.headers.get("allow", "")
        finally:
            await sched.shutdown()

    @pytest.mark.parametrize(
        "forbidden_path",
        ["/v1/submit", "/v1/submit/abc123", "/v1/admin/workers", "/v1/telemetry/report", "/health"],
    )
    async def test_recursive_and_control_plane_routes_rejected_400(
        self, patched_catalog, forbidden_path,
    ):
        sched = SubmitScheduler(dispatch_fn=lambda _r: asyncio.sleep(0))
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/submit", json={
                    "steps": [{"method": "POST", "path": forbidden_path, "body": {}}],
                })
            assert r.status_code == 400
            assert r.json()["error"]["code"] == "invalid_route"
        finally:
            await sched.shutdown()

    async def test_modality_mismatch_400(self, patched_catalog):
        sched = SubmitScheduler(dispatch_fn=lambda _r: asyncio.sleep(0))
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/submit", json={
                    "steps": [
                        {
                            "path": "/v1/chat/completions",
                            "body": {"model": "kokoro-82m", "messages": []},
                        }
                    ],
                })
            assert r.status_code == 400
            err = r.json()["error"]
            assert err["code"] == "modality_mismatch"
            assert "audio/speech" in err["message"]
            assert "chat/completion" in err["message"]
        finally:
            await sched.shutdown()

    async def test_disabled_model_409_and_missing_model_404(self, patched_catalog):
        sched = SubmitScheduler(dispatch_fn=lambda _r: asyncio.sleep(0))
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r_dis = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"model": "disabled-tts"}}],
                })
                r_miss = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"model": "no-such-model"}}],
                })
                r_req = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"input": "hi"}}],
                })
            assert r_dis.status_code == 409
            assert r_dis.json()["error"]["code"] == "model_disabled"
            assert r_miss.status_code == 404
            assert r_miss.json()["error"]["code"] == "model_not_found"
            assert r_req.status_code == 400
            assert r_req.json()["error"]["code"] == "model_required"
        finally:
            await sched.shutdown()

    async def test_atomic_rejection_and_model_optional_and_light_routes(self, patched_catalog):
        seen: list[DispatchRequest] = []

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            seen.append(req)
            return DispatchResult(200, "application/json", b'{"ok": true}')

        sched = SubmitScheduler(dispatch_fn=dispatch)
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                # Step 1 valid, step 2 invalid -> entire batch rejected, nothing dispatched
                r_bad = await c.post("/v1/submit", json={
                    "steps": [
                        {"id": "good", "path": "/v1/audio/speech", "body": {"model": "kokoro-82m", "input": "hi"}},
                        {"id": "bad", "path": "/v1/audio/speech", "body": {"model": "disabled-tts", "input": "hi"}},
                    ],
                })
                assert r_bad.status_code == 409
                assert sched.summary() == {"active_batches": 0, "queued_steps": 0, "running_steps": 0}
                assert seen == []

                # Model-optional (/v1/translate) resolves default m2m100; light route allows model=None
                r_ok = await c.post("/v1/submit", json={
                    "steps": [
                        {"id": "tr", "path": "/v1/translate", "body": {"q": "hello", "source": "en", "target": "es"}},
                        {"id": "voices", "method": "GET", "path": "/v1/audio/speech/voices"},
                    ],
                })
                assert r_ok.status_code == 202
                data = r_ok.json()
                by_id = {s["id"]: s for s in data["steps"]}
                assert by_id["tr"]["model"] == "m2m100"
                assert by_id["voices"]["model"] is None

                await _wait_until(lambda: sched.get_batch(data["batch_id"]).is_terminal)
                assert len(seen) == 2
        finally:
            await sched.shutdown()

    async def test_dag_cycles_missing_deps_and_step_constraints(self):
        sched = SubmitScheduler(
            dispatch_fn=lambda _r: asyncio.sleep(0),
            validate_step=_passthrough_validator,
            max_steps=3,
        )
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                # Missing dep
                r1 = await c.post("/v1/submit", json={
                    "steps": [{"id": "a", "path": "/v1/audio/speech", "depends_on": ["missing"]}],
                })
                assert r1.status_code == 400
                assert r1.json()["error"]["code"] == "invalid_dependency"

                # Self-dep
                r2 = await c.post("/v1/submit", json={
                    "steps": [{"id": "a", "path": "/v1/audio/speech", "depends_on": ["a"]}],
                })
                assert r2.status_code == 400
                assert r2.json()["error"]["code"] == "invalid_dependency"

                # 2-node cycle
                r3 = await c.post("/v1/submit", json={
                    "steps": [
                        {"id": "a", "path": "/v1/audio/speech", "depends_on": ["b"]},
                        {"id": "b", "path": "/v1/audio/speech", "depends_on": ["a"]},
                    ],
                })
                assert r3.status_code == 400
                assert r3.json()["error"]["code"] == "invalid_dependency"
                assert "cycle" in r3.json()["error"]["message"].lower()

                # Cycle introduced via files.from_step
                r4 = await c.post("/v1/submit", json={
                    "steps": [
                        {"id": "a", "path": "/v1/audio/speech", "files": {"f": {"from_step": "b"}}},
                        {"id": "b", "path": "/v1/audio/speech", "depends_on": ["a"]},
                    ],
                })
                assert r4.status_code == 400
                assert r4.json()["error"]["code"] == "invalid_dependency"

                # Duplicate step id & invalid step id & too many steps & empty
                r_dup = await c.post("/v1/submit", json={
                    "steps": [
                        {"id": "dup", "path": "/v1/audio/speech"},
                        {"id": "dup", "path": "/v1/audio/speech"},
                    ],
                })
                assert r_dup.status_code == 400
                assert r_dup.json()["error"]["code"] == "duplicate_step_id"

                r_bad_id = await c.post("/v1/submit", json={
                    "steps": [{"id": "../evil", "path": "/v1/audio/speech"}],
                })
                assert r_bad_id.status_code == 400
                assert r_bad_id.json()["error"]["code"] == "invalid_step_id"

                r_too_many = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech"} for _ in range(4)],
                })
                assert r_too_many.status_code == 400
                assert r_too_many.json()["error"]["code"] == "too_many_steps"

                r_empty = await c.post("/v1/submit", json={"steps": []})
                assert r_empty.status_code == 400
        finally:
            await sched.shutdown()


# ---------------------------------------------------------------------------
# 2. Multi-agent locality scheduling
# ---------------------------------------------------------------------------

class TestLocalityScheduling:
    async def test_interleaved_batches_grouped_by_model_two_loads_not_four(self):
        """Two batches interleaved A, B and A, B execute A, A then B, B (2 loads, not 4)."""
        gpu = FakeGpuRuntime(vram_gb=8.0, models={"A": ("cuda", 6.0), "B": ("cuda", 6.0)})
        executed: list[tuple[str, str]] = []
        gate = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            await gate.wait()
            assert req.model is not None
            gpu.ensure_loaded(req.model)
            executed.append((req.step_id, req.model))
            await asyncio.sleep(0.01)
            return DispatchResult(200, "application/json", json.dumps({"step": req.step_id}).encode())

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            runtime_state_fn=gpu.snapshot,
            validate_step=_passthrough_validator,
            max_parallel_steps=4,
            max_parallel_per_model=1,
        )
        try:
            # Submit both batches before letting the first step finish so all 4 are visible.
            b1 = await sched.submit({
                "steps": [
                    {"id": "a1", "path": "/v1/audio/speech", "body": {"model": "A"}},
                    {"id": "b1", "path": "/v1/audio/speech", "body": {"model": "B"}},
                ],
            })
            b2 = await sched.submit({
                "steps": [
                    {"id": "a2", "path": "/v1/audio/speech", "body": {"model": "A"}},
                    {"id": "b2", "path": "/v1/audio/speech", "body": {"model": "B"}},
                ],
            })
            gate.set()
            await _wait_until(lambda: b1.is_terminal and b2.is_terminal)

            models_order = [m for _, m in executed]
            assert models_order == ["A", "A", "B", "B"]
            assert gpu.load_events == ["A", "B"]
            assert len(gpu.load_events) == 2
        finally:
            await sched.shutdown()

    async def test_tier2_locality_scoring_prefers_larger_model_group(self):
        """When VRAM holds idle X, model C (3 queued steps) beats B (1 queued step)."""
        gpu = FakeGpuRuntime(
            vram_gb=8.0,
            models={"X": ("cuda", 6.0), "B": ("cuda", 6.0), "C": ("cuda", 6.0)},
            initial_loaded=["X"],
        )
        executed: list[str] = []

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            assert req.model is not None
            gpu.ensure_loaded(req.model)
            executed.append(req.model)
            await asyncio.sleep(0.005)
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            runtime_state_fn=gpu.snapshot,
            validate_step=_passthrough_validator,
        )
        try:
            # Single batch with B first, then three C steps: C's locality score (30) > B (10).
            batch = await sched.submit({
                "steps": [
                    {"id": "b1", "path": "/v1/audio/speech", "body": {"model": "B"}},
                    {"id": "c1", "path": "/v1/audio/speech", "body": {"model": "C"}},
                    {"id": "c2", "path": "/v1/audio/speech", "body": {"model": "C"}},
                    {"id": "c3", "path": "/v1/audio/speech", "body": {"model": "C"}},
                ],
            })
            await _wait_until(lambda: batch.is_terminal)

            assert executed == ["C", "C", "C", "B"]
            assert gpu.load_events == ["C", "B"]
        finally:
            await sched.shutdown()

    async def test_dynamic_online_arrival_runs_on_resident_model_before_evicting(self):
        """While A1 runs and B1 waits, a newly submitted A_new jumps ahead of B1 via Tier 0."""
        gpu = FakeGpuRuntime(
            vram_gb=8.0,
            models={"A": ("cuda", 6.0), "B": ("cuda", 6.0)},
            initial_loaded=["A"],
        )
        a1_started = asyncio.Event()
        release_a1 = asyncio.Event()
        executed: list[str] = []

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            assert req.model is not None
            gpu.ensure_loaded(req.model)
            executed.append(req.step_id)
            if req.step_id == "a1":
                a1_started.set()
                await release_a1.wait()
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            runtime_state_fn=gpu.snapshot,
            validate_step=_passthrough_validator,
        )
        try:
            b1 = await sched.submit({
                "steps": [
                    {"id": "a1", "path": "/v1/audio/speech", "body": {"model": "A"}},
                    {"id": "b1", "path": "/v1/audio/speech", "body": {"model": "B"}},
                ],
            })
            await asyncio.wait_for(a1_started.wait(), timeout=1.0)

            # New batch for currently-resident A arrives while a1 is running.
            b2 = await sched.submit({
                "steps": [
                    {"id": "a_new", "path": "/v1/audio/speech", "body": {"model": "A"}},
                ],
            })
            release_a1.set()
            await _wait_until(lambda: b1.is_terminal and b2.is_terminal)

            assert executed == ["a1", "a_new", "b1"]
            assert gpu.load_events == ["B"]  # A was already resident; only B loaded
        finally:
            await sched.shutdown()

    async def test_anti_starvation_aging_beats_flood_of_fresh_resident_steps(self):
        """An old Tier-2 step for B eventually preempts fresh Tier-0 A steps once starved."""
        clock = FakeClock(100.0)
        gpu = FakeGpuRuntime(
            vram_gb=8.0,
            models={"A": ("cuda", 6.0), "B": ("cuda", 6.0)},
            initial_loaded=["A"],
        )
        a1_started = asyncio.Event()
        release_a1 = asyncio.Event()
        a2_started = asyncio.Event()
        release_a2 = asyncio.Event()
        executed: list[str] = []

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            assert req.model is not None
            gpu.ensure_loaded(req.model)
            executed.append(req.step_id)
            if req.step_id == "a1":
                a1_started.set()
                await release_a1.wait()
            elif req.step_id == "a2":
                a2_started.set()
                await release_a2.wait()
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            runtime_state_fn=gpu.snapshot,
            validate_step=_passthrough_validator,
            starvation_seconds=30.0,
            clock=clock,
        )
        try:
            # t = 100: a1 (Tier 0) and b1 (Tier 2) submitted together. a1 starts.
            b_init = await sched.submit({
                "steps": [
                    {"id": "a1", "path": "/v1/audio/speech", "body": {"model": "A"}},
                    {"id": "b1", "path": "/v1/audio/speech", "body": {"model": "B"}},
                ],
            })
            await asyncio.wait_for(a1_started.wait(), timeout=1.0)

            # t = 110 (b1 age = 10s < 30s): fresh a2 arrives -> still beats b1 via Tier 0!
            clock.advance(10.0)
            b_a2 = await sched.submit({
                "steps": [{"id": "a2", "path": "/v1/audio/speech", "body": {"model": "A"}}],
            })
            release_a1.set()
            await asyncio.wait_for(a2_started.wait(), timeout=1.0)
            assert executed == ["a1", "a2"]

            # t = 135 (b1 age = 35s >= 30s, STARVED!): fresh a3 arrives -> b1 MUST beat a3!
            clock.advance(25.0)
            b_a3 = await sched.submit({
                "steps": [{"id": "a3", "path": "/v1/audio/speech", "body": {"model": "A"}}],
            })
            release_a2.set()
            await _wait_until(lambda: b_init.is_terminal and b_a2.is_terminal and b_a3.is_terminal)

            assert executed == ["a1", "a2", "b1", "a3"]
        finally:
            await sched.shutdown()

    async def test_coresident_tier1_parallel_dispatch_and_tier2_anti_thrash(self):
        """Tier-0 and Tier-1 fitting models dispatch in parallel with a running Tier-2 model,
        while a second Tier-2 model on the same pool is blocked until the pool is quiescent."""
        # Total VRAM 10 GB. R (2 GB) is resident -> 8 GB free.
        # X (9 GB) and Y (9 GB) do not fit in 8 GB -> both Tier 2 on "cuda".
        # F (4 GB) fits in 8 GB -> Tier 1 on "cuda".
        # Z (4 GB) is on "cpu" (2 GB free -> Tier 2 on "cpu", DIFFERENT pool!).
        gpu = FakeGpuRuntime(
            vram_gb=10.0,
            ram_gb=2.0,
            models={
                "R": ("cuda", 2.0),
                "F": ("cuda", 4.0),
                "X": ("cuda", 9.0),
                "Y": ("cuda", 9.0),
                "Z": ("cpu", 4.0),
            },
            initial_loaded=["R"],
        )

        x_started = asyncio.Event()
        release_x = asyncio.Event()
        r_started = asyncio.Event()
        f_started = asyncio.Event()
        z_started = asyncio.Event()
        y_started = asyncio.Event()
        concurrent_with_x: set[str] = set()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            sid = req.step_id
            if sid == "x1":
                x_started.set()
                await release_x.wait()
                return DispatchResult(200, "application/json", b"{}")
            if x_started.is_set() and not release_x.is_set():
                concurrent_with_x.add(sid)
            if sid == "r1":
                r_started.set()
            elif sid == "f1":
                f_started.set()
            elif sid == "z1":
                z_started.set()
            elif sid == "y1":
                y_started.set()
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            runtime_state_fn=gpu.snapshot,
            validate_step=_passthrough_validator,
            max_parallel_steps=4,
        )
        try:
            # First launch Tier-2 X on cuda.
            bx = await sched.submit({
                "steps": [{"id": "x1", "path": "/v1/audio/speech", "body": {"model": "X"}}],
            })
            await asyncio.wait_for(x_started.wait(), timeout=1.0)

            # Now submit: Y (Tier 2 cuda - MUST WAIT), R (Tier 0 cuda - PARALLEL),
            # F (Tier 1 cuda - PARALLEL), Z (Tier 2 cpu - PARALLEL).
            bm = await sched.submit({
                "steps": [
                    {"id": "y1", "path": "/v1/audio/speech", "body": {"model": "Y"}},
                    {"id": "r1", "path": "/v1/audio/speech", "body": {"model": "R"}},
                    {"id": "f1", "path": "/v1/audio/speech", "body": {"model": "F"}},
                    {"id": "z1", "path": "/v1/audio/speech", "body": {"model": "Z"}},
                ],
            })
            await asyncio.wait_for(
                asyncio.gather(r_started.wait(), f_started.wait(), z_started.wait()),
                timeout=1.0,
            )
            # Anti-thrash: y1 MUST NOT have started while x1 is running on cuda!
            assert not y_started.is_set()
            assert {"r1", "f1", "z1"} <= concurrent_with_x
            assert "y1" not in concurrent_with_x

            release_x.set()
            await asyncio.wait_for(y_started.wait(), timeout=1.0)
            await _wait_until(lambda: bx.is_terminal and bm.is_terminal)
        finally:
            await sched.shutdown()


# ---------------------------------------------------------------------------
# 3. DAG execution, binary `files.from_step` chaining & failure cascade
# ---------------------------------------------------------------------------

class TestDagAndBinaryChaining:
    async def test_dag_binary_chaining_end_to_end_via_asgi_dispatcher(self):
        """Real ASGI dispatch: step 1 outputs binary WAV -> step 2 receives multipart file + form fields."""
        downstream = FastAPI()
        received_upload: dict[str, Any] = {}

        @downstream.post("/v1/audio/speech")
        async def synth(payload: dict):
            raw = f"WAV:{payload['input']}".encode()
            return Response(content=raw, media_type="audio/wav")

        @downstream.post("/v1/audio/transcriptions")
        async def transcribe(
            model: str = Form(...),
            language: str = Form("en"),
            file: UploadFile = File(...),
        ):
            data = await file.read()
            received_upload.update({
                "model": model,
                "language": language,
                "filename": file.filename,
                "content_type": file.content_type,
                "bytes": data,
            })
            return JSONResponse({"text": data.decode(), "lang": language})

        sched = SubmitScheduler(
            dispatch_fn=make_asgi_dispatcher(downstream),
            validate_step=_passthrough_validator,
        )
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                # Note: `transcribe` omits `depends_on` — `files.file.from_step` auto-adds it!
                r = await c.post("/v1/submit", json={
                    "steps": [
                        {
                            "id": "tts",
                            "path": "/v1/audio/speech",
                            "body": {"model": "kokoro-82m", "input": "hello world"},
                        },
                        {
                            "id": "asr",
                            "path": "/v1/audio/transcriptions",
                            "body": {"model": "whisper-tiny", "language": "en"},
                            "files": {
                                "file": {"from_step": "tts", "filename": "clip.wav"},
                            },
                        },
                    ],
                })
                assert r.status_code == 202
                batch_id = r.json()["batch_id"]
                assert r.json()["steps"][1]["depends_on"] == ["tts"]

                await _wait_until(lambda: sched.get_batch(batch_id).is_terminal)

                status = (await c.get(f"/v1/submit/{batch_id}")).json()
                assert status["state"] == "done"
                by_id = {s["id"]: s for s in status["steps"]}

                assert by_id["tts"]["status_code"] == 200
                assert by_id["tts"]["content_type"] == "audio/wav"
                assert by_id["tts"]["result"] is None  # binary is not inlined
                expected_wav = b"WAV:hello world"
                assert by_id["tts"]["output_bytes"] == len(expected_wav)
                assert by_id["tts"]["output_sha256"] == hashlib.sha256(expected_wav).hexdigest()
                assert by_id["tts"]["output_url"] == f"/v1/submit/{batch_id}/steps/tts/output"

                assert by_id["asr"]["status_code"] == 200
                assert by_id["asr"]["result"] == {"text": "WAV:hello world", "lang": "en"}

                # Verify upstream content-type was inherited when omitted on file spec.
                assert received_upload == {
                    "model": "whisper-tiny",
                    "language": "en",
                    "filename": "clip.wav",
                    "content_type": "audio/wav",
                    "bytes": expected_wav,
                }

                # Fetch raw binary output via /output endpoint.
                raw_resp = await c.get(by_id["tts"]["output_url"])
                assert raw_resp.status_code == 200
                assert raw_resp.content == expected_wav
                assert raw_resp.headers["content-type"].startswith("audio/wav")
        finally:
            await sched.shutdown()

    async def test_dependency_failure_cascades_transitively_to_skipped(self):
        async def dispatch(req: DispatchRequest) -> DispatchResult:
            if req.step_id == "root":
                return DispatchResult(
                    500,
                    "application/json",
                    json.dumps({"error": {"code": "boom", "message": "worker crashed"}}).encode(),
                )
            return DispatchResult(200, "application/json", b'{"ok": true}')

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            validate_step=_passthrough_validator,
        )
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/submit", json={
                    "steps": [
                        {"id": "root", "path": "/v1/audio/speech", "body": {"model": "m1"}},
                        {"id": "mid", "path": "/v1/audio/speech", "body": {"model": "m1"}, "depends_on": ["root"]},
                        {"id": "leaf", "path": "/v1/audio/speech", "body": {"model": "m1"}, "depends_on": ["mid"]},
                        {"id": "independent", "path": "/v1/audio/speech", "body": {"model": "m2"}},
                    ],
                })
                batch_id = r.json()["batch_id"]
                await _wait_until(lambda: sched.get_batch(batch_id).is_terminal)

                body = (await c.get(f"/v1/submit/{batch_id}")).json()
                assert body["state"] == "partial"
                assert body["counts"] == {
                    "total": 4,
                    "queued": 0,
                    "running": 0,
                    "done": 1,
                    "failed": 1,
                    "skipped": 2,
                    "cancelled": 0,
                }
                by_id = {s["id"]: s for s in body["steps"]}
                assert by_id["root"]["state"] == "failed"
                assert "worker crashed" in by_id["root"]["error"]
                assert by_id["mid"]["state"] == "skipped"
                assert "root" in by_id["mid"]["error"]
                assert by_id["leaf"]["state"] == "skipped"
                assert "mid" in by_id["leaf"]["error"]
                assert by_id["independent"]["state"] == "done"

                # Failed/skipped step outputs return 409 step_not_ready.
                r_out = await c.get(f"/v1/submit/{batch_id}/steps/root/output")
                assert r_out.status_code == 409
                assert r_out.json()["error"]["code"] == "step_not_ready"
        finally:
            await sched.shutdown()


# ---------------------------------------------------------------------------
# 4. Cancellation, Output Retrieval, Artifact Eviction, Retention & Lifecycle
# ---------------------------------------------------------------------------

class TestLifecycleAndMemoryBounds:
    async def test_cancel_batch_cancels_queued_and_lets_running_finish(self):
        step1_started = asyncio.Event()
        release_step1 = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            if req.step_id == "s1":
                step1_started.set()
                await release_step1.wait()
            return DispatchResult(200, "application/json", b'{"done": true}')

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            validate_step=_passthrough_validator,
            max_parallel_steps=1,
        )
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r = await c.post("/v1/submit", json={
                    "steps": [
                        {"id": "s1", "path": "/v1/audio/speech", "body": {"model": "m1"}},
                        {"id": "s2", "path": "/v1/audio/speech", "body": {"model": "m1"}},
                        {"id": "s3", "path": "/v1/audio/speech", "body": {"model": "m1"}, "depends_on": ["s1"]},
                    ],
                })
                batch_id = r.json()["batch_id"]
                await asyncio.wait_for(step1_started.wait(), timeout=1.0)

                # While running, output of s1 is 409 step_not_ready.
                r_not_ready = await c.get(f"/v1/submit/{batch_id}/steps/s1/output")
                assert r_not_ready.status_code == 409
                assert r_not_ready.json()["error"]["code"] == "step_not_ready"

                # Cancel batch while s1 is running.
                r_del = await c.delete(f"/v1/submit/{batch_id}")
                assert r_del.status_code == 200
                del_body = r_del.json()
                assert del_body["state"] == "running"  # s1 still running
                by_id = {s["id"]: s for s in del_body["steps"]}
                assert by_id["s1"]["state"] == "running"
                assert by_id["s2"]["state"] == "cancelled"
                assert by_id["s3"]["state"] == "cancelled"

                release_step1.set()
                await _wait_until(lambda: sched.get_batch(batch_id).is_terminal)

                final = (await c.get(f"/v1/submit/{batch_id}")).json()
                assert final["state"] == "partial"
                assert final["finished_at"] is not None
                final_by_id = {s["id"]: s for s in final["steps"]}
                assert final_by_id["s1"]["state"] == "done"
                assert final_by_id["s2"]["state"] == "cancelled"
                assert final_by_id["s3"]["state"] == "cancelled"
        finally:
            await sched.shutdown()

    async def test_artifact_memory_cap_evicts_oldest_finished_batch_returns_410(self):
        clock = FakeClock(500.0)

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            payload = (req.step_id.encode() * 20)[:60]
            return DispatchResult(200, "application/octet-stream", payload)

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            validate_step=_passthrough_validator,
            max_artifact_bytes=100,
            clock=clock,
        )
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r1 = await c.post("/v1/submit", json={
                    "steps": [{"id": "old", "path": "/v1/audio/speech", "body": {"model": "m1"}}],
                })
                b1 = r1.json()["batch_id"]
                await _wait_until(lambda: sched.get_batch(b1).is_terminal)

                # b1 output is 60 bytes <= 100 -> available.
                assert (await c.get(f"/v1/submit/{b1}/steps/old/output")).status_code == 200

                clock.advance(5.0)
                r2 = await c.post("/v1/submit", json={
                    "steps": [{"id": "new", "path": "/v1/audio/speech", "body": {"model": "m1"}}],
                })
                b2 = r2.json()["batch_id"]
                await _wait_until(lambda: sched.get_batch(b2).is_terminal)

                # Total was 120 > 100 -> oldest finished batch (b1) evicted; b2 stays intact!
                r_evicted = await c.get(f"/v1/submit/{b1}/steps/old/output")
                assert r_evicted.status_code == 410
                assert r_evicted.json()["error"]["code"] == "output_evicted"

                # Metadata for b1 is still preserved.
                b1_meta = (await c.get(f"/v1/submit/{b1}")).json()
                assert b1_meta["state"] == "done"
                assert b1_meta["steps"][0]["output_bytes"] == 60
                assert b1_meta["steps"][0]["output_evicted"] is True
                assert b1_meta["steps"][0]["output_url"] is None

                # Newer batch output still works.
                r_ok = await c.get(f"/v1/submit/{b2}/steps/new/output")
                assert r_ok.status_code == 200
                assert len(r_ok.content) == 60
        finally:
            await sched.shutdown()

    async def test_large_json_not_inlined_and_list_ordering_and_reaping(self):
        clock = FakeClock(10.0)
        large_json = json.dumps({"pad": "x" * (INLINE_JSON_MAX_BYTES + 100)}).encode()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            if req.step_id == "big":
                return DispatchResult(200, "application/json", large_json)
            return DispatchResult(200, "application/json", b'{"small": 1}')

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            validate_step=_passthrough_validator,
            retention_seconds=60.0,
            clock=clock,
        )
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                r1 = await c.post("/v1/submit", json={
                    "steps": [{"id": "big", "path": "/v1/audio/speech", "body": {"model": "m1"}}],
                })
                b1 = r1.json()["batch_id"]
                await _wait_until(lambda: sched.get_batch(b1).is_terminal)

                # Large JSON (> 256 KiB) is NOT inlined in `result`, but retrievable via /output.
                b1_data = (await c.get(f"/v1/submit/{b1}")).json()
                assert b1_data["steps"][0]["result"] is None
                assert b1_data["steps"][0]["output_bytes"] == len(large_json)
                assert (await c.get(b1_data["steps"][0]["output_url"])).content == large_json

                clock.advance(1.0)
                r2 = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"model": "m1"}}],
                })
                b2 = r2.json()["batch_id"]
                assert r2.json()["steps"][0]["id"] == "step-1"  # default id
                await _wait_until(lambda: sched.get_batch(b2).is_terminal)

                # GET /v1/submit returns newest first + aggregate counts.
                listing = (await c.get("/v1/submit")).json()
                assert listing["object"] == "list"
                assert [item["batch_id"] for item in listing["data"]] == [b2, b1]
                assert listing["queued_steps"] == 0
                assert listing["running_steps"] == 0

                # Advance past retention_seconds -> lazy reap removes expired terminal batches.
                clock.advance(65.0)
                listing_after = (await c.get("/v1/submit")).json()
                assert listing_after["data"] == []

                # Missing batch / step return 404.
                r_404 = await c.get(f"/v1/submit/{b1}")
                assert r_404.status_code == 404
                assert r_404.json()["error"]["code"] == "batch_not_found"
        finally:
            await sched.shutdown()

    async def test_summary_and_shutdown_cancel_queued_steps(self):
        started = asyncio.Event()
        block = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            started.set()
            await block.wait()
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            validate_step=_passthrough_validator,
            max_parallel_steps=1,
        )
        batch = await sched.submit({
            "steps": [
                {"id": "s1", "path": "/v1/audio/speech", "body": {"model": "m1"}},
                {"id": "s2", "path": "/v1/audio/speech", "body": {"model": "m1"}},
            ],
        })
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert sched.summary() == {
            "active_batches": 1,
            "queued_steps": 1,
            "running_steps": 1,
        }

        await sched.shutdown()
        assert batch.steps_by_id["s2"].state == "cancelled"
        assert sched.summary() == {
            "active_batches": 0,
            "queued_steps": 0,
            "running_steps": 0,
        }

    async def test_max_batches_evicts_terminal_and_rejects_when_all_active(self):
        block = asyncio.Event()
        started = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            started.set()
            if req.body and req.body.get("hold"):
                await block.wait()
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            validate_step=_passthrough_validator,
            max_batches=2,
            max_parallel_steps=2,
        )
        app = _make_app(sched)
        try:
            async with _client(app) as c:
                # Two active held batches fill max_batches=2.
                r1 = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"model": "m1", "hold": True}}],
                })
                r2 = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"model": "m2", "hold": True}}],
                })
                assert r1.status_code == 202 and r2.status_code == 202
                await asyncio.wait_for(started.wait(), timeout=1.0)

                # Third batch rejected with 503 too_many_batches while both are active.
                r3 = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"model": "m3"}}],
                })
                assert r3.status_code == 503
                assert r3.json()["error"]["code"] == "too_many_batches"

                # Once active batches finish, submitting a new batch evicts the oldest terminal one.
                block.set()
                b1_id = r1.json()["batch_id"]
                b2_id = r2.json()["batch_id"]
                await _wait_until(
                    lambda: sched.get_batch(b1_id).is_terminal and sched.get_batch(b2_id).is_terminal
                )
                r4 = await c.post("/v1/submit", json={
                    "steps": [{"path": "/v1/audio/speech", "body": {"model": "m3"}}],
                })
                assert r4.status_code == 202
                assert (await c.get(f"/v1/submit/{b1_id}")).status_code == 404
        finally:
            await sched.shutdown()

    async def test_active_dag_upstream_blob_protected_from_artifact_eviction(self):
        """An upstream output referenced by a queued downstream `files.from_step` must not be evicted."""
        step2_seen: list[bytes] = []
        allow_gate = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            if req.step_id == "s1":
                return DispatchResult(200, "audio/wav", b"A" * 80)
            if req.step_id == "gate":
                await allow_gate.wait()
                return DispatchResult(200, "application/json", b"{}")
            if req.step_id == "s2":
                assert req.files is not None
                step2_seen.append(req.files["file"][1])
                return DispatchResult(200, "application/json", b'{"ok":true}')
            return DispatchResult(200, "application/octet-stream", b"B" * 80)

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            runtime_state_fn=lambda: (
                {"m1", "m2", "m3", "mg"},
                {"cuda": 16.0},
                lambda _m: ModelPlacement("cuda", 1.0),
            ),
            validate_step=_passthrough_validator,
            max_artifact_bytes=100,
        )
        try:
            b_dag = await sched.submit({
                "steps": [
                    {"id": "s1", "path": "/v1/audio/speech", "body": {"model": "m1"}},
                    {"id": "gate", "path": "/v1/audio/speech", "body": {"model": "mg"}},
                    {
                        "id": "s2",
                        "path": "/v1/audio/transcriptions",
                        "body": {"model": "m2"},
                        "depends_on": ["gate"],
                        "files": {"file": {"from_step": "s1"}},
                    },
                ],
            })
            await _wait_until(lambda: b_dag.steps_by_id["s1"].state == "done")
            assert b_dag.steps_by_id["s2"].state == "queued"

            # Submit another batch whose 80-byte output pushes total to 160 > 100 while s2 is still queued.
            b_other = await sched.submit({
                "steps": [{"id": "other", "path": "/v1/audio/speech", "body": {"model": "m3"}}],
            })
            await _wait_until(lambda: b_other.is_terminal)

            # b_other's finished blob was evicted to stay <= 100, while s1's protected blob stayed intact!
            assert b_other.steps_by_id["other"].output_evicted is True
            assert b_dag.steps_by_id["s1"].output_evicted is False

            allow_gate.set()
            await _wait_until(lambda: b_dag.is_terminal)
            assert b_dag.state == "done"
            assert step2_seen == [b"A" * 80]
        finally:
            await sched.shutdown()

    async def test_priority_ordering_in_tier0_and_tier2(self):
        gpu = FakeGpuRuntime(
            vram_gb=8.0,
            models={"A": ("cuda", 6.0), "B": ("cuda", 6.0), "C": ("cuda", 6.0)},
            initial_loaded=["A"],
        )
        executed: list[str] = []
        hold = asyncio.Event()

        async def dispatch(req: DispatchRequest) -> DispatchResult:
            if req.step_id == "a_hold":
                await hold.wait()
            assert req.model is not None
            gpu.ensure_loaded(req.model)
            executed.append(req.step_id)
            return DispatchResult(200, "application/json", b"{}")

        sched = SubmitScheduler(
            dispatch_fn=dispatch,
            runtime_state_fn=gpu.snapshot,
            validate_step=_passthrough_validator,
        )
        try:
            batch = await sched.submit({
                "steps": [
                    {"id": "a_hold", "path": "/v1/audio/speech", "body": {"model": "A"}, "priority": 100},
                    {"id": "a_low", "path": "/v1/audio/speech", "body": {"model": "A"}, "priority": 1},
                    {"id": "a_high", "path": "/v1/audio/speech", "body": {"model": "A"}, "priority": 10},
                    {"id": "b_low", "path": "/v1/audio/speech", "body": {"model": "B"}, "priority": 0},
                    {"id": "c_high", "path": "/v1/audio/speech", "body": {"model": "C"}, "priority": 5},
                ],
            })
            await _wait_until(lambda: batch.steps_by_id["a_hold"].state == "running")
            hold.set()
            await _wait_until(lambda: batch.is_terminal)
            # Tier 0: a_high beats a_low; then Tier 2: c_high (score 10 + 25) beats b_low (score 10).
            assert executed == ["a_hold", "a_high", "a_low", "c_high", "b_low"]
        finally:
            await sched.shutdown()

    def test_default_runtime_state_reads_director_and_manifests(self, monkeypatch):
        import threading
        from types import SimpleNamespace
        from muse.cli_impl import gateway
        from muse.cli_impl.load_director import LoadEntry, PoolSnapshot
        from muse.cli_impl.submit import _default_runtime_state

        class FakeProbe:
            def gpu_free_gb(self) -> float:
                return 10.0

            def cpu_free_gb(self) -> float:
                return 24.0

        class FakeDirector:
            def __init__(self) -> None:
                self.lock = threading.RLock()
                self.loaded = {
                    "warm-gpu": LoadEntry(
                        model_id="warm-gpu",
                        worker_port=9001,
                        memory_gb=4.0,
                        refcount=0,
                        last_touched_at=0.0,
                        loaded_at=0.0,
                        pool="cuda",
                    ),
                }
                self.memory_probe = FakeProbe()

            def pool_snapshot(self, pool: str) -> PoolSnapshot:
                if pool == "cuda":
                    return PoolSnapshot(budget_gb=None, headroom_gb=1.0, remaining_gb=None, reserved_gb=1.5)
                return PoolSnapshot(budget_gb=None, headroom_gb=2.0, remaining_gb=None, reserved_gb=0.0)

        monkeypatch.setattr(gateway, "_read_catalog", lambda: {
            "cold-gpu": {"enabled": True, "modality": "audio/speech"},
            "cold-cpu": {"enabled": True, "modality": "audio/speech", "device_override": "cpu"},
        })
        monkeypatch.setattr(gateway, "get_manifest", lambda mid: {
            "cold-gpu": {"modality": "audio/speech", "capabilities": {"memory_gb": 5.0}},
            "cold-cpu": {"modality": "audio/speech", "capabilities": {"memory_gb": 1.5, "device": "cpu"}},
        }[mid])

        state = SimpleNamespace(director=FakeDirector(), device="auto")
        loaded, free_by_pool, model_info = _default_runtime_state(state)

        assert loaded == {"warm-gpu"}
        # cuda: 10.0 live - 1.0 headroom - 1.5 reserved = 7.5
        assert free_by_pool["cuda"] == pytest.approx(7.5)
        # cpu: 24.0 live - 2.0 headroom = 22.0
        assert free_by_pool["cpu"] == pytest.approx(22.0)
        assert model_info("warm-gpu") == ModelPlacement("cuda", 4.0)
        assert model_info("cold-gpu") == ModelPlacement("cuda", 5.0)
        assert model_info("cold-cpu") == ModelPlacement("cpu", 1.5)


class TestGatewaySubmitWiring:
    def test_gateway_exposes_submit_in_discovery_openapi_status_and_enforces_auth(
        self, monkeypatch, tmp_path,
    ):
        from fastapi.testclient import TestClient
        from muse.cli_impl.gateway import build_gateway
        from muse.core import config
        from muse.observability.store import TelemetryStore
        from tests.cli_impl.test_gateway_lazy import _make_state_with_director

        monkeypatch.setenv("MUSE_TELEMETRY_REQUIRE_AUTH", "false")
        config.reset_config()
        store = TelemetryStore(tmp_path / "telemetry.db")
        try:
            state = _make_state_with_director(acquire_port=9001)
            state.telemetry_store = store
            app = build_gateway(state=state)
            with TestClient(app) as client:
                root = client.get("/").json()
                assert root["submit"] == "/v1/submit"

                caps = client.get("/v1/capabilities").json()
                assert caps["server"]["links"]["submit"] == "/v1/submit"

                llms = client.get("/llms.txt").text
                assert "POST /v1/submit" in llms

                paths = client.get("/openapi.json").json()["paths"]
                assert "post" in paths["/v1/submit"]
                assert "get" in paths["/v1/submit"]
                assert "get" in paths["/v1/submit/{batch_id}"]
                assert "delete" in paths["/v1/submit/{batch_id}"]
                assert "get" in paths["/v1/submit/{batch_id}/steps/{step_id}/output"]

                st_resp = client.get("/status")
                assert st_resp.status_code == 200, st_resp.text
                st = st_resp.json()
                assert st["submit_queue"] == {
                    "active_batches": 0,
                    "queued_steps": 0,
                    "running_steps": 0,
                }

                # Inference token auth gates /v1/submit just like modality routes.
                monkeypatch.setenv("MUSE_INFERENCE_TOKEN", "secret-token")
                config.reset_config()
                r_unauth = client.get("/v1/submit")
                assert r_unauth.status_code == 401
                r_auth = client.get(
                    "/v1/submit",
                    headers={"Authorization": "Bearer secret-token"},
                )
                assert r_auth.status_code == 200
                assert r_auth.json()["object"] == "list"
        finally:
            config.reset_config()
