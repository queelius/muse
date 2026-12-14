"""End-to-end HTTP clients using a real director and synthetic workers."""
import asyncio
import sqlite3
import time
from contextlib import closing
from unittest.mock import patch

import httpx
import pytest

from muse.cli_impl.idle_sweeper import IdleSweeper
from muse.observability.recorder import TelemetryRecorder
from scripts.bench.bench_agents import (
    ASR, DRAW, EXPLICIT, FINAL, INDEX, SPEAK, TRACES, choose, replay, respond, sandbox, submit,
)


@pytest.mark.asyncio
async def test_gateway_misses_with_model_filters_do_not_reach_workers():
    with sandbox() as (machine, transport):
        async with httpx.AsyncClient(transport=transport, base_url="http://muse.test") as c:
            for path in ("/v1/telemetry/summary", "/v1/telemetry/missing", "/status/"):
                r = await c.get(path, params={"model": "draft"})
                assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
            for path in ("/status", "/llms.txt"):
                assert (await c.post(path, json={"model": "draft"})).status_code == 404
            # No admin token is configured, so the admin surface is closed and
            # an unknown admin operation is refused before routing, like a
            # known one (docs/AUTH.md, "HTTP status and error code semantics").
            r = await c.post("/v1/admin/models/draft/pin", json={"model": "draft"})
            assert r.status_code == 503 and r.json()["error"]["code"] == "admin_disabled"
        assert not machine.loads and not machine.evictions


@pytest.mark.asyncio
async def test_agent_tradeoffs():
    baseline = await replay(TRACES["mixed"], observe=False)
    observed = await replay(TRACES["mixed"], observe=True)
    tight = await replay(TRACES["tight"], observe=True)
    grouped = await replay(TRACES["grouped"], observe=True)
    assert baseline.completed == observed.completed == tight.completed == grouped.completed == 16
    assert baseline.reloads == tight.reloads == 14
    assert observed.reloads == observed.evictions == 0
    assert observed.choices.count("embed-cpu") == 4
    assert tight.choices.count("embed-gpu") == 4
    assert sorted(grouped.choices) == sorted(tight.choices)
    assert grouped.load_ms < tight.load_ms
    assert (await replay(TRACES["shift"], observe=True)).blocked == 0


@pytest.mark.asyncio
async def test_busy_worker_and_sibling_hold_then_yield_under_pressure():
    entered, finish = asyncio.Event(), asyncio.Event()

    async def worker(req):
        if req.url.path == SPEAK.endpoint:
            entered.set()
            await finish.wait()
        return await respond(req)

    with sandbox(worker) as (machine, transport):
        d = machine.director
        d.loaded["asr"].worker_port = d.loaded["voice"].worker_port
        async with httpx.AsyncClient(transport=transport, base_url="http://muse.test") as c:
            call = asyncio.create_task(submit(c, SPEAK, "voice"))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                status = (await c.get("/status")).json()
                rows = {m["id"]: m for m in status["models"]}
                assert status["active"] == 1
                assert rows["voice"]["idle_remaining_seconds"] is None
                assert rows["asr"]["worker_busy"] and rows["voice"]["worker_busy"]
                assert (await submit(c, FINAL, "final")).status_code == 503
                assert not machine.evictions
            finally:
                finish.set()
                assert (await call).status_code == 200
            assert (await submit(c, FINAL, "final")).status_code == 200


@pytest.mark.asyncio
async def test_clock_and_shared_gpu(tmp_path):
    with sandbox() as (machine, transport):
        d = machine.director
        manifest = {"capabilities": {"device": "cuda", "memory_gb": 2}}
        d.loaded["voice"].last_touched_at = stamp = time.monotonic() - 590
        async with httpx.AsyncClient(transport=transport, base_url="http://muse.test") as c:
            path = "/status?model=voice"
            before = (await c.get(path)).json()
            voice, = before["models"]
            assert 0 < voice["idle_remaining_seconds"] <= 10
            assert voice["operator_note"].startswith("I usually")
            assert all(e["model_id"] == "voice" for e in before["recent"])
            assert (await c.get("/status?model=missing")).status_code == 404
            d.warmup("voice", manifest=manifest)
            assert d.loaded["voice"].last_touched_at == stamp
            machine.external_gpu_gib = 4
            view = (await c.get("/status")).json()
            assert view["pools"]["cuda"]["total_gb"] == 11
            assert view["pools"]["cuda"]["free_gb"] == 4
            assert view["pools"]["cuda"]["loadable_gb"] == 3
            assert choose(INDEX, view) == "embed-cpu"
            assert choose(EXPLICIT, view) == "alternate"
            assert not machine.loads and not machine.evictions
            recorder = TelemetryRecorder(transport.app.state.routes_state.telemetry_store)
            with patch("muse.observability.recorder._RECORDER", recorder):
                response = await submit(c, SPEAK, "voice")
                assert response.status_code == 200
                recorder.flush()
            recorded = (await c.get(path)).json()
            latest = recorded["recent"][0]
            assert latest["request_id"] == response.headers["X-Muse-Request-Id"]
            assert latest["pool"] == "cuda"
            fresh = recorded["models"][0]
            assert latest["forward_ms"] == fresh["last_forward_ms"]
            assert 599 <= fresh["idle_remaining_seconds"] <= 600
            path_db = tmp_path / "offline.sqlite"
            path_db.write_bytes((await c.get("/snapshot.sqlite")).content)
            with closing(sqlite3.connect(path_db)) as db:
                assert db.execute(
                    "SELECT total_gb,free_gb,loadable_gb FROM pools WHERE pool='cuda'"
                ).fetchone() == (11, 4, 3)
                assert db.execute(
                    "SELECT pool,forward_ms FROM requests WHERE request_id=?", (latest["request_id"],)
                ).fetchone() == ("cuda", fresh["last_forward_ms"])
            d.loaded["voice"].last_touched_at -= 601
            overdue = (await c.get(path)).json()["models"][0]
            assert overdue["idle_remaining_seconds"] == 0
            sweeper = IdleSweeper(director=d, catalog_lookup=lambda _: manifest,
                                  default_idle_timeout_seconds=600)
            assert sweeper.tick() == ["voice"]
            assert machine.resident == {"asr"}


@pytest.mark.asyncio
async def test_overlapping_agents_on_independent_routes():
    with sandbox() as (machine, transport):
        async with httpx.AsyncClient(transport=transport, base_url="http://muse.test") as c:
            results = await asyncio.gather(
                submit(c, DRAW, "draft"), submit(c, ASR, "asr"),
                submit(c, INDEX, "embed-cpu"), submit(c, SPEAK, "voice"),
                *[c.get("/status") for _ in range(4)],
            )
            assert all(r.status_code == 200 for r in results)
            assert sorted(machine.loads) == ["draft", "embed-cpu"]
            assert not machine.evictions
            assert (await c.get("/status")).json()["active"] == 0
