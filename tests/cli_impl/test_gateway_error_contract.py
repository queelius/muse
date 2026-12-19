"""Gateway refusals carry `retryable`, measured retry times and their facts.

A real gateway app over a fake director (the style of
test_queueing_gateway.py): the director raises the refusal, the test reads
the envelope and headers the caller would see.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from muse.admin.operations import OperationError
from muse.cli_impl.gateway import build_gateway
from muse.cli_impl.supervisor import SupervisorState


def _manifest() -> dict:
    return {"model_id": "fake-model", "modality": "audio/speech",
            "capabilities": {"memory_gb": 0.5, "device": "cpu"}}


def _client(acquire, monkeypatch, *, queue_timeout: str = "0") -> TestClient:
    monkeypatch.setenv("MUSE_QUEUE_TIMEOUT_SECONDS", queue_timeout)
    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "discovery | inference | batches")
    state = SupervisorState(workers=[], device="cpu")
    state.director = MagicMock()
    state.director.acquire.side_effect = acquire
    return TestClient(build_gateway(state=state))


def _post(client: TestClient, **extra):
    with patch("muse.cli_impl.gateway.get_manifest", return_value=_manifest()):
        return client.post(
            "/v1/audio/speech", json={"model": "fake-model", "input": "hi", **extra},
        )


def _raise(exc: OperationError):
    def acquire(model_id, *, manifest):
        raise exc
    return acquire


def test_permanent_capacity_refusal_has_facts_and_no_retry(monkeypatch):
    exc = OperationError(
        "model_too_large_for_device", "cannot fit", status=503,
        details={"pool": "cuda:0", "required_gb": 40.0, "capacity_gb": 24.0},
    )
    r = _post(_client(_raise(exc), monkeypatch))
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "model_too_large_for_device"
    assert err["retryable"] is False
    assert (err["pool"], err["required_gb"], err["capacity_gb"]) == ("cuda:0", 40.0, 24.0)
    assert "retry_after_seconds" not in err
    assert "retry-after" not in r.headers


def test_transient_capacity_refusal_is_retryable_without_a_number(monkeypatch):
    exc = OperationError(
        "memory_busy", "busy", status=503, retryable=True,
        details={"pool": "cpu", "required_gb": 4.0, "available_gb": 1.5,
                 "shortfall_gb": 2.5},
    )
    r = _post(_client(_raise(exc), monkeypatch))
    err = r.json()["error"]
    assert r.status_code == 503
    assert err["code"] == "memory_busy" and err["retryable"] is True
    assert err["available_gb"] == 1.5 and err["shortfall_gb"] == 2.5
    assert "retry_after_seconds" not in err
    assert "retry-after" not in r.headers


def test_measured_load_time_becomes_retry_after_and_header(monkeypatch):
    exc = OperationError(
        "model_load_timeout", "loading", status=503, retryable=True,
        details={"pool": "cuda", "load_elapsed_seconds": 20.0},
        retry_at=time.monotonic() + 40.2,
    )
    r = _post(_client(_raise(exc), monkeypatch))
    err = r.json()["error"]
    assert err["code"] == "model_load_timeout" and err["retryable"] is True
    assert 40 <= err["retry_after_seconds"] <= 41
    assert r.headers["retry-after"] == str(err["retry_after_seconds"])


def test_stream_request_gets_the_json_envelope_not_sse(monkeypatch):
    exc = OperationError("insufficient_memory", "held outside muse", status=503,
                         details={"pool": "cuda", "required_gb": 8.0})
    r = _post(_client(_raise(exc), monkeypatch), stream=True)
    assert r.status_code == 503
    assert r.headers["content-type"].startswith("application/json")
    err = r.json()["error"]
    assert err["code"] == "insufficient_memory" and err["retryable"] is False


def test_queue_timeout_names_the_refusal_it_waited_on(monkeypatch):
    """A capacity wait that runs out reports the last refusal: its code as
    `blocked_by`, its facts, and its measured retry time."""
    retry_at = time.monotonic() + 30.0

    def acquire(model_id, *, manifest):
        raise OperationError(
            "model_load_timeout", "loading", status=503, retryable=True,
            details={"pool": "cuda", "load_elapsed_seconds": 5.0}, retry_at=retry_at,
        )

    r = _post(_client(acquire, monkeypatch, queue_timeout="0.2"))
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "queue_timeout" and err["retryable"] is True
    assert err["blocked_by"] == "model_load_timeout"
    assert err["pool"] == "cuda" and err["load_elapsed_seconds"] == 5.0
    assert err["queue_timeout_seconds"] == 0.2
    assert 0.1 <= err["waited_seconds"] < 5
    assert 25 <= err["retry_after_seconds"] <= 30
    assert r.headers["retry-after"] == str(err["retry_after_seconds"])
    assert "last refusal model_load_timeout" in err["message"]


@pytest.mark.parametrize("code, status, retryable", [
    ("model_disabled", 409, False),
    ("model_eviction_in_progress", 503, True),
    ("model_cleanup_required", 503, False),
    ("server_shutting_down", 503, True),
])
def test_director_codes_carry_the_registry_value(monkeypatch, code, status, retryable):
    r = _post(_client(_raise(OperationError(code, "m", status=status)), monkeypatch))
    assert r.status_code == status
    assert r.json()["error"]["retryable"] is retryable


def test_unexpected_director_failure_is_model_load_failed(monkeypatch):
    def acquire(model_id, *, manifest):
        raise RuntimeError("pynvml hiccup")

    err = _post(_client(acquire, monkeypatch)).json()["error"]
    assert err["code"] == "model_load_failed" and err["retryable"] is False


def test_unknown_model_and_route_are_not_retryable(monkeypatch):
    client = _client(lambda *a, **k: 9001, monkeypatch)
    err = client.post("/v1/not-a-route", json={"model": "x"}).json()["error"]
    assert err["code"] == "not_found" and err["retryable"] is False
    err = client.post("/v1/audio/speech", json={"input": "hi"}).json()["error"]
    assert err["code"] == "model_required" and err["retryable"] is False


async def test_coalesced_waiters_receive_the_loaders_facts():
    """A same-model waiter rebuilds the loader's failure, facts included."""
    from muse.cli_impl.gateway import _acquire_coalesced
    from muse.cli_impl.queueing import ConcurrencyGate

    gate = threading.Event()
    retry_at = time.monotonic() + 60

    def acquire(model_id, *, manifest):
        gate.wait(5)
        raise OperationError(
            "model_load_timeout", "loading", status=503, retryable=True,
            details={"pool": "cuda:1"}, retry_at=retry_at,
        )

    state = SimpleNamespace(
        director=SimpleNamespace(acquire=acquire, release=lambda _m: None),
        cold_load_gates={}, concurrency_gate=ConcurrencyGate(),
    )
    loader = asyncio.create_task(_acquire_coalesced(state, "m", {}))
    await asyncio.sleep(0.05)
    waiter = asyncio.create_task(_acquire_coalesced(state, "m", {}))
    await asyncio.sleep(0.05)
    gate.set()
    results = await asyncio.gather(loader, waiter, return_exceptions=True)
    for exc in results:
        assert isinstance(exc, OperationError)
        assert exc.details == {"pool": "cuda:1"}
        assert exc.retry_at == retry_at
    assert results[0] is not results[1]


def test_director_model_load_timeout_uses_a_fresh_profile(monkeypatch):
    """The director's only measured basis: the rest of the model's measured
    cold-load time on that pool. No profile, no number."""
    from muse.cli_impl.load_director import InFlightLoad, LoadDirector
    from muse.observability import profiles

    director = LoadDirector(
        enable_fn=MagicMock(), disable_fn=MagicMock(),
        memory_probe=SimpleNamespace(cpu_free_gb=lambda: 32),
    )
    director.inflight_wait_timeout_seconds = 0.01
    claim = InFlightLoad(threading.Event(), 4.0, "cuda:0",
                         owner_thread=threading.current_thread())
    director.in_flight_loads["m"] = claim

    monkeypatch.setattr(profiles, "fresh_cold_load_seconds",
                        lambda mid, pool: 90.0 if (mid, pool) == ("m", "cuda:0") else None)
    with pytest.raises(OperationError) as exc:
        director._wait_for_in_flight("m", claim)
    assert exc.value.code == "model_load_timeout"
    assert exc.value.retry_at == pytest.approx(claim.claimed_at + 90.0)
    assert exc.value.details["pool"] == "cuda:0"

    monkeypatch.setattr(profiles, "fresh_cold_load_seconds", lambda mid, pool: None)
    with pytest.raises(OperationError) as exc:
        director._wait_for_in_flight("m", claim)
    assert exc.value.retry_at is None


def test_director_hard_capacity_refusal_is_permanent_with_facts():
    from muse.cli_impl.load_director import LoadDirector

    director = LoadDirector(
        enable_fn=MagicMock(), disable_fn=MagicMock(),
        memory_probe=SimpleNamespace(cpu_free_gb=lambda: 32),
        cpu_budget_gb=10, cpu_headroom_gb=1,
    )
    with pytest.raises(OperationError) as exc:
        director.acquire("huge", manifest={"capabilities": {"device": "cpu", "memory_gb": 50}})
    assert exc.value.code == "model_too_large_for_device"
    assert exc.value.retryable is False
    assert exc.value.details["required_gb"] == 50
    assert exc.value.details["pool"] == "cpu"


def test_body_shape_is_json_serializable_for_multi_gpu_details():
    """The per-card rows travel as plain JSON."""
    from muse.core.errors import operation_error_response

    exc = OperationError("insufficient_memory", "m", status=503, details={
        "required_gb": 4.0,
        "pools": [{"pool": "cuda:0", "loadable_gb": 1.0, "idle_gb": 2.0, "short_gb": 1.0}],
    })
    err = json.loads(operation_error_response(exc).body)["error"]
    assert err["pools"][0]["pool"] == "cuda:0"
