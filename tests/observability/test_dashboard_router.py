"""Tests for muse.observability.dashboard: router + self-contained HTML."""
from __future__ import annotations

import asyncio
import time
import re
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sse_starlette.sse import EventSourceResponse

from muse.core import config
from muse.observability.dashboard import _stream_model_logs, build_dashboard_router
from muse.observability.logs import LogHub
from muse.observability.store import TelemetryStore
from muse.observability.events import event_to_row


@pytest.fixture(autouse=True)
def _isolate_operator_config(tmp_path, monkeypatch):
    """Dashboard tests must not inherit the developer's real Muse token."""
    monkeypatch.setenv("MUSE_CONFIG", str(tmp_path / "absent-config.yaml"))
    config.reset_config()
    yield
    config.reset_config()


class _FakeDirector:
    def __init__(self):
        self.loaded = {}
        self.in_flight_loads = {}


def _make_state(tmp_path):
    store = TelemetryStore(str(tmp_path / "telemetry.sqlite3"))
    return SimpleNamespace(
        telemetry_store=store,
        log_hub=LogHub(),
        director=_FakeDirector(),
        node_url="test-node",
    )


def _make_app(tmp_path):
    from muse.core.auth_middleware import AuthAdmissionMiddleware

    state = _make_state(tmp_path)
    app = FastAPI()
    router = build_dashboard_router(state)
    app.add_middleware(AuthAdmissionMiddleware, tickets=router.tickets)
    app.include_router(router)
    return app, state


@pytest.fixture
def client_no_token(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_TOKEN", raising=False)
    config.reset_config()
    app, state = _make_app(tmp_path)
    with TestClient(app) as client:
        client.state_ref = state
        yield client
    state.telemetry_store.close()


@pytest.fixture
def client_with_token(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_TOKEN", "t")
    config.reset_config()
    app, state = _make_app(tmp_path)
    with TestClient(app) as client:
        client.state_ref = state
        yield client
    state.telemetry_store.close()


def test_status_requires_token(client_no_token):
    assert client_no_token.get("/status").status_code == 503


def test_status_ok_with_token(client_with_token):
    r = client_with_token.get(
        "/status", headers={"Authorization": "Bearer t"}
    )
    assert r.status_code == 200
    body = r.json()
    assert "models" in body and "node" in body
    assert body["node"] == "test-node"
    assert body["models"] == []
    assert body["active"] == body["waiting"] == 0
    assert body["dropped_events"] == 0


def test_status_unavailable_without_director(client_with_token):
    client_with_token.state_ref.director = None
    response = client_with_token.get("/status", headers={"Authorization": "Bearer t"})
    assert response.status_code == 503


def test_recent_activity_is_bounded_and_ignores_samples(client_with_token):
    client = client_with_token
    headers = {"Authorization": "Bearer t"}
    path = "/status"
    assert client.get(path + "?recent=5").status_code == 401
    assert client.get(path + "?recent=5", headers=headers).json()["recent"] == []
    client.state_ref.telemetry_store.insert_many([
        event_to_row("request", 1, model_id="old", status=200),
        event_to_row("model_evict", 2, model_id="a", reason="idle"),
        event_to_row("model_load", 3, model_id="b", cold_load_seconds=0.3),
        event_to_row("request", 3, model_id="b", status=503, request_id="r"),
        event_to_row("sample", 4, free_ram_gb=7.5),
    ])
    assert client.get(path + "?recent=0", headers=headers).json()["recent"] == []
    rows = client.get(path + "?recent=3", headers=headers).json()["recent"]
    assert [r["type"] for r in rows] == ["request", "model_load", "model_evict"]
    assert rows[0]["status"] == 503 and rows[0]["request_id"] == "r"
    assert rows[1]["cold_load_seconds"] == 0.3
    assert rows[2]["reason"] == "idle"
    for invalid in (-1, 51):
        assert client.get(path, headers=headers, params={"recent": invalid}).status_code == 422


def test_status_snapshots_director_state_under_its_lock(client_with_token):
    state = client_with_token.state_ref

    class TrackingLock:
        entered = False

        def __enter__(self):
            self.entered = True
            return self

        def __exit__(self, *_args):
            self.entered = False

    lock = TrackingLock()

    class LockedMapping(dict):
        def items(self):
            assert lock.entered
            return super().items()

    state.director.lock = lock
    state.director.loaded = LockedMapping()
    state.director.in_flight_loads = LockedMapping()

    r = client_with_token.get(
        "/status", headers={"Authorization": "Bearer t"}
    )
    assert r.status_code == 200


def test_status_projects_mutable_entry_fields_while_director_is_locked(
    client_with_token,
):
    state = client_with_token.state_ref

    class TrackingLock:
        entered = False

        def __enter__(self):
            self.entered = True
            return self

        def __exit__(self, *_args):
            self.entered = False

    lock = TrackingLock()

    class LockCheckedEntry:
        @property
        def pool(self):
            assert lock.entered
            return "cpu"

        @property
        def memory_gb(self):
            assert lock.entered
            return 1.25

        @property
        def last_touched_at(self):
            assert lock.entered
            return 12.0

    state.director.lock = lock
    state.director.loaded = {"m": LockCheckedEntry()}

    response = client_with_token.get(
        "/status", headers={"Authorization": "Bearer t"}
    )

    assert response.status_code == 200
    assert response.json()["models"] == [{
        "id": "m", "loaded": True, "worker_busy": False,
        "pool": "cpu", "memory_gb": 1.25,
        "idle_seconds": pytest.approx(time.monotonic() - 12, abs=1), "idle_remaining_seconds": None,
        "last_cold_load_seconds": None, "last_forward_ms": None,
        "active": 0,
        "queue_depth": 0,
    }]


def test_status_includes_queue_depth(client_with_token):
    """Resident model entries include the current concurrency gate depth."""
    from muse.cli_impl.queueing import ConcurrencyGate

    state = client_with_token.state_ref
    state.director.loaded["m"] = SimpleNamespace(
        pool=None, memory_gb=1.0, last_touched_at=0.0,
    )
    gate = ConcurrencyGate()
    # cap=1, 3 entered (1 holding + 2 parked) -> depth = 3 - 1 = 2.
    gate._caps["m"] = 1
    gate._sems["m"] = asyncio.Semaphore(1)
    gate._entered["m"] = 3
    assert gate.depth("m") == 2
    state.concurrency_gate = gate

    r = client_with_token.get(
        "/status", headers={"Authorization": "Bearer t"}
    )
    assert r.status_code == 200
    entry = [e for e in r.json()["models"] if e["id"] == "m"][0]
    assert entry["queue_depth"] == 2


def test_status_queue_depth_zero_when_no_gate_bound(client_with_token):
    """Without a gate there are no requests waiting at one."""
    state = client_with_token.state_ref
    assert not hasattr(state, "concurrency_gate")
    state.director.loaded["m"] = SimpleNamespace(
        pool=None, memory_gb=1.0, last_touched_at=0.0,
    )

    r = client_with_token.get(
        "/status", headers={"Authorization": "Bearer t"}
    )
    assert r.status_code == 200
    entry = [e for e in r.json()["models"] if e["id"] == "m"][0]
    assert entry["queue_depth"] == 0


def test_status_lists_cold_start_queuers(client_with_token):
    """Waiters appear in the inventory even before a model becomes resident."""
    from muse.cli_impl.queueing import ConcurrencyGate

    state = client_with_token.state_ref
    gate = ConcurrencyGate()
    gate._caps["coldy"] = 1
    gate._sems["coldy"] = asyncio.Semaphore(1)
    gate._entered["coldy"] = 3  # 1 holding + 2 parked; NOT in director.loaded
    assert gate.depth("coldy") == 2
    state.concurrency_gate = gate

    r = client_with_token.get(
        "/status", headers={"Authorization": "Bearer t"}
    )
    assert r.status_code == 200
    assert r.json()["models"] == [{"id": "coldy", "loaded": False, "queue_depth": 2}]


def test_status_scopes_rows_and_events_but_preserves_global_context(client_with_token):
    state = client_with_token.state_ref
    state.director.in_flight_loads = {"a": object(), "b": object()}
    state.unservable_reasons = {"a": "missing model files"}
    state.telemetry_store.insert_many([
        event_to_row("request", 1, model_id="a"), event_to_row("request", 2, model_id="b"),
    ])
    response = client_with_token.get("/status?model=a", headers={"Authorization": "Bearer t"})
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["loading"] == ["a", "b"]
    row, = body["models"]
    assert row["id"] == "a" and row["unservable_reason"] == "missing model files"
    assert [r["model_id"] for r in body["recent"]] == ["a"]


def test_series_ok(client_with_token):
    r = client_with_token.get(
        "/v1/telemetry/series?metric=request_rate&window=3600",
        headers={"Authorization": "Bearer t"},
    )
    assert r.status_code == 200 and r.json()["metric"] == "request_rate"


def test_series_unknown_metric_returns_400(client_with_token):
    r = client_with_token.get(
        "/v1/telemetry/series?metric=bogus_metric&window=3600",
        headers={"Authorization": "Bearer t"},
    )
    assert r.status_code == 400
    body = r.json()
    # No unwrap handler installed on this bare test app, so FastAPI's
    # default HTTPException handler double-wraps under "detail".
    assert body["detail"]["error"]["code"] == "invalid_metric"


@pytest.mark.parametrize("window", ["0", "-1", "nan", "inf"])
def test_series_rejects_nonpositive_or_nonfinite_window(
    client_with_token, window,
):
    r = client_with_token.get(
        f"/v1/telemetry/series?metric=request_rate&window={window}",
        headers={"Authorization": "Bearer t"},
    )
    assert r.status_code == 400
    assert r.json()["detail"]["error"]["code"] == "invalid_window"


def test_series_requires_token(client_no_token):
    r = client_no_token.get("/v1/telemetry/series?metric=request_rate&window=3600")
    assert r.status_code == 503


def test_dashboard_html_is_self_contained(client_with_token):
    r = client_with_token.get("/dashboard")
    assert r.status_code == 200
    page = r.text
    script = client_with_token.get("/dashboard/app.js").text
    styles = client_with_token.get("/dashboard/base.css").text
    for body in (page, script, styles):
        # no external resource loads (works internet-exposed / strict CSP)
        assert not re.search(r'(src|href)\s*=\s*["\']https?://', body)
        assert not re.search(r'url\(\s*["\']?https?://', body)
        assert body.isascii()
    assert 'id="resident"' in page
    assert 'id="recent"' in page
    assert 'dialog.showModal()' in script
    assert 'logs.textContent' in script
    assert 'innerHTML' not in script
    assert 'read("status")' in script
    assert 'read("v1/telemetry/logs/"' in script
    assert 'EventSource' not in script
    assert '/v1/admin/' not in script
    assert 'method:' not in script
    assert 'data.models' in script
    assert 'data.loading' in script


def test_dashboard_links_resolve_inside_a_mount(client_with_token):
    from urllib.parse import urljoin

    page = client_with_token.get("/dashboard").text
    base = "http://testserver/tools/muse/dashboard"
    links = {urljoin(base, url) for url in re.findall(r'<a href="([^"]+)"', page)}
    for path in ("llms.txt", "v1/capabilities", "docs"):
        assert f"http://testserver/tools/muse/{path}" in links
    files = {urljoin(base, url) for url in re.findall(r'<(?:link|script)[^>]* (?:href|src)="([^"]+)"', page)}
    for path in ("dashboard/base.css", "dashboard/app.js", "dashboard/themes/dark.css"):
        assert f"http://testserver/tools/muse/{path}" in files


def test_report_and_traces_endpoints(client_with_token):
    import time

    state = client_with_token.state_ref
    now = time.time()
    state.telemetry_store.insert_many([
        event_to_row(
            "request", now - 7200.0, request_id="old-r", model_id="old-m",
            modality="audio/speech", cold=False, latency_ms=100.0, status=200,
        ),
        event_to_row(
            "request", now - 10.0, request_id="r1", model_id="m",
            modality="audio/speech", cold=True, latency_ms=1000.0,
            load_ms=700.0, peak_vram_gb=3.5,
            evicted_models='["old"]', status=200,
        ),
        event_to_row(
            "request", now - 5.0, request_id="r2", model_id="m2",
            modality="chat/completions", cold=None, latency_ms=50.0,
            evicted_models='"non-list-json"', status=200,
        ),
    ])
    headers = {"Authorization": "Bearer t"}

    report = client_with_token.get(
        "/v1/telemetry/report?window=3600", headers=headers,
    )
    traces = client_with_token.get(
        "/v1/telemetry/traces?window=3600", headers=headers,
    )
    filtered = client_with_token.get(
        "/v1/telemetry/traces?window=3600&model_id=m&modality=audio/speech",
        headers=headers,
    )

    assert report.status_code == 200
    by_model = {r["model_id"]: r for r in report.json()["rows"]}
    assert set(by_model) == {"m", "m2"}
    assert by_model["m"]["evicted_models"] == ["old"]
    assert by_model["m2"]["evicted_models"] == ["non-list-json"]

    assert traces.status_code == 200
    trace_by_id = {r["request_id"]: r for r in traces.json()["rows"]}
    assert set(trace_by_id) == {"r1", "r2"}
    assert trace_by_id["r1"]["cold"] is True
    assert trace_by_id["r2"]["cold"] is None
    assert trace_by_id["r2"]["evicted_models"] == ["non-list-json"]

    assert filtered.status_code == 200
    assert [r["request_id"] for r in filtered.json()["rows"]] == ["r1"]


@pytest.mark.parametrize("endpoint", ["/v1/telemetry/report", "/v1/telemetry/traces"])
def test_report_and_traces_require_token(client_no_token, endpoint):
    assert client_no_token.get(endpoint).status_code == 503


@pytest.mark.parametrize("endpoint", ["/v1/telemetry/report", "/v1/telemetry/traces"])
def test_report_and_traces_reject_invalid_window(client_with_token, endpoint):
    bad = client_with_token.get(
        f"{endpoint}?window=-1", headers={"Authorization": "Bearer t"},
    )
    assert bad.status_code == 400
    assert bad.json()["detail"]["error"]["code"] == "invalid_window"


def test_dashboard_data_can_be_opened_explicitly(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_ANONYMOUS_SCOPE", "telemetry")
    monkeypatch.delenv("MUSE_TOKEN", raising=False)
    config.reset_config()
    app, state = _make_app(tmp_path)
    try:
        client = TestClient(app)
        response = client.get("/status")
        assert response.status_code == 200
        assert response.json()["models"] == []
    finally:
        state.telemetry_store.close()


def test_dashboard_is_ungated(client_no_token):
    # The shell must load even with no token configured, so the JS can
    # prompt for one; only the data endpoints are gated.
    r = client_no_token.get("/dashboard")
    assert r.status_code == 200


def test_logs_requires_token(client_no_token):
    r = client_no_token.get("/v1/telemetry/logs/some-model")
    assert r.status_code == 503


def test_logs_ticket_mint_requires_token(client_no_token):
    r = client_no_token.post("/v1/telemetry/logs-ticket")
    assert r.status_code == 503


def test_logs_ticket_mint_wrong_bearer_returns_403(client_with_token):
    r = client_with_token.post(
        "/v1/telemetry/logs-ticket", headers={"Authorization": "Bearer wrong"}
    )
    assert r.status_code == 403


def test_logs_ticket_mint_correct_bearer_returns_ticket(client_with_token):
    r = client_with_token.post(
        "/v1/telemetry/logs-ticket", headers={"Authorization": "Bearer t"}
    )
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["ticket"], str) and len(body["ticket"]) > 0
    assert isinstance(body["expires_in"], int) and body["expires_in"] > 0


def test_logs_stream_rejects_invalid_ticket_with_no_header(client_with_token):
    r = client_with_token.get("/v1/telemetry/logs/some-model?ticket=bogus-ticket")
    assert r.status_code in (401, 403)


def test_logs_stream_rejects_no_ticket_no_header(client_with_token):
    r = client_with_token.get("/v1/telemetry/logs/some-model")
    assert r.status_code == 401


def test_logs_stream_rejects_removed_access_token_query_path(client_with_token):
    # Proves the admin-token-in-URL path is gone: ?access_token=<token>
    # with no header and no valid ticket must NOT open the stream.
    r = client_with_token.get("/v1/telemetry/logs/some-model?access_token=t")
    assert r.status_code != 200
    assert r.status_code == 401


def test_logs_endpoint_opens_stream_with_valid_ticket(tmp_path, monkeypatch):
    from muse.core.auth import Principal, UNIVERSAL
    from muse.core.auth_middleware import make_admission_check

    monkeypatch.setenv("MUSE_TOKEN", "t")
    config.reset_config()
    state = _make_state(tmp_path)
    router = build_dashboard_router(state)
    route = next(
        r for r in router.routes if getattr(r, "path", None) == "/v1/telemetry/logs/{model}"
    )
    mint_route = next(
        r for r in router.routes if getattr(r, "path", None) == "/v1/telemetry/logs-ticket"
    )

    class _UnusedRequest:
        headers = {}
        state = SimpleNamespace(
            auth_principal=Principal(id="tok_admin", name="admin", kind="token", scope=UNIVERSAL)
        )

        async def is_disconnected(self):
            raise AssertionError("must not be invoked without ASGI dispatch")

    mint_body = mint_route.endpoint(_UnusedRequest())
    ticket = mint_body["ticket"]

    # Verify admission accepts the bound ticket and populates auth_principal.
    admission = make_admission_check(tickets=router.tickets)
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/v1/telemetry/logs/m",
        "raw_path": b"/v1/telemetry/logs/m",
        "query_string": f"follow=true&ticket={ticket}".encode("ascii"),
        "headers": [],
    }
    assert admission(scope) is None
    assert scope["state"]["auth_principal"].id == "tok_admin"

    response = asyncio.run(
        route.endpoint(
            model="m",
            request=_UnusedRequest(),
            follow=True,
            ticket=ticket,
        )
    )
    assert isinstance(response, EventSourceResponse)
    assert response.status_code == 200
    state.telemetry_store.close()


def test_logs_endpoint_returns_event_source_response_with_token(tmp_path, monkeypatch):
    from muse.core.auth import Principal, UNIVERSAL

    monkeypatch.setenv("MUSE_TOKEN", "t")
    config.reset_config()
    state = _make_state(tmp_path)
    router = build_dashboard_router(state)
    route = next(
        r for r in router.routes if getattr(r, "path", None) == "/v1/telemetry/logs/{model}"
    )

    class _UnusedRequest:
        headers = {}
        state = SimpleNamespace(
            auth_principal=Principal(id="tok_admin", name="admin", kind="token", scope=UNIVERSAL)
        )

        async def is_disconnected(self):
            raise AssertionError("must not be invoked without ASGI dispatch")

    response = asyncio.run(
        route.endpoint(
            model="m",
            request=_UnusedRequest(),
            follow=True,
            ticket=None,
        )
    )
    assert isinstance(response, EventSourceResponse)
    assert response.status_code == 200
    state.telemetry_store.close()


def test_sse_log_ticket_cannot_escalate_beyond_minting_principal_scope(tmp_path, monkeypatch):
    """Surface-3 regression: a token granted POST /v1/telemetry/logs-ticket ONLY
    (without GET /v1/telemetry/logs/{model}) must not use a minted ticket to
    stream logs, and revoking a derived token invalidates its minted ticket."""
    import yaml

    from muse.core.auth import (
        hash_token,
        load_policy,
        parse_scope,
        reset_policy_cache,
    )
    from muse.core.auth_db import AuthDB
    from muse.core.auth_middleware import AuthAdmissionMiddleware, make_admission_check

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.delenv("MUSE_TOKEN", raising=False)
    (tmp_path / "tokens.yaml").write_text(
        yaml.safe_dump({
            "tokens": [
                {
                    "name": "mint-only",
                    "sha256": hash_token("mint-only-secret"),
                    "scope": "POST /v1/telemetry/logs-ticket",
                },
                {
                    "name": "root",
                    "sha256": hash_token("root-secret"),
                    "scope": "*",
                },
            ],
        }),
        encoding="utf-8",
    )
    config.reset_config()
    reset_policy_cache()

    state = _make_state(tmp_path)
    app = FastAPI()
    router = build_dashboard_router(state)
    app.add_middleware(AuthAdmissionMiddleware, tickets=router.tickets)
    app.include_router(router)
    auth_db = AuthDB(tmp_path / "auth.db")
    try:
        with TestClient(app) as client:
            r_mint = client.post(
                "/v1/telemetry/logs-ticket",
                headers={"Authorization": "Bearer mint-only-secret"},
            )
            assert r_mint.status_code == 200
            ticket = r_mint.json()["ticket"]

            # Presenting that ticket to the SSE logs endpoint MUST fail 403 insufficient_scope.
            r_sse = client.get(f"/v1/telemetry/logs/m?follow=true&ticket={ticket}")
            assert r_sse.status_code == 403
            assert r_sse.json()["error"]["code"] == "insufficient_scope"

        # Derived telemetry token: ticket works while active, rejected once revoked.
        policy = load_policy(auth_db=auth_db)
        root_p = policy.authenticate("Bearer root-secret")
        _, derived_spec = auth_db.derive(root_p, parse_scope("telemetry"))
        from muse.core.auth import Principal

        dp = Principal(
            id=derived_spec.token_id,
            name=derived_spec.name,
            kind="derived",
            scope=derived_spec.scope,
            account_id=derived_spec.account_id,
            source="derived",
            parent_id=derived_spec.parent_id,
            expires_at=derived_spec.expires_at,
        )
        derived_ticket, _ = router.tickets.mint(dp)
        admission = make_admission_check(
            tickets=router.tickets, policy_fn=lambda: policy,
        )
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/v1/telemetry/logs/m",
            "raw_path": b"/v1/telemetry/logs/m",
            "query_string": f"follow=true&ticket={derived_ticket}".encode("ascii"),
            "headers": [],
        }
        assert admission(scope) is None

        auth_db.revoke(derived_spec.token_id)
        rejected = admission(dict(scope))
        assert rejected is not None
        assert rejected.status_code == 401
    finally:
        auth_db.close()
        reset_policy_cache()
        state.telemetry_store.close()


def test_dashboard_router_fails_closed_without_admission_middleware(tmp_path, monkeypatch):
    """Design S3 regression: handlers fail closed when mounted without admission."""
    monkeypatch.setenv("MUSE_TOKEN", "t")
    config.reset_config()
    state = _make_state(tmp_path)
    app = FastAPI()
    app.include_router(build_dashboard_router(state))
    try:
        with TestClient(app) as client:
            r = client.get("/status", headers={"Authorization": "Bearer t"})
            assert r.status_code == 403
    finally:
        state.telemetry_store.close()


class _FakeSSERequest:
    """Fake Request exposing is_disconnected(), for direct generator tests."""

    def __init__(self, disconnect_after: int = 0):
        self._calls = 0
        self._disconnect_after = disconnect_after

    async def is_disconnected(self) -> bool:
        self._calls += 1
        return self._calls > self._disconnect_after


async def test_stream_model_logs_yields_snapshot_then_stops_on_disconnect():
    hub = LogHub()
    hub.append("m", "line1")
    hub.append("m", "line2")
    request = _FakeSSERequest(disconnect_after=0)

    items = [item async for item in _stream_model_logs(hub, "m", request)]

    assert items == [{"data": "line1"}, {"data": "line2"}]
    # unsubscribe in the finally must have run: no leftover subscriber.
    assert not hub._subscribers.get("m")


async def test_stream_model_logs_streams_live_lines_and_unsubscribes_on_close():
    hub = LogHub()
    # Never disconnects on its own; we close the generator explicitly.
    request = _FakeSSERequest(disconnect_after=1000)
    gen = _stream_model_logs(hub, "m", request)

    # No snapshot lines exist yet, so the first value out of the
    # generator must come from the live subscribe-and-poll loop.
    task = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.05)  # let the generator reach subscribe() + its poll sleep
    hub.append("m", "live-line")
    item = await asyncio.wait_for(task, timeout=2)
    assert item == {"data": "live-line"}

    # Closing early (simulating a cancelled/closed ASGI response) must
    # still run the `finally: hub.unsubscribe(...)` cleanup.
    await gen.aclose()
    assert not hub._subscribers.get("m")


def test_status_separates_active_requests_gate_waiters_and_loads(client_with_token):
    from muse.cli_impl.queueing import ConcurrencyGate

    state = client_with_token.state_ref
    state.director.loaded = {
        "a": SimpleNamespace(pool="cpu", memory_gb=1.0, last_touched_at=0.0, refcount=2),
        "b": SimpleNamespace(pool="cpu", memory_gb=1.0, last_touched_at=0.0, refcount=0),
    }
    state.director.in_flight_loads = {"c": object()}
    gate = ConcurrencyGate()
    gate._caps["a"] = 1
    gate._sems["a"] = asyncio.Semaphore(1)
    gate._entered["a"] = 4  # 3 parked
    state.concurrency_gate = gate

    body = client_with_token.get(
        "/status", headers={"Authorization": "Bearer t"}
    ).json()
    assert body["active"] == 2
    assert body["waiting"] == 3
    assert body["loading"] == ["c"]
    assert body["models"][0]["active"] == 2


def test_log_snapshot_follows_shared_worker_and_limits_history(client_with_token):
    state = client_with_token.state_ref
    state.workers = [SimpleNamespace(models=["b", "c"], log_key="a")]
    for line in ("first", "second", "<script>"):
        state.log_hub.append("a", line)
    headers = {"Authorization": "Bearer t"}
    path = "/v1/telemetry/logs/c"
    assert client_with_token.get(path).status_code == 401
    response = client_with_token.get(path + "?limit=2", headers=headers)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "model": "c", "log_key": "a", "lines": ["second", "<script>"], "truncated": True,
    }
    assert client_with_token.get(path, headers=headers).json()["truncated"] is False
    for limit in (0, 501):
        assert client_with_token.get(path + f"?limit={limit}", headers=headers).status_code == 422
    assert client_with_token.get("/v1/telemetry/logs/x", headers=headers).json()["lines"] == []


def test_trace_filters_select_before_limiting(client_with_token):
    import time

    now = time.time()
    client_with_token.state_ref.telemetry_store.insert_many([
        event_to_row("request", now - age, request_id=rid, model_id="m",
                     modality="audio/speech", cold=False, latency_ms=5.0, status=status)
        for age, rid, status in [(3, "r10", 503), (2, "r1", 400), (1, "ok", 200)]
    ])

    def ids(**params):
        response = client_with_token.get(
            "/v1/telemetry/traces", params=params, headers={"Authorization": "Bearer t"},
        )
        assert response.status_code == 200
        return [row["request_id"] for row in response.json()["rows"]]

    assert ids(errors_only=True, limit=1) == ["r1"]
    assert ids(errors_only=True) == ["r1", "r10"]
    assert ids(request_id="r1") == ["r1"]
    assert ids(request_id="ok", errors_only=True) == []
    assert ids(request_id="r%") == []
