"""The admin routes generated from the operation table (`muse.admin.spec`).

Covers the binding (every row has a handler and an auth-universe entry),
auth on every route, parameter validation as 400 `invalid_parameter`,
job routes (202, then the job runs the handler in-process), and the
new management routes' handlers against a temporary catalog.
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from muse.admin import manage
ADMIN_TOKEN_ENV = "MUSE_TOKEN"
from muse.admin.jobs import reset_default_store
from muse.admin.spec import ADMIN_OPS, ADMIN_OPS_BY_ID
from muse.cli_impl.supervisor import (
    SupervisorState,
    clear_supervisor_state,
    set_supervisor_state,
)

TOKEN = "route-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def _app() -> FastAPI:
    from muse.admin.errors import install_admin_error_handler
    from muse.admin.routes import build_admin_router
    from muse.core.auth_middleware import AuthAdmissionMiddleware

    app = FastAPI()
    app.add_middleware(AuthAdmissionMiddleware)
    app.include_router(build_admin_router())
    install_admin_error_handler(app)
    return app


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(ADMIN_TOKEN_ENV, TOKEN)
    clear_supervisor_state()
    reset_default_store()
    yield
    clear_supervisor_state()
    reset_default_store()


@pytest.fixture
def client():
    return TestClient(_app(), raise_server_exceptions=False)


def _concrete(path: str) -> str:
    return (path.replace("{model_id}", "m").replace("{port}", "9001")
            .replace("{key}", "server.port").replace("{job_id}", "j"))


def _entry(model_id: str, modality: str, **extra) -> dict:
    caps = extra.pop("capabilities", {})
    return {
        "pulled_at": "...", "hf_repo": "org/repo", "local_dir": "/w",
        "venv_path": "/v", "python_path": "/v/bin/python",
        "enabled": True, "source": "hf://org/repo", **extra,
        "manifest": {
            "model_id": model_id, "modality": modality, "hf_repo": "org/repo",
            "backend_path": "muse.fake:Model", "capabilities": caps,
            "description": "test model",
        },
    }


def _seed(data: dict) -> None:
    from muse.core.catalog import _catalog_path, _reset_known_models_cache, _reset_read_catalog_cache

    p = _catalog_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))
    _reset_known_models_cache()
    _reset_read_catalog_cache()


def _wait_job(client, job_id: str) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get(f"/v1/admin/jobs/{job_id}", headers=HEADERS).json()
        if job["state"] in ("done", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


# --- binding ----------------------------------------------------------------


def test_every_row_has_a_handler_and_nothing_else_does():
    assert set(manage.HANDLERS) == set(ADMIN_OPS_BY_ID)
    assert set(manage.PRECHECKS) <= {op.operation_id for op in ADMIN_OPS if op.job}


def test_every_row_is_one_route_and_one_admin_endpoint():
    from muse.core.auth import endpoint_universe

    from muse.admin.routes import build_admin_router

    routes = {(m, r.path) for r in build_admin_router().routes for m in r.methods}
    universe = {(e.method, e.path) for e in endpoint_universe() if e.group == "admin"}
    for op in ADMIN_OPS:
        assert (op.method, op.path) in routes
        assert (op.method, op.path) in universe
    assert len({(op.method, op.path) for op in ADMIN_OPS}) == len(ADMIN_OPS)


def test_job_handlers_take_a_context_and_sync_handlers_do_not():
    import inspect

    for op in ADMIN_OPS:
        params = list(inspect.signature(manage.HANDLERS[op.operation_id]).parameters)
        assert (params[:1] == ["ctx"]) is op.job, op.operation_id
        names = {p.name for p in op.params}
        assert names <= set(params), op.operation_id


def test_openapi_lists_row_parameters(client):
    schema = client.get("/openapi.json", headers=HEADERS).json()
    pull = schema["paths"]["/v1/admin/models/pull"]["post"]
    body = pull["requestBody"]["content"]["application/json"]["schema"]
    assert body["required"] == ["identifier"]
    assert body["properties"]["no_probe"]["type"] == "boolean"
    search = schema["paths"]["/v1/admin/search"]["get"]
    assert {p["name"] for p in search["parameters"]} >= {"query", "limit", "sort"}


def test_no_handler_reenters_the_cli():
    """Server-side admin code never runs `muse <command>` as a subprocess.

    The only `muse.cli` invocation left in a server path is the hidden
    `_probe_worker`, which must run inside the model's own venv.
    """
    root = Path(__file__).resolve().parents[2] / "src" / "muse"
    for rel in ("admin/manage.py", "admin/operations.py", "admin/jobs.py",
                "admin/routes/__init__.py", "cli_impl/probe.py", "cli_impl/refresh.py"):
        tree = ast.parse((root / rel).read_text())
        literals = [n.value for n in ast.walk(tree)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        if "muse.cli" in literals:
            index = literals.index("muse.cli")
            assert rel == "cli_impl/probe.py", rel
            assert literals[index + 1] == "_probe_worker"
        for banned in ("pull", "models", "probe", "refresh"):
            assert not any(
                lit == "muse.cli" and nxt == banned
                for lit, nxt in zip(literals, literals[1:])
            ), (rel, banned)


# --- auth -------------------------------------------------------------------


@pytest.mark.parametrize("op", ADMIN_OPS, ids=lambda op: op.operation_id)
def test_every_route_requires_the_admin_token(op, client, monkeypatch):
    path = _concrete(op.path)
    assert client.request(op.method, path).status_code == 401
    assert client.request(op.method, path,
                          headers={"Authorization": "Bearer nope"}).status_code == 403
    monkeypatch.delenv(ADMIN_TOKEN_ENV)
    r = client.request(op.method, path)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "admin_disabled"


# --- parameter validation -----------------------------------------------------


@pytest.mark.parametrize("method,path,kwargs,needle", [
    ("POST", "/v1/admin/models/pull", {"json": {}}, "`identifier` is required"),
    ("POST", "/v1/admin/models/pull", {"json": {"identifier": 3}}, "`identifier`"),
    ("POST", "/v1/admin/models/pull", {"json": {"identifier": "x", "bogus": 1}},
     "unknown field `bogus`"),
    ("POST", "/v1/admin/models/pull", {"json": {"identifier": "x", "no_probe": "yes"}},
     "`no_probe` must be a boolean"),
    ("POST", "/v1/admin/models/pull", {"content": b"[1]"}, "JSON object"),
    ("POST", "/v1/admin/models/probe", {"json": {"device": "tpu"}}, "`device` must be one of"),
    ("POST", "/v1/admin/models/m/gpu-layers", {"json": {"n": -2}}, "`n` must be >= -1"),
    ("POST", "/v1/admin/models/m/gpu-layers", {"json": {"n": True}}, "`n` must be an integer"),
    ("POST", "/v1/admin/workers/abc/restart", {}, "`port` must be an integer"),
    ("GET", "/v1/admin/search", {}, "`query` is required"),
    ("GET", "/v1/admin/search", {"params": {"query": "q", "limit": "lots"}}, "`limit`"),
    ("GET", "/v1/admin/search", {"params": {"query": "q", "sort": "best"}}, "`sort`"),
    ("GET", "/v1/admin/models", {"params": {"installed": "maybe"}}, "true or false"),
    ("GET", "/v1/admin/models", {"params": {"nope": "1"}}, "unknown query parameter"),
    ("POST", "/v1/admin/telemetry/prune", {"json": {"older_than": "soon"}}, "`older_than`"),
    ("POST", "/v1/admin/storage/prune", {"json": {"older_than_hours": -1}}, ">= 0"),
])
def test_bad_parameters_are_400_invalid_parameter(client, method, path, kwargs, needle):
    r = client.request(method, path, headers=HEADERS, **kwargs)
    assert r.status_code == 400, r.text
    err = r.json()["error"]
    assert err["code"] == "invalid_parameter"
    assert needle in err["message"]


def test_pull_precheck_rejects_options_before_a_job_starts(client):
    r = client.post("/v1/admin/models/pull", headers=HEADERS,
                    json={"identifier": "kokoro-82m", "modality": "audio/speech"})
    assert r.status_code == 400
    assert "only applies to resolver URIs" in r.json()["error"]["message"]
    assert client.get("/v1/admin/jobs", headers=HEADERS).json() == {"jobs": []}


def test_enable_unknown_model_is_404_without_a_job(client):
    r = client.post("/v1/admin/models/nope/enable", headers=HEADERS)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_refresh_needs_exactly_one_target(client):
    r = client.post("/v1/admin/models/refresh", headers=HEADERS, json={})
    assert r.status_code == 400
    r = client.post("/v1/admin/models/refresh", headers=HEADERS,
                    json={"model_id": "a", "all": True})
    assert r.status_code == 400


# --- jobs ---------------------------------------------------------------------


def test_job_route_runs_the_handler_and_records_log_and_result(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO)  # `muse serve` logs at INFO by default
    seen = {}

    def fake_pull(ctx, **values):
        seen.update(values)
        ctx.emit("step one")
        logging.getLogger("muse.core.catalog_pull").info("stage marker")
        return {"model_id": "x"}

    monkeypatch.setitem(manage.HANDLERS, "pull", fake_pull)
    monkeypatch.setitem(manage.PRECHECKS, "pull", lambda **_: None)
    client = TestClient(_app(), raise_server_exceptions=False)
    r = client.post("/v1/admin/models/pull", headers=HEADERS,
                    json={"identifier": "hf://a/b", "no_probe": True, "revision": "main"})
    assert r.status_code == 202
    job = _wait_job(client, r.json()["job_id"])
    assert job["state"] == "done"
    assert job["op"] == "pull" and job["model_id"] == "hf://a/b"
    assert job["log_lines"][:2] == ["step one", "stage marker"]
    assert job["result"] == {"model_id": "x", "returncode": 0}
    assert seen == {"identifier": "hf://a/b", "no_probe": True, "base": None, "id": None,
                    "modality": None, "revision": "main", "in_place": False}


def test_job_with_nonzero_returncode_fails(monkeypatch):
    monkeypatch.setitem(manage.HANDLERS, "models_probe",
                        lambda ctx, **_: {"returncode": 4, "error": "no output"})
    client = TestClient(_app(), raise_server_exceptions=False)
    r = client.post("/v1/admin/models/probe", headers=HEADERS, json={})
    job = _wait_job(client, r.json()["job_id"])
    assert job["state"] == "failed"
    assert job["error"] == "no output"
    assert job["result"]["returncode"] == 4


def test_job_exception_fails_with_its_message(monkeypatch):
    def boom(ctx, **_):
        raise manage.OperationError("broken", "it broke", status=500)

    monkeypatch.setitem(manage.HANDLERS, "models_probe", boom)
    client = TestClient(_app(), raise_server_exceptions=False)
    job = _wait_job(client, client.post("/v1/admin/models/probe", headers=HEADERS,
                                        json={}).json()["job_id"])
    assert job["state"] == "failed" and job["error"] == "it broke"


def test_jobs_get_unknown_is_404(client):
    r = client.get("/v1/admin/jobs/missing", headers=HEADERS)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "job_not_found"


# --- handlers through their routes ----------------------------------------------


def test_config_get_set_unset_roundtrip(client):
    assert client.get("/v1/admin/config/path", headers=HEADERS).json()["path"].endswith(
        "config.yaml")
    r = client.put("/v1/admin/config/server.idle_timeout_seconds", headers=HEADERS,
                   json={"value": "42"})
    assert r.status_code == 200, r.text
    got = client.get("/v1/admin/config/server.idle_timeout_seconds", headers=HEADERS).json()
    assert got["value"] == 42 and got["source"] == "file"
    shown = client.get("/v1/admin/config", headers=HEADERS).json()
    row = next(s for s in shown["settings"] if s["key"] == "server.idle_timeout_seconds")
    assert row["value"] == 42
    r = client.delete("/v1/admin/config/server.idle_timeout_seconds", headers=HEADERS)
    assert r.json()["removed"] is True
    r = client.delete("/v1/admin/config/server.idle_timeout_seconds", headers=HEADERS)
    assert r.json()["removed"] is False


def test_config_errors(client):
    assert client.get("/v1/admin/config/no.such", headers=HEADERS).status_code == 404
    r = client.put("/v1/admin/config/server.port", headers=HEADERS, json={"value": "x"})
    assert r.status_code == 400
    assert client.post("/v1/admin/config/generate", headers=HEADERS, json={}).status_code == 200
    r = client.post("/v1/admin/config/generate", headers=HEADERS, json={})
    assert r.status_code == 409
    assert client.post("/v1/admin/config/generate", headers=HEADERS,
                       json={"force": True}).status_code == 200


def test_sensitive_settings_are_redacted(client, monkeypatch):
    got = client.get("/v1/admin/config/auth.token", headers=HEADERS).json()
    assert got["value"] == "set"
    assert TOKEN not in json.dumps(client.get("/v1/admin/config", headers=HEADERS).json())


def test_set_device_and_gpu_layers(client):
    _seed({
        "m": _entry("m", "chat/completion", capabilities={"gguf_file": "m.gguf"}),
        "plain": _entry("plain", "audio/speech"),
    })
    r = client.post("/v1/admin/models/m/device", headers=HEADERS, json={"device": "cpu"})
    assert r.status_code == 200, r.text
    assert r.json()["device_override"] == "cpu"
    r = client.post("/v1/admin/models/m/device", headers=HEADERS,
                    json={"device": "cpu", "clear": True})
    assert r.status_code == 400
    r = client.post("/v1/admin/models/m/device", headers=HEADERS, json={})
    assert r.status_code == 400
    assert client.post("/v1/admin/models/nope/device", headers=HEADERS,
                       json={"clear": True}).status_code == 404

    r = client.post("/v1/admin/models/m/gpu-layers", headers=HEADERS, json={"all": True})
    assert r.json()["gpu_layers_override"] == -1
    r = client.post("/v1/admin/models/m/gpu-layers", headers=HEADERS, json={"n": 3})
    assert r.json()["gpu_layers_override"] == 3
    r = client.post("/v1/admin/models/m/gpu-layers", headers=HEADERS, json={"clear": True})
    assert r.json()["gpu_layers_override"] is None
    r = client.post("/v1/admin/models/plain/gpu-layers", headers=HEADERS, json={"n": 1})
    assert r.status_code == 400 and "not a GGUF model" in r.json()["error"]["message"]
    r = client.post("/v1/admin/models/m/gpu-layers", headers=HEADERS, json={"n": 1, "all": True})
    assert r.status_code == 400


def test_models_list_and_info(client):
    _seed({"m": _entry("m", "audio/speech", enabled=False, revision="abc",
                       capabilities={"memory_gb": 1.5})})
    rows = client.get("/v1/admin/models", headers=HEADERS,
                      params={"installed": "true"}).json()["models"]
    assert [(r["id"], r["status"], r["revision"]) for r in rows] == [("m", "disabled", "abc")]
    assert rows[0]["memory_display"].startswith("~1.5 GB")
    info = client.get("/v1/admin/models/m", headers=HEADERS).json()
    assert info["pulled"] is True and info["enabled"] is False and info["loaded"] is False
    assert info["memory"]["declared_gb"] == 1.5
    assert client.get("/v1/admin/models/nope", headers=HEADERS).status_code == 404


def test_models_list_sums_enabled_memory(client):
    _seed({
        "a": _entry("a", "audio/speech", enabled=True, capabilities={"memory_gb": 1.5,
                                                                    "device": "cpu"}),
        "b": _entry("b", "audio/speech", enabled=False, capabilities={"memory_gb": 4.0,
                                                                     "device": "cpu"}),
    })
    body = client.get("/v1/admin/models", headers=HEADERS,
                      params={"installed": "true"}).json()
    assert body["enabled"] == {"models": 1, "loaded": 0, "gpu_gb": 0, "cpu_gb": 1.5}


def test_models_list_and_info_surface_unservable_reason_for_phantom_entry(client, tmp_path):
    import sys

    weights_dir = tmp_path / "healthy-weights"
    weights_dir.mkdir()
    rev = "a" * 40
    receipt = [{"repo_id": "org/repo", "revision": rev, "subdir": "."}]
    healthy = _entry(
        "healthy", "audio/speech", enabled=True,
        local_dir=str(weights_dir),
        python_path=sys.executable,
        revision=rev,
        artifact_provenance=receipt,
        capabilities={"memory_gb": 1.0, "device": "cpu"},
    )
    healthy["manifest"]["revision"] = rev
    healthy["manifest"]["artifact_provenance"] = list(receipt)

    phantom = _entry(
        "phantom", "audio/speech", enabled=True,
        local_dir=str(tmp_path / "missing-weights"),
        python_path=str(tmp_path / "missing-venv" / "bin" / "python"),
        capabilities={"memory_gb": 1.0, "device": "cpu"},
    )
    _seed({"healthy": healthy, "phantom": phantom})

    rows = {
        r["id"]: r
        for r in client.get(
            "/v1/admin/models", headers=HEADERS, params={"installed": "true"},
        ).json()["models"]
    }
    assert rows["healthy"]["status"] == "enabled_unloaded"
    assert "unservable_reason" not in rows["healthy"]
    assert rows["phantom"]["status"] == "enabled_unloaded"
    assert "model files are missing" in rows["phantom"]["unservable_reason"]

    healthy_info = client.get("/v1/admin/models/healthy", headers=HEADERS).json()
    assert healthy_info["unservable_reason"] is None
    phantom_info = client.get("/v1/admin/models/phantom", headers=HEADERS).json()
    assert "model files are missing" in phantom_info["unservable_reason"]


def test_remove_unknown_is_404(client):
    assert client.delete("/v1/admin/models/nope", headers=HEADERS).status_code == 404


def test_workers_restart_unknown_port_is_404(client):
    set_supervisor_state(SupervisorState(workers=[], device="cpu"))
    r = client.post("/v1/admin/workers/9001/restart", headers=HEADERS)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "worker_not_found"


def test_release_idle_route_reports_released_and_skipped(client):
    class FakeSweeper:
        def release_idle(self):
            return ["a"], [("b", "in_use")]

    state = SupervisorState(workers=[], device="cpu")
    state.idle_sweeper = FakeSweeper()
    set_supervisor_state(state)
    r = client.post("/v1/admin/models/release-idle", headers=HEADERS)
    assert r.status_code == 200
    assert r.json() == {"released": [{"model_id": "a"}],
                        "skipped": [{"model_id": "b", "reason": "in_use"}]}


def test_release_idle_without_a_director_is_503(client):
    set_supervisor_state(SupervisorState(workers=[], device="cpu"))
    r = client.post("/v1/admin/models/release-idle", headers=HEADERS)
    assert r.status_code == 503


def test_telemetry_routes_without_a_database(client):
    db = client.get("/v1/admin/telemetry/db", headers=HEADERS).json()
    assert db["exists"] is False and db["total"] == 0
    r = client.get("/v1/admin/telemetry/export", headers=HEADERS, params={"format": "csv"})
    assert r.status_code == 200 and r.text.startswith("ts,")
    r = client.post("/v1/admin/telemetry/prune", headers=HEADERS, json={"dry_run": True})
    assert r.json()["count"] == 0


def test_doctor_routes(client):
    r = client.post("/v1/admin/doctor/resources", headers=HEADERS, json={})
    assert r.status_code == 200
    body = r.json()
    assert body["repaired"] is False and body["repairs"] == []
    storage = client.get("/v1/admin/storage", headers=HEADERS).json()
    assert "actionable" in storage and "muse_owned" in storage
    assert ADMIN_OPS_BY_ID["doctor_storage"].exit_code({"actionable": True}) == 1


def test_search_rejects_unknown_modality(client):
    r = client.get("/v1/admin/search", headers=HEADERS,
                   params={"query": "q", "modality": "nope/nope"})
    assert r.status_code == 400
    assert "unknown modality" in r.json()["error"]["message"]
