"""The generated CLI (`muse.cli_impl.http_projection`) end to end.

Each test runs `muse.cli.main([...])` against the real generated admin
router (handlers replaced by fakes) through an in-process ASGI transport,
so a command is exercised from argv parsing through the HTTP request,
route validation and handler binding to rendering and the exit code.
"""
from __future__ import annotations

import json
import socket

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from muse.admin import manage
from muse.admin.auth import ADMIN_TOKEN_ENV
from muse.admin.jobs import reset_default_store
from muse.cli import main
from muse.cli_impl import http_projection

SERVER = "http://muse.test"


@pytest.fixture
def calls(monkeypatch):
    """Route every CLI request to a fresh admin app; record handler calls."""
    monkeypatch.setenv(ADMIN_TOKEN_ENV, "tok")
    monkeypatch.setenv("MUSE_SERVER", SERVER)
    monkeypatch.setattr(http_projection, "_JOB_POLL_SECONDS", 0.01)
    reset_default_store()
    recorded: dict[str, dict] = {}

    def install(op_id, result=None, *, raises=None):
        def handler(*args, **values):
            recorded[op_id] = values
            if raises is not None:
                raise raises
            return result(*args, **values) if callable(result) else result
        monkeypatch.setitem(manage.HANDLERS, op_id, handler)
        monkeypatch.setitem(manage.PRECHECKS, op_id, lambda **_: None)

    def client_factory(*args, **kwargs):
        from muse.admin.errors import install_admin_error_handler
        from muse.admin.routes import build_admin_router
        from muse.core.auth_middleware import AuthAdmissionMiddleware

        app = FastAPI()
        app.add_middleware(AuthAdmissionMiddleware)
        app.include_router(build_admin_router())
        install_admin_error_handler(app)
        return TestClient(app, base_url=SERVER, raise_server_exceptions=False)

    monkeypatch.setattr(httpx, "Client", client_factory)
    recorded["install"] = install  # type: ignore[assignment]
    yield recorded
    reset_default_store()


def test_path_param_and_optional_positional_body_param(calls, capsys):
    calls["install"]("models_set_gpu_layers", {"message": "set m gpu layers -> 3"})
    assert main(["models", "set-gpu-layers", "m", "3"]) == 0
    assert calls["models_set_gpu_layers"] == {"model_id": "m", "n": 3, "all": False,
                                               "clear": False}
    assert capsys.readouterr().out.strip() == "set m gpu layers -> 3"
    assert main(["models", "set-gpu-layers", "m", "--", "-1"]) == 0
    assert calls["models_set_gpu_layers"]["n"] == -1
    assert main(["models", "set-gpu-layers", "m", "--all"]) == 0
    assert calls["models_set_gpu_layers"] == {"model_id": "m", "n": None, "all": True,
                                               "clear": False}


def test_query_params_bool_str_int_float_and_choice(calls, capsys):
    calls["install"]("search", {"results": [
        {"uri": "hf://a/b", "size_gb": 1.234, "downloads": 7, "license": "mit",
         "description": "d", "modality": "audio/speech"},
    ]})
    assert main(["search", "qwen", "--sort", "likes", "--limit", "5",
                 "--max-size-gb", "2.5"]) == 0
    assert calls["search"] == {"query": "qwen", "modality": None, "limit": 5,
                               "sort": "likes", "max_size_gb": 2.5, "backend": "hf"}
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["uri", "size_gb", "downloads", "license", "description"]
    assert out[1].split() == ["hf://a/b", "1.23", "7", "mit", "d"]

    calls["install"]("models_list", {"models": []})
    assert main(["models", "list", "--installed", "--modality", "audio/speech"]) == 0
    assert calls["models_list"] == {"modality": "audio/speech", "installed": True,
                                    "available": False}
    assert capsys.readouterr().out.strip() == "no models"


def test_invalid_choice_is_a_usage_error(calls, capsys):
    assert main(["search", "q", "--sort", "best"]) == 2


def test_json_prints_the_body_unchanged(calls, capsys):
    body = {"model_id": "m", "worker_port": 9001, "nested": {"a": [1, 2]}}
    calls["install"]("models_warmup", body)
    assert main(["models", "warmup", "m", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == body


def test_default_render_prints_a_tree(calls, capsys):
    calls["install"]("models_info", {"model_id": "m", "memory": {"pool": "GPU"},
                                     "pip_extras": ["a", "b"], "revision": None})
    assert main(["models", "info", "m"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "model_id: m", "memory:", "  pool: GPU", "pip_extras: a, b", "revision: -",
    ]


def test_table_render_with_footer(calls, capsys):
    calls["install"]("models_list", {
        "models": [{"status": "disabled", "id": "m", "modality": "audio/speech",
                    "memory_display": "~1.5 GB GPU", "revision": None,
                    "description": "d"}],
        "enabled": {"models": 0, "loaded": 0, "gpu_gb": 0, "cpu_gb": 0},
    })
    assert main(["models", "list", "--installed"]) == 0
    assert calls["models_list"]["installed"] is True
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["status", "id", "modality", "memory_display", "revision",
                              "description"]
    assert out[1].split()[:3] == ["disabled", "m", "audio/speech"]
    assert out[-1].startswith("enabled: 0 GB GPU + 0 GB CPU (0 models, 0 loaded)")


def test_footer_is_skipped_when_its_fields_are_missing(calls, capsys):
    calls["install"]("models_list", {"models": []})
    assert main(["models", "list"]) == 0
    assert capsys.readouterr().out.splitlines() == ["no models"]


def test_server_refusal_exits_2_with_the_error(calls, capsys):
    calls["install"]("models_info", raises=manage.OperationError(
        "model_not_found", "unknown model 'x'", status=404))
    assert main(["models", "info", "x"]) == 2
    assert "HTTP 404 (model_not_found): unknown model 'x'" in capsys.readouterr().err


def test_server_error_exits_1(calls, capsys):
    calls["install"]("storage_dedupe", raises=manage.OperationError(
        "storage_dedupe_failed", "disk", status=500))
    assert main(["storage", "dedupe"]) == 1


def test_wrong_token_is_refused(calls, capsys):
    calls["install"]("jobs_list", {"jobs": []})
    assert main(["jobs", "list", "--token", "wrong"]) == 2
    assert "invalid_token" in capsys.readouterr().err


def test_row_exit_code_rule(calls, capsys):
    calls["install"]("doctor_storage", {"actionable": True, "catalog_dir": "/x"})
    assert main(["doctor", "storage"]) == 1
    calls["install"]("doctor_storage", {"actionable": False})
    assert main(["doctor", "storage"]) == 0


def test_job_streams_log_lines_and_exits_zero(calls, capsys):
    def body(ctx, **values):
        ctx.emit("downloading")
        ctx.emit("pulled hf://a/b")
        return {"model_id": "b"}

    calls["install"]("pull", body)
    assert main(["pull", "hf://a/b", "--no-probe", "--revision", "main"]) == 0
    assert calls["pull"]["no_probe"] is True and calls["pull"]["revision"] == "main"
    out = capsys.readouterr().out.splitlines()
    assert out == ["downloading", "pulled hf://a/b"]


def test_job_failure_exits_with_its_returncode(calls, capsys):
    def body(ctx, **values):
        ctx.emit("error: probe produced no output")
        return {"returncode": 4, "error": "probe produced no output"}

    calls["install"]("models_probe", body)
    assert main(["models", "probe", "m"]) == 4
    captured = capsys.readouterr()
    assert "error: probe produced no output" in captured.out
    assert "error: probe produced no output" in captured.err


def test_job_json_prints_the_final_job_and_logs_to_stderr(calls, capsys):
    calls["install"]("models_enable", lambda ctx, **v: (ctx.emit("loading"), {"x": 1})[1])
    assert main(["models", "enable", "m", "--json"]) == 0
    captured = capsys.readouterr()
    job = json.loads(captured.out)
    assert job["state"] == "done" and job["result"] == {"x": 1, "returncode": 0}
    assert captured.err.strip() == "loading"


def test_job_timeout_exits_3(calls, capsys):
    import threading

    gate = threading.Event()
    calls["install"]("models_refresh", lambda ctx, **v: (gate.wait(5), {})[1])
    try:
        assert main(["models", "refresh", "--all", "--timeout", "0.2"]) == 3
        assert "still running" in capsys.readouterr().err
    finally:
        gate.set()


def test_binary_download_writes_the_file(calls, capsys, tmp_path):
    from fastapi.responses import Response

    calls["install"]("telemetry_export",
                     lambda **_: Response(b"[]\n", media_type="application/json"))
    target = tmp_path / "out.json"
    assert main(["telemetry", "export", str(target)]) == 0
    assert target.read_bytes() == b"[]\n"
    assert calls["telemetry_export"] == {"since": "7d", "format": "json"}
    assert main(["telemetry", "export", str(target)]) == 2  # refuses to overwrite
    assert main(["telemetry", "export", str(target), "--force", "--format", "csv"]) == 0


def test_unreachable_server_names_the_url(monkeypatch, capsys):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    assert main(["pull", "kokoro-82m", "--server", url]) == 1
    err = capsys.readouterr().err
    assert url in err and "muse serve" in err


def test_unreachable_stream_prints_friendly_error(capsys):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    assert main(["telemetry", "logs", "kokoro-82m", "--follow", "--server", url]) == 1
    err = capsys.readouterr().err
    assert url in err and "muse serve" in err


def test_non_json_200_response_exits_1_with_url_and_status(monkeypatch, capsys):
    app = FastAPI()

    @app.get("/v1/admin/models")
    def bad_proxy():
        from fastapi.responses import HTMLResponse

        return HTMLResponse("<html>proxy error</html>", status_code=200)

    monkeypatch.setenv("MUSE_SERVER", SERVER)
    monkeypatch.setattr(
        httpx, "Client",
        lambda *a, **kw: TestClient(app, base_url=SERVER, raise_server_exceptions=False),
    )
    assert main(["models", "list"]) == 1
    err = capsys.readouterr().err
    assert f"{SERVER}/v1/admin/models" in err
    assert "200" in err


@pytest.mark.parametrize("body", [
    {"status": "queued"},
    {"job_id": 123},
    ["not-a-dict"],
])
def test_malformed_202_job_response_exits_1_without_keyerror(monkeypatch, capsys, body):
    from fastapi.responses import JSONResponse

    app = FastAPI()

    @app.post("/v1/admin/models/pull")
    def bad_job():
        return JSONResponse(body, status_code=202)

    monkeypatch.setenv("MUSE_SERVER", SERVER)
    monkeypatch.setattr(
        httpx, "Client",
        lambda *a, **kw: TestClient(app, base_url=SERVER, raise_server_exceptions=False),
    )
    assert main(["pull", "kokoro-82m"]) == 1
    err = capsys.readouterr().err
    assert f"{SERVER}/v1/admin/models/pull" in err
    assert "202" in err
    assert "job_id" in err


def test_non_json_job_poll_response_exits_1(monkeypatch, capsys):
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI()

    @app.post("/v1/admin/models/pull")
    def start_job():
        return JSONResponse({"job_id": "job-1", "status": "queued"}, status_code=202)

    @app.get("/v1/admin/jobs/job-1")
    def poll_job():
        return HTMLResponse("<html>truncated</html>", status_code=200)

    monkeypatch.setenv("MUSE_SERVER", SERVER)
    monkeypatch.setattr(
        httpx, "Client",
        lambda *a, **kw: TestClient(app, base_url=SERVER, raise_server_exceptions=False),
    )
    assert main(["pull", "kokoro-82m"]) == 1
    err = capsys.readouterr().err
    assert f"{SERVER}/v1/admin/jobs/job-1" in err
    assert "200" in err


def test_build_request_places_each_parameter(calls):
    from muse.admin.spec import ADMIN_OPS_BY_ID

    path, query, body = http_projection.build_request(
        ADMIN_OPS_BY_ID["models_remove"], {"model_id": "a/b", "purge": True})
    assert path == "/v1/admin/models/a%2Fb" and query == {"purge": "true"} and body is None
    path, query, body = http_projection.build_request(
        ADMIN_OPS_BY_ID["config_set"], {"key": "server.port", "value": "9000"})
    assert path == "/v1/admin/config/server.port" and body == {"value": "9000"}
    with pytest.raises(ValueError):
        http_projection.build_request(
            ADMIN_OPS_BY_ID["telemetry_prune"], {"older_than": "soon"})


def test_every_row_is_a_command():
    from muse.cli import app

    def names(group, prefix=()):
        out = set()
        for cmd in group.registered_commands:
            out.add(prefix + (cmd.name,))
        for sub in group.registered_groups:
            out |= names(sub.typer_instance, prefix + (sub.name,))
        return out

    commands = names(app)
    for op in http_projection.all_operations():
        assert op.cli_path in commands, op.cli_path
    hand_written = {c for c in commands if c not in
                    {op.cli_path for op in http_projection.all_operations()}}
    assert {c[0] for c in hand_written} == {"serve", "mcp", "_worker", "_probe_worker", "auth"}
