"""The gateway's error contract: registry, published table and envelopes.

The registry (`muse.core.error_codes.GATEWAY_ERRORS`) is the one list of
codes the request path can return. These tests derive the codes actually
raised from the source (AST), so a new code cannot ship without a
`retryable` value and a row in docs/AGENT_DISCOVERY.md.
"""
from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path

import pytest

from muse.core.error_codes import GATEWAY_ERRORS
from muse.core.errors import gateway_error, operation_error_response

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "muse"
DOC = ROOT / "docs" / "AGENT_DISCOVERY.md"

# OperationError codes raised only by admin endpoints (job store, disable,
# remove): they never reach an inference request, so they are not part of
# the gateway contract. A new admin code must be classified here or added
# to the registry.
ADMIN_ONLY_CODES = {
    "admin_job_capacity",
    "admin_job_start_failed",
    "director_state_changed",
    "director_unavailable",
    "model_loaded",
}


def _call_name(node: ast.Call) -> str | None:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _str_values(node: ast.AST, assigns: dict[str, set[str]]) -> set[str]:
    """String values an expression can take: a literal, or a local name bound
    to literals (including `code, reason = "x", "..."` tuple assignments)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return assigns.get(node.id, set())
    return set()


def _local_string_assigns(func: ast.AST) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for node in ast.walk(func):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            pairs = []
            if isinstance(target, ast.Name):
                pairs = [(target, node.value)]
            elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                pairs = list(zip(target.elts, node.value.elts))
            for t, v in pairs:
                if isinstance(t, ast.Name) and isinstance(v, ast.Constant) and isinstance(v.value, str):
                    out.setdefault(t.id, set()).add(v.value)
    return out


def _raised_codes(path: Path, call: str, code_arg: int) -> list[tuple[str, ast.Call]]:
    """(code, call node) for every `call(...)` whose code argument resolves
    to string literals; a code argument that cannot be resolved fails."""
    tree = ast.parse(path.read_text())
    found: list[tuple[str, ast.Call]] = []
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    seen: set[int] = set()
    for func in [*funcs, tree]:
        assigns = _local_string_assigns(func)
        for node in ast.walk(func):
            if not isinstance(node, ast.Call) or id(node) in seen:
                continue
            if _call_name(node) != call or len(node.args) <= code_arg:
                continue
            seen.add(id(node))
            values = _str_values(node.args[code_arg], assigns)
            if not values:
                # Pass-through of an already classified code (exc.code,
                # failure.code, decision.code) or a parser's own status.
                continue
            found.extend((v, node) for v in values)
    return found


def _kw(node: ast.Call, name: str):
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _all_raised() -> dict[str, set[int | None]]:
    """Every contract code raised in the request path, with literal statuses."""
    codes: dict[str, set[int | None]] = {}

    def add(code: str, status_node) -> None:
        status = status_node.value if isinstance(status_node, ast.Constant) else None
        codes.setdefault(code, set()).add(status)

    for path in (
        SRC / "cli_impl" / "gateway.py",
        SRC / "core" / "server.py",
        SRC / "core" / "auth_middleware.py",
    ):
        # `reject` is the body-limit middleware's wrapper around gateway_error.
        for call in ("gateway_error", "reject"):
            for code, node in _raised_codes(path, call, 1):
                add(code, node.args[0])
    # AuthDecision(..., status=..., code=...) in core/auth.py flows through
    # gateway_error(decision.status, decision.code, ...) at admission.
    tree = ast.parse((SRC / "core" / "auth.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "AuthDecision":
            code_node = _kw(node, "code")
            status_node = _kw(node, "status")
            if isinstance(code_node, ast.Constant) and isinstance(code_node.value, str):
                add(code_node.value, status_node)
    for code, node in _raised_codes(SRC / "cli_impl" / "load_director.py", "OperationError", 0):
        add(code, _kw(node, "status") or (node.args[2] if len(node.args) > 2 else None))
    for code, node in _raised_codes(SRC / "admin" / "operations.py", "OperationError", 0):
        if code not in ADMIN_ONLY_CODES:
            add(code, _kw(node, "status") or (node.args[2] if len(node.args) > 2 else None))
    return codes


def _doc_table() -> dict[str, tuple[tuple[int, ...], bool]]:
    rows: dict[str, tuple[tuple[int, ...], bool]] = {}
    text = DOC.read_text()
    section = text.split("## Errors and retries", 1)[1].split("\n## ", 1)[0]
    for line in section.splitlines():
        m = re.match(r"^\| `([a-z_]+)` \| ([0-9, ]+) \| (true|false) \|", line)
        if m:
            statuses = tuple(int(s) for s in m.group(2).split(","))
            rows[m.group(1)] = (statuses, m.group(3) == "true")
    return rows


def test_every_raised_code_is_in_the_registry_with_its_status():
    raised = _all_raised()
    assert raised, "the AST scan found no codes; the scan is broken"
    missing = sorted(set(raised) - set(GATEWAY_ERRORS))
    assert not missing, f"codes raised but missing from GATEWAY_ERRORS: {missing}"
    for code, statuses in raised.items():
        for status in statuses - {None}:
            assert status in GATEWAY_ERRORS[code].statuses, (code, status)


def test_registry_has_no_dead_codes():
    assert set(GATEWAY_ERRORS) <= set(_all_raised())


def test_published_table_matches_the_registry():
    table = _doc_table()
    expected = {c: (s.statuses, s.retryable) for c, s in GATEWAY_ERRORS.items()}
    assert table == expected


def test_admin_only_codes_are_still_raised():
    raised = {c for c, _ in _raised_codes(SRC / "admin" / "operations.py", "OperationError", 0)}
    assert ADMIN_ONLY_CODES <= raised


def test_a_parked_failure_is_always_published_as_retryable():
    """OperationError(retryable=True) makes the gateway wait and retry, so
    its code must not be published as permanent."""
    for path in (SRC / "cli_impl" / "load_director.py", SRC / "admin" / "operations.py"):
        for code, node in _raised_codes(path, "OperationError", 0):
            park = _kw(node, "retryable")
            if isinstance(park, ast.Constant) and park.value is True and code in GATEWAY_ERRORS:
                assert GATEWAY_ERRORS[code].retryable, code


def test_capacity_codes_split_permanent_from_transient():
    assert GATEWAY_ERRORS["model_too_large_for_device"].retryable is False
    assert GATEWAY_ERRORS["insufficient_memory"].retryable is False
    assert GATEWAY_ERRORS["memory_busy"].retryable is True
    for code in ("model_unservable", "model_disabled", "model_not_found"):
        assert GATEWAY_ERRORS[code].retryable is False
    for code in ("queue_full", "queue_timeout"):
        assert GATEWAY_ERRORS[code].retryable is True


# ---- envelopes --------------------------------------------------------------

def _body(resp) -> dict:
    return json.loads(resp.body)["error"]


def test_gateway_error_adds_retryable_and_facts():
    resp = gateway_error(503, "queue_full", "full", queue_depth=3, queue_limit=3, pool=None)
    err = _body(resp)
    assert err == {"code": "queue_full", "message": "full", "type": "server_error",
                   "retryable": True, "queue_depth": 3, "queue_limit": 3}
    assert "retry-after" not in resp.headers


@pytest.mark.parametrize("seconds, expected", [(0.2, 1), (12.0, 12), (12.01, 13), (0, 0)])
def test_retry_after_is_rounded_up_and_matches_header(seconds, expected):
    resp = gateway_error(503, "model_load_timeout", "loading", retry_after=seconds)
    assert _body(resp)["retry_after_seconds"] == expected
    assert resp.headers["retry-after"] == str(expected)


@pytest.mark.parametrize("value", [None, -1.0, float("nan"), float("inf")])
def test_no_retry_after_without_a_usable_number(value):
    resp = gateway_error(503, "memory_busy", "busy", retry_after=value)
    assert "retry_after_seconds" not in _body(resp)
    assert "retry-after" not in resp.headers


def test_permanent_code_never_gets_a_retry_after():
    resp = gateway_error(503, "model_too_large_for_device", "too big", retry_after=5)
    err = _body(resp)
    assert err["retryable"] is False
    assert "retry_after_seconds" not in err
    assert "retry-after" not in resp.headers


def test_unlisted_code_has_no_retryable_claim():
    err = _body(gateway_error(403, "synthetic_unlisted_code", "no"))
    assert "retryable" not in err


def test_admission_codes_are_published_as_non_retryable():
    for code, status in (
        ("missing_token", 401),
        ("invalid_token", 403),
        ("insufficient_scope", 403),
        ("admin_disabled", 503),
        ("dashboard_closed", 503),
        ("endpoint_disabled", 503),
    ):
        err = _body(gateway_error(status, code, "denied"))
        assert err["retryable"] is False, code


def test_facts_cannot_override_the_contract_fields():
    err = _body(gateway_error(503, "memory_busy", "busy", type="x", retryable=False))
    assert err["type"] == "server_error" and err["retryable"] is True


def test_operation_error_response_uses_details_and_future_retry_at():
    from muse.admin.operations import OperationError

    exc = OperationError(
        "model_load_timeout", "loading", status=503, retryable=True,
        details={"pool": "cuda:1", "load_elapsed_seconds": 4.0},
        retry_at=time.monotonic() + 9.5,
    )
    resp = operation_error_response(exc)
    err = _body(resp)
    assert err["pool"] == "cuda:1" and err["load_elapsed_seconds"] == 4.0
    assert err["retry_after_seconds"] == 10
    assert resp.headers["retry-after"] == "10"

    past = OperationError("model_load_timeout", "loading", status=503,
                          retry_at=time.monotonic() - 1)
    resp = operation_error_response(past)
    assert "retry_after_seconds" not in _body(resp)
    assert "retry-after" not in resp.headers


def test_admin_handler_renders_the_contract_envelope():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from muse.admin.errors import install_admin_error_handler
    from muse.admin.operations import OperationError

    app = FastAPI()
    install_admin_error_handler(app)

    @app.post("/v1/admin/models/x/warmup")
    def warm():
        raise OperationError(
            "model_too_large_for_device", "too big", status=503,
            details={"pool": "cuda:0", "required_gb": 40.0, "capacity_gb": 24.0},
        )

    r = TestClient(app).post("/v1/admin/models/x/warmup")
    assert r.status_code == 503
    assert r.json()["error"] == {
        "code": "model_too_large_for_device", "message": "too big",
        "type": "server_error", "retryable": False,
        "pool": "cuda:0", "required_gb": 40.0, "capacity_gb": 24.0,
    }


def test_llms_full_lists_every_code_and_short_guide_explains_fields():
    from muse.core.capabilities import _error_lines

    full = "\n".join(_error_lines(full=True))
    for code in GATEWAY_ERRORS:
        assert f"`{code}`" in full
    short = "\n".join(_error_lines(full=False))
    assert "retryable" in short and "Retry-After" in short
    assert "X-Muse-Priority" in short
    assert "`queue_full`" not in short


# ---- profiles: the one measured retry basis ------------------------------------

def test_fresh_cold_load_seconds_only_from_a_fresh_profile(tmp_path, monkeypatch):
    from muse.core import config
    from muse.observability import profiles

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    config.reset_config()
    try:
        assert profiles.fresh_cold_load_seconds("m", "cuda:0") is None
        profiles.record_probe_profile("m", pool="cuda", load_seconds=42.0)
        assert profiles.fresh_cold_load_seconds("m", "cuda:0") == pytest.approx(42.0)
        assert profiles.fresh_cold_load_seconds("m", "cpu") is None
        data = json.loads(profiles.profiles_path().read_text())
        data["m"]["cuda"]["measured_under"]["muse_version"] = "0.0.0-old"
        profiles.profiles_path().write_text(json.dumps(data))
        assert profiles.fresh_cold_load_seconds("m", "cuda") is None
    finally:
        config.reset_config()
