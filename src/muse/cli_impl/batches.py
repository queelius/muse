"""Batch/DAG execution (`/v1/batches`).

Batches hold a dependency graph, hand one step's binary output to the
next, store results for polling, and cancel on request. It does not
schedule:

  1. A step is ready when every step it depends on has succeeded. If a
     dependency fails, is skipped or is cancelled, the step is skipped.
  2. A ready step is sent at once, in-process, as an ordinary request to the
     gateway, with its `priority` as the `X-Muse-Priority` header. From then
     on the gateway's one shared queue treats it like a direct request.
  3. The dispatcher marks the ASGI scope with `BATCH_STEP_SCOPE_KEY`, which
     no HTTP client can set. The gateway then skips auth (checked here at
     submission), the queue wait limit and the flood guard, and uses a
     concurrency cap of 1 on a model that declares none.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import mimetypes
import re
import time
from typing import Any, Awaitable, Callable
from urllib.parse import unquote
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
import httpx

from muse.cli_impl.queueing import BATCH_STEP_SCOPE_KEY
from muse.core.auth_middleware import require_admitted_principal
from muse.core.errors import error_response

logger = logging.getLogger(__name__)

MAX_STEPS_PER_BATCH = 100
INLINE_JSON_MAX_BYTES = 256 * 1024
DEFAULT_MAX_BATCHES = 100
DEFAULT_RETENTION_SECONDS = 1800.0
DEFAULT_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_STEP_OUTPUT_BYTES = 64 * 1024 * 1024

_STEP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_TERMINAL_BATCH_STATES = frozenset({"done", "failed", "partial", "cancelled"})

_EXT_BY_CONTENT_TYPE = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/opus": ".opus",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/flac": ".flac",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/svg+xml": ".svg",
    "video/mp4": ".mp4",
    "application/json": ".json",
    "application/zip": ".zip",
    "text/plain": ".txt",
}


class BatchError(Exception):
    """Structured HTTP error emitted as an OpenAI-style error envelope."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers

    def to_response(self) -> JSONResponse:
        return error_response(
            self.status, self.code, self.message, headers=self.headers,
        )


class _AbortBoundedResponse(BaseException):
    """Internal BaseException raised inside `bounded_send` to unwind ASGI cleanly.

    Inherits from ``BaseException`` (not ``Exception``) so Starlette's
    ``ServerErrorMiddleware`` and FastAPI exception handlers do not intercept it
    or log a spurious 500 traceback when tripping on ``http.response.start``
    (before ``response_started`` becomes True), while ``finally:`` cleanup blocks
    (such as ``_OwnedStreamingResponse._cleanup``) still run normally.
    ``marked_app`` translates it back into :class:`_StepOutputTooLargeError`.
    """


class _StepOutputTooLargeError(Exception):
    """Raised from the ASGI `send` wrapper as soon as a step's output exceeds the cap."""

    def __init__(
        self,
        *,
        observed_bytes: int,
        limit_bytes: int,
        status_code: int | None = None,
        content_type: str = "",
    ) -> None:
        msg = (
            f"step output ({observed_bytes} bytes) exceeds per-step limit "
            f"of {limit_bytes} bytes"
        )
        super().__init__(msg)
        self.observed_bytes = observed_bytes
        self.limit_bytes = limit_bytes
        self.status_code = status_code
        self.content_type = content_type


@dataclass(frozen=True)
class FileRefSpec:
    """Declarative reference to an upstream step's raw output bytes."""

    from_step: str
    filename: str | None = None
    content_type: str | None = None


@dataclass(frozen=True)
class DispatchRequest:
    """One step as an ordinary HTTP request, handed to the dispatcher."""

    method: str
    path: str
    query: dict[str, Any] = field(default_factory=dict)
    body: dict[str, Any] | None = None
    files: dict[str, tuple[str, bytes, str]] | None = None
    headers: dict[str, str] | None = None
    model: str | None = None
    batch_id: str = ""
    step_id: str = ""


@dataclass(frozen=True)
class DispatchResult:
    """Raw HTTP response returned by a step dispatcher."""

    status_code: int
    content_type: str = "application/json"
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class StepInput:
    """The validated shape of one step."""

    id: str
    method: str
    path: str
    body: dict[str, Any] | None
    query: dict[str, Any]
    files: dict[str, FileRefSpec]
    depends_on: list[str]
    priority: int


@dataclass
class StepRecord:
    """Mutable runtime state for a single step inside a submitted batch."""

    batch_id: str
    id: str
    method: str
    path: str
    body: dict[str, Any] | None
    query: dict[str, Any]
    files: dict[str, FileRefSpec]
    depends_on: list[str]
    priority: int
    model: str | None
    seq: int
    created_mono: float
    started_mono: float | None = None
    finished_mono: float | None = None
    state: str = "queued"
    status_code: int | None = None
    content_type: str | None = None
    error: str | None = None
    # The gateway's error object for an HTTP failure, verbatim (code,
    # message, retryable, retry_after_seconds and the facts behind it).
    error_detail: dict[str, Any] | None = None
    inline_result: Any = None
    output_data: bytes | None = None
    output_bytes: int | None = None
    output_sha256: str | None = None
    output_evicted: bool = False
    _inputs_consumed: bool = False

    @property
    def elapsed_ms(self) -> float | None:
        if self.started_mono is None or self.finished_mono is None:
            return None
        return round(max(0.0, (self.finished_mono - self.started_mono) * 1000.0), 1)

    def to_dict(self, *, include_result: bool = True) -> dict[str, Any]:
        has_output = self.state == "done" and self.output_data is not None
        out: dict[str, Any] = {
            "id": self.id,
            "state": self.state,
            "model": self.model,
            "method": self.method,
            "path": self.path,
            "depends_on": list(self.depends_on),
            "priority": self.priority,
            "status_code": self.status_code,
            "content_type": self.content_type,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
            "result": self.inline_result if include_result else None,
            "output_bytes": self.output_bytes,
            "output_sha256": self.output_sha256,
            "output_url": (
                f"/v1/batches/{self.batch_id}/steps/{self.id}/output"
                if has_output
                else None
            ),
        }
        if self.output_evicted:
            out["output_evicted"] = True
        if self.error_detail is not None:
            out["error_detail"] = self.error_detail
        return out


@dataclass
class BatchRecord:
    """Mutable runtime state for one submitted batch/DAG."""

    batch_id: str
    steps: list[StepRecord]
    created_at: str
    created_mono: float
    created_seq: int = 0
    finished_at: str | None = None
    finished_mono: float | None = None
    owner_id: str | None = None
    owner_name: str | None = None

    def __post_init__(self) -> None:
        self.steps_by_id: dict[str, StepRecord] = {s.id: s for s in self.steps}

    @property
    def counts(self) -> dict[str, int]:
        c = {
            "total": len(self.steps),
            "queued": 0,
            "running": 0,
            "done": 0,
            "failed": 0,
            "skipped": 0,
            "cancelled": 0,
        }
        for s in self.steps:
            if s.state in c:
                c[s.state] += 1
        return c

    @property
    def state(self) -> str:
        c = self.counts
        if c["running"] > 0:
            return "running"
        if c["queued"] > 0:
            if c["done"] or c["failed"] or c["skipped"] or c["cancelled"]:
                return "running"
            return "queued"
        if c["done"] == c["total"]:
            return "done"
        if c["done"] > 0:
            return "partial"
        if c["cancelled"] > 0 and c["failed"] == 0:
            return "cancelled"
        return "failed"

    @property
    def is_terminal(self) -> bool:
        return self.state in _TERMINAL_BATCH_STATES

    def deps_satisfied(self, step: StepRecord) -> bool:
        return all(self.steps_by_id[d].state == "done" for d in step.depends_on)

    def referenced_upstream_steps(self) -> set[str]:
        """Upstream step IDs still needed by a step whose inputs have not been built."""
        refs: set[str] = set()
        for step in self.steps:
            if (
                step.state in ("queued", "running")
                and not step._inputs_consumed
                and step.files
            ):
                for spec in step.files.values():
                    refs.add(spec.from_step)
        return refs

    def to_dict(self, *, include_results: bool = True) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "state": self.state,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "counts": self.counts,
            "steps": [
                s.to_dict(include_result=include_results) for s in self.steps
            ],
        }



def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _base_media_type(content_type: str | None) -> str:
    if not content_type:
        return ""
    return content_type.partition(";")[0].strip().lower()


def _is_json_content_type(content_type: str | None) -> bool:
    mt = _base_media_type(content_type)
    return mt == "application/json" or mt.endswith("+json")


def _default_filename(step_id: str, content_type: str) -> str:
    mt = _base_media_type(content_type)
    ext = _EXT_BY_CONTENT_TYPE.get(mt)
    if ext is None and mt:
        ext = mimetypes.guess_extension(mt)
    return f"{step_id}{ext or '.bin'}"


def _stringify_form_fields(body: dict[str, Any] | None) -> dict[str, str]:
    if not body:
        return {}
    out: dict[str, str] = {}
    for key, value in body.items():
        if value is None:
            continue
        if isinstance(value, bool):
            out[str(key)] = "true" if value else "false"
        elif isinstance(value, (dict, list)):
            out[str(key)] = json.dumps(value)
        else:
            out[str(key)] = str(value)
    return out

def _is_clean_step_path(raw_path: Any) -> bool:
    """Return True iff `raw_path` is a canonical, non-encoded absolute URL path."""
    if (
        not isinstance(raw_path, str)
        or not raw_path.startswith("/")
        or "//" in raw_path
        or "?" in raw_path
        or "#" in raw_path
        or "%" in raw_path
        or "\\" in raw_path
        or any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in raw_path)
    ):
        return False
    if any(seg in (".", "..") for seg in raw_path.split("/")):
        return False
    if unquote(raw_path) != raw_path:
        return False
    try:
        if httpx.URL(raw_path).path != raw_path:
            return False
    except Exception:  # noqa: BLE001
        return False
    return True


def make_asgi_dispatcher(
    app: Any,
    *,
    max_step_output_bytes: int = DEFAULT_MAX_STEP_OUTPUT_BYTES,
) -> Callable[[DispatchRequest], Awaitable[DispatchResult]]:
    """Send steps in-process to `app`, marking each scope as a batch step.

    httpx's ASGITransport runs the app inside the calling task and enforces
    no timeout, so a step can wait in the shared queue as long as it must,
    and cancelling the step's task cancels its request.

    Enforces `scope["path"] == req.path` and caps response bytes streaming
    through `send` so oversized or streaming responses abort immediately
    without buffering unbounded memory in the gateway.
    """

    async def _dispatch(req: DispatchRequest) -> DispatchResult:
        expected_path = req.path

        async def marked_app(scope: dict, receive: Any, send: Any) -> None:
            if scope.get("type") == "http":
                actual_path = scope.get("path")
                if actual_path != expected_path:
                    raise AssertionError(
                        f"batch step path mismatch: expected {expected_path!r}, "
                        f"got {actual_path!r}"
                    )
                scope[BATCH_STEP_SCOPE_KEY] = True

            tripped: _StepOutputTooLargeError | None = None
            status_code: int | None = None
            content_type = ""
            received_bytes = 0

            async def bounded_send(message: dict[str, Any]) -> None:
                nonlocal tripped, status_code, content_type, received_bytes
                if tripped is not None:
                    raise _AbortBoundedResponse()
                msg_type = message.get("type")
                if msg_type == "http.response.start":
                    status_code = int(message.get("status", 0))
                    declared_len: int | None = None
                    for raw_k, raw_v in message.get("headers") or ():
                        k = raw_k.decode("latin-1").lower()
                        if k == "content-type":
                            content_type = raw_v.decode("latin-1")
                        elif k == "content-length":
                            try:
                                declared_len = int(raw_v.decode("latin-1").strip())
                            except ValueError:
                                declared_len = None
                    if (
                        declared_len is not None
                        and declared_len > max_step_output_bytes
                    ):
                        tripped = _StepOutputTooLargeError(
                            observed_bytes=declared_len,
                            limit_bytes=max_step_output_bytes,
                            status_code=status_code,
                            content_type=content_type,
                        )
                        raise _AbortBoundedResponse()
                elif msg_type == "http.response.body":
                    chunk = message.get("body") or b""
                    received_bytes += len(chunk)
                    if received_bytes > max_step_output_bytes:
                        tripped = _StepOutputTooLargeError(
                            observed_bytes=received_bytes,
                            limit_bytes=max_step_output_bytes,
                            status_code=status_code,
                            content_type=content_type,
                        )
                        raise _AbortBoundedResponse()
                await send(message)

            try:
                await app(scope, receive, bounded_send)
            except BaseException:
                if tripped is not None:
                    raise tripped from None
                raise
            if tripped is not None:
                raise tripped

        transport = httpx.ASGITransport(app=marked_app)
        params = {k: v for k, v in req.query.items() if v is not None} or None
        headers = dict(req.headers or {})
        async with httpx.AsyncClient(
            transport=transport, base_url="http://muse.internal",
        ) as client:
            if req.files:
                resp = await client.request(
                    req.method, req.path, params=params,
                    data=_stringify_form_fields(req.body),
                    files=req.files, headers=headers,
                )
            elif req.method in ("GET", "DELETE") and not req.body:
                resp = await client.request(
                    req.method, req.path, params=params, headers=headers,
                )
            else:
                resp = await client.request(
                    req.method, req.path, params=params,
                    json=req.body if req.body is not None else {},
                    headers=headers,
                )
        return DispatchResult(
            status_code=resp.status_code,
            content_type=str(resp.headers.get("content-type", "") or ""),
            body=resp.content,
            headers=dict(resp.headers),
        )

    return _dispatch


def _check_route(step: StepInput) -> None:
    """Reject a step whose method and path match no inference route.

    Uses the gateway's own route table, so control-plane paths (`/v1/batches`,
    `/v1/admin/*`, `/v1/telemetry/*`, `/health`, ...) are refused too. Model
    checks (unknown, disabled, wrong modality) are left to the gateway and
    surface as that step's failure.
    """
    from muse.cli_impl import gateway

    route_modality, allowed_methods = gateway._match_modality_route(
        step.method, step.path,
    )
    if route_modality is not None:
        return
    if allowed_methods:
        allow = ", ".join(sorted(allowed_methods))
        raise BatchError(
            405,
            "method_not_allowed",
            f"step {step.id!r}: Method {step.method} is not allowed on {step.path}; use {allow}.",
            headers={"Allow": allow},
        )
    raise BatchError(
        404,
        "not_found",
        f"step {step.id!r}: {gateway._unknown_route_message(step.method, step.path)}",
    )


def _step_model(step: StepInput) -> str | None:
    """The `model` the caller named in the body or query, for display only."""
    for source in (step.body, step.query):
        if isinstance(source, dict) and isinstance(source.get("model"), str):
            return source["model"]
    return None


def _parse_and_validate_steps(
    payload: Any,
    *,
    max_steps: int,
) -> list[StepInput]:
    """Validate batch JSON structure, step IDs, files refs, and DAG acyclicity."""
    if not isinstance(payload, dict):
        raise BatchError(
            400, "invalid_request", "request body must be a JSON object",
        )
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise BatchError(
            400,
            "invalid_request",
            "`steps` must be a non-empty list of step objects",
        )
    if len(raw_steps) > max_steps:
        raise BatchError(
            400,
            "too_many_steps",
            f"batch contains {len(raw_steps)} steps; maximum is {max_steps}",
        )

    parsed: list[StepInput] = []
    seen_ids: set[str] = set()

    for idx, raw in enumerate(raw_steps, start=1):
        if not isinstance(raw, dict):
            raise BatchError(
                400, "invalid_request", f"steps[{idx - 1}] must be an object",
            )
        raw_id = raw.get("id")
        if raw_id is None:
            step_id = f"step-{idx}"
        elif isinstance(raw_id, str) and _STEP_ID_RE.match(raw_id):
            step_id = raw_id
        else:
            raise BatchError(
                400,
                "invalid_step_id",
                f"steps[{idx - 1}].id {raw_id!r} must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}",
            )
        if step_id in seen_ids:
            raise BatchError(
                400,
                "duplicate_step_id",
                f"duplicate step id {step_id!r} in batch",
            )
        seen_ids.add(step_id)

        raw_method = raw.get("method", "POST")
        if not isinstance(raw_method, str) or not raw_method.strip():
            raise BatchError(
                400, "invalid_method", f"step {step_id!r}: `method` must be a string",
            )
        method = raw_method.strip().upper()
        if method not in _ALLOWED_METHODS:
            raise BatchError(
                400,
                "invalid_method",
                f"step {step_id!r}: unsupported HTTP method {method!r}",
            )

        raw_path = raw.get("path")
        if not _is_clean_step_path(raw_path):
            raise BatchError(
                400,
                "invalid_path",
                f"step {step_id!r}: `path` must be a clean, canonical absolute path starting with '/' (no percent-encoding, '..' or query string; put query params in `query`)",
            )

        raw_body = raw.get("body")
        if raw_body is not None and not isinstance(raw_body, dict):
            raise BatchError(
                400,
                "invalid_request",
                f"step {step_id!r}: `body` must be a JSON object when provided",
            )

        raw_query = raw.get("query")
        if raw_query is None:
            query: dict[str, Any] = {}
        elif isinstance(raw_query, dict):
            query = dict(raw_query)
        else:
            raise BatchError(
                400,
                "invalid_request",
                f"step {step_id!r}: `query` must be a JSON object when provided",
            )

        raw_priority = raw.get("priority", 0)
        if isinstance(raw_priority, bool) or not isinstance(raw_priority, int):
            raise BatchError(
                400,
                "invalid_request",
                f"step {step_id!r}: `priority` must be an integer",
            )

        raw_deps = raw.get("depends_on")
        deps: list[str] = []
        if raw_deps is not None:
            if not isinstance(raw_deps, list):
                raise BatchError(
                    400,
                    "invalid_dependency",
                    f"step {step_id!r}: `depends_on` must be a list of step ids",
                )
            for dep in raw_deps:
                if not isinstance(dep, str) or not dep:
                    raise BatchError(
                        400,
                        "invalid_dependency",
                        f"step {step_id!r}: each entry in `depends_on` must be a non-empty string",
                    )
                if dep not in deps:
                    deps.append(dep)

        raw_files = raw.get("files")
        files: dict[str, FileRefSpec] = {}
        if raw_files is not None:
            if not isinstance(raw_files, dict):
                raise BatchError(
                    400,
                    "invalid_files",
                    f"step {step_id!r}: `files` must be an object mapping field names to file specs",
                )
            for field_name, spec in raw_files.items():
                if not isinstance(field_name, str) or not field_name.strip():
                    raise BatchError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: file field name must be a non-empty string",
                    )
                if not isinstance(spec, dict):
                    raise BatchError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: files[{field_name!r}] must be an object with `from_step`",
                    )
                from_step = spec.get("from_step")
                if not isinstance(from_step, str) or not from_step:
                    raise BatchError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: files[{field_name!r}].from_step must be a non-empty step id",
                    )
                filename = spec.get("filename")
                if filename is not None and (
                    not isinstance(filename, str)
                    or not filename
                    or "/" in filename
                    or "\\" in filename
                    or any(ord(c) < 32 or ord(c) == 127 for c in filename)
                ):
                    raise BatchError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: files[{field_name!r}].filename is invalid",
                    )
                content_type = spec.get("content_type")
                if content_type is not None and (
                    not isinstance(content_type, str) or not content_type.strip()
                ):
                    raise BatchError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: files[{field_name!r}].content_type must be a non-empty string",
                    )
                files[field_name] = FileRefSpec(
                    from_step=from_step,
                    filename=filename,
                    content_type=content_type.strip() if content_type else None,
                )
                if from_step not in deps:
                    deps.append(from_step)

        parsed.append(
            StepInput(
                id=step_id,
                method=method,
                path=raw_path,
                body=dict(raw_body) if raw_body is not None else None,
                query=query,
                files=files,
                depends_on=deps,
                priority=raw_priority,
            )
        )

    # Validate dependency existence and acyclicity (Kahn's algorithm)
    in_degree: dict[str, int] = {s.id: 0 for s in parsed}
    dependents: dict[str, list[str]] = {s.id: [] for s in parsed}
    for s in parsed:
        for dep in s.depends_on:
            if dep == s.id:
                raise BatchError(
                    400,
                    "invalid_dependency",
                    f"step {s.id!r} cannot depend on itself",
                )
            if dep not in seen_ids:
                raise BatchError(
                    400,
                    "invalid_dependency",
                    f"step {s.id!r} depends on unknown step {dep!r}",
                )
            dependents[dep].append(s.id)
            in_degree[s.id] += 1

    queue: deque[str] = deque(sid for sid, deg in in_degree.items() if deg == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in dependents[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if visited != len(parsed):
        cycle_nodes = sorted(sid for sid, deg in in_degree.items() if deg > 0)
        raise BatchError(
            400,
            "invalid_dependency",
            f"dependency cycle detected involving steps: {', '.join(cycle_nodes)}",
        )

    return parsed


def _error_object(body: bytes, content_type: str) -> dict[str, Any] | None:
    """The ``error`` object of an OpenAI-style JSON envelope, else None."""
    if not (_is_json_content_type(content_type) and body):
        return None
    try:
        payload = json.loads(body)
    except Exception:  # noqa: BLE001
        return None
    err = payload.get("error") if isinstance(payload, dict) else None
    return err if isinstance(err, dict) else None


def _extract_http_error(status_code: int, body: bytes, content_type: str) -> str:
    if _is_json_content_type(content_type) and body:
        try:
            payload = json.loads(body)
        except Exception:  # noqa: BLE001
            payload = None
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                code = err.get("code")
                msg = err.get("message")
                if isinstance(msg, str) and msg:
                    return f"{code}: {msg}" if isinstance(code, str) and code else msg
            detail = payload.get("detail")
            if isinstance(detail, str) and detail:
                return f"HTTP {status_code}: {detail}"
    snippet = body[:200].decode("utf-8", errors="replace").strip() if body else ""
    return f"HTTP {status_code}: {snippet}" if snippet else f"HTTP {status_code}"


class BatchRunner:
    """Holds batches, sends each step when its dependencies have succeeded."""

    def __init__(
        self,
        *,
        dispatch_fn: Callable[[DispatchRequest], Awaitable[DispatchResult]],
        check_route: Callable[[StepInput], None] = _check_route,
        max_steps: int = MAX_STEPS_PER_BATCH,
        max_batches: int = DEFAULT_MAX_BATCHES,
        retention_seconds: float = DEFAULT_RETENTION_SECONDS,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        max_step_output_bytes: int = DEFAULT_MAX_STEP_OUTPUT_BYTES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._dispatch_fn = dispatch_fn
        self._check_route = check_route
        self.max_steps = max_steps
        self.max_batches = max_batches
        self.retention_seconds = retention_seconds
        self.max_artifact_bytes = max_artifact_bytes
        self.max_step_output_bytes = max_step_output_bytes
        self._clock = clock

        self._batches: dict[str, BatchRecord] = {}
        self._step_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._total_artifact_bytes: int = 0
        self._seq: int = 0
        self._batch_seq: int = 0
        self._closed: bool = False

    def summary(self) -> dict[str, int]:
        """Compact live counts for `/status`."""
        active_batches = queued_steps = running_steps = 0
        for batch in self._batches.values():
            if not batch.is_terminal:
                active_batches += 1
            for step in batch.steps:
                if step.state == "queued":
                    queued_steps += 1
                elif step.state == "running":
                    running_steps += 1
        return {
            "active_batches": active_batches,
            "queued_steps": queued_steps,
            "running_steps": running_steps,
        }

    async def submit(
        self,
        payload: Any,
        *,
        principal: Any = None,
    ) -> BatchRecord:
        """Validate a whole batch, accept it, and send its ready steps."""
        if self._closed:
            raise BatchError(
                503, "server_shutting_down", "batches runner is shutting down",
            )

        self._reap_batches()
        if len(self._batches) >= self.max_batches:
            self._evict_oldest_terminal_batches(target=self.max_batches - 1)
        if len(self._batches) >= self.max_batches:
            raise BatchError(
                503,
                "too_many_batches",
                f"maximum of {self.max_batches} active batches reached; wait or cancel existing batches",
            )

        step_inputs = _parse_and_validate_steps(payload, max_steps=self.max_steps)
        for s_in in step_inputs:
            self._check_route(s_in)

        # Steps skip the gateway's auth check (they carry the batch mark), so
        # every step is authorized here against the submitting principal.
        if principal is not None:
            from muse.core.auth import classify_endpoint

            for s_in in step_inputs:
                ep = classify_endpoint(s_in.method, s_in.path)
                if not principal.allows(ep):
                    raise BatchError(
                        403,
                        "insufficient_scope",
                        f"step {s_in.id!r}: token {principal.name!r} does not grant "
                        f"access to {s_in.method} {s_in.path}",
                    )

        now_mono = self._clock()
        batch_id = f"bat_{uuid.uuid4().hex[:12]}"
        steps: list[StepRecord] = []
        for s_in in step_inputs:
            self._seq += 1
            steps.append(
                StepRecord(
                    batch_id=batch_id,
                    id=s_in.id,
                    method=s_in.method,
                    path=s_in.path,
                    body=s_in.body,
                    query=s_in.query,
                    files=s_in.files,
                    depends_on=list(s_in.depends_on),
                    priority=s_in.priority,
                    model=_step_model(s_in),
                    seq=self._seq,
                    created_mono=now_mono,
                )
            )

        self._batch_seq += 1
        batch = BatchRecord(
            batch_id=batch_id,
            steps=steps,
            created_at=_iso_now(),
            created_mono=now_mono,
            created_seq=self._batch_seq,
            owner_id=self._principal_owner_id(principal),
            owner_name=getattr(principal, "name", None) if principal is not None else None,
        )
        self._batches[batch_id] = batch
        self._advance(batch)
        return batch

    @staticmethod
    def _principal_owner_id(principal: Any) -> str | None:
        if principal is None:
            return None
        return getattr(principal, "account_id", None) or getattr(principal, "id", None)

    @classmethod
    def _principal_can_access(cls, batch: BatchRecord, principal: Any) -> bool:
        if principal is None or batch.owner_id is None:
            return True
        if callable(getattr(principal, "is_universal", None)) and principal.is_universal():
            return True
        return batch.owner_id == cls._principal_owner_id(principal)

    def list_batches(self, *, principal: Any = None) -> dict[str, Any]:
        """List batches newest-first along with aggregate queued/running counts."""
        self._reap_batches()
        visible = [
            b for b in self._batches.values()
            if self._principal_can_access(b, principal)
        ]
        ordered = sorted(
            visible,
            key=lambda b: (b.created_mono, b.created_seq),
            reverse=True,
        )
        return {
            "object": "list",
            "data": [b.to_dict(include_results=False) for b in ordered],
            "queued_steps": sum(
                1 for b in visible for s in b.steps if s.state == "queued"
            ),
            "running_steps": sum(
                1 for b in visible for s in b.steps if s.state == "running"
            ),
        }

    def get_batch(self, batch_id: str, *, principal: Any = None) -> BatchRecord:
        batch = self._batches.get(batch_id)
        if batch is None or not self._principal_can_access(batch, principal):
            raise BatchError(
                404, "batch_not_found", f"batch {batch_id!r} not found",
            )
        return batch

    def get_step_output(
        self, batch_id: str, step_id: str, *, principal: Any = None,
    ) -> tuple[bytes, str]:
        batch = self.get_batch(batch_id, principal=principal)
        step = batch.steps_by_id.get(step_id)
        if step is None:
            raise BatchError(
                404,
                "step_not_found",
                f"step {step_id!r} not found in batch {batch_id!r}",
            )
        if step.state != "done":
            raise BatchError(
                409,
                "step_not_ready",
                f"step {step_id!r} is in state {step.state!r}; output is only available when 'done'",
            )
        if step.output_evicted or step.output_data is None:
            raise BatchError(
                410,
                "output_evicted",
                f"output for step {step_id!r} in batch {batch_id!r} was evicted due to artifact memory limits",
            )
        return step.output_data, step.content_type or "application/octet-stream"

    def cancel_batch(self, batch_id: str, *, principal: Any = None) -> BatchRecord:
        """Cancel every step of `batch_id` that has not finished.

        A sent step's request is cancelled too, wherever it is waiting.
        """
        batch = self.get_batch(batch_id, principal=principal)
        self._cancel_steps(batch, "cancelled")
        return batch

    async def shutdown(self) -> None:
        """Cancel every unfinished step and wait for the sent ones to stop."""
        self._closed = True
        for batch in self._batches.values():
            self._cancel_steps(batch, "server shutting down")
        tasks = list(self._step_tasks.values())
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._step_tasks.clear()

    # ------------------------------------------------------------------
    # Dependency graph
    # ------------------------------------------------------------------

    def _cancel_steps(self, batch: BatchRecord, reason: str) -> None:
        now = self._clock()
        for step in batch.steps:
            if step.state not in ("queued", "running"):
                continue
            step.state = "cancelled"
            step.error = reason
            step.finished_mono = now
            task = self._step_tasks.get((batch.batch_id, step.id))
            if task is not None:
                task.cancel()
        self._finalize_batch_if_terminal(batch, now)
        self._enforce_artifact_cap()

    def _advance(self, batch: BatchRecord) -> None:
        """Skip steps whose dependencies failed; send steps that are ready."""
        now = self._clock()
        changed = True
        while changed:
            changed = False
            for step in batch.steps:
                if step.state != "queued":
                    continue
                failed = next(
                    (d for d in step.depends_on
                     if batch.steps_by_id[d].state in ("failed", "skipped", "cancelled")),
                    None,
                )
                if failed is not None:
                    step.state = "skipped"
                    step.error = (
                        f"skipped because dependency {failed!r} "
                        f"{batch.steps_by_id[failed].state}"
                    )
                    step.finished_mono = now
                    changed = True
        if not self._closed:
            for step in batch.steps:
                if step.state == "queued" and batch.deps_satisfied(step):
                    step.state = "running"
                    step.started_mono = now
                    # Snapshot upstream `files` synchronously before returning so
                    # synchronous `_enforce_artifact_cap()` right after `_advance()`
                    # can neither evict an upstream blob before this step's first
                    # tick nor keep already-consumed upstream blobs pinned.
                    req: DispatchRequest | None = None
                    build_error: Exception | None = None
                    try:
                        req = self._build_request(batch, step)
                    except Exception as exc:  # noqa: BLE001
                        build_error = exc
                    step._inputs_consumed = True
                    key = (batch.batch_id, step.id)
                    task = asyncio.create_task(
                        self._run_step(
                            batch, step, req=req, build_error=build_error,
                        ),
                        name=f"muse-batch-{batch.batch_id}-{step.id}",
                    )
                    self._step_tasks[key] = task
                    # A done callback, not the task's own finally: a task
                    # cancelled before it first runs never enters its body.
                    task.add_done_callback(
                        lambda _t, k=key: self._step_tasks.pop(k, None))
        self._finalize_batch_if_terminal(batch, now)

    def _finalize_batch_if_terminal(self, batch: BatchRecord, now: float) -> None:
        if batch.is_terminal and batch.finished_mono is None:
            batch.finished_mono = now
            batch.finished_at = _iso_now()

    def _build_request(self, batch: BatchRecord, step: StepRecord) -> DispatchRequest:
        files: dict[str, tuple[str, bytes, str]] | None = None
        if step.files:
            files = {}
            for field_name, spec in step.files.items():
                upstream = batch.steps_by_id[spec.from_step]
                if upstream.output_data is None:
                    if upstream.output_evicted:
                        raise RuntimeError(
                            f"upstream step {spec.from_step!r} output was evicted "
                            "due to artifact memory limits"
                        )
                    raise RuntimeError(
                        f"upstream step {spec.from_step!r} output is unavailable"
                    )
                ct = (
                    spec.content_type
                    or _base_media_type(upstream.content_type)
                    or "application/octet-stream"
                )
                filename = spec.filename or _default_filename(spec.from_step, ct)
                files[field_name] = (filename, upstream.output_data, ct)
        headers = {"X-Muse-Priority": str(step.priority)}
        return DispatchRequest(
            method=step.method,
            path=step.path,
            query=dict(step.query),
            body=dict(step.body) if step.body is not None else None,
            files=files,
            headers=headers,
            model=step.model,
            batch_id=step.batch_id,
            step_id=step.id,
        )

    @staticmethod
    def _record_step_output_too_large(
        step: StepRecord,
        *,
        observed_bytes: int,
        limit_bytes: int,
        status_code: int | None,
        content_type: str | None,
    ) -> None:
        msg = (
            f"step output ({observed_bytes} bytes) exceeds per-step limit "
            f"of {limit_bytes} bytes"
        )
        step.status_code = status_code
        step.content_type = content_type or None
        step.state = "failed"
        step.output_bytes = observed_bytes
        step.error = f"step_output_too_large: {msg}"
        step.error_detail = {
            "code": "step_output_too_large",
            "message": msg,
            "type": "server_error",
            "retryable": False,
        }

    async def _run_step(
        self,
        batch: BatchRecord,
        step: StepRecord,
        *,
        req: DispatchRequest | None = None,
        build_error: Exception | None = None,
    ) -> None:
        try:
            if build_error is not None:
                raise build_error
            if req is None:
                req = self._build_request(batch, step)
                step._inputs_consumed = True
            res = await self._dispatch_fn(req)
            if step.state == "cancelled":
                return
            if len(res.body) > self.max_step_output_bytes:
                self._record_step_output_too_large(
                    step,
                    observed_bytes=len(res.body),
                    limit_bytes=self.max_step_output_bytes,
                    status_code=res.status_code,
                    content_type=res.content_type,
                )
            elif 200 <= res.status_code < 300:
                step.status_code = res.status_code
                step.content_type = res.content_type or None
                step.state = "done"
                step.output_bytes = len(res.body)
                step.output_sha256 = hashlib.sha256(res.body).hexdigest()
                step.output_data = res.body
                self._total_artifact_bytes += len(res.body)
                if (
                    _is_json_content_type(res.content_type)
                    and len(res.body) <= INLINE_JSON_MAX_BYTES
                ):
                    try:
                        step.inline_result = json.loads(res.body)
                    except ValueError:
                        step.inline_result = None
            else:
                step.status_code = res.status_code
                step.content_type = res.content_type or None
                step.state = "failed"
                step.error = _extract_http_error(
                    res.status_code, res.body, res.content_type,
                )
                step.error_detail = _error_object(res.body, res.content_type)
        except _StepOutputTooLargeError as exc:
            if step.state == "cancelled":
                return
            self._record_step_output_too_large(
                step,
                observed_bytes=exc.observed_bytes,
                limit_bytes=exc.limit_bytes,
                status_code=exc.status_code,
                content_type=exc.content_type,
            )
        except asyncio.CancelledError:
            step.state = "cancelled"
            step.error = step.error or "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001
            if step.state == "cancelled":
                return
            logger.warning(
                "batch step %s/%s failed unexpectedly: %s",
                step.batch_id, step.id, exc, exc_info=True,
            )
            step.state = "failed"
            step.error = str(exc) or type(exc).__name__
        finally:
            if step.finished_mono is None:
                step.finished_mono = self._clock()
            self._advance(batch)
            self._enforce_artifact_cap()

    # ------------------------------------------------------------------
    # Bounded memory: batch retention & artifact cap eviction
    # ------------------------------------------------------------------

    def _release_batch_artifacts(self, batch: BatchRecord) -> None:
        for step in batch.steps:
            if step.output_data is not None:
                self._total_artifact_bytes = max(
                    0, self._total_artifact_bytes - len(step.output_data),
                )
                step.output_data = None
                step.output_evicted = True

    def _reap_batches(self) -> None:
        now = self._clock()
        expired = [
            bid
            for bid, batch in self._batches.items()
            if (
                batch.is_terminal
                and batch.finished_mono is not None
                and (now - batch.finished_mono) >= self.retention_seconds
            )
        ]
        for bid in expired:
            batch = self._batches.pop(bid, None)
            if batch is not None:
                self._release_batch_artifacts(batch)

    def _evict_oldest_terminal_batches(self, *, target: int) -> None:
        terminal = sorted(
            (b for b in self._batches.values() if b.is_terminal),
            key=lambda b: (
                b.finished_mono if b.finished_mono is not None else b.created_mono,
                b.created_mono,
                b.created_seq,
            ),
        )
        for batch in terminal:
            if len(self._batches) <= target:
                break
            self._batches.pop(batch.batch_id, None)
            self._release_batch_artifacts(batch)

    def _enforce_artifact_cap(self) -> None:
        if self._total_artifact_bytes <= self.max_artifact_bytes:
            return

        # 1. Evict binary blobs of oldest finished batches first (keep metadata).
        finished_batches = sorted(
            (b for b in self._batches.values() if b.is_terminal),
            key=lambda b: (
                b.finished_mono if b.finished_mono is not None else b.created_mono,
                b.created_mono,
                b.created_seq,
            ),
        )
        for batch in finished_batches:
            if self._total_artifact_bytes <= self.max_artifact_bytes:
                return
            self._release_batch_artifacts(batch)

        if self._total_artifact_bytes <= self.max_artifact_bytes:
            return

        # 2. Still over cap: evict unreferenced done-step blobs in active batches
        # (never evict outputs still needed by a downstream `files.from_step`).
        active_steps: list[StepRecord] = []
        for batch in self._batches.values():
            if batch.is_terminal:
                continue
            protected = batch.referenced_upstream_steps()
            for step in batch.steps:
                if (
                    step.output_data is not None
                    and step.id not in protected
                ):
                    active_steps.append(step)
        active_steps.sort(
            key=lambda s: (
                s.finished_mono if s.finished_mono is not None else s.created_mono,
                s.seq,
            )
        )
        for step in active_steps:
            if self._total_artifact_bytes <= self.max_artifact_bytes:
                return
            assert step.output_data is not None
            self._total_artifact_bytes = max(
                0, self._total_artifact_bytes - len(step.output_data),
            )
            step.output_data = None
            step.output_evicted = True

        if self._total_artifact_bytes <= self.max_artifact_bytes:
            return

        # 3. Hard ceiling: even `files`-referenced upstream blobs cannot pin
        # unbounded RAM past `max_artifact_bytes`. Evict from the batches
        # holding the most pinned bytes first so an oversized batch cannot
        # starve smaller concurrent batches.
        batch_pinned: dict[str, int] = {}
        protected_steps: list[StepRecord] = []
        for batch in self._batches.values():
            if batch.is_terminal:
                continue
            pinned = 0
            for step in batch.steps:
                if step.output_data is not None:
                    pinned += len(step.output_data)
                    protected_steps.append(step)
            if pinned:
                batch_pinned[batch.batch_id] = pinned
        protected_steps.sort(
            key=lambda s: (
                -batch_pinned.get(s.batch_id, 0),
                s.finished_mono if s.finished_mono is not None else s.created_mono,
                s.seq,
            )
        )
        for step in protected_steps:
            if self._total_artifact_bytes <= self.max_artifact_bytes:
                return
            if step.output_data is None:
                continue
            self._total_artifact_bytes = max(
                0, self._total_artifact_bytes - len(step.output_data),
            )
            step.output_data = None
            step.output_evicted = True


def build_batches_router(runner: BatchRunner) -> APIRouter:
    """Build the FastAPI router exposing `/v1/batches` endpoints."""
    router = APIRouter()

    def _principal(request: Request) -> Any:
        return require_admitted_principal(request)

    @router.post("/v1/batches")
    async def create_batch(request: Request) -> JSONResponse:
        try:
            raw = await request.body()
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return error_response(
                400, "invalid_request", "request body must be valid JSON",
            )
        try:
            batch = await runner.submit(
                payload,
                principal=_principal(request),
            )
        except BatchError as exc:
            return exc.to_response()
        return JSONResponse(status_code=202, content=batch.to_dict())

    @router.get("/v1/batches")
    async def list_batches(request: Request) -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content=runner.list_batches(principal=_principal(request)),
        )

    @router.get("/v1/batches/{batch_id}")
    async def get_batch(batch_id: str, request: Request) -> JSONResponse:
        try:
            batch = runner.get_batch(batch_id, principal=_principal(request))
        except BatchError as exc:
            return exc.to_response()
        return JSONResponse(status_code=200, content=batch.to_dict())

    @router.get("/v1/batches/{batch_id}/steps/{step_id}/output")
    async def get_step_output(
        batch_id: str, step_id: str, request: Request,
    ) -> Response:
        try:
            data, content_type = runner.get_step_output(
                batch_id, step_id, principal=_principal(request),
            )
        except BatchError as exc:
            return exc.to_response()
        return Response(content=data, status_code=200, media_type=content_type)

    @router.delete("/v1/batches/{batch_id}")
    async def cancel_batch(batch_id: str, request: Request) -> JSONResponse:
        try:
            batch = runner.cancel_batch(batch_id, principal=_principal(request))
        except BatchError as exc:
            return exc.to_response()
        return JSONResponse(status_code=200, content=batch.to_dict())

    return router
