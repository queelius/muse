"""Async locality-scheduled batch/DAG submission engine (`/v1/submit`).

Semantically dumb, physically locality-aware:
  - The scheduler knows zero modality semantics. Every step is an HTTP
    request (`method`, `path`, `query`, `body`, optional `files`,
    `depends_on`, `priority`) dispatched through an injected async
    dispatcher (in production, in-process against the gateway FastAPI app
    via `httpx.ASGITransport` so telemetry, profiles, queueing, and every
    modality route apply automatically).
  - Across all active batches from all callers, ready steps are greedily
    scheduled to maximize model locality:
      Tier 0: Resident models (zero eviction) and model-free light routes.
      Tier 1: Models that fit in currently free pool memory (zero eviction).
      Tier 2: Eviction-causing cold models grouped by model with locality
              scoring + anti-starvation aging, guarded against pool thrash.
"""
from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import mimetypes
import re
import time
from typing import Any, Awaitable, Callable, NamedTuple
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
import httpx

from muse.core.discovery import modality_discovery, model_optional_paths
from muse.core.errors import error_response

logger = logging.getLogger(__name__)

MAX_STEPS_PER_BATCH = 100
INLINE_JSON_MAX_BYTES = 256 * 1024
DEFAULT_MAX_BATCHES = 100
DEFAULT_RETENTION_SECONDS = 1800.0
DEFAULT_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_PARALLEL_STEPS = 4
DEFAULT_MAX_PARALLEL_PER_MODEL = 1
DEFAULT_STARVATION_SECONDS = 30.0

_STEP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_TERMINAL_STEP_STATES = frozenset({"done", "failed", "skipped", "cancelled"})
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
    "audio/midi": ".mid",
    "text/plain": ".txt",
}


class SubmitError(Exception):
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


class ModelPlacement(NamedTuple):
    """Physical pool and estimated footprint for one model."""

    pool: str
    memory_gb: float | None


@dataclass(frozen=True)
class FileRefSpec:
    """Declarative reference to an upstream step's raw output bytes."""

    from_step: str
    filename: str | None = None
    content_type: str | None = None


@dataclass(frozen=True)
class DispatchRequest:
    """Normalized HTTP step payload passed to the scheduler's dispatcher."""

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
    """Validated structural inputs of one step before catalog/route checks."""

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
    ready_at: float | None = None
    started_mono: float | None = None
    finished_mono: float | None = None
    state: str = "queued"
    status_code: int | None = None
    content_type: str | None = None
    error: str | None = None
    inline_result: Any = None
    output_data: bytes | None = None
    output_bytes: int | None = None
    output_sha256: str | None = None
    output_evicted: bool = False
    dispatched_tier: int | None = None
    dispatched_pool: str | None = None
    reserved_gb: float = 0.0

    @property
    def queued_ms(self) -> float | None:
        if self.ready_at is None or self.started_mono is None:
            return None
        return round(max(0.0, (self.started_mono - self.ready_at) * 1000.0), 1)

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
            "queued_ms": self.queued_ms,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
            "result": self.inline_result if include_result else None,
            "output_bytes": self.output_bytes,
            "output_sha256": self.output_sha256,
            "output_url": (
                f"/v1/submit/{self.batch_id}/steps/{self.id}/output"
                if has_output
                else None
            ),
        }
        if self.output_evicted:
            out["output_evicted"] = True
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
    _auth_header: str | None = field(default=None, repr=False)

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
        """Upstream step IDs still needed by a non-terminal step's `files`."""
        refs: set[str] = set()
        for step in self.steps:
            if step.state in ("queued", "running") and step.files:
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


def make_asgi_dispatcher(
    app: Any,
    *,
    timeout: float = 600.0,
) -> Callable[[DispatchRequest], Awaitable[DispatchResult]]:
    """Build the production in-process ASGI dispatcher against a FastAPI app."""

    async def _dispatch(req: DispatchRequest) -> DispatchResult:
        params = (
            {k: v for k, v in req.query.items() if v is not None}
            if req.query
            else None
        )
        headers = dict(req.headers) if req.headers else None
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://muse.internal",
            timeout=timeout,
        ) as client:
            if req.files:
                form_data = _stringify_form_fields(req.body)
                resp = await client.request(
                    req.method,
                    req.path,
                    params=params,
                    data=form_data,
                    files=req.files,
                    headers=headers,
                )
            elif req.method in ("GET", "DELETE") and not req.body:
                resp = await client.request(
                    req.method,
                    req.path,
                    params=params,
                    headers=headers,
                )
            else:
                resp = await client.request(
                    req.method,
                    req.path,
                    params=params,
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


def _normalize_dispatch_result(raw: Any) -> DispatchResult:
    if isinstance(raw, DispatchResult):
        return raw
    if isinstance(raw, httpx.Response):
        return DispatchResult(
            status_code=raw.status_code,
            content_type=str(raw.headers.get("content-type", "") or ""),
            body=raw.content,
            headers=dict(raw.headers),
        )
    if isinstance(raw, tuple) and len(raw) == 3:
        status_code, content_type, body = raw
        return DispatchResult(
            status_code=int(status_code),
            content_type=str(content_type or ""),
            body=bytes(body),
        )
    raise TypeError(f"unsupported dispatch result type: {type(raw).__name__}")


def _normalize_model_info(raw: Any, default_pool: str) -> ModelPlacement:
    if raw is None:
        return ModelPlacement(default_pool, None)
    if isinstance(raw, ModelPlacement):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        pool, mem = raw
        return ModelPlacement(
            str(pool or default_pool),
            float(mem) if isinstance(mem, (int, float)) and not isinstance(mem, bool) else None,
        )
    if isinstance(raw, dict):
        pool = raw.get("pool") or default_pool
        mem = raw.get("memory_gb")
        return ModelPlacement(
            str(pool),
            float(mem) if isinstance(mem, (int, float)) and not isinstance(mem, bool) else None,
        )
    return ModelPlacement(default_pool, None)


def _is_light_route(method: str, route_path: str, route_modality: str | None) -> bool:
    """Return True if `(method, route_path)` matches a `light: True` DISCOVERY route."""
    if not route_modality:
        return False
    from muse.cli_impl.gateway import _compile_route_pattern

    meta = modality_discovery().get(route_modality)
    if not isinstance(meta, dict):
        return False
    m_upper = method.upper()
    for route in meta.get("routes") or ():
        if not isinstance(route, dict) or not route.get("light"):
            continue
        r_path = route.get("path")
        r_method = str(route.get("method") or "").upper()
        if r_method != m_upper or not isinstance(r_path, str):
            continue
        hit = (
            route_path == r_path
            if "{" not in r_path
            else _compile_route_pattern(r_path).match(route_path) is not None
        )
        if hit:
            return True
    return False


def _default_validate_step(step: StepInput) -> str | None:
    """Validate `(method, path, model)` against Muse's live routes & catalog."""
    from muse.cli_impl import gateway
    from muse.cli_impl.agent_routes import GATEWAY_PATHS
    from muse.core.catalog import CatalogError

    route_path = step.path
    normalized = route_path.rstrip("/") or "/"
    if normalized == "/v1/submit" or route_path.startswith("/v1/submit/"):
        raise SubmitError(
            400,
            "invalid_route",
            f"step {step.id!r}: recursive /v1/submit calls are not allowed",
        )
    if normalized == "/v1/admin" or route_path.startswith("/v1/admin/"):
        raise SubmitError(
            400,
            "invalid_route",
            f"step {step.id!r}: admin routes cannot be invoked via /v1/submit",
        )
    if normalized == "/v1/telemetry" or route_path.startswith("/v1/telemetry/"):
        raise SubmitError(
            400,
            "invalid_route",
            f"step {step.id!r}: telemetry routes cannot be invoked via /v1/submit",
        )
    if normalized in GATEWAY_PATHS or normalized == "/favicon.ico":
        raise SubmitError(
            400,
            "invalid_route",
            f"step {step.id!r}: gateway control route {route_path!r} cannot be invoked via /v1/submit",
        )

    route_modality, allowed_methods = gateway._match_modality_route(
        step.method, route_path,
    )
    if route_modality is None:
        if allowed_methods:
            allow = ", ".join(sorted(allowed_methods))
            raise SubmitError(
                405,
                "method_not_allowed",
                f"step {step.id!r}: Method {step.method} is not allowed on {route_path}; use {allow}.",
                headers={"Allow": allow},
            )
        raise SubmitError(
            404,
            "not_found",
            f"step {step.id!r}: {gateway._unknown_route_message(step.method, route_path)}",
        )

    model: Any = None
    if isinstance(step.body, dict) and "model" in step.body:
        model = step.body.get("model")
    if model is None and isinstance(step.query, dict) and "model" in step.query:
        model = step.query.get("model")

    if model is not None and not gateway._valid_model_id(model):
        raise SubmitError(
            400,
            "invalid_model",
            f"step {step.id!r}: `model` must be a non-empty string without control characters",
        )

    if model is None:
        if _is_light_route(step.method, route_path, route_modality):
            return None
        tag = model_optional_paths().get(route_path)
        if tag is None:
            raise SubmitError(
                400,
                "model_required",
                f"step {step.id!r}: request to {route_path!r} is missing a `model` field",
            )
        default_id = gateway._resolve_default_model(tag)
        if default_id is None:
            raise SubmitError(
                503,
                "no_default_model",
                f"step {step.id!r}: no enabled model of modality {tag!r} is available to serve {route_path!r}",
            )
        model = default_id

    try:
        catalog = gateway._read_catalog()
    except CatalogError as exc:
        raise SubmitError(
            503,
            "catalog_unavailable",
            f"model catalog is temporarily unavailable: {exc}",
        ) from exc

    catalog_entry = catalog.get(model) if isinstance(catalog, dict) else None
    if catalog_entry is None:
        raise SubmitError(
            404,
            "model_not_found",
            f"step {step.id!r}: model {model!r} is not in the catalog",
        )
    if isinstance(catalog_entry, dict) and not bool(catalog_entry.get("enabled", True)):
        raise SubmitError(
            409,
            "model_disabled",
            f"step {step.id!r}: model {model!r} is disabled; enable it before requesting it",
        )

    manifest: dict[str, Any] | None = None
    try:
        manifest = gateway.get_manifest(model)
    except KeyError:
        stored = catalog_entry.get("manifest") if isinstance(catalog_entry, dict) else None
        manifest = stored if isinstance(stored, dict) else {}
    except CatalogError as exc:
        raise SubmitError(
            503,
            "catalog_unavailable",
            f"model catalog is temporarily unavailable: {exc}",
        ) from exc

    model_modality = manifest.get("modality") if isinstance(manifest, dict) else None
    if not model_modality and isinstance(catalog_entry, dict):
        model_modality = catalog_entry.get("modality")
    if (
        route_modality
        and isinstance(model_modality, str)
        and model_modality
        and model_modality != route_modality
    ):
        raise SubmitError(
            400,
            "modality_mismatch",
            f"step {step.id!r}: "
            + gateway._modality_mismatch_message(
                model, model_modality, route_modality, step.method, route_path,
            ),
        )
    return str(model)


def _default_runtime_state(
    state: Any,
) -> tuple[set[str], dict[str, float], Callable[[str], ModelPlacement]]:
    """Read live loaded models, free pool headroom, and placement sizing from SupervisorState."""
    from muse.core import config, memory_probe

    if state is None:
        return set(), {}, lambda _m: ModelPlacement("cpu", None)

    director = getattr(state, "director", None)
    loaded_models: set[str] = set()
    loaded_meta: dict[str, tuple[str, float | None]] = {}
    pools: dict[str, Any] = {}
    if director is not None:
        dlock = getattr(director, "lock", None)
        ctx = dlock if hasattr(dlock, "__enter__") else contextlib.nullcontext()
        with ctx:
            for mid, ent in (getattr(director, "loaded", None) or {}).items():
                loaded_models.add(mid)
                pool = getattr(ent, "pool", None) or "cpu"
                mem = getattr(ent, "memory_gb", None)
                loaded_meta[mid] = (
                    str(pool),
                    float(mem) if isinstance(mem, (int, float)) else None,
                )
            if callable(getattr(director, "pool_snapshot", None)):
                for p in ("cuda", "cpu"):
                    try:
                        pools[p] = director.pool_snapshot(p)
                    except Exception:  # noqa: BLE001
                        pass

    probe = getattr(director, "memory_probe", None) if director is not None else None
    if probe is not None:
        gpu_free = memory_probe.optional_probe_gb(probe, "gpu_free_gb")
        cpu_free = memory_probe.optional_probe_gb(probe, "cpu_free_gb")
    else:
        gpu_free = memory_probe.gpu_free_gb()
        cpu_free = memory_probe.cpu_free_gb()

    free_gb_by_pool: dict[str, float] = {}
    for pool, dev, live_free in (("cuda", "gpu", gpu_free), ("cpu", "cpu", cpu_free)):
        snap = pools.get(pool)
        if snap is not None:
            headroom = float(getattr(snap, "headroom_gb", 0.0))
            remaining = getattr(snap, "remaining_gb", None)
            reserved = float(getattr(snap, "reserved_gb", 0.0))
        else:
            headroom = float(config.get(f"server.{dev}_headroom_gb"))
            remaining = config.get(f"server.{dev}_budget_gb")
            reserved = 0.0
        avail = memory_probe.available_capacity_gb(
            live_free_gb=live_free,
            budget_gb=remaining,
            headroom_gb=headroom,
        )
        if avail is not None:
            free_gb_by_pool[pool] = max(0.0, avail - reserved)

    has_cuda = "cuda" in free_gb_by_pool or gpu_free is not None
    default_pool = "cuda" if has_cuda else "cpu"
    sup_device = getattr(state, "device", "auto") or "auto"
    info_cache: dict[str, ModelPlacement] = {}
    catalog_holder: list[dict[str, Any] | None] = [None]

    def _model_info(model_id: str) -> ModelPlacement:
        if model_id in info_cache:
            return info_cache[model_id]
        if model_id in loaded_meta:
            placement = ModelPlacement(*loaded_meta[model_id])
            info_cache[model_id] = placement
            return placement
        try:
            from muse.cli_impl import gateway
            from muse.cli_impl.supervisor import backfill_manifest_memory
            from muse.core.placement import effective_device

            if catalog_holder[0] is None:
                try:
                    raw_cat = gateway._read_catalog()
                    catalog_holder[0] = raw_cat if isinstance(raw_cat, dict) else {}
                except Exception:  # noqa: BLE001
                    catalog_holder[0] = {}
            catalog = catalog_holder[0] or {}
            cat_entry = catalog.get(model_id)
            cat_entry = cat_entry if isinstance(cat_entry, dict) else {}
            try:
                manifest = gateway.get_manifest(model_id)
            except Exception:  # noqa: BLE001
                stored = cat_entry.get("manifest")
                manifest = stored if isinstance(stored, dict) else {}
            caps = manifest.get("capabilities")
            caps = caps if isinstance(caps, dict) else {}
            target_dev = effective_device(
                cat_entry.get("device_override"),
                caps.get("device"),
                sup_device,
            )
            pool = memory_probe.resolve_memory_pool(
                target_dev,
                gpu_free_gb=gpu_free,
                cuda_available=has_cuda,
            )
            mem_gb = caps.get("memory_gb")
            if not isinstance(mem_gb, (int, float)):
                try:
                    sized = backfill_manifest_memory(
                        manifest,
                        model_id,
                        supervisor_device=sup_device,
                        resolve_placement=False,
                        catalog=catalog,
                    )
                    mem_gb = (sized.get("capabilities") or {}).get("memory_gb")
                except Exception:  # noqa: BLE001
                    mem_gb = None
            placement = ModelPlacement(
                pool,
                float(mem_gb) if isinstance(mem_gb, (int, float)) and not isinstance(mem_gb, bool) else None,
            )
        except Exception:  # noqa: BLE001
            placement = ModelPlacement(default_pool, None)
        info_cache[model_id] = placement
        return placement

    return loaded_models, free_gb_by_pool, _model_info


def _parse_and_validate_steps(
    payload: Any,
    *,
    max_steps: int,
) -> list[StepInput]:
    """Validate batch JSON structure, step IDs, files refs, and DAG acyclicity."""
    if not isinstance(payload, dict):
        raise SubmitError(
            400, "invalid_request", "request body must be a JSON object",
        )
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise SubmitError(
            400,
            "invalid_request",
            "`steps` must be a non-empty list of step objects",
        )
    if len(raw_steps) > max_steps:
        raise SubmitError(
            400,
            "too_many_steps",
            f"batch contains {len(raw_steps)} steps; maximum is {max_steps}",
        )

    parsed: list[StepInput] = []
    seen_ids: set[str] = set()

    for idx, raw in enumerate(raw_steps, start=1):
        if not isinstance(raw, dict):
            raise SubmitError(
                400, "invalid_request", f"steps[{idx - 1}] must be an object",
            )
        raw_id = raw.get("id")
        if raw_id is None:
            step_id = f"step-{idx}"
        elif isinstance(raw_id, str) and _STEP_ID_RE.match(raw_id):
            step_id = raw_id
        else:
            raise SubmitError(
                400,
                "invalid_step_id",
                f"steps[{idx - 1}].id {raw_id!r} must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}",
            )
        if step_id in seen_ids:
            raise SubmitError(
                400,
                "duplicate_step_id",
                f"duplicate step id {step_id!r} in batch",
            )
        seen_ids.add(step_id)

        raw_method = raw.get("method", "POST")
        if not isinstance(raw_method, str) or not raw_method.strip():
            raise SubmitError(
                400, "invalid_method", f"step {step_id!r}: `method` must be a string",
            )
        method = raw_method.strip().upper()
        if method not in _ALLOWED_METHODS:
            raise SubmitError(
                400,
                "invalid_method",
                f"step {step_id!r}: unsupported HTTP method {method!r}",
            )

        raw_path = raw.get("path")
        if (
            not isinstance(raw_path, str)
            or not raw_path.startswith("/")
            or raw_path.startswith("//")
            or "?" in raw_path
            or "#" in raw_path
            or any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in raw_path)
            or "/../" in raw_path
            or raw_path.endswith("/..")
        ):
            raise SubmitError(
                400,
                "invalid_path",
                f"step {step_id!r}: `path` must be a clean absolute path starting with '/' (put query params in `query`)",
            )

        raw_body = raw.get("body")
        if raw_body is not None and not isinstance(raw_body, dict):
            raise SubmitError(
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
            raise SubmitError(
                400,
                "invalid_request",
                f"step {step_id!r}: `query` must be a JSON object when provided",
            )

        raw_priority = raw.get("priority", 0)
        if isinstance(raw_priority, bool) or not isinstance(raw_priority, int):
            raise SubmitError(
                400,
                "invalid_request",
                f"step {step_id!r}: `priority` must be an integer",
            )

        raw_deps = raw.get("depends_on")
        deps: list[str] = []
        if raw_deps is not None:
            if not isinstance(raw_deps, list):
                raise SubmitError(
                    400,
                    "invalid_dependency",
                    f"step {step_id!r}: `depends_on` must be a list of step ids",
                )
            for dep in raw_deps:
                if not isinstance(dep, str) or not dep:
                    raise SubmitError(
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
                raise SubmitError(
                    400,
                    "invalid_files",
                    f"step {step_id!r}: `files` must be an object mapping field names to file specs",
                )
            for field_name, spec in raw_files.items():
                if not isinstance(field_name, str) or not field_name.strip():
                    raise SubmitError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: file field name must be a non-empty string",
                    )
                if not isinstance(spec, dict):
                    raise SubmitError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: files[{field_name!r}] must be an object with `from_step`",
                    )
                from_step = spec.get("from_step")
                if not isinstance(from_step, str) or not from_step:
                    raise SubmitError(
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
                    raise SubmitError(
                        400,
                        "invalid_files",
                        f"step {step_id!r}: files[{field_name!r}].filename is invalid",
                    )
                content_type = spec.get("content_type")
                if content_type is not None and (
                    not isinstance(content_type, str) or not content_type.strip()
                ):
                    raise SubmitError(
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
                raise SubmitError(
                    400,
                    "invalid_dependency",
                    f"step {s.id!r} cannot depend on itself",
                )
            if dep not in seen_ids:
                raise SubmitError(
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
        raise SubmitError(
            400,
            "invalid_dependency",
            f"dependency cycle detected involving steps: {', '.join(cycle_nodes)}",
        )

    return parsed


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


@dataclass(frozen=True)
class _Candidate:
    step: StepRecord
    pool: str | None
    memory_gb: float | None


class SubmitScheduler:
    """Cross-agent greedy locality scheduler for `/v1/submit` batches & DAGs."""

    def __init__(
        self,
        *,
        dispatch_fn: Callable[[DispatchRequest], Awaitable[Any]] | None = None,
        app: Any = None,
        state: Any = None,
        runtime_state_fn: Callable[[], tuple[set[str], dict[str, float], Callable[[str], Any]]] | None = None,
        validate_step: Callable[[StepInput], str | None] | None = None,
        max_steps: int = MAX_STEPS_PER_BATCH,
        max_batches: int = DEFAULT_MAX_BATCHES,
        retention_seconds: float = DEFAULT_RETENTION_SECONDS,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        max_parallel_steps: int = DEFAULT_MAX_PARALLEL_STEPS,
        max_parallel_per_model: int = DEFAULT_MAX_PARALLEL_PER_MODEL,
        starvation_seconds: float = DEFAULT_STARVATION_SECONDS,
        dispatch_timeout: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if dispatch_fn is None and app is not None:
            dispatch_fn = make_asgi_dispatcher(app, timeout=dispatch_timeout)
        self._dispatch_fn = dispatch_fn
        self._state = state
        self._runtime_state_fn = (
            runtime_state_fn
            if runtime_state_fn is not None
            else (lambda: _default_runtime_state(self._state))
        )
        self._validate_step = (
            validate_step if validate_step is not None else _default_validate_step
        )
        self.max_steps = max_steps
        self.max_batches = max_batches
        self.retention_seconds = retention_seconds
        self.max_artifact_bytes = max_artifact_bytes
        self.max_parallel_steps = max(1, int(max_parallel_steps))
        self.max_parallel_per_model = max(1, int(max_parallel_per_model))
        self.starvation_seconds = float(starvation_seconds)
        self._clock = clock

        self._batches: dict[str, BatchRecord] = {}
        self._running_steps: dict[tuple[str, str], StepRecord] = {}
        self._step_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._total_artifact_bytes: int = 0
        self._seq: int = 0
        self._batch_seq: int = 0

        self._wakeup: asyncio.Event | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._closed: bool = False

    def set_dispatcher(
        self, dispatch_fn: Callable[[DispatchRequest], Awaitable[Any]],
    ) -> None:
        """Bind or replace the step dispatcher (e.g. after FastAPI app creation)."""
        self._dispatch_fn = dispatch_fn

    def start(self) -> None:
        """Start the background scheduler loop on the current event loop (idempotent)."""
        if self._closed:
            return
        if self._wakeup is None:
            self._wakeup = asyncio.Event()
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(
                self._run_loop(), name="muse-submit-scheduler",
            )

    def notify(self) -> None:
        """Wake the scheduler loop (zero busy-polling)."""
        if self._wakeup is not None:
            self._wakeup.set()

    def summary(self) -> dict[str, int]:
        """Compact live counts for `/status`."""
        active_batches = 0
        queued_steps = 0
        running_steps = 0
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
        auth_header: str | None = None,
        principal: Any = None,
    ) -> BatchRecord:
        """Atomically validate and enqueue a batch/DAG of steps."""
        if self._closed:
            raise SubmitError(
                503,
                "server_shutting_down",
                "submit scheduler is shutting down",
            )
        if self._dispatch_fn is None:
            raise SubmitError(
                503,
                "scheduler_uninitialized",
                "submit scheduler has no dispatcher configured",
            )

        self._reap_batches()
        if len(self._batches) >= self.max_batches:
            self._evict_oldest_terminal_batches(
                target=self.max_batches - 1,
            )
        if len(self._batches) >= self.max_batches:
            raise SubmitError(
                503,
                "too_many_batches",
                f"maximum of {self.max_batches} active batches reached; wait or cancel existing batches",
            )

        step_inputs = _parse_and_validate_steps(payload, max_steps=self.max_steps)

        # Upfront atomic validation of every step's route, model, AND caller
        # scope BEFORE accepting (prevents privilege escalation via /v1/submit).
        if principal is not None:
            from muse.core.auth import classify_endpoint

            for s_in in step_inputs:
                ep = classify_endpoint(s_in.method, s_in.path)
                if not principal.allows(ep):
                    raise SubmitError(
                        403,
                        "insufficient_scope",
                        f"step {s_in.id!r}: token {principal.name!r} does not grant "
                        f"access to {s_in.method} {s_in.path}",
                    )

        resolved_models: list[str | None] = []
        for s_in in step_inputs:
            resolved_models.append(self._validate_step(s_in))

        now_mono = self._clock()
        now_iso = _iso_now()
        batch_id = f"sub_{uuid.uuid4().hex[:12]}"
        steps: list[StepRecord] = []
        for s_in, model_id in zip(step_inputs, resolved_models):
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
                    model=model_id,
                    seq=self._seq,
                    created_mono=now_mono,
                    ready_at=now_mono if not s_in.depends_on else None,
                )
            )

        self._batch_seq += 1
        batch = BatchRecord(
            batch_id=batch_id,
            steps=steps,
            created_at=now_iso,
            created_mono=now_mono,
            created_seq=self._batch_seq,
            owner_id=getattr(principal, "id", None) if principal is not None else None,
            owner_name=getattr(principal, "name", None) if principal is not None else None,
            _auth_header=auth_header,
        )
        self._batches[batch_id] = batch
        self.start()
        self.notify()
        return batch

    @staticmethod
    def _principal_can_access(batch: BatchRecord, principal: Any) -> bool:
        if principal is None or batch.owner_id is None:
            return True
        if callable(getattr(principal, "is_universal", None)) and principal.is_universal():
            return True
        return batch.owner_id == getattr(principal, "id", None)

    def list_batches(self, *, principal: Any = None) -> dict[str, Any]:
        """List batches newest-first along with aggregate queue/running counts."""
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
        queued_steps = sum(
            1 for b in visible for s in b.steps if s.state == "queued"
        )
        running_steps = sum(
            1 for b in visible for s in b.steps if s.state == "running"
        )
        return {
            "object": "list",
            "data": [b.to_dict(include_results=False) for b in ordered],
            "queued_steps": queued_steps,
            "running_steps": running_steps,
        }

    def get_batch(self, batch_id: str, *, principal: Any = None) -> BatchRecord:
        batch = self._batches.get(batch_id)
        if batch is None or not self._principal_can_access(batch, principal):
            raise SubmitError(
                404, "batch_not_found", f"batch {batch_id!r} not found",
            )
        return batch

    def get_step_output(
        self, batch_id: str, step_id: str, *, principal: Any = None,
    ) -> tuple[bytes, str]:
        batch = self.get_batch(batch_id, principal=principal)
        step = batch.steps_by_id.get(step_id)
        if step is None:
            raise SubmitError(
                404,
                "step_not_found",
                f"step {step_id!r} not found in batch {batch_id!r}",
            )
        if step.state != "done":
            raise SubmitError(
                409,
                "step_not_ready",
                f"step {step_id!r} is in state {step.state!r}; output is only available when 'done'",
            )
        if step.output_evicted or step.output_data is None:
            raise SubmitError(
                410,
                "output_evicted",
                f"output for step {step_id!r} in batch {batch_id!r} was evicted due to artifact memory limits",
            )
        return step.output_data, step.content_type or "application/octet-stream"

    def cancel_batch(self, batch_id: str, *, principal: Any = None) -> BatchRecord:
        """Cancel all queued steps in `batch_id`. Running/terminal steps stay untouched."""
        batch = self.get_batch(batch_id, principal=principal)
        now = self._clock()
        changed = False
        for step in batch.steps:
            if step.state == "queued":
                step.state = "cancelled"
                step.error = "cancelled"
                step.finished_mono = now
                changed = True
        if changed:
            self._finalize_batch_if_terminal(batch, now)
            self._enforce_artifact_cap()
            self.notify()
        return batch

    async def shutdown(self) -> None:
        """Cancel queued steps and cleanly stop the background scheduler loop."""
        self._closed = True
        now = self._clock()
        for batch in self._batches.values():
            for step in batch.steps:
                if step.state == "queued":
                    step.state = "cancelled"
                    step.error = "server shutting down"
                    step.finished_mono = now
            self._finalize_batch_if_terminal(batch, now)

        self.notify()
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
        self._loop_task = None

        running_tasks = list(self._step_tasks.values())
        for task in running_tasks:
            if not task.done():
                task.cancel()
        if running_tasks:
            await asyncio.gather(*running_tasks, return_exceptions=True)
        self._step_tasks.clear()
        self._running_steps.clear()

    # ------------------------------------------------------------------
    # Internal scheduling loop & locality policy
    # ------------------------------------------------------------------

    async def _run_loop(self) -> None:
        assert self._wakeup is not None
        try:
            while not self._closed:
                self._wakeup.clear()
                self._schedule_once()
                if self._closed:
                    break
                await self._wakeup.wait()
        except asyncio.CancelledError:
            return

    def _refresh_batch_dag(self, batch: BatchRecord, now: float) -> None:
        """Cascade upstream failures/cancellations to `skipped` and stamp `ready_at`."""
        changed = True
        while changed:
            changed = False
            for step in batch.steps:
                if step.state != "queued":
                    continue
                failed_dep = None
                for dep_id in step.depends_on:
                    dep_state = batch.steps_by_id[dep_id].state
                    if dep_state in ("failed", "skipped", "cancelled"):
                        failed_dep = (dep_id, dep_state)
                        break
                if failed_dep is not None:
                    dep_id, dep_state = failed_dep
                    step.state = "skipped"
                    step.error = f"skipped because dependency {dep_id!r} {dep_state}"
                    step.finished_mono = now
                    changed = True
                elif step.ready_at is None and batch.deps_satisfied(step):
                    step.ready_at = now
        self._finalize_batch_if_terminal(batch, now)

    def _finalize_batch_if_terminal(self, batch: BatchRecord, now: float) -> None:
        if batch.is_terminal and batch.finished_mono is None:
            batch.finished_mono = now
            batch.finished_at = _iso_now()

    def _get_runtime_snapshot(
        self,
    ) -> tuple[set[str], dict[str, float], Callable[[str], Any]]:
        try:
            loaded, free_by_pool, model_info_fn = self._runtime_state_fn()
            return set(loaded), dict(free_by_pool), model_info_fn
        except Exception as exc:  # noqa: BLE001
            logger.warning("submit scheduler runtime_state_fn failed: %s", exc)
            return set(), {}, lambda _m: ModelPlacement("cpu", None)

    def _schedule_once(self) -> int:
        now = self._clock()
        for batch in self._batches.values():
            if not batch.is_terminal:
                self._refresh_batch_dag(batch, now)

        if len(self._running_steps) >= self.max_parallel_steps:
            return 0

        ready: list[StepRecord] = []
        for batch in self._batches.values():
            if batch.is_terminal:
                continue
            for step in batch.steps:
                if step.state == "queued" and batch.deps_satisfied(step):
                    if step.ready_at is None:
                        step.ready_at = now
                    ready.append(step)

        if not ready:
            return 0

        loaded_models, free_gb_by_pool, model_info_fn = self._get_runtime_snapshot()
        effective_free: dict[str, float] = dict(free_gb_by_pool)
        default_pool = "cuda" if "cuda" in effective_free else "cpu"

        # Subtract memory reserved by in-flight Tier-1 cold steps not yet reflected in loaded_models.
        for rstep in self._running_steps.values():
            if (
                rstep.dispatched_tier == 1
                and rstep.dispatched_pool is not None
                and rstep.reserved_gb > 0.0
                and (rstep.model is None or rstep.model not in loaded_models)
                and rstep.dispatched_pool in effective_free
            ):
                effective_free[rstep.dispatched_pool] = max(
                    0.0, effective_free[rstep.dispatched_pool] - rstep.reserved_gb,
                )

        info_cache: dict[str, ModelPlacement] = {}

        def _placement(model_id: str) -> ModelPlacement:
            if model_id not in info_cache:
                try:
                    raw = model_info_fn(model_id)
                except Exception:  # noqa: BLE001
                    raw = None
                info_cache[model_id] = _normalize_model_info(raw, default_pool)
            return info_cache[model_id]

        dispatched = 0
        while len(self._running_steps) < self.max_parallel_steps and ready:
            choice = self._pick_next_step(
                ready=ready,
                now=now,
                loaded_models=loaded_models,
                effective_free=effective_free,
                placement_fn=_placement,
            )
            if choice is None:
                break
            step, tier, pool, mem_gb = choice
            ready.remove(step)
            self._launch_step(
                step, tier=tier, pool=pool, mem_gb=mem_gb, now=now,
            )
            if (
                tier == 1
                and pool is not None
                and mem_gb is not None
                and mem_gb > 0.0
                and pool in effective_free
            ):
                effective_free[pool] = max(0.0, effective_free[pool] - mem_gb)
            dispatched += 1

        return dispatched

    def _pick_next_step(
        self,
        *,
        ready: list[StepRecord],
        now: float,
        loaded_models: set[str],
        effective_free: dict[str, float],
        placement_fn: Callable[[str], ModelPlacement],
    ) -> tuple[StepRecord, int, str | None, float | None] | None:
        running_by_model: dict[str, int] = {}
        running_pools: set[str] = set()
        cold_running_models: set[str] = set()
        for rstep in self._running_steps.values():
            if rstep.model is not None:
                running_by_model[rstep.model] = running_by_model.get(rstep.model, 0) + 1
                if rstep.dispatched_tier in (1, 2) and rstep.model not in loaded_models:
                    cold_running_models.add(rstep.model)
            if rstep.dispatched_pool is not None:
                running_pools.add(rstep.dispatched_pool)

        tier0: list[_Candidate] = []
        tier1: list[_Candidate] = []
        tier2: list[_Candidate] = []

        for step in ready:
            if step.model is None:
                tier0.append(_Candidate(step, None, 0.0))
                continue
            if running_by_model.get(step.model, 0) >= self.max_parallel_per_model:
                continue
            if step.model in cold_running_models:
                continue

            placement = placement_fn(step.model)
            pool = placement.pool
            mem_gb = placement.memory_gb

            if step.model in loaded_models:
                tier0.append(_Candidate(step, pool, mem_gb))
            elif (
                mem_gb is not None
                and pool in effective_free
                and mem_gb <= effective_free[pool]
            ):
                tier1.append(_Candidate(step, pool, mem_gb))
            else:
                tier2.append(_Candidate(step, pool, mem_gb))

        # Anti-starvation: identify pools with a starved Tier-2 step so fresh
        # non-starved Tier-0/Tier-1 arrivals cannot starve an old Tier-2 step.
        starved_t2_oldest_by_pool: dict[str, float] = {}
        for cand in tier2:
            if cand.pool is None:
                continue
            ready_at = cand.step.ready_at if cand.step.ready_at is not None else cand.step.created_mono
            if (now - ready_at) >= self.starvation_seconds:
                prev = starved_t2_oldest_by_pool.get(cand.pool)
                if prev is None or ready_at < prev:
                    starved_t2_oldest_by_pool[cand.pool] = ready_at

        def _not_preempted_by_starvation(cand: _Candidate) -> bool:
            if cand.pool is None or cand.pool not in starved_t2_oldest_by_pool:
                return True
            ready_at = cand.step.ready_at if cand.step.ready_at is not None else cand.step.created_mono
            if (now - ready_at) >= self.starvation_seconds and ready_at <= starved_t2_oldest_by_pool[cand.pool]:
                return True
            return False

        # Tier 0: Resident (zero eviction) + light model-free routes.
        t0_eligible = [c for c in tier0 if _not_preempted_by_starvation(c)]
        if t0_eligible:
            best = min(
                t0_eligible,
                key=lambda c: (
                    -c.step.priority,
                    c.step.ready_at if c.step.ready_at is not None else c.step.created_mono,
                    c.step.seq,
                ),
            )
            return best.step, 0, best.pool, best.memory_gb

        # Tier 1: Zero-eviction co-resident fit in free pool memory.
        t1_eligible = [c for c in tier1 if _not_preempted_by_starvation(c)]
        if t1_eligible:
            best = min(
                t1_eligible,
                key=lambda c: (
                    -c.step.priority,
                    c.step.ready_at if c.step.ready_at is not None else c.step.created_mono,
                    c.step.seq,
                ),
            )
            return best.step, 1, best.pool, best.memory_gb

        # Tier 2: Requires eviction — locality grouping + aging + anti-thrash guard.
        # Do not launch a Tier-2 eviction step on a pool that already has active work.
        t2_by_model: dict[str, list[_Candidate]] = {}
        for cand in tier2:
            if cand.pool is not None and cand.pool in running_pools:
                continue
            assert cand.step.model is not None
            t2_by_model.setdefault(cand.step.model, []).append(cand)

        if not t2_by_model:
            return None

        best_group_key: tuple | None = None
        best_group: list[_Candidate] | None = None
        for model_id, group in t2_by_model.items():
            count = len(group)
            max_prio = max(c.step.priority for c in group)
            oldest_ready = min(
                c.step.ready_at if c.step.ready_at is not None else c.step.created_mono
                for c in group
            )
            oldest_age = max(0.0, now - oldest_ready)
            starved = oldest_age >= self.starvation_seconds
            score = count * 10.0 + max_prio * 5.0 + oldest_age * 0.5
            key = (
                (0, oldest_ready, -score, model_id)
                if starved
                else (1, -score, oldest_ready, model_id)
            )
            if best_group_key is None or key < best_group_key:
                best_group_key = key
                best_group = group

        assert best_group is not None
        best = min(
            best_group,
            key=lambda c: (
                -c.step.priority,
                c.step.ready_at if c.step.ready_at is not None else c.step.created_mono,
                c.step.seq,
            ),
        )
        return best.step, 2, best.pool, best.memory_gb

    def _launch_step(
        self,
        step: StepRecord,
        *,
        tier: int,
        pool: str | None,
        mem_gb: float | None,
        now: float,
    ) -> None:
        step.state = "running"
        step.started_mono = now
        step.dispatched_tier = tier
        step.dispatched_pool = pool
        step.reserved_gb = float(mem_gb) if (tier == 1 and mem_gb is not None and mem_gb > 0.0) else 0.0
        key = (step.batch_id, step.id)
        self._running_steps[key] = step
        task = asyncio.create_task(
            self._execute_step(step),
            name=f"muse-submit-{step.batch_id}-{step.id}",
        )
        self._step_tasks[key] = task

    async def _execute_step(self, step: StepRecord) -> None:
        key = (step.batch_id, step.id)
        batch = self._batches.get(step.batch_id)
        try:
            if batch is None or self._dispatch_fn is None:
                step.state = "failed"
                step.error = "batch or dispatcher unavailable"
                return

            files_payload: dict[str, tuple[str, bytes, str]] | None = None
            if step.files:
                files_payload = {}
                for field_name, spec in step.files.items():
                    upstream = batch.steps_by_id.get(spec.from_step)
                    if (
                        upstream is None
                        or upstream.state != "done"
                        or upstream.output_evicted
                        or upstream.output_data is None
                    ):
                        step.state = "failed"
                        step.error = (
                            f"upstream step {spec.from_step!r} output is unavailable"
                        )
                        return
                    ct = (
                        spec.content_type
                        or _base_media_type(upstream.content_type)
                        or "application/octet-stream"
                    )
                    filename = spec.filename or _default_filename(spec.from_step, ct)
                    files_payload[field_name] = (filename, upstream.output_data, ct)

            headers = (
                {"authorization": batch._auth_header}
                if batch._auth_header
                else None
            )
            req = DispatchRequest(
                method=step.method,
                path=step.path,
                query=dict(step.query),
                body=dict(step.body) if step.body is not None else None,
                files=files_payload,
                headers=headers,
                model=step.model,
                batch_id=step.batch_id,
                step_id=step.id,
            )
            raw_res = await self._dispatch_fn(req)
            res = _normalize_dispatch_result(raw_res)

            step.status_code = res.status_code
            step.content_type = res.content_type or None

            if 200 <= res.status_code < 300:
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
                    except Exception:  # noqa: BLE001
                        step.inline_result = None
            else:
                step.state = "failed"
                step.error = _extract_http_error(
                    res.status_code, res.body, res.content_type,
                )
        except asyncio.CancelledError:
            step.state = "cancelled"
            step.error = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "submit step %s/%s failed unexpectedly: %s",
                step.batch_id, step.id, exc, exc_info=True,
            )
            step.state = "failed"
            step.error = str(exc) or type(exc).__name__
        finally:
            now = self._clock()
            if step.finished_mono is None:
                step.finished_mono = now
            self._running_steps.pop(key, None)
            self._step_tasks.pop(key, None)
            if batch is not None:
                self._refresh_batch_dag(batch, now)
                self._finalize_batch_if_terminal(batch, now)
            self._enforce_artifact_cap()
            self.notify()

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


def build_submit_router(scheduler: SubmitScheduler) -> APIRouter:
    """Build the FastAPI router exposing `/v1/submit` endpoints."""
    router = APIRouter()

    def _principal(request: Request) -> Any:
        return getattr(request.state, "auth_principal", None)

    @router.post("/v1/submit")
    async def submit_batch(request: Request) -> JSONResponse:
        try:
            raw = await request.body()
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return error_response(
                400, "invalid_request", "request body must be valid JSON",
            )
        try:
            batch = await scheduler.submit(
                payload,
                auth_header=request.headers.get("authorization"),
                principal=_principal(request),
            )
        except SubmitError as exc:
            return exc.to_response()
        return JSONResponse(status_code=202, content=batch.to_dict())

    @router.get("/v1/submit")
    async def list_submissions(request: Request) -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content=scheduler.list_batches(principal=_principal(request)),
        )

    @router.get("/v1/submit/{batch_id}")
    async def get_submission(batch_id: str, request: Request) -> JSONResponse:
        try:
            batch = scheduler.get_batch(batch_id, principal=_principal(request))
        except SubmitError as exc:
            return exc.to_response()
        return JSONResponse(status_code=200, content=batch.to_dict())

    @router.get("/v1/submit/{batch_id}/steps/{step_id}/output")
    async def get_step_output(
        batch_id: str, step_id: str, request: Request,
    ) -> Response:
        try:
            data, content_type = scheduler.get_step_output(
                batch_id, step_id, principal=_principal(request),
            )
        except SubmitError as exc:
            return exc.to_response()
        return Response(content=data, status_code=200, media_type=content_type)

    @router.delete("/v1/submit/{batch_id}")
    async def cancel_submission(batch_id: str, request: Request) -> JSONResponse:
        try:
            batch = scheduler.cancel_batch(batch_id, principal=_principal(request))
        except SubmitError as exc:
            return exc.to_response()
        return JSONResponse(status_code=200, content=batch.to_dict())

    return router
