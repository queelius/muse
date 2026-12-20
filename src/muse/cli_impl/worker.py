"""`muse _worker` implementation: runs ONE worker (optionally hosting
multiple models from the same venv) and starts uvicorn.

Invoked by the supervisor (`muse serve`) via subprocess:
    <venv>/bin/python -m muse.cli _worker --port 9001 --model kokoro-82m

Can also be run standalone for debugging. Not advertised in top-level help.
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
import signal
import threading
from contextlib import ExitStack
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from muse.cli_impl.serve_util import run_uvicorn
from muse.cli_impl.worker_identity import ACCESS_HEADER, GENERATION_HEADER, access_token, generation_id
from muse.core.catalog import (
    _model_resource_lease,
    get_manifest,
    is_pulled,
    known_models,
    load_backend,
)
from muse.core.discovery import discover_modalities, light_hooks, modality_dirs
from muse.core.light import RegistryLightCatalog
from muse.core.registry import ModalityRegistry
from muse.core.server import _reclaim_cuda_memory, create_app, scope_route_path

log = logging.getLogger(__name__)

_SUPERVISOR_PID_ENV = "MUSE_SUPERVISOR_PID"

_WORKER_NONCE_ENV = "MUSE_WORKER_NONCE"
_WORKER_NONCE_HEADER = "X-Muse-Worker-Nonce"


def _watch_parent(
    *, expected_parent_pid: int, poll_interval: float = 1.0,
    stop_event: threading.Event | None = None,
) -> None:
    """Terminate this worker if it is reparented away from its supervisor."""
    stopper = stop_event or threading.Event()
    while not stopper.is_set():
        if os.getppid() != expected_parent_pid:
            log.warning(
                "supervisor pid %d disappeared; terminating orphan worker",
                expected_parent_pid,
            )
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except OSError:
                pass
            return
        stopper.wait(poll_interval)


def _start_parent_watchdog(expected_parent_pid: int) -> None:
    """Start the supervisor parent-death guard for a managed worker."""
    threading.Thread(
        target=_watch_parent,
        kwargs={"expected_parent_pid": expected_parent_pid},
        daemon=True,
        name="muse-parent-watchdog",
    ).start()


def run_worker(*, host: str, port: int, models: list[str], device: str) -> int:
    """Load the specified models into a registry and run uvicorn.

    `models` is the exact set of model-ids to load into this process.
    The supervisor decides which models share a worker; the worker just
    loads what it's told.

    Fail-fast contract: if any assigned model fails to load for any
    reason (unknown id, not pulled, backend import error), the worker
    returns exit code 2 BEFORE starting uvicorn. A partial worker
    masquerading as healthy is worse than a crashed one: the
    supervisor's restart-then-mark-dead machinery only engages when
    the worker process actually exits, and /health only reports
    'degraded' when the supervisor sees a worker unreachable or dead.

    `models == []` is a valid test configuration (empty-registry
    router mounting smoke test); it does not trigger the fail-fast.
    """
    model_leases: dict[str, ExitStack] = {}
    try:
        # Sorted acquisition prevents two multi-model workers from deadlocking
        # if a future placement strategy gives them overlapping assignments.
        for model_id in sorted(set(models)):
            stack = ExitStack()
            stack.enter_context(_model_resource_lease(model_id, wait=True))
            model_leases[model_id] = stack
        return _run_worker_with_leases(
            host=host,
            port=port,
            models=models,
            device=device,
            model_leases=model_leases,
        )
    finally:
        for stack in list(model_leases.values()):
            try:
                stack.close()
            except Exception:  # noqa: BLE001
                log.debug("error closing model resource lease", exc_info=True)
        model_leases.clear()


def _run_worker_with_leases(
    *,
    host: str,
    port: int,
    models: list[str],
    device: str,
    model_leases: dict[str, ExitStack] | None = None,
) -> int:
    """Load and serve after acquiring every assigned model resource lease."""
    raw_supervisor_pid = os.environ.get(_SUPERVISOR_PID_ENV)
    if raw_supervisor_pid:
        try:
            supervisor_pid = int(raw_supervisor_pid)
        except ValueError:
            log.warning("ignoring invalid %s=%r", _SUPERVISOR_PID_ENV, raw_supervisor_pid)
        else:
            if supervisor_pid > 0:
                _start_parent_watchdog(supervisor_pid)

    registry = ModalityRegistry()

    # Install an early SIGTERM handler BEFORE loading models so a worker
    # terminated during startup (e.g. slow cold load or readiness mismatch)
    # still closes subprocess-owning backends (such as LlamaServerModel)
    # instead of exiting abruptly without running `finally:` / `atexit`.
    # Once `run_uvicorn` starts, uvicorn installs its own graceful shutdown
    # handler which returns into the `finally: _close_registry_backends` block.
    prev_sigterm = None
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _startup_sigterm(_signum, _frame):
            raise SystemExit(143)
        prev_sigterm = signal.signal(signal.SIGTERM, _startup_sigterm)

    try:
        try:
            app = _build_worker_app(registry, models, device, model_leases)
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if app is None:
            return 2
        # Suppress routine 200 GET /health polls from uvicorn.access so real
        # startup, inference, and error lines remain in the worker LogHub buffer.
        access_logger = logging.getLogger("uvicorn.access")

        class _SkipHealthyPoll(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                args = record.args
                if isinstance(args, tuple) and len(args) >= 5:
                    if str(args[1]) == "GET" and str(args[2]) == "/health" and str(args[4]) == "200":
                        return False
                return True

        access_logger.addFilter(_SkipHealthyPoll())
        run_uvicorn(app, host=host, port=port)
        return 0
    finally:
        # Cover partial registration, router setup and serving with the
        # same teardown, while run_worker still holds all resource leases.
        _close_registry_backends(registry)


def _build_worker_app(
    registry: ModalityRegistry, models: list[str], device: str,
    model_leases: dict[str, ExitStack] | None,
) -> FastAPI | None:
    """Keep temporary startup references out of the long-lived serving frame."""
    routers: dict = {}
    failures: list[str] = []
    catalog = known_models()
    to_load = [m for m in models if m in catalog]
    unknown = [m for m in models if m not in catalog]
    if unknown:
        log.warning("ignoring unknown models: %s", unknown)
        failures.extend(unknown)

    for model_id in to_load:
        if not is_pulled(model_id):
            log.error("model %s not pulled; worker cannot host it", model_id)
            failures.append(model_id)
            continue
        entry = catalog[model_id]
        log.info("loading %s (%s)", model_id, entry.modality)
        try:
            backend = load_backend(model_id, device=device)
        except Exception as e:
            log.error("failed to load %s: %s", model_id, e)
            failures.append(model_id)
            continue
        _register_backend(registry, entry.modality, model_id, backend)

    if failures:
        log.error(
            "worker exiting (exit 2): %d/%d assigned models failed to load: %s",
            len(failures), len(models), failures,
        )
        return None

    # Always mount every discovered modality router so empty-registry
    # requests get the OpenAI envelope rather than FastAPI's default
    # {"detail": "Not Found"}. Adding a new modality requires zero
    # changes here: drop a subpackage under src/muse/modalities/ that
    # exports MODALITY + build_router, and discovery picks it up.
    for tag, build_router in discover_modalities(modality_dirs()).items():
        log.info("mounting modality router for %s", tag)
        routers[tag] = build_router(registry)
    # Model-free routes (muse.core.light) a package exports beside its
    # router; the gateway serves the same routes from disk ahead of its
    # proxy, so a standalone worker and the gateway answer them alike.
    light = RegistryLightCatalog(registry)
    for tag, hooks in light_hooks().items():
        if hooks.build_light_router is not None:
            routers[f"{tag}:light"] = hooks.build_light_router(light)

    app = create_app(registry=registry, routers=routers)
    worker_nonce = os.environ.get(_WORKER_NONCE_ENV)
    if worker_nonce:
        public_generation = generation_id(worker_nonce)
        expected_access = access_token(worker_nonce).encode()
        active_leases = model_leases if model_leases is not None else {}
        lifecycle_lock = threading.Lock()
        # One terminal result per model and worker generation. Later unloads
        # supersede even load requests that arrive late after a network timeout.
        completed: dict[str, tuple[int, tuple[int, dict]]] = {}

        def apply_operation(seq, target, callback, *args):
            if type(seq) is not int or seq <= 0:
                return 400, {"error": "positive operation sequence required"}
            with lifecycle_lock:
                previous = completed.get(target)
                if previous and seq < previous[0]:
                    return 409, {"error": "superseded operation"}
                if previous and seq == previous[0]:
                    return previous[1]
                result = callback(target, *args)
                completed[target] = seq, result
                return result

        def _check_nonce(request: Request) -> JSONResponse | None:
            provided = request.headers.get(_WORKER_NONCE_HEADER, "")
            if not hmac.compare_digest(provided.encode(), worker_nonce.encode()):
                return JSONResponse(status_code=403, content={"error": "forbidden"})
            return None

        def _load_one_inplace(target_model_id: str, target_device: str | None) -> tuple[int, dict]:
            if registry.find(target_model_id) is not None:
                return 200, {
                    "status": "already_loaded",
                    "model_id": target_model_id,
                    "models": [i.model_id for i in registry.list_all()],
                }
            fresh_catalog = known_models()
            if target_model_id not in fresh_catalog:
                return 404, {"error": f"unknown model {target_model_id!r}"}
            if not is_pulled(target_model_id):
                return 409, {"error": f"model {target_model_id!r} is not pulled"}
            entry = fresh_catalog[target_model_id]
            lease_stack: ExitStack | None = None
            if target_model_id not in active_leases:
                lease_stack = ExitStack()
                lease_stack.enter_context(_model_resource_lease(target_model_id, wait=True))
            try:
                log.info("in-place loading %s (%s)", target_model_id, entry.modality)
                backend = load_backend(target_model_id, device=target_device or device)
                _register_backend(registry, entry.modality, target_model_id, backend)
            except Exception as exc:  # noqa: BLE001
                log.warning("in-place load of %s failed: %s", target_model_id, exc)
                if lease_stack is not None:
                    lease_stack.close()
                return 500, {"error": str(exc)}
            if lease_stack is not None:
                active_leases[target_model_id] = lease_stack
            return 200, {
                "status": "loaded",
                "model_id": target_model_id,
                "models": [i.model_id for i in registry.list_all()],
            }

        def _unload_one_inplace(target_model_id: str) -> tuple[int, dict]:
            if not _unregister_backend(registry, target_model_id):
                return 200, {
                    "status": "not_loaded",
                    "model_id": target_model_id,
                    "remaining_models": [i.model_id for i in registry.list_all()],
                }
            # Drop the lookup result and bound close method before GC
            # and empty_cache(), while the model lease is still held.
            _reclaim_cuda_memory()
            stack = active_leases.pop(target_model_id, None)
            if stack is not None:
                try:
                    stack.close()
                except Exception:  # noqa: BLE001
                    log.debug("error releasing lease for %s", target_model_id, exc_info=True)
            return 200, {
                "status": "unloaded",
                "model_id": target_model_id,
                "remaining_models": [i.model_id for i in registry.list_all()],
            }

        @app.post("/_internal/load")
        async def _internal_load(request: Request):
            denied = _check_nonce(request)
            if denied is not None:
                return denied
            body = await request.json()
            target_model_id = str(body.get("model_id") or "").strip()
            if not target_model_id:
                return JSONResponse(status_code=400, content={"error": "model_id required"})
            target_device = body.get("device")
            status, payload = await asyncio.to_thread(
                apply_operation, body.get("operation"), target_model_id, _load_one_inplace, target_device,
            )
            return JSONResponse(status_code=status, content=payload)

        @app.post("/_internal/unload")
        async def _internal_unload(request: Request):
            denied = _check_nonce(request)
            if denied is not None:
                return denied
            body = await request.json()
            target_model_id = str(body.get("model_id") or "").strip()
            if not target_model_id:
                return JSONResponse(status_code=400, content={"error": "model_id required"})
            status, payload = await asyncio.to_thread(
                apply_operation, body.get("operation"), target_model_id, _unload_one_inplace,
            )
            return JSONResponse(status_code=status, content=payload)

        @app.middleware("http")
        async def _authenticate_worker_request(request, call_next):
            # Compare the path the router matches, as gateway admission does.
            if scope_route_path(request.scope) in {"/health", "/_internal/load", "/_internal/unload"}:
                response = await call_next(request)
                response.headers[GENERATION_HEADER] = public_generation
                return response
            provided = request.headers.get(ACCESS_HEADER, "").encode()
            if not hmac.compare_digest(provided, expected_access):
                return JSONResponse(status_code=403, content={"error": "forbidden"})
            # Modality handlers do not need the gateway's internal credential.
            request.scope["headers"] = [
                (key, value) for key, value in request.scope["headers"]
                if key.lower() != ACCESS_HEADER.lower().encode()
            ]
            return await call_next(request)
    return app


def _register_backend(
    registry: ModalityRegistry, modality: str, model_id: str, backend: Any,
) -> None:
    """Transfer ownership to the registry, or unwind an incomplete load."""
    try:
        registry.register(modality, backend, manifest=get_manifest(model_id))
    except BaseException:
        _close_backend(model_id, backend)
        raise


def _unregister_backend(registry: ModalityRegistry, model_id: str) -> bool:
    """Close the removed backend without returning an owning reference."""
    found = registry.find(model_id)
    if found is None:
        return False
    _close_backend(model_id, registry.unregister(found[0], model_id))
    return True


def _close_backend(model_id: str, backend: Any) -> None:
    close_fn = getattr(backend, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:  # noqa: BLE001
            log.exception("error closing backend %s", model_id)


def _close_registry_backends(registry: ModalityRegistry) -> None:
    """Close every registered backend exposing a callable ``close()``."""
    for info in registry.list_all():
        try:
            backend = registry.get(info.modality, info.model_id)
        except KeyError:
            continue
        _close_backend(info.model_id, backend)
