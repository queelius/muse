"""Orchestrate admin operations against the supervisor.

Each operation reads/mutates SupervisorState (workers, device) under the
state's RLock. `enable_model` is a job body (see `muse.admin.jobs`);
`launch_job` runs any job body in a daemon thread tracked by the JobStore.
Sync operations (disable, warmup, remove) return their result directly and
raise OperationError on user-facing failures.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable, Literal

from muse.admin.jobs import (
    Job,
    JobContext,
    JobStore,
    JobStoreFullError,
    JobStoreShuttingDownError,
    run_job,
)
from muse.cli_impl.worker_identity import GENERATION_HEADER, generation_id
from muse.cli_impl.supervisor import (
    SupervisorState,
    WorkerOperation,
    WorkerShutdownResult,
    WorkerSpec,
    _shutdown_workers,
    backfill_manifest_memory,
    claim_worker_operation,
    finish_worker_operation,
    get_supervisor_state,
    spawn_worker,
    wait_for_ready,
)
from muse.core.catalog import (
    get_manifest,
    is_enabled,
    is_pulled,
    known_models,
    model_load_blocker,
    remove as catalog_remove,
    set_enabled,
)
from muse.core.catalog_store import read_catalog_snapshot as _read_catalog
from muse.core.ports import find_free_port

logger = logging.getLogger(__name__)

_WORKER_NONCE_HEADER = "X-Muse-Worker-Nonce"


def _colocation_group(model_id: str) -> str | None:
    """Return a deterministic shared-worker group tag for safe colocation, else None.

    Only dependency-compatible families are grouped so isolated runtimes
    (e.g. Qwen3-TTS, ACE-Step, custom SDKs) never share a process:
      1. ``lora_base:<base_id>``: a LoRA adapter and its base model (or sibling
         LoRAs on the same base), enabling SharedPipelinePool in-memory weight
         sharing and millisecond adapter hot-swap.
      2. ``llama_server``: thin Python proxies over supervised ``llama-server``
         GGUF subprocesses (identical ``muse[server]`` deps, zero PyTorch).
      3. ``weightless:<sorted_extras>``: bundled weightless CPU/DSP models
         with identical ``pip_extras`` (never ``github://`` packages).
    """
    from muse.core import config  # noqa: PLC0415
    from muse.core.placement import LLAMA_SERVER_BACKEND  # noqa: PLC0415

    if not config.get("server.colocate_workers"):
        return None
    try:
        catalog_known = known_models()
        entry = catalog_known.get(model_id)
        if entry is None:
            return None
        manifest = get_manifest(model_id) or {}
    except Exception:  # noqa: BLE001
        return None

    caps = manifest.get("capabilities") or {}
    if isinstance(caps, dict):
        if caps.get("lora_adapter") and caps.get("base_model"):
            base_id = str(caps["base_model"]).strip()
            if base_id and "/" not in base_id:
                return f"lora_base:{base_id}"
        # If any known model is a LoRA targeting this model_id as its base,
        # tag the base so either load order (base-first or LoRA-first) colocates.
        for other_id, other_entry in catalog_known.items():
            if other_id == model_id:
                continue
            other_extra = getattr(other_entry, "extra", None) or {}
            if other_extra.get("lora_adapter") and other_extra.get("base_model") == model_id:
                return f"lora_base:{model_id}"

    backend_path = getattr(entry, "backend_path", "") or manifest.get("backend_path", "")
    if backend_path == LLAMA_SERVER_BACKEND:
        return "llama_server"

    # A package model imports its code from its own venv's checkout, so it
    # never shares a worker.
    if manifest.get("weights") == "none" and "package" not in manifest:
        extras = tuple(sorted(str(x) for x in (getattr(entry, "pip_extras", ()) or ())))
        return f"weightless:{','.join(extras)}"

    return None


def _try_worker_internal_change(
    spec: WorkerSpec, model_id: str, action: Literal["load", "unload"], *,
    device: str | None = None,
    raise_on_unconfirmed: bool = False,
) -> bool:
    """Confirm the requested change and surviving models on this worker generation."""
    nonce = spec.worker_nonce
    if not nonce:
        return False
    import httpx  # noqa: PLC0415
    from muse.cli_impl.serve_util import worker_ssl_context  # noqa: PLC0415
    from muse.core import config  # noqa: PLC0415

    if action == "load":
        op_seq = spec.pending_loads.get(model_id)
        if op_seq is None:
            spec.control_sequence += 1
            op_seq = spec.control_sequence
        payload: dict[str, Any] = {"model_id": model_id, "device": device, "operation": op_seq}
        timeout = float(config.get("server.worker_ready_timeout_seconds"))
    else:
        spec.control_sequence += 1
        payload = {"model_id": model_id, "operation": spec.control_sequence}
        timeout = 30.0
    try:
        resp = httpx.post(
            f"http://127.0.0.1:{spec.port}/_internal/{action}",
            json=payload,
            headers={_WORKER_NONCE_HEADER: nonce},
            timeout=timeout,
            trust_env=False,
            verify=worker_ssl_context(),
        )
    except httpx.RequestError as exc:
        if raise_on_unconfirmed:
            raise OperationError(
                "worker_load_unconfirmed",
                f"worker has not confirmed the {action} of {model_id!r}",
                status=503,
            ) from exc
        logger.debug("in-place %s of %s on port %d failed: %s", action, model_id, spec.port, exc)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.debug("in-place %s of %s on port %d failed: %s", action, model_id, spec.port, exc)
        return False
    if resp.headers.get(GENERATION_HEADER) != generation_id(nonce):
        if raise_on_unconfirmed:
            raise OperationError(
                "worker_load_unconfirmed",
                f"worker generation did not confirm the {action}",
                status=503,
            )
        logger.debug("unconfirmed generation for %s of %s on port %d", action, model_id, spec.port)
        return False
    if resp.status_code != 200:
        logger.debug(
            "in-place %s of %s into port %d returned %d: %s",
            action, model_id, spec.port, resp.status_code, resp.text[:200],
        )
        return False
    try:
        result = resp.json()
    except Exception:  # noqa: BLE001
        return False
    members = result.get("models" if action == "load" else "remaining_models")
    if (
        spec.worker_nonce != nonce
        or result.get("model_id") != model_id
        or not isinstance(members, list)
        or (model_id in members) != (action == "load")
        or not (set(spec.models) - {model_id}).issubset(members)
    ):
        return False
    logger.info("%sed %s in-place on worker port %d", action, model_id, spec.port)
    return True


def _try_worker_internal_load(spec: WorkerSpec, model_id: str, device: str) -> bool:
    return _try_worker_internal_change(
        spec,
        model_id,
        "load",
        device=device,
        raise_on_unconfirmed=model_id in spec.pending_loads,
    )


def _try_worker_internal_unload(spec: WorkerSpec, model_id: str) -> bool:
    return _try_worker_internal_change(spec, model_id, "unload")


def _placed_gpu_pool(state: SupervisorState, model_id: str) -> str | None:
    """The GPU pool the director placed ``model_id`` on, else None (CPU)."""
    from muse.core.memory_probe import is_gpu_pool  # noqa: PLC0415

    placed = getattr(getattr(state, "director", None), "placed_pool", None)
    pool = placed(model_id) if callable(placed) else None
    return pool if isinstance(pool, str) and is_gpu_pool(pool) else None


def _same_card(state: SupervisorState, spec: WorkerSpec, placed: str | None) -> bool:
    """Whether a model placed on ``placed`` may join ``spec``'s process.

    A CPU model (``placed is None``) may join any worker. A GPU model joins
    only a worker already pinned to its exact GPU pool — never an unpinned
    CPU worker (``spec.gpu_pool is None``), which was spawned without
    ``CUDA_VISIBLE_DEVICES`` and could bind to the wrong physical card under
    ``MUSE_GPUS`` or conflict on multi-GPU hosts.
    """
    return placed is None or spec.gpu_pool == placed


def shared_worker_gpu_pool(state: SupervisorState, model_id: str) -> str | None:
    """The card of an existing worker ``model_id`` would share, else None.

    The director's GPU placement asks this before choosing a card, so a
    model that must share a worker process (same venv or a LoRA family
    sharing base weights) is admitted against that worker's card only.

    ``llama_server`` proxies are excluded from GPU affinity: each
    ``LlamaServerModel`` spawns an independent ``llama-server`` subprocess
    with zero shared VRAM, so forcing them onto one card would defeat
    multi-GPU spreading. Same-card proxies can still colocate in
    ``_load_on_shared_worker`` when the director places them on the same card.
    """
    python_path = _catalog_python_path(model_id)
    with state.lock:
        running = [
            (s, tuple(s.models)) for s in state.workers
            if s.status == "running" and s.gpu_pool is not None
        ]
    for spec, _models in running:
        if python_path is not None and spec.python_path == python_path:
            return spec.gpu_pool
    group = _colocation_group(model_id) if running else None
    if group is None or group == "llama_server":
        return None
    for spec, models in running:
        if any(_colocation_group(model) == group for model in models):
            return spec.gpu_pool
    return None


def _load_on_shared_worker(
    state: SupervisorState, model_id: str, operation: WorkerOperation,
) -> WorkerSpec | None:
    with state.lock:
        target = next((s for s in state.workers if model_id in s.pending_loads), None)
        # Snapshot candidate memberships under the lock. Computing groups can
        # read the catalog and import model metadata, so do it outside the lock.
        candidates = [
            (s, tuple(s.models)) for s in state.workers
            if (
                s.status == "running"
                and s.python_path != operation.python_path
                and s.worker_nonce
                and s.job_id is None
            )
        ]
        already_hosted = any(model_id in s.models for s in state.workers)
    original_members = None
    if target is None:
        placed = _placed_gpu_pool(state, model_id)
        candidates = [(s, m) for s, m in candidates if _same_card(state, s, placed)]
        if already_hosted or not candidates:
            return None
        group = _colocation_group(model_id)
        if group is None:
            return None
        match = next(((s, models) for s, models in candidates
                      if any(_colocation_group(model) == group for model in models)), None)
        if match is None:
            return None
        target, original_members = match
    with state.lock:
        if model_id not in target.pending_loads:
            if (target not in state.workers or target.job_id is not None
                    or target.status != "running" or tuple(target.models) != original_members):
                return None
        if target.status != "running" or not target.worker_nonce:
            raise OperationError("worker_load_unconfirmed", "waiting for the prior worker generation", status=503)
        # Own both environments during the request. Never wait for a second
        # claim while holding the first: simultaneous cross-loads can cycle.
        second = None
        if target.python_path != operation.python_path:
            second, claimed = claim_worker_operation(
                state, python_path=target.python_path, owner=operation.owner,
            )
            if not claimed:
                if model_id in target.pending_loads:
                    raise OperationError("worker_load_unconfirmed", "prior worker is busy", status=503)
                return None
        if model_id not in target.pending_loads:
            target.control_sequence += 1
            target.pending_loads[model_id] = target.control_sequence
        target.job_id = operation.token

    try:
        # The same sequence is replayed after a lost acknowledgement. While
        # pending, this generation remains the only possible owner, including
        # when colocation is subsequently disabled.
        loaded = _try_worker_internal_load(target, model_id, state.device)
        with state.lock:
            target.pending_loads.pop(model_id, None)
            if loaded:
                target.models = sorted(set(target.models) | {model_id})
                return target
        return None
    finally:
        with state.lock:
            target.job_id = None
            if second is not None:
                finish_worker_operation(state, second)


def _pick_free_port(
    state: SupervisorState, *, start: int = 9001, end: int = 9999,
) -> int:
    """find_free_port that also skips ports already reserved by specs in
    state.workers (M1).

    find_free_port probes the OS: it returns a port that is unbound *right
    now*, but a pending spec's worker may not have called bind() yet, so its
    reserved port still looks free. Two concurrent cold loads of different
    models would then both pick it; the loser fails to bind and
    wait_for_ready times out (~120s) despite ~999 free ports. Excluding the
    ports already held by pending/live specs closes that window. MUST be
    called while holding state.lock so the reserved-port snapshot is
    consistent with the append that follows.
    """
    used = {s.port for s in state.workers if s.port}
    while True:
        port = find_free_port(start=start, end=end)
        if port not in used:
            return port
        start = port + 1


class OperationError(Exception):
    """Raised by sync operations on user-facing failures.

    Routes catch this and translate it into an HTTP envelope with the
    bound (status, code, message) without leaking internals. Async
    operations write the same fields into the Job's `error` instead.
    """

    def __init__(self, code: str, message: str, status: int = 400,
                 retryable: bool = False, *,
                 details: dict | None = None, retry_at: float | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        # Internal wait hint (spec 2026-07-08): True makes the gateway park on
        # the capacity notifier and retry instead of surfacing the error.
        # The `retryable` callers see comes from the code's entry in
        # muse.core.error_codes; a parked code is always retryable there, but
        # a retryable code need not park (model_in_use on a shared worker).
        self.retryable = retryable
        # Facts behind the refusal (pool, required_gb, ...), copied into the
        # error envelope by muse.core.errors.operation_error_response.
        self.details = dict(details or {})
        # time.monotonic() instant at which a retry is expected to succeed,
        # from a measurement (a fresh profile's cold-load time); None when
        # muse has no factual basis for one.
        self.retry_at = retry_at


class WorkerCleanupError(OperationError):
    """Startup failed while its worker still owns resources or memory."""

    def __init__(self, worker_port: int):
        super().__init__(
            "worker_shutdown_incomplete",
            f"worker on port {worker_port} could not be fully released",
            status=503,
        )
        self.worker_port = worker_port


def _ensure_server_running(state: SupervisorState) -> None:
    """Reject new worker starts once gateway shutdown has begun."""
    if state.stop_event.is_set():
        raise OperationError(
            "server_shutting_down",
            "server shutdown is in progress; worker startup cancelled",
            status=503,
        )


def _cleanup_failed_worker_start(spec: WorkerSpec) -> None:
    """Report retained startup ownership even when teardown itself raises."""
    try:
        result = _shutdown_workers([spec])
    except Exception as exc:
        with spec.process_lock:
            retained = (
                spec.process is not None
                or spec.log_thread is not None
                or spec.resource_id is not None
                or bool(spec.retained_resource_ids)
            )
        if retained:
            raise WorkerCleanupError(spec.port) from exc
        raise
    if isinstance(result, WorkerShutdownResult) and result.retained_spec(spec):
        raise WorkerCleanupError(spec.port)


def find_worker_for_model(state: SupervisorState, model_id: str) -> WorkerSpec | None:
    """Return the WorkerSpec hosting `model_id`, or None if no worker hosts it.

    Acquires the state's RLock for the duration of the iteration so
    concurrent enable/disable can't slip a model in or out mid-search.
    """
    with state.lock:
        for spec in state.workers:
            if model_id in spec.models:
                return spec
    return None


def _director_method(state: SupervisorState, name: str) -> Callable[..., Any] | None:
    """Return one director API, or None when no director is bound."""
    director = getattr(state, "director", None)
    return None if director is None else getattr(director, name)


def _allow_director_model(state: SupervisorState, model_id: str) -> None:
    allow = _director_method(state, "allow_model")
    if allow is not None:
        allow(model_id)


def _claim_worker_siblings(
    state: SupervisorState,
    python_path: str,
    model_id: str,
    *,
    loading: bool = False,
    gpu_pool: str | None = None,
) -> object | None:
    """Claim idle siblings before changing a worker's immutable model plan."""
    begin = _director_method(state, "begin_worker_transition")
    if begin is None:
        return None
    with state.lock:
        if loading:
            if any(
                model_id in spec.models and spec.status == "running"
                for spec in state.workers
            ):
                return None  # Idempotent enable does not restart anything.
            compatible = [
                spec for spec in state.workers
                if spec.python_path == python_path
                and spec.status == "running"
                and _same_card(state, spec, gpu_pool)
            ]
            target = next(
                (s for s in compatible if s.gpu_pool == gpu_pool),
                compatible[0] if compatible else None,
            )
            siblings = sorted(
                sibling for sibling in (target.models if target is not None else ())
                if sibling != model_id
            )
        else:
            host = next(
                (
                    spec for spec in state.workers
                    if model_id in spec.models or model_id in spec.pending_loads
                ),
                None,
            )
            if host is not None:
                siblings = sorted(m for m in host.models if m != model_id)
            else:
                siblings = sorted({
                    sibling
                    for spec in state.workers if spec.python_path == python_path
                    for sibling in spec.models if sibling != model_id
                })
    return begin(siblings) if siblings else None


def _finish_worker_siblings(
    state: SupervisorState, token: object | None, *, success: bool = True,
) -> None:
    if token is not None:
        finish = _director_method(state, "finish_worker_transition")
        if finish is not None:
            finish(token, success=success)


def _require_model_python_path(model_id: str) -> str:
    """Return a pulled model's interpreter path or a user-facing error."""
    if model_id not in known_models():
        raise OperationError(
            "model_not_found", f"unknown model {model_id!r}", status=404,
        )
    if not is_pulled(model_id):
        raise OperationError(
            "model_not_pulled",
            f"model {model_id!r} not pulled; run pull first",
            status=409,
        )
    python_path = _catalog_python_path(model_id)
    if python_path is None:
        raise OperationError(
            "missing_venv",
            f"model {model_id!r} has no per-model venv on record",
            status=409,
        )
    return python_path


def _catalog_python_path(model_id: str) -> str | None:
    """Return the per-model venv interpreter on record, or None."""
    entry = _read_catalog().get(model_id)
    if isinstance(entry, dict) and entry.get("python_path"):
        return str(entry["python_path"])
    return None


def _wait_for_worker_operation(
    state: SupervisorState, operation: WorkerOperation,
) -> None:
    """Wait outside the state lock, remaining interruptible by shutdown."""
    while not operation.done.wait(0.1):
        _ensure_server_running(state)
    _ensure_server_running(state)


def _reinsert_retained_workers(
    state: SupervisorState,
    positioned_specs: list[tuple[int, WorkerSpec]],
) -> None:
    """Keep incompletely released process generations supervisor-owned."""
    with state.lock:
        for former_index, spec in sorted(positioned_specs, key=lambda item: item[0]):
            spec.status = "dead"
            spec.job_id = None
            if any(candidate is spec for candidate in state.workers):
                continue
            state.workers.insert(
                min(max(0, former_index), len(state.workers)),
                spec,
            )


@dataclass(frozen=True)
class _LoadOutcome:
    port: int
    spawned_new: bool
    coalesced_owner: str | None = None


def _load_model_with_ownership(
    model_id: str,
    *,
    state: SupervisorState,
    owner: str,
    enable_in_catalog: bool,
) -> _LoadOutcome:
    """Load a model while exclusively owning its shared venv transition.

    A waiter never edits the current owner's WorkerSpec.  It waits for the
    generation's completion, re-reads catalog + worker state, and either
    observes the requested model running or owns a later generation.  This
    intentionally permits two serialized restarts for concurrent requests
    for different models in one venv; mutating the first restart's model
    list after it constructed its command could otherwise report a model as
    loaded even though that command never included it.
    """
    coalesced_owner: str | None = None

    while True:
        _ensure_server_running(state)
        python_path = _require_model_python_path(model_id)
        operation, claimed = claim_worker_operation(
            state, python_path=python_path, owner=owner,
        )
        if not claimed:
            if coalesced_owner is None:
                coalesced_owner = operation.owner
            _wait_for_worker_operation(state, operation)
            continue

        transition = None
        transition_failed = False
        try:
            # Removal or repull may have won immediately before our claim.
            # Revalidate only after ownership; never spawn from the stale
            # catalog snapshot used to discover the coordination key.
            current_python_path = _require_model_python_path(model_id)
            if current_python_path != python_path:
                continue

            plan: str
            spec_ref: WorkerSpec
            planned_models: tuple[str, ...] | None = None
            dropped: list[WorkerSpec] = []
            dropped_positions: dict[int, int] = {}
            sibling_rollback: tuple[
                WorkerSpec, list[str], str, str | None,
            ] | None = None
            new_spec: WorkerSpec | None = None

            if enable_in_catalog:
                # Catalog flock/fsync may block. The per-venv operation claim
                # already serializes this model transition, so do not hold the
                # central routing lock across filesystem I/O.
                set_enabled(model_id, True)
                # Explicit enable is the only transition that clears a
                # persistent director block installed by admin disable.
                _allow_director_model(state, model_id)
            else:
                # Re-check after owning the venv generation. A catalog disable
                # can race the gateway's initial check; a stale request must
                # not resurrect the worker after that disable committed.
                current_entry = _read_catalog().get(model_id)
                if (
                    isinstance(current_entry, dict)
                    and not bool(current_entry.get("enabled", True))
                ):
                    raise OperationError(
                        "model_disabled",
                        f"model {model_id!r} is disabled",
                        status=409,
                    )

            # Before spawning a brand-new worker process, check whether a
            # running worker already hosts a compatible colocation sibling
            # (e.g. base+LoRA family, llama-server proxy, or identical weightless
            # tools) and supports authenticated in-place /_internal/load.
            colocated = _load_on_shared_worker(state, model_id, operation)
            if colocated is not None:
                return _LoadOutcome(colocated.port, False, coalesced_owner)

            # Read before the routing lock: the director lock is never taken
            # while state.lock is held.
            placed_gpu = _placed_gpu_pool(state, model_id)
            with state.lock:
                other_card = any(
                    s.python_path == python_path and s.status == "running"
                    and s.gpu_pool is not None
                    and model_id not in s.models and not _same_card(state, s, placed_gpu)
                    for s in state.workers
                )
            if other_card:
                # The director placed this model on another card than its
                # running same-venv GPU worker (they raced); re-decide.
                raise OperationError(
                    "model_placement_changed",
                    f"model {model_id!r} shares a worker on another GPU; retry",
                    status=503, retryable=True,
                )
            transition = _claim_worker_siblings(
                state, python_path, model_id, loading=True, gpu_pool=placed_gpu,
            )
            with state.lock:
                worker_positions = {
                    id(worker): index
                    for index, worker in enumerate(state.workers)
                }
                existing = next(
                    (s for s in state.workers if model_id in s.models), None,
                )
                if existing is not None and existing.status == "running":
                    plan = "already_running"
                    spec_ref = existing
                else:
                    # A pending/restarting spec without the matching active
                    # operation is stale.  Remove it from routing ownership
                    # and reap its possible process before replacement.
                    if existing is not None:
                        dropped_positions[id(existing)] = worker_positions[id(existing)]
                        state.workers.remove(existing)
                        dropped.append(existing)

                    compatible_siblings = [
                        s for s in state.workers
                        if s.python_path == python_path
                        and s.status == "running"
                        and _same_card(state, s, placed_gpu)
                    ]
                    sibling = next(
                        (s for s in compatible_siblings if s.gpu_pool == placed_gpu),
                        compatible_siblings[0] if compatible_siblings else None,
                    )
                    if sibling is not None:
                        sibling_rollback = (
                            sibling,
                            list(sibling.models),
                            sibling.status,
                            sibling.job_id,
                        )
                        planned_models = tuple(
                            sorted(set(sibling.models) | {model_id}),
                        )
                        sibling.models = list(planned_models)
                        sibling.status = "restarting"
                        sibling.job_id = operation.token
                        plan = "extend_sibling"
                        spec_ref = sibling
                    else:
                        # Reap any stale same-venv records for this pool before
                        # adding the replacement spec. Never reap a live running
                        # CPU worker when spawning a GPU-pinned worker.
                        stale_siblings = [
                            s for s in state.workers
                            if s.python_path == python_path
                            and s.status != "running"
                            and s.gpu_pool == placed_gpu
                        ]
                        for stale in stale_siblings:
                            dropped_positions[id(stale)] = worker_positions[id(stale)]
                            state.workers.remove(stale)
                            dropped.append(stale)
                        new_spec = WorkerSpec(
                            models=[model_id],
                            python_path=python_path,
                            port=_pick_free_port(state),
                            device=state.device,
                            gpu_pool=placed_gpu,
                        )
                        new_spec.status = "pending"
                        new_spec.job_id = operation.token
                        state.workers.append(new_spec)
                        planned_models = (model_id,)
                        plan = "spawn_new"
                        spec_ref = new_spec

            if dropped:
                shutdown_result = _shutdown_workers(dropped)
                retained = (
                    list(shutdown_result.retained)
                    if isinstance(shutdown_result, WorkerShutdownResult)
                    else []
                )
                if retained:
                    with state.lock:
                        if sibling_rollback is not None:
                            sibling, models, status, job_id = sibling_rollback
                            if any(candidate is sibling for candidate in state.workers):
                                sibling.models = models
                                sibling.status = status
                                sibling.job_id = job_id
                        if new_spec is not None:
                            try:
                                state.workers.remove(new_spec)
                            except ValueError:
                                pass
                    _reinsert_retained_workers(
                        state,
                        [
                            (dropped_positions[id(spec)], spec)
                            for spec in retained
                        ],
                    )
                    raise OperationError(
                        "worker_shutdown_incomplete",
                        "a stale worker process could not be fully released",
                        status=503,
                    )

            if plan == "already_running":
                return _LoadOutcome(
                    port=spec_ref.port,
                    spawned_new=False,
                    coalesced_owner=coalesced_owner,
                )

            if plan == "extend_sibling":
                assert planned_models is not None
                # This interpreter already shares a worker. Keep the same
                # exclusive sibling transition through any restart fallback.
                if (
                    spec_ref.worker_nonce
                    and _try_worker_internal_load(spec_ref, model_id, state.device)
                ):
                    with state.lock:
                        spec_ref.status = "running"
                        spec_ref.job_id = None
                    return _LoadOutcome(
                        port=spec_ref.port,
                        spawned_new=False,
                        coalesced_owner=coalesced_owner,
                    )
                transition_failed = True
                try:
                    _restart_worker_inplace(
                        spec_ref,
                        models=planned_models,
                        device=state.device,
                        log_hub=getattr(state, "log_hub", None),
                        stop_event=state.stop_event,
                    )
                except Exception:
                    with state.lock:
                        spec_ref.status = "dead"
                        spec_ref.job_id = None
                    raise
                transition_failed = False
                with state.lock:
                    spec_ref.job_id = None
                return _LoadOutcome(
                    port=spec_ref.port,
                    spawned_new=False,
                    coalesced_owner=coalesced_owner,
                )

            assert plan == "spawn_new"
            try:
                _ensure_server_running(state)
                _spawn_and_wait(
                    spec_ref,
                    device=state.device,
                    log_hub=getattr(state, "log_hub", None),
                    stop_event=state.stop_event,
                )
            except Exception:
                try:
                    _cleanup_failed_worker_start(spec_ref)
                finally:
                    with state.lock:
                        spec_ref.status = "dead"
                        spec_ref.job_id = None
                _ensure_server_running(state)
                raise
            with state.lock:
                spec_ref.status = "running"
                spec_ref.job_id = None
            return _LoadOutcome(
                port=spec_ref.port,
                spawned_new=True,
                coalesced_owner=coalesced_owner,
            )
        finally:
            _finish_worker_siblings(state, transition, success=not transition_failed)
            finish_worker_operation(state, operation)


def _enable_model_accounted(
    model_id: str, *, state: SupervisorState, owner: str,
) -> _LoadOutcome:
    """Activate under venv ownership, then admit without holding that owner."""
    coalesced_owner = None
    while True:
        _ensure_server_running(state)
        python_path = _require_model_python_path(model_id)
        operation, claimed = claim_worker_operation(
            state, python_path=python_path, owner=owner,
        )
        if not claimed:
            coalesced_owner = coalesced_owner or operation.owner
            _wait_for_worker_operation(state, operation)
            continue
        try:
            if _require_model_python_path(model_id) != python_path:
                continue
            set_enabled(model_id, True)
            _allow_director_model(state, model_id)
            with state.lock:
                spawned_new = not any(
                    spec.python_path == python_path and spec.status == "running"
                    for spec in state.workers
                )
        finally:
            finish_worker_operation(state, operation)
        break

    # warmup's enable callback takes the same per-venv operation; never hold
    # it across admission, which may also need to evict a same-venv worker.
    result = warmup_model(model_id, state=state)
    return _LoadOutcome(result["worker_port"], spawned_new, coalesced_owner)


def enable_model(ctx: JobContext, *, model_id: str) -> dict:
    """Job body: enable ``model_id`` in the catalog and load it (or await its owner)."""
    state = get_supervisor_state()
    if _director_method(state, "warmup") is not None:
        outcome = _enable_model_accounted(
            model_id, state=state, owner=ctx.job.job_id,
        )
    else:
        outcome = _load_model_with_ownership(
            model_id,
            state=state,
            owner=ctx.job.job_id,
            enable_in_catalog=True,
        )
    result: dict[str, Any] = {
        "model_id": model_id,
        "worker_port": outcome.port,
        "loaded": True,
        "spawned_new": outcome.spawned_new,
    }
    if outcome.coalesced_owner is not None:
        result["coalesced_job_id"] = outcome.coalesced_owner
    ctx.emit(f"enabled {model_id} (worker port {outcome.port})")
    return result


def load_model_into_worker(model_id: str, *, state: SupervisorState) -> int:
    """Sync operation: spawn a worker for `model_id` and return its port.

    Lazy-load companion to `enable_model`. The crucial difference: this
    does NOT call `set_enabled(model_id, True)`. Lazy load is
    "give me a worker for this model right now"; the catalog's
    `enabled` flag is the persistent "this model is in service" state,
    which is orthogonal. v0.40.0 decouples those two concepts so a
    user can have 20 enabled models in their catalog and only the few
    actually under traffic occupy worker memory.

    The LoadDirector's `enable_fn` callable is bound to this operation.
    It serves as the "load this model now" hook the director invokes
    during the load phase of `acquire`.

    Three terminal paths:
      1. already_running: model already hosted by a running worker;
         return that worker's port (the director's hot-acquire path
         normally short-circuits this, but races during boot or after
         admin-triggered enable can land here).
      2. extend_sibling: add the model to a running shared worker.
         Restart a same-venv worker if it cannot confirm the new model.
      3. spawn_new: brand-new worker for this model's python_path.

    Concurrency contract (mirrors `enable_model`): one generation-numbered
    operation owns each shared ``python_path``. A concurrent admin/director
    caller waits for that generation, then revalidates the catalog and
    running model list. The owner also stamps its opaque token on the spec,
    so the auto-restart monitor cannot race the slow transition.

    Raises OperationError on user-facing failures (model not found,
    not pulled, no venv on record). Other exceptions propagate to the
    director, which cleans up its in-flight Event and re-raises.
    """
    outcome = _load_model_with_ownership(
        model_id,
        state=state,
        owner=f"director-load-{model_id}",
        enable_in_catalog=False,
    )
    return outcome.port


def unload_model_from_worker(model_id: str, *, state: SupervisorState) -> None:
    """Sync operation: drop `model_id` from its worker without disabling.

    Lazy-load companion to `disable_model`. Crucial difference: does
    NOT call `set_enabled(model_id, False)`. The catalog stays "in
    service"; this just frees the memory slot so the director can
    load another model.

    Plan-then-execute (mirrors `enable_model`): first own the shared venv
    generation, then under state.lock pop the spec or install an immutable
    reduced-model plan and stamp the operation token. The slow steps
    (`_shutdown_workers` or `_restart_worker_inplace`) run outside the lock,
    while a competing worker transition waits on the generation event.

    Three paths:
      1. model_id not loaded in any worker: no-op.
      2. model_id is the only model in a worker: pop the spec, then
         terminate the worker (lock released for SIGTERM + grace).
      3. model_id is one of several in a worker (venv-group sibling):
         claim the spec via the operation token, then restart-in-place with the
         reduced model list (lock released for spawn + readiness wait).

    On path (2), state.workers is mutated in place via
    `state.workers.remove(spec)`. Rebinding the attribute would
    desynchronize the auto-restart monitor thread, which captured the
    original list reference at supervisor boot.
    """
    while True:
        with state.lock:
            initial = next(
                (s for s in state.workers if model_id in s.models or model_id in s.pending_loads), None,
            )
            if initial is None:
                return
            python_path = initial.python_path

        operation, claimed = claim_worker_operation(
            state,
            python_path=python_path,
            owner=f"director-unload-{model_id}",
        )
        if not claimed:
            _wait_for_worker_operation(state, operation)
            continue

        transition = None
        transition_failed = False
        try:
            transition = _claim_worker_siblings(state, python_path, model_id)
            spec_to_shutdown: WorkerSpec | None = None
            shutdown_index = 0
            spec_to_restart: WorkerSpec | None = None
            planned_models: tuple[str, ...] = ()
            retry = False

            with state.lock:
                spec = next(
                    (s for s in state.workers if model_id in s.models or model_id in s.pending_loads), None,
                )
                if spec is None:
                    return
                if spec.python_path != python_path:
                    retry = True
                else:
                    planned_models = tuple(
                        m for m in spec.models if m != model_id
                    )
                    spec.job_id = operation.token
                    if not planned_models:
                        # Remove before shutdown so routing no longer sees
                        # the eviction target. The token remains on stale
                        # monitor snapshots until that process is reaped.
                        shutdown_index = state.workers.index(spec)
                        state.workers.remove(spec)
                        spec_to_shutdown = spec
                    else:
                        spec.models = list(planned_models)
                        spec.status = "restarting"
                        spec_to_restart = spec

            if retry:
                continue
            if spec_to_shutdown is not None:
                shutdown_result = _shutdown_workers([spec_to_shutdown])
                if (
                    isinstance(shutdown_result, WorkerShutdownResult)
                    and shutdown_result.retained_spec(spec_to_shutdown)
                ):
                    _reinsert_retained_workers(
                        state, [(shutdown_index, spec_to_shutdown)],
                    )
                    raise WorkerCleanupError(spec_to_shutdown.port)
                return

            assert spec_to_restart is not None
            # Prefer in-place unload when the worker supports it so surviving
            # colocated siblings keep their loaded weights and CUDA context.
            if _try_worker_internal_unload(spec_to_restart, model_id):
                with state.lock:
                    spec_to_restart.pending_loads.pop(model_id, None)
                    spec_to_restart.status = "running"
                    spec_to_restart.job_id = None
                return
            transition_failed = True
            try:
                _restart_worker_inplace(
                    spec_to_restart,
                    models=planned_models,
                    device=state.device,
                    log_hub=getattr(state, "log_hub", None),
                    stop_event=state.stop_event,
                )
            except Exception:
                with state.lock:
                    spec_to_restart.status = "dead"
                    spec_to_restart.job_id = None
                raise
            transition_failed = False
            with state.lock:
                spec_to_restart.job_id = None
            return
        finally:
            _finish_worker_siblings(state, transition, success=not transition_failed)
            finish_worker_operation(state, operation)


def disable_model(model_id: str, *, state: SupervisorState) -> dict:
    """Disable through one director-owned teardown generation when available."""
    if model_id not in known_models():
        raise OperationError(
            "model_not_found", f"unknown model {model_id!r}", status=404,
        )

    begin = _director_method(state, "begin_model_disable")
    finish = _director_method(state, "finish_eviction")
    claim = begin(model_id) if begin is not None else None
    try:
        result = _disable_model_worker(model_id, state=state)
    except BaseException as exc:
        if claim is not None and finish is not None:
            finish(claim, success=False, error=exc)
            # A failure before catalog commit restores the prior allow state.
            # Once the catalog is disabled, remain fail-closed until explicit
            # enable even if the worker teardown itself was incomplete.
            try:
                catalog_disabled = not is_enabled(model_id)
            except Exception:  # noqa: BLE001
                catalog_disabled = True
            if not catalog_disabled and not bool(getattr(claim, "was_blocked", False)):
                _allow_director_model(state, model_id)
        raise

    if claim is not None and finish is not None:
        if finish(claim, success=True) is not True:
            raise OperationError(
                "director_state_changed",
                f"disable ownership for model {model_id!r} changed unexpectedly",
                status=503,
            )
    return result


def _disable_model_worker(model_id: str, *, state: SupervisorState) -> dict:
    """Sync operation: catalog flip + worker unload.

    Plan-then-execute (mirrors `enable_model` and
    `unload_model_from_worker`): the catalog flip + state.workers
    mutation happen under state.lock; the slow shutdown / restart-
    in-place phase runs OUTSIDE the lock. The auto-restart monitor
    skips the spec while we own it via `job_id`.

    The caller (`disable_model`) has already rejected unknown ids. Two
    paths:
      1. model not loaded in any worker -> catalog flip only.
      2. model is loaded -> drop it from the worker; if it was the only
         model in that worker, pop the spec then terminate it (slow
         step outside the lock); else restart-in-place with the reduced
         load list (slow step outside the lock).

    On the sole-tenant path, state.workers is mutated in place via
    `state.workers.remove(spec)`. Rebinding the attribute would
    desynchronize the auto-restart monitor thread, which captured the
    original list reference at supervisor boot.
    """
    while True:
        catalog_python_path = _catalog_python_path(model_id)
        with state.lock:
            initial = next(
                (s for s in state.workers if model_id in s.models or model_id in s.pending_loads), None,
            )
        python_path = (
            initial.python_path if initial is not None else catalog_python_path
        )

        # Bundled-but-unpulled models have no venv and therefore no worker
        # transition with which to race. Preserve the coherent no-op shape.
        if python_path is None:
            try:
                set_enabled(model_id, False)
            except KeyError:
                pass
            return {
                "model_id": model_id,
                "loaded": False,
                "worker_terminated": False,
                "remaining_models_in_worker": [],
            }

        operation, claimed = claim_worker_operation(
            state,
            python_path=python_path,
            owner=f"admin-disable-{model_id}",
        )
        if not claimed:
            _wait_for_worker_operation(state, operation)
            continue

        transition = None
        transition_failed = False
        try:
            spec_to_shutdown: WorkerSpec | None = None
            shutdown_index = 0
            spec_to_restart: WorkerSpec | None = None
            result_unloaded: dict | None = None
            planned_models: tuple[str, ...] = ()
            retry = False

            current_python_path = _catalog_python_path(model_id)
            if initial is None and current_python_path is not None and current_python_path != python_path:
                continue

            transition = _claim_worker_siblings(state, python_path, model_id)
            try:
                set_enabled(model_id, False)
            except KeyError:
                pass

            with state.lock:
                spec = next(
                    (s for s in state.workers if model_id in s.models or model_id in s.pending_loads), None,
                )
                if spec is not None and spec.python_path != python_path:
                    retry = True
                else:
                    if spec is None:
                        result_unloaded = {
                            "model_id": model_id,
                            "loaded": False,
                            "worker_terminated": False,
                            "remaining_models_in_worker": [],
                        }
                    else:
                        planned_models = tuple(
                            m for m in spec.models if m != model_id
                        )
                        spec.job_id = operation.token
                        if not planned_models:
                            shutdown_index = state.workers.index(spec)
                            state.workers.remove(spec)
                            spec_to_shutdown = spec
                        else:
                            spec.models = list(planned_models)
                            spec.status = "restarting"
                            spec_to_restart = spec

            if retry:
                continue
            if result_unloaded is not None:
                return result_unloaded
            if spec_to_shutdown is not None:
                shutdown_result = _shutdown_workers([spec_to_shutdown])
                if (
                    isinstance(shutdown_result, WorkerShutdownResult)
                    and shutdown_result.retained_spec(spec_to_shutdown)
                ):
                    _reinsert_retained_workers(
                        state, [(shutdown_index, spec_to_shutdown)],
                    )
                    raise WorkerCleanupError(spec_to_shutdown.port)
                return {
                    "model_id": model_id,
                    "loaded": False,
                    "worker_terminated": True,
                    "worker_port": spec_to_shutdown.port,
                    "remaining_models_in_worker": [],
                }

            assert spec_to_restart is not None
            if _try_worker_internal_unload(spec_to_restart, model_id):
                with state.lock:
                    spec_to_restart.pending_loads.pop(model_id, None)
                    spec_to_restart.status = "running"
                    spec_to_restart.job_id = None
                return {
                    "model_id": model_id,
                    "loaded": False,
                    "worker_terminated": False,
                    "worker_port": spec_to_restart.port,
                    "remaining_models_in_worker": list(planned_models),
                }
            transition_failed = True
            try:
                _restart_worker_inplace(
                    spec_to_restart,
                    models=planned_models,
                    device=state.device,
                    log_hub=getattr(state, "log_hub", None),
                    stop_event=state.stop_event,
                )
            except Exception:
                # A failed replacement could still serve its old command.
                # Remove it from routing and reap it before relinquishing
                # ownership so the disabled model cannot reappear.
                with state.lock:
                    former_index = (
                        state.workers.index(spec_to_restart)
                        if any(
                            candidate is spec_to_restart
                            for candidate in state.workers
                        )
                        else len(state.workers)
                    )
                    try:
                        state.workers.remove(spec_to_restart)
                    except ValueError:
                        pass
                    spec_to_restart.status = "dead"
                    spec_to_restart.job_id = None
                try:
                    shutdown_result = _shutdown_workers([spec_to_restart])
                except Exception:  # noqa: BLE001
                    shutdown_result = None
                retained = (
                    isinstance(shutdown_result, WorkerShutdownResult)
                    and shutdown_result.retained_spec(spec_to_restart)
                )
                if shutdown_result is None:
                    with spec_to_restart.process_lock:
                        retained = (
                            spec_to_restart.process is not None
                            or spec_to_restart.log_thread is not None
                        )
                if retained:
                    _reinsert_retained_workers(
                        state, [(former_index, spec_to_restart)],
                    )
                raise
            transition_failed = False
            with state.lock:
                spec_to_restart.job_id = None
            return {
                "model_id": model_id,
                "loaded": False,
                "worker_terminated": False,
                "worker_port": spec_to_restart.port,
                "remaining_models_in_worker": list(planned_models),
            }
        finally:
            _finish_worker_siblings(state, transition, success=not transition_failed)
            finish_worker_operation(state, operation)


def warmup_model(model_id: str, *, state: SupervisorState) -> dict:
    """Sync operation: pre-load `model_id` via the LoadDirector without
    serving a request.

    Lazy-load companion to `enable_model`. Differs from
    `load_model_into_worker` (the director's enable_fn) in that it goes
    through the director's full warmup pathway: decide / load / commit
    with on-demand eviction, but with the loaded LoadEntry's
    refcount=0 so the model is immediately eligible for eviction if
    pressure arrives before any request lands.

    The route handler returns this dict inline (no JobStore wrapping)
    because warmup is a simple synchronous operation from the caller's
    perspective: either it succeeds (returns a port) or it raises an
    OperationError that the route maps to an HTTP status. The director
    internally may take 10-60 seconds during a cold load, but that's
    just the duration of one HTTP request.

    Returns: {"model_id": ..., "worker_port": int}.

    Raises:
      OperationError("model_not_found", status=404): unknown model id.
      OperationError("model_not_pulled", status=409): the model is in
        the catalog but its weights/venv haven't been pulled yet.
        Validated upfront, before involving the director, to mirror
        `enable_model`'s preflight behavior.
      OperationError("model_disabled", status=409): the model was disabled
        by the operator and cannot be warmed until it is enabled again.
      OperationError("director_unavailable", status=503): supervisor
        state has no director (supervisor not booted).
      OperationError("model_too_large_for_device", status=503): from
        the director when on-demand eviction can't free enough.
    """
    catalog_known = known_models()
    if model_id not in catalog_known:
        raise OperationError(
            "model_not_found", f"unknown model {model_id!r}", status=404,
        )
    if not is_pulled(model_id):
        raise OperationError(
            "model_not_pulled",
            f"model {model_id!r} not pulled; run pull first",
            status=409,
        )
    if not is_enabled(model_id):
        raise OperationError(
            "model_disabled",
            f"model {model_id!r} is disabled; enable it before warmup",
            status=409,
        )

    if state.director is None:
        raise OperationError(
            "director_unavailable",
            "supervisor director is not initialized; warmup requires a running `muse serve`",
            status=503,
        )

    blocker = model_load_blocker(model_id, _read_catalog().get(model_id, {}))
    if blocker is not None:
        raise OperationError("model_unservable", blocker, status=503)

    manifest = get_manifest(model_id)
    # Backfill capabilities.memory_gb (and any device_override) from the
    # catalog sizing ladder, exactly like the gateway request path does
    # before calling director.acquire. Without this, a never-probed
    # model reads memory_gb as the fallback 0.0, so the director thinks
    # it "fits" for free, reserves 0 memory against concurrent loads,
    # and can over-admit -> OOM.
    manifest = backfill_manifest_memory(
        manifest, model_id, supervisor_device=state.device,
    )
    worker_port = state.director.warmup(model_id, manifest=manifest)
    return {"model_id": model_id, "worker_port": worker_port}


def _spec_may_hold_worker_resources(spec: WorkerSpec) -> bool:
    """Return whether a spec can still own a process or its open files."""
    if spec.status != "dead":
        return True
    with spec.process_lock:
        # Even an exited leader remains an ownership token until its full
        # process group, reader, and persistent registry record are released.
        # Never poll here: reaping a pinned PID==PGID would make the stored
        # numeric group identity unsafe before supervisor cleanup drains it.
        return bool(
            spec.process is not None
            or spec.log_thread is not None
            or spec.resource_id is not None
        )


def remove_model(model_id: str, *, state: SupervisorState, purge: bool) -> dict:
    """Sync operation: drop the catalog entry. Refuses if currently loaded.

    Caller must `disable` first when the model is hosted by a worker;
    otherwise the running process holds open file descriptors against
    the venv we're about to delete.
    """
    catalog_known = known_models()
    if model_id not in catalog_known and not is_pulled(model_id):
        raise OperationError(
            "model_not_found", f"unknown model {model_id!r}", status=404,
        )
    catalog_python_path = _catalog_python_path(model_id)
    with state.lock:
        initial = next(
            (s for s in state.workers if model_id in s.models or model_id in s.pending_loads), None,
        )
    python_path = (
        initial.python_path if initial is not None else catalog_python_path
    )

    # A malformed pulled entry with no interpreter cannot be loaded, so it
    # has no worker-operation key. Catalog removal still applies its own
    # filesystem confinement and transaction lock.
    if python_path is None:
        catalog_remove(model_id, purge=purge)
        _allow_director_model(state, model_id)
        return {"model_id": model_id, "removed": True, "purged": bool(purge)}

    while True:
        operation, claimed = claim_worker_operation(
            state,
            python_path=python_path,
            owner=f"admin-remove-{model_id}",
        )
        if not claimed:
            _wait_for_worker_operation(state, operation)
            # The completed operation may have replaced the catalog entry
            # with a different venv. Recompute before claiming a generation.
            python_path = _catalog_python_path(model_id) or python_path
            continue

        try:
            # Recheck only after owning the venv. A concurrent load that won
            # first is now visible and blocks deletion; a load that arrives
            # later waits until removal completes and then fails its catalog
            # revalidation rather than spawning from a deleted venv.
            refreshed_python_path = _catalog_python_path(model_id)
            if (
                refreshed_python_path is not None
                and refreshed_python_path != python_path
            ):
                python_path = refreshed_python_path
                continue
            with state.lock:
                live_host = next(
                    (
                        s for s in state.workers
                        if (model_id in s.models or model_id in s.pending_loads)
                        and _spec_may_hold_worker_resources(s)
                    ),
                    None,
                )
                live_shared_venv = next(
                    (
                        s for s in state.workers
                        if purge
                        and s.python_path == python_path
                        and _spec_may_hold_worker_resources(s)
                    ),
                    None,
                )
            if live_host is not None or live_shared_venv is not None:
                shared_detail = (
                    " or its shared environment is in use"
                    if live_host is None else ""
                )
                raise OperationError(
                    "model_loaded",
                    f"model {model_id!r} is currently loaded{shared_detail}; "
                    "disable the affected worker first",
                    status=409,
                )
            if not is_pulled(model_id):
                raise OperationError(
                    "model_not_found", f"unknown model {model_id!r}", status=404,
                )
            catalog_remove(model_id, purge=purge)
            _allow_director_model(state, model_id)
            return {
                "model_id": model_id,
                "removed": True,
                "purged": bool(purge),
            }
        finally:
            finish_worker_operation(state, operation)


def _restart_worker_inplace(
    spec: WorkerSpec,
    *,
    models: tuple[str, ...],
    device: str,
    log_hub: "Any | None" = None,
    stop_event: "threading.Event | None" = None,
) -> None:
    """Terminate + respawn one worker from an immutable model snapshot.

    Used by enable_model (joining a venv group) and disable_model
    (dropping a model from a multi-model worker). ``models`` is captured by
    the operation owner before the slow phase; a concurrent caller waits
    for that operation rather than changing this command plan. Reuses the
    spec's port and python_path. A replacement that reaches readiness
    resets the consecutive auto-restart failure budget.

    `log_hub` is forwarded to `spawn_worker` so a restart-in-place keeps
    piping the worker's stdout into the LogHub when telemetry is enabled
    (callers pass `state.log_hub`).
    """
    planned_models = tuple(models)
    _shutdown_workers([spec])
    with spec.process_lock:
        if spec.process is not None:
            raise OperationError(
                "worker_shutdown_incomplete",
                f"worker on port {spec.port} could not be fully released",
                status=503,
            )
    if stop_event is not None and stop_event.is_set():
        raise OperationError(
            "server_shutting_down",
            "server shutdown is in progress; worker restart cancelled",
            status=503,
        )
    spec.failure_count = 0
    spec.models = list(planned_models)
    try:
        _spawn_and_wait(
            spec, device=device, log_hub=log_hub, stop_event=stop_event,
        )
    except Exception:
        _cleanup_failed_worker_start(spec)
        if stop_event is not None and stop_event.is_set():
            raise OperationError(
                "server_shutting_down",
                "server shutdown is in progress; worker restart cancelled",
                status=503,
            ) from None
        raise
    spec.restart_count = 0
    spec.status = "running"


def _spawn_and_wait(
    spec: Any, *, device: str, log_hub: Any, stop_event: Any,
) -> None:
    """Spawn ``spec``'s worker and block until that exact generation is ready.

    The readiness wait uses ``server.worker_ready_timeout_seconds`` (the
    ``wait_for_ready`` default), the same budget as lazy load and the
    monitor restart. Callers own cleanup on failure.
    """
    spawn_worker(spec, device=device, log_hub=log_hub)
    wait_for_ready(
        port=spec.port,
        stop_event=stop_event,
        expected_nonce=spec.worker_nonce,
        worker=spec,
    )


def launch_job(
    body: Callable[..., Any],
    *,
    op_name: str,
    label: str,
    store: JobStore,
    **params: Any,
) -> Job:
    """Create a Job and run ``body(ctx, **params)`` in a daemon thread.

    ``label`` is the job's model_id field (the model or identifier it acts
    on). JobStore.shutdown joins the thread with a timeout on exit.
    """
    try:
        job = store.create(op_name, label)
    except JobStoreFullError as e:
        raise OperationError(
            "admin_job_capacity", str(e), status=503, retryable=True,
        ) from e
    except JobStoreShuttingDownError as e:
        raise OperationError(
            "server_shutting_down", str(e), status=503, retryable=True,
        ) from e
    thread = threading.Thread(
        target=run_job,
        args=(store, job, body),
        kwargs=params,
        daemon=True,
        name=f"muse-admin-{op_name}-{job.job_id}",
    )
    try:
        store.start_thread(job.job_id, thread)
    except JobStoreShuttingDownError as e:
        store.update(
            job.job_id,
            state="failed",
            error="admin job cancelled during server shutdown",
        )
        raise OperationError(
            "server_shutting_down", str(e), status=503, retryable=True,
        ) from e
    except Exception as e:  # noqa: BLE001
        store.update(
            job.job_id,
            state="failed",
            error="admin job thread could not be started",
        )
        raise OperationError(
            "admin_job_start_failed",
            "admin job thread could not be started",
            status=503,
            retryable=True,
        ) from e
    return job
