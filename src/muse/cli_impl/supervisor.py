"""`muse serve` supervisor: orchestrate workers + run gateway.

Responsibilities (v0.40.0+, lazy load):
  1. Read catalog at boot (only for validation, not for eager spawning).
  2. Construct a LoadDirector and hang it off SupervisorState.
  3. Stamp `unservable_reasons` for enabled catalog rows with stale artifact
     provenance, missing environments, or missing/excessive memory estimates.
  4. Start gateway immediately (zero workers initially). First request
     to a model triggers `LoadDirector.acquire`, which calls back into
     this module's `load_model_into_worker` to spawn the worker.
  5. On shutdown: SIGTERM workers (whatever was loaded by then), wait for
     exit.

A module-level SupervisorState singleton holds the worker list and shared
metadata. Admin endpoints (muse.admin.*) read and mutate the state under
its RLock; the auto-restart monitor reads `state.workers` directly. The
state is registered by `run_supervisor` and cleared on its way out.
"""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
import logging
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Callable

import httpx

from muse.cli_impl.serve_util import run_uvicorn, worker_ssl_context

from muse.cli_impl.idle_sweeper import IdleSweeper
from muse.cli_impl.queueing import CapacityNotifier, ConcurrencyGate
from muse.cli_impl.worker_identity import GENERATION_HEADER, generation_id
from muse.core import config
from muse.core.catalog_store import read_catalog_snapshot as _read_catalog
from muse.core.catalog import CatalogError, get_manifest, model_load_blocker

from muse.core.memory_probe import (
    CudaAvailability,
    auto_uses_cuda,
    available_capacity_gb,
    declared_device,
    optional_probe_gb,
    probe_method,
    resolve_memory_pool,
)
from muse.core.owned_process import (
    REAL_POPEN_TYPE,
    concrete_safe_id,
    kill_signal,
    observe_leader,
    reap_exited_leader,
    signal_isolated_group,
    signal_live_fallback_leader,
    supports_pinned_leader,
    uses_exact_handle_fallback,
    validated_isolated_group,
)
from muse.core.resource_registry import (
    ResourceProcessExited,
    ResourceRegistryError,
    prune_dead_resources,
    register_process,
    unregister_process,
)

from muse.observability.store import TelemetryStore, default_telemetry_db_path
from muse.observability.recorder import init_recorder, reset_recorder
from muse.observability.sampler import Sampler, VramTracker
from muse.observability.logs import LogHub

logger = logging.getLogger(__name__)

_SUPERVISOR_PID_ENV = "MUSE_SUPERVISOR_PID"
_WORKER_NONCE_ENV = "MUSE_WORKER_NONCE"
# Secrets a worker never needs. Workers run third-party model code
# (trust_remote_code models, arbitrary pip_extras), so the admin bearer
# token stays in the supervisor.
_WORKER_SECRET_ENV = config.SENSITIVE_ENV
_WORKER_LOG_READ_BYTES = 16 * 1024
_WORKER_LOG_LINE_BYTES = 64 * 1024
_WORKER_LOG_TRUNCATION = b"...[truncated]\n"
_OS_NAME = os.name
_REAL_POPEN_TYPE = REAL_POPEN_TYPE


@dataclass
class WorkerSpec:
    """Everything needed to spawn and supervise one worker subprocess.

    Fields mutated by the monitor thread (after startup):
      - process: replaced on restart
      - restart_count: consecutive unsuccessful restart attempts
        (caps at _MAX_RESTARTS); a successful ready replacement resets it
        (see _attempt_restart)
      - failure_count: consecutive unhealthy polls
      - last_spawn_at: time.monotonic() of most recent spawn (for backoff)
      - status: pending -> running -> unhealthy -> dead
    """
    models: list[str]
    python_path: str
    port: int
    device: str = "auto"
    # The GPU accounting pool this worker's models are placed on ("cuda" or
    # "cuda:<n>", see memory_probe.gpu_pools), or None for a CPU worker. The
    # child gets CUDA_VISIBLE_DEVICES=<that card's UUID>, kept across restarts.
    gpu_pool: str | None = None
    process: object = field(default=None)
    restart_count: int = 0
    failure_count: int = 0
    last_spawn_at: float = 0.0
    status: str = "pending"
    # True only when the monitor declared this spec dead because its restart
    # budget ran out. Other dead specs (retained after a teardown that could
    # not be proven, or a failed spawn) must never be revived.
    restart_exhausted: bool = False
    # Opaque token for the generation that owns an in-flight transition.
    # The waitable ownership record lives in SupervisorState; this marker
    # lets routing/monitor code cheaply exclude the spec during slow I/O.
    job_id: str | None = None
    # Opaque persistent ownership record used by `muse doctor resources`.
    # Normal shutdown still uses the in-memory Popen handle.
    resource_id: str | None = None
    # Older resource identities whose unregister step failed during an atomic
    # spawn replacement. Kept explicitly until bounded cleanup retries them.
    retained_resource_ids: list[str] = field(default_factory=list)
    # Exact POSIX process-group identity captured immediately after spawn.
    # The leader remains unreaped until a final group KILL has been delivered,
    # pinning this numeric identity against PID/PGID reuse.
    process_group_id: int | None = None
    process_group_released: bool = False
    # Per-generation readiness identity. A different service already bound to
    # the numeric port cannot satisfy this worker's health check.
    worker_nonce: str | None = None
    control_sequence: int = 0
    pending_loads: dict[str, int] = field(default_factory=dict)
    # Reader thread paired with exactly ``process`` when worker stdout is
    # piped into the observability LogHub. Kept so teardown can join it after
    # that exact child reaches EOF instead of abandoning a daemon thread.
    log_thread: threading.Thread | None = None
    # The pump retains its initial key even if models are added or removed in place.
    log_key: str | None = field(default=None, init=False, compare=False)
    # Serializes every observation, wait/reap, signal, replacement, and
    # cleanup of the exact Popen generation. Without this lock, the monitor
    # can reap a leader between shutdown's identity check and killpg(), making
    # the stored numeric PGID eligible for unrelated-process reuse.
    process_lock: Any = field(
        default_factory=threading.RLock,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True)
class WorkerShutdownResult:
    """Exact ownership outcome from one bounded bulk-worker teardown."""

    released: tuple[WorkerSpec, ...]
    retained: tuple[WorkerSpec, ...]

    @property
    def complete(self) -> bool:
        return not self.retained

    def retained_spec(self, spec: WorkerSpec) -> bool:
        return any(candidate is spec for candidate in self.retained)


@dataclass
class _WorkerShutdownTarget:
    spec: WorkerSpec
    process: Any
    pid: int | None
    process_group_id: int | None
    resource_id: str | None
    log_thread: threading.Thread | None
    retained_resource_ids: tuple[str, ...] = ()
    final_signal_delivered: bool = False
    leader_reaped: bool = False


@dataclass(frozen=True)
class WorkerOperation:
    """One exclusive worker transition for a shared Python environment.

    Workers that share ``python_path`` are restarted as a unit, so model
    list mutations for that environment must have exactly one owner.  The
    monotonically increasing generation makes ownership unambiguous even
    when an owner label (for example, an admin job id) is reused in tests.
    Waiters block on ``done`` outside ``SupervisorState.lock`` and then
    re-read catalog and worker state; they never modify an in-flight plan.
    """

    python_path: str
    generation: int
    owner: str
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def token(self) -> str:
        """Opaque marker stored on WorkerSpec for monitor exclusion."""
        return f"{self.owner}@{self.generation}"


@dataclass
class SupervisorState:
    """Runtime state shared across the supervisor and admin endpoints.

    `workers` is the live list of spawned WorkerSpec records. Admin
    operations (enable/disable) mutate it; the monitor thread reads it.
    Under lazy load, the LoadDirector also adds and removes WorkerSpec
    records via `load_model_into_worker` and `unload_model_from_worker`
    in `muse.admin.operations`.

    `device` is the supervisor-wide device flag (cuda/cpu/auto/mps).
    Admin-spawned workers inherit it unless their MANIFEST capability
    pins a specific device.

    `started_at` is monotonic seconds at supervisor boot; admin uptime
    queries can subtract this to report worker uptimes.

    `director` is the LoadDirector singleton. Populated by
    `run_supervisor` after construction; admin endpoints reach the
    director through `state.director`. None outside of a running
    supervisor (tests building bare states get a coherent default).

    `unservable_reasons` is a per-model-id map populated at boot by
    `validate_catalog_at_boot`. Maps model_id to a string explaining
    why the model cannot be served (no memory data, exceeds device
    capacity, etc). The gateway short-circuits 503 for these models
    before calling `director.acquire`; `/v1/models` surfaces the
    reason to clients.

    `lock` is a reentrant lock guarding all mutations of `workers`,
    `unservable_reasons`, and the worker-operation registry. Slow worker I/O
    runs outside it while per-venv operation Events provide serialization.

    `stop_event` is the supervisor-wide shutdown signal. Set as soon as
    Uvicorn receives SIGINT / SIGTERM (and again in `run_supervisor`'s
    cleanup); consumed by readiness waits, the auto-restart monitor, and
    the idle sweeper so a single Ctrl+C unblocks every supervisor-owned
    thread at once.
    A bare default state (e.g. one returned by `get_supervisor_state`
    when nothing is registered) gets a fresh Event so admin or test
    code that touches `state.stop_event` doesn't crash on None.

    `idle_sweeper` and `idle_sweeper_thread` hold the v0.40.1 idle-
    timeout sweeper after `run_supervisor` boots it. Exposed on the
    state so tests can introspect the sweeper and so future admin
    endpoints can read its tick metadata without a module-level
    singleton lookup.
    """
    workers: list[WorkerSpec] = field(default_factory=list)
    device: str = "auto"
    started_at: float = field(default_factory=time.monotonic)
    director: "Any | None" = None
    unservable_reasons: dict[str, str] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    stop_event: threading.Event = field(default_factory=threading.Event)
    monitor_thread: "threading.Thread | None" = None
    idle_sweeper: "IdleSweeper | None" = None
    idle_sweeper_thread: "threading.Thread | None" = None
    auto_reload_thread: "threading.Thread | None" = None
    reload_requested: bool = False
    # Observability. Both are None unless `telemetry.enabled` is
    # true, in which case `_init_telemetry` populates them during
    # `run_supervisor` boot, before the gateway is built, so the mounted
    # dashboard router can read them. `telemetry_store` is the sqlite-backed
    # TelemetryStore; `log_hub` is the per-model ring-buffer log fan-out that
    # `spawn_worker` pipes each worker's stdout into.
    telemetry_store: "Any | None" = None
    log_hub: "Any | None" = None
    telemetry_recorder: "Any | None" = None
    telemetry_sampler: "Any | None" = None
    telemetry_vram_tracker: "Any | None" = None
    telemetry_prune_thread: "threading.Thread | None" = None
    # Persistent identity of this exact supervisor process. Retained along
    # with the singleton when any subordinate cleanup fails, so a later
    # repair/retry path never loses the ownership record.
    supervisor_resource_id: str | None = None
    # #319 same-model cold-load coalescing. model_id -> asyncio.Future
    # gate. The FIRST request for a cold model becomes the loader (dispatches
    # one off-loop director.acquire); concurrent requests for the SAME model
    # await the gate on the event loop (no thread), so only one thread parks
    # per model-load instead of N-1. Touched ONLY from the gateway's single
    # event loop, so a plain dict is safe (the loader election is await-free).
    cold_load_gates: dict = field(default_factory=dict)
    # Request queueing (spec 2026-07-08). `concurrency_gate` enforces the
    # per-model concurrency cap with FIFO waiters kept ON the event loop;
    # `capacity_notifier` broadcasts "capacity may have freed" from the
    # LoadDirector's release/eviction paths so gateway capacity-waiters wake
    # and re-decide. Both are default-constructed so a bare test state gets
    # real, usable primitives; run_supervisor wires
    # director.capacity_listener -> capacity_notifier.notify.
    concurrency_gate: ConcurrencyGate = field(default_factory=ConcurrencyGate)
    capacity_notifier: CapacityNotifier = field(default_factory=CapacityNotifier)
    # Exclusive worker transitions keyed by per-model venv Python path.
    # Admin enable/disable, director load/unload, removal, and monitor
    # restart all share this registry.  Entries are waitable and removed by
    # their owner in a finally block; generations remain so stale completion
    # cannot be mistaken for a later transition with the same owner label.
    worker_operations: dict[str, WorkerOperation] = field(default_factory=dict)
    worker_operation_generations: dict[str, int] = field(default_factory=dict)
    job_store: Any | None = None
    load_executor: Any | None = None
    # Claims shared with other GPU programs (server.gpu_claims), else None.
    gpu_share: Any | None = None
    gpu_share_thread: "threading.Thread | None" = None


def claim_worker_operation(
    state: SupervisorState, *, python_path: str, owner: str,
) -> tuple[WorkerOperation, bool]:
    """Return the current operation or atomically create a new generation.

    The boolean is true only for the caller that owns the new record.  This
    function acquires ``state.lock`` itself; callers already holding the
    state's reentrant lock may use it without opening a check/claim window.
    """
    with state.lock:
        current = state.worker_operations.get(python_path)
        if current is not None:
            return current, False
        generation = state.worker_operation_generations.get(python_path, 0) + 1
        state.worker_operation_generations[python_path] = generation
        operation = WorkerOperation(
            python_path=python_path,
            generation=generation,
            owner=owner,
        )
        state.worker_operations[python_path] = operation
        return operation, True


def finish_worker_operation(
    state: SupervisorState, operation: WorkerOperation,
) -> None:
    """Release exactly ``operation`` and wake every waiter.

    Identity, rather than owner text or generation alone, prevents a stale
    owner's cleanup from deleting a later operation record.
    """
    with state.lock:
        if state.worker_operations.get(operation.python_path) is operation:
            state.worker_operations.pop(operation.python_path, None)
        operation.done.set()


# Module-level singleton; admin routes reach this through
# get_supervisor_state. Tests build their own SupervisorState instances
# and either set it via set_supervisor_state or pass it directly.
_state: "SupervisorState | None" = None


def get_supervisor_state() -> SupervisorState:
    """Return the active SupervisorState, or an empty sentinel.

    The sentinel is fresh on every call when nothing is set; this means
    admin endpoints loaded outside a running supervisor (e.g. unit tests
    spinning up the gateway in isolation) get a coherent empty state
    instead of a None that crashes the routes.
    """
    return _state if _state is not None else SupervisorState()


def set_supervisor_state(state: SupervisorState) -> None:
    """Register a SupervisorState as the active singleton."""
    global _state
    _state = state


def clear_supervisor_state() -> None:
    """Test hook + supervisor shutdown: drop the active singleton."""
    global _state
    _state = None


_concrete_worker_id = concrete_safe_id


def _validated_worker_process_group(
    proc: Any, *, new_session: bool = False,
) -> int | None:
    """Capture the child's isolated POSIX group immediately after spawn.

    ``new_session`` states that ``proc`` was started with
    ``start_new_session=True`` (see ``validated_isolated_group``).
    """
    return validated_isolated_group(
        _concrete_worker_id(getattr(proc, "pid", None)),
        os_name=_OS_NAME,
        label="worker",
        new_session=new_session,
    )


def _publish_worker_log(hub: "Any", model_id: str, raw: bytes) -> None:
    """Decode and publish one already-bounded worker log record."""
    line = raw.decode("utf-8", errors="replace")
    hub.append(model_id, line)
    print(f"[{model_id}] {line}", end="", flush=True)


def _pump_worker_logs(proc: "Any", model_id: str, hub: "Any") -> None:
    """Drain one worker pipe without ever retaining an unbounded line.

    The reader thread exclusively owns ``proc.stdout`` including its close.
    Shutdown never closes a buffered/text wrapper from another thread (which
    can block on the reader's internal lock). Fixed-size binary reads plus a
    fixed-size partial-line buffer bound memory before LogHub sees the text.
    """
    stream = getattr(proc, "stdout", None)
    if stream is None:
        return
    pending = bytearray()
    discarding_long_line = False
    try:
        while True:
            chunk = stream.read(_WORKER_LOG_READ_BYTES)
            if not chunk:
                break
            data = (
                chunk.encode("utf-8", errors="replace")
                if isinstance(chunk, str)
                else bytes(chunk)
            )
            cursor = 0
            while cursor < len(data):
                if discarding_long_line:
                    newline = data.find(b"\n", cursor)
                    if newline < 0:
                        break
                    cursor = newline + 1
                    discarding_long_line = False
                    continue

                newline = data.find(b"\n", cursor)
                end = newline + 1 if newline >= 0 else len(data)
                segment = data[cursor:end]
                if len(pending) + len(segment) <= _WORKER_LOG_LINE_BYTES:
                    pending.extend(segment)
                else:
                    prefix_limit = max(
                        0,
                        _WORKER_LOG_LINE_BYTES - len(_WORKER_LOG_TRUNCATION),
                    )
                    if len(pending) > prefix_limit:
                        del pending[prefix_limit:]
                    take = max(0, prefix_limit - len(pending))
                    pending.extend(segment[:take])
                    pending.extend(
                        _WORKER_LOG_TRUNCATION[
                            : _WORKER_LOG_LINE_BYTES - len(pending)
                        ]
                    )
                    _publish_worker_log(hub, model_id, bytes(pending))
                    pending.clear()
                    if newline < 0:
                        discarding_long_line = True

                cursor = end
                if newline >= 0 and not discarding_long_line:
                    if pending:
                        _publish_worker_log(hub, model_id, bytes(pending))
                        pending.clear()
            # A discarded overlong record remains discarded until a later
            # fixed-size chunk contains its newline.
        if pending and not discarding_long_line:
            _publish_worker_log(hub, model_id, bytes(pending))
    except Exception:
        logger.warning("log pump for %r stopped", model_id, exc_info=True)
    finally:
        try:
            stream.close()
        except Exception:  # noqa: BLE001
            logger.debug("could not close log pipe for %r", model_id, exc_info=True)


def spawn_worker(spec: WorkerSpec, *, device: str, log_hub: "Any | None" = None) -> None:
    """Start a worker subprocess using its venv's Python.

    Persists `device` onto the spec so the monitor thread can respawn
    with the same settings on restart. Records last_spawn_at for the
    backoff timer in _attempt_restart.

    When `log_hub` is given (telemetry enabled), the worker's stdout is
    piped and a daemon thread pumps each line into the hub via
    `_pump_worker_logs`, keyed by the worker's first model id (lazy-load
    spawns one model per worker, so this is the common case; a
    multi-model worker's logs are attributed to `spec.models[0]` only).
    Every worker receives the supervisor PID for its parent-death watchdog.
    On POSIX it also gets a new session, keeping terminal signals directed at
    the supervisor; the supervisor remains responsible for orderly worker
    teardown and can signal the whole worker process group if needed.
    """
    with spec.process_lock:
        if spec.process is not None:
            raise RuntimeError(
                f"worker on port {spec.port} still owns a prior process generation"
            )
        if spec.log_thread is not None:
            try:
                spec.log_thread.join(timeout=0)
            except RuntimeError:
                pass
            if spec.log_thread.is_alive() is True:
                raise RuntimeError(
                    f"worker on port {spec.port} still owns a prior log reader"
                )
            spec.log_thread = None
        if spec.retained_resource_ids:
            raise RuntimeError(
                f"worker on port {spec.port} still owns superseded "
                "resource records"
            )

        spec.pending_loads.clear()  # prior generation has been reaped
        spec.device = device
        cmd = [
            spec.python_path, "-m", "muse.cli", "_worker",
            "--host", "127.0.0.1",
            "--port", str(spec.port),
            "--device", device,
        ]
        for m in spec.models:
            cmd.extend(["--model", m])
        logger.info("spawning worker: %s", " ".join(cmd))
        child_env = os.environ.copy()
        for name in _WORKER_SECRET_ENV:
            child_env.pop(name, None)
        child_env[_SUPERVISOR_PID_ENV] = str(os.getpid())
        worker_nonce = secrets.token_urlsafe(32)
        child_env[_WORKER_NONCE_ENV] = worker_nonce
        if spec.gpu_pool is not None:
            from muse.core.memory_probe import gpu_child_env
            gpu_child_env(child_env, spec.gpu_pool)
        popen_kwargs: dict[str, Any] = {
            "env": child_env,
            "start_new_session": os.name == "posix",
        }
        if log_hub is not None:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=0, **popen_kwargs,
            )
            spec.process = proc
            spec.worker_nonce = worker_nonce
            spec.process_group_released = False
            spec.process_group_id = _validated_worker_process_group(
                proc, new_session=popen_kwargs["start_new_session"] is True,
            )
            model_id = spec.models[0] if spec.models else "worker"
            spec.log_key = model_id
            log_thread = threading.Thread(
                target=_pump_worker_logs, args=(proc, model_id, log_hub),
                daemon=True, name=f"muse-logpump-{spec.port}",
            )
            spec.log_thread = log_thread
            try:
                log_thread.start()
            except BaseException:
                # The RLock permits the exact cleanup helper to reuse the same
                # identity boundary without exposing a half-started child.
                _shutdown_workers([spec])
                raise
        else:
            proc = subprocess.Popen(cmd, **popen_kwargs)
            spec.process = proc
            spec.worker_nonce = worker_nonce
            spec.process_group_released = False
            spec.process_group_id = _validated_worker_process_group(
                proc, new_session=popen_kwargs["start_new_session"] is True,
            )
            spec.log_thread = None
        previous_resource_id = spec.resource_id
        registration_error: Exception | None = None
        try:
            next_resource_id = register_process(
                kind="worker",
                pid=int(proc.pid),
                owner_pid=os.getpid(),
                port=spec.port,
                models=spec.models,
            )
        except ResourceProcessExited as exc:
            # The worker exited before its identity could be read. Only when
            # the exact owned handle agrees is there nothing to persist: keep
            # the generation so readiness reports the exit and teardown
            # drains and reaps it, instead of a misleading registry failure.
            if _worker_process_state_locked(spec, proc) is not False:
                registration_error = exc
            # No new record supersedes the prior one, so it stays attached
            # and is released with this generation's teardown.
            next_resource_id = previous_resource_id
        except (ResourceRegistryError, TypeError, ValueError) as exc:
            registration_error = exc
        if registration_error is not None:
            # Never return a child that post-crash repair cannot identify.
            # Detach the previous generation's record before reusing the
            # exact-Popen shutdown helper so rollback cannot unregister it.
            spec.resource_id = None
            _shutdown_workers([spec])
            # The old persistent record remains owned regardless of whether
            # the unregistered new generation exited. Reattach it so a
            # retained new Popen never causes the prior registry identity to
            # disappear from in-memory cleanup state.
            if spec.resource_id is None:
                spec.resource_id = previous_resource_id
            if spec.process is None:
                detail = "the new process was rolled back"
            else:
                detail = "the new process remains retained for supervisor cleanup"
            raise ResourceRegistryError(
                f"worker on port {spec.port} could not be persisted; "
                f"{detail}"
            ) from registration_error
        spec.resource_id = next_resource_id
        if (
            next_resource_id is not None
            and previous_resource_id is not None
            and next_resource_id != previous_resource_id
        ):
            try:
                unregister_process(previous_resource_id)
            except ResourceRegistryError:
                logger.warning("could not remove superseded worker resource record")
                if previous_resource_id not in spec.retained_resource_ids:
                    spec.retained_resource_ids.append(previous_resource_id)
        spec.last_spawn_at = time.monotonic()


class WorkerIdentityError(RuntimeError):
    """A listener on the assigned port is not the expected worker generation."""


def _supports_pinned_worker_leader(
    proc: Any, pid: int | None, process_group_id: int | None,
) -> bool:
    """Whether this exact real POSIX group identity can be pinned.

    Pinned means the leader's exit is observable without reaping it:
    ``waitid(WNOWAIT)``, or psutil zombie status where waitid is missing.
    """
    return supports_pinned_leader(proc, pid, process_group_id, os_name=_OS_NAME)


def _worker_process_state_locked(
    spec: WorkerSpec, proc: Any, *, may_reap: bool = True,
) -> bool | None:
    """Return True alive, False exited, or None when identity is ambiguous.

    Real isolated POSIX leaders are observed without reaping (WNOWAIT, or
    psutil zombie status where waitid is missing), never ``poll()``;
    retaining the zombie pins PID==PGID until teardown sends its final group
    signal. The caller holds ``spec.process_lock``. ``may_reap=False`` is for
    callers that own nothing (status routes): an unpinnable real child is
    then never polled and reads as ambiguous (None).
    """
    if spec.process is not proc:
        return None
    pid = _concrete_worker_id(getattr(proc, "pid", None))
    if pid is None:
        return None
    if type(getattr(proc, "returncode", None)) is int:
        return False
    # A real worker is spawned into a new session. If its PID==PGID could not
    # be validated and stored at spawn, polling could reap the leader and
    # make that unknown numeric group reusable before descendants are
    # drained, so observe_leader retains ownership and fails closed instead.
    # Without WNOWAIT (macOS before Python 3.13) a validated leader is still
    # pinned, via psutil zombie status; only an unvalidated group (or no
    # psutil) polls the exact handle under this lock instead.
    return observe_leader(
        proc,
        pid,
        pinned=_supports_pinned_worker_leader(proc, pid, spec.process_group_id),
        os_name=_OS_NAME,
        label="worker",
        process_group=spec.process_group_id,
        may_reap=may_reap,
    )


def _require_worker_generation_alive(spec: WorkerSpec, proc: Any) -> None:
    with spec.process_lock:
        if spec.process is not proc:
            raise WorkerIdentityError(
                f"worker on port {spec.port} changed process generation during startup"
            )
        state = _worker_process_state_locked(spec, proc)
    if state is False:
        raise RuntimeError(
            f"worker process on port {spec.port} exited before readiness"
        )
    if state is not True:
        raise WorkerIdentityError(
            f"could not verify worker process identity on port {spec.port}"
        )


def worker_ready_timeout_seconds() -> float:
    """Seconds a spawned worker may take to pass /health.

    One setting (`server.worker_ready_timeout_seconds`) bounds every
    readiness wait: lazy load, admin enable/restart and monitor restart.
    """
    return float(config.get("server.worker_ready_timeout_seconds"))


def wait_for_ready(
    *, port: int, timeout: float | None = None, poll_interval: float = 0.5,
    stop_event: "threading.Event | None" = None,
    expected_nonce: str | None = None,
    worker: WorkerSpec | None = None,
) -> None:
    """Block until http://127.0.0.1:<port>/health returns 200, or timeout.

    `timeout` defaults to `worker_ready_timeout_seconds()`.
    Raises TimeoutError if the worker never becomes ready. If `stop_event`
    is supplied, shutdown aborts the wait promptly instead of leaving an
    executor thread parked for the full model-load timeout.
    """
    if timeout is None:
        timeout = worker_ready_timeout_seconds()
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    last_err: Exception | None = None
    expected_process = None
    if worker is not None:
        with worker.process_lock:
            expected_process = worker.process
        if expected_process is None:
            raise WorkerIdentityError(
                f"worker on port {port} has no process generation to verify"
            )
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("worker startup cancelled: supervisor shutdown requested")
        if worker is not None:
            _require_worker_generation_alive(worker, expected_process)
        try:
            r = httpx.get(url, timeout=2.0, trust_env=False, verify=worker_ssl_context())
            if r.status_code == 200:
                if worker is not None:
                    _require_worker_generation_alive(worker, expected_process)
                if expected_nonce is not None:
                    observed_nonce = r.headers.get(GENERATION_HEADER)
                    if observed_nonce != generation_id(expected_nonce):
                        raise WorkerIdentityError(
                            f"port {port} is occupied by a stale or unrelated "
                            "service (worker readiness nonce mismatch)"
                        )
                return
        except httpx.HTTPError as e:
            last_err = e
        if stop_event is not None:
            if stop_event.wait(poll_interval):
                raise RuntimeError(
                    "worker startup cancelled: supervisor shutdown requested"
                )
        else:
            time.sleep(poll_interval)
    raise TimeoutError(
        f"worker on port {port} did not become ready within {timeout}s "
        f"(last error: {last_err})"
    )


def check_worker_health(
    *, port: int, timeout: float = 2.0,
    expected_nonce: str | None = None,
) -> bool:
    """Single /health poll. Returns True iff the worker responds 200.

    Swallows all httpx errors; they indicate "unhealthy" for our purposes.
    Used by the monitor thread's periodic liveness check.
    """
    try:
        r = httpx.get(
            f"http://127.0.0.1:{port}/health", timeout=timeout,
            trust_env=False, verify=worker_ssl_context(),
        )
        return bool(
            r.status_code == 200
            and (
                expected_nonce is None
                or r.headers.get(GENERATION_HEADER) == generation_id(expected_nonce)
            )
        )
    except httpx.HTTPError:
        return False


# Monitor defaults (module constants; not CLI-configurable in this iteration)
_MONITOR_INTERVAL = 5.0
_FAILURE_THRESHOLD = 3
_MAX_RESTARTS = 10
_BACKOFF_CAP = 30.0  # seconds
_BACKOFF_BASE = 1.0


def _attempt_restart(
    spec: WorkerSpec,
    *,
    stop_event: "threading.Event",
    max_restarts: int = _MAX_RESTARTS,
    backoff_base: float = _BACKOFF_BASE,
    backoff_cap: float = _BACKOFF_CAP,
    ready_timeout: float | None = None,
    log_hub: "Any | None" = None,
) -> None:
    """Terminate existing process if alive, wait backoff, respawn.

    Mutates spec.process, spec.restart_count, spec.failure_count, spec.status.
    Marks spec.status = "dead" if restart_count reaches max_restarts.
    Returns early if stop_event fires during backoff.

    restart_count counts consecutive unsuccessful restart attempts, matching
    the documented budget: the failure branch increments it, while a
    replacement that reaches readiness resets it to zero.

    `ready_timeout` defaults to `worker_ready_timeout_seconds()`, the same
    budget the original load had: a model that loads in 60-120s must not be
    killed by its own restart.

    `log_hub` is forwarded to `spawn_worker` so a respawned worker keeps
    piping its stdout into the LogHub when telemetry is enabled (mirrors
    the admin `_restart_worker_inplace` path in `muse.admin.operations`).
    """
    if spec.restart_count >= max_restarts:
        logger.error(
            "worker on port %d: exhausted %d restart attempts; marking dead",
            spec.port, max_restarts,
        )
        spec.status = "dead"
        spec.restart_exhausted = True
        return

    # Exponential backoff, capped
    backoff = min(backoff_base * (2 ** spec.restart_count), backoff_cap)
    logger.warning(
        "worker on port %d: restart attempt %d after %.1fs backoff",
        spec.port, spec.restart_count + 1, backoff,
    )
    # wait() returns True if event was set during the wait (skip restart)
    if stop_event.wait(backoff):
        return

    # Retire the exact previous generation before spawning its replacement.
    # This also reaps an already-exited child and drains its log reader.  A
    # teardown that cannot prove ownership/exited state deliberately retains
    # the handle, causing spawn_worker to fail closed rather than overwrite a
    # process identity that another thread could later signal by stale PID.
    with spec.process_lock:
        has_previous_generation = spec.process is not None
    if has_previous_generation:
        _shutdown_workers([spec], grace=3.0)

    # Respawn. restart_count bumps ONLY on failure below (see docstring):
    # a successful respawn must not count toward the unsuccessful-attempts
    # budget, else a worker that flaps and cleanly recovers many times
    # over its lifetime would eventually be marked dead despite never
    # having a run of consecutive failures.
    try:
        spawn_worker(spec, device=spec.device, log_hub=log_hub)
        wait_for_ready(
            port=spec.port,
            timeout=(
                ready_timeout if ready_timeout is not None
                else worker_ready_timeout_seconds()
            ),
            stop_event=stop_event,
            expected_nonce=spec.worker_nonce,
            worker=spec,
        )
        spec.failure_count = 0
        spec.restart_count = 0
        spec.status = "running"
        logger.info("worker on port %d: successfully restarted", spec.port)
    except (subprocess.SubprocessError, TimeoutError, OSError, RuntimeError) as e:
        # OSError covers FileNotFoundError / PermissionError from Popen when
        # the venv python is missing or non-executable (e.g. the venv was
        # deleted, or its python symlink broke on a system upgrade). Without
        # catching it, the exception escapes _monitor_workers and kills the
        # monitor daemon thread, silently disabling health-monitoring and
        # auto-restart for ALL workers.
        logger.error("worker on port %d: restart failed: %s", spec.port, e)
        _shutdown_workers([spec])
        spec.restart_count += 1
        spec.status = "unhealthy"


def _reconcile_dead_worker(state: "SupervisorState", spec: WorkerSpec) -> None:
    """Tell the director a worker is gone for good (the monitor gave up).

    Without this the director keeps the dead worker's LoadEntry and every
    request is forwarded to a closed port (502) indefinitely.
    """
    director = getattr(state, "director", None)
    forget = getattr(director, "forget_worker", None)
    if forget is None:
        return
    with spec.process_lock:
        released = spec.process is None
    try:
        forget(list(spec.models), worker_port=spec.port, process_released=released)
    except Exception:  # noqa: BLE001
        logger.warning(
            "could not reconcile dead worker on port %d with the director",
            spec.port, exc_info=True,
        )


def _adopt_restarted_worker(state: "SupervisorState", spec: WorkerSpec) -> None:
    """Account a restarted worker whose models the director no longer tracks.

    Normally a no-op (the director kept its entries through the restart);
    it matters for a worker revived after being declared dead. A model whose
    entry was kept blocked because the dead generation could not be
    released is settled instead: this restart proved it released.
    """
    director = getattr(state, "director", None)
    adopt = getattr(director, "adopt_worker", None)
    loaded = getattr(director, "loaded", None)
    if adopt is None or not isinstance(loaded, dict):
        return
    settle = getattr(director, "settle_restarted_worker", None)
    for model_id in list(spec.models):
        with director.lock:
            tracked = model_id in loaded
        if tracked:
            if settle is not None:
                try:
                    settle(model_id, worker_port=spec.port)
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "could not settle restarted worker %r on port %d",
                        model_id, spec.port, exc_info=True,
                    )
            continue
        try:
            manifest = backfill_manifest_memory(
                get_manifest(model_id), model_id, supervisor_device=state.device,
            )
            adopt(model_id, worker_port=spec.port, manifest=manifest, pool=spec.gpu_pool)
        except Exception:  # noqa: BLE001
            logger.warning(
                "could not account restarted worker %r on port %d",
                model_id, spec.port, exc_info=True,
            )


def revive_worker(state: "SupervisorState", spec: WorkerSpec) -> bool:
    """Give a dead or process-less spec a fresh restart budget.

    For the admin restart route: the spec goes back to "unhealthy" with
    ``restart_count`` reset, and the monitor respawns it on its next tick
    (its director entry is re-created once it is ready). Returns False,
    changing nothing, when the spec is no longer tracked, an operation
    owns it, it still has a live process (signal that one instead), or it
    is dead for any reason other than the monitor exhausting its restart
    budget: a spec retained dead after an unproven teardown or a failed
    spawn stays dead unless no director is bound.

    (The monitor's give-up removes the spec's models from
    ``director.loaded`` when its process was released, so "every model is
    still loaded" cannot identify a revivable spec; ``restart_exhausted``
    does.)
    """
    with state.lock:
        if not any(item is spec for item in state.workers):
            return False
        if spec.job_id is not None:
            return False
        with spec.process_lock:
            has_process = spec.process is not None
        if spec.status != "dead" and has_process:
            return False
        if (
            spec.status == "dead"
            and not spec.restart_exhausted
            and getattr(state, "director", None) is not None
        ):
            return False
        spec.restart_exhausted = False
        spec.status = "unhealthy"
        spec.restart_count = 0
        spec.failure_count = _FAILURE_THRESHOLD
        return True


def _monitor_workers(
    specs: list[WorkerSpec],
    stop_event: "threading.Event",
    *,
    interval: float = _MONITOR_INTERVAL,
    failure_threshold: int = _FAILURE_THRESHOLD,
    max_restarts: int = _MAX_RESTARTS,
    state: "SupervisorState | None" = None,
) -> None:
    """Poll each worker; restart after `failure_threshold` consecutive failures.

    Exits when stop_event is set. Called from the monitor daemon thread
    started by run_supervisor.

    Concurrency: `specs` is the live `state.workers` list shared with
    admin operations (enable/disable) that may call `state.workers.remove`
    under `state.lock` while the monitor is iterating. To avoid
    `RuntimeError: list changed size during iteration`, we snapshot the
    list at the top of each poll tick with `list(specs)`. The snapshot
    holds a reference to each WorkerSpec (not a copy), so in-place
    mutations to spec fields (status, failure_count, etc.) are visible
    to both the monitor and admin operations without extra coordination.
    A spec removed from `state.workers` during the tick may still be
    referenced by the snapshot. Immediately before restart, the monitor
    atomically rechecks identity membership and claims the same per-venv
    operation registry used by admin/director transitions, so it never
    restarts a removed spec or overlaps another owner.

    `state`, when given, is read for its `log_hub` attribute at EACH
    restart (not captured once at thread-start time), so a restart still
    forwards the live LogHub even though the monitor thread is started
    before `_init_telemetry` populates `state.log_hub` during supervisor
    boot. Optional (defaults to None) so existing callers that invoke
    this with just `(specs, stop_event)` keep today's behavior (no log
    piping on restart) unchanged.
    """
    while not stop_event.is_set():
        for spec in list(specs):  # snapshot: safe against concurrent remove()
            if stop_event.is_set():
                return
            if spec.status == "dead":
                continue

            # Skip specs in the middle of an admin- or director-driven
            # transition. job_id is set when an in-flight operation has
            # claimed the spec (enable_model, load_model_into_worker,
            # restart-in-place). The owning operation is responsible for
            # the spawn / readiness wait; the monitor must not race it
            # by polling /health (which fails until the worker binds the
            # port) and triggering a duplicate restart. The owning op
            # clears job_id on success or marks the spec dead on failure.
            if spec.job_id is not None:
                continue

            # Poll/reap the exact process generation under its identity lock.
            # Teardown and admin signaling use the same lock, so no thread can
            # retain a numeric PID/PGID after this poll makes it reusable.
            with spec.process_lock:
                observed_process = spec.process
                if observed_process is None:
                    process_exited = True
                    returncode: Any = None
                else:
                    process_state = _worker_process_state_locked(
                        spec, observed_process,
                    )
                    process_exited = process_state is not True
                    observed_returncode = getattr(
                        observed_process, "returncode", None,
                    )
                    returncode = (
                        observed_returncode
                        if type(observed_returncode) is int
                        else None
                    )

            if process_exited:
                logger.warning(
                    "worker on port %d: process exited with code %s",
                    spec.port, returncode,
                )
                with spec.process_lock:
                    if spec.process is not observed_process:
                        continue
                spec.failure_count = failure_threshold
            else:
                healthy = check_worker_health(
                    port=spec.port,
                    expected_nonce=spec.worker_nonce,
                )
                with spec.process_lock:
                    if spec.process is not observed_process:
                        continue
                if healthy:
                    spec.failure_count = 0
                    spec.restart_count = 0
                    spec.status = "running"
                    continue
                spec.failure_count += 1
                if spec.status == "running":
                    spec.status = "unhealthy"
                logger.info(
                    "worker on port %d: unhealthy (%d/%d consecutive failures)",
                    spec.port, spec.failure_count, failure_threshold,
                )

            if spec.failure_count >= failure_threshold:
                operation: WorkerOperation | None = None
                if state is not None:
                    # Re-check membership + ownership and claim the venv in
                    # one lock hold.  An admin operation may have started
                    # after the earlier job_id check; without this atomic
                    # claim the monitor could restart from a stale model
                    # list while that operation restarts or removes it.
                    with state.lock:
                        still_tracked = any(item is spec for item in specs)
                        if not still_tracked or spec.job_id is not None:
                            continue
                        operation, claimed = claim_worker_operation(
                            state,
                            python_path=spec.python_path,
                            owner=f"monitor-restart-{spec.port}",
                        )
                        if not claimed:
                            continue
                        spec.job_id = operation.token
                try:
                    _attempt_restart(
                        spec, stop_event=stop_event,
                        max_restarts=max_restarts,
                        log_hub=getattr(state, "log_hub", None),
                    )
                    if state is not None and not stop_event.is_set():
                        if spec.status == "dead":
                            _reconcile_dead_worker(state, spec)
                        elif spec.status == "running":
                            _adopt_restarted_worker(state, spec)
                finally:
                    if operation is not None:
                        with state.lock:
                            if spec.job_id == operation.token:
                                spec.job_id = None
                        finish_worker_operation(state, operation)

        # Sleep with early-exit if stop_event fires
        if stop_event.wait(interval):
            return


def _signal_worker_process(spec: WorkerSpec, proc: Any, sig: signal.Signals) -> bool:
    """Signal one proven-live worker generation (the admin restart route).

    The caller holds ``spec.process_lock``. Liveness comes from
    ``_worker_process_state_locked``, which never reaps: a real isolated
    leader is observed without reaping (WNOWAIT, or psutil zombie status
    where waitid is missing), so its PID==PGID stays pinned and the
    later teardown can still signal and drain the group. (``poll()`` here
    used to reap a just-exited leader, after which teardown refused the
    group signal, the spec was retained, and no replacement could spawn.)
    Without WNOWAIT a validated leader is pinned via psutil zombie status;
    only an unpinnable child falls back to polling the exact handle under
    the lock, signalling just a leader that poll has seen unreaped.
    Ambiguous or exited generations fail closed.

    Returns whether a signal was sent.
    """
    if _worker_process_state_locked(spec, proc) is not True:
        return False
    pid = _concrete_worker_id(getattr(proc, "pid", None))
    if _supports_pinned_worker_leader(proc, pid, spec.process_group_id):
        return signal_isolated_group(
            pid, spec.process_group_id, sig, label="worker", pinned=True,
        )
    if uses_exact_handle_fallback(proc, pid, spec.process_group_id, os_name=_OS_NAME):
        # Unpinnable without WNOWAIT: the poll above saw it unreaped.
        return signal_live_fallback_leader(
            proc, pid, spec.process_group_id, sig, label="worker",
        )
    # No validated group (a test double, or not POSIX): only the exact child.
    proc.terminate()
    return True


def _signal_worker_target(
    target: _WorkerShutdownTarget,
    sig: signal.Signals,
    *,
    force: bool,
) -> bool:
    """Signal one still-owned target without surrendering its group identity."""
    spec = target.spec
    proc = target.process
    with spec.process_lock:
        if spec.process is not proc:
            return False
        if spec.process_group_released:
            target.final_signal_delivered = True
            return True

        state = _worker_process_state_locked(spec, proc)
        pinned_group = _supports_pinned_worker_leader(
            proc, target.pid, target.process_group_id,
        )
        if pinned_group:
            if type(getattr(proc, "returncode", None)) is int:
                logger.error(
                    "refusing worker process-group signal after leader %r "
                    "was already reaped",
                    target.pid,
                )
                return False
            if state is None:
                return False
            # Once the leader is observable as a zombie, PID==PGID remains
            # pinned but the group can still contain live descendants. TERM
            # is unnecessary at that point, while the final KILL is mandatory
            # before the exact leader is reaped and the numeric PGID can be
            # reused by the OS.
            if not force and state is not True:
                return state is False
            # With the unreaped PID==PGID leader still pinning identity,
            # ESRCH/EPERM (macOS: every member is a zombie) proves there are
            # no signalable members left.
            delivered = signal_isolated_group(
                target.pid, target.process_group_id, sig, label="worker",
                pinned=True,
            )
            if delivered and force:
                target.final_signal_delivered = True
            return delivered

        if state is False:
            # Exact-child fallback has no separately owned group to drain.
            if force:
                target.final_signal_delivered = True
            return True
        if state is not True:
            return False
        if uses_exact_handle_fallback(
            proc, target.pid, target.process_group_id, os_name=_OS_NAME,
        ):
            # Unpinnable without WNOWAIT: the poll above saw the leader
            # unreaped under the lock, so any validated group is still held.
            delivered = signal_live_fallback_leader(
                proc, target.pid, target.process_group_id, sig, label="worker",
            )
            if delivered and force:
                target.final_signal_delivered = True
            return delivered
        try:
            if force:
                proc.kill()
                target.final_signal_delivered = True
            else:
                proc.terminate()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "could not signal exact worker process %s: %s", target.pid, exc,
            )
            return False
        return True


def _wait_for_worker_targets(
    targets: list[_WorkerShutdownTarget], *, deadline: float,
) -> tuple[list[_WorkerShutdownTarget], list[_WorkerShutdownTarget]]:
    """Observe exact targets within one shared deadline without early reap."""
    exited: list[_WorkerShutdownTarget] = []
    pending = list(targets)
    while pending:
        next_pending: list[_WorkerShutdownTarget] = []
        for target in pending:
            spec = target.spec
            with spec.process_lock:
                if spec.process is not target.process:
                    next_pending.append(target)
                    continue
                state = _worker_process_state_locked(spec, target.process)
            if state is False:
                exited.append(target)
            else:
                next_pending.append(target)
        if not next_pending or time.monotonic() >= deadline:
            return exited, next_pending
        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
        pending = next_pending
    return exited, []


def _reap_worker_target(target: _WorkerShutdownTarget) -> bool:
    """Reap an exact leader only after its owned group was fully released."""
    spec = target.spec
    proc = target.process
    with spec.process_lock:
        if spec.process is not proc:
            return False
        if type(getattr(proc, "returncode", None)) is int:
            target.leader_reaped = True
            if target.final_signal_delivered:
                spec.process_group_released = True
            return bool(spec.process_group_released)
        if not target.final_signal_delivered:
            return False
        state = _worker_process_state_locked(spec, proc)
        if state is not False:
            return False
        if reap_exited_leader(proc, target.pid, label="worker") is None:
            return False
        target.leader_reaped = True
        spec.process_group_released = True
        return True


def _shutdown_workers(
    specs: list[WorkerSpec], grace: float = 5.0,
) -> WorkerShutdownResult:
    """Boundedly TERM/KILL exact workers and report retained ownership.

    TERM, KILL, and log-reader cleanup each use one shared phase deadline,
    so shutdown latency is bounded independently of worker count. Every
    process observation, signal, reap, and handle mutation remains serialized
    by the per-spec identity lock. A process or reader whose exit cannot be
    established stays attached to its ``WorkerSpec`` and is reported in
    ``retained`` rather than being silently forgotten.
    """
    if (
        isinstance(grace, bool)
        or not isinstance(grace, (int, float))
        or not math.isfinite(float(grace))
        or grace < 0
    ):
        raise ValueError("worker shutdown grace must be a finite non-negative number")

    requested: list[WorkerSpec] = []
    seen_specs: set[int] = set()
    targets: list[_WorkerShutdownTarget] = []
    for spec in list(specs):
        identity = id(spec)
        if identity in seen_specs:
            continue
        seen_specs.add(identity)
        requested.append(spec)
        with spec.process_lock:
            if spec.process is not None:
                proc = spec.process
                targets.append(_WorkerShutdownTarget(
                    spec=spec,
                    process=proc,
                    pid=_concrete_worker_id(getattr(proc, "pid", None)),
                    process_group_id=spec.process_group_id,
                    resource_id=spec.resource_id,
                    log_thread=spec.log_thread,
                    retained_resource_ids=tuple(spec.retained_resource_ids),
                    final_signal_delivered=spec.process_group_released,
                    leader_reaped=(
                        type(getattr(proc, "returncode", None)) is int
                    ),
                ))

    # Phase 1: every target receives TERM before any target consumes grace.
    for target in targets:
        try:
            _signal_worker_target(target, signal.SIGTERM, force=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "failed to SIGTERM worker on port %d: %s",
                target.spec.port,
                exc,
            )

    term_deadline = time.monotonic() + float(grace)
    _, survivors = _wait_for_worker_targets(
        targets, deadline=term_deadline,
    )

    # Phase 2: every pinned POSIX group receives one final KILL before its
    # leader is reaped, including groups whose leader already honored TERM.
    # Exact-child fallbacks receive KILL only while still alive.
    final_signal = kill_signal()
    survivor_ids = {id(target) for target in survivors}
    for target in targets:
        if id(target) in survivor_ids:
            logger.warning(
                "worker on port %d did not exit in %.1fs; killing",
                target.spec.port,
                grace,
            )
        try:
            _signal_worker_target(target, final_signal, force=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "failed to kill worker on port %d: %s",
                target.spec.port,
                exc,
            )

    kill_grace = max(1.0, min(float(grace), 2.0))
    kill_deadline = time.monotonic() + kill_grace
    exited, survivors = _wait_for_worker_targets(
        targets, deadline=kill_deadline,
    )
    exited_ids = {id(target) for target in exited}
    for target in targets:
        if id(target) in exited_ids:
            _reap_worker_target(target)
    for target in survivors:
        logger.warning(
            "worker on port %d remained alive after bounded teardown",
            target.spec.port,
        )

    # The pump thread is the sole owner allowed to read and close stdout.
    # Once the full group is gone, pipe EOF lets every reader settle in
    # parallel without a potentially blocking cross-thread TextIO close.
    reader_deadline = time.monotonic() + _BACKGROUND_JOIN_TIMEOUT_SECONDS
    reader_stopped: dict[int, bool] = {}
    for target in targets:
        log_thread = target.log_thread
        stopped = log_thread is None
        if log_thread is not None:
            try:
                log_thread.join(
                    timeout=max(0.0, reader_deadline - time.monotonic()),
                )
            except RuntimeError:
                # A thread whose start failed is already inert.
                pass
            except Exception:  # noqa: BLE001
                logger.warning(
                    "could not join log pump for worker on port %d",
                    target.spec.port,
                    exc_info=True,
                )
            try:
                stopped = log_thread.is_alive() is not True
            except RuntimeError:
                stopped = True
            if not stopped:
                logger.warning(
                    "log pump for worker on port %d did not stop",
                    target.spec.port,
                )
        reader_stopped[id(target)] = stopped

    # Finalize only exact generations whose group, leader, reader, and
    # persistent identity all settled. Any failed step deliberately keeps
    # every remaining handle attached for a later retry/repair path.
    for target in targets:
        spec = target.spec
        with spec.process_lock:
            if (
                spec.process is not target.process
                or not target.leader_reaped
                or not spec.process_group_released
                or not reader_stopped[id(target)]
                or spec.resource_id != target.resource_id
                or tuple(spec.retained_resource_ids) != target.retained_resource_ids
            ):
                continue
            registry_released = True
            registry_ids = tuple(dict.fromkeys((
                *((target.resource_id,) if target.resource_id is not None else ()),
                *target.retained_resource_ids,
            )))
            for resource_id in registry_ids:
                try:
                    unregister_process(resource_id)
                except ResourceRegistryError as exc:
                    registry_released = False
                    logger.warning(
                        "could not unregister worker on port %d: %s",
                        spec.port,
                        exc,
                    )
                else:
                    if spec.resource_id == resource_id:
                        spec.resource_id = None
                    try:
                        spec.retained_resource_ids.remove(resource_id)
                    except ValueError:
                        pass
            if not registry_released:
                continue
            spec.resource_id = None
            spec.retained_resource_ids.clear()
            if spec.log_thread is target.log_thread:
                spec.log_thread = None
            spec.process = None
            spec.process_group_id = None
            spec.process_group_released = False
            spec.worker_nonce = None

    # A previous partial cleanup can leave only an inert reader or registry
    # record. Retry those exact non-process owners too.
    orphan_deadline = time.monotonic() + _BACKGROUND_JOIN_TIMEOUT_SECONDS
    for spec in requested:
        with spec.process_lock:
            if spec.process is not None:
                continue
            log_thread = spec.log_thread
            resource_id = spec.resource_id
            retained_resource_ids = tuple(spec.retained_resource_ids)
        reader_done = log_thread is None
        if log_thread is not None:
            try:
                log_thread.join(
                    timeout=max(0.0, orphan_deadline - time.monotonic()),
                )
                reader_done = log_thread.is_alive() is not True
            except RuntimeError:
                reader_done = True
            except Exception:  # noqa: BLE001
                reader_done = False
        if not reader_done:
            continue
        registry_done = True
        released_registry_ids: list[str] = []
        registry_ids = tuple(dict.fromkeys((
            *((resource_id,) if resource_id is not None else ()),
            *retained_resource_ids,
        )))
        for owned_resource_id in registry_ids:
            try:
                unregister_process(owned_resource_id)
            except ResourceRegistryError as exc:
                registry_done = False
                logger.warning(
                    "could not unregister worker on port %d: %s", spec.port, exc,
                )
            else:
                released_registry_ids.append(owned_resource_id)
        with spec.process_lock:
            if spec.process is None:
                if spec.log_thread is log_thread:
                    spec.log_thread = None
                if (
                    spec.resource_id == resource_id
                    and resource_id in released_registry_ids
                ):
                    spec.resource_id = None
                for released_resource_id in released_registry_ids:
                    try:
                        spec.retained_resource_ids.remove(released_resource_id)
                    except ValueError:
                        pass
                if not registry_done:
                    continue
                spec.process_group_id = None
                spec.process_group_released = False
                spec.worker_nonce = None

    released: list[WorkerSpec] = []
    retained: list[WorkerSpec] = []
    for spec in requested:
        with spec.process_lock:
            destination = (
                released
                if (
                    spec.process is None
                    and spec.log_thread is None
                    and spec.resource_id is None
                    and not spec.retained_resource_ids
                )
                else retained
            )
            destination.append(spec)
    return WorkerShutdownResult(tuple(released), tuple(retained))


class _MemoryProbeAdapter:
    """Thin adapter wrapping `muse.core.memory_probe` module functions
    as bound methods on an object.

    LoadDirector accepts an object with live GPU/CPU memory methods plus an
    optional CUDA-runtime detector. The memory_probe module exposes these as
    free functions; this adapter satisfies the duck-typed composition seam.
    """

    def __init__(self, *, cards: "list[Any] | None" = None) -> None:
        self._cards = list(cards) if cards is not None else None

    def gpu_free_gb(self, card: "int | str | None" = None) -> float | None:
        """Free VRAM on one card (a pool name or position); None is the first."""
        from muse.core import memory_probe
        if self._cards is not None:
            return memory_probe.gpu_free_gb(card, cards=self._cards)
        return memory_probe.gpu_free_gb(card)

    def cpu_free_gb(self) -> float:
        from muse.core import memory_probe
        return memory_probe.cpu_free_gb()

    def gpu_total_gb(self, card: "int | str | None" = None) -> float | None:
        """Capacity of one card; with no card, the largest one.

        Servability asks without a card: a model is servable when it fits
        one card. With a single card both readings are the same.
        """
        from muse.core import memory_probe
        if self._cards is not None:
            if card is None:
                return memory_probe.largest_gpu_total_gb(cards=self._cards)
            return memory_probe.gpu_total_gb(card, cards=self._cards)
        if card is None:
            return memory_probe.largest_gpu_total_gb()
        return memory_probe.gpu_total_gb(card)

    def cpu_total_gb(self) -> float:
        from muse.core import memory_probe
        return memory_probe.cpu_total_gb()

    def cuda_available(self) -> bool:
        from muse.core import memory_probe
        return memory_probe.cuda_runtime_available()


def _weights_size_gb(catalog_entry: dict) -> float:
    """On-disk size of a model's downloaded weights, in GB (0.0 if unknown).

    Last resort in the sizing ladder: a model that was never probed and
    declares no `memory_gb` can still be sized from the bytes already on
    disk, so it loads on demand (evicting idle models as needed) instead of being
    503'd "no memory estimate". Sums recognized weight files under the
    entry's `local_dir` (an HF snapshot dir whose weight files are symlinks
    into the blob store; `os.path.getsize` follows them). Returns 0.0 when
    `local_dir` is absent, missing, or unreadable.

    This UNDERestimates live runtime (no activations / KV cache); the
    LoadDirector's observed-peak writeback self-heals the estimate upward
    after the first real load, and the auto-restart monitor recovers a
    worker that an initial under-estimate happens to OOM.

    GGUF exception: a GGUF snapshot dir routinely holds several quant
    variants of one model (q3/q4/q5/q8/f16), but only the declared
    `capabilities.gguf_file` actually loads. Summing the whole tree would
    OVERestimate wildly (a 4B q4 whose repo ships six quants sums to ~15 GB
    vs its ~2.6 GB weight), and overestimation is the dangerous direction:
    it 503s a servable model as "exceeds device capacity". So when a
    specific `gguf_file` is declared, size from that one file (every shard,
    when it is the first shard of a split GGUF), falling back to the tree
    walk only when it is absent on disk (stale path).
    """
    local_dir = catalog_entry.get("local_dir")
    if not isinstance(local_dir, (str, os.PathLike)) or not local_dir:
        return 0.0
    manifest = catalog_entry.get("manifest") or {}
    if not isinstance(manifest, dict):
        manifest = {}
    capabilities = manifest.get("capabilities") or {}
    if not isinstance(capabilities, dict):
        capabilities = {}
    gguf_file = capabilities.get("gguf_file")
    if isinstance(gguf_file, (str, os.PathLike)) and gguf_file:
        from muse.core.gguf import gguf_shard_files

        try:
            return sum(
                os.path.getsize(os.path.join(local_dir, shard))
                for shard in gguf_shard_files(os.fspath(gguf_file))
            ) / (1024 ** 3)
        except (OSError, ValueError):
            # Declared file missing/unreadable: fall through to the tree walk
            # rather than returning 0.0 and stamping the model unservable.
            pass
    # Diffusers / transformers snapshot: sum only the WEIGHT files, and
    # de-dup redundant format/dtype variants of the same component -- a repo
    # routinely ships both fp16 and fp32 weights AND both .safetensors and
    # .ckpt/.bin of the same tensor, plus large non-weight blobs (dataset
    # attribution CSVs, READMEs). Summing the whole tree OVERestimates
    # wildly (Stable Audio Open summed 14.6 GB vs its ~2.6 GB real load;
    # SD-1.5 double-counts fp16+fp32), which 503s a servable model as
    # "exceeds device capacity". This is the general form of the GGUF fix
    # above. Per component (same dir + same canonical stem) we count only
    # ONE variant -- the one that actually loads: fp16 over fp32,
    # safetensors over .bin/.ckpt. Under-counting is the SAFE direction
    # (the observed-peak writeback self-heals upward and the monitor
    # recovers a rare OOM); over-counting is the dangerous one.
    try:
        # (root, canonical_stem) -> (preference_rank, size_bytes); lower rank
        # = the variant we count. os.path.getsize follows the HF blob symlinks.
        groups: dict[tuple, tuple[int, int]] = {}
        for root, _dirs, files in os.walk(local_dir):
            for name in files:
                key_rank = _weight_key(name)
                if key_rank is None:
                    continue  # not a weight file (config/README/CSV/image/...)
                canon, rank = key_rank
                try:
                    size = os.path.getsize(os.path.join(root, name))
                except OSError:
                    continue
                key = (root, canon)
                if key not in groups or rank < groups[key][0]:
                    groups[key] = (rank, size)
    except OSError:
        return 0.0
    return sum(size for _rank, size in groups.values()) / (1024 ** 3)


# Weight-bearing file extensions the sizer counts; everything else (configs,
# READMEs, dataset-attribution CSVs, preview images) is skipped.
_WEIGHT_EXTS = (
    ".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".onnx", ".msgpack", ".h5",
    ".gguf",
)
# 16-bit dtype tags the sizer PREFERS to count: smaller than fp32 and closer
# to what muse loads by default. _DTYPE_TAGS is the full set stripped from a
# stem so every dtype variant of one component groups together; _HALF_TAGS is
# the subset that earns the preference bonus. Keeping them derived from one
# base (rather than two hand-maintained lists) is what stops the strip list
# and the rank list from silently drifting apart.
_HALF_TAGS = (".fp16", ".f16", ".float16", ".bf16")
_DTYPE_TAGS = _HALF_TAGS + (".fp32", ".float32", ".f32")
_TRANSFORMERS_CHECKPOINT_RE = re.compile(
    r"^(model|pytorch_model|tf_model|flax_model)(-\d{5}-of-\d{5})?$"
)


def _weight_key(name: str) -> tuple[str, int] | None:
    """Canonical component key + preference rank for a weight file, or None
    if `name` is not a recognized weight file.

    The canonical key strips the weight extension and any dtype tag so that
    `diffusion_pytorch_model.safetensors`,
    `diffusion_pytorch_model.fp16.safetensors`, and
    `diffusion_pytorch_model.bin` all map to one stem
    (`diffusion_pytorch_model`); common Transformers checkpoint prefixes
    (`model` / `pytorch_model` / `tf_model` / `flax_model`, with an optional
    shard suffix) normalize together so `model-00001-of-00002.safetensors`
    and `pytorch_model-00001-of-00002.bin` are the same shard.

    Lower rank = the variant the sizer counts (the one that actually loads):
    a 16-bit dtype over fp32, safetensors over pickle (.bin/.ckpt/.pt).
    Counting the loaded variant, not the largest, leans the estimate DOWN --
    the safe direction against spurious "exceeds device capacity" 503s.
    """
    lower = name.lower()
    ext = next((e for e in _WEIGHT_EXTS if lower.endswith(e)), None)
    if ext is None:
        return None
    stem = name[: -len(ext)]
    stem_l = stem.lower()
    rank = -1 if ext == ".safetensors" else 0
    for tag in _DTYPE_TAGS:
        if stem_l.endswith(tag):
            stem, stem_l = stem[: -len(tag)], stem_l[: -len(tag)]
            if tag in _HALF_TAGS:
                rank -= 2
            break
    m = _TRANSFORMERS_CHECKPOINT_RE.match(stem_l)
    if m is not None:
        stem = f"model{m.group(2) or ''}"
    return stem, rank


def _entry_with_live_manifest(model_id: str, catalog_entry: dict) -> dict:
    """Return an entry carrying the manifest used by the worker runtime.

    Bundled/discovered models historically omit ``manifest`` from
    ``catalog.json``.  Capacity validation still needs their author-declared
    device pin, otherwise a probe measurement's device can be mistaken for
    current placement.  Synthetic/legacy rows that discovery cannot resolve
    retain their catalog-only fallback behavior.
    """
    try:
        manifest = get_manifest(model_id)
    except (CatalogError, KeyError):
        return catalog_entry
    if catalog_entry.get("manifest") == manifest:
        return catalog_entry
    enriched = dict(catalog_entry)
    enriched["manifest"] = manifest
    return enriched


def _effective_model_device(
    catalog_entry: dict,
    *,
    measured_device: str,
    supervisor_device: str = "auto",
) -> str:
    """Resolve placement using the same precedence as ``load_backend``."""
    from muse.core.placement import (
        effective_device, is_native_gguf, resolve_model_placement,
    )
    manifest = catalog_entry.get("manifest") or {}
    if is_native_gguf(manifest):
        return resolve_model_placement(
            manifest.get("model_id", ""), manifest,
            requested=supervisor_device, entry=catalog_entry,
        ).device
    manifest = catalog_entry.get("manifest") or {}
    if not isinstance(manifest, dict):
        manifest = {}
    capabilities = manifest.get("capabilities") or {}
    if not isinstance(capabilities, dict):
        capabilities = {}
    device = effective_device(
        catalog_entry.get("device_override"),
        capabilities.get("device"),
        supervisor_device,
    )
    if device != "auto" or catalog_entry.get("device_override"):
        return device  # an operator "auto" pin is returned as-is

    # A real live manifest explicitly says auto, so placement must follow
    # current runtime detection rather than a stale probe device.  The
    # measured fallback remains for old/synthetic catalog rows with no
    # discoverable manifest at all.
    if catalog_entry.get("manifest") is not None:
        return "auto"
    return measured_device


def _host_auto_uses_cuda() -> bool:
    """`auto_uses_cuda` against this host's live probe (NVML, then torch)."""
    probe = _MemoryProbeAdapter()
    return auto_uses_cuda(probe.gpu_free_gb(), probe_method(probe, "cuda_available"))


def _measurement_key(device: str, auto_cuda_available: CudaAvailability | None) -> str:
    """The `measurements.<key>` bucket for a model declared on `device`.

    "auto" maps to the pool it resolves to here ("cuda" or "cpu"), with the
    predicate admission and servability use (`auto_uses_cuda`; None asks
    the live host), so a catalog copied from a GPU box does not size a
    CPU-only host's load from a VRAM peak. "gpu" is the legacy cuda alias;
    "mps" keeps its own bucket, as the probe writes it.
    """
    normalized = str(device or "auto").lower()
    if normalized == "gpu":
        return "cuda"
    if normalized in ("auto", ""):
        if auto_cuda_available is None:
            auto_cuda_available = _host_auto_uses_cuda()
        return resolve_memory_pool(
            "auto", gpu_free_gb=None, cuda_available=auto_cuda_available,
        )
    return normalized


@dataclass(frozen=True)
class MemoryEstimate:
    """Tier 1 of the sizing ladder for one catalog entry.

    ``status`` is True for a usable estimate, False for a malformed
    `capabilities.memory_gb` (which must not be replaced by a fallback),
    None when the entry has neither a declaration nor a measurement.
    ``source`` says which number won: "declared" or "measured".
    """

    status: bool | None
    gb: float
    device: str
    source: str | None = None


def memory_estimate(
    catalog_entry: dict, *, auto_cuda_available: CudaAvailability | None = None,
) -> MemoryEstimate:
    """The entry's own size: max(declared memory_gb, measured peak).

    One precedence for admission, servability, `muse models list` and
    `muse models info` (ruling R13). A declared `capabilities.memory_gb` is a
    floor: a probe or lazy-load measurement for the pool the model loads
    into raises it, so estimates self-heal upward. Only the resolved pool's
    measurement counts against a declaration ("auto" resolves to the pool
    `auto_uses_cuda` picks; None asks the live host), so a stale
    cross-device probe never re-sizes a declared model. With no declaration
    the resolved pool's measurement is preferred, else any device's (whose
    recorded device is then adopted, so a bundled GPU model probed on cuda
    is sized against the cuda pool).
    """
    manifest = catalog_entry.get("manifest", {}) or {}
    if not isinstance(manifest, dict):
        manifest = {}
    capabilities = manifest.get("capabilities", {}) or {}
    if not isinstance(capabilities, dict):
        capabilities = {}
    device = declared_device(capabilities)
    declared = capabilities.get("memory_gb")

    measurements = catalog_entry.get("measurements", {}) or {}
    if not isinstance(measurements, dict):
        measurements = {}

    if declared is not None:
        if isinstance(declared, bool):
            return MemoryEstimate(False, 0.0, device)
        try:
            declared_gb = float(declared)
        except (TypeError, ValueError):
            declared_gb = math.nan
        if not (math.isfinite(declared_gb) and declared_gb >= 0.0):
            # An explicit malformed declaration must not be silently
            # replaced by a smaller on-disk fallback while the unchanged
            # manifest continues to hand the bad value to the director.
            return MemoryEstimate(False, 0.0, device)
        measured_gb = None
        if measurements:
            from muse.core.placement import effective_device

            placed = effective_device(catalog_entry.get("device_override"), device, None)
            measured_gb = _measurement_gb(
                measurements.get(_measurement_key(placed, auto_cuda_available)),
            )
        if measured_gb is not None and measured_gb > declared_gb:
            return MemoryEstimate(True, measured_gb, device, "measured")
        return MemoryEstimate(True, declared_gb, device, "declared")

    # Probe records key by the resolved device (e.g. "cpu" / "cuda"), so
    # look up by the same key; "auto" by the pool it resolves to on this
    # host, and only when there is a measurement to pick (no host query
    # for an unmeasured entry).
    measurement_key = (
        _measurement_key(device, auto_cuda_available) if measurements else device
    )
    measurement = measurements.get(measurement_key)
    measured_gb = _measurement_gb(measurement)
    if measured_gb is not None:
        if device in ("auto", ""):
            # Report the pool the measurement belongs to.
            device = str(measurement.get("device") or measurement_key).lower()
        return MemoryEstimate(True, measured_gb, device, "measured")

    # Bundled models have no persisted manifest in catalog.json, so `device`
    # falls back to "auto" above even when the probe ran on cuda. If the
    # resolved pool has no measurement but another device does, use it and
    # adopt the measurement's own recorded device so the capacity check
    # picks the right memory pool. Without this, `muse models probe` never
    # clears a bundled GPU model's "no memory estimate" flag.
    for dev_key, rec in measurements.items():
        gb = _measurement_gb(rec)
        if gb is not None:
            device = str(rec.get("device") or dev_key).lower() or device
            return MemoryEstimate(True, gb, device, "measured")
    return MemoryEstimate(None, 0.0, device)


def _declared_or_measured(
    catalog_entry: dict, *, auto_cuda_available: CudaAvailability | None = None,
) -> tuple[bool | None, float, str]:
    """Tier 1 of the sizing ladder as (status, gb, device); see
    `memory_estimate`."""
    estimate = memory_estimate(catalog_entry, auto_cuda_available=auto_cuda_available)
    return estimate.status, estimate.gb, estimate.device


def _base_entries(base: str, catalog: dict) -> list[tuple[str, dict]]:
    """Catalog entries that `base_model` names: the entry under that muse id,
    or, for an HF repo id (a raw `hf://` LoRA pull takes it from the Hub
    tag), every entry whose `hf_repo` is that repo
    (`muse.core.hf_repo.catalog_entries_for_repo`)."""
    if "/" not in base:
        entry = catalog.get(base)
        return [(base, entry)] if isinstance(entry, dict) else []
    from muse.core.hf_repo import catalog_entries_for_repo

    return [
        (model_id, entry)
        for model_id, entry in catalog_entries_for_repo(base, catalog)
        if isinstance(entry, dict)
    ]


def _measurement_gb(record: Any) -> float | None:
    if not isinstance(record, dict):
        return None
    peak = record.get("peak_bytes")
    if peak is None or isinstance(peak, bool):
        return None
    try:
        gb = float(peak) / (1024 ** 3)
    except (TypeError, ValueError):
        return None
    return gb if math.isfinite(gb) and gb > 0.0 else None


def _base_tier1_gb(
    base_entry: dict, device: str, auto_cuda_available: CudaAvailability | None = None,
) -> float | None:
    """A base entry's estimate for a LoRA loading on `device`: its probe
    measurement for that pool (`_measurement_key`), else its declared
    memory_gb, else a measurement from another device. Never its weights
    on disk."""
    measurements = base_entry.get("measurements") or {}
    if not isinstance(measurements, dict):
        measurements = {}
    if measurements:
        gb = _measurement_gb(
            measurements.get(_measurement_key(device, auto_cuda_available)),
        )
        if gb is not None:
            return gb
    manifest = base_entry.get("manifest") or {}
    caps = manifest.get("capabilities") if isinstance(manifest, dict) else None
    declared = caps.get("memory_gb") if isinstance(caps, dict) else None
    if declared is not None and not isinstance(declared, bool):
        try:
            declared_gb = float(declared)
        except (TypeError, ValueError):
            declared_gb = math.nan
        if math.isfinite(declared_gb) and declared_gb > 0.0:
            return declared_gb
    for record in measurements.values():
        gb = _measurement_gb(record)
        if gb is not None:
            return gb
    return None


def _base_model_memory_gb(
    capabilities: dict,
    catalog: "dict | None" = None,
    *,
    device: str = "auto",
    auto_cuda_available: CudaAvailability | None = None,
) -> float | None:
    """The estimate of the catalog entry `capabilities.base_model` names.

    A manifest that layers onto a base (a LoRA adapter's `base_model`)
    loads the base's weights, but its own dir holds only the adapter, so
    its weights-on-disk fallback undersizes the load. The base is a muse
    catalog id or an HF repo id matched against catalog `hf_repo`s
    (`_base_entries`), chased one level. Only the base's probe measurement
    (preferring the pool `device` loads into) or declared memory_gb counts
    (`_base_tier1_gb`): never the base's weights on disk (a klein snapshot
    sums to ~24 GB against a ~9.5 GB offloaded peak). When several entries
    carry the base repo, the largest estimate wins. None when there is
    nothing to chase. `catalog` defaults to the live catalog.
    """
    if not isinstance(capabilities, dict):
        return None
    base = capabilities.get("base_model")
    if not isinstance(base, str) or not base.strip():
        return None
    if catalog is None:
        try:
            catalog = _read_catalog()
        except CatalogError:
            return None
    estimates = []
    for base_id, base_entry in _base_entries(base.strip(), catalog):
        gb = _base_tier1_gb(
            _entry_with_live_manifest(base_id, base_entry), device,
            auto_cuda_available,
        )
        if gb is not None:
            estimates.append(gb)
    return max(estimates) if estimates else None


def _has_memory_data(
    catalog_entry: dict,
    *,
    catalog: "dict | None" = None,
    auto_cuda_available: CudaAvailability | None = None,
) -> tuple[bool, float, str]:
    """Return (has_data, memory_gb, device).

    Sizing ladder, in order of preference (CLAUDE.md "Lazy load + LRU
    eviction" uses the same numbering):
      1. the larger of the `manifest.capabilities.memory_gb` annotation
         (hand-set or from a script's MANIFEST) and the
         `measurements.<pool>.peak_bytes` from a probe run / self-healed
         lazy-load observation (`memory_estimate`).
      2. for a manifest with `capabilities.base_model` (a LoRA adapter),
         the base catalog entry's probe measurement (this entry's pool
         first) or declared memory_gb, the base found by muse id or by
         `hf_repo` (`_base_model_memory_gb`; `catalog` defaults to the
         live one). Never the base's weights on disk.
      3. on-disk weights size summed from the entry's `local_dir` (for a
         LoRA whose base has no estimate: the adapter alone, until a
         probe or load measures the real peak).
      4. nothing: has_data is False.

    `device` is read from `manifest.capabilities.device` and lowercased.
    Falls back to "auto" when absent, matching the worker's own default
    (see muse.core.memory_probe.declared_device). An "auto" model's
    measurements are read from the pool auto resolves to
    (`auto_cuda_available`, the caller's `auto_uses_cuda` verdict; None
    asks the live host).

    `has_data` is True when ANY source is present; False only when the
    model declares nothing, was never probed, AND has no weights on disk.
    The boot validation flags False entries as unservable with the
    probe-prompt reason. Because pulled models always have weights on
    disk, that 503 path is effectively reserved for pre-worker / removed
    entries.
    """
    found, gb, device = _declared_or_measured(
        catalog_entry, auto_cuda_available=auto_cuda_available,
    )
    if found is not None:
        return found, gb, device

    manifest = catalog_entry.get("manifest") or {}
    capabilities = manifest.get("capabilities") if isinstance(manifest, dict) else None
    base_gb = _base_model_memory_gb(
        capabilities or {}, catalog, device=device,
        auto_cuda_available=auto_cuda_available,
    )
    if base_gb is not None:
        return True, base_gb, device

    # Last resort: size the model from the bytes already on disk so a
    # never-probed model still loads on demand instead of 503'ing.
    weights_gb = _weights_size_gb(catalog_entry)
    if weights_gb > 0:
        return True, weights_gb, device

    return False, 0.0, device


def _has_invalid_declared_memory(catalog_entry: dict) -> bool:
    """Whether capabilities.memory_gb is present but unusable."""
    manifest = catalog_entry.get("manifest") or {}
    if not isinstance(manifest, dict):
        return False
    capabilities = manifest.get("capabilities") or {}
    if not isinstance(capabilities, dict):
        return False
    declared = capabilities.get("memory_gb")
    if declared is None:
        return False
    if isinstance(declared, bool):
        return True
    try:
        numeric = float(declared)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(numeric) or numeric < 0.0


_CapacityPools = tuple[float, float | None, CudaAvailability]


def _capacity_pools(
    memory_probe: "Any",
    *,
    gpu_headroom_gb: float,
    cpu_headroom_gb: float,
    gpu_budget_gb: "float | None" = None,
    cpu_budget_gb: "float | None" = None,
) -> _CapacityPools:
    """Return hard CPU/GPU capacity and a deferred CUDA-runtime check.

    ``model_unservable`` is a permanent-fit verdict, so production probes
    use physical total RAM/VRAM here.  Current free memory is transient and
    is enforced later by :class:`LoadDirector`, which may reclaim
    Muse-owned workers.  Older injected probes that expose only free memory
    retain their historical behavior for compatibility.  A configured
    budget caps the physical ceiling (and is the GPU fallback when total
    VRAM cannot be measured).

    The third value is deliberately separate from GPU capacity: an explicit
    CUDA model may use an operator-supplied budget, while an ``auto`` model
    selects CUDA only when NVML or torch reports a CUDA-compatible runtime.
    """
    cpu_free_gb = float(memory_probe.cpu_free_gb())
    cpu_total_gb = optional_probe_gb(memory_probe, "cpu_total_gb")
    cpu_available = available_capacity_gb(
        live_free_gb=(cpu_total_gb if cpu_total_gb is not None else cpu_free_gb),
        budget_gb=cpu_budget_gb,
        headroom_gb=cpu_headroom_gb,
    )
    cpu_available_gb = float(cpu_available or 0.0)
    gpu_free = memory_probe.gpu_free_gb()
    gpu_total_gb = optional_probe_gb(memory_probe, "gpu_total_gb")
    gpu_available_gb = available_capacity_gb(
        live_free_gb=(gpu_total_gb if gpu_total_gb is not None else gpu_free),
        budget_gb=gpu_budget_gb,
        headroom_gb=gpu_headroom_gb,
    )

    @cache
    def cuda_available() -> bool:
        # Explicit placement does not need torch at all. Share the first
        # automatic placement verdict across the entire catalog walk.
        return auto_uses_cuda(gpu_free, probe_method(memory_probe, "cuda_available"))

    return cpu_available_gb, gpu_available_gb, cuda_available


def _servability_reason(
    entry: dict,
    *,
    cpu_available_gb: float,
    gpu_available_gb: "float | None",
    auto_cuda_available: CudaAvailability | None = None,
    supervisor_device: str = "auto",
    catalog: "dict | None" = None,
) -> "str | None":
    """The unservable reason for one catalog entry, or None if servable.

    Single source of truth for boot validation AND the live request-path
    re-check (`revalidate_servability`), so the two verdicts never drift.
    Applies the sizing ladder (`_has_memory_data`) then a device-capacity
    check against the caller-supplied hard-capacity pools.

    Returns:
      - "no memory estimate ..." when the model is not sizable at all
        (no annotation, no probe, no weights on disk).
      - "exceeds device capacity ..." when sized but it does not fit the
        device's capacity pool (or a cuda model on a host with no capacity
        info). This is a HARD stop: the gateway 503s without deferring
        to the director, because a model that does not fit even an empty
        working set can only make the director evict everything and 503.
      - None when sizable AND it fits.
    """
    # Preserve the private helper's historical standalone behavior when a
    # caller does not provide the explicit detector verdict.
    if auto_cuda_available is None:
        auto_cuda_available = gpu_available_gb is not None
    has_data, sized_gb, measured_device = _has_memory_data(
        entry, catalog=catalog, auto_cuda_available=auto_cuda_available,
    )
    if not has_data:
        if _has_invalid_declared_memory(entry):
            return (
                "invalid memory estimate; capabilities.memory_gb must be a "
                "finite non-negative number"
            )
        return "no memory estimate; run `muse models probe` to populate"
    try:
        device = _effective_model_device(
            entry,
            measured_device=measured_device,
            supervisor_device=supervisor_device,
        )
    except RuntimeError as exc:
        return str(exc)
    pool = resolve_memory_pool(
        device,
        gpu_free_gb=None,
        cuda_available=auto_cuda_available,
    )
    resolved_device = (
        pool if device in ("auto", "", "cuda", "gpu") else device
    )
    if pool == "cuda":
        if gpu_available_gb is None:
            return (
                "exceeds device capacity (no GPU capacity info available; "
                "install nvidia-ml-py / pynvml or set memory budget)"
            )
        available_gb = gpu_available_gb
    else:
        available_gb = cpu_available_gb
    if sized_gb > available_gb:
        return (
            f"exceeds device capacity ({sized_gb:.1f} GB > "
            f"{available_gb:.1f} GB capacity on {resolved_device})"
        )
    return None


def _director_capacity_knobs(director: Any) -> dict[str, "float | None"]:
    """The director's budget/headroom knobs as `_capacity_pools` kwargs.

    Servability checks use the director's OWN configuration so boot
    validation, listings and request admission never disagree with its
    fit check. A missing director, or a non-numeric attribute on a test
    double, falls back to the default (no budget; 1 GB GPU / 2 GB CPU
    headroom).
    """
    def knob(name: str, default: "float | None") -> "float | None":
        value = getattr(director, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return default

    return {
        "gpu_budget_gb": knob("gpu_budget_gb", None),
        "cpu_budget_gb": knob("cpu_budget_gb", None),
        "gpu_headroom_gb": knob("gpu_headroom_gb", 1.0),
        "cpu_headroom_gb": knob("cpu_headroom_gb", 2.0),
    }


def validate_catalog_at_boot(
    state: SupervisorState,
    *,
    memory_probe: "Any | None" = None,
) -> None:
    """Walk the enabled catalog and stamp unservable_reasons.

    For each `enabled: true` row in the catalog:
      - Apply the loader's reviewed artifact-provenance policy and check
        the recorded model directory and executable worker interpreter.
      - If the row has neither `manifest.capabilities.memory_gb` nor
        `measurements.<device>.peak_bytes`, mark it
        "no memory estimate; run muse models probe".
      - If the row's declared memory_gb exceeds physical device capacity
        (total minus headroom), mark it "exceeds device capacity".
      - GPU rows with no physical VRAM info use a configured GPU budget as a
        static fallback; without either source they exceed capacity.
      - Auto rows use the GPU pool when NVML or torch reports a CUDA-
        compatible runtime, including ROCm.

    The result is stored in `state.unservable_reasons`; the gateway and
    `/v1/models` consult this dict to short-circuit 503 before calling
    the director.

    A corrupt catalog.json with no last-known-good cache makes
    `_read_catalog` raise `CatalogError` (see its corrupt-guard
    docstring). Boot must not crash with a raw traceback over this: log
    one clear, actionable line naming the catalog path (no exc_info; the
    underlying corruption was already logged by `_read_catalog`) and
    degrade gracefully by returning early with no stamps, exactly like
    the pre-existing missing/empty-catalog case. The gateway still 503s
    `catalog_unavailable` per request via its own CatalogError handling
    around `get_manifest`, so operators get a live, actionable signal on
    every request rather than a supervisor that refuses to boot.

    `memory_probe` defaults to the production adapter; tests inject a
    MagicMock with the desired return values.
    """
    if memory_probe is None:
        memory_probe = _MemoryProbeAdapter()

    try:
        catalog = _read_catalog()
    except CatalogError as exc:
        logger.error(
            "muse serve: catalog is corrupt; boot continues with no "
            "models validated until it is fixed: %s", exc,
        )
        return

    if not any(entry.get("enabled", True) for entry in catalog.values()):
        return

    cpu_available_gb, gpu_available_gb, cuda_available = _capacity_pools(
        memory_probe, **_director_capacity_knobs(state.director),
    )

    for model_id, entry in catalog.items():
        if not entry.get("enabled", True):
            continue
        reason = model_load_blocker(model_id, entry) or _servability_reason(
            _entry_with_live_manifest(model_id, entry),
            cpu_available_gb=cpu_available_gb,
            gpu_available_gb=gpu_available_gb,
            auto_cuda_available=cuda_available,
            supervisor_device=state.device,
            catalog=catalog,
        )
        if reason is not None:
            state.unservable_reasons[model_id] = reason


def servability_capacity(
    state: SupervisorState, *, memory_probe: "Any | None" = None,
) -> _CapacityPools:
    """One live capacity reading for `revalidate_servability(capacity=...)`.

    A listing that re-checks many models probes psutil/NVML once instead of
    once per model.
    """
    if memory_probe is None:
        memory_probe = _MemoryProbeAdapter()
    return _capacity_pools(memory_probe, **_director_capacity_knobs(state.director))


def revalidate_servability(
    state: SupervisorState,
    model_id: str,
    *,
    catalog: Mapping[str, dict] | None = None,
    memory_probe: "Any | None" = None,
    capacity: _CapacityPools | None = None,
) -> str | None:
    """Re-derive one model's unservable verdict against the LIVE catalog.

    `validate_catalog_at_boot` stamps `state.unservable_reasons` once at
    boot. That snapshot goes stale when a `muse models probe`, manifest edit,
    weights landing on disk, placement change, or budget change makes a
    previously unservable model valid. This re-reads the (mtime-cached)
    catalog for ONE model and re-runs the SAME provenance, environment, and
    `_servability_reason` checks boot uses, then updates the stamp, so the
    gateway reflects reality WITHOUT a supervisor restart. Budgets and
    headroom come from the director (`_director_capacity_knobs`).

    Crucially this preserves a genuine "exceeds device capacity" stamp: a
    model that cannot fit even an empty working set is NOT cleared just
    because it became sizable. Clearing it would route an impossible request
    into the director, whose eviction loop would tear down the whole idle
    working set before 503'ing. The gateway 503s such a model directly.

    Scoped to one model: no full-catalog walk. Reads live memory via the
    probe (defaults to the production adapter; tests inject a MagicMock),
    unless the caller passes a `servability_capacity` reading. Listings
    can share one catalog snapshot and capacity reading across all rows.
    Returns the current reason (None when now servable). Mutations to
    `state.unservable_reasons` are made under `state.lock`; the probe read
    and `_servability_reason` run outside the lock.
    """
    if catalog is None:
        catalog = _read_catalog()
    entry = catalog.get(model_id)
    if entry is None:
        # Removed from the catalog since boot. Clear the now-stale stamp and
        # return None so the gateway falls through to get_manifest, which
        # 404s `model_not_found` if truly gone (or serves a bundled fallback)
        # -- rather than 503'ing with a reason that names a model that no
        # longer exists.
        with state.lock:
            state.unservable_reasons.pop(model_id, None)
        return None
    if capacity is None:
        capacity = servability_capacity(state, memory_probe=memory_probe)
    cpu_available_gb, gpu_available_gb, cuda_available = capacity
    reason = model_load_blocker(model_id, entry) or _servability_reason(
        _entry_with_live_manifest(model_id, entry),
        cpu_available_gb=cpu_available_gb,
        gpu_available_gb=gpu_available_gb,
        auto_cuda_available=cuda_available,
        supervisor_device=state.device,
        catalog=catalog,
    )
    with state.lock:
        if reason is None:
            state.unservable_reasons.pop(model_id, None)
        else:
            state.unservable_reasons[model_id] = reason
        return reason


def backfill_manifest_memory(
    manifest: dict,
    model_id: str,
    *,
    supervisor_device: str = "auto",
    resolve_placement: bool = True,
    catalog: dict | None = None,
) -> dict:
    """Return a copy of `manifest` sized (and device-pinned) from the catalog.

    Two backfills, both drawn from the model's catalog entry:

    1. **memory_gb** -- The LoadDirector sizes loads (and drives eviction)
       from `capabilities.memory_gb`. A probed-only or never-probed model
       declares none, so without this the director would treat it as 0 GB
       ("fits anywhere", never evicting). We fill it from the sizing ladder
       (`_has_memory_data`: probe measurement, else the muse-id base's
       estimate for a manifest with base_model, else on-disk weights size).
       A declared `memory_gb` is a floor that a larger measurement for the
       model's pool raises (`memory_estimate`).

    2. **device** -- An operator `set-device` pin (catalog `device_override`)
       decides where the worker actually loads, mirroring load_backend's
       tier-1 precedence. We fold it into `capabilities.device` so the
       director sizes, admits, and evicts against the pool the worker will
       load on. Without this a cuda model pinned to cpu makes the director
       needlessly evict GPU models to make room for a host-RAM load, and the
       inverse pin over-commits VRAM. The override fires regardless of the
       memory backfill (a model may declare memory_gb yet still be pinned).

    The input is never mutated; a copy is made lazily only when a backfill
    actually changes something.

    Resident native models may skip placement resolution: their existing
    director entry owns accounting until unload. Memory sizing still runs
    so a concurrent unload cannot turn a subsequent cold acquire into 0 GB.
    """
    if catalog is None:
        catalog = _read_catalog()
    entry = catalog.get(model_id)
    out = manifest
    caps = manifest.get("capabilities", {}) or {}

    if entry is not None and caps.get("memory_gb") is not None:
        # A declaration is a floor: a larger measurement for the pool the
        # model loads into wins (`memory_estimate`), so probes and observed
        # peaks reach admission and eviction too. A malformed declaration
        # passes through for the director to reject.
        estimate = memory_estimate(dict(entry, manifest=manifest))
        if estimate.status and estimate.source == "measured":
            out = dict(out)
            out_caps = dict(caps)
            out_caps["memory_gb"] = estimate.gb
            out["capabilities"] = out_caps
    elif entry is not None:
        gb: float | None = None
        # A manifest layered on a base (a LoRA adapter) is sized from its
        # muse-id base's estimate when it has no probe measurement of its
        # own, as in the ladder; the passed manifest's base_model is used
        # because a bundled entry persists no manifest. A probed LoRA entry
        # measured the real base+adapter peak; prefer that.
        if not (entry.get("measurements") or {}):
            gb = _base_model_memory_gb(
                caps, catalog, device=declared_device(caps),
            )
        if gb is None:
            has_data, gb_own, _device = _has_memory_data(entry, catalog=catalog)
            if has_data and gb_own > 0:
                gb = gb_own
        if gb is not None:
            out = dict(out)
            out_caps = dict(caps)
            out_caps["memory_gb"] = gb
            out["capabilities"] = out_caps

    from muse.core.placement import (
        effective_device, is_native_gguf, resolve_model_placement,
    )
    if is_native_gguf(manifest):
        if not resolve_placement:
            return out
        placement = resolve_model_placement(
            model_id, manifest, requested=supervisor_device, entry=entry or {},
        )
        out = dict(out)
        out_caps = dict(out.get("capabilities", {}) or {})
        out_caps.update(device=placement.device, n_gpu_layers=placement.n_gpu_layers)
        out["capabilities"] = out_caps
        return out

    # Hand the director the device load_backend will use (one rule,
    # `effective_device`); a manifest pin is already in place.
    override = (entry or {}).get("device_override")
    manifest_device = (out.get("capabilities", {}) or {}).get("device")
    device = effective_device(override, manifest_device, supervisor_device)
    if override or (
        str(manifest_device or "auto").lower() in ("", "auto") and device != "auto"
    ):
        if out is manifest:
            out = dict(out)
        out_caps = dict(out.get("capabilities", {}) or {})
        out_caps["device"] = device
        out["capabilities"] = out_caps

    return out


def build_load_director(
    *,
    enable_fn: Callable[[str], int],
    disable_fn: Callable[[str], None],
    memory_probe: Any,
    gpu_affinity_fn: "Callable[[str], str | None] | None" = None,
    gpu_pools: "list[str] | None" = None,
    default_device: str = "auto",
    gpu_share: Any = None,
) -> "Any":
    """Construct a LoadDirector with config-derived budgets/headroom.

    This is the v0.5x doc-drift fix: `MUSE_GPU_BUDGET_GB`,
    `MUSE_CPU_BUDGET_GB`, `MUSE_GPU_HEADROOM_GB`, `MUSE_CPU_HEADROOM_GB`
    were documented as active env knobs but `LoadDirector.__init__`
    only ever saw its own hardcoded defaults (None, None, 1.0, 2.0)
    because nothing passed them in. Extracted as a standalone factory
    (rather than inlined at the one call site) so the config wiring is
    independently unit-testable without spinning up a full
    SupervisorState.

    Defaults match today's hardcoded LoadDirector.__init__ values, so a
    deployment that sets nothing sees identical behavior; the knobs
    simply start working for operators who do set them.
    """
    from muse.cli_impl.load_director import LoadDirector
    from muse.core.memory_probe import gpu_pools as resolve_gpu_pools

    return LoadDirector(
        enable_fn=enable_fn,
        disable_fn=disable_fn,
        memory_probe=memory_probe,
        gpu_budget_gb=config.get("server.gpu_budget_gb"),
        cpu_budget_gb=config.get("server.cpu_budget_gb"),
        gpu_headroom_gb=config.get("server.gpu_headroom_gb"),
        cpu_headroom_gb=config.get("server.cpu_headroom_gb"),
        eviction_policy=config.get("server.eviction_policy"),
        cuda_available_fn=probe_method(memory_probe, "cuda_available"),
        gpu_pools=gpu_pools if gpu_pools is not None else resolve_gpu_pools(),
        gpu_affinity_fn=gpu_affinity_fn,
        default_device=default_device,
        gpu_share=gpu_share,
    )


def _build_load_director(state: SupervisorState) -> "Any":
    """Construct a LoadDirector wired to the supervisor's enable/disable.

    `enable_fn` and `disable_fn` are thin wrappers around the new
    `load_model_into_worker` and `unload_model_from_worker` operations
    in `muse.admin.operations`. Those operations spawn / terminate
    workers WITHOUT touching the catalog's `enabled` flag - lazy load
    is "is there a worker for this model right now?", orthogonal to
    the catalog's "is this model in service?" flag. Reusing the
    existing `enable_model` / `disable_model` ops would re-couple the
    two states, defeating the v0.40.0 design.

    Imported lazily to break the cycle: supervisor.py is imported by
    admin.operations on its way up, so an unconditional top-level
    import would loop.
    """
    from muse.admin.operations import (
        load_model_into_worker,
        unload_model_from_worker,
    )
    from muse.core.memory_probe import configured_gpus

    def enable_fn(model_id: str) -> int:
        return load_model_into_worker(model_id, state=state)

    def disable_fn(model_id: str) -> None:
        unload_model_from_worker(model_id, state=state)

    def gpu_affinity_fn(model_id: str) -> "str | None":
        from muse.admin.operations import shared_worker_gpu_pool
        return shared_worker_gpu_pool(state, model_id)

    cards = configured_gpus()
    pools = [c.pool for c in cards] if len(cards) > 1 else ["cuda"]
    try:
        probe = _MemoryProbeAdapter(cards=cards)
    except TypeError:
        # Tests may monkeypatch _MemoryProbeAdapter with a zero-arg fake.
        probe = _MemoryProbeAdapter()

    share = state.gpu_share
    return build_load_director(
        enable_fn=enable_fn if share is None else share.wrap_enable(enable_fn),
        disable_fn=disable_fn if share is None else share.wrap_disable(disable_fn),
        gpu_share=share,
        memory_probe=probe,
        gpu_affinity_fn=gpu_affinity_fn,
        gpu_pools=pools,
        default_device=state.device,
    )


_BACKGROUND_JOIN_TIMEOUT_SECONDS = 5.0


def _join_background_thread(
    thread: threading.Thread | None,
    *,
    name: str,
    timeout: float = _BACKGROUND_JOIN_TIMEOUT_SECONDS,
) -> bool:
    """Join one owned background thread without losing a live handle."""
    if thread is None:
        return True
    if thread is threading.current_thread():
        logger.warning("cannot join %s from itself", name)
        return False
    try:
        thread.join(timeout=timeout)
    except RuntimeError:
        # join() rejects a thread whose start() failed. Such a thread is
        # already inert; a genuinely live thread remains a cleanup failure.
        if thread.is_alive() is not True:
            return True
        logger.warning("could not join %s", name, exc_info=True)
        return False
    if thread.is_alive() is True:
        logger.warning("%s did not stop within %.1fs", name, timeout)
        return False
    return True


def _shutdown_telemetry(state: SupervisorState) -> bool:
    """Stop every telemetry owner in dependency order.

    Producers are joined before the recorder is drained, and the recorder is
    stopped before SQLite closes. Handles are cleared only after confirmed
    teardown so a failed bounded join remains visible and retryable.
    """
    state.stop_event.set()

    sampler = state.telemetry_sampler
    sampler_stopped = True
    if sampler is not None:
        try:
            sampler_stopped = sampler.stop() is not False
        except Exception:
            sampler_stopped = False
            logger.warning("telemetry sampler stop failed", exc_info=True)
        if sampler_stopped:
            state.telemetry_sampler = None

    prune_thread = state.telemetry_prune_thread
    prune_stopped = _join_background_thread(
        prune_thread,
        name="telemetry prune thread",
    )
    if prune_stopped:
        state.telemetry_prune_thread = None

    # A producer that is still live may touch both the recorder and store.
    # Leave their handles open/retryable rather than racing close against it.
    if not (sampler_stopped and prune_stopped):
        return False

    recorder = state.telemetry_recorder
    recorder_stopped = True
    if recorder is not None:
        try:
            recorder_stopped = reset_recorder(expected=recorder)
            if not recorder_stopped:
                # A newer supervisor may own the global slot. Stopping this
                # exact stale instance is safe; resetting the newer one is not.
                recorder_stopped = recorder.stop() is not False
        except Exception:
            recorder_stopped = False
            logger.warning("telemetry recorder stop failed", exc_info=True)
        if recorder_stopped:
            state.telemetry_recorder = None
    if not recorder_stopped:
        return False

    store = state.telemetry_store
    if store is not None:
        try:
            store.close()
        except Exception:
            logger.warning("telemetry store close failed", exc_info=True)
            return False
        state.telemetry_store = None
    state.log_hub = None
    state.telemetry_vram_tracker = None
    return True


def _init_telemetry(state: SupervisorState) -> None:
    """Boot-time telemetry wiring: store + recorder + log hub + sampler + prune.

    Called from `run_supervisor` when `telemetry.enabled` is true, after
    `state.stop_event` is installed but before the gateway is built, so the
    mounted dashboard router can read `state.telemetry_store` /
    `state.log_hub` from its very first request.

    Factored out (rather than inlined in `run_supervisor`) so it is
    unit-testable without spinning up uvicorn: tests build a minimal
    SupervisorState (a `director` stub with `.loaded` / `.in_flight_loads`
    and a real `stop_event`), call this directly, and assert on the
    resulting state + recorder.

    Wires four pieces:
      - `TelemetryStore` at `<catalog_dir>/telemetry.db`, plus
        `init_recorder(store, enabled=True)` so `muse.observability
        .recorder.record(...)` calls from request-handling code actually
        persist instead of hitting the shared no-op recorder.
      - `LogHub` sized from `telemetry.log_buffer_kb`, attached to
        `state.log_hub` so `spawn_worker(..., log_hub=state.log_hub)`
        callers pipe worker stdout into it.
      - A periodic `Sampler` recording free VRAM/RAM + loaded/in-flight
        counts, reading the live director state via closures (so it
        always reflects the current loaded set, not a snapshot). Shares
        `state.stop_event` (same pattern as `IdleSweeper`) so a single
        Ctrl+C/SIGTERM unblocks the sampler's loop along with the other
        supervisor-owned daemon threads; `run_supervisor`'s shutdown
        `finally` block also calls `sampler.stop()` to join the thread
        and `state.telemetry_store.close()` to release the sqlite handle.
      - A retention-prune daemon that shares `state.stop_event` with the
        rest of the supervisor's background threads, deleting events
        older than `telemetry.retention_days` once an hour.
    """
    if any(
        owner is not None
        for owner in (
            state.telemetry_store,
            state.telemetry_recorder,
            state.telemetry_sampler,
            state.telemetry_vram_tracker,
            state.telemetry_prune_thread,
        )
    ):
        raise RuntimeError("telemetry is already initialized for this supervisor")
    if state.stop_event.is_set():
        raise RuntimeError("supervisor shutdown requested during telemetry startup")

    store_path = default_telemetry_db_path()
    store = TelemetryStore(store_path)
    state.telemetry_store = store
    try:
        log_buffer_kb = config.get("telemetry.log_buffer_kb")
        state.log_hub = LogHub(buffer_bytes=int(log_buffer_kb) * 1024)

        vram_tracker = VramTracker()
        state.telemetry_vram_tracker = vram_tracker
        sampler = Sampler(
            interval=float(config.get("telemetry.sample_interval_seconds")),
            loaded_fn=lambda: state.director.loaded,
            inflight_fn=lambda: len(
                getattr(state.director, "in_flight_loads", {}) or {}
            ),
            stop_event=state.stop_event,
            vram_tracker=vram_tracker,
            active_interval=float(
                config.get("telemetry.trace_sample_interval_seconds")
            ),
        )
        state.telemetry_sampler = sampler
        from muse.observability.profiles import record_request_observations

        state.telemetry_recorder = init_recorder(
            store,
            enabled=True,
            on_flush=record_request_observations,
        )
        try:
            sampler.sample_once()
        except Exception:
            logger.warning("initial telemetry sample failed", exc_info=True)
        if not sampler.start():
            raise RuntimeError(
                "supervisor shutdown requested during telemetry startup"
            )

        retention_days = config.get("telemetry.retention_days")

        def _prune_loop() -> None:
            # Prune at startup too: a supervisor restarted within the hour
            # would otherwise never prune.
            while True:
                try:
                    store.prune(time.time() - float(retention_days) * 86400)
                except Exception:
                    logger.warning("telemetry prune failed", exc_info=True)
                if state.stop_event.wait(3600):
                    return

        prune_thread = threading.Thread(
            target=_prune_loop,
            daemon=True,
            name="muse-telemetry-prune",
        )
        state.telemetry_prune_thread = prune_thread
        prune_thread.start()
        if state.stop_event.is_set():
            raise RuntimeError(
                "supervisor shutdown requested during telemetry startup"
            )
    except BaseException:
        _shutdown_telemetry(state)
        raise


def run_supervisor(*, host: str, port: int, device: str) -> int:
    """Entry point for `muse serve` (v0.40.0+: lazy load).

    Boot sequence:
      1. Construct a SupervisorState with an empty worker list.
      2. Construct a LoadDirector and hang it off state.director.
      3. Run validate_catalog_at_boot to stamp unservable_reasons.
      4. Start the auto-restart monitor (it watches state.workers, which
         is empty at boot but will fill via director.acquire).
      5. Start the gateway. First request per model triggers the
         director's enable_fn, which spawns the worker.
      6. On shutdown: SIGTERM whatever workers are loaded (could be 0).

    No worker spawn at boot. No first-ready wait. The gateway is
    reachable instantly. Cold-start latency moves from boot to first
    request per model.

    Registers a SupervisorState singleton so admin endpoints under
    `/v1/admin/*` can inspect and mutate the worker list. The monitor
    thread reads `state.workers` directly, so director-triggered worker
    spawns + admin-triggered enable/disable + auto-restart all show up
    in one consistent live list.
    """
    from muse.admin.jobs import get_default_store, reset_default_store
    from muse.cli_impl.gateway import build_gateway

    # Validate the complete configuration before publishing state, replacing
    # the JobStore singleton, registering resources, or starting any thread.
    # Lenient point reads below are therefore operating on an already-proven
    # configuration snapshot for this supervisor boot.
    config.validated_config()
    # The GPU set is fixed for this boot: a listed card that is missing is a
    # startup error, never a silent fallback. Pinning keeps LoadDirector,
    # spawn_worker, Sampler, and /status consistent even if server.gpus in
    # config.yaml is edited live while serving.
    from muse.core.memory_probe import (
        GpuConfigError,
        clear_pinned_gpus,
        pin_configured_gpus,
    )
    try:
        gpus = pin_configured_gpus()
    except GpuConfigError as exc:
        logger.error("%s", exc)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for card in gpus:
        logger.info(
            "using GPU %d (%s, %s, %.1f GB) as pool %s",
            card.index, card.name, card.uuid, card.total_gb, card.pool,
        )

    from muse.cli_impl.gpu_share import build_gpu_share
    from muse.core.gpu_claims import ClaimError
    try:
        gpu_share = build_gpu_share(gpus)
    except ClaimError as exc:
        logger.error("server.gpu_claims: %s", exc)
        print(f"error: server.gpu_claims: {exc}", file=sys.stderr)
        clear_pinned_gpus()
        return 2

    state = SupervisorState(workers=[], device=device, gpu_share=gpu_share)
    set_supervisor_state(state)
    stop_event = state.stop_event
    supervisor_resource_id: str | None = None
    cleanup_complete = True

    def _cleanup_step(label: str, fn: Callable[[], bool | None]) -> None:
        nonlocal cleanup_complete
        try:
            if fn() is False:
                cleanup_complete = False
        except Exception as e:  # noqa: BLE001
            cleanup_complete = False
            logger.warning("%s failed: %s", label, e)

    def _teardown_workers() -> bool:
        worker_result = _shutdown_workers(state.workers)
        return not (
            isinstance(worker_result, WorkerShutdownResult)
            and not worker_result.complete
        )

    def _join_state_thread(
        thread: threading.Thread, *, attr: str, name: str,
        extra_clear: str | None = None,
    ) -> bool:
        stopped = _join_background_thread(thread, name=name)
        if stopped:
            setattr(state, attr, None)
            if extra_clear is not None:
                setattr(state, extra_clear, None)
        return stopped

    def _finalize_supervisor_state() -> None:
        nonlocal cleanup_complete, supervisor_resource_id
        if cleanup_complete and supervisor_resource_id is not None:
            try:
                unregister_process(supervisor_resource_id)
            except ResourceRegistryError as e:
                cleanup_complete = False
                logger.warning("could not unregister supervisor resource: %s", e)
            else:
                supervisor_resource_id = None
                state.supervisor_resource_id = None
        if cleanup_complete:
            clear_supervisor_state()
        else:
            logger.error(
                "supervisor cleanup incomplete; retained ownership state "
                "and resource records for retry/repair"
            )

    with contextlib.ExitStack() as stack:
        stack.callback(clear_pinned_gpus)
        # Registered in reverse teardown order (ExitStack runs LIFO):
        # 1. stop_event.set() (inner finally, before stack unwinds)
        # 2. background threads (auto-reload, idle sweeper, worker monitor)
        # 3. telemetry shutdown
        # 4. worker shutdown
        # 5. admin job-store shutdown
        # 6. unregister supervisor resource + clear singleton state
        stack.callback(_finalize_supervisor_state)

        try:
            # Gateway lifespan permanently closes its JobStore. A same-interpreter
            # supervisor re-entry gets a fresh store, and this exact instance is
            # retained so every startup failure can close it in teardown.
            reset_default_store()
            job_store = state.job_store = get_default_store()
            stack.callback(
                _cleanup_step, "admin job-store shutdown", job_store.shutdown,
            )
            if gpu_share is not None:
                # Runs after the workers have stopped and freed the memory.
                stack.callback(_cleanup_step, "GPU claims cleanup", gpu_share.close)
            stack.callback(_cleanup_step, "worker cleanup", _teardown_workers)
            stack.callback(
                _cleanup_step,
                "telemetry cleanup",
                lambda: _shutdown_telemetry(state),
            )

            state.director = _build_load_director(state)
            # A release-to-zero or completed eviction wakes queued capacity
            # waiters via broadcast.
            state.director.capacity_listener = state.capacity_notifier.notify

            # Permanent servability validation belongs inside the transaction:
            # malformed catalogs or capacity probes must not strand the singleton
            # or any owners initialized before gateway startup.
            validate_catalog_at_boot(state)
            if state.unservable_reasons:
                for mid, reason in sorted(state.unservable_reasons.items()):
                    logger.warning("unservable model %r: %s", mid, reason)

            # Publish each owner handle before calling start(). If thread startup
            # itself fails, the stack unwinds and distinguishes an inert unstarted
            # object from one that actually began running.
            monitor_thread = threading.Thread(
                target=_monitor_workers,
                args=(state.workers, stop_event),
                kwargs={"state": state},
                daemon=True,
                name="muse-monitor",
            )
            state.monitor_thread = monitor_thread
            stack.callback(
                _cleanup_step,
                "worker monitor cleanup",
                lambda t=monitor_thread: _join_state_thread(
                    t, attr="monitor_thread", name="worker monitor",
                ),
            )
            monitor_thread.start()
            logger.info(
                "auto-restart monitor running "
                "(interval=%.1fs, threshold=%d, budget=%d)",
                _MONITOR_INTERVAL,
                _FAILURE_THRESHOLD,
                _MAX_RESTARTS,
            )

            # The registry rejects 0/negative/non-finite intervals (which would
            # busy-loop the sweeper) and falls back to the 30s default.
            sweep_interval = config.get("server.idle_sweep_interval_seconds")
            raw_default_idle = config.get("server.idle_timeout_seconds")
            default_idle_timeout: float | None = (
                raw_default_idle
                if raw_default_idle is not None and raw_default_idle > 0
                else None
            )
            sweeper = IdleSweeper(
                director=state.director,
                catalog_lookup=get_manifest,
                interval_seconds=sweep_interval,
                default_idle_timeout_seconds=default_idle_timeout,
                stop_event=stop_event,
            )
            state.idle_sweeper = sweeper
            sweeper_thread = sweeper.start()
            state.idle_sweeper_thread = sweeper_thread
            stack.callback(
                _cleanup_step,
                "idle sweeper cleanup",
                lambda t=sweeper_thread: _join_state_thread(
                    t,
                    attr="idle_sweeper_thread",
                    name="idle sweeper",
                    extra_clear="idle_sweeper",
                ),
            )
            if gpu_share is not None:
                gpu_share.attach(state.director, sweeper, state.capacity_notifier)
                gpu_share.tick()  # know the other programs before the first request
                share_thread = state.gpu_share_thread = gpu_share.start(stop_event)
                stack.callback(
                    _cleanup_step, "GPU claims watcher cleanup",
                    lambda t=share_thread: _join_state_thread(
                        t, attr="gpu_share_thread", name="GPU claims watcher"),
                )
                logger.info("sharing GPUs with other programs (`gpu-claim list` shows who)")

            logger.info(
                "idle sweeper running (interval=%.1fs, default_idle_timeout=%s)",
                sweep_interval,
                f"{default_idle_timeout:.0f}s" if default_idle_timeout else "off",
            )

            # Silence per-poll httpx INFO chatter ("GET http://127.0.0.1:9001/health")
            # so systemd journals and logs stay focused on lifecycle and request events.
            logging.getLogger("httpx").setLevel(logging.WARNING)
            logging.getLogger("httpcore").setLevel(logging.WARNING)

            # Telemetry is initialized before gateway construction so dashboard
            # routes observe a complete state from their first request.
            if config.get("telemetry.enabled"):
                _init_telemetry(state)
                logger.info(
                    "telemetry enabled (db=%s)",
                    Path(config.get("paths.catalog_dir")).expanduser()
                    / "telemetry.db",
                )
                try:
                    from muse.observability.profiles import sync_profiles_from_sources

                    sync_profiles_from_sources(
                        catalog=_read_catalog(),
                        telemetry_store=state.telemetry_store,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("durable model profile sync at boot failed: %s", exc)

            try:
                pruned = prune_dead_resources()
                if pruned:
                    logger.info("pruned %d dead resource registry record(s)", pruned)
            except ResourceRegistryError as exc:
                logger.warning("could not prune dead resource registry records: %s", exc)

            parent_pid = os.getppid()
            owner_pid = parent_pid if type(parent_pid) is int and parent_pid > 1 else None
            try:
                supervisor_resource_id = register_process(
                    kind="supervisor",
                    pid=os.getpid(),
                    owner_pid=owner_pid,
                    port=port,
                )
                state.supervisor_resource_id = supervisor_resource_id
            except ResourceRegistryError as exc:
                raise ResourceRegistryError(
                    "cannot start an untracked Muse supervisor: "
                    f"{exc}"
                ) from exc
            # Build gateway with a live SupervisorState reference. Routes
            # are derived per-request from state.workers (running-only) so
            # director-spawned workers join the routing table without an
            # app rebuild.
            app = build_gateway(state=state)

            if config.get("server.auto_reload_on_idle"):
                from muse.cli_impl.auto_reload import IdleAutoReloader  # noqa: PLC0415

                reloader = IdleAutoReloader(
                    state=state,
                    stop_event=stop_event,
                    interval_seconds=float(config.get("server.auto_reload_interval_seconds")),
                )
                auto_reload_thread = threading.Thread(
                    target=reloader.run,
                    name="muse-auto-reload",
                    daemon=True,
                )
                state.auto_reload_thread = auto_reload_thread
                stack.callback(
                    _cleanup_step,
                    "auto-reload watcher cleanup",
                    lambda t=auto_reload_thread: _join_state_thread(
                        t, attr="auto_reload_thread", name="auto-reload watcher",
                    ),
                )
                auto_reload_thread.start()

            logger.info(
                "starting gateway on %s:%d (lazy load: %d unservable model(s))",
                host, port, len(state.unservable_reasons),
            )
            # run_uvicorn sets a BOUNDED timeout_graceful_shutdown so the first
            # Ctrl-C exits within a fixed window even when a connection lingers
            # (SSE stream / long inference / idle keep-alive). uvicorn.run's
            # default (None) waits forever, stranding port 8000 and forcing the
            # operator to kill the process before restarting.
            run_uvicorn(
                app, host=host, port=port, shutdown_event=stop_event,
            )
        except KeyboardInterrupt:
            logger.info("shutting down (SIGINT)")
        finally:
            # Signal every background producer before ExitStack joins them.
            stop_event.set()
    if not cleanup_complete:
        return 1
    if state.reload_requested:
        from muse.cli_impl.auto_reload import AUTO_RELOAD_EXIT_CODE  # noqa: PLC0415
        return AUTO_RELOAD_EXIT_CODE
    return 0
