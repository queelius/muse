"""In-memory tracker for long-running admin operations (jobs).

A job row in the operation table (`muse.admin.spec`) answers 202 with a
job id. Its body runs in a daemon thread inside the server: a plain
function `body(ctx, **params) -> dict` that reports progress through
`ctx.emit(line)`. Log records that the body's own thread produces at INFO
or above are copied into the job log too, so library stage markers (pip,
downloads) show up without extra plumbing. Clients poll
GET /v1/admin/jobs/{id}; `log_offset` counts lines dropped from the front
of a long log, so `log_offset + index` is a line's stable number.

Jobs persist for ten minutes after they finish and are reaped lazily on
every read. States: pending -> running -> (done | failed). A body whose
result carries a nonzero `returncode` fails the job with that code.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

logger = logging.getLogger(__name__)

_RETENTION_SECONDS = 600.0  # ten minutes
_MAX_JOBS = 100
_LOG_MAX_LINES = 2000
_FAILURE_OUTPUT_LINES = 40


class JobStoreFullError(RuntimeError):
    """Raised when every bounded job slot is still active."""


class JobStoreShuttingDownError(RuntimeError):
    """Raised when work is submitted after shutdown has begun."""


@dataclass
class Job:
    """One admin job. `thread` and `finished_at_monotonic` are not serialized."""

    job_id: str
    op: str
    model_id: str
    state: str = "pending"
    started_at: str = ""
    finished_at: str | None = None
    result: dict | None = None
    error: str | None = None
    log_lines: list[str] = field(default_factory=list)
    log_offset: int = 0
    thread: Any = field(default=None, repr=False)
    finished_at_monotonic: float | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "op": self.op,
            "model_id": self.model_id,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "log_offset": self.log_offset,
            "log_lines": list(self.log_lines),
        }


class JobStore:
    """Thread-safe in-memory job map with lazy expiry and a hard size bound.

    Creating a job evicts the oldest finished entry when the map is full.
    If every slot is still active, creation raises `JobStoreFullError`.
    """

    def __init__(self, retention_seconds: float = _RETENTION_SECONDS, max_jobs: int = _MAX_JOBS):
        if max_jobs <= 0:
            raise ValueError("max_jobs must be greater than zero")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._retention = retention_seconds
        self._max_jobs = max_jobs
        self._shutting_down = False

    def create(self, op: str, model_id: str) -> Job:
        job = Job(
            job_id=uuid.uuid4().hex,
            op=op,
            model_id=model_id,
            state="pending",
            started_at=_now_iso(),
        )
        with self._lock:
            if self._shutting_down:
                raise JobStoreShuttingDownError("admin job store is shutting down")
            self._reap_expired()
            self._make_room_for_job()
            self._jobs[job.job_id] = job
        logger.info("job %s created (op=%s, model=%s)", job.job_id, op, model_id)
        return job

    def update(self, job_id: str, **fields: Any) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            for k, v in fields.items():
                setattr(job, k, v)
            if job.state in ("done", "failed") and job.finished_at_monotonic is None:
                job.finished_at = _now_iso()
                job.finished_at_monotonic = time.monotonic()
            return job

    def append_log(self, job_id: str, line: str) -> None:
        """Append one log line, dropping the oldest past the bound."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.log_lines.append(line)
            excess = len(job.log_lines) - _LOG_MAX_LINES
            if excess > 0:
                del job.log_lines[:excess]
                job.log_offset += excess

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._reap_expired()
            return self._jobs.get(job_id)

    def has_active_jobs(self) -> bool:
        with self._lock:
            return any(job.state in ("pending", "running") for job in self._jobs.values())

    def list_recent(self) -> list[Job]:
        """Return jobs newest-first."""
        with self._lock:
            self._reap_expired()
            return list(reversed(self._jobs.values()))

    def start_thread(self, job_id: str, thread: threading.Thread) -> None:
        """Atomically attach and start a job thread unless shutdown won."""
        with self._lock:
            if self._shutting_down:
                raise JobStoreShuttingDownError("admin job store is shutting down")
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"unknown admin job {job_id!r}")
            if job.thread is not None:
                raise RuntimeError(f"admin job {job_id!r} already owns a thread")
            job.thread = thread
            try:
                thread.start()
            except Exception:
                job.thread = None
                raise

    def shutdown(self, timeout: float = 5.0) -> bool:
        """Close the store and join live job threads within one shared budget.

        Returns True when every job thread has stopped. Threads are daemons,
        so any left running end with the process.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._lock:
            self._shutting_down = True
            threads = [j.thread for j in self._jobs.values() if j.thread is not None]
        for t in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                t.join(timeout=remaining)
            except Exception as e:  # noqa: BLE001
                logger.warning("error joining job thread: %s", e)
        return all(_thread_stopped(t) for t in threads)

    def _make_room_for_job(self) -> None:
        """Evict finished history or reject when all slots are live. Caller holds the lock."""
        while len(self._jobs) >= self._max_jobs:
            evict_id = next(
                (jid for jid, job in self._jobs.items() if _job_is_evictable(job)),
                None,
            )
            if evict_id is None:
                raise JobStoreFullError(
                    f"admin job capacity reached ({self._max_jobs} active jobs)"
                )
            self._jobs.pop(evict_id, None)

    def _reap_expired(self) -> None:
        """Drop finished jobs older than the retention window. Caller holds the lock."""
        if self._retention <= 0:
            return
        cutoff = time.monotonic() - self._retention
        expired = [
            jid for jid, j in self._jobs.items()
            if j.finished_at_monotonic is not None and j.finished_at_monotonic < cutoff
            and _job_is_evictable(j)
        ]
        for jid in expired:
            self._jobs.pop(jid, None)


@dataclass
class JobContext:
    """What a job body gets: its job and a way to log progress."""

    job: Job
    store: JobStore

    def emit(self, line: str = "") -> None:
        for part in str(line).splitlines() or [""]:
            self.store.append_log(self.job.job_id, part)


class _ThreadLogHandler(logging.Handler):
    """Copy INFO+ records from one thread into a job log."""

    def __init__(self, thread_id: int, emit: Callable[[str], None]) -> None:
        super().__init__(level=logging.INFO)
        self._thread_id = thread_id
        self._sink = emit

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self._thread_id:
            return
        try:
            self._sink(record.getMessage())
        except Exception:  # noqa: BLE001
            pass


def run_job(store: JobStore, job: Job, body: Callable[..., Any], **params: Any) -> None:
    """Run ``body(ctx, **params)`` and record its outcome on ``job``.

    An exception fails the job with its message (an OperationError's
    message, or a failed command's output tail). A result dict with a
    nonzero ``returncode`` fails it with that code.
    """
    store.update(job.job_id, state="running")
    ctx = JobContext(job, store)
    handler = _ThreadLogHandler(threading.get_ident(), ctx.emit)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        result = body(ctx, **params)
    except subprocess.CalledProcessError as exc:
        _emit_output_tail(ctx, exc)
        store.update(job.job_id, state="failed", error=str(exc), result={"returncode": 1})
    except Exception as exc:  # noqa: BLE001
        message = getattr(exc, "message", None) or str(exc) or type(exc).__name__
        if getattr(exc, "code", None) is None:
            logger.exception("admin job %s (%s) failed", job.job_id, job.op)
        store.update(job.job_id, state="failed", error=message, result={"returncode": 1})
    else:
        result = dict(result or {})
        rc = result.setdefault("returncode", 0)
        if rc:
            store.update(
                job.job_id, state="failed", result=result,
                error=result.get("error") or f"exit {rc}",
            )
        else:
            store.update(job.job_id, state="done", result=result)
    finally:
        root.removeHandler(handler)


def _emit_output_tail(ctx: JobContext, exc: subprocess.CalledProcessError) -> None:
    for stream in (exc.stdout, exc.stderr):
        if not stream:
            continue
        text = stream.decode(errors="replace") if isinstance(stream, bytes) else str(stream)
        for line in text.splitlines()[-_FAILURE_OUTPUT_LINES:]:
            ctx.emit(line)


def _job_is_evictable(job: Job) -> bool:
    """A finished job whose thread has stopped can be forgotten."""
    return bool(
        job.state in ("done", "failed")
        and (job.thread is None or _thread_stopped(job.thread))
    )


def _thread_stopped(thread: Any) -> bool:
    try:
        return thread.is_alive() is not True
    except RuntimeError:
        return True
    except Exception:  # noqa: BLE001
        return False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_default_store: JobStore | None = None


def get_default_store() -> JobStore:
    global _default_store
    if _default_store is None:
        _default_store = JobStore()
    return _default_store


def reset_default_store() -> None:
    """Test hook: drop the singleton so next get_default_store rebuilds it."""
    global _default_store
    _default_store = None
