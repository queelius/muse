"""Periodic sampler: free VRAM/RAM + loaded/in-flight model counts.

`Sampler` runs a daemon thread that periodically records a `sample`
telemetry event via the shared `record` function (Task 4's recorder).
Each sample captures a point-in-time view of resource pressure:

- `free_vram_gb`: live free VRAM via `gpu_free_gb()` (None on a CPU-only
  host or when pynvml is unavailable; passed through as-is, never
  coerced to 0.0, since that would fabricate data the nullable store
  column is designed to represent honestly).
- `free_ram_gb`: live free host RAM via `cpu_free_gb()`.
- `loaded_count`: number of currently loaded models (`len(loaded_fn())`).
- `in_flight_count`: whatever `inflight_fn()` returns. The supervisor
  passes the number of in-flight COLD LOADS (`len(director.in_flight_loads)`),
  not in-flight requests.

`gpu_free_gb` and `cpu_free_gb` are imported at module top (not
called through an indirection layer) so tests can monkeypatch this
module's globals directly; `sample_once` must reference the bare
names so patched globals are actually observed at call time.
"""
from __future__ import annotations

from collections.abc import Mapping
import logging
import threading
import time
from typing import Any, Callable

from muse.core.memory_probe import cpu_free_gb, gpu_free_gb, gpu_total_gb
from muse.core import memory_probe as _memory_probe


def _sample_cards_vram() -> tuple[float | None, float | None, dict[str, float]]:
    """(free, total, per_pool_used) VRAM across muse's configured GPU cards.

    One card reads via the module-top no-arg functions (preserving monkeypatch
    hooks and single-GPU ``"cuda"`` behavior). With several cards, each card's
    used VRAM is recorded under its pool name (``"cuda:0"``, ``"cuda:1"``, ...)
    so per-request VRAM tracking isolates each model to its own card, while
    the aggregate free/total describes muse's whole GPU set for ``sample``
    telemetry events.
    """
    try:
        cards = _memory_probe.configured_gpus()
    except Exception:  # noqa: BLE001 - a sample must never raise
        cards = []
    if len(cards) <= 1:
        free = gpu_free_gb()
        total = gpu_total_gb()
        per_pool: dict[str, float] = {}
        if free is not None and total is not None:
            per_pool["cuda"] = max(0.0, total - free)
        return free, total, per_pool
    free_list: list[float | None] = []
    total_list: list[float | None] = []
    per_pool = {}
    for card in cards:
        f = gpu_free_gb(card.position)
        t = gpu_total_gb(card.position)
        free_list.append(f)
        total_list.append(t)
        if f is not None and t is not None:
            per_pool[card.pool] = max(0.0, t - f)
    if any(v is None for v in free_list) or any(v is None for v in total_list):
        return None, None, per_pool
    return sum(free_list), sum(total_list), per_pool


def _all_cards_vram() -> tuple[float | None, float | None]:
    """(free, total) VRAM summed over every card muse uses."""
    free, total, _ = _sample_cards_vram()
    return free, total
from muse.observability._lifecycle import finite_number, join_bounded
from muse.observability.recorder import record

logger = logging.getLogger(__name__)

_DEFAULT_STOP_TIMEOUT = 5.0


class VramTracker:
    """Associate global GPU working-set peaks with active request ids.

    NVML reports device-wide memory, which is the right measurement for the
    dashboard's resident-working-set claim: it includes every Muse worker and
    makes model swaps visible. Each sample observed while a request is active
    updates that request's maximum. CPU-only and unsupported hosts remain
    honest by returning ``None`` rather than fabricating zero VRAM.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, float | None] = {}
        self._active_by_pool: dict[str, dict[str, float]] = {}
        self._wake_fn: Callable[[], None] | None = None

    def set_wake_fn(self, wake_fn: Callable[[], None]) -> None:
        self._wake_fn = wake_fn

    def begin(self, request_id: str) -> None:
        with self._lock:
            was_empty = not self._active
            self._active[request_id] = None
            self._active_by_pool[request_id] = {}
        if was_empty and self._wake_fn is not None:
            self._wake_fn()

    def observe(
        self,
        used_gb: float | None,
        *,
        per_pool: Mapping[str, float] | None = None,
    ) -> None:
        if used_gb is None and not per_pool:
            return
        with self._lock:
            if used_gb is not None:
                for request_id, peak in self._active.items():
                    if peak is None or used_gb > peak:
                        self._active[request_id] = used_gb
            if per_pool:
                for peaks in self._active_by_pool.values():
                    for pool, val in per_pool.items():
                        if val is None:
                            continue
                        prev = peaks.get(pool)
                        if prev is None or val > prev:
                            peaks[pool] = val

    def finish(self, request_id: str, *, pool: str | None = None) -> float | None:
        with self._lock:
            overall = self._active.pop(request_id, None)
            by_pool = self._active_by_pool.pop(request_id, None) or {}
        if pool is not None:
            if pool in by_pool:
                return by_pool[pool]
            # For a specific multi-GPU card ("cuda:0", "cuda:1", ...), never
            # fall back to the cross-card aggregate sum; returning None avoids
            # corrupting model-profiles.json with another card's VRAM.
            if pool.startswith("cuda:"):
                return None
        return overall

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)


class Sampler:
    """Background daemon that periodically records a `sample` event.

    `stop_event` is an optional external `threading.Event`. Pass the
    supervisor-wide `state.stop_event` so a single Ctrl+C / SIGTERM
    unblocks this sampler's loop along with every other supervisor-owned
    daemon thread (mirrors `IdleSweeper`'s `stop_event` parameter). If
    omitted, the sampler creates its own private Event (unchanged
    behavior for existing callers/tests).
    """

    def __init__(
        self,
        *,
        interval: float,
        loaded_fn: Callable[[], dict[str, Any]],
        inflight_fn: Callable[[], int],
        record_fn: Callable[..., None] = record,
        stop_event: threading.Event | None = None,
        stop_timeout: float = _DEFAULT_STOP_TIMEOUT,
        vram_tracker: VramTracker | None = None,
        active_interval: float = 0.25,
    ) -> None:
        self.interval = finite_number(interval, "interval")
        self._stop_timeout = finite_number(stop_timeout, "stop_timeout")
        self.active_interval = finite_number(active_interval, "active_interval")
        self.loaded_fn = loaded_fn
        self.inflight_fn = inflight_fn
        self.record_fn = record_fn
        self._owns_stop = stop_event is None
        self._stop = stop_event if stop_event is not None else threading.Event()
        self.vram_tracker = vram_tracker
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._lifecycle_lock = threading.Lock()
        if self.vram_tracker is not None:
            self.vram_tracker.set_wake_fn(self.wake)

    def wake(self) -> None:
        """Interrupt the idle wait so active-request sampling starts now."""
        self._wake.set()

    def sample_once(self) -> None:
        free_vram_gb, total_vram_gb, per_pool_used = _sample_cards_vram()
        gpu_used_gb = None
        if free_vram_gb is not None and total_vram_gb is not None:
            gpu_used_gb = max(0.0, total_vram_gb - free_vram_gb)
        free_ram_gb = cpu_free_gb()
        loaded_count = len(self.loaded_fn())
        in_flight_count = self.inflight_fn()
        self.record_fn(
            "sample",
            free_vram_gb=free_vram_gb,
            gpu_used_gb=gpu_used_gb,
            free_ram_gb=free_ram_gb,
            loaded_count=loaded_count,
            in_flight_count=in_flight_count,
        )
        if self.vram_tracker is not None:
            self.vram_tracker.observe(gpu_used_gb, per_pool=per_pool_used)

    def start(self) -> bool:
        """Start sampling unless an externally-owned stop is already set."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive() is True:
                # A thread still unwinding after a timed-out stop is not a
                # successful restart: it will exit as soon as its current
                # sample settles because the stop Event remains set.
                return not self._stop.is_set()
            self._thread = None
            if self._owns_stop:
                self._stop.clear()
            elif self._stop.is_set():
                # Clearing a supervisor-owned Event here could resurrect its
                # monitor/sweeper after SIGINT raced telemetry initialization.
                return False
            self._wake.clear()
            thread = threading.Thread(
                target=self._run, name="telemetry-sampler", daemon=True
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._thread = None
                raise
            return True

    def stop(self) -> bool:
        """Stop within a fixed bound, retaining a live handle on timeout."""
        with self._lifecycle_lock:
            self._stop.set()
            self._wake.set()
            thread = self._thread
            if not join_bounded(
                thread, self._stop_timeout,
                label="telemetry sampler", logger=logger,
            ):
                return False
            if thread is not None and self._thread is thread:
                self._thread = None
            return True

    def _run(self) -> None:
        last_sample_at: float | None = None
        min_spacing = min(self.interval, self.active_interval)
        while not self._stop.is_set():
            active = self.vram_tracker is not None and self.vram_tracker.active_count > 0
            interval = self.active_interval if active else self.interval
            # There is no stdlib primitive that waits on both Events. Poll the
            # shared supervisor stop at a low-cost 250ms ceiling while using
            # _wake for immediate transition from idle to active cadence without
            # ever bypassing the minimum active_interval spacing.
            now = time.monotonic()
            deadline = now + interval
            min_next = (
                last_sample_at + min_spacing
                if last_sample_at is not None
                else now
            )
            while not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if self._wake.wait(min(remaining, 0.25)):
                    self._wake.clear()
                    if self._stop.is_set():
                        break
                    deadline = min(deadline, max(time.monotonic(), min_next))
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self.sample_once()
            except Exception:
                logger.warning("sampler: sample_once failed", exc_info=True)
            last_sample_at = time.monotonic()
