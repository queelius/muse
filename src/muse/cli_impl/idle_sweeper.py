"""IdleSweeper: per-model idle-timeout eviction (v0.40.1).

Background sweeper that unloads loaded models which have been idle (no
requests) for longer than the model's declared `idle_timeout_seconds`,
freeing memory without waiting for traffic-driven LRU eviction.

The sweeper is a CLIENT of LoadDirector's eviction-claim surface.  The
director owns accounting and transient exclusion while the slow worker
shutdown runs; the sweeper owns only timeout selection and scheduling.

Lock discipline mirrors the on-demand LRU eviction path:

  1. Snapshot under `director.lock`. Drop lock.
  2. For each entry, evaluate skip conditions WITHOUT lock:
     - manifest's `capabilities.idle_timeout_seconds` is None or <= 0.
     - `entry.refcount > 0` (in-flight).
     - `time.monotonic() - entry.last_touched_at < idle_timeout`.
     - catalog_lookup raises (KeyError = model removed mid-tick): skip.
  3. Atomically ask the director to re-check identity/refcount/freshness and
     claim the entry.  The claim publishes the same evicting reservation used
     by traffic-driven eviction before removing it from ``loaded``.
  4. Run `director.disable_fn(candidate.model_id)` OUTSIDE the lock, then
     settle the exact claim.  Settlement restores accounting on failure,
     clears every transient marker, records the decision (and, on success,
     a ``model_evict`` telemetry event), and wakes capacity waiters outside
     the director lock.  Memory-pressure LRU eviction settles through the
     same claim lifecycle.

Thread loop: `while not stop_event.is_set(): self.tick();
stop_event.wait(self.interval_seconds)`. The wait()-based sleep allows
fast shutdown when stop_event is set; tick() exceptions are logged with
exc_info and the loop continues so a bug in tick doesn't take down the
sweeper.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from muse.cli_impl.load_director import LoadDirector, LoadEntry

logger = logging.getLogger(__name__)


def idle_timeout(manifest: dict, default: float | None) -> float | None:
    """Effective inactivity limit shared by the sweeper and read-only status."""
    value = (manifest.get("capabilities") or {}).get("idle_timeout_seconds")
    if value is None:
        value = default
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


class IdleSweeper:
    """Background sweeper that idle-evicts loaded models.

    Constructor injection:
      - director: LoadDirector. The sweeper reads `director.loaded`
        under `director.lock`, claims an idle entry with
        `begin_idle_eviction`, calls `director.disable_fn`, and settles the
        claim with `finish_eviction` (which measures memory, logs the
        decision and records telemetry). Never mutates LoadDirector
        internals beyond that public surface.
      - catalog_lookup: Callable[[str], dict]. model_id -> manifest
        dict. Per-tick lookup so a `muse models remove` mid-tick
        cleanly skips that candidate. Implementations should raise
        KeyError when a model is no longer in the catalog; the sweeper
        catches and silently continues.
      - interval_seconds: float. How often the thread loop ticks.
        Default 30.0 (matches `MUSE_IDLE_SWEEP_INTERVAL_SECONDS=30`).
      - default_idle_timeout_seconds: float | None. A GLOBAL default idle
        timeout applied to any model that does not declare its own
        `capabilities.idle_timeout_seconds`. None (the constructor default,
        used by direct callers and tests) means models without a per-model
        timeout are never idle-evicted. The supervisor passes
        `server.idle_timeout_seconds` (`MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS`,
        600 s by default; `<= 0` disables). A per-model
        `idle_timeout_seconds` always takes precedence over this default.
      - stop_event: threading.Event | None. Optional external event so
        the supervisor can share `state.stop_event`. If None, the
        sweeper creates its own and `stop()` flips it.
    """

    def __init__(
        self,
        *,
        director: "LoadDirector",
        catalog_lookup: Callable[[str], dict],
        interval_seconds: float = 30.0,
        default_idle_timeout_seconds: float | None = None,
        stop_event: threading.Event | None = None,
    ):
        self.director = director
        self.catalog_lookup = catalog_lookup
        self.interval_seconds = interval_seconds
        self.default_idle_timeout_seconds = default_idle_timeout_seconds
        self._stop_event = stop_event if stop_event is not None else threading.Event()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def tick(self) -> list[str]:
        """Per-iteration body. Returns list of model_ids evicted on this
        tick.

        Exposed so unit tests can drive the sweeper without spinning up
        the real thread loop. The thread loop in `_run` calls this
        repeatedly between waits.
        """
        # 1. Snapshot under lock; drop lock for filtering.
        with self.director.lock:
            loaded_snapshot = [
                e for e in self.director.loaded.values() if not e.refcount
            ]

        # 2. Filter without lock.
        candidates: list[tuple["LoadEntry", float]] = []
        now = time.monotonic()
        for entry in loaded_snapshot:
            try:
                manifest = self.catalog_lookup(entry.model_id)
            except KeyError:
                # Model removed from catalog mid-tick. Silently skip;
                # LoadDirector cleanup handles it on the next acquire.
                continue
            except Exception:  # noqa: BLE001
                # Any other lookup error: log + skip this entry but
                # keep ticking. Do not let an upstream catalog bug
                # stop idle eviction for OTHER models.
                logger.warning(
                    "idle sweeper: catalog_lookup(%r) raised; skipping",
                    entry.model_id,
                    exc_info=True,
                )
                continue

            idle_timeout_f = idle_timeout(manifest, self.default_idle_timeout_seconds)
            if idle_timeout_f is None or entry.refcount > 0:
                continue

            if now - entry.last_touched_at < idle_timeout_f:
                continue

            candidates.append((entry, idle_timeout_f))

        # 3 + 4 + 5: per candidate, re-check + pop + disable_fn + log.
        evicted_ids: list[str] = []
        for candidate, idle_timeout_f in candidates:
            evicted_id = self._evict_candidate(candidate, idle_timeout_f)
            if evicted_id is not None:
                evicted_ids.append(evicted_id)

        return evicted_ids

    def release_idle(self) -> tuple[list[str], list[tuple[str, str]]]:
        """Unload every loaded model with no request in flight, now.

        The same claim, unload and settle path as `tick`, with a zero idle
        threshold and no per-model timeout. A model with requests in
        flight, a model whose worker serves one (colocated), and a model
        mid-transition are skipped. Returns ``(released, skipped)`` where
        ``skipped`` pairs each model id with its reason: ``in_use``,
        ``colocated_in_use``, ``transitioning`` or ``busy`` (it changed
        between the snapshot and the claim).
        """
        director = self.director
        with director.lock:
            entries = list(director.loaded.values())
            busy_ports = director._busy_worker_ports_locked()
            moving = (
                set(director._blocked_models)
                | set(director._evicting)
                | set(director._worker_transitions)
            )
        released: list[str] = []
        skipped: list[tuple[str, str]] = []
        for entry in sorted(entries, key=lambda e: e.model_id):
            if entry.refcount > 0:
                skipped.append((entry.model_id, "in_use"))
            elif entry.model_id in moving:
                skipped.append((entry.model_id, "transitioning"))
            elif entry.worker_port in busy_ports:
                skipped.append((entry.model_id, "colocated_in_use"))
            elif self._evict_candidate(entry, 0.0, reason="release_idle") is not None:
                released.append(entry.model_id)
            else:
                skipped.append((entry.model_id, "busy"))
        return released, skipped

    def unload_now(self, model_id: str, *, idle_seconds: float, reason: str) -> bool:
        """Unload one model if it has been idle that long. False if it stays."""
        with self.director.lock:
            entry = self.director.loaded.get(model_id)
        return entry is not None and self._evict_candidate(
            entry, idle_seconds, reason=reason) is not None

    def start(self) -> threading.Thread:
        """Start the sweeper thread (daemon=True). Returns the Thread."""
        thread = threading.Thread(
            target=self._run,
            name="muse-idle-sweeper",
            daemon=True,
        )
        thread.start()
        return thread

    def stop(self) -> None:
        """Set the stop_event so the thread exits on its next iteration."""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _evict_candidate(
        self, candidate: "LoadEntry", idle_timeout_f: float, *, reason: str | None = None,
    ) -> str | None:
        """Claim, unload, and settle one exact idle entry generation."""
        try:
            self.catalog_lookup(candidate.model_id)
        except KeyError:
            # Removed between snapshot and now: skip silently.
            return None
        except Exception:  # noqa: BLE001
            logger.warning(
                "idle sweeper: catalog_lookup(%r) raised during candidate handling; skipping",
                candidate.model_id, exc_info=True,
            )
            return None

        claim = self.director.begin_idle_eviction(
            candidate.model_id,
            expected_entry=candidate,
            idle_before=time.monotonic() - idle_timeout_f,
            reason=reason or f"idle_timeout:{int(idle_timeout_f)}s",
        )
        if claim is None:
            return None

        # ---- lock released: slow disable_fn step ----
        try:
            self.director.disable_fn(claim.model_id)
        except BaseException as exc:
            # Settle even for KeyboardInterrupt/SystemExit so a transient
            # marker can never outlive the worker teardown attempt. Preserve
            # those control-flow exceptions after restoring accounting.
            self.director.finish_eviction(claim, success=False, error=exc)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            logger.warning(
                "idle sweeper: disable_fn(%r) raised: %s; accounting restored",
                claim.model_id, exc,
                exc_info=True,
            )
            return None

        if not self.director.finish_eviction(claim, success=True):
            logger.error(
                "idle sweeper: eviction claim for %r was replaced before settlement",
                claim.model_id,
            )
            return None
        return claim.model_id

    def _run(self) -> None:
        """Thread loop body. Runs until `_stop_event` is set."""
        logger.info(
            "idle sweeper: starting (interval=%.1fs)",
            self.interval_seconds,
        )
        while not self._stop_event.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                # Catch-all so a tick bug doesn't kill the sweeper.
                # KeyboardInterrupt / SystemExit pass through.
                logger.exception("IdleSweeper.tick crashed; continuing")
            # wait()-based sleep so stop() unblocks immediately.
            self._stop_event.wait(self.interval_seconds)
        logger.info("idle sweeper: stopped")
