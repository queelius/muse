"""Fail-open Rackmutt Node Lease integration for GPU coordination.

When Muse loads models onto an NVIDIA GPU on a node shared with Rackmutt
(`0.19.0+`), this manager acquires a time-bounded GPU lease from the local
Rackmutt hub before worker startup (preempting conflicting batch jobs on
preemptible nodes), renews the lease in the background while Muse still
hosts models on that GPU, and releases it immediately once the GPU has zero
Muse models loaded or loading — or on supervisor shutdown.

Every error path is strictly fail-open and non-blocking: missing secrets,
unreachable hub, timeouts, or 4xx/5xx responses log a concise warning and
let Muse continue loading locally without crashing or hanging. The
``lease_key`` secret is never written to logs or ``repr()``.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import httpx

from muse.core.memory_probe import GpuCard, gpu_card, is_gpu_pool

logger = logging.getLogger(__name__)

DEFAULT_HUB_URL = "http://127.0.0.1:8790"
DEFAULT_NODE_ID = "gandalf.home"
DEFAULT_SECRETS_PATH = Path("~/.local/state/rackmutt/hub/state/hub/secrets.json")
DEFAULT_HOLDER = "muse"
DEFAULT_TTL_SEC = 180
DEFAULT_WAIT_SEC = 15
DEFAULT_RENEW_INTERVAL_SEC = 60.0
DEFAULT_REASON = "muse model loaded"


@dataclass
class ActiveLease:
    """One active Rackmutt GPU lease held by Muse."""

    lease_id: str
    gpu: str
    pool: str
    expires_at: float
    last_renewed_at: float


def _read_secrets_lease_key(secrets_path: Path) -> str | None:
    """Read ``lease_key`` from Rackmutt's ``secrets.json``, or return None."""
    try:
        raw = secrets_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    key = data.get("lease_key")
    if isinstance(key, str) and key.strip():
        return key.strip()
    return None


def _safe_error_detail(resp: httpx.Response) -> str:
    """Extract a short, secret-free error detail from an HTTP error response."""
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            detail = payload.get("detail") or payload.get("message") or payload.get("error")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()[:160]
    except Exception:  # noqa: BLE001
        pass
    return (resp.reason_phrase or "http error")[:160]


class RackmuttLeaseManager:
    """Per-GPU fail-open Rackmutt Node Lease lifecycle manager."""

    def __init__(
        self,
        *,
        hub_url: str | None = None,
        node_id: str | None = None,
        lease_key: str | None = None,
        secrets_path: Path | str | None = None,
        holder: str = DEFAULT_HOLDER,
        ttl_sec: int = DEFAULT_TTL_SEC,
        preempt: bool = True,
        wait_sec: float = DEFAULT_WAIT_SEC,
        renew_interval_sec: float = DEFAULT_RENEW_INTERVAL_SEC,
        acquire_timeout_sec: float | None = None,
        rpc_timeout_sec: float = 5.0,
        cards: list[GpuCard] | None = None,
        pool_to_gpu_index: Callable[[str], int | None] | None = None,
        stop_event: threading.Event | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        raw_hub = hub_url if hub_url is not None else os.environ.get("RACKMUTT_HUB_URL")
        self.hub_url = (raw_hub or DEFAULT_HUB_URL).strip().rstrip("/")
        raw_node = node_id if node_id is not None else os.environ.get("RACKMUTT_NODE_ID")
        self.node_id = (raw_node or DEFAULT_NODE_ID).strip() or DEFAULT_NODE_ID
        self._explicit_key = lease_key.strip() if isinstance(lease_key, str) and lease_key.strip() else None
        self._secrets_path = (
            Path(secrets_path).expanduser()
            if secrets_path is not None
            else DEFAULT_SECRETS_PATH.expanduser()
        )
        self.holder = holder
        self.ttl_sec = int(ttl_sec)
        self.preempt = bool(preempt)
        self.wait_sec = wait_sec
        self.renew_interval_sec = max(0.05, float(renew_interval_sec))
        self.acquire_timeout_sec = (
            float(acquire_timeout_sec)
            if acquire_timeout_sec is not None
            else max(5.0, float(wait_sec) + 5.0)
        )
        self.rpc_timeout_sec = max(1.0, float(rpc_timeout_sec))

        self._cards = list(cards) if cards is not None else None
        self._pool_to_gpu_index = pool_to_gpu_index
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._local_stop = threading.Event()
        self._client: httpx.Client | None = client
        self._owns_client = client is None

        self._state_lock = threading.Lock()
        self._gpu_locks: dict[str, threading.Lock] = {}
        self._leases: dict[str, ActiveLease] = {}
        self._active_pools_fn: Callable[[], set[str]] | None = None
        self._renew_thread: threading.Thread | None = None
        self._warned_no_key = False
        self._closed = False

    def __repr__(self) -> str:
        with self._state_lock:
            gpus = sorted(self._leases)
        return (
            f"RackmuttLeaseManager(hub_url={self.hub_url!r}, "
            f"node_id={self.node_id!r}, active_gpus={gpus!r})"
        )

    def attach_active_pools_fn(self, fn: Callable[[], set[str]]) -> None:
        """Bind a lock-safe callback returning Muse's currently active GPU pools."""
        with self._state_lock:
            self._active_pools_fn = fn

    def active_leases(self) -> dict[str, ActiveLease]:
        """Return a shallow snapshot of active leases keyed by GPU index string."""
        with self._state_lock:
            return dict(self._leases)

    def resolve_gpu(self, pool: str) -> str | None:
        """Map a Muse pool name (``'cuda'`` / ``'cuda:<n>'``) to a GPU index string."""
        if not is_gpu_pool(pool):
            return None
        try:
            if self._pool_to_gpu_index is not None:
                index = self._pool_to_gpu_index(pool)
            else:
                card = gpu_card(pool, cards=self._cards)
                index = None if card is None else card.index
        except Exception:  # noqa: BLE001
            return None
        if index is None or isinstance(index, bool):
            return None
        return str(int(index))

    def has_lease(self, pool: str) -> bool:
        """Fast lock-free-of-IO check for whether Muse already holds a lease on ``pool``."""
        gpu = self.resolve_gpu(pool)
        if gpu is None:
            return False
        with self._state_lock:
            return gpu in self._leases

    def ensure_lease(self, pool: str, *, reason: str = DEFAULT_REASON) -> bool:
        """Acquire a lease for ``pool`` if not already held. Fail-open on any error."""
        gpu = self.resolve_gpu(pool)
        if gpu is None:
            return False
        with self._state_lock:
            if self._closed:
                return False
            if gpu in self._leases:
                return True
        with self._gpu_lock(gpu):
            with self._state_lock:
                if self._closed:
                    return False
                if gpu in self._leases:
                    return True
            return self._acquire_locked(gpu, pool, reason=reason)

    def renew_once(self) -> None:
        """Renew every active lease whose GPU still has Muse models; release stale ones."""
        with self._state_lock:
            if self._closed:
                return
            gpus = list(self._leases.keys())
        for gpu in gpus:
            if self._is_stopping():
                return
            with self._gpu_lock(gpu):
                with self._state_lock:
                    if self._closed:
                        return
                    lease = self._leases.get(gpu)
                if lease is None:
                    continue
                if not self._gpu_still_active(gpu):
                    self._release_locked(gpu, lease)
                    continue
                self._renew_locked(gpu, lease)

    def release_unused(self, active_pools: set[str]) -> list[str]:
        """Immediately release leases for any GPU no longer in ``active_pools``."""
        active_gpus = {
            gpu for pool in active_pools if (gpu := self.resolve_gpu(pool)) is not None
        }
        with self._state_lock:
            candidates = [gpu for gpu in self._leases if gpu not in active_gpus]
        released: list[str] = []
        for gpu in candidates:
            with self._gpu_lock(gpu):
                # Re-check live state under the per-GPU lock so a concurrent
                # acquire that just pinned this pool does not lose its lease.
                if self._gpu_still_active(gpu):
                    continue
                with self._state_lock:
                    lease = self._leases.get(gpu)
                if lease is None:
                    continue
                if self._release_locked(gpu, lease):
                    released.append(lease.lease_id)
        return released

    def release_all(self) -> list[str]:
        """Best-effort release of every currently held lease (used on shutdown)."""
        with self._state_lock:
            gpus = list(self._leases.keys())
        released: list[str] = []
        for gpu in gpus:
            with self._gpu_lock(gpu):
                with self._state_lock:
                    lease = self._leases.get(gpu)
                if lease is None:
                    continue
                if self._release_locked(gpu, lease):
                    released.append(lease.lease_id)
        return released

    def start(self) -> threading.Thread | None:
        """Start the background lease-renewer daemon thread if not already running."""
        with self._state_lock:
            if self._closed or self._stop_event.is_set():
                return None
            existing = self._renew_thread
            if existing is not None and existing.is_alive() is True:
                return existing
            self._local_stop.clear()
            thread = threading.Thread(
                target=self._renew_loop,
                name="muse-rackmutt-lease-renewer",
                daemon=True,
            )
            self._renew_thread = thread
            thread.start()
            return thread

    def stop(self, *, timeout: float = 5.0) -> bool:
        """Stop and join the background renewer thread."""
        self._local_stop.set()
        with self._state_lock:
            thread = self._renew_thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        try:
            thread.join(timeout=timeout)
        except RuntimeError:
            if thread.is_alive() is not True:
                with self._state_lock:
                    if self._renew_thread is thread:
                        self._renew_thread = None
                return True
            return False
        alive = thread.is_alive() is True
        if not alive:
            with self._state_lock:
                if self._renew_thread is thread:
                    self._renew_thread = None
        return not alive

    def close(self) -> bool:
        """Stop renewal, release all active leases, and close owned HTTP client."""
        stopped = self.stop()
        with self._state_lock:
            self._closed = True
        try:
            self.release_all()
        finally:
            if self._owns_client:
                with self._state_lock:
                    client = self._client
                    self._client = None
                if client is not None:
                    try:
                        client.close()
                    except Exception:  # noqa: BLE001
                        pass
        return stopped

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _is_stopping(self) -> bool:
        return self._local_stop.is_set() or self._stop_event.is_set()

    def _renew_loop(self) -> None:
        # Poll short slices when sharing an external stop_event so either
        # stop() or supervisor shutdown wakes this loop promptly.
        slice_sec = min(1.0, self.renew_interval_sec)
        next_tick = time.monotonic() + self.renew_interval_sec
        while not self._is_stopping():
            remaining = next_tick - time.monotonic()
            if remaining <= 0.0:
                try:
                    self.renew_once()
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "rackmutt lease renewer tick failed; continuing fail-open",
                        exc_info=True,
                    )
                next_tick = time.monotonic() + self.renew_interval_sec
                continue
            wait_for = min(slice_sec, remaining)
            if self._local_stop.wait(wait_for) or self._stop_event.is_set():
                return

    def _gpu_lock(self, gpu: str) -> threading.Lock:
        with self._state_lock:
            lock = self._gpu_locks.get(gpu)
            if lock is None:
                lock = threading.Lock()
                self._gpu_locks[gpu] = lock
            return lock

    def _gpu_still_active(self, gpu: str) -> bool:
        with self._state_lock:
            fn = self._active_pools_fn
        if fn is None:
            return True
        try:
            active_pools = fn()
        except Exception:  # noqa: BLE001
            # Fail-safe: keep lease alive if state inspection raises.
            return True
        return any(self.resolve_gpu(pool) == gpu for pool in active_pools)

    def _get_lease_key(self) -> str | None:
        if self._explicit_key is not None:
            return self._explicit_key
        env_key = os.environ.get("RACKMUTT_LEASE_KEY")
        if isinstance(env_key, str) and env_key.strip():
            return env_key.strip()
        key = _read_secrets_lease_key(self._secrets_path)
        if key is not None:
            with self._state_lock:
                self._warned_no_key = False
            return key
        with self._state_lock:
            should_warn = not self._warned_no_key
            self._warned_no_key = True
        if should_warn:
            logger.warning(
                "rackmutt lease_key unavailable (set RACKMUTT_LEASE_KEY or check %s); "
                "continuing fail-open without GPU leasing",
                self._secrets_path,
            )
        return None

    def _get_client(self) -> httpx.Client:
        with self._state_lock:
            if self._client is None:
                self._client = httpx.Client(trust_env=False)
            return self._client

    def _acquire_locked(self, gpu: str, pool: str, *, reason: str) -> bool:
        """Send POST /v1/nodes/{node_id}/leases. Caller holds ``_gpu_lock(gpu)``."""
        key = self._get_lease_key()
        if key is None:
            return False
        url = f"{self.hub_url}/v1/nodes/{quote(self.node_id, safe='')}/leases"
        payload = {
            "holder": self.holder,
            "gpus": [gpu],
            "ttl_sec": self.ttl_sec,
            "preempt": self.preempt,
            "wait_sec": self.wait_sec,
            "reason": reason,
        }
        timeout = httpx.Timeout(
            self.acquire_timeout_sec,
            connect=min(3.0, self.acquire_timeout_sec),
        )
        try:
            resp = self._get_client().post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "rackmutt lease acquire failed for node=%s gpu=%s (%s); continuing fail-open",
                self.node_id, gpu, type(exc).__name__,
            )
            return False
        if resp.status_code != 200:
            logger.warning(
                "rackmutt lease acquire failed for node=%s gpu=%s (HTTP %d: %s); "
                "continuing fail-open",
                self.node_id, gpu, resp.status_code, _safe_error_detail(resp),
            )
            return False
        try:
            body = resp.json()
            lease_obj = body["lease"]
            lease_id = str(lease_obj["id"]).strip()
            if not lease_id:
                raise ValueError("empty lease id")
            expires_at = float(lease_obj.get("expires_at") or 0.0)
            status = str(body.get("status") or "active")
            preempted = body.get("preempted_jobs") or []
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "rackmutt lease acquire returned unexpected response for node=%s gpu=%s (%s); "
                "continuing fail-open",
                self.node_id, gpu, type(exc).__name__,
            )
            return False
        with self._state_lock:
            self._leases[gpu] = ActiveLease(
                lease_id=lease_id,
                gpu=gpu,
                pool=pool,
                expires_at=expires_at,
                last_renewed_at=time.monotonic(),
            )
        self.start()
        logger.info(
            "rackmutt lease acquired: id=%s node=%s gpu=%s status=%s preempted=%d",
            lease_id, self.node_id, gpu, status, len(preempted),
        )
        return True

    def _renew_locked(self, gpu: str, lease: ActiveLease) -> bool:
        """Send PATCH /v1/leases/{lease_id}. Caller holds ``_gpu_lock(gpu)``."""
        key = self._get_lease_key()
        if key is None:
            return False
        url = f"{self.hub_url}/v1/leases/{quote(lease.lease_id, safe='')}"
        timeout = httpx.Timeout(
            self.rpc_timeout_sec,
            connect=min(2.0, self.rpc_timeout_sec),
        )
        try:
            resp = self._get_client().patch(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json={"ttl_sec": self.ttl_sec},
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "rackmutt lease renew failed for id=%s gpu=%s (%s); continuing fail-open",
                lease.lease_id, gpu, type(exc).__name__,
            )
            return False
        if resp.status_code == 200:
            expires_at = lease.expires_at
            try:
                body = resp.json()
                expires_at = float(body.get("lease", {}).get("expires_at") or expires_at)
            except Exception:  # noqa: BLE001
                pass
            with self._state_lock:
                current = self._leases.get(gpu)
                if current is not None and current.lease_id == lease.lease_id:
                    current.expires_at = expires_at
                    current.last_renewed_at = time.monotonic()
            logger.debug(
                "rackmutt lease renewed: id=%s gpu=%s ttl_sec=%d",
                lease.lease_id, gpu, self.ttl_sec,
            )
            return True
        if resp.status_code == 404:
            logger.warning(
                "rackmutt lease %s on gpu=%s expired or missing (HTTP 404); re-acquiring",
                lease.lease_id, gpu,
            )
            with self._state_lock:
                current = self._leases.get(gpu)
                if current is not None and current.lease_id == lease.lease_id:
                    self._leases.pop(gpu, None)
            if self._gpu_still_active(gpu):
                return self._acquire_locked(gpu, lease.pool, reason=DEFAULT_REASON)
            return False
        logger.warning(
            "rackmutt lease renew failed for id=%s gpu=%s (HTTP %d: %s); "
            "continuing fail-open",
            lease.lease_id, gpu, resp.status_code, _safe_error_detail(resp),
        )
        return False

    def _release_locked(self, gpu: str, lease: ActiveLease) -> bool:
        """Remove local lease and send DELETE /v1/leases/{lease_id}. Caller holds ``_gpu_lock(gpu)``."""
        with self._state_lock:
            current = self._leases.get(gpu)
            if current is None or current.lease_id != lease.lease_id:
                return False
            self._leases.pop(gpu, None)

        key = self._get_lease_key()
        if key is None:
            return False
        url = f"{self.hub_url}/v1/leases/{quote(lease.lease_id, safe='')}"
        timeout = httpx.Timeout(
            self.rpc_timeout_sec,
            connect=min(2.0, self.rpc_timeout_sec),
        )
        try:
            resp = self._get_client().delete(
                url,
                headers={"Authorization": f"Bearer {key}"},
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "rackmutt lease release failed for id=%s gpu=%s (%s); continuing fail-open",
                lease.lease_id, gpu, type(exc).__name__,
            )
            return False
        if resp.status_code == 200:
            logger.info("rackmutt lease released: id=%s gpu=%s", lease.lease_id, gpu)
            return True
        if resp.status_code == 404:
            logger.debug(
                "rackmutt lease already released or expired: id=%s gpu=%s",
                lease.lease_id, gpu,
            )
            return True
        logger.warning(
            "rackmutt lease release failed for id=%s gpu=%s (HTTP %d: %s); "
            "continuing fail-open",
            lease.lease_id, gpu, resp.status_code, _safe_error_detail(resp),
        )
        return False
