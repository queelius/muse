"""Safe idle auto-reload watcher for editable Muse repo deployments.

When ``server.auto_reload_on_idle`` is enabled and Muse is running from a git
checkout, :class:`IdleAutoReloader` watches the repository's resolved ``HEAD``
commit SHA (via direct ``.git/HEAD`` file reads — no subprocesses, and
uncommitted working-tree edits are ignored so half-written edits never trigger
a crash).

Once ``HEAD`` advances to a new commit, the watcher waits until Muse has:
  - zero in-flight inference requests (all director refcounts == 0),
  - zero in-flight cold model loads, and
  - zero running/pending admin jobs
for ``quiet_checks`` consecutive intervals, then sets ``state.reload_requested``
and sends ``SIGTERM`` to the supervisor so ``run_supervisor`` shuts down
cleanly and exits with code ``75`` (``EX_TEMPFAIL``). Under systemd with
``Restart=on-failure``, the service restarts cleanly onto the new commit while
manual ``systemctl stop`` still exits ``0`` and stays stopped.
"""
from __future__ import annotations

import logging
import os
import signal
import threading
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

AUTO_RELOAD_EXIT_CODE = 75


def find_repo_root(start: Path | None = None) -> Path | None:
    """Walk upward from ``start`` (default: ``muse`` package dir) to find ``.git``."""
    if start is None:
        import muse  # noqa: PLC0415
        start = Path(muse.__file__).resolve().parent
    else:
        start = Path(start).resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _resolve_git_dir(repo_root: Path) -> Path | None:
    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        try:
            text = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return None
        if text.startswith("gitdir:"):
            raw = text.split(":", 1)[1].strip()
            git_dir = Path(raw)
            return git_dir if git_dir.is_absolute() else (repo_root / git_dir).resolve()
    return None


def read_git_head_sha(repo_root: Path) -> str | None:
    """Resolve ``HEAD`` in ``repo_root`` to its commit SHA without spawning git."""
    git_dir = _resolve_git_dir(repo_root)
    if git_dir is None:
        return None
    head_file = git_dir / "HEAD"
    try:
        head = head_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    if not head:
        return None
    if not head.startswith("ref:"):
        return head

    ref_name = head.split(":", 1)[1].strip()
    # Direct loose ref (check git_dir and common commondir for worktrees).
    search_dirs = [git_dir]
    commondir_file = git_dir / "commondir"
    if commondir_file.is_file():
        try:
            rel = commondir_file.read_text(encoding="utf-8", errors="ignore").strip()
            if rel:
                common = Path(rel)
                search_dirs.append(common if common.is_absolute() else (git_dir / common).resolve())
        except OSError:
            pass

    for base in search_dirs:
        ref_path = base / ref_name
        if ref_path.is_file():
            try:
                sha = ref_path.read_text(encoding="utf-8", errors="ignore").strip()
                if sha:
                    return sha
            except OSError:
                pass
        packed = base / "packed-refs"
        if packed.is_file():
            try:
                for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split(None, 1)
                    if len(parts) == 2 and parts[1] == ref_name:
                        return parts[0]
            except OSError:
                pass
    return None


def is_supervisor_idle(state: Any) -> bool:
    """True when no inference requests, cold loads, or admin jobs are active."""
    director = getattr(state, "director", None)
    if director is not None:
        with director.lock:
            if director.in_flight_loads:
                return False
            if any(entry.refcount > 0 for entry in director.loaded.values()):
                return False
    job_store = getattr(state, "job_store", None)
    if job_store is not None:
        try:
            for job in job_store.list_jobs():
                if getattr(job, "state", None) in ("pending", "running"):
                    return False
        except Exception:  # noqa: BLE001
            return False
    return True


class IdleAutoReloader:
    """Poll git HEAD and trigger a graceful restart once Muse is idle."""

    def __init__(
        self,
        *,
        state: Any,
        stop_event: threading.Event,
        repo_root: Path | None = None,
        interval_seconds: float = 30.0,
        quiet_checks: int = 2,
        read_sha: Callable[[Path], str | None] = read_git_head_sha,
        is_idle: Callable[[Any], bool] = is_supervisor_idle,
        trigger_shutdown: Callable[[], None] | None = None,
    ) -> None:
        self._state = state
        self._stop_event = stop_event
        self._repo_root = repo_root if repo_root is not None else find_repo_root()
        self._interval = max(1.0, float(interval_seconds))
        self._quiet_checks = max(1, int(quiet_checks))
        self._read_sha = read_sha
        self._is_idle = is_idle
        self._trigger_shutdown = trigger_shutdown or self._default_trigger_shutdown
        self.boot_sha: str | None = (
            self._read_sha(self._repo_root) if self._repo_root is not None else None
        )
        self._seen_new_sha: str | None = None
        self._consecutive_idle = 0

    @staticmethod
    def _default_trigger_shutdown() -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    def tick(self) -> bool:
        """Run one poll cycle. Returns True if a reload shutdown was triggered."""
        if self._repo_root is None or self.boot_sha is None:
            return False
        current = self._read_sha(self._repo_root)
        if not current or current == self.boot_sha:
            self._consecutive_idle = 0
            return False
        if current != self._seen_new_sha:
            self._seen_new_sha = current
            self._consecutive_idle = 0
            logger.info(
                "auto-reload: repo HEAD changed (%s -> %s); waiting for idle window",
                self.boot_sha[:8], current[:8],
            )
        if not self._is_idle(self._state):
            self._consecutive_idle = 0
            return False
        self._consecutive_idle += 1
        if self._consecutive_idle < self._quiet_checks:
            return False
        logger.info(
            "auto-reload: server idle for %d check(s); triggering graceful reload to %s",
            self._consecutive_idle, current[:8],
        )
        self._state.reload_requested = True
        self._trigger_shutdown()
        return True

    def run(self) -> None:
        if self._repo_root is None or self.boot_sha is None:
            logger.debug("auto-reload: not running from a git checkout; watcher inactive")
            return
        logger.info(
            "auto-reload watcher active (repo=%s, head=%s, interval=%.1fs)",
            self._repo_root, self.boot_sha[:8], self._interval,
        )
        while not self._stop_event.wait(self._interval):
            try:
                if self.tick():
                    return
            except Exception:  # noqa: BLE001
                logger.warning("auto-reload check failed", exc_info=True)
