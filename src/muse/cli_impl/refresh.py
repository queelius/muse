"""Venv refresh (`POST /v1/admin/models/refresh`, `muse models refresh`): re-install museq[server] + pip_extras into per-model venvs.

Use case: museq[server] gets a new dep (e.g. python-multipart in v0.13.1)
and existing per-model venvs created by older `muse pull` calls are
stale. Without this command, hitting the new code path inside an old
venv crashes the worker; the user has fixed this by hand multiple
times. `muse models refresh --all` upgrades every venv in one pass.

Behavior:
  - Inspect catalog.json for the target model_id(s).
  - For each: invoke <venv>/bin/pip install --upgrade <muse-target>[server],
    where <muse-target> is `-e <source-tree>` from a checkout or the
    published `museq` distribution from a wheel/PyPI install: exactly what
    `muse pull` installs (`catalog_pull._muse_server_install_args`), so a
    refreshed venv never gains torch/diffusers floors a fresh pull lacks.
  - Then (unless --no-extras): refresh the model's pip extras and immutable
    non-packaged Python sources.
  - Continue past failures; aggregate at the end.

Running workers are NOT restarted; a worker picks up a refreshed venv the
next time it starts (eviction, disable/enable or a server restart).
"""
from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from muse.core.catalog import get_manifest, is_enabled
from muse.core.catalog_locks import _model_pull_lock, _model_resource_lease
from muse.core.catalog_pull import _muse_server_install_args
from muse.core.catalog_store import (
    ModelInUseError,
    _catalog_dir,
    _ensure_owned_directory,
    _read_catalog,
    _validate_model_id_for_fs,
)
from muse.core.venv_dedupe import dedupe_after_install
from muse.core.owned_command import run_owned_command
from muse.core.pip_install import pip_install_commands
from muse.core.python_sources import install_python_sources
from muse.core.venv import venv_python, venv_transaction

logger = logging.getLogger(__name__)


# 30 minutes: long enough for a slow PyPI mirror to complete a full
# torch+diffusers install, short enough that a hung mirror is detected
# before the operator gives up. Matches the pip timeout `muse pull` uses
# (muse.core.pip_install._PIP_TIMEOUT).
_PIP_TIMEOUT = 1800


@dataclass
class RefreshResult:
    """Outcome record for one model's venv refresh."""

    model_id: str
    state: str  # "ok" | "failed" | "skipped"
    message: str = ""
    pip_output: str = ""
    extras: list[str] = field(default_factory=list)


def _validated_refresh_venv(model_id: str, entry: dict) -> tuple[Path, Path]:
    """Require the catalog entry to name this model's canonical owned venv."""
    _validate_model_id_for_fs(model_id)
    venvs_root = _catalog_dir() / "venvs"
    _ensure_owned_directory(venvs_root, private=True)
    expected_venv = Path(os.path.abspath(venvs_root / model_id))
    expected_python = Path(os.path.abspath(venv_python(expected_venv)))

    raw_venv = entry.get("venv_path")
    if raw_venv is not None:
        catalog_venv = Path(os.path.abspath(os.fspath(raw_venv)))
        if catalog_venv != expected_venv:
            raise RuntimeError(
                f"catalog venv_path for {model_id!r} is outside its owned path: "
                f"expected {expected_venv}, got {raw_venv}"
            )

    raw_python = entry.get("python_path")
    if not raw_python:
        raise RuntimeError(f"catalog entry for {model_id!r} is missing python_path")
    catalog_python = Path(os.path.abspath(os.fspath(raw_python)))
    if catalog_python != expected_python:
        raise RuntimeError(
            f"catalog python_path for {model_id!r} is not its owned interpreter: "
            f"expected {expected_python}, got {raw_python}"
        )
    return expected_venv, expected_python


def refresh_one(
    model_id: str,
    *,
    no_extras: bool = False,
) -> RefreshResult:
    """Refresh one model while excluding pull/remove/parallel refresh."""
    with _model_pull_lock(model_id):
        try:
            with _model_resource_lease(model_id):
                return _refresh_one_locked(model_id, no_extras=no_extras)
        except ModelInUseError as exc:
            return RefreshResult(model_id, "failed", str(exc))


def _refresh_one_locked(
    model_id: str,
    *,
    no_extras: bool = False,
) -> RefreshResult:
    """Refresh a single model's venv.

    The caller holds the model's cross-thread/process pull lock for this
    complete catalog-read and venv-mutation transaction.

    Two pip invocations plus an optional reviewed-source refresh:
      1. install --upgrade <muse-target>[server]
         (editable `-e <tree>` from a checkout, else `museq` from PyPI)
      2. install --upgrade <model's pip_extras...>  (skipped if --no-extras
         or pip_extras is empty)
      3. synchronize manifest `python_sources` into the same venv, including
         revoking removed hooks when empty (skipped only with --no-extras)

    On any non-zero pip exit, returns RefreshResult(state='failed') with
    captured stdout+stderr and skips step 2. Catalog entries that point
    at a missing python_path return state='skipped'.
    """
    catalog = _read_catalog()
    entry = catalog.get(model_id)
    if not entry:
        return RefreshResult(model_id, "skipped", "not in catalog")
    try:
        venv_path, validated_python = _validated_refresh_venv(model_id, entry)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return RefreshResult(model_id, "failed", f"unsafe catalog venv: {exc}")
    python_path = str(validated_python)
    if not validated_python.exists():
        return RefreshResult(
            model_id,
            "skipped",
            f"python_path missing or not found: {python_path}",
        )

    try:
        manifest = get_manifest(model_id)
    except KeyError:
        manifest = {}
    pip_extras_list = list(manifest.get("pip_extras") or ())
    python_sources = list(manifest.get("python_sources") or ())
    muse_extras: list[str] = []
    try:
        target_args = _muse_server_install_args()
    except RuntimeError as exc:
        return RefreshResult(model_id, "failed", str(exc), extras=muse_extras)
    try:
        with venv_transaction(venv_path) as tx:
            result = _refresh_staged_venv(
                model_id,
                python_path=str(venv_python(tx.path)),
                venv_path=tx.path,
                target_args=target_args,
                pip_extras_list=pip_extras_list,
                python_sources=python_sources,
                muse_extras=muse_extras,
                no_extras=no_extras,
            )
            if result.state == "ok":
                tx.commit()
    except (OSError, RuntimeError, ValueError) as exc:
        return RefreshResult(
            model_id,
            "failed",
            f"transactional venv refresh failed: {exc}",
            extras=muse_extras,
        )
    if result.state == "ok":
        dedupe_after_install(venv_path)
    return result


def _run_pip(
    cmd: list[str], label: str, *, model_id: str, muse_extras: list[str],
) -> RefreshResult | None:
    """Run one pip command; return a failed RefreshResult, or None on success."""
    try:
        proc = run_owned_command(
            cmd, capture_output=True, timeout=_PIP_TIMEOUT, check=False,
        )
    except subprocess.TimeoutExpired:
        message = f"{label} install timed out after {_PIP_TIMEOUT}s"
        return RefreshResult(model_id, "failed", message, extras=muse_extras)
    except (OSError, ValueError) as exc:
        message = f"could not start {label} install: {exc}"
        return RefreshResult(model_id, "failed", message, extras=muse_extras)
    if proc.returncode != 0:
        return RefreshResult(
            model_id,
            "failed",
            f"{label} install failed",
            (proc.stdout or "") + (proc.stderr or ""),
            extras=muse_extras,
        )
    return None


def _refresh_staged_venv(
    model_id: str,
    *,
    python_path: str,
    venv_path: Path,
    target_args: list[str],
    pip_extras_list: list[str],
    python_sources: list[object],
    muse_extras: list[str],
    no_extras: bool,
) -> RefreshResult:
    """Apply one refresh to the transaction's private working copy."""

    cmd = [python_path, "-m", "pip", "install", "--upgrade", *target_args]
    logger.info("refresh %s: %s", model_id, " ".join(cmd))
    failed = _run_pip(
        cmd, "museq[server]", model_id=model_id, muse_extras=muse_extras,
    )
    if failed is not None:
        return failed

    commands = (
        pip_install_commands(python_path, pip_extras_list, upgrade=True)
        if not no_extras and pip_extras_list else ()
    )
    for cmd2 in commands:
        logger.info("refresh %s extras: %s", model_id, " ".join(cmd2))
        failed = _run_pip(
            cmd2, "pip_extras", model_id=model_id, muse_extras=muse_extras,
        )
        if failed is not None:
            return failed

    if not no_extras:
        try:
            install_python_sources(venv_path, python_sources)
        except subprocess.TimeoutExpired as exc:
            output = "".join(
                str(part or "") for part in (exc.stdout, exc.stderr)
            )
            return RefreshResult(
                model_id,
                "failed",
                f"python_sources install timed out after {_PIP_TIMEOUT}s",
                output,
                extras=muse_extras,
            )
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            output = "".join(
                str(part or "")
                for part in (
                    getattr(exc, "stdout", None),
                    getattr(exc, "stderr", None),
                )
            )
            return RefreshResult(
                model_id,
                "failed",
                f"python_sources install failed: {exc}",
                output,
                extras=muse_extras,
            )

    return RefreshResult(model_id, "ok", extras=muse_extras)


def _select_targets(
    *,
    model_id: str | None,
    all_: bool,
    enabled_only: bool,
) -> list[str] | None:
    """Resolve the --all/--enabled/<id> flags to a sorted list of targets.

    Returns None on usage error (caller prints a message + exits 2).
    Alphabetical order keeps `--all` deterministic across runs (same
    output ordering, same JSON shape).
    """
    catalog = _read_catalog()
    if all_:
        return sorted(catalog.keys())
    if enabled_only:
        return sorted(mid for mid in catalog if is_enabled(mid))
    if model_id is not None:
        return [model_id]
    return None
