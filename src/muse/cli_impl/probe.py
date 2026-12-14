"""Probe a model's VRAM/RAM by loading it and (by default) running inference.

The server's probe job (`POST /v1/admin/models/probe`) and the post-pull
probe call `run_probe`. It spawns an owned subprocess group in the model's
per-model venv so the measurement is clean (no other-model confounding).
The subprocess runs an internal entry point (`muse _probe_worker`) that
imports the model, captures pre/post memory, optionally runs a
representative inference, captures peak, and prints a JSON line on stdout
that `run_probe` parses and persists. Progress goes to ``emit``.

Per-modality default inference shape is read from the modality's
PROBE_DEFAULTS dict (declared in each `muse.modalities.<name>.__init__`).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Callable

from muse.core.catalog import (
    ModelInUseError,
    _CATALOG_WRITE_LOCK,
    _model_pull_lock,
    _model_resource_lease,
    _read_catalog,
    _reset_known_models_cache,
    _write_catalog,
    is_pulled,
    known_models,
)
from muse.core.owned_command import _OwnedProcessCleanupError, run_owned_command
from muse.core.venv import venv_python


log = logging.getLogger("muse.probe")


DEFAULT_PROBE_TIMEOUT_SECONDS = 600.0


def _probe_timeout(modality: str) -> float:
    """The modality's declared PROBE_TIMEOUT_SECONDS, never below the default."""
    from muse.core.discovery import probe_timeouts

    return max(DEFAULT_PROBE_TIMEOUT_SECONDS, probe_timeouts().get(modality, 0.0))


def _probe_child_env(device: str) -> dict[str, str]:
    """The probe child's environment: a GPU probe measures on one card.

    Outside the server there is no placement decision, so the probe uses
    the first card muse is configured to use (``server.gpus``, else index
    0); set ``MUSE_GPUS`` for the probe command to measure on another.
    CPU and MPS probes keep the GPU environment unchanged. Secrets (the
    admin token) are never passed to model code, as for workers.
    """
    from muse.core.config import SENSITIVE_ENV

    env = {k: v for k, v in os.environ.items() if k not in SENSITIVE_ENV}
    if str(device or "auto").lower() in ("auto", "", "cuda", "gpu"):
        from muse.core.memory_probe import gpu_child_env
        gpu_child_env(env)
    return env


def run_probe(
    *,
    model_id: str,
    no_inference: bool,
    device: str | None,
    emit: Callable[[str], None],
) -> tuple[int, dict | None]:
    """Spawn an in-venv probe; persist the resulting measurement.

    Returns ``(returncode, record)``: 0 on success, non-zero on the various
    failure modes (unknown model / not pulled / subprocess crash / non-JSON
    output / a load that succeeded but whose inference probe raised). The
    record is the parsed measurement, or None when there is none.
    """
    catalog_known = known_models()
    if model_id not in catalog_known:
        emit(f"error: unknown model {model_id!r}")
        return 2, None
    if not is_pulled(model_id):
        emit(f"error: model {model_id!r} is not pulled; "
            f"run `muse pull {model_id}` first")
        return 2, None

    with _model_pull_lock(model_id):
        try:
            with _model_resource_lease(model_id):
                return _run_probe_locked(
                    model_id=model_id,
                    no_inference=no_inference,
                    device=device,
                    emit=emit,
                )
        except ModelInUseError as exc:
            emit(f"error: {exc}")
            return 3, None


def _run_probe_locked(
    *,
    model_id: str,
    no_inference: bool,
    device: str | None,
    emit: Callable[[str], None],
) -> tuple[int, dict | None]:
    """Run one probe while holding the model's pull/refresh/remove lock."""
    if not is_pulled(model_id):
        emit(f"error: model {model_id!r} is no longer pulled; "
            f"run `muse pull {model_id}` first")
        return 2, None

    catalog = _read_catalog()
    venv_path_raw = catalog.get(model_id, {}).get("venv_path")
    if not venv_path_raw:
        emit(f"error: catalog entry for {model_id!r} is missing venv_path; "
            f"re-pull")
        return 2, None
    venv_path = Path(venv_path_raw)
    py = venv_python(venv_path)

    # Resolve the device the worker will pass to load_backend. Capability
    # device pin still takes precedence inside load_backend; this just
    # picks the request that gets forwarded.
    entry = known_models().get(model_id)
    if entry is None:
        emit(f"error: model {model_id!r} disappeared during probe")
        return 2, None
    cap_device = entry.extra.get("device", "auto")
    effective_device = device or cap_device or "auto"

    cmd = [
        str(py), "-m", "muse.cli", "_probe_worker",
        "--model", model_id,
        "--device", effective_device,
    ]
    if no_inference:
        cmd.append("--no-inference")

    emit(f"Probing {model_id} on {effective_device}...")
    if no_inference:
        emit("  (load only; --no-inference)")

    timeout = _probe_timeout(entry.modality)
    from muse.core.memory_probe import GpuConfigError
    try:
        child_env = _probe_child_env(effective_device)
    except GpuConfigError as exc:
        emit(f"error: {exc}")
        return 2, None
    try:
        result = run_owned_command(
            cmd, capture_output=True, timeout=timeout, check=False,
            env=child_env,
        )
    except subprocess.TimeoutExpired:
        emit(f"error: probe timed out (>{timeout / 60:g} min)")
        return 3, None
    except _OwnedProcessCleanupError as exc:
        emit(f"error: probe subprocess cleanup failed: {exc}")
        return 3, None
    except (OSError, ValueError) as exc:
        emit(f"error: could not start probe subprocess: {exc}")
        return 3, None

    if result.returncode != 0:
        emit(f"error: probe subprocess exited {result.returncode}")
        if result.stderr:
            emit(result.stderr)
        return result.returncode, None

    # The worker writes progress logs on stderr; the final stdout line
    # is a JSON object the parent persists. Parse the last non-empty line.
    stdout = result.stdout or ""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        emit("error: probe produced no output")
        return 4, None
    try:
        record = json.loads(lines[-1])
    except json.JSONDecodeError:
        emit("error: probe output was not JSON; full stdout:")
        emit(stdout)
        return 4, None
    if not isinstance(record, dict):
        emit("error: probe output JSON was not an object")
        return 4, None
    record_model_id = record.get("model_id")
    if record_model_id is not None and record_model_id != model_id:
        emit(f"error: probe returned measurement for {record_model_id!r}, "
            f"expected {model_id!r}")
        return 4, None

    # Persist under measurements.<device>. Per-device keying so the same
    # model can carry both a CPU and a GPU probe; `muse models list`
    # picks based on capabilities.device.
    # M1: hold _CATALOG_WRITE_LOCK for the full read->mutate->write to
    # prevent a concurrent probe or observed-peak writeback from losing
    # this measurement via an interleaved read-modify-write.
    with _CATALOG_WRITE_LOCK:
        catalog = _read_catalog()
        if model_id in catalog:
            catalog[model_id].setdefault("measurements", {})
            device_key = record.get("device", effective_device)
            if not isinstance(device_key, str) or not device_key:
                emit("error: probe returned an invalid device")
                return 4, None
            previous = catalog[model_id]["measurements"].get(device_key)
            if not _keeps_previous_measurement(previous, record):
                catalog[model_id]["measurements"][device_key] = record
                _write_catalog(catalog)
                try:
                    from muse.observability.profiles import record_probe_profile

                    record_probe_profile(
                        model_id,
                        pool="cuda" if device_key == "cuda" else "cpu",
                        load_seconds=record.get("load_seconds"),
                        weights_bytes=record.get("weights_bytes"),
                        peak_bytes=record.get("peak_bytes"),
                    )
                except Exception:  # noqa: BLE001
                    pass
    _reset_known_models_cache()

    _print_human(record, emit)
    # The worker exits 0 when the model loads but its representative
    # inference raises (the record carries the load measurement plus
    # `inference_error`). That is still a failed probe.
    if record.get("inference_error"):
        emit(f"error: {model_id} loaded, but its inference probe failed")
        return 6, record
    return 0, record


def _keeps_previous_measurement(previous: object, record: dict) -> bool:
    """Whether a failed-inference record must not replace `previous`.

    A record with `inference_error` carries only the load-time peak. It
    must not overwrite an earlier successful inference peak that is
    larger, or the director would undersize the model until a load
    self-heals the number.
    """
    if not record.get("inference_error") or not isinstance(previous, dict):
        return False
    if previous.get("inference_error") or not previous.get("ran_inference"):
        return False
    old, new = previous.get("peak_bytes"), record.get("peak_bytes")
    if not isinstance(old, (int, float)) or not isinstance(new, (int, float)):
        return False
    return old >= new


def run_probe_all(
    *,
    no_inference: bool,
    device: str | None,
    emit: Callable[[str], None],
) -> tuple[int, dict[str, int]]:
    """Probe every enabled+pulled model, continuing past failures.

    Returns ``(returncode, {model_id: returncode})``: 0 if every probe
    succeeded, 1 if any failed or no enabled pulled model exists.
    """
    catalog_known = known_models()
    catalog = _read_catalog()
    targets = [
        mid for mid in sorted(catalog_known)
        if is_pulled(mid)
        and catalog.get(mid, {}).get("enabled", True)
    ]

    if not targets:
        emit("no enabled+pulled models to probe; check `muse models list`")
        return 1, {}

    emit(f"Probing {len(targets)} enabled model{'s' if len(targets) != 1 else ''}...")
    results: dict[str, int] = {}
    for mid in targets:
        rc, _record = run_probe(
            model_id=mid, no_inference=no_inference, device=device, emit=emit,
        )
        results[mid] = rc

    failures = [m for m, rc in results.items() if rc != 0]
    emit(
        f"Probed {len(targets)} models: "
        f"{len(targets) - len(failures)} succeeded, {len(failures)} failed"
    )
    if failures:
        emit(f"Failed: {', '.join(failures)}")
    return (1 if failures else 0), results


def _print_human(r: dict, emit: Callable[[str], None]) -> None:
    """Emit a measurement record's summary lines.

    Only successful-load records reach here: a load failure exits the probe
    worker non-zero, and `run_probe` returns before parsing.
    """
    device = r.get("device", "?")
    weights_gb = r.get("weights_bytes", 0) / (1024**3)
    peak_gb = r.get("peak_bytes", 0) / (1024**3)
    load_seconds = r.get("load_seconds")
    emit(f"  device:           {device}")
    emit(f"  weights:          {weights_gb:.2f} GB")
    if load_seconds is not None:
        emit(f"  load time:        {load_seconds:.1f}s")
    if r.get("ran_inference"):
        emit(f"  inference shape:  {r.get('shape', '?')}")
        emit(f"  activation delta: {max(0.0, peak_gb - weights_gb):.2f} GB")
    if peak_gb > 0:
        emit(f"  peak observed:    {peak_gb:.2f} GB")
    if r.get("inference_error"):
        emit(f"  inference error:  {r['inference_error']}")
    emit(f"Persisted to catalog.json under measurements.{device}")
