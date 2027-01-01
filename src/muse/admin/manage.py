"""Server-side handlers for the admin operation table (`muse.admin.spec`).

Each handler is a plain typed function whose keyword parameters are the
row's parameter names. A sync handler returns a JSON-able dict (or a
`Response` for a download) and raises `OperationError` for a user-facing
failure. A job handler takes a `JobContext` first, reports progress with
`ctx.emit`, and returns a result dict whose `returncode` is the job's exit
status. `PRECHECKS` validate a job's parameters before it is accepted, so
a bad request is a 400, not a failed job.

Nothing here re-enters the `muse` CLI. Work that must run inside a model's
own venv (the probe worker, pip installs) still runs as a subprocess.
"""
from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from muse.admin.jobs import JobContext, get_default_store
from muse.admin.operations import (
    OperationError,
    disable_model,
    enable_model,
    remove_model,
    warmup_model,
)
from muse.cli_impl.supervisor import get_supervisor_state


def _bad(message: str) -> OperationError:
    return OperationError("invalid_parameter", message, status=400)


def _not_found(model_id: str) -> OperationError:
    return OperationError("model_not_found", f"unknown model {model_id!r}", status=404)


def require_known_model(*, model_id: str, **_: Any) -> None:
    """Precheck: 404 for a model no catalog source knows."""
    from muse.core.catalog import known_models

    if model_id not in known_models():
        raise _not_found(model_id)


# --- models -------------------------------------------------------------------


def models_list(
    *, modality: str | None = None, installed: bool = False, available: bool = False,
) -> dict:
    from muse.admin.model_rows import (
        STATUS_ENABLED_LOADED,
        STATUS_ENABLED_UNLOADED,
        build_rows,
        filter_rows,
    )

    rows = filter_rows(
        build_rows(), modality=modality, installed=installed, available=available,
    )
    enabled = [r for r in rows if r.status in (STATUS_ENABLED_LOADED, STATUS_ENABLED_UNLOADED)]

    def total(device: str) -> float:
        return round(sum(r.mem_gb for r in enabled
                         if r.mem_gb is not None and r.mem_device == device), 2)

    return {
        "models": [row.as_json() for row in rows],
        # Admission estimates summed over the listed enabled models; a `~`
        # memory_display is an annotation, no prefix a probe measurement.
        "enabled": {
            "models": len(enabled),
            "loaded": sum(1 for r in enabled if r.status == STATUS_ENABLED_LOADED),
            "gpu_gb": total("GPU"),
            "cpu_gb": total("CPU"),
        },
    }


def models_info(*, model_id: str) -> dict:
    from muse.admin.model_rows import _model_memory_display
    from muse.core.catalog import (
        _read_catalog,
        get_manifest,
        known_models,
        model_load_blocker,
    )
    from muse.core.curated import load_curated
    from muse.core.weight_inventory import clean_provenance

    known = known_models()
    if model_id not in known:
        curated = next((c for c in load_curated() if c.id == model_id), None)
        if curated is None:
            raise _not_found(model_id)
        return {
            "model_id": curated.id,
            "source": "curated",
            "pulled": False,
            "modality": curated.modality,
            "description": curated.description,
            "uri": curated.uri,
            "revision": curated.revision,
            "size_gb": curated.size_gb,
            "tags": list(curated.tags),
            "capabilities": dict(curated.capabilities or {}),
            "next_step": f"muse pull {curated.id}",
        }
    entry = known[model_id]
    catalog_entry = _read_catalog().get(model_id) or {}
    try:
        manifest = get_manifest(model_id)
    except KeyError:
        manifest = {}
    memory_display, memory_gb, pool = _model_memory_display(entry.extra, catalog_entry)
    state = get_supervisor_state()
    director = getattr(state, "director", None)
    live = None
    if director is not None:
        with director.lock:
            loaded = director.loaded.get(model_id)
            if loaded is not None:
                live = {
                    "worker_port": loaded.worker_port,
                    "pool": loaded.pool,
                    "active_requests": loaded.refcount,
                    "memory_gb": loaded.memory_gb,
                }
    enabled = bool(catalog_entry.get("enabled", True)) if catalog_entry else False
    unservable_reason = None
    if catalog_entry and enabled and live is None:
        unservable_reason = model_load_blocker(model_id, catalog_entry)
        if unservable_reason is None and state is not None:
            with state.lock:
                unservable_reason = getattr(state, "unservable_reasons", {}).get(model_id)
    weight_provenance = catalog_entry.get("weight_provenance")
    return {
        "model_id": model_id,
        "source": "bundled" if entry.bundled else "catalog",
        "modality": entry.modality,
        "description": entry.description,
        "license": manifest.get("license"),
        "hf_repo": entry.hf_repo or None,
        "weights": manifest.get("weights"),
        "pulled": bool(catalog_entry),
        "enabled": enabled,
        "loaded": live is not None,
        "live": live,
        "unservable_reason": unservable_reason,
        "revision": catalog_entry.get("revision"),
        "device_override": catalog_entry.get("device_override"),
        "gpu_layers_override": catalog_entry.get("gpu_layers_override"),
        "memory": {
            "admission": memory_display,
            "admission_gb": memory_gb,
            "pool": pool,
            "declared_gb": (entry.extra or {}).get("memory_gb"),
            "measurements": catalog_entry.get("measurements") or {},
        },
        "capabilities": dict(entry.extra or {}),
        "pip_extras": list(entry.pip_extras),
        "venv_path": catalog_entry.get("venv_path"),
        "local_dir": catalog_entry.get("local_dir"),
        "storage_mode": catalog_entry.get("storage_mode", "managed") if catalog_entry else None,
        "weight_provenance": (
            clean_provenance(weight_provenance)
            if isinstance(weight_provenance, dict) else None
        ),
    }


def models_remove(*, model_id: str, purge: bool = False) -> dict:
    from muse.core.catalog import CatalogError

    try:
        return remove_model(model_id, state=get_supervisor_state(), purge=purge)
    except CatalogError as exc:
        raise OperationError("remove_failed", str(exc), status=409) from exc


def models_disable(*, model_id: str) -> dict:
    return disable_model(model_id, state=get_supervisor_state())


def models_warmup(*, model_id: str) -> dict:
    return warmup_model(model_id, state=get_supervisor_state())


def models_set_device(*, model_id: str, device: str | None = None, clear: bool = False) -> dict:
    from muse.core.catalog import set_device_override

    if clear == (device is not None):
        raise _bad("pass exactly one of `device` (auto|cpu|cuda|mps) or `clear`")
    try:
        set_device_override(model_id, None if clear else device)
    except KeyError as exc:
        raise OperationError("model_not_found", str(exc).strip("'\""), status=404) from exc
    except ValueError as exc:
        raise _bad(str(exc)) from exc
    target = None if clear else device
    message = (
        f"cleared device override for {model_id} (takes effect on next cold load)"
        if target is None
        else f"set {model_id} device override -> {target} (takes effect on next cold load)"
    )
    return {"model_id": model_id, "device_override": target, "message": message}


def models_set_gpu_layers(
    *, model_id: str, n: int | None = None, all: bool = False, clear: bool = False,  # noqa: A002
) -> dict:
    from muse.core.catalog import known_models, set_gpu_layers_override

    if sum((n is not None, all, clear)) != 1:
        raise _bad("pass exactly one of `n` (int >= 0), `all` or `clear`")
    target = None if clear else -1 if all else n
    if target is not None:
        entry = known_models().get(model_id)
        if entry is not None and not (entry.extra or {}).get("gguf_file"):
            raise _bad(
                f"{model_id!r} is not a GGUF model (no capabilities.gguf_file); "
                "n_gpu_layers only applies to llama.cpp runtimes"
            )
    try:
        set_gpu_layers_override(model_id, target)
    except KeyError as exc:
        raise OperationError("model_not_found", str(exc).strip("'\""), status=404) from exc
    except ValueError as exc:
        raise _bad(str(exc)) from exc
    message = (
        f"cleared gpu-layers pin for {model_id} (takes effect on next cold load)"
        if target is None
        else f"set {model_id} gpu layers -> {target} (takes effect on next cold load; "
        f"run `muse models probe {model_id}` to re-measure VRAM)"
    )
    return {"model_id": model_id, "gpu_layers_override": target, "message": message}


def models_enable(ctx: JobContext, *, model_id: str) -> dict:
    return enable_model(ctx, model_id=model_id)


def models_probe(
    ctx: JobContext, *, model_id: str | None = None, no_inference: bool = False,
    device: str | None = None,
) -> dict:
    from muse.cli_impl.probe import run_probe, run_probe_all

    if model_id is None:
        rc, results = run_probe_all(no_inference=no_inference, device=device, emit=ctx.emit)
        return {"returncode": rc, "results": results}
    rc, record = run_probe(
        model_id=model_id, no_inference=no_inference, device=device, emit=ctx.emit,
    )
    return {"returncode": rc, "model_id": model_id, "measurement": record}


def probe_precheck(*, model_id: str | None = None, **_: Any) -> None:
    if model_id is not None:
        require_known_model(model_id=model_id)


def models_refresh(
    ctx: JobContext, *, model_id: str | None = None, all: bool = False,  # noqa: A002
    enabled: bool = False, no_extras: bool = False,
) -> dict:
    from muse.cli_impl.refresh import _select_targets, refresh_one

    targets = _select_targets(model_id=model_id, all_=all, enabled_only=enabled) or []
    results = []
    for target in targets:
        ctx.emit(f"refreshing {target}...")
        result = refresh_one(target, no_extras=no_extras)
        ctx.emit(f"  {result.state}{': ' + result.message if result.message else ''}")
        if result.state == "failed" and result.pip_output:
            for line in result.pip_output.strip().splitlines()[-20:]:
                ctx.emit(f"    {line}")
        results.append(asdict(result))
    if not targets:
        ctx.emit("no targets selected")
    failed = sum(1 for r in results if r["state"] == "failed")
    ok = sum(1 for r in results if r["state"] == "ok")
    ctx.emit(f"{ok} ok, {failed} failed, {len(results) - ok - failed} skipped")
    return {"returncode": 1 if failed else 0, "results": results}


def refresh_precheck(
    *, model_id: str | None = None, all: bool = False, enabled: bool = False, **_: Any,  # noqa: A002
) -> None:
    if sum((model_id is not None, all, enabled)) != 1:
        raise _bad("pass exactly one of `model_id`, `all` or `enabled`")


def models_release_idle() -> dict:
    """Unload every idle model now through the idle sweeper's eviction path."""
    state = get_supervisor_state()
    sweeper = getattr(state, "idle_sweeper", None)
    if sweeper is None:
        raise OperationError(
            "no_director", "this server has no load director running", status=503,
        )
    released, skipped = sweeper.release_idle()
    return {
        "released": [{"model_id": mid} for mid in released],
        "skipped": [{"model_id": mid, "reason": reason} for mid, reason in skipped],
    }


# --- pull -------------------------------------------------------------------


def pull_precheck(
    *, identifier: str, modality: str | None = None, id: str | None = None,  # noqa: A002
    revision: str | None = None, in_place: bool = False, **_: Any,
) -> None:
    from muse.core.catalog_pull import PullOptionError, validate_pull_modality
    from muse.core.catalog_store import _validate_model_id_for_fs

    for name, value in (("identifier", identifier), ("modality", modality), ("id", id),
                        ("revision", revision)):
        if value is not None and value.startswith("-"):
            raise _bad(f"`{name}` must not start with '-'")
    if in_place and not identifier.startswith("file://"):
        raise _bad("`in_place` only applies to local file:// URIs")
    for name, value in (("modality", modality), ("id", id)):
        if value is not None and "://" not in identifier:
            raise _bad(f"`{name}` only applies to resolver URIs (hf://..., file://..., github://...)")
    if modality is not None:
        try:
            validate_pull_modality(modality)
        except (PullOptionError, ValueError) as exc:
            raise _bad(str(exc)) from exc
    if id is not None:
        try:
            _validate_model_id_for_fs(id)
        except ValueError as exc:
            raise _bad(f"`id`: {exc}") from exc
    if revision is not None:
        from muse.core.catalog_pull import validate_pull_revision
        from muse.core.resolvers import ResolverError, builtin_providers

        builtin_providers()
        try:
            validate_pull_revision(identifier, revision)
        except (PullOptionError, ResolverError) as exc:
            raise _bad(f"`revision`: {exc}") from exc


def pull(
    ctx: JobContext, *, identifier: str, no_probe: bool = False, base: str | None = None,
    id: str | None = None, modality: str | None = None,  # noqa: A002
    revision: str | None = None, in_place: bool = False,
) -> dict:
    """Pull, then probe (unless ``no_probe``); a failed probe disables the model."""
    from muse.core.catalog import _read_catalog, pull as catalog_pull
    from muse.core.catalog_pull import PullOptionError
    from muse.core.catalog_store import ModelIdConflictError, ModelInUseError
    from muse.core.resolvers import (
        ResolverError,
        RevisionError,
        UnsupportedOptionError,
        builtin_providers,
    )

    builtin_providers()
    previous = _installed_revisions(_read_catalog)
    ctx.emit(f"pulling {identifier}...")
    try:
        pulled_id = catalog_pull(
            identifier, base_override=base, model_id=id,
            **({"modality": modality} if modality is not None else {}),
            **({"revision": revision} if revision is not None else {}),
            **({"in_place": True} if in_place else {}),
        )
    except (KeyError, ModelIdConflictError, ModelInUseError, PullOptionError, RevisionError,
            UnsupportedOptionError) as exc:
        message = str(exc).strip("'\"") if isinstance(exc, KeyError) else str(exc)
        ctx.emit(f"error: {message}")
        return {"returncode": 2, "error": message}
    except Exception as exc:  # noqa: BLE001
        message = friendly_pull_error(identifier, exc)
        if message is None and not isinstance(exc, ResolverError):
            raise
        message = message or f"error: {exc}"
        ctx.emit(message)
        return {"returncode": 1, "error": message.splitlines()[0]}
    ctx.emit(f"pulled {identifier}")
    for line in _revision_lines(
        pulled_id, previous.get(pulled_id), _installed_revisions(_read_catalog).get(pulled_id),
    ):
        ctx.emit(line)
    result: dict[str, Any] = {"model_id": pulled_id, "probed": not no_probe}
    if no_probe:
        return result
    from muse.cli_impl.probe import run_probe

    try:
        rc, record = run_probe(model_id=pulled_id, no_inference=False, device=None, emit=ctx.emit)
    except Exception as exc:  # noqa: BLE001
        ctx.emit(f"error: probe-on-pull failed: {exc}")
        rc, record = 5, None
    result["measurement"] = record
    if rc != 0:
        result["error"] = _fail_pull_probe(pulled_id, ctx.emit)
        result["returncode"] = 1
    return result


def _installed_revisions(read_catalog: Callable[[], dict]) -> dict[str, str]:
    try:
        catalog = read_catalog()
    except Exception:  # noqa: BLE001 - a missing catalog has no revisions
        return {}
    return {
        model_id: entry["revision"]
        for model_id, entry in catalog.items()
        if isinstance(entry, dict) and isinstance(entry.get("revision"), str)
    }


def _revision_lines(model_id: str, old: str | None, new: str | None) -> list[str]:
    """What a pull did to the installed commit, said plainly."""
    if new is None:
        return []
    if old is None:
        return [f"{model_id} installed at revision {new}"]
    if old == new:
        return [f"{model_id} stays at revision {new}"]
    return [f"{model_id} updated from revision {old} to {new}"]


def _fail_pull_probe(model_id: str, emit: Callable[[str], None]) -> str:
    """Disable a model whose post-pull probe failed; return the error line."""
    from muse.core.catalog import _read_catalog, set_enabled

    try:
        installed = model_id in _read_catalog()
    except Exception:  # noqa: BLE001
        installed = False
    if not installed:
        message = (
            "error: the pull finished but its post-pull probe could not run; "
            f"run `muse models probe {model_id}` to verify the model before serving it"
        )
        emit(message)
        return message
    try:
        set_enabled(model_id, False)
        outcome = "has been disabled"
    except Exception as exc:  # noqa: BLE001
        outcome = f"could not be disabled ({exc})"
    message = (
        f"error: {model_id} was installed but failed its post-pull probe, so it "
        f"{outcome}. Fix the cause above, then run `muse models probe {model_id}` "
        f"and `muse models enable {model_id}`. (Pulling for another device? "
        f"Use --no-probe.)"
    )
    emit(message)
    return message


def friendly_pull_error(identifier: str, exc: BaseException) -> str | None:
    """A short message for a recognized Hugging Face access error, else None."""
    from muse.core.resolvers import ResolverError

    if isinstance(exc, ResolverError):
        return f"error: {exc}"
    try:
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except Exception:  # noqa: BLE001  (hub missing/renamed -> can't classify)
        return None
    # GatedRepoError <: RepositoryNotFoundError <: HfHubHTTPError.
    if isinstance(exc, GatedRepoError):
        repo = getattr(exc, "repo_id", None) or identifier
        return (
            f"error: '{identifier}' is a gated Hugging Face repo ({repo}).\n"
            f"  1. Accept access:  https://huggingface.co/{repo}\n"
            f"  2. Authenticate the server: hf auth login (or HF_TOKEN in its environment)\n"
            f"  3. Re-run:         muse pull {identifier}"
        )
    if isinstance(exc, RepositoryNotFoundError):
        repo = getattr(exc, "repo_id", None) or identifier
        return (
            f"error: Hugging Face repo for '{identifier}' ({repo}) was not found "
            f"or is private.\n"
            f"  If it is private, authenticate the server (hf auth login / HF_TOKEN) "
            f"and retry; otherwise double-check the id."
        )
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return (
                f"error: access to the Hugging Face repo for '{identifier}' was "
                f"denied (HTTP {status}).\n"
                f"  Authenticate the server with `hf auth login` (or HF_TOKEN); if "
                f"the repo is gated, accept access on its model page, then re-run "
                f"`muse pull {identifier}`."
            )
    return None


# --- search -----------------------------------------------------------------


def search(
    *, query: str, modality: str | None = None, limit: int = 20, sort: str = "downloads",
    max_size_gb: float | None = None, backend: str = "hf",
) -> dict:
    from muse.core.discovery import modality_tags
    from muse.core.resolvers import ResolverError, builtin_providers
    from muse.core.resolvers import search as resolver_search

    if modality is not None and modality not in modality_tags():
        raise _bad(
            f"unknown modality {modality!r}; valid: {', '.join(sorted(modality_tags()))}"
        )
    builtin_providers()
    try:
        results = list(resolver_search(
            query, backend=backend, modality=modality, limit=limit, sort=sort,
        ))
    except ResolverError as exc:
        raise OperationError("search_failed", str(exc), status=400) from exc
    if max_size_gb is not None:
        results = [r for r in results if r.size_gb is None or r.size_gb <= max_size_gb]
    return {"results": [
        {
            "uri": r.uri,
            "modality": r.modality,
            "size_gb": r.size_gb,
            "downloads": r.downloads,
            "license": r.license,
            "description": r.description,
        }
        for r in results
    ]}


# --- config -----------------------------------------------------------------


def _config():
    from muse.core import config as cfg

    cfg.reset_config()
    return cfg


def _require_key(cfg, key: str) -> None:
    if key not in cfg.SETTINGS_BY_KEY:
        raise OperationError("unknown_setting", f"unknown config key {key!r}", status=404)


def _shown(cfg, key: str, value: Any) -> Any:
    """A setting's value with sensitive settings reduced to set/unset."""
    if cfg.SETTINGS_BY_KEY[key].sensitive:
        return "set" if (str(value).strip() if value else "") else "unset"
    return value


def config_path() -> dict:
    return {"path": str(_config().config_path())}


def config_show() -> dict:
    from muse.core.memory_probe import GpuConfigError, configured_gpus

    cfg = _config()
    settings = [
        {
            "key": s.key,
            "value": _shown(cfg, s.key, cfg.get(s.key)),
            "source": cfg.source(s.key),
            "env": s.env,
        }
        for s in cfg.SETTINGS
    ]
    try:
        gpus, gpu_error = [card.as_dict() for card in configured_gpus()], None
    except GpuConfigError as exc:
        gpus, gpu_error = [], str(exc)
    return {"settings": settings, "gpus": gpus, "gpu_error": gpu_error}


def config_get(*, key: str) -> dict:
    cfg = _config()
    _require_key(cfg, key)
    return {"key": key, "value": _shown(cfg, key, cfg.get(key)), "source": cfg.source(key)}


def config_set(*, key: str, value: str) -> dict:
    cfg = _config()
    _require_key(cfg, key)
    try:
        coerced = cfg.set_value(key, value)
    except cfg.ConfigError as exc:
        raise _bad(str(exc)) from exc
    return {"key": key, "value": _shown(cfg, key, coerced)}


def config_unset(*, key: str) -> dict:
    cfg = _config()
    _require_key(cfg, key)
    removed = cfg.unset_value(key)
    message = (
        f"unset {key} (now uses env/default)" if removed
        else f"{key} was not set (no change)"
    )
    return {"key": key, "removed": removed, "message": message}


def config_generate(*, force: bool = False) -> dict:
    cfg = _config()
    target = cfg.config_path()
    template = cfg.render_template()
    if force:
        cfg.write_config_text(template, path=target)
    elif not cfg.create_config_text(template, path=target):
        raise OperationError(
            "config_exists", f"{target} already exists; pass force to overwrite", status=409,
        )
    return {"path": str(target)}


# --- storage and diagnostics -------------------------------------------------


def _item(item) -> dict:
    return {
        "kind": item.kind,
        "status": item.status,
        "path": str(item.path),
        "physical_bytes": item.physical_bytes,
        "latest_mtime": item.latest_mtime,
        "model_id": item.model_id,
        "reason": item.reason,
    }


def _automatic_policy(report) -> dict:
    from muse.core import config

    min_free_gb = float(config.get("storage.auto_prune_min_free_gb"))
    min_free_percent = float(config.get("storage.auto_prune_min_free_percent"))
    threshold = max(
        int(min_free_gb * 1024**3),
        int(report.filesystem_total_bytes * min_free_percent / 100.0),
    )
    return {
        "enabled_before_pull": bool(config.get("storage.auto_prune_before_pull")),
        "grace_hours": float(config.get("storage.auto_prune_grace_hours")),
        "min_free_gb": min_free_gb,
        "min_free_percent": min_free_percent,
        "trigger_below_bytes": threshold,
        "below_trigger": report.filesystem_free_bytes < threshold,
        "safe_categories_only": True,
    }


def doctor_storage() -> dict:
    from muse.core.storage import StorageInspectionError, inspect_storage, plan_prune

    try:
        report = inspect_storage(include_shared=True)
    except (OSError, StorageInspectionError, ValueError) as exc:
        raise OperationError("storage_inspection_failed", str(exc), status=500) from exc
    safe_plan = plan_prune(report)
    unreferenced_plan = plan_prune(report, include_unreferenced=True)
    policy = _automatic_policy(report)
    actionable = bool(
        report.issues or report.owned_hf_warnings or report.incomplete_downloads
        or report.abandoned_staging or report.recovery_workspaces
        or report.unreferenced_venvs or report.unreferenced_weights
        or policy["below_trigger"]
    )
    return {
        "actionable": actionable,
        "catalog_dir": str(report.catalog_dir),
        "scanned_at": report.scanned_at,
        "filesystem": {
            "total_bytes": report.filesystem_total_bytes,
            "free_bytes": report.filesystem_free_bytes,
        },
        "muse_owned": {
            "total_bytes": report.muse_bytes,
            "venv_bytes": report.venv_bytes,
            "weights_bytes": report.weights_bytes,
            "owned_hf_recognized_bytes": report.owned_hf_recognized_bytes,
        },
        "referenced": {
            "venvs": [_item(i) for i in report.referenced_venvs],
            "weights": [_item(i) for i in report.referenced_weights],
        },
        "unreferenced": {
            "venvs": [_item(i) for i in report.unreferenced_venvs],
            "weights": [_item(i) for i in report.unreferenced_weights],
        },
        "safe_garbage": {
            "incomplete_downloads": [_item(i) for i in report.incomplete_downloads],
            "abandoned_staging": [_item(i) for i in report.abandoned_staging],
            "recovery_workspaces": [_item(i) for i in report.recovery_workspaces],
            "eligible_bytes": safe_plan.estimated_bytes,
        },
        "unreferenced_eligible_bytes": max(
            0, unreferenced_plan.estimated_bytes - safe_plan.estimated_bytes,
        ),
        "shared": {
            "huggingface_cache": str(report.shared_hf_cache) if report.shared_hf_cache else None,
            "huggingface_bytes": report.shared_hf_bytes,
            "huggingface_catalog_referenced_bytes": report.shared_hf_referenced_bytes,
            "huggingface_dependent_models": list(report.shared_hf_models),
            "external_models": list(report.external_models),
            "pip_cache": str(report.pip_cache) if report.pip_cache else None,
            "pip_bytes": report.pip_cache_bytes,
        },
        "automatic_policy": policy,
        "issues": [
            {
                "kind": issue.kind,
                "model_id": issue.model_id,
                "path": str(issue.path) if issue.path else None,
                "detail": issue.detail,
            }
            for issue in report.issues
        ],
        "owned_hf_warnings": list(report.owned_hf_warnings),
    }


def storage_prune(
    *, dry_run: bool = False, include_unreferenced: bool = False, older_than_hours: float = 24.0,
) -> dict:
    from muse.core.catalog import CatalogError
    from muse.core.storage import StorageInspectionError, prune_storage

    try:
        plan, result = prune_storage(
            dry_run=dry_run,
            include_unreferenced=include_unreferenced,
            older_than_seconds=float(older_than_hours) * 3600.0,
        )
    except (CatalogError, OSError, StorageInspectionError, ValueError) as exc:
        raise OperationError("storage_prune_failed", str(exc), status=500) from exc
    return {
        "dry_run": result.dry_run,
        "estimated_bytes": plan.estimated_bytes,
        "reclaimed_bytes": result.reclaimed_bytes,
        "notices": list(plan.notices),
        "failures": len(result.failures),
        "outcomes": [
            {
                "action": o.action,
                "kind": o.item.kind,
                "path": str(o.item.path),
                "estimated_bytes": o.item.physical_bytes,
                "reclaimed_bytes": o.reclaimed_bytes,
                "detail": o.detail,
            }
            for o in result.outcomes
        ],
    }


def storage_dedupe(*, dry_run: bool = False) -> dict:
    from muse.core import config
    from muse.core.venv_dedupe import dedupe_venvs, digest_cache_path
    from muse.core.weights_dedupe import dedupe_weights, weights_digest_cache_path

    catalog_dir = Path(config.get("paths.catalog_dir")).expanduser()
    venvs_root = catalog_dir / "venvs"
    weights_root = catalog_dir / "weights"
    try:
        venvs = dedupe_venvs(venvs_root, dry_run=dry_run, cache=digest_cache_path(venvs_root))
        weights = dedupe_weights(
            weights_root, dry_run=dry_run, cache=weights_digest_cache_path(weights_root),
        )
    except OSError as exc:
        raise OperationError("storage_dedupe_failed", str(exc), status=500) from exc

    def part(root: Path, r) -> dict:
        return {
            "root": str(root),
            "scanned_files": r.scanned_files,
            "linked_files": r.linked_files,
            "reclaimed_bytes": r.reclaimed_bytes,
            "skipped_files": r.skipped_files,
        }

    return {
        "dry_run": dry_run,
        "venvs": part(venvs_root, venvs),
        "weights": part(weights_root, weights),
        "total_reclaimed_bytes": venvs.reclaimed_bytes + weights.reclaimed_bytes,
    }


_UNHEALTHY_STATES = {"dead", "pid_reused", "orphaned", "unverifiable"}


def doctor_resources(*, repair: bool = False, grace: float = 5.0) -> dict:
    from muse.core.resource_registry import (
        ResourceRegistryError,
        inspect_resources,
        repair_stale_resources,
    )

    try:
        statuses = inspect_resources()
    except ResourceRegistryError as exc:
        raise OperationError("resource_registry_error", str(exc), status=500) from exc
    resources = [
        {
            "resource_id": s.record.resource_id,
            "kind": s.record.kind,
            "pid": s.record.pid,
            "state": s.state,
            "port": s.record.port,
            "models": list(s.record.models or ()),
            "detail": s.detail,
        }
        for s in statuses
    ]
    repairs: list[dict] = []
    if repair:
        try:
            results = repair_stale_resources(grace=grace)
        except (ResourceRegistryError, ValueError) as exc:
            raise OperationError("resource_repair_failed", str(exc), status=500) from exc
        repairs = [
            {"resource_id": r.resource_id, "action": r.action, "detail": r.detail}
            for r in results
        ]
    return {
        "resources": resources,
        "repairs": repairs,
        "repaired": repair,
        "unhealthy": any(s.state in _UNHEALTHY_STATES for s in statuses),
        "refused": any(r["action"] == "refused" for r in repairs),
    }


# --- telemetry store ----------------------------------------------------------


def telemetry_db() -> dict:
    from muse.cli_impl.telemetry import _existing_store, telemetry_path

    with _existing_store() as store:
        if store is None:
            return {
                "path": str(telemetry_path()), "exists": False, "total": 0,
                "first_ts": None, "last_ts": None, "counts": {},
            }
        return {"exists": True, **store.status()}


def telemetry_export(*, since: str = "7d", format: str = "json"):  # noqa: A002
    from fastapi.responses import Response

    from muse.cli_impl.telemetry import _existing_store
    from muse.core.opspec import parse_duration
    from muse.observability.events import EVENT_COLUMNS

    seconds = parse_duration(since)
    with _existing_store() as store:
        rows = store.export_events(since_ts=time.time() - seconds) if store is not None else []
    if format == "json":
        return Response(json.dumps(rows, indent=2) + "\n", media_type="application/json")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(EVENT_COLUMNS))
    writer.writeheader()
    writer.writerows(rows)
    return Response(buffer.getvalue(), media_type="text/csv")


def telemetry_prune(*, older_than: str = "7d", dry_run: bool = False) -> dict:
    from muse.cli_impl.telemetry import _existing_store
    from muse.core.opspec import parse_duration

    cutoff = time.time() - parse_duration(older_than)
    with _existing_store() as store:
        if store is None:
            return {"count": 0, "dry_run": dry_run,
                    "message": "No telemetry database exists; nothing to prune."}
        count = store.count_before(cutoff) if dry_run else store.prune(cutoff)
    action = "Would prune" if dry_run else "Pruned"
    return {
        "count": count, "dry_run": dry_run,
        "message": f"{action} {count} events older than {older_than}.",
    }


# --- workers and jobs ---------------------------------------------------------


def _restart_response(
    port: int, *, signalled: bool, revived: bool = False, retired: bool = False,
) -> dict:
    message = (
        "worker was signalled but was retired by a disable, eviction or "
        "failed load, so it will not be restarted; re-enable or warm up "
        "the model instead"
        if retired else "auto-restart monitor will respawn the worker"
    )
    return {
        "port": port,
        "signal": "SIGTERM" if signalled else None,
        "revived": revived or not signalled,
        "message": message,
        "restart_count_reset": True,
    }


def workers_restart(*, port: int) -> dict:
    """SIGTERM the worker on ``port`` (the monitor respawns it), or revive it."""
    import signal

    from muse.cli_impl.supervisor import _signal_worker_process, revive_worker

    state = get_supervisor_state()
    # state.lock is an RLock; revive_worker takes it (then spec.process_lock)
    # itself, the same lock order as here.
    with state.lock:
        spec = next((w for w in state.workers if w.port == port), None)
        if spec is None:
            raise OperationError("worker_not_found", f"no worker on port {port}", status=404)
        with spec.process_lock:
            proc = spec.process
            signalled = False
            if proc is not None:
                try:
                    signalled = _signal_worker_process(spec, proc, signal.SIGTERM)
                except Exception as e:  # noqa: BLE001
                    raise OperationError(
                        "terminate_failed",
                        f"failed to SIGTERM worker on port {port}: {e}",
                        status=500,
                    ) from e
            if signalled:
                # Reset the budget only after the exact live generation was
                # signalled: the escape hatch for a worker deep into its budget.
                spec.restart_count = 0
                spec.failure_count = 0
                was_dead = spec.status == "dead"
            exited_not_dead = not signalled and proc is not None and spec.status != "dead"
        if signalled:
            if was_dead:
                # The monitor skips dead specs; revive one it gave up on. False
                # (a retained-dead spec) means nothing will respawn it.
                revived = revive_worker(state, spec)
                return _restart_response(port, signalled=True, revived=revived,
                                         retired=not revived)
            return _restart_response(port, signalled=True)
        if spec.job_id is not None:
            raise OperationError(
                "worker_busy",
                f"worker on port {port} is mid-transition; retry when it settles",
                status=409,
            )
        if exited_not_dead:
            # Already exited and still tracked: the monitor's next tick
            # respawns it; just re-arm the budget.
            with spec.process_lock:
                spec.restart_count = 0
                spec.failure_count = 0
            return _restart_response(port, signalled=False)
        if not revive_worker(state, spec):
            raise OperationError(
                "worker_not_revivable",
                f"worker on port {port} was retired by a disable, eviction or failed "
                "load; re-enable or warm up the model instead",
                status=409,
            )
    return _restart_response(port, signalled=False)


def jobs_list() -> dict:
    return {"jobs": [job.to_dict() for job in get_default_store().list_recent()]}


def jobs_get(*, job_id: str) -> dict:
    job = get_default_store().get(job_id)
    if job is None:
        raise OperationError(
            "job_not_found", f"job {job_id!r} unknown or already reaped", status=404,
        )
    return job.to_dict()


# --- weights ------------------------------------------------------------------


def weights_list(
    *,
    query: str | None = None,
    roots: str | None = None,
    format: str | None = None,  # noqa: A002
    sha256: str | None = None,
    manifest: str | None = None,
    verify: bool = False,
    include_incomplete: bool = True,
    refresh: bool = True,
) -> dict:
    from muse.core.weight_inventory import default_cache_path, locate_weights

    try:
        snap = locate_weights(
            roots,
            query=query,
            sha256=sha256,
            manifest=manifest,
            format=format,
            verify=verify,
            include_incomplete=include_incomplete,
            refresh=refresh,
            cache_path=default_cache_path(),
        )
    except ValueError as exc:
        raise _bad(str(exc)) from exc
    return snap.to_dict()


def weights_verify(*, target: str, roots: str | None = None) -> dict:
    from muse.core.weight_inventory import (
        SIDECAR_FILENAMES,
        SIDECAR_SUFFIX,
        default_cache_path,
        locate_weights,
    )

    target_path = Path(target).expanduser()
    cache_path = default_cache_path()
    is_manifest = (
        target_path.is_file()
        and (
            target_path.name in SIDECAR_FILENAMES
            or target_path.name.endswith(SIDECAR_SUFFIX)
            or target_path.suffix.lower() == ".json"
        )
    )
    try:
        if is_manifest:
            search_roots = roots if roots is not None else str(target_path.parent)
            snap = locate_weights(
                search_roots,
                manifest=target_path,
                verify=True,
                include_incomplete=True,
                include_stale=True,
                cache_path=cache_path,
            )
        elif target_path.is_file():
            snap = locate_weights(
                str(target_path.parent),
                query=target_path.name,
                verify=True,
                include_incomplete=True,
                include_stale=False,
                cache_path=cache_path,
            )
        elif target_path.is_dir():
            snap = locate_weights(
                str(target_path),
                verify=True,
                include_incomplete=True,
                include_stale=False,
                cache_path=cache_path,
            )
        else:
            raise _bad(f"target does not exist: {target_path}")
    except ValueError as exc:
        raise _bad(str(exc)) from exc

    ok = bool(snap.candidates) and all(
        c.complete and c.verification in ("verified", "stat_matched")
        for c in snap.candidates
        if not c.stale
    ) and any(not c.stale for c in snap.candidates)
    return {
        "ok": ok,
        "target": str(target_path),
        **snap.to_dict(),
    }


def weights_manifest(
    *,
    target: str,
    name: str | None = None,
    git_dir: str | None = None,
    base_model: str | None = None,
    recipe: str | None = None,
    write: bool = False,
) -> dict:
    from muse.core.weight_inventory import create_manifest

    try:
        manifest, sidecar_path = create_manifest(
            target,
            name=name,
            git_dir=git_dir,
            base_model=base_model,
            recipe=recipe,
            write_sidecar=write,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise _bad(str(exc)) from exc
    except OSError as exc:
        raise OperationError("manifest_failed", str(exc), status=500) from exc
    return {
        "name": manifest["name"],
        "format": manifest["format"],
        "set_digest": manifest.get("set_digest"),
        "files": manifest["files"],
        "provenance": manifest.get("provenance"),
        "sidecar_path": str(sidecar_path) if sidecar_path else None,
        "manifest": manifest,
    }


# --- the binding --------------------------------------------------------------

HANDLERS: dict[str, Callable[..., Any]] = {
    "models_list": models_list,
    "models_info": models_info,
    "models_remove": models_remove,
    "models_enable": models_enable,
    "models_disable": models_disable,
    "models_warmup": models_warmup,
    "models_set_device": models_set_device,
    "models_set_gpu_layers": models_set_gpu_layers,
    "models_probe": models_probe,
    "models_refresh": models_refresh,
    "models_release_idle": models_release_idle,
    "pull": pull,
    "search": search,
    "weights_list": weights_list,
    "weights_verify": weights_verify,
    "weights_manifest": weights_manifest,
    "config_path": config_path,
    "config_show": config_show,
    "config_generate": config_generate,
    "config_get": config_get,
    "config_set": config_set,
    "config_unset": config_unset,
    "doctor_storage": doctor_storage,
    "storage_prune": storage_prune,
    "storage_dedupe": storage_dedupe,
    "doctor_resources": doctor_resources,
    "telemetry_db": telemetry_db,
    "telemetry_export": telemetry_export,
    "telemetry_prune": telemetry_prune,
    "workers_restart": workers_restart,
    "jobs_list": jobs_list,
    "jobs_get": jobs_get,
}

PRECHECKS: dict[str, Callable[..., None]] = {
    "models_enable": require_known_model,
    "models_probe": probe_precheck,
    "models_refresh": refresh_precheck,
    "pull": pull_precheck,
}
