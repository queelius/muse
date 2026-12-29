"""The admin operation table: every management route and CLI command.

One `OperationSpec` row per route. `muse.admin.routes` builds the FastAPI
route from each row and binds it to a plain function in
`muse.admin.manage`; `muse.cli_impl.http_projection` builds the matching
`muse` command; `muse.core.auth` lists every row in the admin group.
Stdlib only.
"""
from __future__ import annotations

from typing import Any

from muse.core.opspec import OperationSpec, ParamSpec, RenderSpec, TableSpec

DEVICES = ("auto", "cpu", "cuda", "mps")
SEARCH_SORTS = ("downloads", "lastModified", "likes")


def _model_path(description: str = "Catalog model id.") -> ParamSpec:
    return ParamSpec("model_id", "path", "str", required=True, description=description)


def _flag(name: str, description: str, location: str = "body") -> ParamSpec:
    return ParamSpec(name, location, "bool", default=False, description=description)  # type: ignore[arg-type]


def _resources_exit(body: Any) -> int:
    if body.get("refused"):
        return 2
    return 1 if body.get("unhealthy") and not body.get("repaired") else 0


_JOB_TABLE = TableSpec(
    "jobs", ("job_id", "op", "model_id", "state", "started_at", "finished_at", "error"),
    empty="no recent jobs",
)

ADMIN_OPS: tuple[OperationSpec, ...] = (
    # --- models -----------------------------------------------------------
    OperationSpec(
        operation_id="models_list",
        cli_path=("models", "list"),
        method="GET",
        path="/v1/admin/models",
        summary="List bundled, recommended and pulled models with status and memory",
        description=(
            "Every model muse knows: bundled scripts, curated recommendations and "
            "pulled models. Status is enabled_loaded, enabled_unloaded, disabled, "
            "recommended or available. Memory is admission's estimate for the pool "
            "the model loads into."
        ),
        params=(
            ParamSpec("modality", "query", "str", description="Only this modality tag."),
            _flag("installed", "Only models with a catalog entry.", "query"),
            _flag("available", "Only models you could install.", "query"),
        ),
        privilege="admin",
        render=RenderSpec(
            tables=(TableSpec(
                "models", ("status", "id", "modality", "memory_display", "revision",
                           "description"),
                empty="no models",
            ),),
            footer=(
                "enabled: {enabled[gpu_gb]} GB GPU + {enabled[cpu_gb]} GB CPU "
                "({enabled[models]} models, {enabled[loaded]} loaded); "
                "~ marks an annotated estimate, no prefix a probe measurement"
            ),
        ),
    ),
    OperationSpec(
        operation_id="models_info",
        cli_path=("models", "info"),
        method="GET",
        path="/v1/admin/models/{model_id}",
        summary="Show one model's catalog entry, manifest, memory and live state",
        description="Catalog entry, manifest, memory figures and live load state for one model.",
        params=(_model_path(),),
        privilege="admin",
    ),
    OperationSpec(
        operation_id="models_remove",
        cli_path=("models", "remove"),
        method="DELETE",
        path="/v1/admin/models/{model_id}",
        summary="Unregister a model from the catalog",
        description="Refused with 409 while the model is loaded.",
        params=(
            _model_path(),
            _flag(
                "purge",
                "Also delete the per-model venv and unshared Muse-owned weights.",
                "query",
            ),
        ),
        privilege="admin",
        render=RenderSpec(message="removed {model_id} (purged: {purged})"),
    ),
    OperationSpec(
        operation_id="models_enable",
        cli_path=("models", "enable"),
        method="POST",
        path="/v1/admin/models/{model_id}/enable",
        summary="Enable a pulled model and load it into a worker",
        description="Marks the model enabled in the catalog, then loads it.",
        params=(_model_path(),),
        privilege="admin",
        job=True,
        timeout=900.0,
    ),
    OperationSpec(
        operation_id="models_disable",
        cli_path=("models", "disable"),
        method="POST",
        path="/v1/admin/models/{model_id}/disable",
        summary="Disable a model and unload it from its worker",
        description="Requests for a disabled model fail until it is enabled again.",
        params=(_model_path(),),
        privilege="admin",
        timeout=120.0,
    ),
    OperationSpec(
        operation_id="models_warmup",
        cli_path=("models", "warmup"),
        method="POST",
        path="/v1/admin/models/{model_id}/warmup",
        summary="Load a model now without serving a request",
        description="Blocks until the cold load finishes. The model stays evictable.",
        params=(_model_path(),),
        privilege="admin",
        render=RenderSpec(message="warmed up {model_id} (worker port {worker_port})"),
        timeout=300.0,
    ),
    OperationSpec(
        operation_id="models_set_device",
        cli_path=("models", "set-device"),
        method="POST",
        path="/v1/admin/models/{model_id}/device",
        summary="Pin a model's load device, overriding its manifest and the --device flag",
        description=(
            "Writes a per-model device_override. Precedence at load time: override, "
            "manifest capabilities.device, `muse serve --device`, auto. Takes effect "
            "on the next cold load. Pass exactly one of device or clear."
        ),
        params=(
            _model_path(),
            ParamSpec("device", "body", "str", choices=DEVICES, positional=True,
                      description="Device to pin: auto, cpu, cuda or mps."),
            _flag("clear", "Remove the override."),
        ),
        privilege="admin",
        render=RenderSpec(message="{message}"),
    ),
    OperationSpec(
        operation_id="models_set_gpu_layers",
        cli_path=("models", "set-gpu-layers"),
        method="POST",
        path="/v1/admin/models/{model_id}/gpu-layers",
        summary="Pin a GGUF model's llama.cpp GPU layer count",
        description=(
            "Writes a per-model gpu_layers_override (n_gpu_layers). Pass exactly one "
            "of n (0 is pure CPU), all (every layer, -1) or clear. GGUF models only. "
            "Takes effect on the next cold load; probe again afterwards."
        ),
        params=(
            _model_path(),
            ParamSpec("n", "body", "int", minimum=-1, positional=True,
                      description="Layers to offload to the GPU (0 = pure CPU)."),
            _flag("all", "Offload every layer to the GPU (writes -1)."),
            _flag("clear", "Remove the pin."),
        ),
        privilege="admin",
        render=RenderSpec(message="{message}"),
    ),
    OperationSpec(
        operation_id="models_probe",
        cli_path=("models", "probe"),
        method="POST",
        path="/v1/admin/models/probe",
        summary="Measure VRAM/RAM by loading a model and running representative inference",
        description=(
            "Probes one model, or every enabled pulled model when model_id is "
            "omitted. Each probe runs in the model's own venv and its peak is "
            "stored under measurements.<device>."
        ),
        params=(
            ParamSpec("model_id", "body", "str", positional=True,
                      description="Model to probe; omit to probe every enabled model."),
            _flag("no_inference", "Load only; skip inference (undersells peak)."),
            ParamSpec("device", "body", "str", choices=DEVICES,
                      description="Override the model's device for this probe."),
        ),
        privilege="admin",
        job=True,
        timeout=7200.0,
    ),
    OperationSpec(
        operation_id="models_refresh",
        cli_path=("models", "refresh"),
        method="POST",
        path="/v1/admin/models/refresh",
        summary="Re-install museq[server] and the model's pip_extras into per-model venvs",
        description=(
            "Refreshes one model, every pulled model (all) or every enabled model "
            "(enabled). Running workers keep their old environment until they restart."
        ),
        params=(
            ParamSpec("model_id", "body", "str", positional=True,
                      description="Model to refresh; omit with all or enabled."),
            _flag("all", "Refresh every pulled venv."),
            _flag("enabled", "Refresh only enabled venvs."),
            _flag("no_extras", "Only refresh museq[server]; skip the model's pip_extras."),
        ),
        privilege="admin",
        job=True,
        timeout=7200.0,
    ),
    OperationSpec(
        operation_id="models_release_idle",
        cli_path=("models", "release-idle"),
        method="POST",
        path="/v1/admin/models/release-idle",
        summary="Unload every model that has no request in flight, now",
        description=(
            "Frees memory for another service without waiting for idle timeouts. "
            "Uses the idle sweeper's eviction path with a zero threshold. Models "
            "with requests in flight, and models sharing a worker with one, stay "
            "loaded. The reply lists what was released and what was skipped and why."
        ),
        privilege="admin",
        timeout=300.0,
        render=RenderSpec(tables=(
            TableSpec("released", ("model_id",), title="Released", empty="none"),
            TableSpec("skipped", ("model_id", "reason"), title="Skipped", empty="none"),
        )),
    ),
    OperationSpec(
        operation_id="pull",
        cli_path=("pull",),
        method="POST",
        path="/v1/admin/models/pull",
        summary="Download weights and install dependencies for a model",
        description=(
            "Accepts a bundled model id, a curated alias or a resolver URI "
            "(hf://..., file://..., github://...). The pull ends with a probe; if it fails the "
            "model is left installed but disabled. no_probe skips it."
        ),
        params=(
            ParamSpec("identifier", "body", "str", required=True, positional=True,
                      description="Bundled id, curated alias or resolver URI."),
            _flag("no_probe", "Skip the post-pull probe (for pulls aimed at another device)."),
            ParamSpec("base", "body", "str",
                      description="LoRA pulls: the base model (a pulled id or an org/name repo)."),
            ParamSpec("id", "body", "str",
                      description="Resolver URIs: the catalog id to install under."),
            ParamSpec("modality", "body", "str",
                      description="Resolver URIs: the repo's modality tag when Hub metadata lacks it."),
            ParamSpec("revision", "body", "str",
                      description="A commit, tag or branch; resolved to one commit and recorded."),
            _flag(
                "in_place",
                "Local file:// URIs: register external weights read-only without copying into Muse's store.",
            ),
        ),
        privilege="admin",
        job=True,
        timeout=14400.0,
    ),
    OperationSpec(
        operation_id="search",
        cli_path=("search",),
        method="GET",
        path="/v1/admin/search",
        summary="Search resolvers (Hugging Face or a local GGUF dir) for pullable models",
        description="Rows with unknown size pass a max_size_gb filter.",
        params=(
            ParamSpec("query", "query", "str", required=True, positional=True,
                      description="Search query."),
            ParamSpec("modality", "query", "str", description="Only this modality tag."),
            ParamSpec("limit", "query", "int", default=20, minimum=1, maximum=500,
                      description="Maximum rows."),
            ParamSpec("sort", "query", "str", default="downloads", choices=SEARCH_SORTS,
                      description="Sort order."),
            ParamSpec("max_size_gb", "query", "float", minimum=0,
                      description="Drop rows larger than this many GB."),
            ParamSpec("backend", "query", "str", default="hf",
                      description="Resolver backend: hf, or file for a local GGUF dir."),
        ),
        privilege="admin",
        timeout=120.0,
        render=RenderSpec(tables=(TableSpec(
            "results", ("uri", "size_gb:gb", "downloads", "license", "description"),
            empty="no results",
        ),)),
    ),
    # --- weights (Linux-native multiparty weight inventory) ------------------
    OperationSpec(
        operation_id="weights_list",
        cli_path=("weights", "list"),
        method="GET",
        path="/v1/admin/weights",
        summary="Discover and inspect weight artifact sets across configured filesystem roots",
        description=(
            "Scans configured paths.weight_roots (or paths.gguf_dir, or explicit roots) "
            "read-only using registered adapters (Linux filesystem + Ollama). Keeps "
            "completeness separate from SHA-256 verification and retains cached entries "
            "as stale when a root is unavailable or unmounted."
        ),
        params=(
            ParamSpec("query", "query", "str", positional=True,
                      description="Substring filter over name, path, format, digest or provenance."),
            ParamSpec("roots", "query", "str",
                      description="Colon-separated search roots overriding paths.weight_roots."),
            ParamSpec("format", "query", "str",
                      description="Only this format (e.g. gguf, gguf_projector, safetensors, lora_adapter)."),
            ParamSpec("sha256", "query", "str",
                      description="Match file or set SHA-256 hex prefix."),
            ParamSpec("manifest", "query", "str",
                      description="Path to a portable JSON weight manifest to locate across roots."),
            _flag("verify", "Compute and verify SHA-256 digests on disk.", "query"),
            ParamSpec("include_incomplete", "query", "bool", default=True,
                      description="Include incomplete shard sets in results."),
            ParamSpec("refresh", "query", "bool", default=True,
                      description="Rescan roots on disk (false reads cached observations)."),
        ),
        privilege="admin",
        offline_capable=True,
        timeout=600.0,
        render=RenderSpec(tables=(
            TableSpec("roots", ("status", "configured_path", "candidate_count", "error"),
                      title="Roots", empty="no roots configured"),
            TableSpec("candidates", ("name", "format", "complete", "verification",
                                     "total_bytes:bytes", "stale", "directory"),
                      title="Weights", empty="no weights found"),
        )),
    ),
    OperationSpec(
        operation_id="weights_verify",
        cli_path=("weights", "verify"),
        method="POST",
        path="/v1/admin/weights/verify",
        summary="Verify completeness and SHA-256 integrity of a weight file, directory or manifest",
        description=(
            "Hashes files at target (or searches roots when target is a JSON manifest) "
            "and reports verified, mismatch or partial status. Exits 1 on mismatch or incomplete."
        ),
        params=(
            ParamSpec("target", "body", "str", required=True, positional=True,
                      description="Path to a weight file/directory or a JSON weight manifest."),
            ParamSpec("roots", "body", "str",
                      description="Colon-separated search roots when verifying a manifest across roots."),
        ),
        privilege="admin",
        offline_capable=True,
        exit_code=lambda body: 0 if body.get("ok") else 1,
        timeout=3600.0,
        render=RenderSpec(
            fields=("ok", "target"),
            tables=(TableSpec("candidates", ("name", "format", "complete", "verification",
                                             "total_bytes:bytes", "directory"),
                              empty="no matching candidates"),),
        ),
    ),
    OperationSpec(
        operation_id="weights_manifest",
        cli_path=("weights", "manifest"),
        method="POST",
        path="/v1/admin/weights/manifest",
        summary="Hash a weight set and produce a portable SHA-256 + Git provenance manifest",
        description=(
            "Computes SHA-256 digests and sizes for a weight file or directory, "
            "attaches optional Git commit/repo provenance, and optionally writes "
            "an open-ended sidecar .muse-weights.json file."
        ),
        params=(
            ParamSpec("target", "body", "str", required=True, positional=True,
                      description="Path to a local weight file or artifact directory."),
            ParamSpec("name", "body", "str",
                      description="Human-friendly artifact name (defaults to file/dir stem)."),
            ParamSpec("git_dir", "body", "str",
                      description="Git repository directory to record commit/remote provenance from."),
            ParamSpec("base_model", "body", "str",
                      description="Base model identifier or revision."),
            ParamSpec("recipe", "body", "str",
                      description="Training recipe, quantization note or run identifier."),
            _flag("write", "Write an optional sidecar <name>.muse-weights.json beside the weights."),
        ),
        privilege="admin",
        offline_capable=True,
        timeout=3600.0,
        render=RenderSpec(
            fields=("name", "format", "set_digest", "sidecar_path"),
            tables=(TableSpec("files", ("filename", "role", "size_bytes:bytes", "sha256"),
                              empty="no files"),),
        ),
    ),
    # --- config -------------------------------------------------------------
    OperationSpec(
        operation_id="config_path",
        cli_path=("config", "path"),
        method="GET",
        path="/v1/admin/config/path",
        summary="Print the server's config.yaml path",
        description="The config file the server reads.",
        privilege="admin",
        render=RenderSpec(message="{path}"),
    ),
    OperationSpec(
        operation_id="config_show",
        cli_path=("config", "show"),
        method="GET",
        path="/v1/admin/config",
        summary="Show every setting's value and source (env, file or default)",
        description="Sensitive settings show as set or unset. Includes the GPUs muse uses.",
        privilege="admin",
        render=RenderSpec(
            fields=("gpu_error",),
            tables=(
                TableSpec("settings", ("key", "value", "source", "env")),
                TableSpec("gpus", ("pool", "index", "name", "uuid", "total_gb"),
                          title="NVIDIA GPUs muse uses", empty="none visible"),
            ),
        ),
    ),
    OperationSpec(
        operation_id="config_generate",
        cli_path=("config", "generate"),
        method="POST",
        path="/v1/admin/config/generate",
        summary="Write a fully commented config.yaml template to the config path",
        description="Refused with 409 when the file exists, unless force is set.",
        params=(_flag("force", "Overwrite an existing config.yaml."),),
        privilege="admin",
        render=RenderSpec(message="wrote {path}"),
    ),
    OperationSpec(
        operation_id="config_get",
        cli_path=("config", "get"),
        method="GET",
        path="/v1/admin/config/{key}",
        summary="Print one setting's value",
        description="Sensitive settings show as set or unset.",
        params=(ParamSpec("key", "path", "str", required=True,
                          description="Dotted setting key, e.g. server.port."),),
        privilege="admin",
        render=RenderSpec(message="{value}"),
    ),
    OperationSpec(
        operation_id="config_set",
        cli_path=("config", "set"),
        method="PUT",
        path="/v1/admin/config/{key}",
        summary="Write one setting into config.yaml (strict validation)",
        description="The value is coerced per the setting's type; a bad value is a 400.",
        params=(
            ParamSpec("key", "path", "str", required=True, description="Dotted setting key."),
            ParamSpec("value", "body", "str", required=True, positional=True,
                      description="Raw value, coerced per the setting's type."),
        ),
        privilege="admin",
        render=RenderSpec(message="set {key} = {value}"),
    ),
    OperationSpec(
        operation_id="config_unset",
        cli_path=("config", "unset"),
        method="DELETE",
        path="/v1/admin/config/{key}",
        summary="Remove one setting from config.yaml so it falls back to env or default",
        description="Reports whether the key was set.",
        params=(ParamSpec("key", "path", "str", required=True, description="Dotted setting key."),),
        privilege="admin",
        render=RenderSpec(message="{message}"),
    ),
    # --- storage and diagnostics -----------------------------------------
    OperationSpec(
        operation_id="doctor_storage",
        cli_path=("doctor", "storage"),
        method="GET",
        path="/v1/admin/storage",
        summary="Inspect owned and adjacent shared storage without changing it",
        description="actionable is true when cleanup or attention is needed (CLI exit 1).",
        privilege="admin",
        exit_code=lambda body: 1 if body.get("actionable") else 0,
        timeout=300.0,
    ),
    OperationSpec(
        operation_id="storage_prune",
        cli_path=("storage", "prune"),
        method="POST",
        path="/v1/admin/storage/prune",
        summary="Delete old partial and staging data; unreferenced models need opt-in",
        description="Reports each action and the bytes reclaimed. Failures give CLI exit 2.",
        params=(
            _flag("dry_run", "Show the plan without deleting."),
            _flag(
                "include_unreferenced",
                "Also delete old Muse-owned venvs/weights with no catalog reference.",
            ),
            ParamSpec("older_than_hours", "body", "float", default=24.0, minimum=0,
                      description="Only prune items untouched for this many hours."),
        ),
        privilege="admin",
        exit_code=lambda body: 2 if body.get("failures") else 0,
        timeout=900.0,
        render=RenderSpec(
            fields=("notices", "estimated_bytes:bytes", "reclaimed_bytes:bytes"),
            tables=(TableSpec(
                "outcomes", ("action", "estimated_bytes:bytes", "path", "detail"),
                empty="nothing eligible to prune",
            ),),
        ),
    ),
    OperationSpec(
        operation_id="storage_dedupe",
        cli_path=("storage", "dedupe"),
        method="POST",
        path="/v1/admin/storage/dedupe",
        summary="Hardlink duplicate package files and weight blobs of at least 64 KiB",
        description="Reports files scanned, linked and bytes reclaimed for venvs and weights.",
        params=(_flag("dry_run", "Report what would be linked without changing files."),),
        privilege="admin",
        timeout=3600.0,
    ),
    OperationSpec(
        operation_id="doctor_resources",
        cli_path=("doctor", "resources"),
        method="POST",
        path="/v1/admin/doctor/resources",
        summary="Inspect Muse's process registry; optionally repair verified orphans",
        description=(
            "Lists registered supervisors, workers and admin jobs. repair removes "
            "stale records and stops identity-verified orphan process leaders."
        ),
        params=(
            _flag("repair", "Remove stale records and stop verified orphans."),
            ParamSpec("grace", "body", "float", default=5.0, minimum=0,
                      description="Seconds to wait before force-killing a verified orphan."),
        ),
        privilege="admin",
        exit_code=_resources_exit,
        timeout=120.0,
        render=RenderSpec(tables=(
            TableSpec("resources", ("kind", "pid", "state", "port", "models", "resource_id",
                                    "detail"), empty="no Muse-owned runtime resources"),
            TableSpec("repairs", ("resource_id", "action", "detail"), title="Repairs",
                      empty="none"),
        )),
    ),
    # --- telemetry store ------------------------------------------------------
    OperationSpec(
        operation_id="telemetry_db",
        cli_path=("telemetry", "db"),
        method="GET",
        path="/v1/admin/telemetry/db",
        summary="Show the telemetry SQLite database location, bounds and event counts",
        description="exists is false until the server records telemetry.",
        privilege="admin",
        render=RenderSpec(fields=("path", "exists", "total", "first_ts:utc", "last_ts:utc",
                                  "counts")),
    ),
    OperationSpec(
        operation_id="telemetry_export",
        cli_path=("telemetry", "export"),
        method="GET",
        path="/v1/admin/telemetry/export",
        summary="Download raw telemetry events as JSON or CSV",
        description="The response body is the export file.",
        params=(
            ParamSpec("since", "query", "duration", default="7d", description="Lookback window."),
            ParamSpec("format", "query", "str", default="json", choices=("json", "csv"),
                      description="Export encoding."),
        ),
        response_kind="binary",
        output_default=None,
        privilege="admin",
        timeout=300.0,
    ),
    OperationSpec(
        operation_id="telemetry_prune",
        cli_path=("telemetry", "prune"),
        method="POST",
        path="/v1/admin/telemetry/prune",
        summary="Delete telemetry events older than a duration",
        description="dry_run counts without deleting.",
        params=(
            ParamSpec("older_than", "body", "duration", default="7d",
                      description="Delete events older than this."),
            _flag("dry_run", "Count without deleting."),
        ),
        privilege="admin",
        render=RenderSpec(message="{message}"),
    ),
    # --- workers and jobs -----------------------------------------------------
    OperationSpec(
        operation_id="workers_restart",
        cli_path=("workers", "restart"),
        method="POST",
        path="/v1/admin/workers/{port}/restart",
        summary="Restart (or revive) the worker on a port",
        description=(
            "Sends SIGTERM; the monitor respawns it. Revives a worker the monitor "
            "gave up on. 409 worker_not_revivable for one retired by a disable, "
            "eviction or failed load."
        ),
        params=(ParamSpec("port", "path", "int", required=True, minimum=1, maximum=65535,
                          description="Worker port."),),
        privilege="admin",
        render=RenderSpec(message="{message}"),
    ),
    OperationSpec(
        operation_id="jobs_list",
        cli_path=("jobs", "list"),
        method="GET",
        path="/v1/admin/jobs",
        summary="List recent admin jobs, newest first",
        description="Jobs are kept for ten minutes after they finish.",
        privilege="admin",
        render=RenderSpec(tables=(_JOB_TABLE,)),
    ),
    OperationSpec(
        operation_id="jobs_get",
        cli_path=("jobs", "get"),
        method="GET",
        path="/v1/admin/jobs/{job_id}",
        summary="Show one admin job and its log",
        description="404 once the job is reaped.",
        params=(ParamSpec("job_id", "path", "str", required=True, description="Job id."),),
        privilege="admin",
        render=RenderSpec(
            fields=("job_id", "op", "model_id", "state", "error", "result"),
            lines="log_lines",
        ),
    ),
)

ADMIN_OPS_BY_ID: dict[str, OperationSpec] = {op.operation_id: op for op in ADMIN_OPS}
