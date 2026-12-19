"""Admin & observability tools wrapping muse.admin.client.AdminClient.

Ten tools cover the admin + live status surface (`/status`, `/v1/admin/*`):

  - muse_list_models           enabled model catalog overview (/v1/models)
  - muse_get_status            live pools, workers, queues, and models (/status)
  - muse_search_models         resolver-search for pullable HF repos
  - muse_pull_model            download weights + install deps
  - muse_remove_model          drop from catalog
  - muse_enable_model          load into a worker
  - muse_disable_model         unload from a worker
  - muse_probe_model           measure VRAM / RAM
  - muse_release_idle          unload every idle model now
  - muse_get_jobs              poll a single job or list recent jobs

Long-running ops (pull, probe, enable) return a job_id to the LLM and
hint at polling via muse_get_jobs. An ``AdminClientError`` is reported
by ``MCPServer.call_handler`` as an ``admin_api_error`` block.

Auth: each handler inherits the bearer token the MuseClient was
constructed with (from MUSE_TOKEN by default). Under default
closed-by-default auth (`auth.anonymous_scope: none`), all server routes
— including `/v1/models` (`muse_list_models`) — require a token covering
their scope; only `muse_search_models` runs locally against Hugging Face.
"""
from __future__ import annotations

from mcp.types import Tool, ToolAnnotations

from muse.mcp.client import MuseClient
from muse.mcp.tools import ADMIN_TOOLS, ToolEntry
from muse.mcp.tools._common import json_block


def _job_reply(out: dict, estimated_time: str) -> list[dict]:
    """The reply for an async admin op: its job id and how to poll it."""
    return [json_block({
        "job_id": out.get("job_id"),
        "status": out.get("status"),
        "poll_with": f"muse_get_jobs(job_id='{out.get('job_id')}')",
        "estimated_time": estimated_time,
    })]


# ---- handlers ----

def _handle_list_models(client: MuseClient, args: dict) -> list[dict]:
    out = client.list_models()
    rows = out.get("data", [])
    if (m := args.get("filter_modality")):
        rows = [r for r in rows if r.get("modality") == m]
    if (s := args.get("filter_status")):
        # /v1/models entries carry the boolean `loaded`, not a `status`
        # string (disabled models are omitted from the list entirely), so
        # filter on load state. Unrecognized values leave rows unfiltered
        # rather than silently returning zero (M8).
        want = {"loaded": True, "unloaded": False}.get(s)
        if want is not None:
            rows = [r for r in rows if bool(r.get("loaded")) is want]
    return [json_block({"data": rows, "count": len(rows)})]


def _handle_get_status(client: MuseClient, args: dict) -> list[dict]:
    return [json_block(client.admin.status(
        model=args.get("model"),
        recent=int(args.get("recent", 5)),
    ))]


def _handle_search_models(client: MuseClient, args: dict) -> list[dict]:
    out = client.search_models(
        query=args["query"],
        modality=args.get("modality"),
        max_size_gb=args.get("max_size_gb"),
        limit=args.get("limit", 20),
    )
    return [json_block({
        "results": out["results"],
        "count": len(out["results"]),
    })]


def _handle_pull_model(client: MuseClient, args: dict) -> list[dict]:
    return _job_reply(
        client.admin.pull(
            args["identifier"],
            modality=args.get("modality"),
            model_id=args.get("id"),
            base=args.get("base"),
            revision=args.get("revision"),
            no_probe=args.get("no_probe") is True,
        ),
        "30 seconds to 5 minutes depending on model size and download speed",
    )


def _handle_remove_model(client: MuseClient, args: dict) -> list[dict]:
    return [json_block(client.admin.remove(
        args["model_id"], purge=bool(args.get("purge", False)),
    ))]


def _handle_enable_model(client: MuseClient, args: dict) -> list[dict]:
    return _job_reply(
        client.admin.enable(args["model_id"]),
        "5 to 60 seconds depending on model load time",
    )


def _handle_disable_model(client: MuseClient, args: dict) -> list[dict]:
    return [json_block(client.admin.disable(args["model_id"]))]


def _handle_probe_model(client: MuseClient, args: dict) -> list[dict]:
    return _job_reply(
        client.admin.probe(
            args["model_id"],
            no_inference=bool(args.get("no_inference", False)),
            device=args.get("device"),
        ),
        "10 seconds to 5 minutes per model",
    )


def _handle_release_idle(client: MuseClient, args: dict) -> list[dict]:
    return [json_block(client.admin.release_idle())]


def _handle_get_jobs(client: MuseClient, args: dict) -> list[dict]:
    if args.get("job_id"):
        return [json_block(client.admin.job(args["job_id"]))]
    return [json_block(client.admin.jobs())]


# ---- tool definitions ----

# Hints for clients deciding whether to confirm a call. Reads never change
# muse; enable and probe load or measure something and are safe to repeat.
# Remove deletes catalog state (and a venv with purge), disable takes a model
# out of service, and pull is destructive too: a re-pull replaces weights and
# a failed probe leaves a working model disabled. Only the Hub-facing tools
# (search, pull) reach outside the local muse server.
def _hints(*, read_only: bool = False, destructive: bool = False,
           hub: bool = False) -> ToolAnnotations:
    # Every admin tool is safe to repeat.
    return ToolAnnotations(readOnlyHint=read_only, destructiveHint=destructive,
                           idempotentHint=True, openWorldHint=hub)


_READ = _hints(read_only=True)
_READ_HUB = _hints(read_only=True, hub=True)
_CHANGE = _hints()
_DESTRUCTIVE = _hints(destructive=True)
_DESTRUCTIVE_HUB = _hints(destructive=True, hub=True)

ADMIN_TOOLS.extend([
    ToolEntry(
        tool=Tool(
            name="muse_list_models",
            title="List enabled models",
            annotations=_READ,
            description=(
                "List the enabled models (/v1/models) with id, modality, "
                "capabilities and `loaded` (resident now; a cold model loads "
                "on its first request). Disabled and not-yet-pulled models "
                "are not listed: use muse_search_models for those. Requires "
                "discovery access (MUSE_TOKEN or a token covering discovery, "
                "unless auth.anonymous_scope permits discovery)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "filter_modality": {
                        "type": "string",
                        "description": (
                            "Filter to one modality, e.g. 'chat/completion', "
                            "'audio/speech', 'image/generation'."
                        ),
                    },
                    "filter_status": {
                        "type": "string",
                        "enum": ["loaded", "unloaded"],
                        "description": (
                            "Filter by runtime load state: 'loaded' (resident "
                            "on a worker) or 'unloaded' (enabled but cold). The "
                            "list only includes enabled models."
                        ),
                    },
                },
            },
        ),
        handler=_handle_list_models,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_get_status",
            title="Get live server status",
            annotations=_READ,
            description=(
                "Live server inventory from GET /status: GPU/CPU memory pools, "
                "loadable headroom, running workers (pid, port, uptime, restarts), "
                "resident and queued models, idle timers, and recent events. "
                "Pass `model` to scope models, workers, and events to one model ID. "
                "Requires telemetry/admin access."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Optional model ID to scope models, workers, and recent events.",
                    },
                    "recent": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 50,
                        "default": 5,
                        "description": "Number of recent lifecycle/request events to include (0..50).",
                    },
                },
            },
        ),
        handler=_handle_get_status,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_search_models",
            title="Search pullable models",
            annotations=_READ_HUB,
            description=(
                "Search HuggingFace for muse-pullable models matching a "
                "query. Use this to discover candidate models before "
                "calling muse_pull_model. Filter by modality and "
                "max size to narrow the result set. Runs in this MCP "
                "process against the Hugging Face Hub; no server token needed."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords (e.g. 'qwen3', 'whisper').",
                    },
                    "modality": {
                        "type": "string",
                        "description": "Optional modality filter (e.g. 'chat/completion').",
                    },
                    "max_size_gb": {
                        "type": "number",
                        "description": "Skip results larger than this many GB.",
                    },
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": ["query"],
            },
        ),
        handler=_handle_search_models,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_pull_model",
            title="Pull a model",
            annotations=_DESTRUCTIVE_HUB,
            description=(
                "Download model weights and install per-model "
                "dependencies. Long-running: returns a job_id; poll "
                "muse_get_jobs to track progress. Accepts a curated "
                "alias (e.g. 'kokoro-82m') or resolver URI (e.g. "
                "'hf://Qwen/Qwen3-9B-GGUF@q4_k_m'). The pull ends with a "
                "probe; if the probe fails the job fails and the model is "
                "left disabled. If the job fails because the repo's "
                "metadata does not identify its modality, retry with "
                "`modality`; muse never guesses from repo names. "
                "Requires admin access (MUSE_TOKEN or a token covering admin)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "identifier": {
                        "type": "string",
                        "description": (
                            "Curated alias or resolver URI to pull."
                        ),
                    },
                    "modality": {
                        "type": "string",
                        "description": (
                            "Resolver URIs only: the repo's modality tag "
                            "(e.g. 'image/upscale'), used instead of reading "
                            "it from Hub metadata."
                        ),
                    },
                    "id": {
                        "type": "string",
                        "description": (
                            "Resolver URIs only: catalog id to install under."
                        ),
                    },
                    "base": {
                        "type": "string",
                        "description": (
                            "LoRA adapters: base model (a pulled muse id or "
                            "an org/name HF repo)."
                        ),
                    },
                    "revision": {
                        "type": "string",
                        "description": (
                            "hf:// sources: a commit, tag or branch. The pull "
                            "installs the commit it resolves to. Refused for "
                            "file:// and bundled models, and when it "
                            "contradicts a reviewed pin."
                        ),
                    },
                    "no_probe": {
                        "type": "boolean",
                        "default": False,
                        "description": "Skip the post-pull probe.",
                    },
                },
                "required": ["identifier"],
            },
        ),
        handler=_handle_pull_model,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_remove_model",
            title="Remove a model",
            annotations=_DESTRUCTIVE,
            description=(
                "Remove a model from muse's catalog. Pass purge=true "
                "to also delete its per-model venv. Refuses to remove "
                "loaded models; disable first. Requires admin access "
                "(MUSE_TOKEN or a token covering admin)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "Catalog id to remove.",
                    },
                    "purge": {
                        "type": "boolean",
                        "default": False,
                        "description": "Also delete the per-model venv.",
                    },
                },
                "required": ["model_id"],
            },
        ),
        handler=_handle_remove_model,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_enable_model",
            title="Enable a model",
            annotations=_CHANGE,
            description=(
                "Enable a pulled model: marks it enabled in the catalog "
                "and loads it into a worker. Not needed to use an enabled "
                "model: inference calls load it on demand. Long-running: "
                "returns job_id; poll muse_get_jobs. Requires admin access "
                "(MUSE_TOKEN or a token covering admin)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "model_id": {"type": "string"},
                },
                "required": ["model_id"],
            },
        ),
        handler=_handle_enable_model,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_disable_model",
            title="Disable a model",
            annotations=_DESTRUCTIVE,
            description=(
                "Disable a model: marks it disabled in the catalog and "
                "unloads it from its worker, so requests for it fail until "
                "it is enabled again. Synchronous. Requires admin access "
                "(MUSE_TOKEN or a token covering admin)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "model_id": {"type": "string"},
                },
                "required": ["model_id"],
            },
        ),
        handler=_handle_disable_model,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_probe_model",
            title="Probe model memory",
            annotations=_CHANGE,
            description=(
                "Measure a model's VRAM/RAM by loading + running "
                "representative inference. Long-running: returns "
                "job_id; poll muse_get_jobs. Requires admin access "
                "(MUSE_TOKEN or a token covering admin)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "model_id": {"type": "string"},
                    "no_inference": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Skip representative inference (faster but "
                            "undersells peak memory)."
                        ),
                    },
                    "device": {
                        "type": "string",
                        "enum": ["auto", "cpu", "cuda", "mps"],
                        "description": "Override the model's device preference.",
                    },
                },
                "required": ["model_id"],
            },
        ),
        handler=_handle_probe_model,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_release_idle",
            title="Release idle models",
            annotations=_CHANGE,
            description=(
                "Unload every model that has no request in flight, now, so "
                "another program can use the GPU without waiting for idle "
                "timeouts. Models in use, and models sharing a worker with "
                "one, stay loaded. Returns `released` and `skipped` (with a "
                "reason each). Released models reload on their next request. "
                "Synchronous. Requires admin access "
                "(MUSE_TOKEN or a token covering admin)."
            ),
            inputSchema={"type": "object", "properties": {}},
        ),
        handler=_handle_release_idle,
    ),
    ToolEntry(
        tool=Tool(
            name="muse_get_jobs",
            title="Get admin jobs",
            annotations=_READ,
            description=(
                "Poll a long-running admin job by id, or list recent "
                "jobs when called without job_id. State machine: "
                "pending -> running -> done | failed. Use after "
                "muse_pull_model, muse_enable_model, or muse_probe_model "
                "to track progress. Requires admin access "
                "(MUSE_TOKEN or a token covering admin)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": (
                            "Specific job id to poll; omit to list recent."
                        ),
                    },
                },
            },
        ),
        handler=_handle_get_jobs,
    ),
])
