"""Discovery entry points on the gateway: `/`, `/.well-known/muse.json`,
`/llms.txt`, and a complete `/openapi.json`.

Every inference route lives behind the gateway's catch-all proxy, so the
gateway's own OpenAPI document lists only admin and telemetry paths. The
merged document built here adds every modality router's operations (each
router mounted on a throwaway app against an empty registry), so an agent
can read real request schemas.
"""
from __future__ import annotations

import copy
import logging
from typing import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse

from muse.core.discovery import (
    discover_modalities,
    light_hooks,
    modality_dirs,
    modality_discovery,
)
from muse.core.light import RegistryLightCatalog
from muse.core.registry import ModalityRegistry

logger = logging.getLogger(__name__)

POINTER = {
    "object": "muse.server",
    "capabilities": "/v1/capabilities",
    "openapi": "/openapi.json",
    "llms_txt": "/llms.txt",
    "models": "/v1/models",
}

_METHODS = ("get", "post", "put", "delete", "patch")


def _rewrite_refs(node, renames: dict[str, str]):
    """Rewrite `#/components/schemas/<old>` refs in place."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
            name = ref.rsplit("/", 1)[1]
            if name in renames:
                node["$ref"] = "#/components/schemas/" + renames[name]
        for v in node.values():
            _rewrite_refs(v, renames)
    elif isinstance(node, list):
        for v in node:
            _rewrite_refs(v, renames)


def _slug(tag: str) -> str:
    return "".join(p.capitalize() for p in tag.replace("/", "_").split("_"))


def _modality_schema(tag: str, build_router, build_light_router=None) -> dict | None:
    """One modality's OpenAPI: its router plus its light router (if any),
    each built over an empty registry."""
    try:
        app = FastAPI()
        registry = ModalityRegistry()
        app.include_router(build_router(registry))
        if build_light_router is not None:
            app.include_router(build_light_router(RegistryLightCatalog(registry)))
        return copy.deepcopy(app.openapi())
    except Exception as exc:  # noqa: BLE001
        logger.warning("skipping %s in OpenAPI: router failed to build: %s", tag, exc)
        return None


def merge_openapi(base: dict) -> dict:
    """`base` (the gateway's own schema) plus every modality's operations.

    The gateway wins on a (path, method) clash. A component schema whose
    name is already taken by a different shape is renamed with the modality
    prefix (and that modality's refs rewritten); identical shapes are shared.
    """
    merged = copy.deepcopy(base)
    paths = merged.setdefault("paths", {})
    schemas = merged.setdefault("components", {}).setdefault("schemas", {})
    discovery = modality_discovery()

    try:
        routers = discover_modalities(modality_dirs())
        light = {t: h.build_light_router for t, h in light_hooks().items()}
    except Exception as exc:  # noqa: BLE001
        logger.warning("modality discovery failed for OpenAPI: %s", exc)
        routers, light = {}, {}

    for tag, build_router in sorted(routers.items()):
        sub = _modality_schema(tag, build_router, light.get(tag))
        if sub is None:
            continue
        sub_schemas = sub.get("components", {}).get("schemas", {})
        renames: dict[str, str] = {}
        for name, schema in sub_schemas.items():
            if name in schemas and schemas[name] != schema:
                new = f"{_slug(tag)}{name}"
                renames[name] = new
        _rewrite_refs(sub, renames)
        for name, schema in sub_schemas.items():
            schemas.setdefault(renames.get(name, name), schema)

        summaries = {
            (r["method"].lower(), r["path"]): d["summary"]
            for d in [discovery.get(tag)] if d
            for r in d["routes"]
        }
        for path, item in sub.get("paths", {}).items():
            for method in _METHODS:
                op = item.get(method)
                if op is None:
                    continue
                target = paths.setdefault(path, {})
                if method in target:
                    continue
                op = copy.deepcopy(op)
                if (method, path) in summaries:
                    op["description"] = summaries[(method, path)]
                op["tags"] = [tag]
                target[method] = op
    return merged


def _preferred_root_format(accept_header: str | None) -> str:
    """Pick 'html', 'markdown', or 'json' from an HTTP Accept header.

    Browsers send ``Accept: text/html,application/xhtml+xml,...`` -> redirect to
    ``/dashboard``. Agents explicitly asking for ``text/markdown`` or
    ``text/plain`` receive ``/llms.txt`` inline. Default (``*/*``,
    ``application/json``, or absent) returns the structured JSON root.
    """
    if not accept_header:
        return "json"
    lowered = accept_header.lower()
    parts = [p.strip() for p in lowered.split(",") if p.strip()]
    best_fmt = "json"
    best_q = -1.0
    for idx, part in enumerate(parts):
        media, *params = [s.strip() for s in part.split(";")]
        q = 1.0
        for param in params:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if q <= 0.0:
            continue
        if media == "application/json":
            fmt = "json"
        elif media == "text/html":
            fmt = "html"
        elif media in ("text/markdown", "text/plain"):
            fmt = "markdown"
        elif media in ("*/*", "application/*", "text/*"):
            fmt = "json"
            q -= 0.01  # explicit media types beat wildcards at equal q
        else:
            continue
        if q > best_q or (q == best_q and idx == 0):
            best_q = q
            best_fmt = fmt
    return best_fmt


def _build_agent_root(doc: dict) -> dict:
    """Enriched JSON root built from the live capabilities document.

    Preserves every key in ``POINTER`` while giving an agentic LLM everything
    it needs in one round-trip: live loaded models, modality route map with
    wire encoding, auth mode, hardware VRAM summary, and discovery links.
    """
    from muse.core import config, memory_probe  # noqa: PLC0415
    from muse.core.capabilities import _format_route_line  # noqa: PLC0415

    server = doc.get("server") or {}
    models = [m for m in (doc.get("models") or []) if isinstance(m, dict)]
    mods = [m for m in (doc.get("modalities") or []) if isinstance(m, dict)]

    loaded_models = [m["id"] for m in models if m.get("loaded") and m.get("id")]
    pinned_models = [m["id"] for m in models if m.get("pinned") and m.get("id")]
    unservable_count = sum(1 for m in models if m.get("unservable_reason"))
    modality_routes: dict[str, list[str]] = {}
    for m in mods:
        if not m.get("models"):
            continue
        tag = m.get("modality")
        if not tag:
            continue
        modality_routes[tag] = [
            _format_route_line(r).replace("`", "")
            for r in (m.get("routes") or [])
        ]

    admin_enabled = bool(config.get("admin.token"))
    gpu_total = memory_probe.gpu_total_gb()
    gpu_free = memory_probe.gpu_free_gb()
    ram_free = memory_probe.cpu_free_gb()
    gpu_headroom = float(config.get("server.gpu_headroom_gb") or 1.0)
    hardware: dict = {"device": "cuda" if gpu_total is not None else "cpu"}
    if gpu_total is not None:
        hardware["vram_total_gb"] = round(gpu_total, 2)
    if gpu_free is not None:
        hardware["vram_free_gb"] = round(gpu_free, 2)
        hardware["vram_usable_gb"] = round(max(0.0, gpu_free - gpu_headroom), 2)
    if ram_free is not None:
        hardware["ram_free_gb"] = round(ram_free, 2)

    logistics = server.get("logistics") if isinstance(server.get("logistics"), dict) else {}
    return {
        **POINTER,
        "llms_full_txt": "/llms-full.txt",
        "health": "/health",
        "dashboard": "/dashboard",
        "version": server.get("version"),
        "node": server.get("node"),
        "auth": {
            "inference": "bearer" if config.get("server.inference_token") else "none",
            "admin": "bearer" if admin_enabled else "disabled",
            "admin_enabled": admin_enabled,
        },
        "hardware": hardware,
        "summary": {
            "modalities_active": len(modality_routes),
            "models_enabled": len(models),
            "models_loaded": loaded_models,
            "models_pinned": pinned_models,
            "in_flight_loads": list(logistics.get("in_flight_loads") or []),
            "unservable_count": unservable_count,
        },
        "modalities": modality_routes,
        "quickstart": (
            "Fetch /llms.txt for live warm-model status & scheduling guide, /llms-full.txt "
            "for full modality guides, or /v1/capabilities?modality=<tag> for examples & limits."
        ),
    }


def install_agent_routes(
    app: FastAPI,
    *,
    capabilities: Callable[[Request], Awaitable[dict]],
) -> None:
    """Mount the discovery entry points; call BEFORE the catch-all proxy."""

    @app.get("/.well-known/muse.json", include_in_schema=False)
    async def well_known():
        return dict(POINTER)

    @app.get("/", include_in_schema=False)
    async def root(request: Request):
        fmt = _preferred_root_format(request.headers.get("accept"))
        if fmt == "html":
            return RedirectResponse(url="/dashboard", status_code=307)
        doc = await capabilities(request)
        if fmt == "markdown":
            from muse.core.capabilities import render_llms_txt

            return PlainTextResponse(
                render_llms_txt(doc), media_type="text/markdown; charset=utf-8",
            )
        return JSONResponse(content=_build_agent_root(doc))

    @app.get("/llms.txt", include_in_schema=False)
    async def llms_txt(request: Request):
        from muse.core.capabilities import render_llms_txt

        doc = await capabilities(request)
        return PlainTextResponse(
            render_llms_txt(doc, full=False),
            media_type="text/markdown; charset=utf-8",
        )

    @app.get("/llms-full.txt", include_in_schema=False)
    async def llms_full_txt(request: Request):
        from muse.core.capabilities import render_llms_txt

        doc = await capabilities(request)
        return PlainTextResponse(
            render_llms_txt(doc, full=True),
            media_type="text/markdown; charset=utf-8",
        )

    gateway_openapi = app.openapi

    def openapi() -> dict:
        if app.openapi_schema is None:
            app.openapi_schema = merge_openapi(gateway_openapi())
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]
