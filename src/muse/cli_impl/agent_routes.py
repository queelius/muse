"""Discovery entry points on the gateway: `/`, `/.well-known/muse.json`,
`/llms.txt`, `/llms-full.txt`, and a merged `/openapi.json`.

Most inference routes live behind the gateway's catch-all proxy. Merge
their schemas with the gateway's discovery, light, admin and telemetry
operations so clients can see the actual methods, fields and examples.
"""
from __future__ import annotations

import copy
import logging
from typing import Annotated, Awaitable, Callable

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse

from muse.admin.auth import is_trusted_lan_request
from muse.core import config
from muse.core.capabilities import (
    LINKS, UnknownFilter, _format_route_line, render_llms_txt, route_requirement,
)
from muse.core.discovery import (
    discover_modalities,
    light_hooks,
    modality_dirs,
    modality_discovery,
)
from muse.core.errors import error_response
from muse.core.light import RegistryLightCatalog
from muse.core.registry import ModalityRegistry

logger = logging.getLogger(__name__)

POINTER = {
    "object": "muse.server",
    **LINKS,
    "llms_full_txt": "/llms-full.txt",
    "health": "/health",
    "submit": "/v1/submit",
    "auth_whoami": "/v1/auth/whoami",
    "auth_derive": "/v1/auth/derive",
}

_DIAGNOSTICS = {
    "dashboard": "/dashboard",
    "status": "/status",
    "snapshot": "/snapshot.sqlite",
    "telemetry_report": "/v1/telemetry/report",
    "telemetry_traces": "/v1/telemetry/traces",
    "telemetry_series": "/v1/telemetry/series",
    "telemetry_profiles": "/v1/telemetry/profiles",
    "telemetry_logs": "/v1/telemetry/logs/{model}",
}

GATEWAY_PATHS = {
    "/.well-known/muse.json", "/v1/admin", "/v1/telemetry", "/v1/auth",
    *(path for path in POINTER.values() if path.startswith("/")),
    *(path for path in _DIAGNOSTICS.values() if "{" not in path),
}

_METHODS = ("get", "post", "put", "delete", "patch")

_Modality = Annotated[str | None, Query(description="Modality tag, e.g. audio/speech")]
_Model = Annotated[str | None, Query(description="Enabled catalog model ID")]
_Search = Annotated[str | None, Query(description="Case-insensitive keyword search across modalities, routes, and models")]
_Loaded = Annotated[bool | None, Query(description="Filter models by live residency (true = warm now)")]
_Full = Annotated[bool, Query(description="Expand full routes, examples, and models")]
_FILTER_ERRORS = {
    404: {
        "description": "Unknown modality, unknown model or incompatible filters.",
        "content": {"application/json": {"example": {"error": {
            "type": "invalid_request_error", "code": "not_found",
            "message": "unknown model 'missing'",
        }}}},
    },
}


class _MarkdownResponse(PlainTextResponse):
    media_type = "text/markdown"


def gateway_links(request: Request) -> dict[str, str]:
    """Relative links to the endpoints mounted on this gateway."""
    prefix = request.scope.get("root_path", "").rstrip("/")
    links = {k: prefix + v for k, v in POINTER.items() if k != "object"}
    if request.app.state.dashboard_enabled:
        links.update({k: prefix + v for k, v in _DIAGNOSTICS.items()})
    return links


def gateway_auth(request: Request) -> dict:
    """Effective access modes for this caller via ``muse.core.auth``.

    Never publishes credentials, hashes, or CIDRs.
    """
    from muse.core.auth import classify_endpoint, load_policy

    policy = load_policy()
    trusted = is_trusted_lan_request(request)
    principal = getattr(getattr(request, "state", None), "auth_principal", None)
    if principal is None:
        principal = policy.authenticate(
            request.headers.get("authorization"),
            trusted_lan=trusted,
        )

    def _mode(ep) -> str:
        if trusted and policy.trusted_scope.matches(ep):
            return "none"
        if policy.anonymous_scope.matches(ep):
            return "none"
        if policy.any_token_allows(ep):
            return "bearer"
        return "disabled"

    inf_ep = classify_endpoint("POST", "/v1/audio/speech", modality="audio/speech")
    adm_ep = classify_endpoint("GET", "/v1/admin/jobs")
    tel_ep = classify_endpoint("GET", "/v1/telemetry/report")

    admin_mode = _mode(adm_ep)
    telemetry_mode = _mode(tel_ep) if request.app.state.dashboard_enabled else "disabled"
    out = {
        "inference": _mode(inf_ep),
        "admin": admin_mode,
        "admin_enabled": admin_mode != "disabled",
        "telemetry": telemetry_mode,
    }
    if principal.kind in ("token", "derived"):
        out["principal"] = principal.name
        out["scope"] = principal.scope.raw
    return out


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


def _gateway_model(schema: dict) -> None:
    """Tighten a worker's optional model field for a gateway-routed request."""
    for key in ("anyOf", "default"):
        schema.pop(key, None)
    schema.update(type="string", minLength=1)


def _describe_requests(sub: dict, declaration: dict) -> None:
    """Apply gateway requirements and split examples across HTTP parameters and bodies."""
    schemas = sub.get("components", {}).get("schemas", {})
    optional_refs: set[str] = set()
    required_bodies: list[dict] = []
    for route in declaration.get("routes", []):
        op = sub["paths"].get(route["path"], {}).get(route["method"].lower())
        if not op:
            continue
        if not route.get("light"):
            op.setdefault("security", [{"MuseInference": []}, {}])
        op["description"] = "\n\n".join(filter(None, (
            declaration["summary"], route_requirement(route),
        )))
        example = dict(route["example"])
        for param in op.get("parameters", ()):
            name = param["name"]
            if name in example:
                param.setdefault("example", example.pop(name))
            if name == "model" and not route["model_optional"]:
                param["required"] = True
                _gateway_model(param["schema"])
        for media in op.get("requestBody", {}).get("content", {}).values():
            media.setdefault("example", example)
            if route["model_optional"]:
                ref = media.get("schema", {}).get("$ref")
                if ref:
                    optional_refs.add(ref)
            else:
                required_bodies.append(media)

    for media in required_bodies:
        schema = media.get("schema", {})
        ref = schema.get("$ref")
        if ref:
            schema = schemas.get(ref.rsplit("/", 1)[-1], {})
        if "model" not in schema.get("properties", {}):
            continue
        if ref in optional_refs:
            # /completion and /v1/completions share a worker body, but only
            # the former can rely on gateway default-model selection.
            schema = media["schema"] = copy.deepcopy(schema)
        required = schema.setdefault("required", [])
        if "model" not in required:
            required.append("model")
        _gateway_model(schema["properties"]["model"])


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


def _describe_access(schema: dict) -> None:
    """Keep the cached schema independent of the caller's access and credentials."""
    schemes = schema.setdefault("components", {}).setdefault("securitySchemes", {})
    schemes["MuseInference"] = {
        "type": "http", "scheme": "bearer",
        "description": "Inference token for proxied requests when GET / reports auth.inference=bearer.",
    }
    schemes["MuseAdmin"] = {
        "type": "http", "scheme": "bearer",
        "description": "Admin token when GET / reports auth.admin=bearer or auth.telemetry=bearer.",
    }
    for path, item in schema.get("paths", {}).items():
        if path not in {"/status", "/snapshot.sqlite"} and not path.startswith(("/v1/admin/", "/v1/telemetry/")):
            continue
        for method in _METHODS:
            op = item.get(method)
            if not op:
                continue
            # Trusted peers may need no token. OpenAPI clients send Authorization
            # via a security scheme and ignore ordinary parameters with that name.
            op["security"] = [{"MuseAdmin": []}, {}]
            if "parameters" in op:
                op["parameters"] = [
                    p for p in op["parameters"]
                    if not (p.get("in") == "header" and p.get("name", "").lower() == "authorization")
                ]


def merge_openapi(base: dict) -> dict:
    """`base` (the gateway's own schema) plus every modality's operations.

    The gateway wins on a (path, method) clash. A component schema whose
    name is already taken by a different shape is renamed with the modality
    prefix (and that modality's refs rewritten); identical shapes are shared.
    """
    merged = copy.deepcopy(base)
    _describe_access(merged)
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
        _describe_requests(sub, discovery.get(tag, {}))
        sub_schemas = sub.get("components", {}).get("schemas", {})
        renames: dict[str, str] = {}
        for name, schema in sub_schemas.items():
            if name in schemas and schemas[name] != schema:
                new = f"{_slug(tag)}{name}"
                renames[name] = new
        _rewrite_refs(sub, renames)
        for name, schema in sub_schemas.items():
            schemas.setdefault(renames.get(name, name), schema)

        for path, item in sub.get("paths", {}).items():
            for method in _METHODS:
                op = item.get(method)
                if op is None:
                    continue
                target = paths.setdefault(path, {})
                if method in target:
                    continue
                op = copy.deepcopy(op)
                op["tags"] = [tag]
                target[method] = op
    return merged


def _preferred_root_format(accept_header: str | None) -> str:
    """Select the root representation from an HTTP Accept header.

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
    best = (-1.0, False)
    for part in parts:
        media, *params = [s.strip() for s in part.split(";")]
        q = 1.0
        for param in params:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if not 0.0 < q <= 1.0:
            continue
        if media == "application/json":
            fmt = "json"
        elif media == "text/html":
            fmt = "html"
        elif media == "text/markdown":
            fmt = "markdown"
        elif media in ("text/plain", "text/*"):
            fmt = "plain"
        elif media in ("*/*", "application/*"):
            fmt = "json"
        else:
            continue
        score = (q, "*" not in media)
        if score > best:
            best = score
            best_fmt = fmt
    return best_fmt


def _build_agent_root(doc: dict) -> dict:
    """Enriched JSON root built from the live capabilities document.

    Preserves every key in ``POINTER`` while giving an agentic LLM everything
    it needs in one round-trip: live loaded models, modality route map with
    wire encoding, auth mode, hardware VRAM summary, and discovery links.
    """
    server = doc.get("server") or {}
    models = [m for m in (doc.get("models") or []) if isinstance(m, dict)]
    mods = [m for m in (doc.get("modalities") or []) if isinstance(m, dict)]

    loaded_models = [m["id"] for m in models if m.get("loaded") and m.get("id")]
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

    logistics = server["logistics"]
    links = server["links"]
    hardware = {
        k: v for k, v in logistics.items()
        if k in ("device", "gpus") or k.startswith(("ram_", "vram_"))
    }
    return {
        "object": POINTER["object"],
        **links,
        "version": server.get("version"),
        "node": server.get("node"),
        "auth": server["auth"],
        "hardware": hardware,
        "summary": {
            "modalities_active": len(modality_routes),
            "models_enabled": len(models),
            "models_loaded": loaded_models,
            "in_flight_loads": list(logistics.get("in_flight_loads") or []),
            "eviction_policy": logistics["eviction_policy"],
            "unservable_count": unservable_count,
        },
        "modalities": modality_routes,
        "quickstart": (
            f"Read {links['llms_txt']} to browse modalities. "
            f"Query {links['llms_txt']}?modality=<tag>, {links['llms_txt']}?q=<keyword>, "
            f"or {links['llms_txt']}?loaded=true for full examples, or "
            f"{links['capabilities']}?model=<id> for JSON options and limits."
        ),
    }


def install_agent_routes(
    app: FastAPI,
    *,
    capabilities: Callable[..., Awaitable[dict]],
) -> None:
    """Mount the discovery entry points; call BEFORE the catch-all proxy."""

    @app.get("/.well-known/muse.json", tags=["Discovery"], summary="Find Muse endpoints")
    async def well_known(request: Request) -> dict:
        """Return stable discovery links and caller auth modes without reading the model catalog."""
        return {
            "object": POINTER["object"],
            **gateway_links(request),
            "auth": gateway_auth(request),
        }

    @app.get("/", tags=["Discovery"], summary="Inspect this gateway", responses={
        200: {"content": {
            "text/markdown": {"schema": {"type": "string"}},
            "text/plain": {"schema": {"type": "string"}},
        }},
        307: {"description": "Redirect an HTML client to the enabled dashboard."},
    })
    async def root(request: Request):
        """Get a live JSON summary. Request text/markdown or text/plain for the short guide."""
        fmt = _preferred_root_format(request.headers.get("accept"))
        headers = {"Vary": "Accept", "Cache-Control": "no-store"}
        if fmt == "html" and app.state.dashboard_enabled:
            return RedirectResponse(gateway_links(request)["dashboard"], headers=headers)
        doc = await capabilities(request, include_options=False)
        if fmt in ("markdown", "plain"):
            return PlainTextResponse(
                render_llms_txt(doc), media_type=f"text/{fmt}", headers=headers,
            )
        return JSONResponse(content=_build_agent_root(doc), headers=headers)

    @app.get("/v1/capabilities", name="capabilities", tags=["Discovery"], responses=_FILTER_ERRORS,
             summary="Inspect routes, enabled models and live capacity")
    async def capabilities_json(
        request: Request,
        modality: _Modality = None,
        model: _Model = None,
        q: _Search = None,
        loaded: _Loaded = None,
    ):
        """Filter by modality, model, search keyword (`q`), or live residency (`loaded`).

        The unfiltered index samples large option lists. Discovery never loads a model.
        """
        try:
            doc = await capabilities(
                request, modality=modality, model=model, q=q, loaded=loaded,
            )
        except UnknownFilter as exc:
            return error_response(404, "not_found", str(exc))
        return JSONResponse(content=doc, headers={"Cache-Control": "no-store"})

    async def guide(
        request: Request,
        modality: str | None,
        model: str | None,
        q: str | None,
        loaded: bool | None,
        *,
        full: bool,
    ):
        try:
            doc = await capabilities(
                request,
                modality=modality,
                model=model,
                q=q,
                loaded=loaded,
                include_options=False,
            )
        except UnknownFilter as exc:
            return error_response(404, "not_found", str(exc))
        return _MarkdownResponse(
            render_llms_txt(
                doc, full=full, modality=modality, model=model, q=q, loaded=loaded,
            ),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/llms.txt", tags=["Discovery"], responses=_FILTER_ERRORS,
             response_class=_MarkdownResponse, summary="Read the queryable Markdown agent guide")
    async def llms_txt(
        request: Request,
        modality: _Modality = None,
        model: _Model = None,
        q: _Search = None,
        loaded: _Loaded = None,
        full: _Full = False,
    ):
        """List live capacity, access rules and modalities. Narrow queries expand full examples inline."""
        return await guide(request, modality, model, q, loaded, full=full)

    @app.get("/llms-full.txt", tags=["Discovery"], responses=_FILTER_ERRORS,
             response_class=_MarkdownResponse, summary="Read the full Markdown guide")
    async def llms_full_txt(
        request: Request,
        modality: _Modality = None,
        model: _Model = None,
        q: _Search = None,
        loaded: _Loaded = None,
    ):
        """Alias for /llms.txt?full=true (llmstxt.org convention)."""
        return await guide(request, modality, model, q, loaded, full=True)

    gateway_openapi = app.openapi
    # The modality scan roots the cached schema was built from: a package
    # pull or removal changes them, and the next request rebuilds it.
    schema_dirs: list[tuple] = [()]

    def openapi() -> dict:
        dirs = tuple(modality_dirs())
        if app.openapi_schema is None or schema_dirs[0] != dirs:
            app.openapi_schema = merge_openapi(gateway_openapi())
            schema_dirs[0] = dirs
        return app.openapi_schema

    app.openapi = openapi  # type: ignore[method-assign]
