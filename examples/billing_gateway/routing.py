"""Tenant routes taken from the configured Muse server's capabilities document."""

from __future__ import annotations

import asyncio
import json
import string
import time
from dataclasses import dataclass

import httpx
from starlette.requests import Request

_SAFE = frozenset(string.ascii_letters + string.digits + "-._~")
_DISCOVERY = frozenset(("/v1/models", "/v1/capabilities"))


def canonical_path(raw: bytes) -> str | None:
    """Only forward canonical, unreserved ASCII path segments."""
    try:
        path = raw.decode("ascii")
    except UnicodeDecodeError:
        return None
    parts = path.split("/")
    if parts[:2] != ["", "v1"] or len(parts) < 3 or parts[2] in ("admin", "telemetry"):
        return None
    if any(not part or part in (".", "..") or not _SAFE.issuperset(part) for part in parts[2:]):
        return None
    return path


@dataclass(frozen=True)
class Route:
    method: str
    parts: tuple[str, ...]
    modality: str
    content_type: str | None

    def matches(self, method: str, parts: tuple[str, ...]) -> bool:
        return (
            method == self.method
            and len(parts) == len(self.parts)
            and all(
                template == literal or (template.startswith("{") and template.endswith("}"))
                for template, literal in zip(self.parts, parts)
            )
        )


class ScopeError(ValueError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class RouteCatalog:
    def __init__(self, document: dict):
        self.models = {m["id"]: m["modality"] for m in document["models"]}
        self.modalities = {m["modality"] for m in document["modalities"]}
        # Keep only fields safe to disclose to tenant clients. Operator notes,
        # saved voices, configuration, and worker logistics never enter this view.
        self.public_models = [
            {k: m[k] for k in ("id", "modality", "loaded", "license") if k in m}
            for m in document["models"]
        ]
        self.routes = [
            Route(
                r["method"],
                tuple(r["path"].split("/")),
                m["modality"],
                r.get("request_content_type"),
            )
            for m in document["modalities"]
            for r in m["routes"]
            if r["path"].startswith("/v1/")
        ]

    def tenant_document(
        self, path: str, scope: list[str] | None, modality: str | None, model: str | None
    ) -> dict:
        visible = self.modalities if scope is None else self.modalities.intersection(scope)
        if modality is not None:
            visible = visible.intersection([modality])
        if model is not None:
            visible = visible.intersection([self.models.get(model)])
        if not visible and (model is not None or modality is not None):
            raise ScopeError(404, "not_found", "Unknown model or modality")
        models = [
            m
            for m in self.public_models
            if m["modality"] in visible and (model is None or m["id"] == model)
        ]
        if path == "/v1/models":
            return {"object": "list", "data": [{**m, "object": "model"} for m in models]}
        modalities = []
        for tag in sorted(visible):
            routes = [
                {
                    "method": r.method,
                    "path": "/".join(r.parts),
                    "request_content_type": r.content_type,
                }
                for r in self.routes
                if r.modality == tag
            ]
            modalities.append(
                {
                    "modality": tag,
                    "routes": routes,
                    "models": [m["id"] for m in models if m["modality"] == tag],
                }
            )
        return {"object": "muse.capabilities", "modalities": modalities, "models": models}

    def match(self, method: str, path: str) -> Route | None:
        parts = tuple(path.split("/"))
        matches = [r for r in self.routes if r.matches(method, parts)]
        return matches[0] if len(matches) == 1 else None

    async def check_selectors(self, route: Route, request: Request, body: bytes) -> None:
        """Match supplied models before Muse can cold-load one for a scoped request."""
        models = request.query_params.getlist("model")
        if body:
            media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
            if media_type != route.content_type:
                raise ScopeError(
                    415, "unsupported_media_type", "Body type is not declared for this route"
                )
            if media_type == "application/json":
                try:
                    payload = json.loads(body)
                except (ValueError, RecursionError):
                    raise ScopeError(400, "invalid_json", "Invalid JSON body") from None
                if not isinstance(payload, dict):
                    raise ScopeError(400, "invalid_json", "Expected a JSON object")
                if payload.get("model") is not None:
                    models.append(payload["model"])
            elif media_type == "multipart/form-data":
                async with request.form() as form:
                    models.extend(form.getlist("model"))
            else:
                raise ScopeError(415, "unsupported_media_type", "Unknown model selector encoding")
        if any(not isinstance(m, str) or self.models.get(m) != route.modality for m in models):
            raise ScopeError(
                403, "modality_not_allowed", "Model is outside this route's modality scope"
            )


class RouteDiscovery:
    def __init__(self, client: httpx.AsyncClient, url: httpx.URL, headers: dict[str, str]):
        self.client = client
        self.url = url
        self.headers = headers
        self._lock = asyncio.Lock()
        self._catalog: RouteCatalog | None = None
        self._expires = 0.0

    async def catalog(self) -> RouteCatalog:
        async with self._lock:
            if self._catalog is None or self._expires <= time.monotonic():
                headers = {**self.headers, "accept-encoding": "identity"}
                async with self.client.stream(
                    "GET", self.url, headers=headers, follow_redirects=False
                ) as response:
                    response.raise_for_status()
                    # This is an internal, trusted document, bounded independently of tenant traffic.
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > 8 * 1024 * 1024:
                            raise ValueError("route catalog exceeds 8 MiB")
                        body.extend(chunk)
                self._catalog = RouteCatalog(json.loads(body))
                self._expires = time.monotonic() + 30
            return self._catalog


def is_discovery(method: str, path: str) -> bool:
    return method == "GET" and path in _DISCOVERY
