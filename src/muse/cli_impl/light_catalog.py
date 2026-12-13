"""The gateway's light catalog (muse.core.light).

Light routes mounted on the gateway resolve their model here, from
catalog.json and the model's manifest, without the director, a worker or a
cold load. The model errors match the proxy's for the same request:
400 ``model_required`` / ``invalid_model``, 503 ``catalog_unavailable``,
404 ``model_not_found``, 409 ``model_disabled``. A request a light route
cannot answer from disk (a preset-voice listing) is forwarded through the
director like any proxied request.
"""
from __future__ import annotations

from typing import Any

from fastapi import Request, Response

from muse.core import catalog as _catalog
from muse.core.catalog import CatalogError
from muse.core.catalog_store import read_catalog_snapshot
from muse.core.light import LightModel, LightRequestError
from muse.core.server import app_route_path


class GatewayLightCatalog:
    def __init__(self, state: Any, timeout: float, cancellable_paths: frozenset[str]):
        self._state = state
        self._timeout = timeout
        self._cancellable = cancellable_paths

    def resolve(self, modality: str, model_id: str | None) -> LightModel:
        from muse.cli_impl import gateway as gw

        if model_id is None:
            raise LightRequestError(
                400, "model_required",
                "request is missing a `model` field (required for gateway routing)")
        if not gw._valid_model_id(model_id):
            raise LightRequestError(
                400, "invalid_model",
                "`model` must be a non-empty string of at most "
                f"{gw._MAX_MODEL_ID_CHARS} characters without control characters")
        try:
            entry = read_catalog_snapshot().get(model_id)
        except CatalogError as exc:
            raise LightRequestError(
                503, "catalog_unavailable",
                f"model catalog is temporarily unavailable: {exc}") from exc
        if not isinstance(entry, dict):
            raise LightRequestError(
                404, "model_not_found", f"model {model_id!r} is not in the catalog")
        if not bool(entry.get("enabled", True)):
            raise LightRequestError(
                409, "model_disabled",
                f"model {model_id!r} is disabled; enable it before requesting it")
        try:
            manifest = _catalog.get_manifest(model_id)
        except (KeyError, CatalogError):
            raise LightRequestError(
                404, "model_not_found", f"model {model_id!r} is not in the catalog") from None
        if not isinstance(manifest, dict) or manifest.get("modality") != modality:
            raise LightRequestError(
                404, "model_not_found",
                f"Model {model_id!r} is not available for modality {modality!r}")
        caps = manifest.get("capabilities")
        return LightModel(model_id=model_id, capabilities=caps if isinstance(caps, dict) else {})

    def list_models(self, modality: str) -> list[LightModel]:
        try:
            snapshot = read_catalog_snapshot()
        except CatalogError as exc:
            raise LightRequestError(
                503, "catalog_unavailable",
                f"model catalog is temporarily unavailable: {exc}") from exc
        out: list[LightModel] = []
        for mid, entry in snapshot.items():
            if not isinstance(entry, dict) or not bool(entry.get("enabled", True)):
                continue
            try:
                manifest = _catalog.get_manifest(mid)
            except (KeyError, CatalogError):
                continue
            if not isinstance(manifest, dict) or manifest.get("modality") != modality:
                continue
            caps = manifest.get("capabilities")
            out.append(LightModel(
                model_id=mid,
                capabilities=caps if isinstance(caps, dict) else {},
            ))
        return out

    async def forward(self, request: Request, model_id: str) -> Response:
        from muse.cli_impl import gateway as gw

        # Worker routers are always mounted at their own root.
        path = app_route_path(request)
        return await gw._route_via_director(
            request, path.lstrip("/"), model_id, self._state,
            self._timeout, cancellable_paths=self._cancellable,
        )
