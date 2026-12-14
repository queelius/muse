"""FastAPI routes for ``/v1/auth/*``: introspection, attenuation, and revocation.

Provides four endpoints over :mod:`muse.core.auth`:

- ``GET /v1/auth/whoami`` — inspect caller identity and evaluated endpoint permissions
- ``POST /v1/auth/derive`` — mint an attenuated child token (``parent & requested``)
- ``GET /v1/auth/tokens`` — list active token metadata (never secrets or hashes)
- ``DELETE /v1/auth/tokens/{token_id}`` — revoke a derived token and all descendants

Raw secrets are never stored and never returned except once in the ``201 Created``
body of ``POST /v1/auth/derive``.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from muse.admin.auth import is_trusted_lan_request
from muse.core.auth import (
    MAX_REQUEST_SCOPE_CHARS,
    AuthPolicy,
    Endpoint,
    Principal,
    ScopeSyntaxError,
    TokenSpec,
    endpoint_universe,
    load_policy,
    parse_scope,
)
from muse.core.errors import error_response


class DeriveTokenRequest(BaseModel):
    """Request body for ``POST /v1/auth/derive``."""

    scope: str | list[str]
    name: str | None = None
    ttl_seconds: float = Field(
        default=3600.0,
        gt=0.0,
        le=86400.0,
        allow_inf_nan=False,
    )


def _caller_principal(request: Request, policy: AuthPolicy) -> Principal:
    """Resolve the caller's :class:`Principal`, reusing gateway admission state when set."""
    existing = getattr(request.state, "auth_principal", None)
    if isinstance(existing, Principal):
        return existing
    return policy.authenticate(
        request.headers.get("authorization"),
        trusted_lan=is_trusted_lan_request(request),
    )


def _endpoint_dict(ep: Endpoint, *, partial: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "method": ep.method,
        "path": ep.path,
        "group": ep.group,
        "modality": ep.modality,
    }
    if partial:
        # The scope names only some paths of this templated route.
        out["partial"] = True
    return out


def _principal_dict(principal: Principal) -> dict[str, Any]:
    return {
        "id": principal.id,
        "name": principal.name,
        "kind": principal.kind,
        "scope": principal.scope.raw,
        "parent_id": principal.parent_id,
        "expires_at": principal.expires_at,
    }


def _token_metadata_dict(spec: TokenSpec) -> dict[str, Any]:
    return {
        "token_id": spec.token_id,
        "name": spec.name,
        "scope": spec.scope.raw,
        "source": spec.source,
        "parent_id": spec.parent_id,
        "created_at": spec.created_at,
        "expires_at": spec.expires_at,
    }


def _require_authenticated(principal: Principal) -> JSONResponse | None:
    """Reject invalid or anonymous callers for mutation/listing endpoints."""
    if principal.kind == "invalid":
        return error_response(403, "invalid_token", "Invalid bearer token")
    if principal.kind == "anonymous":
        return error_response(
            401, "missing_token", "Authorization: Bearer <token> required"
        )
    return None


def build_auth_router(
    *,
    policy_fn: Callable[[], AuthPolicy] | None = None,
) -> APIRouter:
    """Build the ``/v1/auth`` FastAPI router."""
    get_policy: Callable[[], AuthPolicy] = policy_fn or load_policy
    router = APIRouter(prefix="/v1/auth", tags=["auth"])

    @router.get("/whoami")
    async def auth_whoami(request: Request) -> JSONResponse:
        policy = get_policy()
        principal = _caller_principal(request, policy)
        if principal.kind == "invalid":
            return error_response(403, "invalid_token", "Invalid bearer token")

        universe = endpoint_universe()
        reachable = principal.scope.evaluate(universe)
        partial = principal.scope.partial(universe)
        matched = [ep for ep in universe if ep in reachable]
        modalities = sorted({ep.modality for ep in matched if ep.modality is not None})
        groups = sorted({ep.group for ep in matched})

        return JSONResponse(
            status_code=200,
            content={
                "object": "auth.whoami",
                "principal": _principal_dict(principal),
                "universal": principal.is_universal(universe),
                "modalities": modalities,
                "groups": groups,
                "endpoints": [
                    _endpoint_dict(ep, partial=ep in partial) for ep in matched
                ],
            },
        )

    @router.post("/derive", status_code=201)
    async def auth_derive(
        request: Request,
        body: DeriveTokenRequest,
    ) -> JSONResponse:
        policy = get_policy()
        principal = _caller_principal(request, policy)
        rejected = _require_authenticated(principal)
        if rejected is not None:
            return rejected

        scope_chars = (
            len(body.scope) if isinstance(body.scope, str)
            else sum(len(item) + 1 for item in body.scope)
        )
        if scope_chars > MAX_REQUEST_SCOPE_CHARS:
            return error_response(
                400, "invalid_scope",
                f"scope is longer than {MAX_REQUEST_SCOPE_CHARS} characters",
            )
        try:
            requested_scope = parse_scope(body.scope, named_sets=policy.named_sets)
        except ScopeSyntaxError as exc:
            return error_response(400, "invalid_scope", str(exc))

        universe = endpoint_universe()
        try:
            raw_token, spec = policy.derived_store.derive(
                principal,
                requested_scope,
                name=body.name,
                ttl_seconds=body.ttl_seconds,
                universe=universe,
            )
        except ValueError as exc:
            return error_response(400, "empty_scope", str(exc))

        endpoints_count = len(spec.scope.evaluate(universe))
        return JSONResponse(
            status_code=201,
            content={
                "object": "auth.token.derived",
                "token": raw_token,
                "token_id": spec.token_id,
                "name": spec.name,
                "scope": spec.scope.raw,
                "parent_id": spec.parent_id,
                "expires_at": spec.expires_at,
                "endpoints_count": endpoints_count,
            },
        )

    @router.get("/tokens")
    async def auth_list_tokens(request: Request) -> JSONResponse:
        policy = get_policy()
        principal = _caller_principal(request, policy)
        rejected = _require_authenticated(principal)
        if rejected is not None:
            return rejected

        universe = endpoint_universe()
        specs: list[TokenSpec] = []
        seen_ids: set[str] = set()

        def _append_unique(items: list[TokenSpec] | tuple[TokenSpec, ...]) -> None:
            for item in items:
                if item.token_id not in seen_ids:
                    seen_ids.add(item.token_id)
                    specs.append(item)

        if principal.is_universal(universe):
            active_static = [s for s in policy.tokens if not s.is_expired()]
            _append_unique(active_static)
            _append_unique(policy.derived_store.list_active(include_all=True))
        else:
            own_static = [
                s
                for s in policy.tokens
                if s.token_id == principal.id and not s.is_expired()
            ]
            _append_unique(own_static)
            _append_unique(policy.derived_store.list_active(owner_id=principal.id))

        return JSONResponse(
            status_code=200,
            content={
                "object": "list",
                "data": [_token_metadata_dict(spec) for spec in specs],
            },
        )

    @router.delete("/tokens/{token_id}")
    async def auth_revoke_token(
        token_id: str,
        request: Request,
    ) -> JSONResponse:
        policy = get_policy()
        principal = _caller_principal(request, policy)
        rejected = _require_authenticated(principal)
        if rejected is not None:
            return rejected

        if any(spec.token_id == token_id for spec in policy.tokens):
            return error_response(
                400,
                "static_token",
                f"Static token {token_id!r} cannot be revoked via HTTP; edit tokens.yaml or environment configuration",
            )

        active_all = policy.derived_store.list_active(include_all=True)
        if not any(spec.token_id == token_id for spec in active_all):
            return error_response(
                404,
                "token_not_found",
                f"Derived token {token_id!r} not found",
            )

        universe = endpoint_universe()
        if not principal.is_universal(universe):
            owned_ids = {
                spec.token_id
                for spec in policy.derived_store.list_active(owner_id=principal.id)
            }
            if token_id not in owned_ids:
                return error_response(
                    403,
                    "insufficient_scope",
                    f"Principal {principal.name!r} is not authorized to revoke token {token_id!r}",
                )

        revoked_ids = policy.derived_store.revoke(token_id)
        if not revoked_ids:
            return error_response(
                404,
                "token_not_found",
                f"Derived token {token_id!r} not found",
            )

        return JSONResponse(
            status_code=200,
            content={
                "object": "auth.token.revoked",
                "token_id": token_id,
                "revoked_ids": revoked_ids,
                "revoked": True,
            },
        )

    return router
