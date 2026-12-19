"""Single-point HTTP admission middleware and fail-closed principal guard (Design S3).

Every HTTP surface (gateway, standalone admin router, dashboard router, auth
router) runs the exact same admission check built by :func:`make_admission_check`:
- In-process ``/v1/batches`` steps marked with ``BATCH_STEP_SCOPE_KEY`` pass
  through (every step was authorized upfront at submission).
- Public liveness and static dashboard login shell routes
  (``GET /health``, ``GET /dashboard``, ``GET /dashboard/{asset}``,
  ``GET /dashboard/themes/{theme}``, ``GET /favicon.ico``) always pass so
  liveness checks and the browser token login form render cleanly even when
  ``auth.anonymous_scope`` is ``none``.
- SSE log streams (``GET /v1/telemetry/logs/{model}`` with ``?follow=true`` or
  ``Accept: text/event-stream``) carrying a short-lived ``?ticket=`` resolve the
  minting :class:`Principal` from :class:`LogTicketStore` and enforce
  ``principal.allows(ep)`` against that principal.
- Every other request is authorized once via :class:`AuthPolicy.authorize` and
  attaches ``scope["state"]["auth_principal"] = decision.principal``.

Route handlers never re-authenticate: they call :func:`require_admitted_principal`
(directly or via ``Depends(require_admitted_principal)``), which fails closed if
admission middleware did not run.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request
from starlette.responses import Response

from muse.cli_impl.queueing import BATCH_STEP_SCOPE_KEY
from muse.core.auth import AuthPolicy, Principal, classify_endpoint, load_policy
from muse.core.errors import error_type_for_status, gateway_error
from muse.core.server import scope_route_path

# Always unauthenticated so liveness checks and the browser dashboard login
# shell load cleanly even when auth.anonymous_scope is `none`.
PUBLIC_SHELL_ENDPOINTS: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/health"),
    ("GET", "/dashboard"),
    ("GET", "/dashboard/{asset}"),
    ("GET", "/dashboard/themes/{theme}"),
    ("GET", "/favicon.ico"),
})


def require_admitted_principal(request: Request) -> Principal:
    """Return the :class:`Principal` attached by admission, failing closed if absent."""
    principal = getattr(getattr(request, "state", None), "auth_principal", None)
    if not isinstance(principal, Principal):
        raise HTTPException(
            status_code=403,
            detail={
                "error": {
                    "code": "insufficient_scope",
                    "message": "Request was not authorized at admission",
                    "type": error_type_for_status(403),
                    "retryable": False,
                }
            },
        )
    return principal


def make_admission_check(
    *,
    tickets: Any = None,
    dashboard_enabled: bool | Callable[[], bool] = True,
    policy_fn: Callable[[], AuthPolicy] | None = None,
) -> Callable[[dict[str, Any]], Response | None]:
    """Build the unified ASGI-scope admission callback."""
    get_policy: Callable[[], AuthPolicy] = policy_fn or load_policy

    def admission(scope: dict[str, Any]) -> Response | None:
        # A /v1/batches step was authorized against the submitting principal at
        # submission. The mark is an ASGI scope key that only the in-process
        # dispatcher sets; no HTTP header can produce it.
        if scope.get(BATCH_STEP_SCOPE_KEY) is True:
            return None

        request = Request(scope)
        # Authorize the path the router will match. `request.url` is rebuilt
        # from request headers and must never decide what a request is.
        route_path = scope_route_path(scope)
        policy = get_policy()
        ep = classify_endpoint(request.method, route_path, routed=True)
        dash_on = (
            bool(dashboard_enabled())
            if callable(dashboard_enabled)
            else bool(dashboard_enabled)
        )

        # Public liveness and static dashboard shell assets always render
        # without a token so the browser login form can prompt for one.
        if (ep.method, ep.path) in PUBLIC_SHELL_ENDPOINTS:
            scope.setdefault("state", {})["auth_principal"] = policy.authenticate(
                request.headers.get("authorization"),
            )
            return None

        # Short-lived SSE log-stream ticket (EventSource cannot set headers).
        # Tickets are bound to their minting Principal, so admission still
        # verifies that the bound principal is live and grants this endpoint.
        follow_q = (request.query_params.get("follow") or "").lower() in {
            "1", "true", "yes",
        }
        accept_sse = "text/event-stream" in (
            request.headers.get("accept") or ""
        ).lower()
        ticket = request.query_params.get("ticket")
        if (
            request.method == "GET"
            and route_path.startswith("/v1/telemetry/logs/")
            and (follow_q or accept_sse)
            and tickets is not None
            and ticket
        ):
            ticket_principal = tickets.resolve(ticket, policy=policy)
            if isinstance(ticket_principal, Principal):
                scope.setdefault("state", {})["auth_principal"] = ticket_principal
                if not dash_on:
                    return gateway_error(404, "not_found", "Unknown gateway operation")
                if ticket_principal.allows(ep):
                    return None
                return gateway_error(
                    403,
                    "insufficient_scope",
                    f"Token {ticket_principal.name!r} does not grant access to "
                    f"{ep.method} {ep.path}",
                )

        decision = policy.authorize(
            ep,
            request.headers.get("authorization"),
        )
        scope.setdefault("state", {})["auth_principal"] = decision.principal

        # When anonymous is explicitly granted discovery, allow scoped tokens
        # to read discovery too (receiving a filtered view). Similarly, when
        # anonymous is explicitly granted an endpoint (other than
        # /v1/auth/whoami), accept unrecognized dummy Bearer headers (e.g.
        # OpenAI SDK placeholders) as the anonymous principal so downstream
        # handlers receive anonymous_scope rather than Principal(kind="invalid").
        is_whoami = ep.method == "GET" and ep.path == "/v1/auth/whoami"
        if policy.anonymous_scope.matches(ep) and (
            ep.group == "discovery"
            or (decision.principal.kind == "invalid" and not is_whoami)
        ):
            if decision.principal.kind == "invalid":
                scope["state"]["auth_principal"] = Principal(
                    id="anonymous",
                    name="anonymous",
                    kind="anonymous",
                    scope=policy.anonymous_scope,
                    account_id="anonymous",
                )
            return None

        # Any authenticated (or non-invalid when anonymous is allowed discovery)
        # caller may self-inspect via GET /v1/auth/whoami.
        if (
            ep.method == "GET"
            and ep.path == "/v1/auth/whoami"
            and decision.principal.kind in ("token", "derived")
        ):
            return None
        if (
            ep.method == "GET"
            and ep.path == "/v1/auth/whoami"
            and decision.principal.kind == "anonymous"
            and not policy.anonymous_scope.is_empty()
        ):
            return None

        # With telemetry switched off its routes are not mounted: answer 404
        # here rather than ask for a token to a surface that does not exist.
        if ep.group == "telemetry" and not dash_on:
            return gateway_error(404, "not_found", "Unknown gateway operation")

        if not decision.allowed:
            return gateway_error(
                decision.status,
                decision.code or "insufficient_scope",
                decision.message or "Forbidden",
            )
        return None

    return admission


class AuthAdmissionMiddleware:
    """Pure ASGI middleware enforcing :func:`make_admission_check` before routing."""

    def __init__(
        self,
        app: Any,
        *,
        tickets: Any = None,
        dashboard_enabled: bool | Callable[[], bool] = True,
        policy_fn: Callable[[], AuthPolicy] | None = None,
    ) -> None:
        self.app = app
        self._admission = make_admission_check(
            tickets=tickets,
            dashboard_enabled=dashboard_enabled,
            policy_fn=policy_fn,
        )

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        rejected = self._admission(scope)
        if rejected is not None:
            await rejected(scope, receive, send)
            return
        await self.app(scope, receive, send)
