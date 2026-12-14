"""Bearer-token verification for the observability dashboard.

Mirrors muse.admin.auth's closed-by-default policy when
``telemetry.require_auth`` is true (the default): with no admin.token
configured (either the MUSE_ADMIN_TOKEN env var or admin.token in
config.yaml), every dashboard/telemetry request is rejected with 503.
Operators on a trusted loopback/dev host may explicitly opt out by setting
``telemetry.require_auth`` / ``MUSE_TELEMETRY_REQUIRE_AUTH`` to ``false``,
which bypasses dashboard/telemetry token checks without disabling `/v1/admin/*`
authentication.
With a token configured, the request must carry it as an
Authorization: Bearer <token> header. HEADER-ONLY: there is no
?access_token= query-param fallback here (that path put the admin
token in URLs, which land in access logs / proxy logs / browser
history, and has been removed). The one exception is the SSE log
stream (`GET /v1/telemetry/logs/{model_id}`), which cannot use this
dependency at all -- `EventSource` clients cannot set custom headers --
so that route authenticates inline with a short-lived ticket (see
muse.observability.log_tickets) OR this same Authorization header for
programmatic (curl-style) clients.

The token is never echoed in error messages or logs.
"""
from __future__ import annotations

from typing import Any

from fastapi import Header, Request

from muse.admin.auth import _err, is_trusted_lan_request


def check_dashboard_token(bearer: str | None, request: Any = None) -> None:
    """Authorize a dashboard/telemetry request via ``muse.core.auth``.

    Delegates directly to the unified set-algebra policy:
      - telemetry.require_auth is false     -> anonymous includes ``telemetry``
      - direct peer in admin.trusted_cidrs  -> trusted principal (``*`` by default)
      - token covering ``telemetry``        -> allowed (no admin ``*`` needed!)
      - no token covering ``telemetry``     -> 503 ``dashboard_closed``
      - missing Bearer header               -> 401 ``missing_token``
      - invalid / under-scoped token        -> 403 ``invalid_token`` / ``insufficient_scope``
    """
    from muse.core.auth import Endpoint, classify_endpoint, load_policy

    method = getattr(request, "method", "GET") if request is not None else "GET"
    url = getattr(request, "url", None)
    path = getattr(url, "path", "/v1/telemetry/report") if url is not None else "/v1/telemetry/report"
    ep = classify_endpoint(method, path)
    if ep.group != "telemetry":
        ep = Endpoint(ep.method, ep.path, group="telemetry")
    decision = load_policy().authorize(
        ep,
        bearer,
        trusted_lan=is_trusted_lan_request(request),
    )
    if not decision.allowed:
        raise _err(
            decision.status,
            decision.code or "insufficient_scope",
            decision.message or "Forbidden",
        )
    if request is not None:
        state = getattr(request, "state", None)
        if state is not None:
            state.auth_principal = decision.principal


def require_dashboard_auth(
    request: Request = None,
    authorization: str | None = Header(default=None),
) -> None:
    """FastAPI dependency wrapping check_dashboard_token for route use."""
    check_dashboard_token(authorization, request=request)
