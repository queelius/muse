"""FastAPI-free bearer-token helpers and LAN CIDR trust check.

HTTP authorization runs once at admission (`muse.core.auth_middleware`).
`check_bearer` stays here as a fastapi-free primitive shared with the MCP
HTTP transport (`museq[mcp]` light install has no fastapi).

The token is never echoed in error messages or logs.
"""
from __future__ import annotations

import ipaddress
import logging
import secrets
from typing import Any

from muse.core import config

logger = logging.getLogger(__name__)

ADMIN_TOKEN_ENV = "MUSE_ADMIN_TOKEN"

# Headers set by reverse proxies / tunnels (Cloudflare, nginx, Caddy, etc.).
# Any request carrying one of these is NOT a direct LAN connection and must
# never inherit CIDR-based LAN trust.
_PROXY_HEADERS: tuple[str, ...] = (
    "x-forwarded-for",
    "forwarded",
    "cf-connecting-ip",
    "x-real-ip",
)


def is_trusted_lan_request(request: Any) -> bool:
    """Return True iff ``request`` arrives directly from a CIDR in ``admin.trusted_cidrs``.

    Refuses trust whenever proxy-forwarding headers are present so a reverse
    proxy or tunnel running on loopback/LAN cannot accidentally expose admin
    or telemetry endpoints to internet clients without a Bearer token.
    """
    raw_cidrs = (config.get("admin.trusted_cidrs") or "").strip()
    if not raw_cidrs or request is None:
        return False

    headers = getattr(request, "headers", None)
    if headers is not None:
        for hdr in _PROXY_HEADERS:
            if headers.get(hdr):
                return False

    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if not host:
        return False

    try:
        ip = ipaddress.ip_address(str(host).strip())
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    for part in raw_cidrs.split(","):
        cidr = part.strip()
        if not cidr:
            continue
        try:
            net = ipaddress.ip_network(cidr, strict=False)
        except ValueError:
            logger.warning("ignoring invalid admin.trusted_cidrs entry: %r", cidr)
            continue
        if ip.version == net.version and ip in net:
            return True
    return False


class BearerAuthError(Exception):
    """A failed bearer check: an HTTP status, an error code and a message.

    The message is always a static string; it never contains a token.
    """

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message


def bearer_credential(authorization: str | None) -> str | None:
    """The credential of an `Authorization: Bearer <credential>` header.

    The scheme is case-insensitive; the credential is returned exactly as
    sent (not stripped). None when the header is missing or not Bearer.
    """
    if not authorization:
        return None
    scheme, sep, credential = authorization.partition(" ")
    if not sep or scheme.lower() != "bearer":
        return None
    return credential


def check_bearer(
    authorization: str | None,
    *,
    expected: str | None,
    closed_code: str,
    closed_message: str,
    invalid_message: str,
) -> None:
    """Raise `BearerAuthError` unless `authorization` carries `expected`.

    - `expected` unset / whitespace-only -> 503 `closed_code`
    - header missing or not Bearer       -> 401 missing_token
    - credential wrong                   -> 403 invalid_token

    `expected` is stripped: a whitespace-only value counts as unset
    (closed-by-default), and the `MUSE_ADMIN_TOKEN=$(cat tokenfile)`
    trailing newline does not reject every request. The presented
    credential is NOT stripped: it must match the real secret exactly.
    """
    expected = (expected or "").strip()
    if not expected:
        raise BearerAuthError(503, closed_code, closed_message)
    presented = bearer_credential(authorization)
    if presented is None:
        raise BearerAuthError(
            401, "missing_token", "Authorization: Bearer <token> required",
        )
    # Constant-time compare prevents recovering the token byte-by-byte via
    # response-time variance. Both operands are UTF-8-encoded to bytes:
    # secrets.compare_digest raises TypeError on non-ASCII str args, so a
    # bearer carrying non-ASCII bytes (headers arrive latin-1-decoded) would
    # otherwise 500 instead of cleanly 403'ing as a bad token.
    if not secrets.compare_digest(
        presented.encode("utf-8"), expected.encode("utf-8"),
    ):
        raise BearerAuthError(403, "invalid_token", invalid_message)


def _err(status: int, code: str, message: str):
    """Build an OpenAI-shape envelope inside a FastAPI HTTPException.

    The message text never includes the secret token; only static
    descriptive strings flow through here. The error `type` is derived
    from the status (server_error for the 503 admin_disabled, else
    invalid_request_error) via the shared core.errors helper, so this path
    can't drift from core.errors.error_response.
    """
    from fastapi import HTTPException

    from muse.core.errors import error_type_for_status

    return HTTPException(
        status_code=status,
        detail={"error": {
            "code": code,
            "message": message,
            "type": error_type_for_status(status),
        }},
    )
