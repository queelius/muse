"""FastAPI-free bearer-token helper shared with the MCP HTTP transport.

HTTP authorization on the Muse gateway runs once at admission
(`muse.core.auth_middleware`). `check_bearer` stays here as a tiny,
fastapi-free primitive so `museq[mcp]` (whose light install has no fastapi)
can share constant-time Bearer checking without importing FastAPI.

The token is never echoed in error messages or logs.
"""
from __future__ import annotations

import secrets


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
    (closed-by-default), and `MUSE_TOKEN=$(cat tokenfile)` trailing newlines
    do not reject every request. The presented credential is NOT stripped.
    """
    expected = (expected or "").strip()
    if not expected:
        raise BearerAuthError(503, closed_code, closed_message)
    presented = bearer_credential(authorization)
    if presented is None:
        raise BearerAuthError(
            401, "missing_token", "Authorization: Bearer <token> required",
        )
    if not secrets.compare_digest(
        presented.encode("utf-8"), expected.encode("utf-8"),
    ):
        raise BearerAuthError(403, "invalid_token", invalid_message)


def _err(status: int, code: str, message: str):
    """Build an OpenAI-shape envelope inside a FastAPI HTTPException."""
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
