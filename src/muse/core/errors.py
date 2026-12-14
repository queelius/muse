"""OpenAI-style error envelopes.

Matches the structure of OpenAI's error responses so clients written
against their API can reuse error-handling code.
"""
from __future__ import annotations

import math
import time
from typing import Any

from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


def validation_error_response(exc: RequestValidationError) -> JSONResponse:
    """The 422 ``invalid_request`` envelope for a request that failed FastAPI
    validation (field path and message per error, joined with ``; ``)."""
    details = "; ".join(
        f"{'.'.join(str(p) for p in e.get('loc', []))}: {e.get('msg', '')}"
        for e in exc.errors()
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "invalid_request",
                "message": details or str(exc),
                "type": "invalid_request_error",
            }
        },
    )


def error_type_for_status(status: int) -> str:
    """Map an HTTP status to the OpenAI error `type`.

    OpenAI tags 5xx envelopes with "server_error" and 4xx with
    "invalid_request_error"; SDKs that branch on error.type expect the
    server-side class for a 500/503, not a client-error label. Single
    source of truth so every envelope builder (core error_response, the
    gateway's OperationError surface, the admin auth dependency) derives
    the type the same way instead of hardcoding it.
    """
    return "server_error" if status >= 500 else "invalid_request_error"


def error_response(
    status: int,
    code: str,
    message: str,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        headers=headers,
        content={
            "error": {
                "code": code,
                "message": message,
                "type": error_type_for_status(status),
            },
        },
    )


def gateway_error(
    status: int,
    code: str,
    message: str,
    *,
    headers: dict[str, str] | None = None,
    retry_after: float | None = None,
    **facts: Any,
) -> JSONResponse:
    """An envelope from the gateway's error contract (``muse.core.error_codes``).

    Adds the code's ``retryable`` value. For a retryable code with a
    measured ``retry_after`` (seconds), adds ``retry_after_seconds`` and the
    same value as a ``Retry-After`` header, both whole seconds rounded up.
    ``facts`` (the numbers behind the refusal) join the error object; None
    values are left out.
    """
    from muse.core.error_codes import is_retryable

    error: dict[str, Any] = {
        "code": code,
        "message": message,
        "type": error_type_for_status(status),
    }
    retryable = is_retryable(code)
    if retryable is not None:
        error["retryable"] = retryable
    out_headers = dict(headers or {})
    if (
        retryable
        and isinstance(retry_after, (int, float))
        and math.isfinite(retry_after)
        and retry_after >= 0
    ):
        seconds = math.ceil(retry_after)
        error["retry_after_seconds"] = seconds
        out_headers["Retry-After"] = str(seconds)
    for key, value in facts.items():
        if value is not None:
            error.setdefault(key, value)
    return JSONResponse(
        status_code=status,
        headers=out_headers or None,
        content={"error": error},
    )


def operation_error_response(exc: Any, **facts: Any) -> JSONResponse:
    """Render an ``OperationError`` (status, code, message, details) as a
    contract envelope. ``exc.retry_at`` (a ``time.monotonic()`` instant from a
    measurement) becomes ``retry_after`` while it still lies ahead."""
    retry_at = getattr(exc, "retry_at", None)
    retry_after = None
    if isinstance(retry_at, (int, float)):
        remaining = retry_at - time.monotonic()
        retry_after = remaining if remaining > 0 else None
    merged = {**(getattr(exc, "details", None) or {}), **facts}
    return gateway_error(
        exc.status, exc.code, exc.message, retry_after=retry_after, **merged,
    )


class ModelNotFoundError(HTTPException):
    def __init__(self, model_id: str, modality: str):
        super().__init__(
            status_code=404,
            detail={"error": {
                "code": "model_not_found",
                "message": f"Model {model_id!r} is not available for modality {modality!r}",
                "type": error_type_for_status(404),
            }},
        )
