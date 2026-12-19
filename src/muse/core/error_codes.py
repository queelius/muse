"""The gateway's error contract: every code its request path can return.

Each code has one HTTP status set and one ``retryable`` value; the gateway
writes that value into every envelope it builds for the code
(``muse.core.errors.gateway_error``). ``retryable`` is a fact about the
condition, not advice:

- ``True``: the condition clears through work muse is already doing or
  through ordinary traffic (a request finishing, a load or unload
  settling, a queue draining). The same request is expected to succeed
  later.
- ``False``: the same request fails again until something outside the
  request changes: the request itself, the catalog, an operator action, or
  memory held outside muse.

docs/AGENT_DISCOVERY.md ("Errors and retries") publishes this table for
callers; ``tests/core/test_error_contract.py`` fails when a code raised in
the gateway, the load director or the load path is missing here or from
that table. Stdlib only, so discovery and the MCP bridge can import it.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorCode:
    statuses: tuple[int, ...]
    retryable: bool


_T, _F = True, False

GATEWAY_ERRORS: dict[str, ErrorCode] = {
    # Request shape and routing.
    "not_found": ErrorCode((404,), _F),
    "method_not_allowed": ErrorCode((405,), _F),
    "invalid_request": ErrorCode((400,), _F),
    "request_too_large": ErrorCode((413,), _F),
    "upload_timeout": ErrorCode((408,), _T),
    "upload_capacity": ErrorCode((503,), _T),
    "invalid_model": ErrorCode((400,), _F),
    "model_required": ErrorCode((400,), _F),
    "modality_mismatch": ErrorCode((400,), _F),
    # Catalog state.
    "no_default_model": ErrorCode((503,), _F),
    "catalog_unavailable": ErrorCode((503,), _F),
    "model_not_found": ErrorCode((404,), _F),
    "model_not_pulled": ErrorCode((409,), _F),
    "missing_venv": ErrorCode((409,), _F),
    "model_disabled": ErrorCode((409,), _F),
    "model_unservable": ErrorCode((503,), _F),
    "invalid_model_manifest": ErrorCode((503,), _F),
    # Queueing.
    "queue_full": ErrorCode((503,), _T),
    "queue_timeout": ErrorCode((503,), _T),
    # Memory admission.
    "model_too_large_for_device": ErrorCode((503,), _F),
    "insufficient_memory": ErrorCode((503,), _F),
    "memory_busy": ErrorCode((503,), _T),
    # Loading and workers.
    "model_in_use": ErrorCode((409, 503), _T),
    "model_eviction_in_progress": ErrorCode((503,), _T),
    "model_worker_transition": ErrorCode((503,), _T),
    "model_placement_changed": ErrorCode((503,), _T),
    "model_load_timeout": ErrorCode((503,), _T),
    "model_load_claim_lost": ErrorCode((503,), _T),
    "model_load_failed": ErrorCode((503,), _F),
    "model_cleanup_required": ErrorCode((503,), _F),
    "worker_load_unconfirmed": ErrorCode((503,), _T),
    "worker_shutdown_incomplete": ErrorCode((503,), _F),
    "worker_timeout": ErrorCode((504,), _F),
    "worker_unavailable": ErrorCode((502,), _T),
    "cuda_oom": ErrorCode((503,), _T),
    "server_shutting_down": ErrorCode((503,), _T),
    # Auth admission.
    "missing_token": ErrorCode((401,), _F),
    "invalid_token": ErrorCode((403,), _F),
    "insufficient_scope": ErrorCode((403,), _F),
    "admin_disabled": ErrorCode((503,), _F),
    "dashboard_closed": ErrorCode((503,), _F),
    "endpoint_disabled": ErrorCode((503,), _F),
    # Other.
    "client_disconnected": ErrorCode((499,), _F),
    "internal_error": ErrorCode((500,), _F),
}


def is_retryable(code: str) -> bool | None:
    """The code's published ``retryable`` value, or None for an unlisted code."""
    spec = GATEWAY_ERRORS.get(code)
    return None if spec is None else spec.retryable
