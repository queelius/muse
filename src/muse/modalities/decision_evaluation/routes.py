"""POST /v1/systemone and POST /v1/systemone/batch: typed decisions.

Each route reads its body with its own bound (128 KiB single, 512 KiB batch)
and parses strictly (see validation.py) before the model is looked up, on
the worker as on the gateway. Execution goes through one DecisionExecutor
per model.

Errors use the OpenAI envelope: 400 invalid request or input-token
limit, 413 body/state size, 404 unknown model, 503 queue full/timeout or
an unusable backend, 500 invalid backend output, and 499 (never seen by
the departed client) when it disconnected and the batch was stopped. No
response carries user text, local paths or native exception text.
"""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from muse.cli_impl.queueing import QueueFull, QueueTimeout
from muse.core import config
from muse.core.disconnect import ClientDisconnected, unless_disconnected
from muse.core.errors import error_response
from muse.core.registry import ModalityRegistry
from muse.core.server import is_cuda_oom
from muse.modalities.decision_evaluation import validation
from muse.modalities.decision_evaluation.codec import (
    encode_batch_response,
    encode_response,
)
from muse.modalities.decision_evaluation.execution import DecisionExecutor
from muse.modalities.decision_evaluation.protocol import (
    DecisionBackendError,
    DecisionInputError,
)
from muse.modalities.decision_evaluation.validation import (
    MAX_BATCH_BODY_BYTES,
    MAX_BODY_BYTES,
    parse_batch_request,
    parse_request,
)


# MODALITY defined locally to avoid the __init__ circular import;
# sibling modalities all do this.
MODALITY = "decision/evaluation"
# Must equal the literal CONCURRENCY_CEILING in __init__.py (AST-read by
# the gateway, so it cannot be imported from here); a test checks it.
MAX_CONCURRENCY = 1
MAX_QUEUE_DEPTH = 32

logger = logging.getLogger(__name__)

_UNAVAILABLE = {"backend_unusable", "shutting_down"}


def _request_schema(*, batch: bool) -> dict:
    """Document the strict parser without replacing its byte and duplicate-key checks."""
    text = {"type": "string", "minLength": 1}
    criteria = {
        "choice": {
            "type": "object", "minProperties": validation.MIN_CHOICE_OPTIONS,
            "maxProperties": validation.MAX_CHOICE_OPTIONS,
            "propertyNames": text, "additionalProperties": {"type": ["string", "null"]},
        },
        "score": {
            "type": "array", "items": text, "uniqueItems": True,
            "minItems": validation.MIN_SCORE_LEVELS, "maxItems": validation.MAX_SCORE_LEVELS,
        },
        "noul": {
            "type": "object", "properties": {"true": text, "false": text},
            "additionalProperties": False,
        },
    }
    questions = {
        "type": "object", "minProperties": validation.MIN_QUESTIONS,
        "maxProperties": validation.MAX_QUESTIONS, "propertyNames": text,
        "additionalProperties": {"oneOf": [
            {
                "type": "object", "additionalProperties": False,
                "properties": {"type": {"const": kind}, "instructions": text, "criteria": rule},
                "required": ["type", "instructions"] + ([] if kind == "noul" else ["criteria"]),
            }
            for kind, rule in criteria.items()
        ]},
    }
    fields = {
        "state": {"anyOf": [text, {"type": "object"}, {"type": "array", "items": {}}]},
        "questions": questions,
    }
    if batch:
        fields = {"items": {
            "type": "array", "minItems": validation.MIN_BATCH_ITEMS,
            "maxItems": validation.MAX_BATCH_ITEMS,
            "items": {
                "type": "object", "additionalProperties": False, "required": list(fields),
                "properties": {"id": {"anyOf": [text, {"type": "null"}]}, **fields},
            },
        }}
    body = {
        "type": "object", "additionalProperties": False,
        "required": ["model", *fields], "properties": {"model": text, **fields},
    }
    return {"requestBody": {
        "required": True, "content": {"application/json": {"schema": body}},
    }}


async def _read_body(request: Request, *, max_bytes: int = MAX_BODY_BYTES) -> bytes:
    """The raw body, refusing more than max_bytes even without a
    Content-Length (the stream is counted as it arrives)."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_bytes:
        raise DecisionInputError(
            "body_too_large", f"request body exceeds {max_bytes} bytes", status=413,
        )
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise DecisionInputError(
                "body_too_large", f"request body exceeds {max_bytes} bytes", status=413,
            )
        chunks.append(chunk)
    return b"".join(chunks)


def build_router(registry: ModalityRegistry) -> APIRouter:
    router = APIRouter()
    executors: dict[str, DecisionExecutor] = {}

    def _executor(model_id: str) -> DecisionExecutor:
        executor = executors.get(model_id)
        if executor is None:
            executor = DecisionExecutor(
                model_id, max_concurrency=MAX_CONCURRENCY, max_queue_depth=MAX_QUEUE_DEPTH,
            )
            executors[model_id] = executor
        return executor

    async def _close_executors() -> None:
        for executor in list(executors.values()):
            await executor.close()

    router.on_shutdown.append(_close_executors)

    @router.post("/v1/systemone", openapi_extra=_request_schema(batch=False))
    async def systemone(request: Request):
        try:
            req = parse_request(await _read_body(request, max_bytes=MAX_BODY_BYTES))
        except DecisionInputError as exc:
            return error_response(exc.status, exc.code, exc.message)

        backend = registry.get_or_404(MODALITY, req.model)

        budget = config.get("server.queue_timeout_seconds") or 0.0
        deadline = time.monotonic() + max(0.0, float(budget))
        try:
            # A client that gives up stops the batch before its next question.
            batch = await unless_disconnected(
                request,
                _executor(backend.model_id).execute(backend, req, deadline=deadline),
            )
            body = encode_response(req, batch, model_id=backend.model_id)
        except ClientDisconnected:
            return error_response(499, "client_disconnected", "the client disconnected")
        except DecisionInputError as exc:
            return error_response(exc.status, exc.code, exc.message)
        except QueueFull:
            return error_response(
                503, "queue_full", f"queue for model {req.model!r} is full",
            )
        except QueueTimeout:
            return error_response(
                503, "queue_timeout", f"timed out waiting for model {req.model!r}",
            )
        except DecisionBackendError as exc:
            if exc.code in _UNAVAILABLE:
                return error_response(503, "model_unusable", exc.message)
            logger.error("decision backend %s failed: %s", backend.model_id, exc.code)
            return error_response(
                500, "decision_backend_error",
                "the decision backend produced an invalid result",
            )
        except Exception as exc:  # noqa: BLE001
            if is_cuda_oom(exc):
                raise
            # Type only: native messages can carry paths or user text.
            logger.error(
                "decision backend %s raised %s", backend.model_id, type(exc).__name__,
            )
            return error_response(
                500, "decision_backend_error", "the decision backend failed",
            )
        return JSONResponse(body)

    @router.post("/v1/systemone/batch", openapi_extra=_request_schema(batch=True))
    async def systemone_batch(request: Request):
        try:
            req = parse_batch_request(
                await _read_body(request, max_bytes=MAX_BATCH_BODY_BYTES),
            )
        except DecisionInputError as exc:
            return error_response(exc.status, exc.code, exc.message)

        backend = registry.get_or_404(MODALITY, req.model)

        budget = config.get("server.queue_timeout_seconds") or 0.0
        deadline = time.monotonic() + max(0.0, float(budget))
        started = time.monotonic()
        try:
            # A client that gives up stops the batch before the next item or question.
            batches = await unless_disconnected(
                request,
                _executor(backend.model_id).execute_batch(backend, req, deadline=deadline),
            )
            elapsed_ms = round((time.monotonic() - started) * 1000.0, 2)
            body = encode_batch_response(
                req, batches, model_id=backend.model_id, elapsed_ms=elapsed_ms,
            )
        except ClientDisconnected:
            return error_response(499, "client_disconnected", "the client disconnected")
        except DecisionInputError as exc:
            return error_response(exc.status, exc.code, exc.message)
        except QueueFull:
            return error_response(
                503, "queue_full", f"queue for model {req.model!r} is full",
            )
        except QueueTimeout:
            return error_response(
                503, "queue_timeout", f"timed out waiting for model {req.model!r}",
            )
        except DecisionBackendError as exc:
            if exc.code in _UNAVAILABLE:
                return error_response(503, "model_unusable", exc.message)
            logger.error("decision backend %s failed: %s", backend.model_id, exc.code)
            return error_response(
                500, "decision_backend_error",
                "the decision backend produced an invalid result",
            )
        except Exception as exc:  # noqa: BLE001
            if is_cuda_oom(exc):
                raise
            # Type only: native messages can carry paths or user text.
            logger.error(
                "decision backend %s raised %s", backend.model_id, type(exc).__name__,
            )
            return error_response(
                500, "decision_backend_error", "the decision backend failed",
            )
        return JSONResponse(body)

    return router
