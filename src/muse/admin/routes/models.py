"""Per-model admin routes.

Endpoints (all under /v1/admin):

  POST  /models/{id}/enable      async; spawns or joins worker
  POST  /models/{id}/disable     sync; unloads from worker
  POST  /models/{id}/warmup      sync; loads via the director, no refcount
  POST  /models/{id}/probe       async; runs measure
  POST  /models/_/pull           async; runs `muse pull <identifier>`
                                 (the `_` placeholder is a documented stub
                                 because resolver URIs do not survive
                                 path encoding well; identifier is in body)
  DELETE /models/{id}            sync; catalog removal (?purge=bool)

Read-only per-model live status lives on `GET /status?model={id}`.

Bodies are validated before any job starts (400 invalid_parameter).
All routes return JSON with the OpenAI envelope on errors: an
OperationError raised by an operation is rendered by the handler that
`muse.admin.errors.install_admin_error_handler` registers. Async ops
return 202 + {job_id, status}; clients poll /v1/admin/jobs/{job_id}.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Query
from fastapi.responses import JSONResponse

from muse.admin.jobs import Job, get_default_store
from muse.admin.operations import (
    disable_model,
    enable_model,
    launch_async,
    probe_model,
    pull_model,
    remove_model,
    warmup_model,
)
from muse.cli_impl.supervisor import get_supervisor_state
from muse.core.catalog import known_models
from muse.core.errors import error_response


_PROBE_DEVICES = ("auto", "cpu", "cuda", "mps")


def _invalid(message: str) -> JSONResponse:
    return error_response(400, "invalid_parameter", message)


def _accepted(job: Job) -> JSONResponse:
    """202 envelope for a launched async job; clients poll /jobs/{id}."""
    return JSONResponse(
        status_code=202,
        content={"job_id": job.job_id, "status": job.state},
    )


def build_models_router() -> APIRouter:
    router = APIRouter()

    @router.post("/models/{model_id}/enable")
    def enable(model_id: str, _body: dict | None = Body(default=None)):
        state = get_supervisor_state()
        store = get_default_store()
        # Quick existence check up-front so unknown ids return 404
        # synchronously rather than via job.error.
        if model_id not in known_models():
            return error_response(
                404, "model_not_found", f"unknown model {model_id!r}",
            )
        return _accepted(launch_async(
            enable_model,
            op_name="enable",
            model_id=model_id,
            store=store,
            state=state,
        ))

    @router.post("/models/{model_id}/disable")
    def disable(model_id: str, _body: dict | None = Body(default=None)):
        state = get_supervisor_state()
        return disable_model(model_id, state=state)

    @router.post("/models/{model_id}/warmup")
    def warmup(model_id: str, _body: dict | None = Body(default=None)):
        """Pre-load `model_id` via the LoadDirector without serving traffic.

        Synchronous: the route returns the {"model_id", "worker_port"}
        dict inline once the director's warmup completes. Cold loads
        can take 10-60 seconds; the request blocks for that duration.
        For async warmup with progress polling, the future async-job
        wrapper (deferred to v1.next) would mirror the enable route's
        202 + job_id pattern.
        """
        state = get_supervisor_state()
        return warmup_model(model_id, state=state)

    @router.post("/models/{model_id}/probe")
    def probe(model_id: str, body: dict | None = Body(default=None)):
        state = get_supervisor_state()
        store = get_default_store()
        if model_id not in known_models():
            return error_response(
                404, "model_not_found", f"unknown model {model_id!r}",
            )
        body = body or {}
        # Validate synchronously: a bad value would otherwise be accepted
        # with 202 and fail inside the job (click's device enum exits 2),
        # and bool("false") is True.
        no_inference = body.get("no_inference", False)
        if type(no_inference) is not bool:
            return _invalid("`no_inference` must be a boolean")
        device = body.get("device")
        if device is not None and device not in _PROBE_DEVICES:
            return _invalid(
                "`device` must be one of " + ", ".join(_PROBE_DEVICES),
            )
        return _accepted(launch_async(
            probe_model,
            op_name="probe",
            model_id=model_id,
            store=store,
            no_inference=no_inference,
            device=device,
        ))

    @router.post("/models/{model_id}/pull")
    def pull(model_id: str, body: dict | None = Body(default=None)):
        """Pull `identifier` from the body, OR fall back to the path id.

        Documented usage: POST /v1/admin/models/_/pull with
        {"identifier": "hf://..."} so resolver URIs don't have to be
        path-encoded. If the body is missing/empty, the path id is
        used directly (works for bundled-script ids and curated aliases
        without `://`). A present `identifier` must be a non-empty
        string: `{"identifier": ""}` is a 400, not a fallback to the path
        (omit the key or send null for that).
        """
        store = get_default_store()
        body = body or {}
        identifier = body.get("identifier")
        if identifier is None:
            identifier = model_id
        elif not isinstance(identifier, str) or not identifier.strip():
            return _invalid("`identifier` must be a non-empty string")
        if not identifier or identifier == "_":
            return error_response(
                400,
                "missing_identifier",
                "pull requires an `identifier` in the request body or a non-`_` path",
            )
        # The job tracks the operand under model_id even when the path
        # was the `_` placeholder; that way job.model_id is the meaningful
        # identifier the user pulled, and it is also pull_model's
        # positional identifier argument.
        return _accepted(launch_async(
            pull_model,
            op_name="pull",
            model_id=identifier,
            store=store,
        ))

    @router.delete("/models/{model_id}")
    def delete(
        model_id: str,
        purge: bool = Query(default=False),
    ):
        state = get_supervisor_state()
        return remove_model(model_id, state=state, purge=purge)

    return router
