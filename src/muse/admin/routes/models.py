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


def _pull_options(body: dict, identifier: str) -> dict[str, Any] | JSONResponse:
    """Validate the optional `muse pull` options in an admin pull body."""
    from muse.core.catalog_pull import PullOptionError, validate_pull_modality
    from muse.core.catalog_store import _validate_model_id_for_fs

    options: dict[str, Any] = {}
    for key in ("modality", "id", "base", "revision"):
        value = body.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip() or value.startswith("-"):
            return _invalid(f"`{key}` must be a non-empty string not starting with '-'")
        options["catalog_id" if key == "id" else key] = value
    no_probe = body.get("no_probe", False)
    if type(no_probe) is not bool:
        return _invalid("`no_probe` must be a boolean")
    if no_probe:
        options["no_probe"] = True
    for key in ("modality", "catalog_id"):
        if key in options and "://" not in identifier:
            name = "id" if key == "catalog_id" else key
            return _invalid(
                f"`{name}` only applies to resolver URIs (hf://..., file://...)"
            )
    if "modality" in options:
        try:
            validate_pull_modality(options["modality"])
        except PullOptionError as e:
            return _invalid(str(e))
    if "catalog_id" in options:
        try:
            _validate_model_id_for_fs(options["catalog_id"])
        except ValueError as e:
            return _invalid(f"`id`: {e}")
    if "revision" in options:
        from muse.core.catalog_pull import validate_pull_revision
        from muse.core.resolvers import ResolverError, builtin_providers

        builtin_providers()  # registers hf:// and file://
        try:
            validate_pull_revision(identifier, options["revision"])
        except (PullOptionError, ResolverError) as e:
            return _invalid(f"`revision`: {e}")
    return options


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

        Optional body fields mirror `muse pull`'s options: `modality`
        (an installed modality tag; resolver URIs only), `id` (catalog id
        for a resolver URI), `base` (LoRA base), `revision` (commit, tag or
        branch) and `no_probe` (bool). Each is validated here, so a bad
        value is a 400, not a failed job. Whether a revision exists is known
        only once the job resolves it; an unknown one fails the job.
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
        options = _pull_options(body, identifier)
        if isinstance(options, JSONResponse):
            return options
        # The job tracks the operand under model_id even when the path
        # was the `_` placeholder; that way job.model_id is the meaningful
        # identifier the user pulled, and it is also pull_model's
        # positional identifier argument.
        return _accepted(launch_async(
            pull_model,
            op_name="pull",
            model_id=identifier,
            store=store,
            **options,
        ))

    @router.delete("/models/{model_id}")
    def delete(
        model_id: str,
        purge: bool = Query(default=False),
    ):
        state = get_supervisor_state()
        return remove_model(model_id, state=state, purge=purge)

    return router
