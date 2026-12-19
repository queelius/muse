"""Admin routes, generated from the operation table.

`build_admin_router()` adds one FastAPI route per row of
`muse.admin.spec.ADMIN_OPS` and binds it to the row's handler in
`muse.admin.manage.HANDLERS`. Every route sits behind the admin auth
dependency. Parameters are validated from the row (`ParamSpec.coerce`):
a bad, missing or unknown parameter is a 400 `invalid_parameter` before
any handler runs. A job row's precheck runs next; then the route answers
202 `{job_id, status}` and the job runs in the background.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from muse.admin.spec import ADMIN_OPS
from muse.core.auth_middleware import require_admitted_principal
from muse.core.errors import error_response
from muse.core.opspec import OperationSpec, ParamSpec

_JSON_TYPES = {"str": "string", "duration": "string", "int": "integer",
               "float": "number", "bool": "boolean"}


def _schema(param: ParamSpec) -> dict:
    schema: dict[str, Any] = {"type": _JSON_TYPES[param.kind]}
    if param.description:
        schema["description"] = param.description
    if param.default is not None:
        schema["default"] = param.default
    if param.choices:
        schema["enum"] = list(param.choices)
    if param.minimum is not None:
        schema["minimum"] = param.minimum
    if param.maximum is not None:
        schema["maximum"] = param.maximum
    return schema


def _openapi_extra(op: OperationSpec) -> dict:
    """Parameters and request body for /openapi.json, derived from the row."""
    extra: dict[str, Any] = {"parameters": [
        {"name": p.name, "in": p.location, "required": p.location == "path" or p.required,
         "schema": _schema(p)}
        for p in op.params if p.location != "body"
    ]}
    body = [p for p in op.params if p.location == "body"]
    if body:
        extra["requestBody"] = {"required": any(p.required for p in body), "content": {
            "application/json": {"schema": {
                "type": "object",
                "properties": {p.name: _schema(p) for p in body},
                "required": [p.name for p in body if p.required],
                "additionalProperties": False,
            }},
        }}
    return extra


async def parse_params(op: OperationSpec, request: Request) -> dict[str, Any]:
    """Validate a request against the row; raise ValueError with a safe message."""
    values: dict[str, Any] = {}
    body_params = [p for p in op.params if p.location == "body"]
    body: dict[str, Any] = {}
    if body_params:
        raw = await request.body()
        if raw.strip():
            try:
                body = json.loads(raw)
            except ValueError:
                raise ValueError("request body must be JSON") from None
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
        unknown = sorted(set(body) - {p.name for p in body_params})
        if unknown:
            raise ValueError(f"unknown field `{unknown[0]}`")
    known_query = {p.name for p in op.params if p.location == "query"}
    unknown_query = sorted(set(request.query_params) - known_query)
    if unknown_query:
        raise ValueError(f"unknown query parameter `{unknown_query[0]}`")
    for p in op.params:
        if p.location == "path":
            raw_value, text = request.path_params.get(p.name), True
        elif p.location == "query":
            raw_value, text = request.query_params.get(p.name), True
        else:
            raw_value, text = body.get(p.name), False
        if raw_value is None:
            if p.required or p.location == "path":
                raise ValueError(f"`{p.name}` is required")
            values[p.name] = p.default
            continue
        values[p.name] = p.coerce(raw_value, text=text)
    return values


def _bind(op: OperationSpec, handler: Callable[..., Any], precheck: Callable[..., None] | None):
    async def endpoint(request: Request):
        try:
            values = await parse_params(op, request)
        except ValueError as exc:
            return error_response(400, "invalid_parameter", str(exc))
        if op.job:
            from muse.admin.jobs import get_default_store
            from muse.admin.operations import launch_job

            if precheck is not None:
                await run_in_threadpool(lambda: precheck(**values))
            label = str(
                values.get("model_id") or values.get("identifier") or op.operation_id
            )
            job = launch_job(
                handler, op_name=op.operation_id, label=label,
                store=get_default_store(), **values,
            )
            return JSONResponse(status_code=202, content={"job_id": job.job_id,
                                                          "status": job.state})
        result = await run_in_threadpool(lambda: handler(**values))
        if isinstance(result, Response):
            return result
        return JSONResponse(content=result)

    endpoint.__name__ = op.operation_id
    return endpoint


def build_admin_router() -> APIRouter:
    """One route per admin row, with the admin auth dependency applied once."""
    from muse.admin.manage import HANDLERS, PRECHECKS

    router = APIRouter(dependencies=[Depends(require_admitted_principal)])
    for op in ADMIN_OPS:
        router.add_api_route(
            op.path,
            _bind(op, HANDLERS[op.operation_id], PRECHECKS.get(op.operation_id)),
            methods=[op.method],
            operation_id=op.operation_id,
            summary=op.summary,
            description=op.description,
            openapi_extra=_openapi_extra(op),
            status_code=202 if op.job else 200,
        )
    return router
