"""The `muse` management CLI, generated from the operation table.

Every command except `serve`, `mcp`, `auth` and the hidden worker commands
is a deterministic projection of one `OperationSpec` row
(`muse.observability.spec.OBSERVABILITY_OPS` and
`muse.admin.spec.ADMIN_OPS`): path parameters become arguments, other
parameters become options (or arguments when the row says `positional`),
and running the command sends exactly one HTTP request to the server at
`client.server_url` (`MUSE_SERVER`) with the admin bearer from
`auth.token` (`MUSE_TOKEN`) when set. A job row's command follows
the job's log until it ends. One renderer, driven by the row, prints the
result; `--json` prints the response body unchanged.

There is no in-process fallback: when the server cannot be reached the
command prints the URL it tried and exits 1. The telemetry read commands
keep an explicit `--offline` flag that reads the local telemetry.db.

Exit codes: 0 success; 1 failure (server error, unreachable server, a
failed job without its own code); 2 the server refused the request (any
4xx); 3 a job was still running when `--timeout` ran out; a job's own
`returncode` when it reports one; a row's `exit_code` rule for bodies
that carry an outcome (doctor, prune).
"""
from __future__ import annotations

import contextlib
import inspect
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Optional
from urllib.parse import quote

import typer

from muse.core.opspec import OperationSpec, ParamSpec, RenderSpec, TableSpec, parse_duration

_TARGET_BUCKET_COUNT = 60
_JOB_POLL_SECONDS = 0.5


class _Unreachable(Exception):
    """The server did not accept a connection."""


class _InvalidResponse(Exception):
    """The server returned a 2xx response whose body is invalid for the operation."""


# ---------------------------------------------------------------------------
# Request building
# ---------------------------------------------------------------------------


def _resolve_server_and_token(server: str | None, token: str | None) -> tuple[str, str | None]:
    from muse.core import config

    base = (server or config.get("client.server_url")).rstrip("/")
    raw_token = token if token is not None else config.get("auth.token")
    return base, (raw_token or "").strip() or None


def build_request(
    op: OperationSpec, values: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """Return ``(path, query, json_body)`` for one call of ``op``."""
    path = op.path
    query: dict[str, Any] = {}
    body: dict[str, Any] = {}
    for p in op.params:
        val = values.get(p.name)
        if p.location == "path":
            if val is None or not str(val).strip():
                raise ValueError(f"missing required argument {p.name!r}")
            path = path.replace("{" + p.name + "}", quote(str(val), safe=""))
            continue
        if val is None:
            continue
        if p.kind == "duration":
            parse_duration(val)  # immediate feedback; the exact text is sent
        if p.location == "query":
            if p.kind == "bool":
                if val:
                    query[p.name] = "true"
            else:
                query[p.name] = val
        else:
            body[p.name] = val
    has_body = any(p.location == "body" for p in op.params)
    return path, query, (body if has_body else None)


def _error_message(resp) -> str:
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001
        return f"HTTP {resp.status_code}: {resp.text.strip() or 'request failed'}"
    if isinstance(body, dict):
        err = body.get("error")
        if not isinstance(err, dict) and isinstance(body.get("detail"), dict):
            err = body["detail"].get("error")
        if isinstance(err, dict):
            return f"HTTP {resp.status_code} ({err.get('code', 'error')}): {err.get('message', '')}"
        if isinstance(body.get("detail"), str):
            return f"HTTP {resp.status_code}: {body['detail']}"
    return f"HTTP {resp.status_code}: {resp.text.strip() or 'request failed'}"


def _status_exit(status: int) -> int:
    return 2 if 400 <= status < 500 else 1


def _unreachable_message(base: str, exc: Exception) -> str:
    return (
        f"error: cannot reach the muse server at {base} ({exc}). "
        "Start it with `muse serve`, or point MUSE_SERVER at a running server."
    )


class _Http:
    """One httpx client bound to a base URL and bearer token."""

    def __init__(self, base: str, token: str | None, timeout: float | None) -> None:
        import logging

        import httpx

        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        self.base = base
        self._httpx = httpx
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def request(self, method: str, path: str, **kwargs: Any):
        headers = {**self._headers, **kwargs.pop("headers", {})}
        try:
            return self._client.request(method, f"{self.base}{path}", headers=headers, **kwargs)
        except (self._httpx.ConnectError, self._httpx.ConnectTimeout) as exc:
            raise _Unreachable(str(exc)) from exc

    @contextlib.contextmanager
    def stream(self, method: str, path: str, **kwargs: Any):
        headers = {**self._headers, **kwargs.pop("headers", {})}
        try:
            with self._client.stream(
                method, f"{self.base}{path}", headers=headers, **kwargs,
            ) as resp:
                yield resp
        except (self._httpx.ConnectError, self._httpx.ConnectTimeout) as exc:
            raise _Unreachable(str(exc)) from exc


def _decode_json_response(resp, url: str) -> Any:
    try:
        return resp.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _InvalidResponse(
            f"server at {url} returned HTTP {resp.status_code} with invalid JSON ({exc})"
        ) from exc


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def execute_operation(
    op: OperationSpec,
    values: dict[str, Any],
    *,
    server: str | None = None,
    token: str | None = None,
    as_json: bool = False,
    offline: bool = False,
    output: Path | None = None,
    force: bool = False,
    timeout: float | None = None,
) -> int:
    """Run one row against the server and print its result. Returns the exit code."""
    path, query, body = build_request(op, values)
    if offline:
        if not op.offline_capable:
            typer.echo(f"error: {op.operation_id} requires a live server (cannot use --offline)",
                       err=True)
            return 2
        payload = _run_offline_operation(op, values)
        emit_result(op, payload, as_json=as_json)
        return op.exit_code(payload) if op.exit_code is not None else 0

    base, bearer = _resolve_server_and_token(server, token)
    wait = op.timeout if timeout is None else timeout
    http = _Http(base, bearer, 30.0 if op.job else wait)
    import httpx

    try:
        if op.response_kind == "stream_or_json" and values.get("follow"):
            return _follow_stream(http, op, path, query)
        resp = http.request(op.method, path, params=query, json=body)
        if resp.status_code >= 400:
            typer.echo(f"error: {_error_message(resp)}", err=True)
            return _status_exit(resp.status_code)
        if op.response_kind == "binary":
            return _save_download(resp, output, op, force=force, as_json=as_json)
        payload = _decode_json_response(resp, f"{base}{path}")
        if op.job:
            job_id = payload.get("job_id") if isinstance(payload, dict) else None
            if not isinstance(job_id, str) or not job_id:
                raise _InvalidResponse(
                    f"server at {base}{path} returned HTTP {resp.status_code} "
                    "without a valid 'job_id'"
                )
            return _follow_job(http, job_id, as_json=as_json, timeout=wait)
        emit_result(op, payload, as_json=as_json)
        return op.exit_code(payload) if op.exit_code is not None else 0
    except _Unreachable as exc:
        typer.echo(_unreachable_message(base, exc), err=True)
        return 1
    except _InvalidResponse as exc:
        typer.echo(f"error: {exc}", err=True)
        return 1
    except httpx.TimeoutException as exc:
        typer.echo(f"error: request to {base}{path} timed out ({exc}); "
                   "raise --timeout for slow operations", err=True)
        return 1
    except httpx.HTTPError as exc:
        typer.echo(f"error: request to {base}{path} failed: {exc}", err=True)
        return 1
    finally:
        http.close()


def _follow_job(http: _Http, job_id: str, *, as_json: bool, timeout: float | None) -> int:
    """Print a job's log lines as they arrive; exit with the job's status."""
    deadline = None if timeout is None else time.monotonic() + timeout
    printed = 0
    out = sys.stderr if as_json else sys.stdout
    job: dict[str, Any] = {}
    try:
        while True:
            job_path = f"/v1/admin/jobs/{quote(job_id, safe='')}"
            resp = http.request("GET", job_path)
            if resp.status_code >= 400:
                typer.echo(f"error: job {job_id}: {_error_message(resp)}", err=True)
                return 1
            job = _decode_json_response(resp, f"{http.base}{job_path}")
            if not isinstance(job, dict):
                raise _InvalidResponse(
                    f"server at {http.base}{job_path} returned HTTP {resp.status_code} "
                    "with a non-object job payload"
                )
            offset = int(job.get("log_offset") or 0)
            for index, line in enumerate(job.get("log_lines") or []):
                if offset + index >= printed:
                    print(line, file=out, flush=True)
            printed = max(printed, offset + len(job.get("log_lines") or []))
            if job.get("state") in ("done", "failed"):
                break
            if deadline is not None and time.monotonic() >= deadline:
                typer.echo(f"job {job_id} is still running; follow it with "
                           f"`muse jobs get {job_id}`", err=True)
                return 3
            time.sleep(_JOB_POLL_SECONDS)
    except KeyboardInterrupt:
        typer.echo(f"\ndetached; job {job_id} keeps running (`muse jobs get {job_id}`)", err=True)
        return 130
    if as_json:
        print(json.dumps(job, indent=2))
    rc = (job.get("result") or {}).get("returncode")
    if job.get("state") == "done":
        return 0
    if not as_json and job.get("error"):
        typer.echo(f"error: {job['error'].splitlines()[0]}", err=True)
    return rc if isinstance(rc, int) and not isinstance(rc, bool) and rc else 1


def _follow_stream(http: _Http, op: OperationSpec, path: str, query: dict) -> int:
    try:
        with http.stream(op.method, path, params=query,
                         headers={"Accept": "text/event-stream"}) as resp:
            if resp.status_code >= 400:
                resp.read()
                typer.echo(f"error: {_error_message(resp)}", err=True)
                return _status_exit(resp.status_code)
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    print(line[5:].lstrip(" "), flush=True)
    except KeyboardInterrupt:
        return 0
    return 0


def _save_download(resp, output: Path | None, op: OperationSpec, *, force: bool,
                   as_json: bool) -> int:
    target = (output or Path(op.output_default or "download")).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(resp.content)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    info = {"path": str(target), "bytes": len(resp.content)}
    if resp.headers.get("ETag"):
        info["etag"] = resp.headers["ETag"]
    if resp.headers.get("X-Muse-Snapshot-Age"):
        info["snapshot_age_seconds"] = resp.headers["X-Muse-Snapshot-Age"]
    if as_json:
        print(json.dumps(info, indent=2))
    else:
        print(f"saved {info['bytes']} bytes to {target}")
    return 0


def _check_output(output: Path | None, op: OperationSpec, force: bool) -> None:
    target = (output or Path(op.output_default or "download")).expanduser()
    if target.is_dir():
        raise ValueError(f"output path {target} is a directory")
    if target.exists() and not force:
        raise ValueError(f"refusing to overwrite {target}; pass --force")


def _run_offline_operation(op: OperationSpec, values: dict[str, Any]) -> dict[str, Any]:
    """Run an offline-capable telemetry or weight-inventory operation locally."""
    if op.operation_id == "weights_list":
        from muse.core.weight_inventory import default_cache_path, locate_weights

        snap = locate_weights(
            values.get("roots"),
            query=values.get("query"),
            sha256=values.get("sha256"),
            manifest=values.get("manifest"),
            format=values.get("format"),
            verify=bool(values.get("verify", False)),
            include_incomplete=bool(values.get("include_incomplete", True)),
            refresh=bool(values.get("refresh", True)),
            cache_path=default_cache_path(),
        )
        return snap.to_dict()
    if op.operation_id == "weights_verify":
        from muse.core.weight_inventory import (
            SIDECAR_FILENAMES,
            SIDECAR_SUFFIX,
            default_cache_path,
            locate_weights,
        )

        target_path = Path(str(values["target"])).expanduser()
        cache_path = default_cache_path()
        is_manifest = target_path.is_file() and (
            target_path.name in SIDECAR_FILENAMES
            or target_path.name.endswith(SIDECAR_SUFFIX)
            or target_path.suffix.lower() == ".json"
        )
        if is_manifest:
            search_roots = (
                values["roots"] if values.get("roots") is not None else str(target_path.parent)
            )
            snap = locate_weights(
                search_roots,
                manifest=target_path,
                verify=True,
                include_incomplete=True,
                include_stale=True,
                cache_path=cache_path,
            )
        elif target_path.is_file():
            snap = locate_weights(
                str(target_path.parent),
                query=target_path.name,
                verify=True,
                include_incomplete=True,
                include_stale=False,
                cache_path=cache_path,
            )
        elif target_path.is_dir():
            snap = locate_weights(
                str(target_path),
                verify=True,
                include_incomplete=True,
                include_stale=False,
                cache_path=cache_path,
            )
        else:
            raise ValueError(f"target does not exist: {target_path}")
        ok = bool(snap.candidates) and all(
            c.complete and c.verification in ("verified", "stat_matched")
            for c in snap.candidates
            if not c.stale
        ) and any(not c.stale for c in snap.candidates)
        return {"ok": ok, "target": str(target_path), **snap.to_dict()}
    if op.operation_id == "weights_manifest":
        from muse.core.weight_inventory import create_manifest

        try:
            manifest, sidecar_path = create_manifest(
                str(values["target"]),
                name=values.get("name"),
                git_dir=values.get("git_dir"),
                base_model=values.get("base_model"),
                recipe=values.get("recipe"),
                write_sidecar=bool(values.get("write", False)),
            )
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
        return {
            "name": manifest["name"],
            "format": manifest["format"],
            "set_digest": manifest.get("set_digest"),
            "files": manifest["files"],
            "provenance": manifest.get("provenance"),
            "sidecar_path": str(sidecar_path) if sidecar_path else None,
            "manifest": manifest,
        }

    from muse.cli_impl.telemetry import _existing_store
    from muse.observability.events import decode_evicted_models

    seconds = parse_duration(values.get("window") or op.param("window").default) \
        if any(p.name == "window" for p in op.params) else 0.0
    if op.operation_id in ("telemetry_report", "telemetry_traces"):
        with _existing_store() as store:
            if store is None:
                rows: list[dict] = []
            elif op.operation_id == "telemetry_report":
                rows = store.request_report(since_ts=time.time() - seconds)
            else:
                rows = store.recent_requests(
                    since_ts=time.time() - seconds,
                    limit=int(values.get("limit") or op.param("limit").default),
                    model_id=values.get("model"),
                    modality=values.get("modality"),
                    request_id=values.get("request_id"),
                    errors_only=bool(values.get("errors_only", False)),
                )
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
            if row.get("cold") is not None:
                row["cold"] = bool(row["cold"])
        return {"window_seconds": seconds, "rows": rows}
    if op.operation_id == "telemetry_series":
        metric = str(values.get("metric") or op.param("metric").default)
        bucket_seconds = max(seconds / _TARGET_BUCKET_COUNT, 1.0)
        with _existing_store() as store:
            data: dict[str, Any] = (
                {"metric": metric, "bucket_seconds": bucket_seconds, "points": []}
                if store is None
                else store.series(metric, since_ts=time.time() - seconds,
                                  bucket_seconds=bucket_seconds)
            )
        return {"window_seconds": seconds, **data}
    if op.operation_id == "telemetry_profiles":
        from muse.observability.profiles import load_profiles

        return {"profiles": load_profiles(model=values.get("model"))}
    raise ValueError(f"operation {op.operation_id!r} requires a live Muse server")


# ---------------------------------------------------------------------------
# Rendering (one renderer, driven by the row's RenderSpec)
# ---------------------------------------------------------------------------


def _get(body: Any, path: str) -> Any:
    if not path:
        return body
    value = body
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _human_bytes(value: float) -> str:
    size = float(max(0, value))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.0f} {unit}" if unit in ("B", "KiB") else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TiB"


def format_value(value: Any, fmt: str | None = None) -> str:
    """One cell or field as text. ``fmt`` is utc, gb, ms or bytes."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    number = isinstance(value, (int, float))
    if fmt == "utc" and number:
        return datetime.fromtimestamp(value, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    if fmt == "bytes" and number:
        return _human_bytes(value)
    if fmt in ("gb", "ms") and number:
        return f"{value:.2f}" if fmt == "gb" else f"{value:.1f}"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(format_value(v) for v in value) or "-"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _split(column: str) -> tuple[str, str | None]:
    path, _, fmt = column.partition(":")
    return path, fmt or None


def _table_rows(data: Any) -> list[dict]:
    if isinstance(data, dict):
        return [
            {"name": key, **value} if isinstance(value, dict) else {"name": key, "value": value}
            for key, value in data.items()
        ]
    if isinstance(data, list):
        return [row if isinstance(row, dict) else {"value": row} for row in data]
    return []


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """A table on a terminal; plain aligned text (no ANSI, no truncation) otherwise."""
    if sys.stdout.isatty():
        from rich import box
        from rich.console import Console
        from rich.table import Table

        table = Table(box=box.SIMPLE, header_style="bold", pad_edge=False)
        for header in headers:
            table.add_column(header, overflow="fold")
        for row in rows:
            table.add_row(*row)
        Console().print(table)
        return
    widths = [max([len(h), *(len(r[i]) for r in rows)]) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip())
    for row in rows:
        print("  ".join(v.ljust(widths[i]) for i, v in enumerate(row)).rstrip())


def _render_table(spec: TableSpec, body: Any) -> None:
    rows = _table_rows(_get(body, spec.key))
    if spec.title:
        print(f"{spec.title}:")
    if not rows:
        print(spec.empty)
        return
    split: list[tuple[str, str | None]] = []
    for column in spec.columns or ("*",):
        if column == "*":
            named = {path for path, _ in (_split(c) for c in spec.columns if c != "*")}
            split.extend((key, None) for key in rows[0] if key not in named)
        else:
            split.append(_split(column))
    print_table(
        [path.rsplit(".", 1)[-1] for path, _ in split],
        [[format_value(_get(row, path), fmt) for path, fmt in split] for row in rows],
    )


def _print_tree(value: Any, indent: int = 0) -> None:
    pad = "  " * indent
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict) and item:
                print(f"{pad}{key}:")
                _print_tree(item, indent + 1)
            elif isinstance(item, list) and item and all(isinstance(i, dict) for i in item):
                print(f"{pad}{key}:")
                for entry in item:
                    print(f"{pad}  - {format_value(entry)}")
            else:
                print(f"{pad}{key}: {format_value(item)}")
    elif isinstance(value, list):
        for item in value:
            print(f"{pad}- {format_value(item)}")
    else:
        print(f"{pad}{format_value(value)}")


class _Fields(dict):
    def __missing__(self, key: str) -> str:
        return "-"


def render(spec: RenderSpec, body: Any) -> None:
    """Print ``body`` the way ``spec`` says."""
    if spec.is_default:
        _print_tree(body)
        return
    if spec.message:
        fields = _Fields(
            {k: format_value(v) for k, v in body.items()} if isinstance(body, dict) else {}
        )
        print(spec.message.format_map(fields))
    for column in spec.fields:
        path, fmt = _split(column)
        value = _get(body, path)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, dict):
            print(f"{path}:")
            _print_tree(value, 1)
        else:
            print(f"{path}: {format_value(value, fmt)}")
    for index, table in enumerate(spec.tables):
        if index or spec.fields or spec.message:
            print()
        _render_table(table, body)
    if spec.lines:
        for line in _get(body, spec.lines) or []:
            print(line)
    if spec.footer and isinstance(body, dict):
        try:
            text = spec.footer.format_map(body)
        except (KeyError, IndexError, TypeError, ValueError):
            text = None  # a body without the footer's fields
        if text is not None:
            print()
            print(text)


def emit_result(op: OperationSpec, payload: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        render(op.render, payload)


# ---------------------------------------------------------------------------
# Typer command synthesis
# ---------------------------------------------------------------------------


def _choice_enum(op_id: str, param: ParamSpec) -> type[Enum]:
    assert param.choices is not None
    members = {c.replace("-", "_"): c for c in param.choices}
    return Enum(f"_{op_id}_{param.name}_Choice", members, type=str)


_PY_TYPES: dict[str, Any] = {"str": str, "duration": str, "int": int, "float": float}


def _typer_parameter_for(op_id: str, param: ParamSpec) -> inspect.Parameter:
    """One typer argument or option mirroring ``param``."""
    base: Any = _choice_enum(op_id, param) if param.choices else _PY_TYPES.get(param.kind, bool)
    default: Any = param.default
    if param.choices and default is not None:
        default = base(default)
    extra: dict[str, Any] = {"help": param.description}
    if param.kind in ("int", "float"):
        if param.minimum is not None:
            extra["min"] = param.minimum
        if param.maximum is not None:
            extra["max"] = param.maximum
    if param.cli_positional:
        required = param.location == "path" or param.required
        ann = Annotated[base if required else Optional[base], typer.Argument(**extra)]
        return inspect.Parameter(
            param.name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=inspect.Parameter.empty if required else None, annotation=ann,
        )
    if param.kind == "bool":
        ann = Annotated[bool, typer.Option(param.cli_flag, **extra)]
        return inspect.Parameter(param.name, inspect.Parameter.KEYWORD_ONLY,
                                 default=bool(default), annotation=ann)
    if param.required:
        ann = Annotated[base, typer.Option(param.cli_flag, **extra)]
        return inspect.Parameter(param.name, inspect.Parameter.KEYWORD_ONLY, annotation=ann)
    ann = Annotated[base if default is not None else Optional[base],
                    typer.Option(param.cli_flag, **extra)]
    return inspect.Parameter(param.name, inspect.Parameter.KEYWORD_ONLY,
                             default=default, annotation=ann)


def _option(name: str, default: Any, ann: Any) -> inspect.Parameter:
    return inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default,
                             annotation=ann)


def _signature(op: OperationSpec) -> inspect.Signature:
    ordered = sorted(op.params, key=lambda p: not p.cli_positional)
    params = [_typer_parameter_for(op.operation_id, p) for p in ordered]
    # Optional positional arguments must follow the required ones.
    positional = [p for p in params if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    positional.sort(key=lambda p: p.default is not inspect.Parameter.empty)
    params = positional + [p for p in params if p.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD]
    if op.response_kind == "binary":
        required = op.output_default is None
        params.insert(len(positional), inspect.Parameter(
            "cli_output", inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=inspect.Parameter.empty if required else None,
            annotation=Annotated[
                Path if required else Optional[Path],
                typer.Argument(help="Destination file" + (
                    "." if required else f" (default: ./{op.output_default})."
                )),
            ],
        ))
        params.append(_option("cli_force", False, Annotated[
            bool, typer.Option("--force", help="Overwrite an existing output file.")]))
    if op.offline_capable:
        params.append(_option("cli_offline", False, Annotated[bool, typer.Option(
            "--offline", help="Run locally against local files/stores without contacting a server.")]))
    params.extend([
        _option("cli_server", None, Annotated[Optional[str], typer.Option(
            "--server", help="Muse server base URL (default: MUSE_SERVER / config).")]),
        _option("cli_token", None, Annotated[Optional[str], typer.Option(
            "--token", help="Bearer token (default: MUSE_TOKEN / config).")]),
        _option("cli_timeout", op.timeout, Annotated[float, typer.Option(
            "--timeout", min=0.1,
            help="Seconds to wait for the server (for a job: for the job to finish).")]),
        _option("cli_json", False, Annotated[bool, typer.Option(
            "--json", help="Print the response body unchanged.")]),
    ])
    return inspect.Signature(parameters=params)


def register_projected_command(target_app: typer.Typer, op: OperationSpec) -> None:
    """Register a typer command whose signature mirrors ``op``."""

    def _command(**kwargs: Any) -> None:
        local = {k: kwargs.pop(k) for k in list(kwargs) if k.startswith("cli_")}
        values = {k: (v.value if isinstance(v, Enum) else v) for k, v in kwargs.items()}
        output = local.get("cli_output")
        force = bool(local.get("cli_force", False))
        try:
            if op.response_kind == "binary":
                _check_output(output, op, force)
            code = execute_operation(
                op,
                values,
                server=local.get("cli_server"),
                token=local.get("cli_token"),
                as_json=bool(local.get("cli_json")),
                offline=bool(local.get("cli_offline", False)),
                output=output,
                force=force,
                timeout=local.get("cli_timeout"),
            )
        except json.JSONDecodeError as exc:
            typer.echo(f"error: invalid JSON response from server: {exc}", err=True)
            raise typer.Exit(1) from exc
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        raise typer.Exit(code)

    _command.__name__ = op.operation_id
    doc = f"{op.summary}.\n\n{op.description}\n\nSends `{op.method} {op.path}`."
    _command.__doc__ = doc
    # The app renders help as rich markup; keep literal brackets (museq[server]).
    doc = doc.replace("[", "\\[")
    _command.__signature__ = _signature(op)  # type: ignore[attr-defined]
    target_app.command(name=op.cli_path[-1], help=doc)(_command)


def all_operations() -> tuple[OperationSpec, ...]:
    from muse.admin.spec import ADMIN_OPS
    from muse.observability.spec import OBSERVABILITY_OPS

    return OBSERVABILITY_OPS + ADMIN_OPS


def install_projected_cli(
    root_app: typer.Typer, groups: dict[str, typer.Typer],
) -> None:
    """Attach one command per operation row to the root app or its group."""
    for op in all_operations():
        if len(op.cli_path) == 1:
            register_projected_command(root_app, op)
        else:
            register_projected_command(groups[op.cli_path[0]], op)
