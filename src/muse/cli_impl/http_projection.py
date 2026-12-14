"""Automatic 1-to-1 HTTP-to-CLI projection for Muse's observability surface.

Every command under `muse status` and `muse telemetry {report,traces,series,
logs,snapshot}` is generated directly from `muse.observability.spec` — the
exact same declarative operation specs that back FastAPI's HTTP routes.
Adding or changing a parameter on the HTTP spec automatically updates the
CLI flags, validation, and OpenAPI schema together.

Offline-capable store operations (`report`, `traces`, `series`) hit the live
HTTP server by default and automatically fall back to local `telemetry.db`
when `--offline` is passed or the default local server is unreachable, returning
the identical JSON wire shape in both modes.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile
import time
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Optional
from urllib.parse import quote

import typer

from muse.cli_impl.telemetry import (
    _downsample,
    _existing_store,
    _fmt_gb,
    _fmt_ms,
    _fmt_utc,
    _print_table,
    _request_name,
)
from muse.observability.events import decode_evicted_models
from muse.observability.spec import (
    OBSERVABILITY_OPS,
    OperationSpec,
    ParamSpec,
    parse_duration,
)

_TARGET_BUCKET_COUNT = 60


def _resolve_server_and_token(
    server: str | None, token: str | None,
) -> tuple[str, str | None, bool]:
    """Return ``(base_url, bearer_token, explicit_server)``."""
    from muse.core import config

    explicit = server is not None
    base = (server or config.get("client.server_url")).rstrip("/")
    raw_token = token if token is not None else config.get("admin.token")
    cleaned = (raw_token or "").strip() or None
    return base, cleaned, explicit


def _auth_headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _build_request_parts(
    op: OperationSpec, values: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Interpolate path parameters and collect non-None query parameters."""
    path = op.path
    query: dict[str, Any] = {}
    for p in op.params:
        val = values.get(p.name)
        if p.location == "path":
            if val is None or not str(val).strip():
                raise ValueError(f"missing required path parameter {p.name!r}")
            path = path.replace("{" + p.name + "}", quote(str(val), safe=""))
        else:
            if val is None:
                continue
            if p.kind == "duration":
                # Validate locally for immediate feedback, then send the exact value.
                parse_duration(val)
            if p.kind == "bool":
                if val:
                    query[p.name] = "true"
            else:
                query[p.name] = val
    return path, query


def _extract_http_error(resp) -> str:
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001
        return f"HTTP {resp.status_code}: {resp.text.strip() or 'request failed'}"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            code = err.get("code", "error")
            msg = err.get("message", "")
            return f"HTTP {resp.status_code} ({code}): {msg}"
        detail = body.get("detail")
        if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
            err = detail["error"]
            return f"HTTP {resp.status_code} ({err.get('code', 'error')}): {err.get('message', '')}"
        if isinstance(detail, str):
            return f"HTTP {resp.status_code}: {detail}"
    return f"HTTP {resp.status_code}: {resp.text.strip() or 'request failed'}"


def _run_offline_operation(op: OperationSpec, values: dict[str, Any]) -> dict[str, Any]:
    """Execute an offline-capable observability op directly against local telemetry.db."""
    if op.operation_id == "telemetry_report":
        seconds = parse_duration(values.get("window") or op.param("window").default)
        with _existing_store() as store:
            rows = (
                store.request_report(since_ts=time.time() - seconds)
                if store is not None else []
            )
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
        return {"window_seconds": seconds, "rows": rows}

    if op.operation_id == "telemetry_traces":
        seconds = parse_duration(values.get("window") or op.param("window").default)
        limit = int(values.get("limit") or op.param("limit").default)
        with _existing_store() as store:
            rows = (
                store.recent_requests(
                    since_ts=time.time() - seconds,
                    limit=limit,
                    model_id=values.get("model"),
                    modality=values.get("modality"),
                    request_id=values.get("request_id"),
                    errors_only=bool(values.get("errors_only", False)),
                )
                if store is not None else []
            )
        for row in rows:
            row["evicted_models"] = decode_evicted_models(row.get("evicted_models"))
            if row.get("cold") is not None:
                row["cold"] = bool(row["cold"])
        return {"window_seconds": seconds, "rows": rows}

    if op.operation_id == "telemetry_series":
        seconds = parse_duration(values.get("window") or op.param("window").default)
        metric = str(values.get("metric") or op.param("metric").default)
        width = int(values.get("width") or _TARGET_BUCKET_COUNT)
        bucket_seconds = max(seconds / max(width, 1), 1.0)
        with _existing_store() as store:
            if store is None:
                data: dict[str, Any] = {
                    "metric": metric,
                    "bucket_seconds": bucket_seconds,
                    "points": [],
                }
            else:
                data = store.series(
                    metric,
                    since_ts=time.time() - seconds,
                    bucket_seconds=bucket_seconds,
                )
        return {"window_seconds": seconds, **data}

    if op.operation_id == "telemetry_profiles":
        from muse.observability.profiles import load_profiles

        return {"profiles": load_profiles(model=values.get("model"))}

    raise ValueError(f"operation {op.operation_id!r} requires a live Muse server")


# ---------------------------------------------------------------------------
# Terminal renderers (human view; `--json` always prints the raw HTTP payload)
# ---------------------------------------------------------------------------

def _render_status(payload: dict[str, Any]) -> None:
    node = payload.get("node") or "?"
    policy = payload.get("eviction_policy") or "?"
    active = payload.get("active", 0)
    waiting = payload.get("waiting", 0)
    loading = payload.get("loading") or []
    dropped = payload.get("dropped_events", 0)
    print(
        f"Node: {node}  policy={policy}  active={active}  waiting={waiting}"
        + (f"  loading={','.join(loading)}" if loading else "")
        + (f"  dropped_events={dropped}" if dropped else "")
    )
    pools = payload.get("pools") or {}
    if pools:
        print("\nPools (GiB):")
        pool_rows = [
            [
                name,
                _fmt_gb(info.get("free_gb")),
                _fmt_gb(info.get("total_gb")),
                _fmt_gb(info.get("loadable_gb")),
                _fmt_gb(info.get("reserved_gb")),
                _fmt_gb(info.get("headroom_gb")),
            ]
            for name, info in pools.items()
        ]
        _print_table(["Pool", "Free", "Total", "Loadable", "Reserved", "Headroom"], pool_rows)

    workers = payload.get("workers") or []
    if workers:
        print("\nWorkers:")
        worker_rows = [
            [
                w.get("port"),
                w.get("pid"),
                w.get("status"),
                f"{w['uptime_seconds']:.0f}s" if isinstance(w.get("uptime_seconds"), (int, float)) else "--",
                w.get("restart_count", 0),
                ", ".join(w.get("models") or ()) or "--",
            ]
            for w in workers
        ]
        _print_table(["Port", "PID", "Status", "Uptime", "Restarts", "Models"], worker_rows)

    models = payload.get("models") or []
    if models:
        print("\nModels:")
        model_rows = [
            [
                m.get("id"),
                m.get("modality") or "--",
                m.get("pool") or "--",
                "yes" if m.get("loaded") else "no",
                _fmt_gb(m.get("memory_gb")),
                m.get("active", 0),
                m.get("queue_depth", 0),
                f"{m['idle_remaining_seconds']:.0f}s"
                if isinstance(m.get("idle_remaining_seconds"), (int, float)) else "--",
                m.get("unservable_reason") or m.get("operator_note") or "--",
            ]
            for m in models
        ]
        _print_table(
            ["Model", "Modality", "Pool", "Loaded", "Mem GB", "Active", "Queue", "Idle rem", "Note / Issue"],
            model_rows,
        )

    recent = payload.get("recent") or []
    if recent:
        print("\nRecent events:")
        recent_rows = [
            [
                _fmt_utc(e.get("ts")),
                e.get("type") or "--",
                e.get("model_id") or "--",
                e.get("status") if e.get("status") is not None else "--",
                _fmt_ms(e.get("latency_ms")),
                e.get("reason") or "--",
            ]
            for e in recent
        ]
        _print_table(["UTC", "Type", "Model", "Status", "Latency ms", "Reason"], recent_rows)


def _render_report(payload: dict[str, Any], values: dict[str, Any]) -> None:
    rows = payload.get("rows") or []
    window = values.get("window") or "24h"
    if not rows:
        print(f"No request traces in the last {window}.")
        return
    table = [
        [
            _request_name(row.get("modality")),
            row.get("model_id"),
            _fmt_ms(row.get("cold_latency_ms")),
            _fmt_ms(row.get("hot_latency_ms")),
            _fmt_gb(row.get("peak_vram_gb")),
            ", ".join(row.get("evicted_models") or ()) or "--",
            row.get("request_count"),
            row.get("basis", "measured"),
        ]
        for row in rows
    ]
    _print_table(
        ["Request", "Model", "Cold ms", "Hot ms", "Peak VRAM GB", "Evicted model", "Samples", "Basis"],
        table,
    )


def _render_traces(payload: dict[str, Any], values: dict[str, Any]) -> None:
    rows = payload.get("rows") or []
    window = values.get("window") or "24h"
    if not rows:
        print(f"No request traces in the last {window}.")
        return
    table = []
    for row in rows:
        state = "cold" if row.get("cold") else "hot" if row.get("cold") is not None else "legacy"
        table.append([
            _fmt_utc(row.get("ts")),
            _request_name(row.get("modality")),
            row.get("model_id"),
            state,
            _fmt_ms(row.get("latency_ms")),
            _fmt_ms(row.get("load_ms")),
            _fmt_ms(row.get("forward_ms")),
            _fmt_ms(row.get("queued_ms")),
            _fmt_gb(row.get("peak_vram_gb")),
            ", ".join(row.get("evicted_models") or ()) or "--",
            row.get("status"),
        ])
    _print_table(
        [
            "UTC", "Request", "Model", "State", "Total ms", "Load ms",
            "Forward ms", "Queue ms", "Peak GB", "Evicted", "Status",
        ],
        table,
    )


def _render_series(payload: dict[str, Any], values: dict[str, Any]) -> None:
    metric = str(payload.get("metric") or values.get("metric") or "vram")
    window = values.get("window") or "1h"
    width = int(values.get("width") or 72)
    points = payload.get("points") or []
    if metric in ("vram", "ram"):
        key_primary = "peak" if metric == "vram" else "free"
        values_list = [
            float(row[key_primary] if row.get(key_primary) is not None else row.get("used"))
            for row in points
            if row.get(key_primary) is not None or row.get("used") is not None
        ]
        if not values_list:
            print(f"No {metric.upper()} samples in the last {window}.")
            return
        values_list = _downsample(values_list, width)
        high = max(values_list)
        scale = high if high > 0 else 1.0
        rows = 10
        label = "GPU working set" if metric == "vram" else "Host RAM free"
        print(f"{label} over {window} (peak {high:.2f} GB)")
        for level in range(rows, 0, -1):
            threshold = scale * level / rows
            line = "".join("#" if v > 0 and v >= threshold else " " for v in values_list)
            print(f"{threshold:7.2f} |{line}")
        print("        +" + "-" * len(values_list))
        print(f"         oldest{' ' * max(1, len(values_list) - 12)}newest")
        return

    if not points:
        print(f"No {metric} samples in the last {window}.")
        return
    keys = [k for k in points[0].keys() if k != "ts"]
    table = [
        [_fmt_utc(row.get("ts")), *[row.get(k) for k in keys]]
        for row in points
    ]
    _print_table(["UTC", *keys], table)


def _render_profiles(payload: dict[str, Any]) -> None:
    profiles = payload.get("profiles") or {}
    rows: list[list[Any]] = []
    for mid, by_pool in sorted(profiles.items()):
        for pool, p in sorted(by_pool.items()):
            cold_ms = p.get("cold_load_ms")
            cold_s = f"{cold_ms / 1000.0:.1f}s" if isinstance(cold_ms, (int, float)) else "--"
            rows.append([
                mid,
                pool,
                cold_s,
                _fmt_ms(p.get("hot_p50_ms") or p.get("hot_latency_ms")),
                _fmt_ms(p.get("hot_p95_ms")),
                _fmt_gb(p.get("actual_vram_gb")),
                _fmt_gb(p.get("peak_vram_gb")),
                p.get("samples", 0),
                p.get("source") or "--",
                "yes" if p.get("stale") else "no",
            ])
    if not rows:
        print("No model profiles recorded yet. Run inference or `muse models probe`.")
        return
    _print_table(
        ["Model", "Pool", "Cold load", "Hot p50 ms", "Hot p95 ms", "VRAM GB", "Peak GB", "Samples", "Source",
         "Stale"],
        rows,
    )
    if any(row[-1] == "yes" for row in rows):
        print("Stale profiles were measured under another muse version, model revision or device pin "
              "(see --json stale_reasons). Re-measure with `muse models probe <id>`.")


def _render_logs(payload: dict[str, Any]) -> None:
    lines = payload.get("lines") or []
    if not lines:
        print(f"No buffered logs for {payload.get('model') or payload.get('log_key')}.")
        return
    for line in lines:
        print(line)
    if payload.get("truncated"):
        print("... (older buffered lines truncated; pass --limit to show more)", file=sys.stderr)


# ---------------------------------------------------------------------------
# Projected execution engine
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
) -> int:
    """Execute one projected OperationSpec against HTTP (or offline store fallback)."""
    path, query = _build_request_parts(op, values)

    if offline:
        if not op.offline_capable:
            typer.echo(f"error: {op.operation_id} requires a live server (cannot use --offline)", err=True)
            return 2
        payload = _run_offline_operation(op, values)
        _emit_result(op, payload, values, as_json=as_json)
        return 0

    base_url, bearer, explicit_server = _resolve_server_and_token(server, token)
    url = f"{base_url}{path}"
    headers = _auth_headers(bearer)

    import logging  # noqa: PLC0415
    import httpx  # noqa: PLC0415

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    # SSE streaming logs (`muse telemetry logs <model> --follow`)
    if op.response_kind == "stream_or_json" and values.get("follow"):
        try:
            with httpx.Client(timeout=None) as client:
                with client.stream(
                    op.method,
                    url,
                    params=query,
                    headers={**headers, "Accept": "text/event-stream"},
                ) as resp:
                    if resp.status_code >= 400:
                        resp.read()
                        typer.echo(f"error: {_extract_http_error(resp)}", err=True)
                        return 1
                    for line in resp.iter_lines():
                        if line.startswith("data:"):
                            print(line[5:].lstrip(" "), flush=True)
        except KeyboardInterrupt:
            return 0
        except httpx.HTTPError as exc:
            typer.echo(f"error: could not stream from {url}: {exc}", err=True)
            return 1
        return 0

    # Binary snapshot download (`muse telemetry snapshot [OUTPUT]`)
    if op.response_kind == "binary":
        target = (output or Path("snapshot.sqlite")).expanduser()
        if target.is_dir():
            raise ValueError(f"output path {target} is a directory")
        if target.exists() and not force:
            raise ValueError(f"refusing to overwrite {target}; pass --force")
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.request(op.method, url, params=query, headers=headers)
        except httpx.HTTPError as exc:
            typer.echo(f"error: could not reach {url}: {exc}", err=True)
            return 1
        if resp.status_code >= 400:
            typer.echo(f"error: {_extract_http_error(resp)}", err=True)
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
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
        age = resp.headers.get("X-Muse-Snapshot-Age", "?")
        if as_json:
            print(json.dumps({
                "path": str(target),
                "bytes": len(resp.content),
                "snapshot_age_seconds": int(age) if age.isdigit() else age,
                "etag": resp.headers.get("ETag"),
            }, indent=2))
        else:
            print(f"Saved snapshot ({len(resp.content)} bytes, age {age}s) to {target}")
        return 0

    # Standard JSON request (with automatic offline fallback for store-backed ops)
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.request(op.method, url, params=query, headers=headers)
    except httpx.ConnectError as exc:
        if op.offline_capable and not explicit_server:
            payload = _run_offline_operation(op, values)
            _emit_result(op, payload, values, as_json=as_json)
            return 0
        typer.echo(f"error: could not connect to {url}: {exc}", err=True)
        return 1
    except httpx.HTTPError as exc:
        typer.echo(f"error: request to {url} failed: {exc}", err=True)
        return 1

    if resp.status_code >= 400:
        typer.echo(f"error: {_extract_http_error(resp)}", err=True)
        return 1

    payload = resp.json()
    _emit_result(op, payload, values, as_json=as_json)
    return 0


def _emit_result(
    op: OperationSpec, payload: dict[str, Any], values: dict[str, Any], *, as_json: bool,
) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    if op.operation_id == "status":
        _render_status(payload)
    elif op.operation_id == "telemetry_report":
        _render_report(payload, values)
    elif op.operation_id == "telemetry_traces":
        _render_traces(payload, values)
    elif op.operation_id == "telemetry_series":
        _render_series(payload, values)
    elif op.operation_id == "telemetry_profiles":
        _render_profiles(payload)
    elif op.operation_id == "telemetry_logs":
        _render_logs(payload)
    else:
        print(json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Native Typer command synthesizer from OperationSpec
# ---------------------------------------------------------------------------

def _choice_enum(op_id: str, param: ParamSpec) -> type[Enum]:
    assert param.choices is not None
    members = {c.replace("-", "_"): c for c in param.choices}
    return Enum(f"_{op_id}_{param.name}_Choice", members, type=str)


def _typer_parameter_for(op_id: str, param: ParamSpec) -> inspect.Parameter:
    if param.location == "path":
        ann = Annotated[str, typer.Argument(help=param.description)]
        return inspect.Parameter(
            param.name,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=ann,
        )
    if param.kind == "bool":
        ann = Annotated[
            bool,
            typer.Option(param.cli_flag, help=param.description),
        ]
        return inspect.Parameter(
            param.name,
            inspect.Parameter.KEYWORD_ONLY,
            default=bool(param.default),
            annotation=ann,
        )
    if param.kind == "int":
        opt_kwargs: dict[str, Any] = {"help": param.description}
        if param.minimum is not None:
            opt_kwargs["min"] = param.minimum
        if param.maximum is not None:
            opt_kwargs["max"] = param.maximum
        base_type: Any = int if param.default is not None else Optional[int]
        ann = Annotated[base_type, typer.Option(param.cli_flag, **opt_kwargs)]
        return inspect.Parameter(
            param.name,
            inspect.Parameter.KEYWORD_ONLY,
            default=param.default,
            annotation=ann,
        )
    if param.choices:
        enum_cls = _choice_enum(op_id, param)
        default_val = enum_cls(param.default) if param.default is not None else None
        base_type = enum_cls if param.default is not None else Optional[enum_cls]
        ann = Annotated[base_type, typer.Option(param.cli_flag, help=param.description)]
        return inspect.Parameter(
            param.name,
            inspect.Parameter.KEYWORD_ONLY,
            default=default_val,
            annotation=ann,
        )
    base_type = str if param.default is not None else Optional[str]
    ann = Annotated[base_type, typer.Option(param.cli_flag, help=param.description)]
    return inspect.Parameter(
        param.name,
        inspect.Parameter.KEYWORD_ONLY,
        default=param.default,
        annotation=ann,
    )


def register_projected_command(target_app: typer.Typer, op: OperationSpec) -> None:
    """Register a Typer command whose signature mirrors ``op`` 1-to-1."""
    sig_params: list[inspect.Parameter] = [
        _typer_parameter_for(op.operation_id, p) for p in op.params
    ]

    if op.operation_id == "telemetry_series":
        sig_params.append(inspect.Parameter(
            "width",
            inspect.Parameter.KEYWORD_ONLY,
            default=72,
            annotation=Annotated[
                int,
                typer.Option("--width", min=10, max=200, help="Terminal graph width for vram/ram series."),
            ],
        ))
    if op.response_kind == "binary":
        sig_params.append(inspect.Parameter(
            "output",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=None,
            annotation=Annotated[
                Optional[Path],
                typer.Argument(help="Destination .sqlite file (default: ./snapshot.sqlite)."),
            ],
        ))
        sig_params.append(inspect.Parameter(
            "force",
            inspect.Parameter.KEYWORD_ONLY,
            default=False,
            annotation=Annotated[
                bool,
                typer.Option("--force", help="Overwrite an existing output file."),
            ],
        ))
    if op.offline_capable:
        sig_params.append(inspect.Parameter(
            "offline",
            inspect.Parameter.KEYWORD_ONLY,
            default=False,
            annotation=Annotated[
                bool,
                typer.Option(
                    "--offline",
                    help="Query the local telemetry SQLite store directly instead of HTTP.",
                ),
            ],
        ))
    sig_params.extend([
        inspect.Parameter(
            "server",
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=Annotated[
                Optional[str],
                typer.Option("--server", help="Muse server base URL (defaults to MUSE_SERVER / config)."),
            ],
        ),
        inspect.Parameter(
            "token",
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=Annotated[
                Optional[str],
                typer.Option("--token", help="Bearer token (defaults to MUSE_ADMIN_TOKEN / config)."),
            ],
        ),
        inspect.Parameter(
            "as_json",
            inspect.Parameter.KEYWORD_ONLY,
            default=False,
            annotation=Annotated[
                bool,
                typer.Option("--json", help="Print the raw HTTP JSON payload."),
            ],
        ),
    ])

    def _command(**kwargs: Any) -> None:
        server = kwargs.pop("server", None)
        token = kwargs.pop("token", None)
        as_json = bool(kwargs.pop("as_json", False))
        offline = bool(kwargs.pop("offline", False))
        output = kwargs.pop("output", None)
        force = bool(kwargs.pop("force", False))
        normalized = {
            k: (v.value if isinstance(v, Enum) else v)
            for k, v in kwargs.items()
        }
        try:
            code = execute_operation(
                op,
                normalized,
                server=server,
                token=token,
                as_json=as_json,
                offline=offline,
                output=output,
                force=force,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        raise typer.Exit(code)

    _command.__name__ = op.operation_id
    _command.__doc__ = f"{op.summary}\n\nProjects `{op.method} {op.path}` 1-to-1."
    _command.__signature__ = inspect.Signature(parameters=sig_params)  # type: ignore[attr-defined]
    target_app.command(name=op.cli_path[-1], help=_command.__doc__)(_command)


def install_projected_cli(root_app: typer.Typer, telemetry_app: typer.Typer) -> None:
    """Attach every projected observability command onto the Typer apps."""
    for op in OBSERVABILITY_OPS:
        if op.cli_path == ("status",):
            register_projected_command(root_app, op)
        elif len(op.cli_path) == 2 and op.cli_path[0] == "telemetry":
            register_projected_command(telemetry_app, op)
