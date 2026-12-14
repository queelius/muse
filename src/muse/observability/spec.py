"""Stdlib-only canonical specification for Muse's observability HTTP & CLI surface.

Both the FastAPI observability router (`muse.observability.dashboard`) and the
auto-projected CLI (`muse.cli_impl.http_projection`) bind to these operation
definitions so route paths, parameter names, defaults, choices, and help text
stay 1-to-1 by construction without importing FastAPI during CLI startup.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

_DURATION_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}

SERIES_METRICS: tuple[str, ...] = (
    "vram",
    "ram",
    "latency",
    "request_rate",
    "load_evict",
)


def parse_duration(value: str | int | float) -> float:
    """Parse compact durations (``90s``, ``6h``, ``7d``, ``1w``) or raw positive seconds."""
    if isinstance(value, bool):
        raise ValueError("duration must be positive and finite")
    if isinstance(value, (int, float)):
        result = float(value)
        if not math.isfinite(result) or result <= 0:
            raise ValueError("duration must be positive and finite")
        return result
    raw = str(value).strip().lower()
    if not raw:
        raise ValueError("duration must not be empty")
    unit = raw[-1]
    multiplier = _DURATION_UNITS.get(unit, 1.0)
    number = raw[:-1] if unit in _DURATION_UNITS else raw
    try:
        result = float(number) * multiplier
    except ValueError as exc:
        raise ValueError(
            f"invalid duration {value!r}; use forms like 1h, 24h, 7d, or seconds"
        ) from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError("duration must be positive and finite")
    return result


@dataclass(frozen=True)
class ParamSpec:
    """Single HTTP/CLI parameter shared between FastAPI routes and CLI commands."""

    name: str
    location: Literal["path", "query"]
    kind: Literal["str", "int", "bool", "duration"]
    default: Any = None
    required: bool = False
    description: str = ""
    minimum: int | None = None
    maximum: int | None = None
    choices: tuple[str, ...] | None = None

    @property
    def cli_flag(self) -> str:
        return "--" + self.name.replace("_", "-")


@dataclass(frozen=True)
class OperationSpec:
    """Declarative HTTP operation projected to both FastAPI and CLI."""

    operation_id: str
    cli_path: tuple[str, ...]
    method: Literal["GET", "POST"]
    path: str
    summary: str
    description: str
    params: tuple[ParamSpec, ...] = ()
    response_kind: Literal["json", "binary", "stream_or_json"] = "json"
    offline_capable: bool = False

    def param(self, name: str) -> ParamSpec:
        for item in self.params:
            if item.name == name:
                return item
        raise KeyError(f"unknown parameter {name!r} on {self.operation_id}")


STATUS_OP = OperationSpec(
    operation_id="status",
    cli_path=("status",),
    method="GET",
    path="/status",
    summary="Live server status: models, workers, queues, memory pools, and recent events",
    description=(
        "Live model, worker, and pool inventory. Memory values are in GiB. "
        "Capacity waits are excluded from active counts."
    ),
    params=(
        ParamSpec(
            name="model",
            location="query",
            kind="str",
            default=None,
            description="Scope models, workers, and recent events to one model ID.",
        ),
        ParamSpec(
            name="recent",
            location="query",
            kind="int",
            default=5,
            minimum=0,
            maximum=50,
            description="Latest lifecycle/request events excluding resource samples.",
        ),
    ),
)

TELEMETRY_REPORT_OP = OperationSpec(
    operation_id="telemetry_report",
    cli_path=("telemetry", "report"),
    method="GET",
    path="/v1/telemetry/report",
    summary="Compare cold/hot latency, peak VRAM, and evictions by modality and model",
    description="Aggregated historical request report grouped by modality and model.",
    params=(
        ParamSpec(
            name="window",
            location="query",
            kind="duration",
            default="24h",
            description="Lookback window as a duration (e.g. 1h, 24h, 7d) or seconds.",
        ),
    ),
    offline_capable=True,
)

TELEMETRY_TRACES_OP = OperationSpec(
    operation_id="telemetry_traces",
    cli_path=("telemetry", "traces"),
    method="GET",
    path="/v1/telemetry/traces",
    summary="List individual end-to-end request traces",
    description="Filter completed request traces before limiting. Match X-Muse-Request-Id exactly.",
    params=(
        ParamSpec(
            name="window",
            location="query",
            kind="duration",
            default="24h",
            description="Lookback window as a duration (e.g. 1h, 24h, 7d) or seconds.",
        ),
        ParamSpec(
            name="limit",
            location="query",
            kind="int",
            default=100,
            minimum=1,
            maximum=1000,
            description="Maximum number of traces to return.",
        ),
        ParamSpec(
            name="model",
            location="query",
            kind="str",
            default=None,
            description="Exact model ID filter.",
        ),
        ParamSpec(
            name="modality",
            location="query",
            kind="str",
            default=None,
            description="Exact modality tag filter.",
        ),
        ParamSpec(
            name="request_id",
            location="query",
            kind="str",
            default=None,
            description="Exact X-Muse-Request-Id filter.",
        ),
        ParamSpec(
            name="errors_only",
            location="query",
            kind="bool",
            default=False,
            description="Only recorded HTTP statuses of 400 or above.",
        ),
    ),
    offline_capable=True,
)

TELEMETRY_SERIES_OP = OperationSpec(
    operation_id="telemetry_series",
    cli_path=("telemetry", "series"),
    method="GET",
    path="/v1/telemetry/series",
    summary="Query bucketed telemetry time series (VRAM, RAM, latency, rate, load/evict)",
    description="Bucketed time series over the requested lookback window.",
    params=(
        ParamSpec(
            name="metric",
            location="query",
            kind="str",
            default="vram",
            choices=SERIES_METRICS,
            description="Metric name: vram, ram, latency, request_rate, or load_evict.",
        ),
        ParamSpec(
            name="window",
            location="query",
            kind="duration",
            default="1h",
            description="Lookback window as a duration (e.g. 15m, 1h, 24h) or seconds.",
        ),
    ),
    offline_capable=True,
)

TELEMETRY_LOGS_OP = OperationSpec(
    operation_id="telemetry_logs",
    cli_path=("telemetry", "logs"),
    method="GET",
    path="/v1/telemetry/logs/{model}",
    summary="Read buffered worker logs or stream live output",
    description=(
        "Read the newest buffered worker lines (oldest first) as JSON, or pass "
        "follow=true / Accept: text/event-stream for a live SSE stream. "
        "Colocated models share one worker stream."
    ),
    params=(
        ParamSpec(
            name="model",
            location="path",
            kind="str",
            required=True,
            description="Model ID whose worker log stream to inspect.",
        ),
        ParamSpec(
            name="limit",
            location="query",
            kind="int",
            default=50,
            minimum=1,
            maximum=500,
            description="Maximum buffered lines to return in snapshot mode.",
        ),
        ParamSpec(
            name="follow",
            location="query",
            kind="bool",
            default=False,
            description="Stream live log lines over SSE instead of returning a JSON snapshot.",
        ),
    ),
    response_kind="stream_or_json",
)

TELEMETRY_PROFILES_OP = OperationSpec(
    operation_id="telemetry_profiles",
    cli_path=("telemetry", "profiles"),
    method="GET",
    path="/v1/telemetry/profiles",
    summary="Inspect durable per-model cold/hot latency and VRAM profiles",
    description=(
        "Durable per-model, per-pool performance metadata combining probe "
        "measurements and observed live request traces (retained beyond the "
        "rolling telemetry window). Each profile carries `measured_under` and "
        "`stale`; a stale profile lists `stale_reasons`. `muse models probe <id>` "
        "re-measures."
    ),
    params=(
        ParamSpec(
            name="model",
            location="query",
            kind="str",
            default=None,
            description="Optional exact model ID filter.",
        ),
    ),
    offline_capable=True,
)

TELEMETRY_SNAPSHOT_OP = OperationSpec(
    operation_id="telemetry_snapshot",
    cli_path=("telemetry", "snapshot"),
    method="GET",
    path="/snapshot.sqlite",
    summary="Download cached SQLite snapshot of live status, 24h events, and 1h samples",
    description="Cached SQLite file with model state, 24h of events and 1h of samples. Query locally.",
    params=(),
    response_kind="binary",
)

OBSERVABILITY_OPS: tuple[OperationSpec, ...] = (
    STATUS_OP,
    TELEMETRY_REPORT_OP,
    TELEMETRY_TRACES_OP,
    TELEMETRY_SERIES_OP,
    TELEMETRY_PROFILES_OP,
    TELEMETRY_LOGS_OP,
    TELEMETRY_SNAPSHOT_OP,
)

OBSERVABILITY_OPS_BY_ID: dict[str, OperationSpec] = {
    op.operation_id: op for op in OBSERVABILITY_OPS
}
