"""The operation table's row types: one row per HTTP operation.

Each `OperationSpec` names an HTTP method and path, its typed parameters,
whether it runs as a background job, the auth group it belongs to and how
a terminal renders its result. The server builds its FastAPI route from the
row (`muse.admin.routes`), the CLI builds its typer command from the same
row (`muse.cli_impl.http_projection`), and the auth universe lists the
admin rows (`muse.core.auth`). Stdlib only, so `muse --help` stays fast.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

_DURATION_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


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
    """One parameter, shared by the FastAPI route and the CLI command.

    Path parameters are CLI arguments. Other parameters are CLI options
    unless ``positional`` is set. ``flag`` overrides the option name.
    """

    name: str
    location: Literal["path", "query", "body"]
    kind: Literal["str", "int", "float", "bool", "duration"]
    default: Any = None
    required: bool = False
    description: str = ""
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] | None = None
    positional: bool = False
    flag: str | None = None

    @property
    def cli_flag(self) -> str:
        return self.flag or "--" + self.name.replace("_", "-")

    @property
    def cli_positional(self) -> bool:
        return self.location == "path" or self.positional

    def coerce(self, value: Any, *, text: bool) -> Any:
        """Validate one value; ``text`` means it came from a URL.

        Raises ValueError with a message that names the parameter but
        never echoes the value.
        """
        name = self.name
        if self.kind == "bool":
            if text:
                low = str(value).strip().lower()
                if low in _TRUE:
                    return True
                if low in _FALSE:
                    return False
                raise ValueError(f"`{name}` must be true or false")
            if type(value) is not bool:
                raise ValueError(f"`{name}` must be a boolean")
            return value
        if self.kind in ("int", "float"):
            if text:
                try:
                    number: Any = int(value) if self.kind == "int" else float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"`{name}` must be {_article(self.kind)}") from None
            else:
                ok = isinstance(value, int) if self.kind == "int" else isinstance(value, (int, float))
                if isinstance(value, bool) or not ok:
                    raise ValueError(f"`{name}` must be {_article(self.kind)}")
                number = value
            if self.kind == "float" and not math.isfinite(float(number)):
                raise ValueError(f"`{name}` must be finite")
            if self.minimum is not None and number < self.minimum:
                raise ValueError(f"`{name}` must be >= {self.minimum:g}")
            if self.maximum is not None and number > self.maximum:
                raise ValueError(f"`{name}` must be <= {self.maximum:g}")
            return number
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"`{name}` must be a non-empty string")
        if self.kind == "duration":
            try:
                parse_duration(value)
            except ValueError as exc:
                raise ValueError(f"`{name}`: {exc}") from None
        if self.choices is not None and value not in self.choices:
            raise ValueError(f"`{name}` must be one of {', '.join(self.choices)}")
        return value


def _article(kind: str) -> str:
    return "an integer" if kind == "int" else "a number"


@dataclass(frozen=True)
class TableSpec:
    """A table in a rendered result.

    ``key`` is a dotted path into the response body (``""`` is the body
    itself). A list of objects gives one row each; an object of objects
    gives one row per entry with its key in a ``name`` column. Each column
    is ``path`` or ``path:format`` (formats: utc, gb, ms, bytes). ``*``
    stands for every key of the first row not already listed; no columns
    means ``*`` alone.
    """

    key: str
    columns: tuple[str, ...] = ()
    title: str | None = None
    empty: str = "none"


@dataclass(frozen=True)
class RenderSpec:
    """How a terminal shows a result. ``--json`` ignores it.

    ``message`` is a ``str.format`` template over the body's top-level
    fields. ``fields`` are ``path[:format]`` lines printed as
    ``name: value``. ``lines`` names a list of strings printed verbatim.
    ``footer`` is a ``str.format`` template over the raw body (index nested
    objects as ``{key[sub]}``), printed last. With nothing set, the whole
    body is printed as an indented tree.
    """

    message: str | None = None
    fields: tuple[str, ...] = ()
    tables: tuple[TableSpec, ...] = ()
    lines: str | None = None
    footer: str | None = None

    @property
    def is_default(self) -> bool:
        return not (self.message or self.fields or self.tables or self.lines or self.footer)


@dataclass(frozen=True)
class OperationSpec:
    """One HTTP operation, projected to a FastAPI route and a CLI command.

    ``job`` operations answer 202 with a job id; the CLI follows the job's
    log until it ends. ``privilege`` is the auth group. ``exit_code`` maps
    a successful body to the CLI exit status. ``timeout`` is the CLI's
    default HTTP timeout in seconds (for a job, how long it waits).
    ``output_default`` is the default local file for a binary download;
    None makes the file argument required.
    """

    operation_id: str
    cli_path: tuple[str, ...]
    method: Literal["GET", "POST", "PUT", "DELETE"]
    path: str
    summary: str
    description: str
    params: tuple[ParamSpec, ...] = ()
    response_kind: Literal["json", "binary", "stream_or_json"] = "json"
    offline_capable: bool = False
    privilege: Literal["telemetry", "admin"] = "telemetry"
    job: bool = False
    render: RenderSpec = field(default_factory=RenderSpec)
    exit_code: Callable[[Any], int] | None = None
    timeout: float = 30.0
    output_default: str | None = "snapshot.sqlite"

    def param(self, name: str) -> ParamSpec:
        for item in self.params:
            if item.name == name:
                return item
        raise KeyError(f"unknown parameter {name!r} on {self.operation_id}")
