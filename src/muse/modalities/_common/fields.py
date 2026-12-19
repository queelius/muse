"""Request-field checks shared by the JSON and multipart image routes.

Pydantic validates JSON bodies, but multipart Form fields arrive as plain
parameters, so routes like /v1/images/edits, /variations and /upscale
check them by hand. These helpers keep the ranges and messages of those
checks identical to their JSON twins: each raises ``FieldError``, which
``field_error_response`` turns into a 400 ``invalid_parameter``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

MAX_SEED = 2**63 - 1
_WXH_RE = re.compile(r"^(\d+)x(\d+)$")


class FieldError(ValueError):
    """A request field is out of range or malformed."""


def field_error_response(exc: FieldError):
    from muse.core.errors import error_response

    return error_response(400, "invalid_parameter", str(exc))


def check_range(name: str, value: Any, lo: float, hi: float) -> None:
    """``lo <= value <= hi`` unless ``value`` is None."""
    if value is not None and not lo <= value <= hi:
        raise FieldError(f"{name} must be in [{lo}, {hi}]")


def check_length(name: str, value: str | None, lo: int, hi: int) -> None:
    """``lo <= len(value) <= hi`` unless ``value`` is None."""
    if value is not None and not lo <= len(value) <= hi:
        raise FieldError(f"{name} must be {lo} to {hi} characters")


def check_choice(name: str, value: Any, choices: Iterable[Any]) -> None:
    options = list(choices)
    if value not in options:
        raise FieldError(f"{name} must be one of {options}")


def check_capability_range(
    capabilities: Mapping[str, Any],
    *,
    field: str,
    value: int | float | None,
    model_id: str,
    min_key: str,
    max_key: str,
    unit: str = "",
) -> None:
    """Enforce a model's declared ``min_key`` / ``max_key`` capability bounds.

    No-op when ``value`` is None or the capability key is absent or non-numeric.
    Raises ``FieldError`` naming the model and capability key when out of range.
    """
    if value is None:
        return
    max_v = capabilities.get(max_key)
    if isinstance(max_v, (int, float)) and not isinstance(max_v, bool) and value > max_v:
        raise FieldError(
            f"{field} {value:g}{unit} exceeds model {model_id!r} "
            f"maximum of {max_v:g}{unit} (capabilities.{max_key})"
        )
    min_v = capabilities.get(min_key)
    if isinstance(min_v, (int, float)) and not isinstance(min_v, bool) and value < min_v:
        raise FieldError(
            f"{field} {value:g}{unit} is below model {model_id!r} "
            f"minimum of {min_v:g}{unit} (capabilities.{min_key})"
        )


def parse_bounded_size(
    value: str | list[int] | tuple[int, int], *,
    max_side: int, max_pixels: int, min_side: int = 1,
) -> tuple[int, int]:
    """Validate request dimensions or a model's structured default."""
    if isinstance(value, str):
        match = _WXH_RE.fullmatch(value)
        if match is None:
            raise FieldError(f"size must be 'WIDTHxHEIGHT'; got {value!r}")
        try:
            width, height = map(int, match.groups())
        except ValueError as exc:
            raise FieldError("size dimensions exceed the supported range") from exc
    elif (isinstance(value, (list, tuple)) and len(value) == 2
          and all(type(v) is int for v in value)):
        width, height = value
    else:
        raise FieldError("size must contain integer width and height")
    if width < min_side or height < min_side:
        raise FieldError(
            "size dimensions must be positive" if min_side <= 1
            else f"size dimensions must be at least {min_side}"
        )
    if width > max_side or height > max_side:
        raise FieldError(f"size dimensions must not exceed {max_side}")
    if width * height > max_pixels:
        raise FieldError(f"size must not exceed {max_pixels} pixels per frame")
    return width, height
