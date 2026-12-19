"""Route helpers that run synchronous model work off the event loop.

- `check_text_batch` / `cap`: the shared batch-size and per-item length
  caps, read live with `config.get_positive` (0 or a bad value falls back
  to the setting's default instead of rejecting every request).
- `offload_call`: runs a synchronous backend call (and optional output
  encoding) in a worker thread via `run_native_offload`, optionally under
  the backend's `_inference_lock`, closing request-owned inputs once
  native work settles. Backend exceptions (including CUDA OOM) propagate
  to `muse.core.server.create_app`'s global handler (503 `cuda_oom` or
  sanitized 500 `internal_error`).
- `produce_each`: the n-results loop that runs inside such a call: each
  result is produced under the lock, encoded outside it, and its images
  are closed as soon as they are encoded, so a failure part-way through
  never strands earlier results.
"""
from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

from fastapi.responses import JSONResponse

from muse.core import config
from muse.core.errors import error_response
from muse.modalities._common.images import close_decoded_images
from muse.modalities._native_offload import run_native_offload


T = TypeVar("T")
E = TypeVar("E")


def cap(key: str) -> Any:
    """A positive cap from the config registry, read per request."""
    return config.get_positive(key)


def _env(key: str) -> str:
    return config.SETTINGS_BY_KEY[key].env


def check_text_batch(
    items: Sequence[str],
    *,
    max_batch_key: str,
    max_chars_key: str,
    field: str = "input",
) -> JSONResponse | None:
    """Return a 400 when `items` exceeds the batch or per-item caps."""
    max_batch = cap(max_batch_key)
    if len(items) > max_batch:
        return error_response(
            400, "invalid_parameter",
            f"{field} batch size {len(items)} exceeds "
            f"{_env(max_batch_key)}={max_batch}",
        )
    max_chars = cap(max_chars_key)
    too_long = next(
        (i for i, s in enumerate(items) if len(s) > max_chars), None,
    )
    if too_long is not None:
        return error_response(
            400, "invalid_parameter",
            f"{field}[{too_long}] exceeds {_env(max_chars_key)}={max_chars}",
        )
    return None



async def offload_call(
    call: Callable[[], T],
    *,
    lock: Any = None,
    inputs: Iterable[Any] = (),
    stop: threading.Event | None = None,
) -> T:
    """Return ``call()`` run in a worker thread; owns and closes ``inputs``.

    ``lock`` (a backend's ``_inference_lock``) is held for the whole call;
    pass None when ``call`` takes it per item (see ``produce_each``).
    ``stop`` is set when the request is cancelled, so a multi-result call
    can skip the results nobody will read.
    """
    owned = list(inputs)

    def _run() -> T:
        if lock is None:
            return call()
        with lock:
            return call()

    abandoned = False
    try:
        return await run_native_offload(
            _run, cleanup_abandoned=lambda _result: close_decoded_images(owned),
        )
    except asyncio.CancelledError:
        abandoned = True
        if stop is not None:
            stop.set()
        raise
    finally:
        if not abandoned:
            close_decoded_images(owned)


def result_images(result: Any) -> list[Any]:
    """The closable images a generation result carries (`image`, `frames`)."""
    images = [getattr(result, "image", None)]
    images.extend(getattr(result, "frames", None) or ())
    return images


def produce_each(
    n: int,
    produce: Callable[[int], Any],
    encode: Callable[[Any], E],
    *,
    lock: Any,
    stop: threading.Event | None = None,
) -> list[E]:
    """``[encode(produce(i)) for i in range(n)]``, closing each result.

    Runs synchronously (inside ``offload_call``). ``produce`` runs under
    ``lock`` per item, so other requests can interleave between items;
    ``encode`` runs outside it. Stops early once ``stop`` is set.
    """
    out: list[E] = []
    for i in range(n):
        if stop is not None and stop.is_set():
            break
        with lock:
            result = produce(i)
        try:
            out.append(encode(result))
        finally:
            close_decoded_images(result_images(result))
    return out


def check_dimensions(model: Any, requested: int | None) -> JSONResponse | None:
    """400 when `dimensions` asks for more than the model's native vector
    length (the runtimes can only truncate, so they would return the
    native length silently). None when the request can be honoured."""
    native = getattr(model, "dimensions", None)
    if requested is None or type(native) is not int or requested <= native:
        return None
    return error_response(
        400, "invalid_parameter",
        f"dimensions={requested} exceeds model {model.model_id!r}'s native "
        f"{native}-dimensional vectors; request {native} or fewer",
    )
