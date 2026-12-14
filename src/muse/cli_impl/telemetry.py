"""The local telemetry store, opened only if it exists.

Used by the server's telemetry admin handlers (`muse.admin.manage`) and by
the CLI's explicit `--offline` reads (`muse.cli_impl.http_projection`).
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

from muse.observability.store import TelemetryStore, default_telemetry_db_path


def telemetry_path() -> Path:
    return default_telemetry_db_path()


@contextlib.contextmanager
def _existing_store() -> Iterator[TelemetryStore | None]:
    path = telemetry_path()
    if not path.is_file():
        yield None
        return
    with TelemetryStore(path) as store:
        yield store
