"""Bounded offline diagnostics. Only the current completed export is cached."""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from fastapi import Response
from starlette.background import BackgroundTask

from muse import __version__
from muse.admin.auth import _err

logger = logging.getLogger(__name__)
TTL = 60
MAX_ROWS = 20000
MEDIA = "application/vnd.sqlite3"


def export(source: Path, status: dict) -> bytes:
    """Copy selected fields through a separate read-only connection to the WAL."""
    end = status["generated_at"]
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "snapshot.sqlite"
        with closing(sqlite3.connect(target, uri=True, timeout=0.25)) as db:
            db.execute("PRAGMA page_size=4096")
            db.execute("PRAGMA max_page_count=4096")
            # Remove the overflow row's bytes as well as its logical record.
            db.execute("PRAGMA main.secure_delete=ON")
            db.execute("ATTACH DATABASE ? AS live", (source.absolute().as_uri() + "?mode=ro",))
            db.execute("BEGIN")
            db.execute("""CREATE TABLE models(
                id TEXT PRIMARY KEY, modality TEXT, pool TEXT, memory_gb REAL,
                loaded INTEGER, loading INTEGER, active INTEGER, worker_busy INTEGER,
                queue_depth INTEGER, max_concurrency INTEGER, idle_seconds REAL,
                idle_timeout_seconds REAL, idle_remaining_seconds REAL, last_cold_load_seconds REAL,
                last_forward_ms REAL, unservable_reason TEXT, operator_note TEXT)""")
            fields = [col[1] for col in db.execute("PRAGMA main.table_info(models)")]
            db.executemany(
                f"INSERT INTO models VALUES ({','.join('?' for _ in fields)})",
                [[m["id"] in status["loading"] if k == "loading" else m.get(k) for k in fields]
                 for m in status["models"]],
            )
            db.execute("""CREATE TABLE pools(
                pool TEXT PRIMARY KEY, total_gb REAL, free_gb REAL, budget_gb REAL, headroom_gb REAL,
                reserved_gb REAL, loadable_gb REAL)""")
            db.executemany(
                """INSERT INTO pools VALUES (
                    :pool,:total_gb,:free_gb,:budget_gb,:headroom_gb,:reserved_gb,:loadable_gb)""",
                [dict(pool=pool, **usage) for pool, usage in status["pools"].items()],
            )
            db.execute("""CREATE TABLE events AS
                SELECT ts, type, request_id, model_id, modality, pool, gb, status, error_code, reason,
                       cold_load_seconds, cold, stream, latency_ms, queued_ms, load_ms,
                       forward_ms, peak_vram_gb, evicted_models
                FROM live.events WHERE type <> 'sample' AND ts BETWEEN ? AND ?
                ORDER BY ts DESC, rowid DESC LIMIT ?""", (end-86400, end, MAX_ROWS+1))
            db.execute("""CREATE TABLE samples AS
                SELECT ts, free_ram_gb, free_vram_gb, gpu_used_gb, loaded_count, in_flight_count
                FROM live.events WHERE type='sample' AND ts BETWEEN ? AND ?
                ORDER BY ts DESC, rowid DESC LIMIT ?""", (end-3600, end, MAX_ROWS+1))
            db.execute("CREATE VIEW requests AS SELECT * FROM events WHERE type='request'")
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value)")
            meta = {k: status[k] for k in ("node", "generated_at", "dropped_events", "eviction_policy",
                                           "idle_sweep_interval_seconds")}
            meta.update(service="muse", version=__version__, events_since=end-86400,
                        samples_since=end-3600, memory_unit="GiB", timestamp_unit="Unix seconds")
            for table in ("events", "samples"):
                removed = db.execute(f"DELETE FROM {table} WHERE rowid>?", (MAX_ROWS,))
                meta[table + "_truncated"] = bool(removed.rowcount)
            db.executemany("INSERT INTO metadata VALUES (?,?)", meta.items())
            db.commit()
        return target.read_bytes()


@dataclass(frozen=True)
class Image:
    data: bytes
    etag: str
    built: float


class SnapshotCache:
    """One download shared by callers with the same telemetry access."""
    def __init__(self, build: Callable[[], bytes]):
        self.build = build
        self.lock = threading.Lock()
        self.image: Image | None = None

    def refresh(self, previous: Image | None) -> None:
        if not self.lock.acquire(blocking=previous is None):
            return
        try:
            if self.image is previous:
                data = self.build()
                tag = '"' + hashlib.sha256(data).hexdigest() + '"'
                self.image = Image(data, tag, time.monotonic())
        except Exception:
            logger.exception("Snapshot export failed")
        finally:
            self.lock.release()

    def download(self, etag: str | None) -> Response:
        image = self.image
        if image is None:
            self.refresh(None)
            image = self.image
            if image is None:
                raise _err(503, "snapshot_unavailable", "Snapshot generation failed")
        age = time.monotonic() - image.built
        background = BackgroundTask(self.refresh, image) if age >= TTL else None
        headers = {"ETag": image.etag, "Cache-Control": "private, no-cache",
                   "X-Muse-Snapshot-Age": str(int(age))}
        if etag == image.etag:
            return Response(status_code=304, headers=headers, background=background)
        headers["Content-Disposition"] = 'attachment; filename="snapshot.sqlite"'
        return Response(image.data, media_type=MEDIA, headers=headers, background=background)
