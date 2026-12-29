"""The operator download is bounded, local to the router, and independent of live SQLite."""
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from fastapi import HTTPException

from muse.observability import snapshot
from muse.observability.events import event_to_row
# Fixtures, used as test parameters (ruff cannot see that).
from tests.observability.test_dashboard_router import (  # noqa: F401
    _isolate_operator_config, client_with_token, client_no_token,
)


def test_closed_telemetry_covers_export(client_no_token):
    assert client_no_token.get("/snapshot.sqlite").status_code == 503


def test_snapshot_download_is_standalone_and_scoped(client_with_token, tmp_path, monkeypatch):
    client = client_with_token
    store = client.state_ref.telemetry_store
    client.state_ref.log_hub.append("voice", "worker-secret")
    now = time.time()
    store.insert_many([
        event_to_row("request", now-90000, model_id="expired"),
        event_to_row("request", now-7200, model_id="m", pool="cpu", status=200, forward_ms=1.0),
        event_to_row("model_evict", now-60, model_id="m", reason="idle_timeout:600s"),
        event_to_row("sample", now-3601),
        event_to_row("sample", now-10),
        event_to_row("sample", now-1),
    ])
    path = "/snapshot.sqlite"
    assert client.get(path).status_code == 401
    headers = {"Authorization": "Bearer t"}
    assert client.get(path+"?query=test", headers=headers).status_code == 400
    r = client.get(path, headers=headers)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/vnd.sqlite3"
    assert b"worker-secret" not in r.content and b"expired" not in r.content
    db_path = tmp_path / "download.sqlite"
    db_path.write_bytes(r.content)
    with closing(sqlite3.connect(db_path.as_uri()+"?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)
        assert db.execute("SELECT pool,forward_ms FROM requests").fetchall() == [("cpu", 1.0)]
        assert db.execute("SELECT COUNT(*) FROM samples").fetchone() == (2,)
        assert db.execute("SELECT COUNT(*) FROM events").fetchone() == (2,)
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        assert metadata["events_truncated"] == metadata["samples_truncated"] == 0
        assert metadata["node"] == "test-node"
    store.insert_many([event_to_row("request", now-1, model_id="m2")])
    assert client.get(path, headers=headers).content == r.content
    conditional = {"If-None-Match": r.headers["etag"]}
    assert client.get(path, headers=conditional).status_code == 401
    assert client.get(path, headers=headers | conditional).status_code == 304
    monkeypatch.setattr(snapshot, "TTL", 0)
    monkeypatch.setattr(snapshot, "MAX_ROWS", 1)
    assert client.get(path, headers=headers).content == r.content
    updated = client.get(path, headers=headers)
    assert updated.headers["etag"] != r.headers["etag"]
    assert b"idle_timeout:600s" not in updated.content
    db_path.write_bytes(updated.content)
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT model_id FROM events").fetchall() == [("m2",)]
        metadata = dict(db.execute("SELECT * FROM metadata"))
        assert metadata["events_truncated"] == metadata["samples_truncated"] == 1


def test_one_builder_serves_concurrent_cache_misses():
    calls = []
    started = threading.Event()
    release = threading.Event()

    def build():
        calls.append(1)
        started.set()
        assert release.wait(3)
        return b"sample"

    cache = snapshot.SnapshotCache(build)
    with ThreadPoolExecutor(6) as pool:
        futures = [pool.submit(cache.download, None) for _ in range(6)]
        assert started.wait(2)
        release.set()
        assert all(f.result().body == b"sample" for f in futures)
    assert len(calls) == 1


def test_stale_readers_can_continue_during_refresh():
    started = threading.Event()
    release = threading.Event()
    cache = snapshot.SnapshotCache(lambda: b"first")
    cache.download(None)
    first = cache.image

    def build():
        started.set()
        assert release.wait(3)
        return b"second"

    cache.build = build
    with ThreadPoolExecutor(1) as pool:
        refresh = pool.submit(cache.refresh, first)
        try:
            assert started.wait(2)
            cache.refresh(first)
            assert cache.download(None).body == b"first"
        finally:
            release.set()
            refresh.result()
    assert cache.download(None).body == b"second"


def test_failed_refresh_preserves_last_complete_export():
    def fail():
        raise sqlite3.OperationalError("offline")

    cache = snapshot.SnapshotCache(fail)
    with pytest.raises(HTTPException) as exc:
        cache.download(None)
    assert exc.value.status_code == 503
    cache.build = lambda: b"good"
    cache.download(None)
    cache.build = fail
    cache.refresh(cache.image)
    assert cache.download(None).body == b"good"


def test_snapshot_exports_request_error_code(client_with_token, tmp_path):
    client = client_with_token
    store = client.state_ref.telemetry_store
    now = time.time()
    store.insert_many([
        event_to_row(
            "request", now - 5, model_id="m", status=503, error_code="queue_timeout",
        ),
    ])
    r = client.get("/snapshot.sqlite", headers={"Authorization": "Bearer t"})
    assert r.status_code == 200
    db_path = tmp_path / "err-snap.sqlite"
    db_path.write_bytes(r.content)
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("SELECT status, error_code FROM requests").fetchall() == [
            (503, "queue_timeout"),
        ]
