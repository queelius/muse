"""The telemetry management commands: `muse telemetry db|export|prune`.

They are generated clients of /v1/admin/telemetry/*, served here by the
`admin_server` fixture from this process, so they read this test's
temporary telemetry database. The offline read views (`--offline`) are
covered in tests/observability/test_http_cli_projection.py.
"""
from __future__ import annotations

import csv
import json
import time

import pytest

from muse.cli import main
from muse.core import config
from muse.core.opspec import parse_duration
from muse.observability.events import EVENT_COLUMNS, event_to_row
from muse.observability.store import TelemetryStore


@pytest.fixture(autouse=True)
def _isolated_catalog(tmp_path, monkeypatch, admin_server):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path / "catalog"))
    config.reset_config()
    yield tmp_path / "catalog"
    config.reset_config()


def _seed_store(catalog, rows):
    catalog.mkdir(parents=True, exist_ok=True)
    with TelemetryStore(catalog / "telemetry.db") as store:
        store.insert_many(rows)


@pytest.mark.parametrize("bad", ["", "   ", "0s", "-5m", "nan", "inf", "abc", "1x"])
def test_parse_duration_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_duration(bad)


def test_parse_duration_units():
    assert parse_duration("90s") == 90
    assert parse_duration("2h") == 7200
    assert parse_duration("7d") == 7 * 86400


def test_db_missing_and_populated(capsys, _isolated_catalog):
    assert main(["telemetry", "db", "--json"]) == 0
    missing = json.loads(capsys.readouterr().out)
    assert missing["exists"] is False
    assert missing["first_ts"] is None
    assert missing["last_ts"] is None

    now = time.time()
    _seed_store(_isolated_catalog, [
        event_to_row("request", now - 60.0, model_id="tts", status=200),
        event_to_row("sample", now - 10.0, free_ram_gb=8.0),
    ])
    assert main(["telemetry", "db"]) == 0
    out = capsys.readouterr().out
    assert "exists: yes" in out
    assert "total: 2" in out
    assert "request: 1" in out
    assert "sample: 1" in out
    assert "first_ts: 20" in out  # rendered as a UTC timestamp


def test_export_validates_and_writes_csv_header_even_when_empty(
    tmp_path, capsys, _isolated_catalog,
):
    nested = tmp_path / "never-created" / "out.csv"
    assert main(["telemetry", "export", str(nested), "--format", "yaml"]) == 2
    assert not nested.parent.exists()

    target_dir = tmp_path / "existing-dir"
    target_dir.mkdir()
    assert main(["telemetry", "export", str(target_dir), "--format", "csv"]) == 2
    assert "directory" in capsys.readouterr().err

    empty_csv = tmp_path / "empty.csv"
    assert main(["telemetry", "export", str(empty_csv), "--since", "1h",
                 "--format", "csv"]) == 0
    with empty_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [list(EVENT_COLUMNS)]

    _seed_store(_isolated_catalog, [
        event_to_row("request", time.time() - 5.0, model_id="tts", status=200),
    ])
    populated_csv = tmp_path / "populated.csv"
    assert main(["telemetry", "export", str(populated_csv), "--since", "1h",
                 "--format", "csv"]) == 0
    with populated_csv.open("r", encoding="utf-8", newline="") as handle:
        dict_rows = list(csv.DictReader(handle))
    assert len(dict_rows) == 1
    assert dict_rows[0]["model_id"] == "tts"


def test_export_rejects_a_bad_duration(tmp_path, capsys):
    assert main(["telemetry", "export", str(tmp_path / "x.json"), "--since", "soon"]) == 2


def test_prune_dry_run_and_delete(capsys, _isolated_catalog):
    now = time.time()
    _seed_store(_isolated_catalog, [
        event_to_row("sample", now - 7200.0, free_ram_gb=8.0),
        event_to_row("sample", now - 10.0, free_ram_gb=8.0),
    ])

    assert main(["telemetry", "prune", "--older-than", "1h", "--dry-run"]) == 0
    assert "Would prune 1 events" in capsys.readouterr().out

    assert main(["telemetry", "prune", "--older-than", "1h"]) == 0
    assert "Pruned 1 events" in capsys.readouterr().out

    with TelemetryStore(_isolated_catalog / "telemetry.db") as store:
        assert store.summary_counts()["total"] == 1
