"""Tests for `muse models probe` via run_probe().

run_probe() is the server-side job body behind POST /v1/admin/models/probe: it validates the model, finds
its venv, spawns the in-venv probe worker via the owned command runner, parses the
JSON record on the last line of stdout, and persists it under
catalog['<id>']['measurements']['<device>'].

These tests stub the owned runner with crafted stdout so we don't actually
spawn anything. The probe-worker's own behavior is covered separately
in test_probe_worker.py.
"""
from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pytest

from muse.cli_impl import probe as _probe
from muse.core.catalog import (
    _read_catalog,
    _reset_known_models_cache,
    _write_catalog,
)


_LINES: list[str] = []
_RECORDS: list[dict | None] = []


def _log() -> str:
    """Everything the probe emitted into its job log in this test."""
    return "\n".join(_LINES)


def run_probe(*, as_json=False, **kwargs):  # noqa: ARG001 - kept for call-site symmetry
    rc, record = _probe.run_probe(emit=_LINES.append, **kwargs)
    _RECORDS.append(record)
    return rc


def run_probe_all(*, as_json=False, **kwargs):  # noqa: ARG001
    rc, _results = _probe.run_probe_all(emit=_LINES.append, **kwargs)
    return rc


@pytest.fixture(autouse=True)
def _reset_log():
    _LINES.clear()
    _RECORDS.clear()
    yield


@pytest.fixture(autouse=True)
def _isolate_catalog_cache():
    _reset_known_models_cache()
    yield
    _reset_known_models_cache()


@pytest.fixture
def tmp_catalog(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    yield tmp_path


def _seed_pulled_entry(tmp_catalog, model_id="kokoro-82m"):
    """Write a fake pulled-entry catalog record so is_pulled returns True."""
    catalog_state = {
        model_id: {
            "pulled_at": "2026-04-28T00:00:00+00:00",
            "hf_repo": "hexgrad/Kokoro-82M",
            "local_dir": str(tmp_catalog / "weights" / model_id),
            "venv_path": str(tmp_catalog / "venvs" / model_id),
            "python_path": str(tmp_catalog / "venvs" / model_id / "bin" / "python"),
            "enabled": True,
        },
    }
    _write_catalog(catalog_state)


def test_run_probe_unknown_model_returns_error(tmp_catalog, capsys):
    rc = run_probe(
        model_id="does-not-exist",
        no_inference=False,
        device=None,
        as_json=False,
    )
    assert rc == 2
    err = _log()
    assert "unknown model" in err
    assert "does-not-exist" in err


def test_run_probe_not_pulled_returns_error(tmp_catalog, capsys):
    """Existing bundled id but not pulled: tell the user to pull."""
    rc = run_probe(
        model_id="kokoro-82m",
        no_inference=False,
        device=None,
        as_json=False,
    )
    assert rc == 2
    err = _log()
    assert "not pulled" in err
    assert "muse pull kokoro-82m" in err


def test_run_probe_missing_venv_path_returns_clean_error(tmp_catalog, capsys):
    """A catalog entry that passes is_pulled (present in catalog.json) but
    lacks venv_path (partial write / hand-edit) must produce a clean error
    message + rc 2, not a raw KeyError traceback (mirrors refresh.py's
    graceful 'skipped: python_path missing' pattern)."""
    catalog_state = {
        "kokoro-82m": {
            "pulled_at": "2026-04-28T00:00:00+00:00",
            "hf_repo": "hexgrad/Kokoro-82M",
            "local_dir": str(tmp_catalog / "weights" / "kokoro-82m"),
            "enabled": True,
            # no venv_path key
        },
    }
    _write_catalog(catalog_state)
    rc = run_probe(
        model_id="kokoro-82m",
        no_inference=False,
        device=None,
        as_json=False,
    )
    assert rc == 2
    err = _log()
    assert "venv_path" in err
    assert "kokoro-82m" in err
    assert "re-pull" in err


def test_run_probe_subprocess_failure_returns_error(tmp_catalog, capsys):
    _seed_pulled_entry(tmp_catalog)
    fake_completed = MagicMock()
    fake_completed.returncode = 7
    fake_completed.stdout = ""
    fake_completed.stderr = "boom"
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )
    assert rc == 7
    err = _log()
    assert "exited 7" in err
    assert "boom" in err


def test_run_probe_cleanup_failure_returns_clean_error(tmp_catalog, capsys):
    from muse.core.owned_command import _OwnedProcessCleanupError

    _seed_pulled_entry(tmp_catalog)
    with patch(
        "muse.cli_impl.probe.run_owned_command",
        side_effect=_OwnedProcessCleanupError("process group remained alive"),
    ):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )

    assert rc == 3
    err = _log()
    assert "cleanup failed" in err
    assert "process group remained alive" in err


def test_run_probe_persists_measurement_to_catalog(tmp_catalog):
    _seed_pulled_entry(tmp_catalog)
    record = {
        "model_id": "kokoro-82m",
        "modality": "audio/speech",
        "device": "cpu",
        "weights_bytes": 500_000_000,
        "peak_bytes": 600_000_000,
        "load_seconds": 1.5,
        "ran_inference": True,
        "shape": "5s synthesis",
        "probed_at": "2026-04-28T00:00:00+00:00",
    }
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = "baseline log\n" + json.dumps(record) + "\n"
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )
    assert rc == 0
    catalog = _read_catalog()
    assert "measurements" in catalog["kokoro-82m"]
    assert "cpu" in catalog["kokoro-82m"]["measurements"]
    persisted = catalog["kokoro-82m"]["measurements"]["cpu"]
    assert persisted["peak_bytes"] == 600_000_000
    assert persisted["shape"] == "5s synthesis"


def _run_probe_with_record(record):
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = json.dumps(record) + "\n"
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        return run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )


def _probe_record(**overrides):
    record = {
        "model_id": "kokoro-82m",
        "modality": "audio/speech",
        "device": "cpu",
        "weights_bytes": 500_000_000,
        "peak_bytes": 900_000_000,
        "load_seconds": 1.5,
        "ran_inference": True,
        "shape": "5s synthesis",
        "probed_at": "2026-04-28T00:00:00+00:00",
    }
    record.update(overrides)
    return record


def test_failed_inference_probe_keeps_the_existing_inference_peak(tmp_catalog):
    _seed_pulled_entry(tmp_catalog)
    assert _run_probe_with_record(_probe_record()) == 0

    failed = _probe_record(
        peak_bytes=500_000_000,
        probed_at="2026-04-29T00:00:00+00:00",
        inference_error="probe output looks degenerate: std=1.0, autocorr=0.0",
    )
    assert _run_probe_with_record(failed) == 6

    persisted = _read_catalog()["kokoro-82m"]["measurements"]["cpu"]
    assert persisted["peak_bytes"] == 900_000_000
    assert "inference_error" not in persisted


def test_failed_inference_probe_records_when_nothing_was_measured(tmp_catalog):
    _seed_pulled_entry(tmp_catalog)
    failed = _probe_record(peak_bytes=500_000_000, inference_error="boom")
    assert _run_probe_with_record(failed) == 6

    persisted = _read_catalog()["kokoro-82m"]["measurements"]["cpu"]
    assert persisted["peak_bytes"] == 500_000_000


def test_failed_inference_probe_replaces_a_smaller_load_only_peak(tmp_catalog):
    _seed_pulled_entry(tmp_catalog)
    assert _run_probe_with_record(
        _probe_record(peak_bytes=400_000_000, ran_inference=False)) == 0

    failed = _probe_record(peak_bytes=500_000_000, inference_error="boom")
    assert _run_probe_with_record(failed) == 6

    persisted = _read_catalog()["kokoro-82m"]["measurements"]["cpu"]
    assert persisted["peak_bytes"] == 500_000_000


def test_run_probe_returns_the_record(tmp_catalog, capsys):
    _seed_pulled_entry(tmp_catalog)
    record = {
        "model_id": "kokoro-82m",
        "device": "cpu",
        "weights_bytes": 1024,
        "peak_bytes": 2048,
        "ran_inference": False,
        "load_seconds": 0.5,
        "probed_at": "2026-04-28T00:00:00+00:00",
    }
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = json.dumps(record)
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=True,
            device=None,
            as_json=True,
        )
    assert rc == 0
    assert _RECORDS[-1]["peak_bytes"] == 2048


def test_run_probe_no_output_returns_error(tmp_catalog, capsys):
    _seed_pulled_entry(tmp_catalog)
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = ""
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )
    assert rc == 4
    err = _log()
    assert "no output" in err


def test_run_probe_non_json_output_returns_error(tmp_catalog, capsys):
    _seed_pulled_entry(tmp_catalog)
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = "not json at all"
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )
    assert rc == 4
    err = _log()
    assert "not JSON" in err


@pytest.mark.parametrize("payload", ["[]", '"text"', "123", "null"])
def test_run_probe_rejects_non_object_json(tmp_catalog, capsys, payload):
    _seed_pulled_entry(tmp_catalog)
    fake_completed = MagicMock(returncode=0, stdout=payload, stderr="")
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )
    assert rc == 4
    assert "not an object" in _log()


def test_run_probe_handles_missing_capture_text(tmp_catalog, capsys):
    _seed_pulled_entry(tmp_catalog)
    fake_completed = MagicMock(returncode=0, stdout=None, stderr=None)
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )
    assert rc == 4
    assert "no output" in _log()


def test_run_probe_reports_stale_python_executable(tmp_catalog, capsys):
    _seed_pulled_entry(tmp_catalog)
    with patch(
        "muse.cli_impl.probe.run_owned_command",
        side_effect=FileNotFoundError("stale python"),
    ):
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )
    assert rc == 3
    assert "could not start probe subprocess" in _log()


def test_run_probe_refuses_live_worker_lease(tmp_catalog, capsys):
    from muse.core.catalog import ModelInUseError

    _seed_pulled_entry(tmp_catalog)
    with patch(
        "muse.cli_impl.probe._model_resource_lease",
        side_effect=ModelInUseError("model 'kokoro-82m' is in use"),
    ), patch("muse.cli_impl.probe.run_owned_command") as runner:
        rc = run_probe(
            model_id="kokoro-82m",
            no_inference=False,
            device=None,
            as_json=False,
        )

    assert rc == 3
    assert "is in use" in _log()
    runner.assert_not_called()


def test_run_probe_passes_no_inference_flag_to_subprocess(tmp_catalog):
    _seed_pulled_entry(tmp_catalog)
    record = {
        "model_id": "kokoro-82m",
        "device": "cpu",
        "weights_bytes": 1,
        "peak_bytes": 1,
        "ran_inference": False,
        "load_seconds": 0.0,
        "probed_at": "2026-04-28T00:00:00+00:00",
    }
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = json.dumps(record)
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed) as mock_run:
        run_probe(
            model_id="kokoro-82m",
            no_inference=True,
            device=None,
            as_json=False,
        )
    cmd = mock_run.call_args.args[0]
    assert "--no-inference" in cmd


def test_run_probe_uses_per_model_venv_python(tmp_catalog):
    _seed_pulled_entry(tmp_catalog)
    record = {
        "model_id": "kokoro-82m", "device": "cpu",
        "weights_bytes": 1, "peak_bytes": 1, "ran_inference": False,
        "load_seconds": 0.0, "probed_at": "2026-04-28T00:00:00+00:00",
    }
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = json.dumps(record)
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed) as mock_run:
        run_probe(
            model_id="kokoro-82m", no_inference=False, device=None, as_json=False,
        )
    cmd = mock_run.call_args.args[0]
    expected_py = str(tmp_catalog / "venvs" / "kokoro-82m" / "bin" / "python")
    assert cmd[0] == expected_py


def test_run_probe_timeout_returns_error(tmp_catalog, capsys):
    _seed_pulled_entry(tmp_catalog)
    import subprocess as sp
    with patch(
        "muse.cli_impl.probe.run_owned_command",
        side_effect=sp.TimeoutExpired(cmd="x", timeout=600),
    ):
        rc = run_probe(
            model_id="kokoro-82m", no_inference=False, device=None, as_json=False,
        )
    assert rc == 3
    err = _log()
    assert "timed out" in err


def test_run_probe_all_with_no_enabled_models_returns_1(tmp_path, monkeypatch, capsys):
    """No enabled+pulled models -> error to stderr, return 1."""
    
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    with patch("muse.cli_impl.probe.known_models", return_value={}):
        rc = run_probe_all(no_inference=False, device=None, as_json=False)
    assert rc == 1
    assert "no enabled" in _log().lower()


def test_run_probe_all_iterates_enabled_models(tmp_path, monkeypatch):
    """run_probe_all should call run_probe for each enabled+pulled model."""
    from muse.core.catalog import CatalogEntry
    
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))

    # Build fake catalog state with 3 models, 2 enabled
    fake_known = {
        "alpha": CatalogEntry("alpha", "audio/speech", "x:Y", "h/r", "", (), (), {}),
        "beta": CatalogEntry("beta", "audio/speech", "x:Y", "h/r", "", (), (), {}),
        "gamma": CatalogEntry("gamma", "audio/speech", "x:Y", "h/r", "", (), (), {}),
    }

    def fake_is_pulled(mid):
        return mid in {"alpha", "beta"}  # gamma not pulled

    fake_catalog_data = {
        "alpha": {"enabled": True},
        "beta": {"enabled": False},  # disabled
    }

    call_log = []
    def fake_run_probe(*, model_id, **kwargs):
        call_log.append(model_id)
        return 0, None

    with patch("muse.cli_impl.probe.known_models", return_value=fake_known), \
         patch("muse.cli_impl.probe.is_pulled", side_effect=fake_is_pulled), \
         patch("muse.cli_impl.probe._read_catalog", return_value=fake_catalog_data), \
         patch("muse.cli_impl.probe.run_probe", side_effect=fake_run_probe):
        rc = run_probe_all(no_inference=False, device=None, as_json=False)

    # Only "alpha" qualifies: pulled AND enabled. beta is pulled but disabled. gamma is not pulled.
    assert call_log == ["alpha"]
    assert rc == 0


def test_run_probe_all_continues_past_individual_failures(tmp_path, monkeypatch, capsys):
    """One probe failing must not abort the loop; final return is 1."""
    from muse.core.catalog import CatalogEntry
    
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))

    fake_known = {
        "alpha": CatalogEntry("alpha", "audio/speech", "x:Y", "h/r", "", (), (), {}),
        "beta": CatalogEntry("beta", "audio/speech", "x:Y", "h/r", "", (), (), {}),
        "gamma": CatalogEntry("gamma", "audio/speech", "x:Y", "h/r", "", (), (), {}),
    }

    fake_catalog_data = {mid: {"enabled": True} for mid in fake_known}

    call_log = []
    def fake_run_probe(*, model_id, **kwargs):
        call_log.append(model_id)
        return (0 if model_id != "beta" else 2), None  # beta fails

    with patch("muse.cli_impl.probe.known_models", return_value=fake_known), \
         patch("muse.cli_impl.probe.is_pulled", return_value=True), \
         patch("muse.cli_impl.probe._read_catalog", return_value=fake_catalog_data), \
         patch("muse.cli_impl.probe.run_probe", side_effect=fake_run_probe):
        rc = run_probe_all(no_inference=False, device=None, as_json=False)

    # All three got tried; only beta failed
    assert call_log == ["alpha", "beta", "gamma"]
    assert rc == 1
    assert "1 failed" in _log().lower() or "failed: beta" in _log().lower()


class TestPynvmlFallback:
    """#330 (v0.57.1): when the venv lacks torch but the resolved device is
    cuda (GGUF split, or any torch-free runtime), the probe must measure
    VRAM via pynvml free-deltas and record device=cuda -- NOT fall back to
    RSS-as-cpu, which mis-pools the model for admission."""

    def test_pynvml_meter_free_delta(self, monkeypatch):
        from muse.cli_impl import probe_worker
        readings = iter([10.0, 7.5, 6.0])  # free GB: baseline, post-load, post-inference
        monkeypatch.setattr(
            probe_worker, "_gpu_free_gb", lambda: next(readings))
        meter = probe_worker.PynvmlVramMeter()
        assert meter.start() is True          # baseline 10.0
        assert meter.delta_bytes() == int(2.5 * 1024**3)   # 10.0 - 7.5
        assert meter.delta_bytes() == int(4.0 * 1024**3)   # 10.0 - 6.0 (monotonic max ok)

    def test_pynvml_meter_unavailable(self, monkeypatch):
        from muse.cli_impl import probe_worker
        monkeypatch.setattr(probe_worker, "_gpu_free_gb", lambda: None)
        meter = probe_worker.PynvmlVramMeter()
        assert meter.start() is False
        assert meter.delta_bytes() == 0

    def test_inference_peak_uses_vram_delta_not_rss(self, monkeypatch):
        # v0.57.3 review finding: in the torch-less cuda branch the
        # _run_inference peak is host RSS. For a split GGUF (CPU-side
        # layers dominate RSS) maxing it in would record tens of GB of
        # host RAM as the model's cuda peak. The VRAM delta must REPLACE
        # the reported peak when the meter is active.
        from muse.cli_impl import probe_worker
        readings = iter([10.0, 8.0, 8.0])  # baseline, post-load, post-inference
        monkeypatch.setattr(
            probe_worker, "_gpu_free_gb", lambda: next(readings))
        meter = probe_worker.PynvmlVramMeter()
        assert meter.start() is True
        weights = meter.delta_bytes()            # 2 GB VRAM
        rss_peak = 20 * 1024**3                  # host RSS: must be ignored
        assert probe_worker._inference_peak_bytes(
            rss_peak, weights, meter) == weights

    def test_inference_peak_without_meter_maxes_reported_and_weights(self):
        from muse.cli_impl import probe_worker
        assert probe_worker._inference_peak_bytes(5, 3, None) == 5
        assert probe_worker._inference_peak_bytes(2, 3, None) == 3


@pytest.mark.parametrize("as_json", [False, True])
def test_run_probe_inference_error_is_a_failure(tmp_catalog, capsys, as_json):
    """A model that loads but cannot run its representative inference
    failed its probe: the worker exits 0 with `inference_error` in the
    record, and run_probe must not report that as success (muse pull
    disables the model on a nonzero probe)."""
    _seed_pulled_entry(tmp_catalog)
    record = {
        "model_id": "kokoro-82m",
        "modality": "audio/speech",
        "device": "cpu",
        "weights_bytes": 500_000_000,
        "peak_bytes": 500_000_000,
        "load_seconds": 1.5,
        "ran_inference": False,
        "inference_error": "RuntimeError: espeak not found",
        "probed_at": "2026-04-28T00:00:00+00:00",
    }
    fake_completed = MagicMock()
    fake_completed.returncode = 0
    fake_completed.stdout = json.dumps(record) + "\n"
    fake_completed.stderr = ""
    with patch("muse.cli_impl.probe.run_owned_command", return_value=fake_completed):
        rc = run_probe(
            model_id="kokoro-82m", no_inference=False, device=None, as_json=as_json,
        )
    assert rc != 0
    assert "inference" in _log()
    # The load measurement is still recorded for diagnosis.
    persisted = _read_catalog()["kokoro-82m"]["measurements"]["cpu"]
    assert persisted["inference_error"] == "RuntimeError: espeak not found"
