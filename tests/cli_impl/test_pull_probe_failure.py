"""A failed post-pull probe fails `muse pull` and leaves the model disabled.

Regression for the 2026-10-18 install audit: the CLI ignored the probe's
return code, so a model that could not load or run inference still pulled
with exit 0 and `enabled: true`. The pull runs as a server job (the
`admin_server` fixture serves it from this process); the CLI streams the
job log and exits with the job's status.
"""
import json
from unittest.mock import patch

import pytest

import muse.cli_impl.probe as probe_mod
import muse.core.catalog as catalog
from muse.cli import main
from muse.core.catalog import (
    _read_catalog,
    _reset_known_models_cache,
    _reset_read_catalog_cache,
)


@pytest.fixture(autouse=True)
def tmp_catalog(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    _reset_read_catalog_cache()
    _reset_known_models_cache()
    yield tmp_path
    _reset_read_catalog_cache()
    _reset_known_models_cache()


def _fake_pull(tmp_path, model_id="m1"):
    def _pull(identifier, **kw):
        data = {model_id: {"local_dir": str(tmp_path / "w"), "enabled": True}}
        (tmp_path / "catalog.json").write_text(json.dumps(data))
        _reset_read_catalog_cache()
        return model_id
    return _pull


class _Result:
    def __init__(self, exit_code, output):
        self.exit_code = exit_code
        self.output = output


@pytest.fixture
def _server(admin_server):
    return admin_server


def _run(monkeypatch, tmp_path, probe_rc=None, probe_exc=None, args=("pull", "hf://o/m1")):
    monkeypatch.setattr(catalog, "pull", _fake_pull(tmp_path))
    calls = []

    def _probe(*, model_id, **kw):
        calls.append(model_id)
        if probe_exc is not None:
            raise probe_exc
        return probe_rc, None

    monkeypatch.setattr(probe_mod, "run_probe", _probe)
    capsys = _CAPSYS[-1]
    capsys.readouterr()
    rc = main(list(args))
    out = capsys.readouterr()
    _reset_read_catalog_cache()
    return _Result(rc, out.out + out.err), calls


_CAPSYS: list = []


@pytest.fixture(autouse=True)
def _capture(capsys, _server):
    _CAPSYS.append(capsys)
    yield
    _CAPSYS.pop()


def test_failed_probe_exits_nonzero_and_disables(monkeypatch, tmp_catalog):
    result, calls = _run(monkeypatch, tmp_catalog, probe_rc=2)

    assert result.exit_code == 1
    assert calls == ["m1"]
    entry = _read_catalog()["m1"]
    assert entry["enabled"] is False
    assert entry["local_dir"]  # weights kept for a retry without re-download
    assert "muse models probe m1" in result.output
    assert "muse models enable m1" in result.output
    assert "--no-probe" in result.output


def test_probe_internal_error_also_fails_the_pull(monkeypatch, tmp_catalog):
    result, _ = _run(monkeypatch, tmp_catalog, probe_exc=RuntimeError("boom"))

    assert result.exit_code == 1
    assert _read_catalog()["m1"]["enabled"] is False
    assert "boom" in result.output


def test_successful_probe_keeps_model_enabled(monkeypatch, tmp_catalog):
    result, calls = _run(monkeypatch, tmp_catalog, probe_rc=0)

    assert result.exit_code == 0, result.output
    assert calls == ["m1"]
    assert _read_catalog()["m1"]["enabled"] is True


def test_no_probe_skips_and_keeps_model_enabled(monkeypatch, tmp_catalog):
    result, calls = _run(
        monkeypatch, tmp_catalog, probe_rc=2, args=("pull", "hf://o/m1", "--no-probe"),
    )

    assert result.exit_code == 0, result.output
    assert calls == []
    assert _read_catalog()["m1"]["enabled"] is True


def test_pull_returns_the_installed_id_for_a_bundled_model(tmp_catalog):
    with patch("muse.core.catalog_pull.create_venv"), \
         patch("muse.core.catalog_pull.install_into_venv"), \
         patch("muse.core.catalog_pull.snapshot_download", return_value="/fake"), \
         patch("muse.core.catalog_pull.check_system_packages", return_value=[]):
        assert catalog.pull("kokoro-82m") == "kokoro-82m"


def test_admin_pull_job_records_the_failure(monkeypatch, tmp_catalog):
    """The job itself, as `GET /v1/admin/jobs/{id}` reports it, is failed
    with the probe error, so any API client (not just the CLI) sees it."""
    from muse.admin.jobs import JobStore, run_job
    from muse.admin.manage import pull

    monkeypatch.setattr(catalog, "pull", _fake_pull(tmp_catalog))
    monkeypatch.setattr(probe_mod, "run_probe", lambda **_: (2, None))
    store = JobStore()
    job = store.create("pull", "hf://o/m1")
    run_job(store, job, pull, identifier="hf://o/m1")

    assert job.state == "failed"
    assert "failed its post-pull probe" in job.error
    assert job.result["returncode"] == 1
