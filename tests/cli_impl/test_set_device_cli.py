"""Tests for the `muse models set-device` CLI verb.

The verb writes a per-model `device_override` into the catalog (operator
knob), overriding the manifest device pin + --device flag at load time
(see catalog.load_backend precedence). It takes effect on the model's next
cold load. The command is a client of POST /v1/admin/models/{id}/device,
served here by the `admin_server` fixture.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from muse.cli import main


@pytest.fixture
def tmp_catalog(tmp_path, monkeypatch, admin_server):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    yield tmp_path


def _pull_bark():
    from muse.core.catalog import pull
    with patch("muse.core.catalog_pull.create_venv"), \
         patch("muse.core.catalog_pull.install_into_venv"), \
         patch("muse.core.catalog_pull.snapshot_download", return_value="/fake/local"), \
         patch("muse.core.catalog_pull.check_system_packages", return_value=[]):
        pull("bark-small")


def test_set_device_writes_override(tmp_catalog, capsys):
    from muse.core.catalog import _read_catalog
    _pull_bark()

    assert main(["models", "set-device", "bark-small", "cuda"]) == 0

    assert _read_catalog()["bark-small"]["device_override"] == "cuda"
    assert "next cold load" in capsys.readouterr().out


def test_set_device_clear_removes_override(tmp_catalog):
    from muse.core.catalog import _read_catalog
    _pull_bark()

    assert main(["models", "set-device", "bark-small", "cuda"]) == 0
    assert main(["models", "set-device", "bark-small", "--clear"]) == 0

    assert "device_override" not in _read_catalog()["bark-small"]


def test_set_device_unknown_model_exits_2(tmp_catalog, capsys):
    """The shipped `muse` binary (muse.cli:main) returns the nonzero exit
    code instead of swallowing it to 0 (standalone_mode=False regression)."""
    assert main(["models", "set-device", "never-pulled-xyz", "cuda"]) == 2
    assert "model_not_found" in capsys.readouterr().err


def test_set_device_no_device_and_no_clear_exits_2(tmp_catalog, capsys):
    """Calling with neither a device nor --clear is a usage error."""
    _pull_bark()
    assert main(["models", "set-device", "bark-small"]) == 2
    assert "exactly one" in capsys.readouterr().err


def test_set_device_rejects_an_unknown_device_before_any_request(tmp_catalog):
    assert main(["models", "set-device", "bark-small", "tpu"]) == 2
