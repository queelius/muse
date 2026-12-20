"""Task 5: server/supervisor/paths/fetch/admin config-registry integration.

Covers the behavior-wiring half of the migration (not just "does
config.get replace os.environ.get", which is exercised implicitly by
every existing env-var test at each migrated call site):

  - LoadDirector budgets/headroom actually flow from config (the
    doc-drift fix: MUSE_GPU_BUDGET_GB / MUSE_CPU_BUDGET_GB /
    MUSE_GPU_HEADROOM_GB / MUSE_CPU_HEADROOM_GB were documented but
    never read).
  - The idle-timeout default flip (None -> 600.0).
  - The new server.device knob and its precedence (--device flag >
    MUSE_DEVICE > "auto" default).
"""
from __future__ import annotations

import pytest

from muse.core import config as cfg


@pytest.fixture(autouse=True)
def _reset(monkeypatch, tmp_path):
    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path))
    monkeypatch.delenv("MUSE_CONFIG", raising=False)
    cfg.reset_config()
    yield
    cfg.reset_config()


class TestLoadDirectorBudgetsAndHeadroom:
    """The v0.5x doc-drift fix: supervisor.py's sole LoadDirector
    construction site now reads the four budget/headroom knobs from
    config instead of leaving them at the LoadDirector's hardcoded
    (None, None, 1.0, 2.0) defaults."""

    @pytest.mark.parametrize("raw,expected", [
        (None, "lru"), (" Fewest ", "fewest"), ("unknown", "lru"),
    ])
    def test_eviction_policy(self, monkeypatch, raw, expected):
        from muse.cli_impl.supervisor import build_load_director

        if raw is None:
            monkeypatch.delenv("MUSE_EVICTION_POLICY", raising=False)
        else:
            monkeypatch.setenv("MUSE_EVICTION_POLICY", raw)
        cfg.reset_config()
        director = build_load_director(
            enable_fn=lambda mid: 9001, disable_fn=lambda mid: None, memory_probe=object(),
        )
        assert director.eviction_policy == expected

    def test_director_gets_headroom_from_config(self, monkeypatch):
        monkeypatch.setenv("MUSE_GPU_HEADROOM_GB", "3.0")
        cfg.reset_config()
        from muse.cli_impl import supervisor

        director = supervisor.build_load_director(
            enable_fn=lambda model_id: 9001,
            disable_fn=lambda model_id: None,
            memory_probe=object(),
        )
        assert director.gpu_headroom_gb == 3.0

    def test_director_cpu_headroom_from_config(self, monkeypatch):
        monkeypatch.setenv("MUSE_CPU_HEADROOM_GB", "5.5")
        cfg.reset_config()
        from muse.cli_impl import supervisor

        director = supervisor.build_load_director(
            enable_fn=lambda model_id: 9001,
            disable_fn=lambda model_id: None,
            memory_probe=object(),
        )
        assert director.cpu_headroom_gb == 5.5

    def test_director_budgets_and_default_headroom_when_unset(self, monkeypatch):
        monkeypatch.delenv("MUSE_GPU_BUDGET_GB", raising=False)
        monkeypatch.delenv("MUSE_CPU_BUDGET_GB", raising=False)
        monkeypatch.delenv("MUSE_GPU_HEADROOM_GB", raising=False)
        monkeypatch.delenv("MUSE_CPU_HEADROOM_GB", raising=False)
        cfg.reset_config()
        from muse.cli_impl import supervisor

        director = supervisor.build_load_director(
            enable_fn=lambda model_id: 9001,
            disable_fn=lambda model_id: None,
            memory_probe=object(),
        )
        # Defaults match today's hardcoded LoadDirector.__init__ values,
        # so a deployment that sets nothing sees identical behavior.
        assert director.gpu_budget_gb is None
        assert director.cpu_budget_gb is None
        assert director.gpu_headroom_gb == 1.0
        assert director.cpu_headroom_gb == 2.0

    def test_director_gpu_budget_from_config(self, monkeypatch):
        monkeypatch.setenv("MUSE_GPU_BUDGET_GB", "8.0")
        cfg.reset_config()
        from muse.cli_impl import supervisor

        director = supervisor.build_load_director(
            enable_fn=lambda model_id: 9001,
            disable_fn=lambda model_id: None,
            memory_probe=object(),
        )
        assert director.gpu_budget_gb == 8.0


class TestIdleTimeoutDefault:
    """server.idle_timeout_seconds now defaults to 600.0 (was None /
    "off"). An operator who wants the old "never idle-evict" behavior
    sets MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS=0 explicitly."""

    def test_default_idle_timeout_is_600(self, monkeypatch):
        monkeypatch.delenv("MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS", raising=False)
        cfg.reset_config()
        assert cfg.get("server.idle_timeout_seconds") == 600.0

    def test_idle_timeout_explicit_zero_is_preserved(self, monkeypatch):
        monkeypatch.setenv("MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS", "0")
        cfg.reset_config()
        assert cfg.get("server.idle_timeout_seconds") == 0.0

    def test_idle_timeout_env_override(self, monkeypatch):
        monkeypatch.setenv("MUSE_DEFAULT_IDLE_TIMEOUT_SECONDS", "120")
        cfg.reset_config()
        assert cfg.get("server.idle_timeout_seconds") == 120.0


class TestServerDeviceResolution:
    """server.device (MUSE_DEVICE) is a new knob. `muse serve --device`
    flips from a hardcoded "auto" default to None ("unset -> consult
    config"); an explicit flag still wins over the env/config value."""

    def test_device_env_used_when_flag_unset(self, monkeypatch):
        monkeypatch.setenv("MUSE_DEVICE", "cuda")
        cfg.reset_config()
        from muse.cli import _resolve_serve_device

        assert _resolve_serve_device(None) == "cuda"

    def test_explicit_flag_beats_env(self, monkeypatch):
        monkeypatch.setenv("MUSE_DEVICE", "cuda")
        cfg.reset_config()
        from muse.cli import Device, _resolve_serve_device

        assert _resolve_serve_device(Device.cpu) == "cpu"

    def test_default_is_auto_when_nothing_set(self, monkeypatch):
        monkeypatch.delenv("MUSE_DEVICE", raising=False)
        cfg.reset_config()
        from muse.cli import _resolve_serve_device

        assert _resolve_serve_device(None) == "auto"


def test_serve_binding_follows_flags_env_file_defaults(monkeypatch):
    from typer.testing import CliRunner
    from muse.cli import app

    calls = []
    monkeypatch.setattr("muse.cli_impl.serve.run_serve", lambda **kw: calls.append(kw))
    monkeypatch.delenv("MUSE_HOST", raising=False)
    monkeypatch.delenv("MUSE_PORT", raising=False)

    def binding(*args):
        result = CliRunner().invoke(app, ["serve", *args])
        assert result.exit_code == 0, result.output
        return calls[-1]["host"], calls[-1]["port"]

    assert binding() == ("127.0.0.1", 8000)
    cfg.set_value("server.host", "0.0.0.0")
    cfg.set_value("server.port", "9080")
    assert binding() == ("0.0.0.0", 9080)
    monkeypatch.setenv("MUSE_HOST", "localhost")
    monkeypatch.setenv("MUSE_PORT", "9081")
    assert binding() == ("localhost", 9081)
    assert binding("--host", "::1", "--port", "9082") == ("::1", 9082)


@pytest.mark.parametrize("key,value", [
    ("server.host", ""), ("server.host", "   "), ("server.port", "0"), ("server.port", "65536"),
])
def test_invalid_binding_is_rejected(key, value):
    with pytest.raises(cfg.ConfigError):
        cfg.set_value(key, value)
    assert not cfg.config_path().exists()


def test_dev_console_keeps_access_status_but_omits_query_and_wire_logs():
    import logging
    from muse.cli import _dev_console

    access = logging.getLogger("uvicorn.access").makeRecord(
        "uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
        ("client", "GET", "/v1/telemetry/logs/music?ticket=sensitive", "1.1", 200), None,
    )
    assert _dev_console(access)
    assert access.getMessage() == 'client - "GET /v1/telemetry/logs/music HTTP/1.1" 200'
    wire = logging.getLogger("httpcore").makeRecord(
        "httpcore", logging.DEBUG, __file__, 1, "wire data", (), None,
    )
    assert not _dev_console(wire)


def test_access_log_filter_strips_the_query_and_keeps_every_record():
    import logging
    from muse.cli import _strip_access_query

    access = logging.getLogger("uvicorn.access").makeRecord(
        "uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
        ("client", "GET", "/v1/telemetry/logs/music?follow=true&ticket=sensitive", "1.1", 200), None,
    )
    assert _strip_access_query(access)
    assert access.getMessage() == 'client - "GET /v1/telemetry/logs/music HTTP/1.1" 200'
    other = logging.getLogger("muse").makeRecord(
        "muse", logging.INFO, __file__, 1, "kept %s", ("as-is?x=1",), None,
    )
    assert _strip_access_query(other)
    assert other.getMessage() == "kept as-is?x=1"
