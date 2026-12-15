"""Exercise the operator commands without contacting a real service manager."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not shutil.which("make"), reason="requires make")


@pytest.fixture
def make(tmp_path):
    for name in ("systemctl", "curl"):
        stub = tmp_path / name
        stub.write_text('#!/bin/sh\necho "$@" >> "$HOME/calls"\n')
        stub.chmod(0o755)
    env = dict(HOME=str(tmp_path), PATH=f"{tmp_path}:{os.environ['PATH']}",
               PYTHONPATH=str(ROOT / "src"), MUSE_CONFIG=str(tmp_path / "custom.yaml"))

    def run(*args, ok=True, extra_env=None):
        run_env = {**env, **(extra_env or {})}
        result = subprocess.run(
            ["make", f"PYTHON={sys.executable}", *args], cwd=ROOT, env=run_env,
            capture_output=True, text=True, timeout=30,
        )
        assert (result.returncode == 0) == ok, result.stdout + result.stderr
        return result.stdout + result.stderr
    return run


def test_service_lifecycle(make, tmp_path):
    unit = tmp_path / ".config/systemd/user/muse-local.service"
    calls = tmp_path / "calls"
    assert "make service-install" in make("start", ok=False)
    assert not unit.exists()
    assert "8000" in make("config")
    assert not (tmp_path / "custom.yaml").exists()

    make("config", "HOST=127.0.0.1", "PORT=8100")
    make("service-install")
    original = unit.read_text()
    assert " -m muse.cli serve\n" in original
    assert str(tmp_path / "custom.yaml") in original
    assert "--user enable muse-local.service" in calls.read_text()
    assert "--user start" not in calls.read_text()
    make("start")
    make("config", "PORT=8101")
    make("restart")
    assert unit.read_text() == original
    assert "http://127.0.0.1:8101/health" in calls.read_text()
    make("stop")
    make("service-remove")
    assert "--user disable --now muse-local.service" in calls.read_text()
    assert not unit.exists()
    assert yaml.safe_load((tmp_path / "custom.yaml").read_text())["server"] == {
        "host": "127.0.0.1", "port": 8101,
    }


def test_bad_port_does_not_save_partial_config(make, tmp_path):
    make("config", "HOST=127.0.0.1", "PORT=70000", ok=False)
    assert not (tmp_path / "custom.yaml").exists()


def test_start_dev_stays_in_foreground(make, tmp_path):
    command = make("-n", "start-dev", "PORT=8200")
    assert "--log-level DEBUG serve" in command
    assert "127.0.0.1" in command and "8200" in command
    assert "systemctl" not in command
    assert not (tmp_path / ".config").exists()


def test_probe_port_override_is_temporary(make, tmp_path):
    make("llms", "PORT=8200")
    make("llms")
    make("llms", extra_env={"PORT": "9999"})
    assert (tmp_path / "calls").read_text().splitlines() == [
        "-fsS http://127.0.0.1:8200/llms.txt",
        "-fsS http://127.0.0.1:8000/llms.txt",
        "-fsS http://127.0.0.1:8000/llms.txt",
    ]


def test_update_requires_installed_service(make):
    assert "make service-install" in make("update", ok=False)


def test_service_commands_leave_unrelated_units_alone(make, tmp_path):
    unit = tmp_path / ".config/systemd/user/muse-local.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\nExecStart=/bin/true\n")
    for action in ("service-install", "service-remove"):
        make(action, ok=False)
        assert unit.read_text() == "[Service]\nExecStart=/bin/true\n"
        assert not (tmp_path / "calls").exists()
    unit.unlink()
    target = tmp_path / "missing"
    unit.symlink_to(target)
    make("service-install", ok=False)
    assert not target.exists()


def test_existing_service_flags_need_reinstall(make, tmp_path):
    unit = tmp_path / ".config/systemd/user/muse-local.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\nExecStart=/bin/python3 -m muse.cli serve --host 0.0.0.0 --port 8000\n")
    assert "make service-install" in make("config", "PORT=8080")
    assert "--port 8000" in unit.read_text()
    make("service-install")
    assert "--port" not in unit.read_text()
    assert "PORT=8080" in make("config")
