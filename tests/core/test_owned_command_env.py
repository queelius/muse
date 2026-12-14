"""Installer subprocesses never receive muse's secrets."""
import sys

from muse.core import owned_command
from muse.core.config import SENSITIVE_ENV


def _child_env_keys(**kwargs):
    result = owned_command.run_owned_command(
        [sys.executable, "-c", "import os; print(chr(10).join(os.environ))"],
        timeout=60, capture_output=True, **kwargs,
    )
    return set(result.stdout.split())


def test_inherited_environment_is_stripped_of_secrets(monkeypatch):
    assert "MUSE_ADMIN_TOKEN" in SENSITIVE_ENV
    for name in SENSITIVE_ENV:
        monkeypatch.setenv(name, "secret-value")
    monkeypatch.setenv("MUSE_TEST_PLAIN", "kept")
    keys = _child_env_keys()
    assert not keys & SENSITIVE_ENV
    assert "MUSE_TEST_PLAIN" in keys


def test_explicit_environment_is_stripped_of_secrets():
    env = {name: "secret-value" for name in SENSITIVE_ENV}
    env["MUSE_TEST_PLAIN"] = "kept"
    keys = _child_env_keys(env=env)
    assert not keys & SENSITIVE_ENV
    assert "MUSE_TEST_PLAIN" in keys
