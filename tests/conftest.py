"""Suite-wide guards against host-state mutation from editable installs."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_host_configuration(tmp_path, monkeypatch):
    """Keep editable-install tests from reading or mutating operator state."""
    from muse.core import config
    from muse.core.catalog import (
        _reset_known_models_cache,
        _reset_read_catalog_cache,
    )

    monkeypatch.setenv("MUSE_CATALOG_DIR", str(tmp_path / "catalog"))
    monkeypatch.setenv("MUSE_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("MUSE_STORAGE_AUTO_PRUNE_BEFORE_PULL", "0")
    config.reset_config()
    _reset_known_models_cache()
    _reset_read_catalog_cache()
    yield
    config.reset_config()
    _reset_known_models_cache()
    _reset_read_catalog_cache()


def pytest_configure(config):
    """Refuse ``MUSE_TEST_DARWIN_PROCESS_SEMANTICS=1`` where it cannot run,
    instead of letting every test skip."""
    from tests import darwin_process_semantics

    if (
        darwin_process_semantics.globally_enabled()
        and not darwin_process_semantics.supported()
    ):
        raise pytest.UsageError(
            f"{darwin_process_semantics.ENV_VAR}=1 emulates macOS process "
            "semantics from Linux /proc and cannot run on this host; unset it "
            "(on macOS the real semantics already apply)."
        )


@pytest.fixture(autouse=True)
def _darwin_process_semantics_everywhere(monkeypatch):
    """``MUSE_TEST_DARWIN_PROCESS_SEMANTICS=1``: run the suite with macOS's
    zombie rules for ``killpg`` / ``getpgid`` (see
    ``tests/darwin_process_semantics.py``). ``pytest_configure`` has already
    refused an unsupported host."""
    from tests import darwin_process_semantics

    if darwin_process_semantics.globally_enabled():
        darwin_process_semantics.install(monkeypatch)
    yield


class NetworkBlockedError(OSError):
    """A test tried to reach a non-loopback host."""


import socket as _socket  # noqa: E402


class DnsBlockedError(_socket.gaierror):
    """A test tried to resolve a non-loopback host name."""


@pytest.fixture(autouse=True)
def _block_external_network(monkeypatch):
    """No test reaches the Hugging Face Hub or any other remote host.

    Loopback and Unix sockets stay open for in-process servers. The opt-in
    integration suite (MUSE_REMOTE_SERVER set) is exempt. A blocked connect
    raises immediately, so an unmocked Hub call fails loudly instead of
    silently downloading.
    """
    import ipaddress
    import os
    import socket

    if os.environ.get("MUSE_REMOTE_SERVER"):
        return

    def _allowed(sock, address) -> bool:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return True
        host = address[0] if isinstance(address, tuple) else address
        if host in ("localhost", ""):
            return True
        try:
            return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
        except ValueError:
            return False

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def connect(sock, address):
        if not _allowed(sock, address):
            raise NetworkBlockedError(f"tests may not connect to {address!r}")
        return real_connect(sock, address)

    def connect_ex(sock, address):
        if not _allowed(sock, address):
            raise NetworkBlockedError(f"tests may not connect to {address!r}")
        return real_connect_ex(sock, address)

    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):
        # DNS is network too: only loopback names and IP literals resolve.
        name = host.decode() if isinstance(host, bytes) else host
        if name in (None, "", "localhost") or _is_ip_literal(name):
            return real_getaddrinfo(host, *args, **kwargs)
        raise DnsBlockedError(socket.EAI_NONAME, f"tests may not resolve {name!r}")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def _is_ip_literal(name: str) -> bool:
    import ipaddress

    try:
        ipaddress.ip_address(name.split("%", 1)[0])
    except ValueError:
        return False
    return True


@pytest.fixture
def admin_server(monkeypatch):
    """A live admin server for the generated CLI; sets MUSE_SERVER and the token.

    See ``tests/admin_server.py``. Subprocesses inherit both variables.
    """
    from muse.admin.jobs import reset_default_store
    from muse.cli_impl import http_projection
    from tests.admin_server import TOKEN, serve_admin

    monkeypatch.setattr(http_projection, "_JOB_POLL_SECONDS", 0.02)
    monkeypatch.setenv("MUSE_ADMIN_TOKEN", TOKEN)
    reset_default_store()
    with serve_admin() as url:
        monkeypatch.setenv("MUSE_SERVER", url)
        yield url
    reset_default_store()
