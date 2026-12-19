"""Tests for muse.core.llama_server, placement integration, and worker teardown."""
from __future__ import annotations

import io
import os
import stat
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest

from muse.core import config, llama_server, placement
from muse.core.ports import find_free_port
from muse.core.registry import ModalityRegistry


def _make_executable(path: Path, content: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

def test_find_binary_explicit_arg_wins(tmp_path):
    exe = _make_executable(tmp_path / "custom-llama-server")
    assert llama_server.find_llama_server_binary(exe) == exe


def test_find_binary_explicit_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing or not executable"):
        llama_server.find_llama_server_binary(tmp_path / "does-not-exist")


def test_find_binary_explicit_non_executable_raises(tmp_path):
    f = tmp_path / "not-exec"
    f.write_text("data", encoding="utf-8")
    f.chmod(0o644)
    with pytest.raises(FileNotFoundError, match="missing or not executable"):
        llama_server.find_llama_server_binary(f)


def test_find_binary_managed_beats_path(tmp_path, monkeypatch):
    managed = _make_executable(tmp_path / "bin" / llama_server._BINARY_NAME)
    path_bin = _make_executable(tmp_path / "other" / llama_server._BINARY_NAME)
    monkeypatch.delenv("MUSE_LLAMA_SERVER_BINARY", raising=False)
    monkeypatch.setattr(llama_server, "_managed_bin_dir", lambda: tmp_path / "bin")
    monkeypatch.setattr(llama_server.shutil, "which", lambda _name: str(path_bin))
    assert llama_server.find_llama_server_binary() == managed


def test_find_binary_falls_back_to_which(tmp_path, monkeypatch):
    path_bin = _make_executable(tmp_path / "other" / llama_server._BINARY_NAME)
    monkeypatch.delenv("MUSE_LLAMA_SERVER_BINARY", raising=False)
    monkeypatch.setattr(llama_server, "_managed_bin_dir", lambda: tmp_path / "bin")
    monkeypatch.setattr(llama_server.shutil, "which", lambda _name: str(path_bin))
    assert llama_server.find_llama_server_binary() == path_bin


def test_find_binary_returns_none_when_absent(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_LLAMA_SERVER_BINARY", raising=False)
    monkeypatch.setattr(llama_server, "_managed_bin_dir", lambda: tmp_path / "bin")
    monkeypatch.setattr(llama_server.shutil, "which", lambda _name: None)
    assert llama_server.find_llama_server_binary() is None


# ---------------------------------------------------------------------------
# Auto-download & extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("system", "machine", "variant", "expected"),
    [
        ("Linux", "x86_64", "cpu", ["llama-b12728-bin-ubuntu-x64.tar.gz"]),
        (
            "Linux",
            "x86_64",
            "cuda",
            [
                "llama-b12728-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "cudart-llama-b12728-bin-ubuntu-cuda-12.8-x64.tar.gz",
            ],
        ),
        ("Linux", "x86_64", "vulkan", ["llama-b12728-bin-ubuntu-vulkan-x64.tar.gz"]),
        ("Linux", "aarch64", "cpu", ["llama-b12728-bin-ubuntu-arm64.tar.gz"]),
        ("Darwin", "arm64", "metal", ["llama-b12728-bin-macos-arm64.tar.gz"]),
        ("Darwin", "x86_64", "metal", ["llama-b12728-bin-macos-x64.tar.gz"]),
        ("Windows", "AMD64", "cpu", ["llama-b12728-bin-win-cpu-x64.zip"]),
        (
            "Windows",
            "AMD64",
            "cuda",
            [
                "llama-b12728-bin-win-cuda-12.4-x64.zip",
                "cudart-llama-bin-win-cuda-12.4-x64.zip",
            ],
        ),
    ],
)
def test_release_asset_names(system, machine, variant, expected):
    assert (
        llama_server._release_asset_names("b12728", variant, system=system, machine=machine)
        == expected
    )


def _make_tar_gz(entries: list[tuple[str, bytes | None, str | None]]) -> bytes:
    """Build an in-memory .tar.gz with regular files (bytes) and symlinks (linkname)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data, linkname in entries:
            info = tarfile.TarInfo(name=name)
            if linkname is not None:
                info.type = tarfile.SYMTYPE
                info.linkname = linkname
                tf.addfile(info)
            else:
                assert data is not None
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_ensure_binary_downloads_extracts_and_symlinks(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_LLAMA_SERVER_BINARY", raising=False)
    monkeypatch.setattr(llama_server, "_managed_bin_dir", lambda: tmp_path / "bin")
    monkeypatch.setattr(llama_server.shutil, "which", lambda _name: None)
    monkeypatch.setattr(llama_server.platform, "system", lambda: "Linux")
    monkeypatch.setattr(llama_server.platform, "machine", lambda: "x86_64")

    main_tar = _make_tar_gz([
        ("llama-b12728/llama-server", b"#!/bin/sh\necho ok\n", None),
        ("llama-b12728/libllama.so.0.0.12728", b"ELF-shared-lib", None),
        ("llama-b12728/libllama.so.0", None, "libllama.so.0.0.12728"),
        ("llama-b12728/README.md", b"ignored", None),
    ])
    cudart_tar = _make_tar_gz([
        ("cudart/libcudart.so.12.8.0", b"CUDA-RT", None),
        ("cudart/libcudart.so.12", None, "libcudart.so.12.8.0"),
    ])

    payloads = {
        "https://github.com/ggml-org/llama.cpp/releases/download/b12728/llama-b12728-bin-ubuntu-cuda-12.8-x64.tar.gz": main_tar,
        "https://github.com/ggml-org/llama.cpp/releases/download/b12728/cudart-llama-b12728-bin-ubuntu-cuda-12.8-x64.tar.gz": cudart_tar,
    }

    class _FakeStreamResp:
        def __init__(self, data: bytes):
            self._data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self):
            yield self._data[:32]
            yield self._data[32:]

    seen_urls: list[str] = []

    def _fake_stream(method, url, **kwargs):
        seen_urls.append(url)
        return _FakeStreamResp(payloads[url])

    monkeypatch.setattr(llama_server.httpx, "stream", _fake_stream)

    result = llama_server.ensure_llama_server_binary(variant="cuda", release_tag="b12728")
    assert result == tmp_path / "bin" / llama_server._BINARY_NAME
    assert result.is_symlink() or result.is_file()
    assert os.access(result, os.X_OK)
    install_dir = tmp_path / "bin" / "llama-server-b12728-cuda"
    assert (install_dir / "llama-server").is_file()
    assert (install_dir / "libllama.so.0.0.12728").is_file()
    assert (install_dir / "libllama.so.0").is_symlink()
    assert os.readlink(install_dir / "libllama.so.0") == "libllama.so.0.0.12728"
    assert (install_dir / "libcudart.so.12.8.0").is_file()
    assert (install_dir / "libcudart.so.12").is_symlink()
    assert not (install_dir / "README.md").exists()
    assert stat.S_IMODE((install_dir / "llama-server").stat().st_mode) & 0o111
    assert seen_urls == list(payloads.keys())


# ---------------------------------------------------------------------------
# GPU probing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("Available devices:\n  CUDA0: NVIDIA RTX 4090 (24564 MiB)\n", (True, "cuda")),
        ("Available devices:\n  Metal: Apple M3 Max\n", (True, "metal")),
        ("Available devices:\n  Vulkan0: NVIDIA RTX 3060\n", (True, "vulkan")),
        ("Available devices:\n", (False, None)),
        ("Available devices:\n  (none)\n", (False, None)),
        ("Available devices:\n  (none)\nCUDA0: printed after the list\n", (False, None)),
        ("CUDA0 mentioned before the list\nAvailable devices:\n  Vulkan0: AMD\n", (True, "vulkan")),
    ],
)
def test_probe_llama_server_parses_devices(tmp_path, monkeypatch, stdout, expected):
    exe = _make_executable(tmp_path / "llama-server")
    completed = subprocess.CompletedProcess([str(exe), "--list-devices"], 0, stdout, "")
    monkeypatch.setattr(llama_server.subprocess, "run", lambda *a, **kw: completed)
    assert llama_server.probe_llama_server(exe) == expected


# Captured from a CUDA build of b12728 on frodo after its card was removed.
_CUDA_BUILD_WITHOUT_CARD = subprocess.CompletedProcess(
    ["llama-server", "--list-devices"], 0,
    "Available devices:\n  (none)\n",
    "0.00.060.953 E ggml_cuda_init: failed to initialize CUDA: "
    "no CUDA-capable device is detected\n",
)


def test_cuda_build_without_a_card_has_no_gpu(tmp_path, monkeypatch):
    exe = _make_executable(tmp_path / "llama-server")
    monkeypatch.setattr(llama_server.subprocess, "run", lambda *a, **kw: _CUDA_BUILD_WITHOUT_CARD)
    assert llama_server.probe_llama_server(exe) == (False, None)


def test_no_gpu_reading_is_reused_like_a_gpu_reading(tmp_path, monkeypatch):
    exe = _make_executable(tmp_path / "llama-server")
    calls = []

    def run(*a, **kw):
        calls.append(a)
        return _CUDA_BUILD_WITHOUT_CARD

    monkeypatch.setattr(llama_server.subprocess, "run", run)
    for _ in range(5):
        assert llama_server.probe_llama_server(exe) == (False, None)
    assert len(calls) == 1


def test_concurrent_callers_share_one_probe(tmp_path, monkeypatch):
    import threading

    exe = _make_executable(tmp_path / "llama-server")
    calls = []
    release = threading.Event()

    def probe(path, env):
        calls.append(path)
        release.wait(5)
        return "cuda"

    monkeypatch.setattr(llama_server, "_probe_devices", probe)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(llama_server.probe_llama_server(exe)))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    release.set()
    for thread in threads:
        thread.join(5)
    assert results == [(True, "cuda")] * 8
    assert len(calls) == 1


def test_device_probe_reuse_is_bounded_and_retries_failures(tmp_path, monkeypatch):
    exe = _make_executable(tmp_path / "llama-server")
    calls = []
    now = 100.0

    def probe(path, env):
        calls.append(path)
        return None if len(calls) == 1 else "cuda"

    monkeypatch.setattr(llama_server, "_probe_devices", probe)
    monkeypatch.setattr(llama_server.time, "monotonic", lambda: now)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert llama_server.probe_llama_server(exe) == (False, None)
    for _ in range(3):
        assert llama_server.probe_llama_server(exe) == (True, "cuda")
    assert len(calls) == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    llama_server.probe_llama_server(exe)
    assert len(calls) == 3
    exe.write_text("new binary")
    llama_server.probe_llama_server(exe)
    assert len(calls) == 4
    now += llama_server._PROBE_TTL_SECONDS
    llama_server.probe_llama_server(exe)
    assert len(calls) == 5


def test_probe_llama_server_handles_timeout(tmp_path, monkeypatch):
    exe = _make_executable(tmp_path / "llama-server")

    def _timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd=a[0], timeout=5.0)

    monkeypatch.setattr(llama_server.subprocess, "run", _timeout)
    assert llama_server.probe_llama_server(exe) == (False, None)


@pytest.mark.parametrize("failure_mode", ["timeout", "nonzero"])
def test_concurrent_failing_probes_share_one_probe(tmp_path, monkeypatch, failure_mode):
    import threading

    exe = _make_executable(tmp_path / "llama-server")
    calls = []
    barrier = threading.Barrier(8)
    hold = threading.Event()

    def _run(*a, **kw):
        calls.append(a[0])
        # Hold briefly on the first probe so all concurrent waiters coalesce
        # onto the same in-flight Future instead of serializing N timeouts.
        if len(calls) == 1:
            hold.wait(0.15)
        if failure_mode == "timeout":
            raise subprocess.TimeoutExpired(cmd=a[0], timeout=5.0)
        return subprocess.CompletedProcess(a[0], 1, "", "probe failed")

    monkeypatch.setattr(llama_server.subprocess, "run", _run)
    results: list[tuple[bool, str | None]] = []
    results_lock = threading.Lock()

    def _worker():
        barrier.wait(5)
        res = llama_server.probe_llama_server(exe)
        with results_lock:
            results.append(res)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert results == [(False, None)] * 8
    assert len(calls) == 1
    # A later sequential call after the failed flight finishes still retries.
    assert llama_server.probe_llama_server(exe) == (False, None)
    assert len(calls) == 2


def test_probe_and_spawned_server_scrub_sensitive_env(tmp_path, monkeypatch):
    assert config.SENSITIVE_ENV, "expected sensitive env vars to be defined"
    for key in config.SENSITIVE_ENV:
        monkeypatch.setenv(key, f"secret-{key}")
    monkeypatch.setenv("MUSE_TEST_NON_SENSITIVE", "keep-me")

    # 1. probe_llama_server must not leak SENSITIVE_ENV to `llama-server --list-devices`.
    probe_exe = _make_executable(tmp_path / "llama-server")
    captured_probe_env: dict[str, str] = {}

    def _fake_run(*a, **kw):
        captured_probe_env.update(kw["env"])
        return subprocess.CompletedProcess(a[0], 0, "Available devices:\n  (none)\n", "")

    monkeypatch.setattr(llama_server.subprocess, "run", _fake_run)
    assert llama_server.probe_llama_server(probe_exe) == (False, None)
    assert captured_probe_env.get("MUSE_TEST_NON_SENSITIVE") == "keep-me"
    for key in config.SENSITIVE_ENV:
        assert key not in captured_probe_env

    # 2. Spawned LlamaServerProcess must also not inherit SENSITIVE_ENV.
    seen_file = tmp_path / "child_env.txt"
    fake_bin = _make_executable(
        tmp_path / "env-check-llama-server",
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import os, sys
            with open({str(seen_file)!r}, "w", encoding="utf-8") as fh:
                for k in sorted(os.environ):
                    fh.write(f"{{k}}={{os.environ[k]}}\\n")
            sys.exit(1)
            """
        ),
    )
    model_file = tmp_path / "tiny.gguf"
    model_file.write_bytes(b"GGUF")
    proc = llama_server.LlamaServerProcess(
        binary=fake_bin,
        model_path=model_file,
        port=find_free_port(),
        startup_timeout=5.0,
    )
    with pytest.raises(RuntimeError, match="exited before becoming healthy"):
        proc.start()

    child_env = dict(
        line.split("=", 1)
        for line in seen_file.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert child_env.get("MUSE_TEST_NON_SENSITIVE") == "keep-me"
    for key in config.SENSITIVE_ENV:
        assert key not in child_env


# ---------------------------------------------------------------------------
# LlamaServerProcess command building & real subprocess lifecycle
# ---------------------------------------------------------------------------

def test_default_port_avoids_worker_port_range(tmp_path):
    """Auto-assigned llama-server ports must not collide with worker ports (9001..9999)."""
    ports = [
        llama_server.LlamaServerProcess(
            binary=tmp_path / "llama-server",
            model_path=tmp_path / "model.gguf",
        ).port
        for _ in range(5)
    ]
    assert all(not (9001 <= p <= 9999) for p in ports), ports


def test_build_command_flags(tmp_path):
    proc = llama_server.LlamaServerProcess(
        binary=tmp_path / "llama-server",
        model_path=tmp_path / "model.gguf",
        context_length=4096,
        parallel_slots=3,
        n_gpu_layers=32,
        n_threads=6,
        n_threads_batch=12,
        n_batch=512,
        flash_attn="on",
        use_mlock=True,
        type_k="q8_0",
        type_v="q8_0",
        port=9123,
    )
    cmd = proc.build_command()
    assert cmd[:14] == [
        str(tmp_path / "llama-server"),
        "-m", str(tmp_path / "model.gguf"),
        "--host", "127.0.0.1",
        "--port", "9123",
        # Every slot gets the full context: 3 slots x 4096 tokens.
        "--ctx-size", "12288",
        "--parallel", "3",
        "-ngl", "32",
        "--jinja",
    ]
    assert cmd[cmd.index("--flash-attn") + 1] == "on"
    assert "--mlock" in cmd
    assert cmd[cmd.index("-t") + 1] == "6"
    assert cmd[cmd.index("-tb") + 1] == "12"
    assert cmd[cmd.index("-b") + 1] == "512"
    assert cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert cmd[cmd.index("-ctv") + 1] == "q8_0"


def test_build_command_defaults_one_slot_and_embedded_template(tmp_path):
    proc = llama_server.LlamaServerProcess(
        binary=tmp_path / "llama-server",
        model_path=tmp_path / "model.gguf",
        port=9124,
    )
    cmd = proc.build_command()
    assert cmd[cmd.index("--ctx-size") + 1] == "8192"
    assert cmd[cmd.index("--parallel") + 1] == "1"
    # The GGUF's embedded template: no name table, no override, no --no-jinja.
    for flag in ("--chat-template", "--chat-template-file", "--no-jinja",
                 "--flash-attn", "--mlock", "--cont-batching", "--no-cont-batching"):
        assert flag not in cmd


def test_build_command_flash_attn_off_is_emitted(tmp_path):
    proc = llama_server.LlamaServerProcess(
        binary=tmp_path / "llama-server", model_path=tmp_path / "m.gguf",
        flash_attn="off", port=9125,
    )
    cmd = proc.build_command()
    assert cmd[cmd.index("--flash-attn") + 1] == "off"


@pytest.mark.parametrize("kwargs, match", [
    ({"flash_attn": True}, "flash_attn"),
    ({"flash_attn": "yes"}, "flash_attn"),
    ({"parallel_slots": 0}, "parallel_slots"),
    ({"parallel_slots": "4"}, "parallel_slots"),
    ({"context_length": 0}, "context_length"),
])
def test_process_rejects_invalid_options(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        llama_server.LlamaServerProcess(
            binary=tmp_path / "llama-server", model_path=tmp_path / "m.gguf",
            port=9126, **kwargs,
        )


def test_llama_server_process_start_health_and_clean_stop(tmp_path):
    """Spawn a real fake llama-server script, verify 503->200 readiness and clean stop."""
    fake_bin = _make_executable(
        tmp_path / "fake-llama-server",
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import http.server
            import signal
            import socketserver
            import sys

            port = int(sys.argv[sys.argv.index("--port") + 1])
            hits = [0]

            class LocalHTTPServer(http.server.HTTPServer):
                def server_bind(self):
                    socketserver.TCPServer.server_bind(self)
                    self.server_name, self.server_port = self.server_address[:2]

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.path == "/health":
                        hits[0] += 1
                        code = 503 if hits[0] == 1 else 200
                        body = b'{{"status":"ok"}}'
                        self.send_response(code)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        self.send_response(404)
                        self.end_headers()
                def log_message(self, *args):
                    pass

            server = LocalHTTPServer(("127.0.0.1", port), Handler)
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            server.serve_forever()
            """
        ),
    )
    model_file = tmp_path / "tiny.gguf"
    model_file.write_bytes(b"GGUF")

    proc = llama_server.LlamaServerProcess(
        binary=fake_bin,
        model_path=model_file,
        port=find_free_port(),
        startup_timeout=10.0,
    )
    proc.start()
    try:
        assert proc.is_alive() is True
    finally:
        proc.stop(timeout=5.0)
    assert proc.is_alive() is False
    # Idempotent second stop
    proc.stop(timeout=1.0)


def test_llama_server_process_fails_fast_on_early_exit(tmp_path):
    fake_bin = _make_executable(
        tmp_path / "failing-llama-server",
        f"#!{sys.executable}\nimport sys\nsys.stderr.write('bad gguf magic\\n')\nsys.exit(1)\n",
    )
    model_file = tmp_path / "bad.gguf"
    model_file.write_bytes(b"BAD")

    proc = llama_server.LlamaServerProcess(
        binary=fake_bin,
        model_path=model_file,
        port=find_free_port(),
        startup_timeout=5.0,
    )
    with pytest.raises(RuntimeError, match="bad gguf magic"):
        proc.start()
    assert proc.is_alive() is False


# ---------------------------------------------------------------------------
# Placement integration for LlamaServerModel
# ---------------------------------------------------------------------------

def test_placement_recognizes_llama_server_without_python_path(monkeypatch):
    manifest = {
        "model_id": "test-gguf",
        "modality": "chat/completion",
        "backend_path": placement.LLAMA_SERVER_BACKEND,
        "capabilities": {"gguf_file": "m.gguf"},
    }
    assert placement.is_native_gguf(manifest) is True

    monkeypatch.setattr(llama_server, "probe_llama_server", lambda _bin=None: (True, "cuda"))
    res = placement.resolve_model_placement("test-gguf", manifest, entry={})
    assert (res.device, res.pool, res.n_gpu_layers) == ("cuda", "cuda", -1)

    monkeypatch.setattr(llama_server, "probe_llama_server", lambda _bin=None: (True, "metal"))
    res_metal = placement.resolve_model_placement("test-gguf", manifest, entry={})
    assert (res_metal.device, res_metal.pool, res_metal.n_gpu_layers) == ("mps", "cpu", -1)

    monkeypatch.setattr(llama_server, "probe_llama_server", lambda _bin=None: (False, None))
    res_cpu = placement.resolve_model_placement("test-gguf", manifest, entry={})
    assert (res_cpu.device, res_cpu.pool, res_cpu.n_gpu_layers) == ("cpu", "cpu", 0)


def test_placement_cpu_skips_llama_server_probe(monkeypatch):
    manifest = {
        "model_id": "test-gguf",
        "modality": "chat/completion",
        "backend_path": placement.LLAMA_SERVER_BACKEND,
        "capabilities": {"gguf_file": "m.gguf"},
    }

    def _forbidden(_bin=None):
        pytest.fail("probe_llama_server must not run for cpu or n_gpu_layers=0")

    monkeypatch.setattr(llama_server, "probe_llama_server", _forbidden)
    res = placement.resolve_model_placement("test-gguf", manifest, requested="cpu", entry={})
    assert (res.device, res.pool, res.n_gpu_layers) == ("cpu", "cpu", 0)


# ---------------------------------------------------------------------------
# Worker teardown calls backend.close()
# ---------------------------------------------------------------------------

def test_worker_closes_registered_backends_on_shutdown():
    from muse.cli_impl.worker import _close_registry_backends

    reg = ModalityRegistry()
    closed: list[str] = []

    class _ClosableModel:
        model_id = "closable-gguf"

        def close(self):
            closed.append(self.model_id)

    class _PlainModel:
        model_id = "plain-model"

    reg.register("chat/completion", _ClosableModel())
    reg.register("embedding/text", _PlainModel())

    _close_registry_backends(reg)
    assert closed == ["closable-gguf"]
