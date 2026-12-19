"""MemoryProbe: pynvml + psutil wrappers, mocked-dep tests.

The module exposes capacity and availability probes:

- ``gpu_free_gb(card) -> float | None``
- ``gpu_total_gb(card) -> float | None``
- ``cpu_free_gb() -> float``
- ``cpu_total_gb() -> float``
- ``init_pynvml() -> bool`` (idempotent)

``pynvml`` is a soft dep, kept behind a deferred-import sentinel so muse
loads on hosts without an NVIDIA driver (AMD GPU, Apple Silicon, CPU-only
CI). Tests patch the sentinels directly, mirroring the pattern used by
``tests/modalities/audio_classification/runtimes/test_hf_audio_classifier.py``.
"""
from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _reset_module_sentinels():
    """Reset module-top sentinels between tests (deferred-imports pattern).

    The sentinel ``pynvml`` and the ``_init_attempted`` / ``_init_ok`` flags
    are module-globals; without resetting them, a test (or test file) that
    flipped them would leak state into the next test.
    """
    import muse.core.memory_probe as mod
    orig = (mod.pynvml, mod._init_attempted, mod._init_ok)
    # Start each test from a never-initialized probe: an earlier test file
    # (e.g. gateway or observability tests) may have run the real init_pynvml,
    # and these tests assume a fresh import.
    (mod.pynvml, mod._init_attempted, mod._init_ok) = (None, False, False)
    yield
    (mod.pynvml, mod._init_attempted, mod._init_ok) = orig


# ---------- cpu_free_gb ----------------------------------------------------

def test_cpu_free_gb_returns_positive_float():
    """psutil-backed; should always succeed on any host that runs the suite."""
    import muse.core.memory_probe as mod
    free = mod.cpu_free_gb()
    assert isinstance(free, float)
    assert free > 0.0


def test_cpu_free_gb_uses_psutil_virtual_memory():
    """Wires through ``psutil.virtual_memory().available`` divided by 1 GiB."""
    import muse.core.memory_probe as mod
    fake_vm = MagicMock()
    fake_vm.available = 8 * (1024 ** 3)  # 8 GiB exact
    # Patch via the deferred-import path: cpu_free_gb does its own
    # `import psutil` inside the function, so we patch the package
    # module directly.
    with patch("psutil.virtual_memory", return_value=fake_vm):
        assert mod.cpu_free_gb() == pytest.approx(8.0)


def test_cpu_total_gb_uses_physical_total_not_available():
    """Permanent fit uses physical capacity, not transient free RAM."""
    import muse.core.memory_probe as mod
    fake_vm = MagicMock()
    fake_vm.available = 3 * (1024 ** 3)
    fake_vm.total = 16 * (1024 ** 3)
    with patch("psutil.virtual_memory", return_value=fake_vm):
        assert mod.cpu_total_gb() == pytest.approx(16.0)


# ---------- init_pynvml ----------------------------------------------------

def test_init_pynvml_returns_true_when_import_and_init_succeed():
    """Happy path: pynvml installed, driver healthy."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    with patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        assert mod.init_pynvml() is True
    fake_pynvml.nvmlInit.assert_called_once()
    assert mod.pynvml is fake_pynvml


def test_init_pynvml_returns_false_when_module_missing():
    """No nvidia-ml-py installed at all -> graceful False."""
    import muse.core.memory_probe as mod
    # Force ImportError by hiding the module from sys.modules.
    with patch.dict("sys.modules", {"pynvml": None}):
        assert mod.init_pynvml() is False
    assert mod.pynvml is None


def test_init_pynvml_returns_false_when_init_raises():
    """Module imports but ``nvmlInit`` fails (no driver, AMD GPU, etc.)."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    fake_pynvml.nvmlInit.side_effect = RuntimeError("NVML driver not loaded")
    with patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        assert mod.init_pynvml() is False
    # Sentinel must remain unset so subsequent calls do not believe init
    # succeeded.
    assert mod.pynvml is None


def test_init_pynvml_is_idempotent_on_success():
    """Second call must not re-import or re-init."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    with patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        assert mod.init_pynvml() is True
        assert mod.init_pynvml() is True
        assert mod.init_pynvml() is True
    # Init runs at most once per process.
    assert fake_pynvml.nvmlInit.call_count == 1


def test_init_pynvml_is_idempotent_on_failure():
    """A failed init must not be retried; sticky False."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    fake_pynvml.nvmlInit.side_effect = RuntimeError("driver missing")
    with patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        assert mod.init_pynvml() is False
        assert mod.init_pynvml() is False
    # Failure path also runs at most once.
    assert fake_pynvml.nvmlInit.call_count == 1


def test_init_pynvml_waits_for_concurrent_initialization_to_publish():
    """A second caller must not observe the initial false sentinel state."""
    import muse.core.memory_probe as mod

    started = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    second_done = threading.Event()
    results: list[bool] = []
    fake_pynvml = MagicMock()

    def blocking_init():
        started.set()
        assert release.wait(timeout=1.0)

    fake_pynvml.nvmlInit.side_effect = blocking_init

    def initialize(*, second: bool = False):
        if second:
            second_started.set()
        results.append(mod.init_pynvml())
        if second:
            second_done.set()

    with patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        first = threading.Thread(target=initialize)
        second = threading.Thread(target=initialize, kwargs={"second": True})
        first.start()
        assert started.wait(timeout=1.0)
        second.start()
        assert second_started.wait(timeout=1.0)
        assert not second_done.wait(timeout=0.02)
        release.set()
        first.join(timeout=1.0)
        second.join(timeout=1.0)

    assert not first.is_alive()
    assert not second.is_alive()
    assert results == [True, True]
    assert fake_pynvml.nvmlInit.call_count == 1
    assert mod.pynvml is fake_pynvml


# ---------- gpu_free_gb ----------------------------------------------------

def test_gpu_free_gb_returns_float_when_pynvml_available():
    """Mock the full pynvml call chain: handle -> mem_info -> .free."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    handle = MagicMock()
    fake_pynvml.nvmlDeviceGetHandleByIndex.return_value = handle
    mem_info = MagicMock()
    mem_info.free = 4 * (1024 ** 3)  # 4 GiB free
    fake_pynvml.nvmlDeviceGetMemoryInfo.return_value = mem_info
    # Pre-mark init as already done so gpu_free_gb skips the import.
    mod.pynvml = fake_pynvml
    mod._init_attempted = True
    mod._init_ok = True

    fake_pynvml.nvmlDeviceGetCount.return_value = 1
    free = mod.gpu_free_gb(0)
    assert free == pytest.approx(4.0)
    fake_pynvml.nvmlDeviceGetHandleByIndex.assert_called_with(0)
    fake_pynvml.nvmlDeviceGetMemoryInfo.assert_called_with(handle)


def test_gpu_total_gb_uses_physical_total_not_free():
    """Permanent fit must not hard-stamp a model merely because VRAM is busy."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    handle = MagicMock()
    fake_pynvml.nvmlDeviceGetHandleByIndex.return_value = handle
    mem_info = MagicMock()
    mem_info.free = 2 * (1024 ** 3)
    mem_info.total = 12 * (1024 ** 3)
    fake_pynvml.nvmlDeviceGetMemoryInfo.return_value = mem_info
    mod.pynvml = fake_pynvml
    mod._init_attempted = True
    mod._init_ok = True

    fake_pynvml.nvmlDeviceGetCount.return_value = 1
    assert mod.gpu_total_gb(0) == pytest.approx(12.0)
    fake_pynvml.nvmlDeviceGetHandleByIndex.assert_called_with(0)
    fake_pynvml.nvmlDeviceGetMemoryInfo.assert_called_with(handle)


def test_gpu_free_gb_returns_none_when_pynvml_missing():
    """No pynvml installed -> None, no exception."""
    import muse.core.memory_probe as mod
    with patch.dict("sys.modules", {"pynvml": None}):
        assert mod.gpu_free_gb(0) is None


def test_gpu_free_gb_returns_none_when_init_fails():
    """pynvml present but ``nvmlInit`` raises (no driver / AMD)."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    fake_pynvml.nvmlInit.side_effect = RuntimeError("no driver")
    with patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        assert mod.gpu_free_gb(0) is None


def test_gpu_free_gb_returns_none_on_query_error():
    """init succeeds, but the per-device query later fails (rare; e.g.
    device unplugged)."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    fake_pynvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError("gone")
    mod.pynvml = fake_pynvml
    mod._init_attempted = True
    mod._init_ok = True
    assert mod.gpu_free_gb(0) is None


def test_gpu_free_gb_triggers_lazy_init_on_first_call():
    """First call to ``gpu_free_gb`` must implicitly run ``init_pynvml``."""
    import muse.core.memory_probe as mod
    fake_pynvml = MagicMock()
    handle = MagicMock()
    fake_pynvml.nvmlDeviceGetHandleByIndex.return_value = handle
    mem_info = MagicMock()
    mem_info.free = 2 * (1024 ** 3)
    fake_pynvml.nvmlDeviceGetMemoryInfo.return_value = mem_info
    with patch.dict("sys.modules", {"pynvml": fake_pynvml}):
        # No explicit init_pynvml() call here.
        free = mod.gpu_free_gb(0)
    assert free == pytest.approx(2.0)
    fake_pynvml.nvmlInit.assert_called_once()


def test_gpu_free_gb_default_card_is_first_configured():
    """The default (None) is muse's first configured card, not a raw index."""
    import inspect
    import muse.core.memory_probe as mod
    sig = inspect.signature(mod.gpu_free_gb)
    assert sig.parameters["card"].default is None


# ---------- shared capacity policy ----------------------------------------

def test_cuda_runtime_available_accepts_rocm_torch_cuda_shape():
    """ROCm deliberately exposes its devices through torch.cuda."""
    from types import SimpleNamespace
    import muse.core.memory_probe as mod

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(hip="6.2"),
    )
    assert mod.cuda_runtime_available(fake_torch) is True


@pytest.mark.parametrize("failure", [OSError, RuntimeError])
def test_cuda_query_failure_falls_back_to_local_runtime(monkeypatch, failure):
    import sys
    from types import SimpleNamespace
    import muse.core.memory_probe as mod

    # Simulate an interpreter where the child cannot be spawned, but a
    # local import can still see the ROCm device.
    def failed_probe():
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True),
        ))
        raise failure("child startup or cleanup failed")

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(mod, "_isolated_cuda_available", failed_probe)
    assert mod.resolve_memory_pool(
        "auto", gpu_free_gb=None, cuda_available=mod.cuda_runtime_available,
    ) == "cuda"


def test_isolated_device_check_tracks_visibility_and_missing_torch(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from muse.core import memory_probe as mod, owned_command

    monkeypatch.setattr(mod, "_runtime_cache", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    run = Mock(side_effect=[SimpleNamespace(stdout="0"), SimpleNamespace(stdout="1")])
    monkeypatch.setattr(owned_command, "run_owned_command", run)
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda name: object())
    assert mod._isolated_cuda_available() is False
    assert mod._isolated_cuda_available() is False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert mod._isolated_cuda_available() is True
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(mod.importlib.util, "find_spec", lambda name: None)
    assert mod._isolated_cuda_available() is False
    assert run.call_count == 2


@pytest.mark.slow
@pytest.mark.parametrize("available", [True, False])
def test_supervisor_checks_torch_once_without_retaining_it(tmp_path, available):
    """Exercise the real child process without requiring a GPU or importing torch."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    # A fresh process avoids unloading any actual torch used by the test suite.
    (tmp_path / "torch.py").write_text(
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "with Path('checks').open('a') as f: f.write('probe\\n')\n"
        f"cuda = SimpleNamespace(is_available=lambda: {available})\n"
    )
    src = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
from concurrent.futures import ThreadPoolExecutor
from muse.core.memory_probe import cuda_runtime_available
with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(lambda i: cuda_runtime_available(), range(8)))
print(results, 'torch' in sys.modules)
"""],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(src)},
        check=True, capture_output=True, text=True, timeout=30,
    )
    assert result.stdout.strip() == f"{[available] * 8} False"
    assert (tmp_path / "checks").read_text().splitlines() == ["probe"]


def test_resolve_auto_pool_uses_cuda_runtime_without_nvml():
    import muse.core.memory_probe as mod

    assert mod.resolve_memory_pool(
        "auto", gpu_free_gb=None, cuda_available=True,
    ) == "cuda"


def test_auto_placement_does_not_probe_runtime_when_nvml_has_a_reading(monkeypatch):
    from unittest.mock import Mock

    from muse.core import memory_probe, placement

    detect = Mock(return_value=False)
    monkeypatch.setattr(memory_probe, "gpu_free_gb", lambda: 0.0)
    monkeypatch.setattr(memory_probe, "cuda_runtime_available", detect)
    result = placement.resolve_model_placement("speech", {}, entry={})
    assert result.device == "cuda"
    detect.assert_not_called()


def test_available_capacity_uses_budget_when_live_measurement_missing():
    import muse.core.memory_probe as mod

    assert mod.available_capacity_gb(
        live_free_gb=None, budget_gb=8.0, headroom_gb=1.0,
    ) == 7.0


def test_available_capacity_preserves_live_nvidia_precedence():
    import muse.core.memory_probe as mod

    # Live free is authoritative, with the budget acting only as a cap.
    assert mod.available_capacity_gb(
        live_free_gb=6.0, budget_gb=8.0, headroom_gb=1.0,
    ) == 5.0


def test_process_tree_gpu_used_bytes_sums_parent_and_children(monkeypatch):
    from types import SimpleNamespace
    import muse.core.memory_probe as mod

    fake_nvml = SimpleNamespace(
        nvmlDeviceGetHandleByIndex=lambda idx: f"dev-{idx}",
        nvmlDeviceGetComputeRunningProcesses=lambda handle: [
            SimpleNamespace(pid=100, usedGpuMemory=200 * 1024**2),
            SimpleNamespace(pid=101, usedGpuMemory=500 * 1024**2),
            SimpleNamespace(pid=999, usedGpuMemory=4096 * 1024**2),  # unrelated
        ],
        nvmlDeviceGetGraphicsRunningProcesses=lambda handle: [
            SimpleNamespace(pid=101, usedGpuMemory=500 * 1024**2),  # dup
        ],
    )
    monkeypatch.setattr(mod, "init_pynvml", lambda: True)
    monkeypatch.setattr(mod, "pynvml", fake_nvml)
    monkeypatch.setattr(mod, "_process_tree_pids", lambda root: {100, 101})
    monkeypatch.setattr(mod, "gpu_card", lambda card=None: mod.GpuCard(0, 0, "n", "GPU-a", 8.0, "cuda"))

    used = mod.process_tree_gpu_used_bytes(100)
    assert used == 700 * 1024**2
    assert mod.process_tree_gpu_used_gb(100) == pytest.approx(700 / 1024)


def test_process_tree_gpu_used_bytes_returns_none_without_nvml(monkeypatch):
    import muse.core.memory_probe as mod

    monkeypatch.setattr(mod, "init_pynvml", lambda: False)
    assert mod.process_tree_gpu_used_bytes(100) is None
    assert mod.process_tree_gpu_used_gb(100) is None


class _FakeTwoCardNVML:
    """Minimal NVML double exposing two GPUs (10 GB free, 20 GB free)."""

    def __init__(self):
        gib = 1024 ** 3
        self._cards = [
            (b"NVIDIA RTX 3060", "GPU-aaaa1111", 12 * gib, 10 * gib),
            (b"NVIDIA RTX 4090", "GPU-bbbb2222", 24 * gib, 20 * gib),
        ]

    def nvmlInit(self):
        pass

    def nvmlDeviceGetCount(self):
        return len(self._cards)

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetName(self, handle):
        return self._cards[handle][0]

    def nvmlDeviceGetUUID(self, handle):
        return self._cards[handle][1]

    def nvmlDeviceGetMemoryInfo(self, handle):
        from types import SimpleNamespace
        _, _, total, free = self._cards[handle]
        return SimpleNamespace(total=total, free=free)


@pytest.mark.parametrize("raw", ["-1", "NoDevFiles", "nodevfiles", " -1 "])
def test_cuda_visible_devices_hiding_sentinels_yield_zero_gpus(monkeypatch, raw):
    """Low #13: CUDA_VISIBLE_DEVICES=-1 and NoDevFiles cleanly hide all GPUs."""
    import muse.core.memory_probe as mp
    from muse.core import config

    monkeypatch.delenv("MUSE_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", raw)
    config.reset_config()
    monkeypatch.setattr(mp, "pynvml", _FakeTwoCardNVML())
    monkeypatch.setattr(mp, "_init_attempted", True)
    monkeypatch.setattr(mp, "_init_ok", True)
    mp.clear_pinned_gpus()
    try:
        assert mp.configured_gpus() == []
        assert mp.gpu_pools() == ["cuda"]
        assert mp.gpu_free_gb() is None
    finally:
        mp.clear_pinned_gpus()


def test_pinned_boot_gpus_stay_consistent_across_live_config_edits(monkeypatch):
    """Low #14: live edits to server.gpus must not desync boot-snapshotted GPU pools."""
    import muse.core.memory_probe as mp
    from muse.cli_impl import supervisor
    from muse.core import config

    monkeypatch.delenv("MUSE_GPUS", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config.reset_config()
    monkeypatch.setattr(mp, "pynvml", _FakeTwoCardNVML())
    monkeypatch.setattr(mp, "_init_attempted", True)
    monkeypatch.setattr(mp, "_init_ok", True)
    mp.clear_pinned_gpus()

    pinned = mp.pin_configured_gpus()
    try:
        assert [c.pool for c in pinned] == ["cuda:0", "cuda:1"]
        state = supervisor.SupervisorState(workers=[], device="auto")
        director = supervisor._build_load_director(state)
        assert director.gpu_pools == ["cuda:0", "cuda:1"]

        # Live edit server.gpus to a single card while serving.
        monkeypatch.setenv("MUSE_GPUS", "1")
        config.reset_config()
        assert [c.pool for c in mp.configured_gpus()] == ["cuda:0", "cuda:1"]
        assert mp.gpu_card("cuda:0") is not None
        assert mp.gpu_free_gb("cuda:0") == pytest.approx(10.0)
        assert director.memory_probe.gpu_free_gb("cuda:0") == pytest.approx(10.0)
        assert director.memory_probe.gpu_free_gb("cuda:1") == pytest.approx(20.0)
    finally:
        mp.clear_pinned_gpus()

    assert [c.index for c in mp.configured_gpus()] == [1]
    mp.clear_pinned_gpus()
