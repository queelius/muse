"""Which NVIDIA cards muse uses (`server.gpus`), against a fake NVML.

Covers the one resolution rule in `memory_probe.configured_gpus`, the
child-process pinning (`CUDA_VISIBLE_DEVICES=<uuid>`) for workers, the
probe worker and llama-server, and where the cards are published.
No real GPU is involved: multi-card behaviour is simulated.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import muse.core.memory_probe as mp
from muse.core import config

GIB = 1024 ** 3

CARDS = [
    ("NVIDIA RTX 3060", "GPU-aaaa1111", 12.0, 10.0),
    ("NVIDIA RTX 4090", "GPU-bbbb2222", 24.0, 20.0),
    ("NVIDIA A100", "GPU-cccc3333", 80.0, 70.0),
]


class FakeNVML:
    """The pynvml subset muse calls. Card i is (name, uuid, total, free)."""

    def __init__(self, cards):
        self.cards = [list(c) for c in cards]

    def nvmlInit(self):
        pass

    def nvmlDeviceGetCount(self):
        return len(self.cards)

    def nvmlDeviceGetHandleByIndex(self, index):
        if not 0 <= index < len(self.cards):
            raise RuntimeError("invalid index")
        return index

    def nvmlDeviceGetName(self, handle):
        return self.cards[handle][0].encode()  # older pynvml returns bytes

    def nvmlDeviceGetUUID(self, handle):
        return self.cards[handle][1]

    def nvmlDeviceGetMemoryInfo(self, handle):
        _, _, total, free = self.cards[handle]
        return SimpleNamespace(total=int(total * GIB), free=int(free * GIB))

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return []


@pytest.fixture
def nvml(monkeypatch):
    """Install a fake NVML with the first ``n`` cards of CARDS."""
    monkeypatch.delenv("MUSE_GPUS", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(mp, "_gpu_cache", None)

    def install(n):
        fake = FakeNVML(CARDS[:n])
        monkeypatch.setattr(mp, "pynvml", fake)
        monkeypatch.setattr(mp, "_init_attempted", True)
        monkeypatch.setattr(mp, "_init_ok", True)
        return fake

    yield install
    mp._gpu_cache = None


def _gpus(monkeypatch, value):
    monkeypatch.setenv("MUSE_GPUS", value)
    config.reset_config()


# ---------- resolution rule ------------------------------------------------

def test_default_uses_every_card_in_index_order(nvml):
    nvml(3)
    cards = mp.configured_gpus()
    assert [c.index for c in cards] == [0, 1, 2]
    assert [c.pool for c in cards] == ["cuda:0", "cuda:1", "cuda:2"]
    assert cards[1].name == "NVIDIA RTX 4090"
    assert cards[1].uuid == "GPU-bbbb2222"
    assert cards[1].total_gb == pytest.approx(24.0)
    assert mp.gpu_pools() == ["cuda:0", "cuda:1", "cuda:2"]


def test_one_card_keeps_the_single_cuda_pool(nvml):
    nvml(1)
    (card,) = mp.configured_gpus()
    assert card.pool == "cuda"
    assert mp.gpu_pools() == ["cuda"]
    assert mp.gpu_free_gb() == pytest.approx(10.0)
    assert mp.gpu_total_gb() == pytest.approx(12.0)


def test_no_card_means_no_gpu_pool_readings(nvml):
    nvml(0)
    assert mp.configured_gpus() == []
    assert mp.gpu_pools() == ["cuda"]
    assert mp.gpu_free_gb() is None


def test_without_nvml_there_are_no_cards(monkeypatch):
    monkeypatch.delenv("MUSE_GPUS", raising=False)
    monkeypatch.setattr(mp, "_gpu_cache", None)
    monkeypatch.setattr(mp, "pynvml", None)
    monkeypatch.setattr(mp, "_init_attempted", True)
    monkeypatch.setattr(mp, "_init_ok", False)
    assert mp.configured_gpus() == []
    assert mp.gpu_free_gb() is None


def test_setting_restricts_and_orders_by_index(nvml, monkeypatch):
    nvml(3)
    _gpus(monkeypatch, "2,0")
    cards = mp.configured_gpus()
    assert [(c.index, c.position, c.pool) for c in cards] == [
        (2, 0, "cuda:0"), (0, 1, "cuda:1"),
    ]
    # The first configured card is the default reading.
    assert mp.gpu_free_gb() == pytest.approx(70.0)
    assert mp.gpu_free_gb("cuda:1") == pytest.approx(10.0)


def test_setting_accepts_uuid_form(nvml, monkeypatch):
    nvml(3)
    _gpus(monkeypatch, "GPU-bbbb2222")
    (card,) = mp.configured_gpus()
    assert (card.index, card.pool) == (1, "cuda")


def test_yaml_list_in_config_file(nvml, monkeypatch, tmp_path):
    nvml(3)
    cfg_file = Path(config.get("paths.config_file"))
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("server:\n  gpus: [1, 2]\n")
    config.reset_config()
    assert [c.index for c in mp.configured_gpus()] == [1, 2]


def test_missing_card_is_an_error_listing_the_cards(nvml, monkeypatch):
    nvml(2)
    _gpus(monkeypatch, "0,5")
    with pytest.raises(mp.GpuConfigError) as exc:
        mp.configured_gpus()
    message = str(exc.value)
    assert "'5'" in message
    assert "0 NVIDIA RTX 3060 GPU-aaaa1111 12.0 GB" in message
    assert "1 NVIDIA RTX 4090 GPU-bbbb2222 24.0 GB" in message
    # Readings that need the card fail the same way, never fall back.
    with pytest.raises(mp.GpuConfigError):
        mp.gpu_free_gb()


def test_setting_without_any_nvidia_card_is_an_error(nvml, monkeypatch):
    nvml(0)
    _gpus(monkeypatch, "0")
    with pytest.raises(mp.GpuConfigError, match="no NVIDIA GPU is visible"):
        mp.configured_gpus()


def test_malformed_setting_is_an_error_not_a_fallback(nvml, monkeypatch):
    nvml(2)
    _gpus(monkeypatch, "first")
    with pytest.raises(mp.GpuConfigError, match="neither a GPU index nor a GPU UUID"):
        mp.configured_gpus()


def test_config_set_validates_syntax():
    setting = config.SETTINGS_BY_KEY["server.gpus"]
    assert config.coerce(setting, " 1, GPU-abc ") == "1,GPU-abc"
    with pytest.raises(config.ConfigError):
        config.coerce(setting, "1,1")
    with pytest.raises(config.ConfigError):
        config.coerce(setting, "1,,2")


def test_operator_cuda_visible_devices_restricts_the_cards(nvml, monkeypatch):
    nvml(3)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-cccc3333,1")
    # Visible cards keep index order; the variable selects, it does not order.
    assert [c.index for c in mp.configured_gpus()] == [1, 2]
    _gpus(monkeypatch, "0")
    with pytest.raises(mp.GpuConfigError, match="cannot see"):
        mp.configured_gpus()
    _gpus(monkeypatch, "2")
    assert [c.index for c in mp.configured_gpus()] == [2]


def test_empty_cuda_visible_devices_hides_every_card(nvml, monkeypatch):
    nvml(2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert mp.configured_gpus() == []


def test_unsupported_cuda_visible_devices_entry_is_an_error(nvml, monkeypatch):
    nvml(2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-1234")
    with pytest.raises(mp.GpuConfigError):
        mp.configured_gpus()


def test_largest_card_bounds_servability(nvml):
    nvml(3)
    assert mp.largest_gpu_total_gb() == pytest.approx(80.0)


# ---------- child environments ---------------------------------------------

def test_child_env_pins_the_card_by_uuid(nvml):
    nvml(3)
    env = mp.gpu_child_env({"PATH": "/bin"}, "cuda:2")
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-cccc3333"
    assert env["MUSE_GPUS"] == "GPU-cccc3333"
    # Default: the first configured card.
    assert mp.gpu_child_env({})["CUDA_VISIBLE_DEVICES"] == "GPU-aaaa1111"


def test_child_env_keeps_hidden_gpus_hidden(nvml):
    nvml(2)
    env = mp.gpu_child_env({"CUDA_VISIBLE_DEVICES": ""}, "cuda:1")
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "MUSE_GPUS" not in env


def test_child_env_unchanged_without_a_card(nvml):
    nvml(0)
    assert mp.gpu_child_env({"A": "1"}) == {"A": "1"}


def test_child_resolves_the_same_single_card(nvml, monkeypatch):
    """Inside a pinned child, muse sees exactly the card it was given."""
    nvml(3)
    env = mp.gpu_child_env({}, "cuda:1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", env["CUDA_VISIBLE_DEVICES"])
    _gpus(monkeypatch, env["MUSE_GPUS"])
    (card,) = mp.configured_gpus()
    assert (card.index, card.pool) == (1, "cuda")


def test_spawned_worker_env_carries_its_cards_uuid(nvml, monkeypatch):
    from muse.cli_impl import supervisor

    nvml(2)
    seen = {}

    def fake_popen(cmd, **kwargs):
        seen.update(kwargs["env"])
        raise OSError("stop after capturing env")

    monkeypatch.setattr(supervisor.subprocess, "Popen", fake_popen)
    spec = supervisor.WorkerSpec(
        models=["m"], python_path="/bin/false", port=9, gpu_pool="cuda:1",
    )
    with pytest.raises(OSError):
        supervisor.spawn_worker(spec, device="auto")
    assert seen["CUDA_VISIBLE_DEVICES"] == "GPU-bbbb2222"

    seen.clear()
    cpu_spec = supervisor.WorkerSpec(models=["c"], python_path="/bin/false", port=10)
    with pytest.raises(OSError):
        supervisor.spawn_worker(cpu_spec, device="cpu")
    assert "CUDA_VISIBLE_DEVICES" not in seen


def test_probe_child_env_uses_first_configured_card(nvml, monkeypatch):
    from muse.cli_impl.probe import _probe_child_env

    nvml(3)
    _gpus(monkeypatch, "2,0")
    assert _probe_child_env("auto")["CUDA_VISIBLE_DEVICES"] == "GPU-cccc3333"
    assert _probe_child_env("cuda")["CUDA_VISIBLE_DEVICES"] == "GPU-cccc3333"
    assert "CUDA_VISIBLE_DEVICES" not in _probe_child_env("cpu")


def test_llama_server_env_pins_card_but_keeps_cpu_hiding(nvml, monkeypatch, tmp_path):
    from muse.core.llama_server import _child_env_for_binary

    nvml(2)
    binary = tmp_path / "llama-server"
    binary.write_text("")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb2222")
    mp._gpu_cache = None
    assert _child_env_for_binary(binary, pin_gpu=True)["CUDA_VISIBLE_DEVICES"] == "GPU-bbbb2222"
    # llama_cuda.prepare_llama_cpp(cpu_only=True) hides GPUs with "".
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _child_env_for_binary(binary, pin_gpu=True)["CUDA_VISIBLE_DEVICES"] == ""


# ---------- published facts ------------------------------------------------

def test_gpu_report_lists_cards_and_their_models(nvml):
    nvml(2)
    report = mp.gpu_report({"a": "cuda:1", "b": "cuda:0", "c": "cpu"})
    assert report[0] == {
        "position": 0, "index": 0, "name": "NVIDIA RTX 3060", "uuid": "GPU-aaaa1111",
        "total_gb": 12.0, "pool": "cuda:0", "free_gb": 10.0, "models": ["b"],
    }
    assert report[1]["models"] == ["a"]


def test_gpu_report_never_raises(nvml, monkeypatch):
    nvml(1)
    _gpus(monkeypatch, "7")
    assert mp.gpu_report() == []


def test_logistics_and_llms_txt_name_the_cards(nvml):
    from muse.cli_impl.gateway import _build_server_logistics
    from muse.core.capabilities import _logistics_lines

    nvml(1)
    out = _build_server_logistics(
        pools={}, loaded_meta={"m": ("cuda", 4.0)}, depths=None, in_flight_loads=[],
    )
    assert out["device"] == "cuda"
    assert out["vram_total_gb"] == 12.0
    assert out["gpus"] == [{
        "position": 0, "index": 0, "name": "NVIDIA RTX 3060", "uuid": "GPU-aaaa1111",
        "total_gb": 12.0, "pool": "cuda", "free_gb": 10.0, "models": ["m"],
    }]
    lines = _logistics_lines({"server": {"logistics": out}, "models": []})
    assert (
        "- GPU 0 (NVIDIA RTX 3060, GPU-aaaa1111, pool cuda): "
        "12 GiB total, 10 GiB free, models: m"
    ) in lines


def test_config_show_reports_resolved_cards(nvml, monkeypatch, admin_server):
    from typer.testing import CliRunner

    from muse.cli import app

    nvml(2)
    _gpus(monkeypatch, "1")
    r = CliRunner().invoke(app, ["config", "show", "--json"])
    assert r.exit_code == 0
    body = json.loads(r.stdout)
    row = next(x for x in body["settings"] if x["key"] == "server.gpus")
    assert row["value"] == "1"
    assert row["source"] == "env"
    assert [c["uuid"] for c in body["gpus"]] == ["GPU-bbbb2222"]
    assert body["gpu_error"] is None

    _gpus(monkeypatch, "9")
    r = CliRunner().invoke(app, ["config", "show"])
    assert r.exit_code == 0
    assert "lists '9', which muse cannot see" in r.stdout


def test_serve_refuses_to_start_on_a_missing_card(nvml, monkeypatch, capsys):
    from muse.cli_impl import supervisor

    nvml(2)
    _gpus(monkeypatch, "4")
    monkeypatch.setattr(
        supervisor, "SupervisorState",
        lambda **kw: pytest.fail("supervisor state must not be built"),
    )
    assert supervisor.run_supervisor(host="127.0.0.1", port=0, device="auto") == 2
    err = capsys.readouterr().err
    assert "GPU-aaaa1111" in err and "GPU-bbbb2222" in err
