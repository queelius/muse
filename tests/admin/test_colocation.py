"""Tests for Pillar 3: SharedPipelinePool (base+LoRA VRAM dedupe) and worker colocation."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from muse.admin import operations as ops
from muse.cli_impl.supervisor import SupervisorState, WorkerSpec
from muse.core.placement import LLAMA_SERVER_BACKEND
from muse.core.registry import ModalityRegistry
from muse.modalities.image_generation.runtimes._lora import SHARED_REFERENCE_PIPELINES
from muse.modalities.image_generation.runtimes.reference import DiffusersReferenceModel


class _MultiLoraPipe:
    def __init__(self):
        self.lora_loads: list[tuple[str, str]] = []
        self.adapter_sets: list[tuple[list[str], list[float]]] = []
        self.disabled_count = 0
        self.enabled_count = 0
        self.deleted: list[str] = []

    def load_lora_weights(self, src, adapter_name="lora"):
        self.lora_loads.append((src, adapter_name))

    def set_adapters(self, names, adapter_weights=None):
        self.adapter_sets.append((list(names), list(adapter_weights or [])))

    def disable_lora(self):
        self.disabled_count += 1

    def enable_lora(self):
        self.enabled_count += 1

    def delete_adapters(self, name):
        self.deleted.append(name)

    def to(self, _device):
        return self

    def __call__(self, prompt, width=64, height=64, **_kw):
        return SimpleNamespace(images=[Image.new("RGB", (width, height))])


def test_shared_reference_pipeline_reuses_base_and_hotswaps_loras(monkeypatch):
    SHARED_REFERENCE_PIPELINES.clear()
    pipe = _MultiLoraPipe()
    cls = MagicMock()
    cls.from_pretrained.return_value = pipe
    fake_diffusers = SimpleNamespace(Flux2KleinPipeline=cls)
    fake_torch = MagicMock()
    fake_torch.bfloat16 = "BF16"

    mod = "muse.modalities.image_generation.runtimes.reference"
    monkeypatch.setattr(f"{mod}.diffusers", fake_diffusers)
    monkeypatch.setattr(f"{mod}.torch", fake_torch)
    monkeypatch.setattr(f"{mod}.resolve_model_source", lambda m: "/w/klein-base")

    # 1. Load base model first.
    base = DiffusersReferenceModel(
        hf_repo="bfl/klein", local_dir="/w/klein-base",
        model_id="flux2-klein-base-4b", device="cuda",
    )
    # 2. Load LoRA #1 targeting the same base: must reuse `pipe` (from_pretrained called ONCE).
    lora1 = DiffusersReferenceModel(
        hf_repo="org/lora1", local_dir="/w/lora1",
        model_id="klein-pixel-art", device="cuda",
        lora_adapter=True, base_model="flux2-klein-base-4b", lora_scale=0.8,
    )
    # 3. Load LoRA #2 targeting the same base: still reuses the SAME `pipe`!
    lora2 = DiffusersReferenceModel(
        hf_repo="org/lora2", local_dir="/w/lora2",
        model_id="klein-pixel-walk", device="cuda",
        lora_adapter=True, base_model="flux2-klein-base-4b", lora_scale=1.0,
    )

    assert cls.from_pretrained.call_count == 1
    assert base._pipe is pipe and lora1._pipe is pipe and lora2._pipe is pipe
    assert pipe.lora_loads == [("/w/lora1", "lora"), ("/w/lora2", "klein-pixel-walk")]

    # Hot-swap: lora1 -> base (disables lora) -> lora2 (re-enables + switches adapter).
    lora1.generate("hero")
    assert pipe.adapter_sets[-1] == (["lora"], [0.8])
    base.generate("plain")
    assert pipe.disabled_count == 1
    lora2.generate("walk")
    assert pipe.enabled_count == 1
    assert pipe.adapter_sets[-1] == (["klein-pixel-walk"], [1.0])

    # Unloading LoRAs detaches adapters while base stays alive; closing base frees pool entry.
    lora1.close()
    lora2.close()
    assert pipe.deleted == ["lora", "klein-pixel-walk"]
    assert len(SHARED_REFERENCE_PIPELINES._entries) == 1
    base.close()
    assert len(SHARED_REFERENCE_PIPELINES._entries) == 0


def test_registry_find_and_unregister():
    reg = ModalityRegistry()
    m1 = SimpleNamespace(model_id="m1")
    m2 = SimpleNamespace(model_id="m2")
    reg.register("chat/completion", m1)
    reg.register("chat/completion", m2)

    assert reg.find("m1") == ("chat/completion", m1)
    assert reg.unregister("chat/completion", "m1") is m1
    assert reg.find("m1") is None
    # Default rotates to remaining model m2.
    assert reg.get("chat/completion") is m2
    assert reg.unregister("chat/completion", "m2") is m2
    assert reg.modalities() == []


def test_colocation_group_classifies_safe_families(monkeypatch):
    fake_known = {
        "flux2-klein-4b": SimpleNamespace(backend_path="diffusers:Ref", extra={}, pip_extras=("torch",)),
        "klein-pixel-art": SimpleNamespace(
            backend_path="diffusers:Ref",
            extra={"lora_adapter": True, "base_model": "flux2-klein-4b"},
            pip_extras=("torch",),
        ),
        "npc-a": SimpleNamespace(backend_path=LLAMA_SERVER_BACKEND, extra={}, pip_extras=()),
        "npc-b": SimpleNamespace(backend_path=LLAMA_SERVER_BACKEND, extra={}, pip_extras=()),
        "pixel-tools": SimpleNamespace(backend_path="pixel:Model", extra={}, pip_extras=("pillow", "numpy")),
        "qwen3-tts": SimpleNamespace(backend_path="tts:Model", extra={}, pip_extras=("torch", "qwen-tts==0.1.1")),
    }
    manifests = {
        "flux2-klein-4b": {"capabilities": {}},
        "klein-pixel-art": {"capabilities": {"lora_adapter": True, "base_model": "flux2-klein-4b"}},
        "npc-a": {"backend_path": LLAMA_SERVER_BACKEND, "capabilities": {}},
        "npc-b": {"backend_path": LLAMA_SERVER_BACKEND, "capabilities": {}},
        "pixel-tools": {"weights": "none", "capabilities": {}},
        "qwen3-tts": {"capabilities": {}},
    }
    monkeypatch.setattr(ops, "known_models", lambda: fake_known)
    monkeypatch.setattr(ops, "get_manifest", lambda mid: manifests[mid])

    assert ops._colocation_group("flux2-klein-4b") == "lora_base:flux2-klein-4b"
    assert ops._colocation_group("klein-pixel-art") == "lora_base:flux2-klein-4b"
    assert ops._colocation_group("npc-a") == "llama_server"
    assert ops._colocation_group("npc-b") == "llama_server"
    assert ops._colocation_group("pixel-tools") == "weightless:numpy,pillow"
    assert ops._colocation_group("qwen3-tts") is None


@pytest.mark.parametrize("action", ["load", "unload"])
@pytest.mark.parametrize("fault", [
    None, "stale_nonce", "other_model", "unchanged", "lost_sibling", "bad_json",
])
def test_internal_change_requires_confirmed_membership(monkeypatch, action, fault):
    import httpx

    from muse.cli_impl.serve_util import worker_ssl_context
    from muse.cli_impl.worker_identity import GENERATION_HEADER, generation_id

    spec = WorkerSpec(
        models=["a", "b"], python_path="/venv/bin/python", port=9001,
        device="cpu", status="running", worker_nonce="current",
    )
    calls = []

    def respond(url, **kwargs):
        calls.append((url, kwargs))
        nonce = "stale" if fault == "stale_nonce" else "current"
        payload = {"model_id": "other" if fault == "other_model" else "b"}
        members = [] if fault == "lost_sibling" else ["a"]
        if (action == "load") != (fault == "unchanged"):
            members.append("b")
        payload["models" if action == "load" else "remaining_models"] = members
        return httpx.Response(
            200, headers={GENERATION_HEADER: generation_id(nonce)},
            json=payload if fault != "bad_json" else None,
        )

    monkeypatch.setattr(httpx, "post", respond)
    if action == "load":
        changed = ops._try_worker_internal_load(spec, "b", "cpu")
    else:
        changed = ops._try_worker_internal_unload(spec, "b")
    assert changed is (fault is None)
    (url, kwargs), = calls
    assert url == f"http://127.0.0.1:9001/_internal/{action}"
    assert kwargs["headers"]["X-Muse-Worker-Nonce"] == "current"
    assert kwargs["trust_env"] is False
    assert kwargs["verify"] is worker_ssl_context()


def test_unload_model_uses_inplace_unload_without_restarting_worker(monkeypatch):
    spec = WorkerSpec(
        models=["npc-a", "npc-b"],
        python_path="/venvs/npc-a/bin/python",
        port=9001,
        device="auto",
        status="running",
        worker_nonce="secret-nonce",
    )
    state = SupervisorState(workers=[spec], device="auto")

    unloaded: list[tuple[int, str]] = []
    monkeypatch.setattr(
        ops,
        "_try_worker_internal_unload",
        lambda s, mid: (unloaded.append((s.port, mid)) or True),
    )
    monkeypatch.setattr(
        ops,
        "_restart_worker_inplace",
        lambda *a, **kw: pytest.fail("must not restart worker when in-place unload succeeds"),
    )

    ops.unload_model_from_worker("npc-b", state=state)
    assert unloaded == [(9001, "npc-b")]
    assert spec.models == ["npc-a"]
    assert spec.status == "running"
    assert spec.job_id is None


def test_lost_load_reply_keeps_generation_until_reconciled(monkeypatch):
    import httpx
    from muse.cli_impl.worker_identity import GENERATION_HEADER, generation_id

    spec = WorkerSpec(models=["first"], python_path="/worker", port=9001,
                      worker_nonce="test-key", status="running")
    state = SupervisorState(workers=[spec])
    monkeypatch.setattr(ops, "_require_model_python_path", lambda _: "/other")
    monkeypatch.setattr(ops, "_colocation_group", lambda _: "shared")
    monkeypatch.setattr(ops, "_read_catalog", lambda: {})
    sequence = []
    resident = {"first"}

    def worker(url, *, json, trust_env, **kwargs):
        assert trust_env is False
        sequence.append(json["operation"])
        if url.endswith("/load"):
            resident.add(json["model_id"])
            if len(sequence) == 1:
                raise httpx.ReadTimeout("reply lost")
            payload = {"status": "loaded", "model_id": json["model_id"], "models": sorted(resident)}
        else:
            resident.remove(json["model_id"])
            payload = {
                "status": "unloaded",
                "model_id": json["model_id"],
                "remaining_models": sorted(resident),
            }
        return httpx.Response(200, headers={GENERATION_HEADER: generation_id("test-key")}, json=payload)

    monkeypatch.setattr(httpx, "post", worker)
    with pytest.raises(ops.OperationError, match="not confirmed"):
        ops._load_model_with_ownership("second", state=state, owner="load", enable_in_catalog=False)
    assert spec.models == ["first"] and "second" in spec.pending_loads
    monkeypatch.setattr(ops, "_colocation_group", lambda _: None)
    outcome = ops._load_model_with_ownership("second", state=state, owner="retry", enable_in_catalog=False)
    assert outcome.port == spec.port and state.workers == [spec]
    assert set(spec.models) == resident and not spec.pending_loads
    ops.unload_model_from_worker("second", state=state)
    assert resident == {"first"} and spec.models == ["first"]
    assert sequence[0] == sequence[1] < sequence[2]
