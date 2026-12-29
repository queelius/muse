"""Unit tests for ``src/muse/modalities/audio_speech/hf.py`` (Qwen3-TTS plugin)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from muse.core.discovery import REQUIRED_HF_PLUGIN_KEYS
from muse.core.resolvers import ResolvedModel, ResolverError

HF_PLUGIN_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "muse"
    / "modalities"
    / "audio_speech"
    / "hf.py"
)
_SHA = "fd4b254389122332181a7c3db7f27e918eec64e3"


def _load_plugin_standalone():
    spec = importlib.util.spec_from_file_location("audio_speech_hf_standalone", HF_PLUGIN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _info(
    repo_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    *,
    config: dict | None = None,
    tags: list[str] | None = None,
    is_local: bool = False,
):
    return SimpleNamespace(
        id=repo_id,
        sha=None if is_local else _SHA,
        config=config if config is not None else {"model_type": "qwen3_tts"},
        tags=tags if tags is not None else ["text-to-speech", "qwen-tts"],
        pipeline_tag="text-to-speech",
        siblings=[
            SimpleNamespace(rfilename="config.json"),
            SimpleNamespace(rfilename="model.safetensors"),
            SimpleNamespace(rfilename="speech_tokenizer/model.safetensors"),
        ],
        card_data=SimpleNamespace(license="apache-2.0"),
        _is_local=is_local,
    )


def test_plugin_metadata_and_required_keys():
    mod = _load_plugin_standalone()
    plugin = mod.HF_PLUGIN
    for key in REQUIRED_HF_PLUGIN_KEYS:
        assert key in plugin
    assert plugin["modality"] == "audio/speech"
    assert plugin["priority"] == 100
    assert plugin["runtime_path"] == (
        "muse.modalities.audio_speech.runtimes.qwen3_tts:Qwen3TTSRuntime"
    )
    assert "qwen-tts==0.1.1" in plugin["pip_extras"]
    assert "ffmpeg" in plugin["system_packages"]


def test_sniff_matches_qwen3_tts_config_and_rejects_others():
    mod = _load_plugin_standalone()
    assert mod.HF_PLUGIN["sniff"](_info(config={"model_type": "qwen3_tts"})) is True
    assert mod.HF_PLUGIN["sniff"](
        _info(config={"model_type": "qwen3_tts", "tts_model_type": "base"}, is_local=True)
    ) is True
    assert mod.HF_PLUGIN["sniff"](
        _info(config={"model_type": "qwen3_tts", "tts_model_type": "voice_design"}, is_local=True)
    ) is True
    assert mod.HF_PLUGIN["sniff"](
        _info(config={"model_type": "qwen3_tts", "tts_model_type": "custom_voice"}, is_local=True)
    ) is False
    assert mod.HF_PLUGIN["sniff"](
        _info(repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base", config={"model_type": "qwen2"})
    ) is False


def test_resolve_local_base_and_voice_design_without_network():
    mod = _load_plugin_standalone()
    base_info = _info(
        config={"model_type": "qwen3_tts", "tts_model_type": "base"},
        is_local=True,
    )
    rm = mod.HF_PLUGIN["resolve"]("local/qwen3-tts-1.7b-base", None, base_info)
    assert isinstance(rm, ResolvedModel)
    assert rm.manifest["modality"] == "audio/speech"
    assert rm.manifest["capabilities"]["mode"] == "clone"
    assert rm.manifest["capabilities"]["supports_saved_voices"] is True
    assert rm.manifest["capabilities"]["voice_cloning"] is True

    design_info = _info(
        config={"model_type": "qwen3_tts", "tts_model_type": "voice_design"},
        is_local=True,
    )
    rm_d = mod.HF_PLUGIN["resolve"]("local/qwen3-tts-1.7b-voicedesign", None, design_info)
    assert rm_d.manifest["capabilities"]["mode"] == "design"
    assert rm_d.manifest["capabilities"]["supports_instructions"] is True


def test_resolve_hub_reads_tts_model_type_from_config_json():
    mod = _load_plugin_standalone()
    hub_info = _info(config={"model_type": "qwen3_tts"}, is_local=False)
    with patch.object(mod, "read_repo_json", return_value={"tts_model_type": "base"}):
        rm = mod.HF_PLUGIN["resolve"]("Qwen/Qwen3-TTS-12Hz-1.7B-Base", None, hub_info)
    assert rm.manifest["revision"] == _SHA
    assert rm.manifest["capabilities"]["mode"] == "clone"
    assert "speech_tokenizer/*" in rm.allow_patterns


def test_resolve_rejects_unsupported_model_type_or_tts_mode():
    mod = _load_plugin_standalone()
    with pytest.raises(ResolverError, match="model_type='qwen3_tts'"):
        mod.HF_PLUGIN["resolve"]("org/other", None, _info(config={"model_type": "bark"}))
    with pytest.raises(ResolverError, match="unsupported Qwen3-TTS"):
        mod.HF_PLUGIN["resolve"](
            "local/custom",
            None,
            _info(config={"model_type": "qwen3_tts", "tts_model_type": "custom_voice"}, is_local=True),
        )


def test_search_yields_qwen_tts_rows():
    mod = _load_plugin_standalone()
    api = MagicMock()
    api.list_models.return_value = [
        SimpleNamespace(id="Qwen/Qwen3-TTS-12Hz-1.7B-Base", downloads=1000, tags=["qwen-tts"]),
        SimpleNamespace(id="org/other-tts", downloads=5000, tags=["other"]),
    ]
    rows = list(mod.HF_PLUGIN["search"](api, "qwen", sort="downloads", limit=10))
    assert [r.uri for r in rows] == ["hf://Qwen/Qwen3-TTS-12Hz-1.7B-Base"]
    assert rows[0].modality == "audio/speech"
