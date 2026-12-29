"""HF resolver plugin for Qwen3-TTS speech synthesis models.

Sniffs repos whose ``config.json`` declares ``model_type == "qwen3_tts"`` and
resolves supported ``tts_model_type`` checkpoints (``"base"`` for voice cloning
or ``"voice_design"`` for text-described voices). Decisions come strictly from
config metadata, never from repository names.

Loaded via single-file import; no relative imports.
See docs/HF_PLUGINS.md for authoring rules.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import (
    hf_config,
    hf_model_type,
    hf_tags,
    read_repo_json,
)
from muse.core.resolvers import ResolverError, hf_commit_revision
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = "muse.modalities.audio_speech.runtimes.qwen3_tts:Qwen3TTSRuntime"
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "numpy",
    "qwen-tts==0.1.1",
    "torchcodec>=0.12",
)
_SUPPORTED_TTS_TYPES = frozenset({"base", "voice_design"})
_DEFAULT_INSTRUCTIONS = (
    "A clear, neutral adult narrator with an even, friendly tone, "
    "speaking at a moderate pace."
)


def _tts_model_type(
    info: Any,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
) -> str | None:
    raw = hf_config(info).get("tts_model_type")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    if getattr(info, "_is_local", False) is True or not repo_id:
        return None
    # Hub repo_info().config only includes model_type/architectures, so fetch
    # config.json at the resolved revision to read tts_model_type.
    cfg = read_repo_json(repo_id, "config.json", revision=revision) or {}
    raw = cfg.get("tts_model_type")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    return None


def _sniff(info: Any) -> bool:
    if hf_model_type(info) != "qwen3_tts":
        return False
    tts_type = _tts_model_type(info)
    # Hub metadata omits tts_model_type (None -> let _validate verify on resolve);
    # local directories populate full config.json so reject unsupported modes early.
    return tts_type is None or tts_type in _SUPPORTED_TTS_TYPES


def _validate(repo_id: str, variant: str | None, info: Any) -> None:
    if hf_model_type(info) != "qwen3_tts":
        raise ResolverError(
            f"audio/speech HF plugin serves Qwen3-TTS checkpoints only "
            f"(config.json model_type='qwen3_tts'); {repo_id!r} has "
            f"model_type={hf_model_type(info)!r}"
        )
    revision = hf_commit_revision(info)
    tts_type = _tts_model_type(info, repo_id=repo_id, revision=revision)
    if tts_type not in _SUPPORTED_TTS_TYPES:
        raise ResolverError(
            f"unsupported Qwen3-TTS tts_model_type {tts_type!r} for {repo_id!r}; "
            f"supported: {sorted(_SUPPORTED_TTS_TYPES)}"
        )


def _capabilities(repo_id: str, info: Any, revision: str | None) -> dict[str, Any]:
    tts_type = _tts_model_type(info, repo_id=repo_id, revision=revision)
    caps: dict[str, Any] = {
        "supports_speed": False,
        "sample_rate": 24000,
        "device": "auto",
        "int8_weights": True,
        "stream_first_frames": 2,
        "stream_chunk_frames": 16,
    }
    if tts_type == "voice_design":
        caps.update({
            "mode": "design",
            "default_instructions": _DEFAULT_INSTRUCTIONS,
            "supports_instructions": True,
            "voices": [],
        })
    else:
        caps.update({
            "mode": "clone",
            "max_batch_size": 2,
            "warm_rows": 2,
            "supports_saved_voices": True,
            "voice_cloning": True,
        })
    return caps


def _description(repo_id: str, info: Any) -> str:
    tts_type = _tts_model_type(info)
    if tts_type == "voice_design":
        return f"Qwen3-TTS (voice design): {repo_id}"
    if tts_type == "base":
        return f"Qwen3-TTS (voice cloning): {repo_id}"
    return f"Qwen3-TTS: {repo_id}"


HF_PLUGIN = simple_plugin(
    modality="audio/speech",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    system_packages=("ffmpeg",),
    priority=100,
    sniff=_sniff,
    validate=_validate,
    description=_description,
    capabilities=_capabilities,
    allow_patterns=transformers_patterns("*.model", "*.jinja", "speech_tokenizer/*"),
    search_tag="text-to-speech",
    search_keep=lambda repo: "qwen-tts" in hf_tags(repo),
)
