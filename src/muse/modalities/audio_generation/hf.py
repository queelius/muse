"""HF resolver plugin for Stable Audio Open shaped repos.

Sniff: the `text-to-audio` task (pipeline_tag or tag) AND a
`model_index.json` whose diffusers `_class_name` is `StableAudioPipeline`
(read from the Hub's config summary). The pipeline class, not the repo
name, pins this plugin to repos the generic StableAudioRuntime can load;
resolve refuses any other class, including on an explicit `--modality`.

Priority 105: more specific than embedding/text (110); less specific
than file-pattern plugins at 100 (GGUF, model_index.json + text-to-image,
faster-whisper). Other text-to-audio architectures (MusicGen, AudioGen,
AudioLDM2) need their own runtimes.

Loaded via single-file import; no relative imports. See
docs/HF_PLUGINS.md for authoring rules.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import (
    diffusers_pipeline_class,
    hf_has_task,
)
from muse.core.resolvers import ResolverError
from muse.modalities._common.hf_plugin_helpers import (
    diffusers_patterns,
    has_sibling,
    simple_plugin,
)


_RUNTIME_PATH = (
    "muse.modalities.audio_generation.runtimes.stable_audio:StableAudioRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "diffusers>=0.27.0",
    # transformers required by StableAudioPipeline's T5 text encoder.
    "transformers>=4.36.0",
    "accelerate",
    "soundfile",
)
_PIPELINE_CLASS = "StableAudioPipeline"

# Capability defaults per the official Stable Audio Open 1.0 model card.
_capabilities = {
    "device": "auto",
    "supports_music": True,
    "supports_sfx": True,
    "supports_lyrics": False,
    "supports_negative_prompt": True,
    "default_duration": 10.0,
    "min_duration": 1.0,
    "max_duration": 47.0,
    "default_sample_rate": 44100,
    "default_steps": 50,
    "default_guidance": 7.0,
    "memory_gb": 6.0,
}


def _sniff(info: Any) -> bool:
    """Match Stable Audio Open shaped repos (and only those)."""
    return (
        hf_has_task(info, "text-to-audio")
        and has_sibling(info, "model_index.json")
        and diffusers_pipeline_class(info) == _PIPELINE_CLASS
    )


def _validate(repo_id: str, variant: str | None, info: Any) -> None:
    pipeline_class = diffusers_pipeline_class(info)
    if pipeline_class != _PIPELINE_CLASS:
        raise ResolverError(
            f"audio/generation serves {_PIPELINE_CLASS} repos only; "
            f"{repo_id!r} declares diffusers pipeline class {pipeline_class!r}"
        )


HF_PLUGIN = simple_plugin(
    modality="audio/generation",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    # ffmpeg optional for mp3/opus codec; declaring so muse pull can install.
    system_packages=("ffmpeg",),
    # 105: more specific than embedding/text (110); less specific than
    # file-pattern plugins at 100.
    priority=105,
    sniff=_sniff,
    validate=_validate,
    description="Stable Audio Open",
    capabilities=_capabilities,
    allow_patterns=diffusers_patterns("tokenizer/*"),
    search_tag="text-to-audio",
    search_keep=lambda repo: diffusers_pipeline_class(repo) == _PIPELINE_CLASS,
)
