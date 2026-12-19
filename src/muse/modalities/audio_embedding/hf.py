"""HF resolver plugin for audio embedders.

Sniffs HF repos that carry the `feature-extraction` task AND whose
config `model_type` is an audio encoder architecture (`_AUDIO_MODEL_TYPES`).
The dual check stops text-only feature extractors from being picked up.
The repo name is never consulted.

Capabilities come from metadata or the runtime: `supports_text_embeddings_too`
is true for the CLAP architecture (a joint audio-text model); the
embedding width and the sample rate are read by the runtime at load from
the model config and the feature extractor.

Priority 105: between embedding/text (110) and image-generation
file-pattern (100). Loses to file-pattern plugins (GGUF,
faster-whisper, diffusers) so a multi-purpose repo that also ships,
say, a CT2 ASR model still resolves as audio/transcription.

Loaded via single-file import; no relative imports. See
docs/HF_PLUGINS.md for authoring rules.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import (
    hf_has_task,
    hf_model_type,
    hf_tags,
)
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.audio_embedding.runtimes.transformers_audio"
    ":AudioEmbeddingRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "transformers>=4.36.0",
    "librosa>=0.10.0",
)

# transformers `model_type` values of audio encoders AutoModel loads. The
# Hub also lists the model_type as a tag, which the search filter reads.
_AUDIO_MODEL_TYPES = frozenset({
    "clap",
    "data2vec-audio",
    "hubert",
    "unispeech",
    "unispeech-sat",
    "wav2vec2",
    "wav2vec2-bert",
    "wav2vec2-conformer",
    "wavlm",
})


def _sniff(info: Any) -> bool:
    return (
        hf_has_task(info, "feature-extraction")
        and hf_model_type(info) in _AUDIO_MODEL_TYPES
    )


def _capabilities(repo_id: str, info: Any, revision: str | None) -> dict[str, Any]:
    return {
        "device": "auto",
        "memory_gb": 1.0,
        "max_duration_seconds": 60.0,
        "supports_text_embeddings_too": hf_model_type(info) == "clap",
    }


HF_PLUGIN = simple_plugin(
    modality="audio/embedding",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    # 105: between embedding/text (110) and image-generation file-pattern (100).
    # Wins over text/classification (200, catch-all). Loses to file-pattern
    # plugins at 100 so a multi-purpose repo with model_index.json still
    # resolves as image/generation.
    priority=105,
    sniff=_sniff,
    description="Audio embedder",
    capabilities=_capabilities,
    # Pull preprocessor_config.json (mandatory for AutoFeatureExtractor load)
    # and *.py so trust_remote_code paths can read custom feature extractors (MERT).
    allow_patterns=transformers_patterns(
        "preprocessor_config.json",
        "*.py",
        "tokenizer*",
        "vocab*",
        "merges*",
        "spiece.model",
    ),
    search_tag="feature-extraction",
    search_keep=lambda repo: bool(hf_tags(repo) & _AUDIO_MODEL_TYPES),
)
