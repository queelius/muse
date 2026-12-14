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

from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.resolvers import ResolvedModel, SearchResult, hf_commit_revision
from muse.core.hf_plugin_helpers import (
    hf_has_task,
    hf_model_id,
    hf_model_type,
    hf_repo_license,
    hf_tag_search,
    hf_tags,
    transformers_allow_patterns,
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


def _sniff(info) -> bool:
    if not hf_has_task(info, "feature-extraction"):
        return False
    return hf_model_type(info) in _AUDIO_MODEL_TYPES


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    capabilities: dict[str, Any] = {
        "device": "auto",
        "memory_gb": 1.0,
        "max_duration_seconds": 60.0,
        "supports_text_embeddings_too": hf_model_type(info) == "clap",
    }
    revision = hf_commit_revision(info)

    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "audio/embedding",
        "hf_repo": repo_id,
        "description": f"Audio embedder: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        # Prefer safetensors. Pull preprocessor_config.json (mandatory
        # for AutoFeatureExtractor load). Include *.py so trust_remote_code
        # paths can read the custom feature extractor (e.g. MERT).
        allow_patterns = transformers_allow_patterns(info)
        allow_patterns.extend([
            "preprocessor_config.json",
            "*.py",
            "tokenizer*", "vocab*", "merges*", "spiece.model",
        ])
        download_kwargs = {
            "repo_id": repo_id,
            "allow_patterns": allow_patterns,
            "cache_dir": str(cache_root) if cache_root else None,
        }
        if revision is not None:
            download_kwargs["revision"] = revision
        return Path(snapshot_download(**download_kwargs))

    return ResolvedModel(
        manifest=manifest,
        backend_path=_RUNTIME_PATH,
        download=_download,
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    """Search HuggingFace for feature-extraction repos of audio encoders.

    Filter: feature-extraction task tag. Keeps repos whose tags include an
    audio encoder model_type (the Hub tags each repo with its model_type).
    """
    return hf_tag_search(
        api, query, sort=sort, limit=limit,
        tag="feature-extraction", modality="audio/embedding",
        keep=lambda repo: bool(hf_tags(repo) & _AUDIO_MODEL_TYPES),
    )


HF_PLUGIN = {
    "modality": "audio/embedding",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    # 105: between embedding/text (110) and image-generation file-pattern (100).
    # Wins over text/classification (200, catch-all). Loses to file-pattern
    # plugins at 100 so a multi-purpose repo with model_index.json still
    # resolves as image/generation.
    "priority": 105,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
