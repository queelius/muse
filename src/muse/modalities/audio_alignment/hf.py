"""Hugging Face resolver for Qwen3 forced-alignment checkpoints."""
from __future__ import annotations

import re
from typing import Any, Iterable

from huggingface_hub import HfApi

from muse.core.hf_plugin_helpers import hf_model_id, hf_repo_license
from muse.core.resolvers import ResolverError, SearchResult
from muse.modalities._common.hf_plugin_helpers import (
    has_required_files,
    simple_plugin,
)


_RUNTIME = (
    "muse.modalities.audio_alignment.runtimes.qwen3_forced_aligner"
    ":Qwen3ForcedAlignerRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.11",
    "torchcodec>=0.12",
    "transformers>=5.13.0",
    "nagisa>=0.2.11",
    "soynlp>=0.0.493",
)
_REPO_NAME = "qwen/qwen3-forcedaligner-0.6b-hf"
_REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
_ALLOW_PATTERNS = (
    *_REQUIRED_FILES,
    "chat_template.jinja",
    "README.md",
)
_SUPPORTED_LANGUAGES = (
    "English",
    "Chinese",
    "Cantonese",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Portuguese",
    "Russian",
    "Spanish",
)
_capabilities = {
    "device": "auto",
    "memory_gb": 4.0,
    "sample_rate": 16000,
    "max_duration_seconds": 300.0,
    "max_input_tokens": 8192,
    "max_reference_words": 2048,
    "word_timestamps": True,
    "confidence": True,
    "supported_languages": list(_SUPPORTED_LANGUAGES),
}


def _is_supported_name(repo_id: str) -> bool:
    return repo_id.lower() == _REPO_NAME


def _sniff(info: Any) -> bool:
    repo_id = getattr(info, "id", "") or ""
    return _is_supported_name(repo_id) and has_required_files(info, _REQUIRED_FILES)


def _validate(repo_id: str, variant: str | None, info: Any) -> None:
    if not _is_supported_name(repo_id):
        raise ResolverError(
            f"unsupported audio-alignment checkpoint shape for {repo_id!r}"
        )


def _matches_query(query: str) -> bool:
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    haystack = (
        "qwen qwen3 forced aligner alignment audio speech timestamps "
        "word audiobook reference transcript"
    )
    return all(token in haystack for token in tokens)


def _search(
    api: HfApi,
    query: str,
    *,
    sort: str,
    limit: int,
) -> Iterable[SearchResult]:
    if limit <= 0 or not _matches_query(query):
        return
    for repo in api.list_models(
        search="Qwen3-ForcedAligner",
        sort=sort,
        limit=None,
        full=True,
    ):
        if not _is_supported_name(repo.id):
            continue
        siblings = getattr(repo, "siblings", None)
        info = repo if siblings else api.model_info(repo.id)
        if not has_required_files(info, _REQUIRED_FILES):
            continue
        yield SearchResult(
            uri=f"hf://{repo.id}",
            model_id=hf_model_id(repo.id),
            modality="audio/alignment",
            size_gb=1.84,
            downloads=getattr(info, "downloads", None),
            license=hf_repo_license(info),
            description="Qwen3 ForcedAligner 0.6B word-level timestamps",
            metadata={
                "likes": getattr(info, "likes", None),
                "last_modified": getattr(info, "last_modified", None),
            },
        )
        return


HF_PLUGIN = simple_plugin(
    modality="audio/alignment",
    runtime_path=_RUNTIME,
    pip_extras=_PIP_EXTRAS,
    system_packages=("ffmpeg",),
    priority=90,
    sniff=_sniff,
    validate=_validate,
    required_files=_REQUIRED_FILES,
    description="Qwen3 ForcedAligner 0.6B reference-text word alignment",
    capabilities=_capabilities,
    allow_patterns=_ALLOW_PATTERNS,
    search=_search,
)
