"""HF resolver plugin for HF text-classification models.

Task-based sniff (pipeline_tag or tag) with two-way dispatch:

  - The `zero-shot-classification` task resolves to the
    HFZeroShotPipeline runtime with supports_zero_shot=True.
  - Otherwise the `text-classification` task resolves to
    HFTextClassifier with supports_classification=True.

The repo name is never consulted. An NLI checkpoint published only under
`text-classification` resolves as a classifier; a curated entry is the
place to state otherwise.

Priority 200 so this plugin runs LAST after more specific shapes
(GGUF file pattern, faster-whisper CT2 shape, sentence-transformers
config) have had their chance.

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.resolvers import ResolvedModel, SearchResult, hf_commit_revision
from muse.core.hf_plugin_helpers import (
    hf_has_task,
    hf_model_id,
    hf_repo_license,
    hf_tag_search,
    hf_tags,
    transformers_allow_patterns,
)


_CLASSIFIER_RUNTIME = (
    "muse.modalities.text_classification.runtimes.hf_text_classifier"
    ":HFTextClassifier"
)
_ZERO_SHOT_RUNTIME = (
    "muse.modalities.text_classification.runtimes.hf_zero_shot"
    ":HFZeroShotPipeline"
)
_PIP_EXTRAS = ("transformers>=4.36.0", "torch>=2.1.0")

def _sniff(info) -> bool:
    if hf_has_task(info, "zero-shot-classification"):
        return True
    if not hf_has_task(info, "text-classification"):
        return False
    # Cross-encoder rerankers often carry `text-classification` alongside
    # `cross-encoder` or `text-ranking`; leave them to `text/rerank`.
    tags = hf_tags(info)
    if "cross-encoder" in tags or hf_has_task(info, "text-ranking"):
        return False
    return True


def _is_zero_shot(info) -> bool:
    """True when the repo declares the zero-shot-classification task."""
    return hf_has_task(info, "zero-shot-classification")


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    revision = hf_commit_revision(info)
    is_zs = _is_zero_shot(info)
    runtime_path = _ZERO_SHOT_RUNTIME if is_zs else _CLASSIFIER_RUNTIME
    capabilities: dict = {
        "supports_classification": not is_zs,
        "supports_zero_shot": is_zs,
    }
    description = (
        f"Zero-shot classifier (NLI): {repo_id}" if is_zs
        else f"Text classifier: {repo_id}"
    )
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "text/classification",
        "hf_repo": repo_id,
        "description": description,
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        allow_patterns = transformers_allow_patterns(info)
        # SentencePiece tokenizers (DeBERTa-v3 spm.model, XLM-R
        # sentencepiece.bpe.model) often ship without a tokenizer.json.
        allow_patterns.append("*.model")
        return Path(snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            cache_dir=str(cache_root) if cache_root else None,
            revision=revision,
        ))

    return ResolvedModel(
        manifest=manifest,
        backend_path=runtime_path,
        download=_download,
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    return hf_tag_search(
        api, query, sort=sort, limit=limit,
        tag="text-classification", modality="text/classification",
    )


HF_PLUGIN = {
    "modality": "text/classification",
    # Top-level runtime_path metadata is the catch-all classifier;
    # _resolve() picks the zero-shot variant per-repo when appropriate.
    "runtime_path": _CLASSIFIER_RUNTIME,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 200,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
