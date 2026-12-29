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

from typing import Any

from muse.core.hf_plugin_helpers import (
    hf_architectures,
    hf_config,
    hf_has_task,
    hf_tags,
)
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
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


def _local_nli_from_config(info: Any) -> bool:
    """True for a local (tagless) sequence-classification dir whose config.json
    declares NLI labels (entailment + contradiction)."""
    if getattr(info, "_is_local", False) is not True:
        return False
    if hf_has_task(info, "text-classification"):
        return False
    if not any(a.endswith("ForSequenceClassification") for a in hf_architectures(info)):
        return False
    id2label = hf_config(info).get("id2label")
    if not isinstance(id2label, dict):
        return False
    labels = {str(v).strip().lower() for v in id2label.values()}
    return "entailment" in labels and "contradiction" in labels


def _is_zero_shot(info: Any) -> bool:
    """True when the repo declares the zero-shot-classification task (or is a
    local tagless NLI checkpoint whose config.json declares entailment +
    contradiction labels)."""
    return hf_has_task(info, "zero-shot-classification") or _local_nli_from_config(info)


def _sniff(info: Any) -> bool:
    if _is_zero_shot(info):
        return True
    if not hf_has_task(info, "text-classification"):
        return False
    # Cross-encoder rerankers often carry `text-classification` alongside
    # `cross-encoder` or `text-ranking`; leave them to `text/rerank`.
    tags = hf_tags(info)
    if "cross-encoder" in tags or hf_has_task(info, "text-ranking"):
        return False
    return True


def _capabilities(repo_id: str, info: Any, revision: str | None) -> dict[str, Any]:
    is_zs = _is_zero_shot(info)
    return {
        "supports_classification": not is_zs,
        "supports_zero_shot": is_zs,
    }


def _description(repo_id: str, info: Any) -> str:
    if _is_zero_shot(info):
        return f"Zero-shot classifier (NLI): {repo_id}"
    return f"Text classifier: {repo_id}"


def _resolve_runtime(repo_id: str, info: Any) -> str:
    return _ZERO_SHOT_RUNTIME if _is_zero_shot(info) else _CLASSIFIER_RUNTIME


HF_PLUGIN = simple_plugin(
    modality="text/classification",
    # Top-level runtime_path metadata is the catch-all classifier;
    # resolve_runtime picks the zero-shot variant per-repo when appropriate.
    runtime_path=_CLASSIFIER_RUNTIME,
    resolve_runtime=_resolve_runtime,
    pip_extras=_PIP_EXTRAS,
    priority=200,
    sniff=_sniff,
    description=_description,
    capabilities=_capabilities,
    # SentencePiece tokenizers (DeBERTa-v3 spm.model, XLM-R sentencepiece.bpe.model).
    allow_patterns=transformers_patterns("*.model"),
    search_tag="text-classification",
)
