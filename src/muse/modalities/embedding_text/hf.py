"""HF resolver plugin for sentence-transformers embedding/text models.

Sniffs HF repos for the `sentence-transformers` tag or the
`sentence_transformers_config.json` sibling file, and synthesizes a
manifest that targets SentenceTransformerModel. No variants; one
manifest per repo.

Loaded via single-file import; must not use relative imports.
See docs/HF_PLUGINS.md for the authoring rules.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import hf_architectures, hf_has_task, hf_tags
from muse.modalities._common.hf_plugin_helpers import (
    has_sibling,
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.embedding_text.runtimes.sentence_transformers"
    ":SentenceTransformerModel"
)
_PIP_EXTRAS = ("torch>=2.1.0", "sentence-transformers>=5.0.0")
_ST_MARKER_FILES = (
    "sentence_transformers_config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "modules.json",
)


def _is_reranker(info: Any) -> bool:
    """sentence-transformers v4+ tags CrossEncoder repos with the library
    name too; those belong to text/rerank (priority 115, sniffed after us).
    Decided by tags only: the `cross-encoder` tag, the `text-ranking` task,
    or the `text-classification` task (a sentence-transformers repo with
    that task is a CrossEncoder; an embedder is `sentence-similarity` or
    `feature-extraction`)."""
    tags = hf_tags(info)
    return (
        "cross-encoder" in tags
        or hf_has_task(info, "text-ranking")
        or hf_has_task(info, "text-classification")
    )


def _sniff(info: Any) -> bool:
    if _is_reranker(info):
        return False
    if "sentence-transformers" in hf_tags(info):
        return True
    if any(a.endswith("ForSequenceClassification") for a in hf_architectures(info)):
        return False
    return any(has_sibling(info, name) for name in _ST_MARKER_FILES)


HF_PLUGIN = simple_plugin(
    modality="embedding/text",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    priority=110,
    sniff=_sniff,
    description="Sentence-Transformers",
    # SentencePiece tokenizers (*.model) + dynamic modules (*.py, inert unless
    # trust_remote_code is enabled by a curated overlay, e.g. Nomic/Jina).
    allow_patterns=transformers_patterns("*.model", "*.py"),
    search_tag="sentence-transformers",
)
