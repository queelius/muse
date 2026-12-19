"""HF resolver plugin for cross-encoder rerankers.

Sniffs HF repos with the `cross-encoder` tag or the `text-ranking` task
(pipeline_tag or tag). A reranker published only under
`text-classification` is not recognized from metadata; pull it with
`--modality text/rerank`. The repo name is never consulted. `max_length`
is left to the runtime, which reads the tokenizer's limit at load.

Priority 115: sniffed AFTER embedding/text (110; lower runs first), whose
sniff therefore declines cross-encoder / text-ranking / "rerank" repos
that also carry the sentence-transformers tag. Sniffed before
text/classification (200, catch-all).

Loaded via single-file import; no relative imports. See
docs/HF_PLUGINS.md for authoring rules.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import hf_has_task, hf_tags
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.text_rerank.runtimes.cross_encoder:CrossEncoderRuntime"
)
_PIP_EXTRAS = ("torch>=2.1.0", "sentence-transformers>=5.0.0")
_capabilities = {"device": "auto"}


def _sniff(info: Any) -> bool:
    tags = hf_tags(info)
    if "cross-encoder" in tags or hf_has_task(info, "text-ranking"):
        return True
    # A sentence-transformers repo whose task is text-classification is a
    # CrossEncoder (embedders are sentence-similarity / feature-extraction).
    return "sentence-transformers" in tags and hf_has_task(info, "text-classification")


HF_PLUGIN = simple_plugin(
    modality="text/rerank",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    # 115: more specific than embedding/text (110); wins over
    # text/classification (200, catch-all). Loses to file-pattern
    # plugins at 100 (GGUF, faster-whisper, diffusers).
    priority=115,
    sniff=_sniff,
    description="Cross-encoder reranker",
    capabilities=_capabilities,
    # Tokenizer files, including SentencePiece (*.model) and dynamic modules (*.py).
    allow_patterns=transformers_patterns("tokenizer*", "*.model", "*.py"),
    search_tag="cross-encoder",
)
