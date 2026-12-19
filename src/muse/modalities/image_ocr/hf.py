"""HF resolver plugin for image/ocr.

Sniffs the canonical `image-to-text` task (pipeline_tag or tag) for
vision-encoder + text-decoder OCR models. The repo name is never
consulted: a checkpoint without the task needs `--modality image/ocr`.
`supports_math` and `supports_handwritten` are not in repo metadata, so
only curated entries set them.

Does NOT claim `image-text-to-text` tag (those are VLMs, future #97
image/description modality). The exclusion is explicit because some
VLM repos still carry the older `image-to-text` tag too; we want to
leave VLM dispatch to the VLM modality when it lands.

Priority 110: tag-based, more specific than the text-classification
catch-all (200) but loses to file-pattern plugins (100). Same slot as
image_segmentation, audio_embedding.

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

from muse.core.hf_plugin_helpers import hf_has_task
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.image_ocr.runtimes.hf_vision2seq:HFVision2SeqRuntime"
)
# torchvision is required by transformers.AutoImageProcessor on the
# split-component path (repos that lack preprocessor_config.json, like
# TexTeller and other older vision-encoder-decoder OCR repos).
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "torchvision>=0.16.0",
    "transformers>=4.40.0",
    "Pillow",
)
_capabilities = {"device": "auto"}


HF_PLUGIN = simple_plugin(
    modality="image/ocr",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    # 110: tag-based, more specific than text-classification (200)
    # but loses to file-pattern plugins (100).
    priority=110,
    # `image-to-text` -> OCR shape (vision-encoder-decoder). A repo tagged
    # only `image-text-to-text` is a VLM and is left to chat/completion.
    sniff=lambda info: hf_has_task(info, "image-to-text"),
    description="OCR model",
    capabilities=_capabilities,
    allow_patterns=transformers_patterns(
        "tokenizer*",
        "spiece.model",
        "preprocessor_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
    ),
    search_tag="image-to-text",
)
