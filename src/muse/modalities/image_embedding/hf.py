"""HF resolver plugin for image embedders.

Sniffs HF repos that ship an image processor (preprocessor_config.json
sibling) AND carry one of the relevant task tags
(`image-feature-extraction`, `feature-extraction`, or
`image-classification`). The dual check stops text-only feature
extractors and pure-classifier repos that don't ship image processors
from being picked up.

Capabilities never come from the repo name. `supports_text_embeddings_too`
is true for joint image-text architectures (config `model_type` in
`_JOINT_TEXT_MODEL_TYPES`). The embedding width is detected by the runtime
from the loaded model config; `image_size` is left to the image processor.

Priority 105: between embedding/text (110) and image-generation
file-pattern (100). Loses to file-pattern plugins (GGUF,
faster-whisper, diffusers) so a multi-purpose repo that also ships a
diffusers pipeline still resolves as image/generation.

Loaded via single-file import; no relative imports. See
docs/HF_PLUGINS.md for authoring rules.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import hf_model_type
from muse.modalities._common.hf_plugin_helpers import (
    has_sibling,
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.image_embedding.runtimes.transformers_image"
    ":ImageEmbeddingRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    # Transformers 5 image processors use torchvision-backed operations.
    "torchvision>=0.16.0",
    "transformers>=4.36.0",
    "Pillow>=9.1.0",
)

_RELEVANT_TAGS = (
    "image-feature-extraction",
    "feature-extraction",
    "image-classification",
)

# transformers model_type values of joint image-text encoders (CLIP-style
# contrastive models that also embed text).
_JOINT_TEXT_MODEL_TYPES = frozenset({
    "align", "altclip", "chinese_clip", "clip", "siglip", "siglip2",
})


def _sniff(info: Any) -> bool:
    tags = getattr(info, "tags", None) or []
    return has_sibling(info, "preprocessor_config.json") and any(
        t in tags for t in _RELEVANT_TAGS
    )


def _capabilities(repo_id: str, info: Any, revision: str | None) -> dict[str, Any]:
    return {
        "device": "auto",
        "memory_gb": 1.0,
        "supports_text_embeddings_too": hf_model_type(info) in _JOINT_TEXT_MODEL_TYPES,
    }


HF_PLUGIN = simple_plugin(
    modality="image/embedding",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    # 105: between embedding/text (110) and image-generation file-pattern (100).
    # Wins over text/classification (200, catch-all). Loses to file-pattern
    # plugins at 100 so a multi-purpose repo with model_index.json still
    # resolves as image/generation.
    priority=105,
    sniff=_sniff,
    description="Image embedder",
    capabilities=_capabilities,
    # Pull preprocessor_config.json (mandatory for AutoImageProcessor /
    # AutoProcessor load) plus any tokenizer files for CLIP-shaped composites.
    allow_patterns=transformers_patterns(
        "preprocessor_config.json",
        "tokenizer*",
        "vocab*",
        "merges*",
        "spiece.model",
    ),
    search_tag="image-feature-extraction",
)
