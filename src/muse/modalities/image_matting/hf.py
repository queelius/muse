"""HF resolver plugin for neural foreground matting / background removal models
(the BiRefNet architecture, which RMBG-2.0 also uses).

Loaded via single-file import; no relative imports.
Sniff: the repo's config declares the `BiRefNet` architecture class (read
from config.json by the Hub). The repo name is never consulted, so it never
captures SAM / SegFormer / Mask2Former repos. Priority 95: below promptable
segmenters (110) and i2i upscalers (105).

The runtime's input size (1024) and memory sized from the weights on disk
apply unless a curated entry states otherwise (a 2048 px HR checkpoint
needs `input_size: 2048`).
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import hf_architectures, hf_tags
from muse.modalities._common.hf_plugin_helpers import (
    simple_plugin,
    transformers_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.image_matting.runtimes.birefnet:BiRefNetRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "transformers>=4.40.0",
    "Pillow>=10.0",
    "numpy",
    "einops",
    "timm",
    "kornia",
)
_ARCHITECTURES = frozenset({"birefnet"})
_capabilities = {
    "device": "auto",
    "trust_remote_code": True,  # required by this runtime, authorized by the catalog
    "supports_defringe": True,
    "supports_hard_alpha": True,
    "supports_crop": True,
}


def _sniff(info: Any) -> bool:
    return any(name.lower() in _ARCHITECTURES for name in hf_architectures(info))


HF_PLUGIN = simple_plugin(
    modality="image/matting",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    priority=95,
    sniff=_sniff,
    description="Foreground matting / background removal",
    capabilities=_capabilities,
    allow_patterns=transformers_patterns("*.py"),
    search_tag="image-segmentation",
    search_keep=lambda repo: "birefnet" in hf_tags(repo),
)
