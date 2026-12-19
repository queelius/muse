"""HF resolver plugin for diffusers-shape image upscalers.

Sniffs HF repos whose `model_index.json` declares the diffusers pipeline
class `StableDiffusionUpscalePipeline` (read from the Hub's config
summary). The class, not the repo name, tells an upscaler from a regular
image-to-image checkpoint with the same file shape. The capabilities are
that pipeline's fixed 4x scale and defaults.

Priority 105: between image/animation (110) and image/generation (100).

GAN-based upscalers (AuraSR, Real-ESRGAN) have non-diffusers shapes
and are NOT claimed by this plugin. They need their own runtime
classes; deferred to v1.next.

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import diffusers_pipeline_class
from muse.core.resolvers import ResolverError
from muse.modalities._common.hf_plugin_helpers import (
    diffusers_patterns,
    has_sibling,
    simple_plugin,
)


_RUNTIME_PATH = (
    "muse.modalities.image_upscale.runtimes.diffusers_upscaler"
    ":DiffusersUpscaleRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "diffusers>=0.27.0",
    "transformers>=4.36.0",
    "accelerate",
    "Pillow",
    "safetensors",
)
_PIPELINE_CLASSES = frozenset({"StableDiffusionUpscalePipeline"})

# Defaults for StableDiffusionUpscalePipeline (fixed 4x).
_capabilities = {
    "default_scale": 4,
    "supported_scales": [4],
    "default_steps": 20,
    "default_guidance": 9.0,
    "device": "cuda",
    "memory_gb": 6.0,
}


def _sniff(info: Any) -> bool:
    return (
        has_sibling(info, "model_index.json")
        and diffusers_pipeline_class(info) in _PIPELINE_CLASSES
    )


def _validate(repo_id: str, variant: str | None, info: Any) -> None:
    pipeline_class = diffusers_pipeline_class(info)
    if pipeline_class not in _PIPELINE_CLASSES:
        raise ResolverError(
            f"image/upscale serves {', '.join(sorted(_PIPELINE_CLASSES))} repos "
            f"only; {repo_id!r} declares diffusers pipeline class {pipeline_class!r}"
        )


HF_PLUGIN = simple_plugin(
    modality="image/upscale",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    priority=105,
    sniff=_sniff,
    validate=_validate,
    description="Diffusers super-resolution upscaler",
    capabilities=_capabilities,
    # Include T5 SentencePiece tokenizers (*/*.model) and .bin fallbacks.
    allow_patterns=diffusers_patterns("*/*.model", include_bin=True),
    search_tag="image-to-image",
    search_keep=lambda repo: diffusers_pipeline_class(repo) in _PIPELINE_CLASSES,
)
