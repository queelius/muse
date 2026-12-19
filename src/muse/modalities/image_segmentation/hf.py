"""HF resolver plugin for promptable segmenters (SAM / SAM-2 family).

The one runtime, ``SAM2Runtime``, loads ``AutoModelForMaskGeneration``,
so the sniff claims only repos that model class can serve: the
``mask-generation`` task, plus ``image-segmentation`` repos whose config
``model_type`` is a SAM architecture. Semantic/panoptic segmenters
(SegFormer, Mask2Former, OneFormer, BiRefNet, DETR-panoptic) and CLIPSeg
are not claimed: they would install and then fail to load. The repo name
is never consulted.

Capabilities are the prompt kinds the runtime supports for every SAM
checkpoint. The default mask cap is the runtime's; memory is sized from
the weights on disk until the probe measures it.

Priority 110: equal to image/animation; the tag-set is unique to
segmenters so collisions with i2i upscalers (priority 105) do not
arise in practice.

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import hf_has_task, hf_model_type
from muse.modalities._common.hf_plugin_helpers import simple_plugin


_RUNTIME_PATH = (
    "muse.modalities.image_segmentation.runtimes.sam2_runtime"
    ":SAM2Runtime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "transformers>=4.43.0",
    "Pillow>=9.1.0",
    "numpy",
)

# transformers model_type values AutoModelForMaskGeneration serves.
_SAM_MODEL_TYPES = frozenset({"sam", "sam2", "sam_hq"})
_capabilities = {
    "device": "auto",
    "supports_text_prompts": False,
    "supports_point_prompts": True,
    "supports_box_prompts": True,
    "supports_automatic": True,
}


def _sniff(info: Any) -> bool:
    if hf_has_task(info, "mask-generation"):
        return True
    return (
        hf_has_task(info, "image-segmentation")
        and hf_model_type(info) in _SAM_MODEL_TYPES
    )


HF_PLUGIN = simple_plugin(
    modality="image/segmentation",
    runtime_path=_RUNTIME_PATH,
    pip_extras=_PIP_EXTRAS,
    priority=110,
    sniff=_sniff,
    description="Promptable segmenter",
    capabilities=_capabilities,
    allow_patterns=(
        "*.safetensors",
        "*.json",
        "*.txt",
        "preprocessor_config.json",
    ),
    search_tag="mask-generation",
)
