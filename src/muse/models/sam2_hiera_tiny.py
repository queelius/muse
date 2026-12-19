"""facebook/sam2-hiera-tiny bundled model script.

SAM-2 Hiera tiny is a ~40MB promptable segmenter from Meta (Apache
2.0). It runs comfortably on CPU for low-throughput use; for batch
work it's faster on a small GPU.

The Model class aliases the generic ``SAM2Runtime`` (over
``transformers.AutoModelForMaskGeneration`` + ``AutoProcessor``);
``load_backend`` merges ``model_id`` and ``MANIFEST["capabilities"]``
into its constructor. Heavy ML imports remain deferred inside
``SAM2Runtime``.
"""
from __future__ import annotations

from muse.modalities.image_segmentation.runtimes.sam2_runtime import (
    SAM2Runtime as Model,
)


MANIFEST = {
    "model_id": "sam2-hiera-tiny",
    "modality": "image/segmentation",
    "hf_repo": "facebook/sam2-hiera-tiny",
    "revision": "7c218beaf0bb87874785f32b582f640134fc1c09",
    "description": (
        "SAM-2 Hiera tiny: ~40MB promptable segmentation, Apache 2.0"
    ),
    "summary": "Object masks from points or boxes, or automatic masks for the whole image",
    "strengths": [
        "Point, box and automatic modes",
        "Tiny and fast, ~0.8 GB, CPU-friendly",
        "PNG or compact run-length masks; Apache 2.0",
    ],
    "limits": [
        "No text prompts: cannot segment an object by name",
        "Coarser masks than sam2.1-hiera-large",
    ],
    "quality_tier": "draft",
    "license": "Apache 2.0",
    "pip_extras": (
        "torch>=2.1.0",
        "transformers>=4.43.0",
        "Pillow>=9.1.0",
        "numpy",
    ),
    "system_packages": (),
    "capabilities": {
        "device": "auto",
        "max_masks": 64,
        "supports_text_prompts": False,
        "supports_point_prompts": True,
        "supports_box_prompts": True,
        "supports_automatic": True,
        "memory_gb": 0.8,
    },
    "allow_patterns": [
        "*.safetensors", "*.json", "*.txt",
        "preprocessor_config.json",
    ],
}
