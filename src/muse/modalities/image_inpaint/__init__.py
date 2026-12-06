"""Image inpainting modality (``image/inpaint``): mask-guided object/text/watermark removal.

Wire contract (multipart/form-data):
- ``POST /v1/images/inpaint``: ``image`` + ``mask`` (white = erase/fill) ->
  JSON (``object: "image.inpaint"`` with ``data[].b64_json``) or raw ``image/png``.

Bundled model:
- ``lama-inpaint`` (Samsung Big-LaMa TorchScript runtime, Apache-2.0)
"""
from muse.modalities.image_inpaint.client import InpaintClient
from muse.modalities.image_inpaint.protocol import (
    ImageInpaintModel,
    InpaintOptions,
    InpaintResult,
)
from muse.modalities.image_inpaint.routes import build_router

MODALITY = "image/inpaint"

# AST-read by discovery; keep as a literal tuple of paths.
MODEL_OPTIONAL_PATHS = ("/v1/images/inpaint",)

DISCOVERY = {
    "summary": (
        "Mask-guided image inpainting for fast, clean removal of objects, text, "
        "watermarks, seams, and blemishes using Big-LaMa (Apache-2.0)."
    ),
    "use_for": [
        "removing unwanted objects, text, captions, logos, or watermarks with a binary mask",
        "seamlessly filling damaged or masked regions without diffusion hallucination",
    ],
    "not_for": [
        "text-prompted image generation or creative re-styling (use image/generation)",
        "removing backgrounds to transparent RGBA (use image/matting)",
    ],
    "routes": [
        {
            "method": "POST",
            "path": "/v1/images/inpaint",
            "request_content_type": "multipart/form-data",
            "response_content_type": "application/json",
            "compat": None,
            "mcp_tool": "muse_inpaint_image",
            "file_fields": ["image", "mask"],
            "media_fields": ["data[].b64_json"],
            "example": {
                "model": "<model>",
                "dilate_mask": 4,
            },
        },
    ],
}


def _probe_call(model):
    """Inpaint a 16x16 white square on a synthetic 64x64 RGB image."""
    import numpy as np
    from PIL import Image

    arr = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr[24:40, 24:40] = (240, 40, 40)
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[24:40, 24:40] = 255
    result = model.inpaint(
        Image.fromarray(arr, mode="RGB"),
        Image.fromarray(mask_arr, mode="L"),
        InpaintOptions(),
    )
    assert result.width == 64 and result.height == 64
    return {
        "width": result.width,
        "height": result.height,
        "masked_fraction": result.masked_fraction,
    }


PROBE_DEFAULTS = {
    "shape": "64x64 synthetic RGB image with 16x16 center mask",
    "call": _probe_call,
}

__all__ = [
    "MODALITY",
    "MODEL_OPTIONAL_PATHS",
    "DISCOVERY",
    "PROBE_DEFAULTS",
    "build_router",
    "InpaintClient",
    "ImageInpaintModel",
    "InpaintOptions",
    "InpaintResult",
]
