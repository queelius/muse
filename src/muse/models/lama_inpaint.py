"""lama-inpaint: Samsung Big-LaMa TorchScript image inpainting model.

Serves ``POST /v1/images/inpaint`` using ``fashn-ai/LaMa`` (``big-lama.pt``,
Apache-2.0). Removes unwanted objects, text, captions, watermarks, and
blemishes given a binary mask with fast Fourier convolutions (~50 ms on GPU,
~1 GB VRAM) and zero diffusion hallucination.

The Model class is ``LamaInpaintModel``.
"""
from muse.modalities.image_inpaint.runtimes.lama import LamaInpaintModel as Model


MANIFEST = {
    "model_id": "lama-inpaint",
    "modality": "image/inpaint",
    "hf_repo": "fashn-ai/LaMa",
    "revision": "da55aaf971ce271b42eddca79831e0f646c7711e",
    "description": (
        "Big-LaMa (Large Mask Inpainting): fast, hallucination-free mask-guided "
        "object, text, and watermark removal. ~1.0 GB VRAM, Apache-2.0."
    ),
    "summary": "Fast mask-guided removal of objects, text, watermarks, and blemishes without diffusion hallucination",
    "strengths": [
        "Fast single-pass Fourier convolution inpainting (~50-150 ms on GPU at ~1 GB VRAM)",
        "Preserves unmasked pixels exactly and handles large masks / arbitrary resolutions",
        "Zero wrapper dependencies (pure PyTorch TorchScript + Pillow + NumPy), Apache-2.0",
    ],
    "limits": [
        "Erases and fills structurally using surrounding textures; does not take text prompts",
        "Very large complex semantic gaps (e.g. inventing a new face) are better suited to image/generation edits",
    ],
    "quality_tier": "good",
    "license": "Apache-2.0",
    "pip_extras": (
        "torch>=2.1.0,<2.16",
        "Pillow>=10.0",
        "numpy>=1.24.0",
    ),
    "system_packages": (),
    "capabilities": {
        "device": "auto",
        "memory_gb": 1.0,
        "size_multiple": 8,
        "supports_mask_dilation": True,
        "supports_arbitrary_resolution": True,
    },
}
