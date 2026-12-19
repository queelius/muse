"""LaMa (Big-LaMa TorchScript) mask-guided image inpainting runtime.

Loads ``big-lama.pt`` directly via ``torch.jit.load`` with zero extra wrapper
dependencies (only ``torch``, ``numpy``, and ``Pillow``). Handles arbitrary
resolutions by reflect-padding to a multiple of 8, runs under
``torch.inference_mode()``, and composites unmasked pixels directly from the
source image so untouched regions stay pixel-exact.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from muse.core.runtime_helpers import (
    LoadTimer,
    select_device,
    set_inference_mode,
)
from muse.modalities.image_inpaint.protocol import InpaintOptions, InpaintResult

logger = logging.getLogger(__name__)

# Deferred-import sentinels (patched by unit tests).
torch: Any = None
np: Any = None
PILImage: Any = None
PILImageFilter: Any = None

_WEIGHT_FILENAME = "big-lama.pt"
_PAD_MODULO = 8


def _ensure_deps() -> None:
    global torch, np, PILImage, PILImageFilter
    if torch is None:
        try:
            import torch as _torch  # noqa: PLC0415
            torch = _torch
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "LamaInpaintModel requires torch; run `muse pull lama-inpaint`"
            ) from exc
    if np is None:
        try:
            import numpy as _np  # noqa: PLC0415
            np = _np
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "LamaInpaintModel requires numpy; run `muse pull lama-inpaint`"
            ) from exc
    if PILImage is None or PILImageFilter is None:
        try:
            from PIL import Image as _Image  # noqa: PLC0415
            from PIL import ImageFilter as _ImageFilter  # noqa: PLC0415
            PILImage = _Image
            PILImageFilter = _ImageFilter
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "LamaInpaintModel requires Pillow; run `muse pull lama-inpaint`"
            ) from exc


def _find_checkpoint(local_dir: str | None, hf_repo: str) -> str:
    if local_dir:
        candidate = Path(local_dir) / _WEIGHT_FILENAME
        if candidate.is_file():
            return str(candidate)
        pts = sorted(Path(local_dir).glob("*.pt"))
        if pts:
            return str(pts[0])
        raise FileNotFoundError(
            f"No {_WEIGHT_FILENAME} found inside local_dir={local_dir!r}"
        )
    if os.path.isfile(hf_repo):
        return hf_repo
    raise FileNotFoundError(
        f"LamaInpaintModel requires pulled local_dir containing {_WEIGHT_FILENAME} "
        f"(hf_repo={hf_repo!r})"
    )


def _pad_to_modulo(arr: Any, modulo: int = _PAD_MODULO, *, mode: str = "reflect") -> Any:
    """Pad an ``[H, W, ...]`` numpy array on bottom/right to a multiple of ``modulo``."""
    h, w = arr.shape[:2]
    pad_h = (modulo - (h % modulo)) % modulo
    pad_w = (modulo - (w % modulo)) % modulo
    if pad_h == 0 and pad_w == 0:
        return arr
    pad_spec = [(0, pad_h), (0, pad_w)] + [(0, 0)] * (arr.ndim - 2)
    effective_mode = mode if (h > pad_h and w > pad_w) else "edge"
    if mode == "constant":
        return np.pad(arr, pad_spec, mode="constant", constant_values=0)
    return np.pad(arr, pad_spec, mode=effective_mode)


def _load_torchscript(
    ckpt_path: str,
    device: str,
    torch_module: Any,
) -> Any:
    """Load a TorchScript checkpoint across PyTorch <2.16 and 2.16+.

    PyTorch 2.16 removed ``torch.jit.load`` from the public ``torch.jit``
    namespace while retaining ``torch.jit._serialization.load``. Fall back
    to the private loader when present, otherwise fail with an actionable
    error pointing to the isolated ``torch<2.16`` venv.
    """
    jit = getattr(torch_module, "jit", None)
    loader = getattr(jit, "load", None)
    if not callable(loader):
        serialization = getattr(jit, "_serialization", None)
        loader = getattr(serialization, "load", None)
    if not callable(loader):
        raise RuntimeError(
            "LamaInpaintModel requires TorchScript loading (torch.jit.load), "
            "which is unavailable in this PyTorch build; install torch<2.16 "
            "(run `muse pull lama-inpaint` to rebuild its isolated venv)"
        )
    return loader(ckpt_path, map_location=device)


class LamaInpaintModel:
    """Fast mask-guided inpainting powered by Samsung Big-LaMa TorchScript."""

    def __init__(
        self,
        *,
        hf_repo: str,
        local_dir: str | None = None,
        device: str = "auto",
        model_id: str = "lama-inpaint",
        **_: Any,
    ) -> None:
        _ensure_deps()
        self.model_id = model_id
        self._device = select_device(device, torch_module=torch)
        ckpt_path = _find_checkpoint(local_dir, hf_repo)
        with LoadTimer(model_id, logger):
            model = _load_torchscript(ckpt_path, self._device, torch)
            set_inference_mode(model)
            self._model = model

    def inpaint(
        self,
        image: Any,
        mask: Any,
        options: InpaintOptions | None = None,
    ) -> InpaintResult:
        opts = options or InpaintOptions()
        t0 = time.perf_counter()

        rgb_img = image.convert("RGB")
        w, h = rgb_img.size

        mask_l = mask.convert("L")
        if mask_l.size != (w, h):
            resample = getattr(
                getattr(PILImage, "Resampling", PILImage),
                "NEAREST",
                0,
            )
            mask_l = mask_l.resize((w, h), resample)

        mask_np = np.asarray(mask_l, dtype=np.uint8)
        binary = (mask_np <= opts.mask_threshold) if opts.invert_mask else (mask_np > opts.mask_threshold)
        binary_u8 = (binary.astype(np.uint8)) * 255

        if opts.dilate_mask > 0:
            dilated_img = PILImage.fromarray(binary_u8, mode="L").filter(
                PILImageFilter.MaxFilter(2 * int(opts.dilate_mask) + 1)
            )
            binary_u8 = np.asarray(dilated_img, dtype=np.uint8)

        binary_f = (binary_u8 > 127).astype(np.float32)
        masked_fraction = float(binary_f.mean())

        if masked_fraction <= 0.0:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return InpaintResult(
                image=rgb_img.copy(),
                width=w,
                height=h,
                masked_fraction=0.0,
                model_id=self.model_id,
                elapsed_ms=elapsed_ms,
                metadata={"device": self._device, "skipped_empty_mask": True},
            )

        orig_np = np.asarray(rgb_img, dtype=np.float32)  # [H, W, 3] in [0, 255]
        img_padded = _pad_to_modulo(orig_np / 255.0, _PAD_MODULO, mode="reflect")
        mask_padded = _pad_to_modulo(binary_f, _PAD_MODULO, mode="constant")

        img_t = (
            torch.from_numpy(np.transpose(img_padded, (2, 0, 1))[None, ...])
            .to(device=self._device, dtype=torch.float32)
        )
        mask_t = (
            torch.from_numpy(mask_padded[None, None, ...])
            .to(device=self._device, dtype=torch.float32)
        )

        with torch.inference_mode():
            pred_t = self._model(img_t, mask_t)

        pred_np = pred_t[0].detach().to("cpu").numpy()  # [3, H_pad, W_pad]
        pred_np = np.transpose(pred_np, (1, 2, 0))[:h, :w, :]
        # Big-LaMa TorchScript checkpoints normally output [0, 255], while
        # some ONNX/re-exported builds output [0, 1].
        if float(pred_np.max()) <= 1.5:
            pred_np = pred_np * 255.0
        pred_np = np.clip(pred_np, 0.0, 255.0)

        # Keep unmasked pixels strictly identical to the original image.
        m3 = binary_f[:, :, None]
        comp = orig_np * (1.0 - m3) + pred_np * m3
        out_img = PILImage.fromarray(np.clip(comp, 0.0, 255.0).astype(np.uint8), mode="RGB")

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return InpaintResult(
            image=out_img,
            width=w,
            height=h,
            masked_fraction=masked_fraction,
            model_id=self.model_id,
            elapsed_ms=elapsed_ms,
            metadata={"device": self._device},
        )
