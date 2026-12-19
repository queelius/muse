"""Reference-image diffusers runtime (FLUX.2 klein and similar).

One runtime for pipelines that take a list of reference images next to the
prompt (`Flux2KleinPipeline`, diffusers>=0.37). The pipeline class is named
by the manifest (`pipeline_class`) and looked up on the diffusers module, so
a sibling pipeline needs no new code. Text-to-image and multi-reference
edits share one pipeline object; there is no img2img/inpaint path.

LoRA adapters (``lora_adapter``) follow ``runtimes/diffusers.py``: the
pipeline loads from the resolved ``base_model`` and the adapter is layered
on unfused, before offload placement, so a per-request ``lora_scale`` can be
applied with ``set_adapters``.

Heavy imports (torch, diffusers) are lazy sentinels populated by
`_ensure_deps()`; tests patch `torch` and `diffusers` on this module.
"""
from __future__ import annotations

import inspect
import logging
from contextlib import ExitStack
from typing import Any

from muse.core.runtime_helpers import (
    LoadTimer,
    dtype_for_name,
    resolve_model_source,
    select_device,
)
from muse.modalities._common.offload import place_pipeline
from muse.modalities.image_generation.protocol import ImageResult
from muse.modalities.image_generation.runtimes._lora import (
    SHARED_REFERENCE_PIPELINES,
    positive_factor,
    resolve_lora_base,
    resolve_lora_scale_factor,
)


logger = logging.getLogger(__name__)

# Sentinels patched by tests; populated by _ensure_deps at runtime.
torch: Any = None
diffusers: Any = None


def _ensure_deps() -> None:
    global torch, diffusers
    if torch is None:
        try:
            import torch as _t
            torch = _t
        except Exception as e:  # noqa: BLE001
            logger.debug("reference runtime: torch unavailable: %s", e)
    if diffusers is None:
        try:
            import diffusers as _d
            diffusers = _d
        except Exception as e:  # noqa: BLE001
            logger.debug("reference runtime: diffusers unavailable: %s", e)


class DiffusersReferenceModel:
    """Text-to-image plus multi-reference editing over one diffusers pipeline.

    Construction kwargs come from the manifest and its capabilities:
      - pipeline_class: attribute of the diffusers module to load
      - default_size / default_steps / default_guidance: request defaults
      - cpu_offload ("model" | "sequential" | None) and vae_tiling:
        placement, via the shared helper; the video-only global override
        does not apply here
      - max_reference_images: advertised cap enforced by the route
      - lora_adapter: True when hf_repo/local_dir hold a LoRA adapter;
        the pipeline then loads from base_model (a muse catalog id or an
        HF repo id), with the same errors as the SDXL diffusers runtime
      - lora_scale: default adapter strength, overridable per request on
        both generate() and edit()
      - lora_scale_factor: multiplier from lora_scale to the weight handed
        to set_adapters. When not set it is derived from the adapter's
        safetensors header (runtimes/_lora.py): sqrt(r)/alpha for an
        rsLoRA adapter without .alpha tensors, which diffusers would scale
        by alpha/sqrt(r), so lora_scale 1.0 means what its card (and
        ComfyUI) mean by 1.0; else 1.0. An explicit value always wins
    """

    _ADAPTER = "lora"

    supports_reference_images = True

    def __init__(
        self,
        *,
        hf_repo: str,
        local_dir: str | None = None,
        device: str = "auto",
        dtype: str = "bfloat16",
        model_id: str,
        pipeline_class: str = "Flux2KleinPipeline",
        default_size: tuple[int, int] = (1024, 1024),
        default_steps: int = 4,
        default_guidance: float = 1.0,
        cpu_offload: Any = None,
        vae_tiling: bool = False,
        max_reference_images: int = 4,
        lora_adapter: bool = False,
        base_model: str | None = None,
        base_model_revision: str | None = None,
        lora_scale: float = 1.0,
        lora_scale_factor: float | None = None,
        **_: Any,
    ) -> None:
        # An explicit factor is validated before any weights load.
        if lora_scale_factor is not None:
            positive_factor(lora_scale_factor)
        _ensure_deps()
        cls = getattr(diffusers, pipeline_class, None) if diffusers is not None else None
        if cls is None:
            raise RuntimeError(
                f"diffusers.{pipeline_class} is not available; install a "
                "diffusers release that ships it (>=0.37 for Flux2KleinPipeline)"
            )
        self.model_id = model_id
        self.default_size = tuple(default_size)
        self.max_reference_images = max_reference_images
        self._default_steps = default_steps
        self._default_guidance = default_guidance
        self._device = select_device(device, torch_module=torch)
        self._lora_adapter = bool(lora_adapter)
        self._default_lora_scale = float(lora_scale)
        # The adapter weight last handed to set_adapters; None forces the
        # first LoRA request to set it explicitly.
        self._applied_lora_weight: float | None = None

        self._src = local_dir or hf_repo
        self._lora_scale_factor = 1.0
        if self._lora_adapter:
            # Module-level name so tests' patches of resolve_model_source apply.
            load_src = resolve_lora_base(
                model_id, base_model, resolve=resolve_model_source,
            )
            self._lora_scale_factor = resolve_lora_scale_factor(
                model_id, self._src, explicit=lora_scale_factor,
            )
        else:
            load_src = self._src

        pool_key = (
            cls,
            pipeline_class,
            load_src,
            base_model_revision,
            self._device,
            dtype,
            cpu_offload,
            bool(vae_tiling),
        )
        self._adapter_name: str | None = None

        def _build_base():
            logger.info(
                "loading %s from %s (model_id=%s, device=%s, dtype=%s)",
                pipeline_class, load_src, model_id, self._device, dtype,
            )
            pipe = cls.from_pretrained(
                load_src, torch_dtype=dtype_for_name(dtype, torch, device=self._device),
                **({"revision": base_model_revision} if base_model_revision else {}),
            )
            if self._lora_adapter:
                # Unfused, and before placement: offload hooks then wrap
                # the LoRA-injected modules, and set_adapters can still
                # change the weight per request.
                logger.info(
                    "loading LoRA adapter %s onto base %s", self._src, base_model,
                )
                pipe.load_lora_weights(self._src, adapter_name=self._ADAPTER)
            return place_pipeline(
                pipe, self._device,
                cpu_offload=cpu_offload, vae_tiling=vae_tiling,
                override_key=None,
            )

        with LoadTimer(model_id, logger), ExitStack() as rollback:
            entry, reused = SHARED_REFERENCE_PIPELINES.acquire(pool_key, _build_base)
            self._pool_entry = entry
            self._pipe = entry.pipe
            self._closed = False
            # A reused pipeline already counted this model. If adapter
            # setup fails there will be no registered backend to close.
            rollback.callback(self.close)
            if self._lora_adapter:
                if not reused:
                    # First adapter was loaded inside _build_base before offload placement.
                    self._adapter_name = self._ADAPTER
                    with entry.lock:
                        entry.adapters[self._adapter_name] = self._src
                else:
                    self._adapter_name = SHARED_REFERENCE_PIPELINES.choose_adapter_name(
                        entry, model_id, default_name=self._ADAPTER,
                    )
                    logger.info(
                        "reusing shared %s base pipeline in memory for LoRA %s (adapter=%s)",
                        pipeline_class, model_id, self._adapter_name,
                    )
                    SHARED_REFERENCE_PIPELINES.attach_adapter(
                        entry, self._adapter_name, self._src,
                    )
            elif reused:
                logger.info(
                    "reusing shared %s base pipeline in memory for %s",
                    pipeline_class, model_id,
                )
            try:
                params = inspect.signature(type(self._pipe).__call__).parameters
            except (TypeError, ValueError):
                params = {}
            self._accepts_negative = "negative_prompt" in params
            rollback.pop_all()

    def close(self) -> None:
        """Release our reference (and LoRA adapter) from the shared pipeline pool."""
        if self._closed:
            return
        self._closed = True
        SHARED_REFERENCE_PIPELINES.release(
            self._pool_entry,
            adapter_name=self._adapter_name if self._lora_adapter else None,
        )

    def _run(
        self,
        prompt: str,
        *,
        images: list | None,
        negative_prompt: str | None,
        width: int | None,
        height: int | None,
        steps: int | None,
        guidance: float | None,
        seed: int | None,
        lora_scale: float | None,
    ) -> ImageResult:
        w = width or self.default_size[0]
        h = height or self.default_size[1]
        n_steps = steps if steps is not None else self._default_steps
        cfg = guidance if guidance is not None else self._default_guidance
        kwargs: dict = {
            "prompt": prompt,
            "width": w,
            "height": h,
            "num_inference_steps": n_steps,
            "guidance_scale": cfg,
        }
        if images:
            kwargs["image"] = images
        if negative_prompt is not None and self._accepts_negative:
            kwargs["negative_prompt"] = negative_prompt
        if seed is not None:
            # CPU generator: reproducible regardless of offload placement.
            kwargs["generator"] = torch.Generator(device="cpu").manual_seed(seed)
        with self._pool_entry.lock:
            lora_weight = self._apply_lora_scale(lora_scale)
            img = self._pipe(**kwargs).images[0]
        return ImageResult(
            image=img,
            width=img.size[0],
            height=img.size[1],
            seed=seed if seed is not None else -1,
            metadata={
                "prompt": prompt,
                "steps": n_steps,
                "guidance": cfg,
                "reference_images": len(images or []),
                **({"lora_scale": lora_weight} if lora_weight is not None else {}),
            },
        )

    def _apply_lora_scale(self, lora_scale: float | None) -> float | None:
        """Activate our LoRA adapter (or disable LoRA for the base model) under entry.lock."""
        if not self._lora_adapter:
            SHARED_REFERENCE_PIPELINES.activate_adapter(self._pool_entry, None, None)
            return None
        scale = float(lora_scale if lora_scale is not None else self._default_lora_scale)
        weight = scale * self._lora_scale_factor
        SHARED_REFERENCE_PIPELINES.activate_adapter(
            self._pool_entry, self._adapter_name, weight,
        )
        self._applied_lora_weight = weight
        return scale

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        guidance: float | None = None,
        seed: int | None = None,
        init_image: Any = None,
        strength: float | None = None,
        lora_scale: float | None = None,
        **_: Any,
    ) -> ImageResult:
        if init_image is not None:
            raise ValueError(
                f"{self.model_id} does not support img2img; "
                "use /v1/images/edits with reference images"
            )
        return self._run(
            prompt, images=None, negative_prompt=negative_prompt,
            width=width, height=height, steps=steps, guidance=guidance,
            seed=seed, lora_scale=lora_scale,
        )

    def edit(
        self,
        prompt: str,
        *,
        images: Any,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        guidance: float | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        lora_scale: float | None = None,
        **_: Any,
    ) -> ImageResult:
        return self._run(
            prompt, images=list(images), negative_prompt=negative_prompt,
            width=width, height=height, steps=steps, guidance=guidance,
            seed=seed, lora_scale=lora_scale,
        )
