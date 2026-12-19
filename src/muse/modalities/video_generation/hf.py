"""HF resolver plugin for text-to-video repos.

Sniffs HF repos with the `text-to-video` task whose diffusers pipeline
class (model_index.json `_class_name`, read from the Hub's config summary
or the `diffusers:<Class>` tag) is one muse has defaults for. The repo
name is never consulted. Priority 105.

Per pipeline class (`_ARCHITECTURES`):
  - WanPipeline           -> WanRuntime (production-ready)
  - MochiPipeline         -> WanRuntime fallback (v1.next: MochiRuntime)
  - HunyuanVideoPipeline  -> WanRuntime fallback (v1.next: HunyuanRuntime)

Any other pipeline class is refused, including on an explicit
`--modality`: there is no generic default.

Loaded via single-file import; no relative imports. Stdlib +
huggingface_hub + muse.core only at module top.
"""
from __future__ import annotations

from typing import Any

from muse.core.hf_plugin_helpers import diffusers_pipeline_class, hf_has_task
from muse.core.resolvers import ResolverError
from muse.modalities._common.hf_plugin_helpers import simple_plugin


_WAN_RUNTIME_PATH = (
    "muse.modalities.video_generation.runtimes.wan_runtime:WanRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "diffusers>=0.32.0",
    "transformers>=4.36.0",
    "accelerate",
    "Pillow>=9.1.0",
    "imageio[ffmpeg]>=2.31.0",
)

# Per diffusers pipeline class: (runtime, capability defaults for that
# architecture). Values are muse's published defaults for each family.
_ARCHITECTURES: dict[str, tuple[str, dict[str, Any]]] = {
    "WanPipeline": (_WAN_RUNTIME_PATH, {
        "device": "cuda",
        "default_duration_seconds": 5.0,
        "default_fps": 5,
        "default_size": [832, 480],
        "min_duration_seconds": 1.0,
        "max_duration_seconds": 10.0,
        "default_steps": 30,
        "default_guidance": 5.0,
        "supports_image_to_video": False,
        "memory_gb": 6.0,
    }),
    "MochiPipeline": (_WAN_RUNTIME_PATH, {
        "device": "cuda",
        "default_duration_seconds": 5.0,
        "default_fps": 30,
        "default_size": [848, 480],
        "default_steps": 64,
        "default_guidance": 4.5,
        "supports_image_to_video": False,
        "memory_gb": 24.0,
    }),
    "HunyuanVideoPipeline": (_WAN_RUNTIME_PATH, {
        "device": "cuda",
        "default_duration_seconds": 5.0,
        "default_fps": 24,
        "default_size": [1280, 720],
        "default_steps": 50,
        "default_guidance": 6.0,
        "supports_image_to_video": False,
        "memory_gb": 60.0,
    }),
}


def _sniff(info: Any) -> bool:
    return (
        hf_has_task(info, "text-to-video")
        and diffusers_pipeline_class(info) in _ARCHITECTURES
    )


def _validate(repo_id: str, variant: str | None, info: Any) -> None:
    pipeline_class = diffusers_pipeline_class(info)
    if pipeline_class not in _ARCHITECTURES:
        raise ResolverError(
            f"video/generation has no runtime for {repo_id!r}: its diffusers "
            f"pipeline class is {pipeline_class!r}; supported: "
            f"{', '.join(sorted(_ARCHITECTURES))}"
        )


def _resolve_runtime(repo_id: str, info: Any) -> str:
    pipeline_class = diffusers_pipeline_class(info)
    assert pipeline_class is not None
    return _ARCHITECTURES[pipeline_class][0]


def _capabilities(repo_id: str, info: Any, revision: str | None) -> dict[str, Any]:
    pipeline_class = diffusers_pipeline_class(info)
    assert pipeline_class is not None
    return _ARCHITECTURES[pipeline_class][1]


HF_PLUGIN = simple_plugin(
    modality="video/generation",
    # Nominal runtime; resolve_runtime dispatches per pipeline class.
    runtime_path=_WAN_RUNTIME_PATH,
    resolve_runtime=_resolve_runtime,
    pip_extras=_PIP_EXTRAS,
    priority=105,
    sniff=_sniff,
    validate=_validate,
    description="text-to-video model",
    capabilities=_capabilities,
    search_tag="text-to-video",
    search_keep=lambda repo: diffusers_pipeline_class(repo) in _ARCHITECTURES,
)
