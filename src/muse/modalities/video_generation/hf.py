"""HF resolver plugin for text-to-video repos.

Sniffs HF repos with the `text-to-video` task whose diffusers pipeline
class (model_index.json `_class_name`, read from the Hub's config summary
or the `diffusers:<Class>` tag) is one muse has defaults for. The repo
name is never consulted. Priority 105.

Per pipeline class (`_ARCHITECTURES`):
  - WanPipeline           -> WanRuntime (production-ready)
  - CogVideoXPipeline     -> CogVideoXRuntime (production-ready)
  - LTXPipeline           -> WanRuntime fallback (v1.next: LTXVideoRuntime)
  - MochiPipeline         -> WanRuntime fallback (v1.next: MochiRuntime)
  - HunyuanVideoPipeline  -> WanRuntime fallback (v1.next: HunyuanRuntime)

Any other pipeline class is refused, including on an explicit
`--modality`: there is no generic default.

Loaded via single-file import; no relative imports. Stdlib +
huggingface_hub + muse.core only at module top.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.resolvers import (
    ResolvedModel,
    ResolverError,
    SearchResult,
    hf_commit_revision,
)
from muse.core.hf_plugin_helpers import (
    diffusers_pipeline_class,
    hf_has_task,
    hf_model_id,
    hf_repo_license,
    hf_tag_search,
)


_WAN_RUNTIME_PATH = (
    "muse.modalities.video_generation.runtimes.wan_runtime:WanRuntime"
)
_COGVIDEOX_RUNTIME_PATH = (
    "muse.modalities.video_generation.runtimes.cogvideox_runtime"
    ":CogVideoXRuntime"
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
    "CogVideoXPipeline": (_COGVIDEOX_RUNTIME_PATH, {
        "device": "cuda",
        "default_duration_seconds": 6.0,
        "default_fps": 8,
        "default_size": [720, 480],
        "min_duration_seconds": 1.0,
        "max_duration_seconds": 10.0,
        "default_steps": 50,
        "default_guidance": 6.0,
        "supports_image_to_video": False,
        "memory_gb": 9.0,
    }),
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
    "LTXPipeline": (_WAN_RUNTIME_PATH, {
        "device": "cuda",
        "default_duration_seconds": 5.0,
        "default_fps": 30,
        "default_size": [1216, 704],
        "default_steps": 20,
        "default_guidance": 3.0,
        "supports_image_to_video": False,
        "memory_gb": 16.0,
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


def _sniff(info) -> bool:
    return (
        hf_has_task(info, "text-to-video")
        and diffusers_pipeline_class(info) in _ARCHITECTURES
    )


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    pipeline_class = diffusers_pipeline_class(info)
    if pipeline_class not in _ARCHITECTURES:
        raise ResolverError(
            f"video/generation has no runtime for {repo_id!r}: its diffusers "
            f"pipeline class is {pipeline_class!r}; supported: "
            f"{', '.join(sorted(_ARCHITECTURES))}"
        )
    runtime_path, defaults = _ARCHITECTURES[pipeline_class]
    capabilities = copy.deepcopy(defaults)
    revision = hf_commit_revision(info)
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "video/generation",
        "hf_repo": repo_id,
        "description": f"text-to-video model: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        return Path(snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_root) if cache_root else None,
            revision=revision,
        ))

    return ResolvedModel(
        manifest=manifest,
        backend_path=runtime_path,
        download=_download,
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    return hf_tag_search(
        api, query, sort=sort, limit=limit,
        tag="text-to-video", modality="video/generation",
        keep=lambda repo: diffusers_pipeline_class(repo) in _ARCHITECTURES,
    )


HF_PLUGIN = {
    "modality": "video/generation",
    # Nominal runtime; resolve() dispatches per pipeline class.
    "runtime_path": _WAN_RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 105,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
