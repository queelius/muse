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
    hf_model_id,
    hf_repo_license,
    hf_sibling_names,
    hf_tag_search,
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


def _pipeline_defaults() -> dict[str, Any]:
    """Defaults for the one supported pipeline (StableDiffusionUpscalePipeline,
    fixed 4x). A future upscaler pipeline class with other scales branches here."""
    return {
        "default_scale": 4,
        "supported_scales": [4],
        "default_steps": 20,
        "default_guidance": 9.0,
    }


def _sniff(info) -> bool:
    has_pipeline_config = any(
        Path(f).name == "model_index.json" for f in hf_sibling_names(info)
    )
    return has_pipeline_config and diffusers_pipeline_class(info) in _PIPELINE_CLASSES


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    pipeline_class = diffusers_pipeline_class(info)
    if pipeline_class not in _PIPELINE_CLASSES:
        raise ResolverError(
            f"image/upscale serves {', '.join(sorted(_PIPELINE_CLASSES))} repos "
            f"only; {repo_id!r} declares diffusers pipeline class {pipeline_class!r}"
        )
    defaults = _pipeline_defaults()
    capabilities = {
        **defaults,
        "device": "cuda",
        "memory_gb": 6.0,
    }
    revision = hf_commit_revision(info)
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "image/upscale",
        "hf_repo": repo_id,
        "description": f"Diffusers super-resolution upscaler: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    siblings = [s.rfilename for s in getattr(info, "siblings", [])]
    has_fp16_variants = any(".fp16." in name for name in siblings)

    def _download(cache_root: Path) -> Path:
        # Mirror image_generation's download pattern: include the top-level
        # model_index.json plus only the per-component subfolder weights.
        allow_patterns = [
            "model_index.json",
            "*/*.json",
            "*/*.txt",
            # T5 text encoders' SentencePiece tokenizer (tokenizer_2/spiece.model).
            "*/*.model",
        ]
        if has_fp16_variants:
            allow_patterns.extend([
                "*/*.fp16.safetensors",
                "*/*.fp16.bin",
            ])
        else:
            allow_patterns.extend([
                "*/*.safetensors",
                "*/*.bin",
            ])
        return Path(snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_root) if cache_root else None,
            allow_patterns=allow_patterns,
            revision=revision,
        ))

    return ResolvedModel(
        manifest=manifest,
        backend_path=_RUNTIME_PATH,
        download=_download,
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    return hf_tag_search(
        api, query, sort=sort, limit=limit,
        tag="image-to-image", modality="image/upscale",
        keep=lambda repo: diffusers_pipeline_class(repo) in _PIPELINE_CLASSES,
    )


HF_PLUGIN = {
    "modality": "image/upscale",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 105,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
