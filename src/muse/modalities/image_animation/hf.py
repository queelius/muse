"""HF resolver plugin for fused-checkpoint AnimateDiff variants.

Sniffs HF repos that ship a complete diffusers pipeline (model_index.json
sibling), advertise the `text-to-video` task, and whose pipeline class is
an AnimateDiff one (`AnimateDiff*`, read from the Hub's config summary or
the `diffusers:<Class>` tag). AnimateLCM is the canonical match. The repo
name is never consulted.

Step and guidance defaults are the runtime's (25 steps, CFG 7.5) unless a
curated entry states them; AnimateLCM's 4-step, CFG 1.0 schedule is
written in its curated entry.

The plugin pairs every match with one immutable SD 1.5 base
(`emilianJR/epiCRealism`) and pulls both repositories as a local bundle.
A different base requires a model definition whose artifact bundle declares
that base explicitly; changing only a capability cannot replace downloaded
assets.

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.artifacts import download_hf_artifact_bundle
from muse.core.resolvers import ResolvedModel, SearchResult, hf_commit_revision
from muse.core.hf_plugin_helpers import (
    diffusers_pipeline_class,
    hf_has_task,
    hf_model_id,
    hf_repo_license,
    hf_sibling_names,
    hf_tag_search,
)


_RUNTIME_PATH = (
    "muse.modalities.image_animation.runtimes.animatediff"
    ":AnimateDiffRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "diffusers>=0.27.0",
    "transformers>=4.36.0",
    "accelerate",
    "Pillow>=9.1.0",
    "safetensors",
)
_BASE_MODEL = "emilianJR/epiCRealism"
_BASE_REVISION = "6522cf856b8c8e14638a0aaa7bd89b1b098aed17"
_ADAPTER_SUBDIR = "motion_adapter"
_BASE_SUBDIR = "base_model"
_ADAPTER_ALLOW_PATTERNS = (
    "*.safetensors",
    "*.json",
    "*.txt",
    "*.md",
)
_ADAPTER_REQUIRED_PATTERNS = (
    "model_index.json",
    "*.safetensors",
)
_BASE_ALLOW_PATTERNS = (
    "*.safetensors",
    "*.json",
    "*.txt",
    "*.model",
    "*.md",
    "feature_extractor/*",
    "scheduler/*",
    "safety_checker/*.safetensors",
    "safety_checker/*.json",
    "text_encoder/*.safetensors",
    "text_encoder/*.json",
    "tokenizer/*",
    "unet/*.safetensors",
    "unet/*.json",
    "vae/*.safetensors",
    "vae/*.json",
)
_BASE_REQUIRED_PATTERNS = (
    "model_index.json",
    "feature_extractor/preprocessor_config.json",
    "safety_checker/config.json",
    "safety_checker/*.safetensors",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/*.safetensors",
    "tokenizer/tokenizer_config.json",
    "unet/config.json",
    "unet/*.safetensors",
    "vae/config.json",
    "vae/*.safetensors",
)


def _capabilities() -> dict[str, Any]:
    """Capabilities of every fused AnimateDiff variant this plugin resolves.

    Resolver-pulled models advertise `supports_text_to_animation: True`
    and `supports_image_to_animation: False`. The base-model fields describe
    the fixed second member of the immutable bundle used by Muse-managed
    loads. Direct runtime construction without ``local_dir`` may still pass a
    different compatible base repository.
    """
    return {
        "default_size": [512, 512],
        "default_frames": 16,
        "default_fps": 8,
        "base_model": _BASE_MODEL,
        "base_model_revision": _BASE_REVISION,
        "adapter_model_subdir": _ADAPTER_SUBDIR,
        "base_model_subdir": _BASE_SUBDIR,
        "supports_text_to_animation": True,
        "supports_image_to_animation": False,
        "min_frames": 8,
        "max_frames": 24,
    }


def _sniff(info) -> bool:
    has_pipeline_config = any(
        Path(f).name == "model_index.json" for f in hf_sibling_names(info)
    )
    pipeline_class = diffusers_pipeline_class(info) or ""
    return (
        has_pipeline_config
        and hf_has_task(info, "text-to-video")
        and pipeline_class.startswith("AnimateDiff")
    )


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    capabilities = _capabilities()
    revision = hf_commit_revision(info)
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "image/animation",
        "hf_repo": repo_id,
        "description": f"AnimateDiff fused checkpoint: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    artifacts = (
        {
            "repo_id": repo_id,
            "revision": revision,
            "subdir": _ADAPTER_SUBDIR,
            "allow_patterns": _ADAPTER_ALLOW_PATTERNS,
            "required_patterns": _ADAPTER_REQUIRED_PATTERNS,
        },
        {
            "repo_id": _BASE_MODEL,
            "revision": _BASE_REVISION,
            "subdir": _BASE_SUBDIR,
            "allow_patterns": _BASE_ALLOW_PATTERNS,
            "required_patterns": _BASE_REQUIRED_PATTERNS,
        },
    )

    def _download(cache_root: Path) -> Path:
        return download_hf_artifact_bundle(
            cache_root,
            bundle_name=hf_model_id(repo_id),
            artifacts=artifacts,
            snapshot_download_fn=snapshot_download,
        )

    return ResolvedModel(
        manifest=manifest,
        backend_path=_RUNTIME_PATH,
        download=_download,
        artifact_provenance=tuple(
            {
                "repo_id": artifact["repo_id"],
                "revision": artifact["revision"],
                "subdir": artifact["subdir"],
                "allow_patterns": list(artifact["allow_patterns"]),
                "required_patterns": list(artifact["required_patterns"]),
            }
            for artifact in artifacts
        ),
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    return hf_tag_search(
        api, query, sort=sort, limit=limit,
        tag="text-to-video", modality="image/animation",
        keep=lambda repo: (diffusers_pipeline_class(repo) or "").startswith("AnimateDiff"),
    )


HF_PLUGIN = {
    "modality": "image/animation",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 110,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
