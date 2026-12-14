"""HF resolver plugin for neural foreground matting / background removal models
(the BiRefNet architecture, which RMBG-2.0 also uses).

Loaded via single-file import; no relative imports.
Sniff: the repo's config declares the `BiRefNet` architecture class (read
from config.json by the Hub). The repo name is never consulted, so it never
captures SAM / SegFormer / Mask2Former repos. Priority 95: below promptable
segmenters (110) and i2i upscalers (105).

The runtime's input size (1024) and memory sized from the weights on disk
apply unless a curated entry states otherwise (a 2048 px HR checkpoint
needs `input_size: 2048`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.hf_plugin_helpers import (
    hf_architectures,
    hf_model_id,
    hf_repo_license,
    hf_tag_search,
    hf_tags,
    transformers_allow_patterns,
)
from muse.core.resolvers import ResolvedModel, SearchResult, hf_commit_revision

_RUNTIME_PATH = (
    "muse.modalities.image_matting.runtimes.birefnet:BiRefNetRuntime"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "transformers>=4.40.0",
    "Pillow>=10.0",
    "numpy",
    "einops",
)

_ARCHITECTURES = frozenset({"birefnet"})


def _is_matting_architecture(architectures) -> bool:
    return any(name.lower() in _ARCHITECTURES for name in architectures)


def _sniff(info: Any) -> bool:
    return _is_matting_architecture(hf_architectures(info))


def _resolve(repo_id: str, variant: str | None, info: Any) -> ResolvedModel:
    capabilities = {
        "device": "auto",
        "trust_remote_code": True,  # required by this runtime, authorized by the catalog
        "supports_defringe": True,
        "supports_hard_alpha": True,
        "supports_crop": True,
    }
    revision = hf_commit_revision(info)
    manifest: dict[str, Any] = {
        "model_id": hf_model_id(repo_id),
        "modality": "image/matting",
        "hf_repo": repo_id,
        "description": f"Foreground matting / background removal: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        allow_patterns = transformers_allow_patterns(info)
        if "*.py" not in allow_patterns:
            allow_patterns.append("*.py")
        return Path(
            snapshot_download(
                repo_id=repo_id,
                cache_dir=str(cache_root) if cache_root else None,
                allow_patterns=allow_patterns,
                revision=revision,
            )
        )

    return ResolvedModel(
        manifest=manifest,
        backend_path=_RUNTIME_PATH,
        download=_download,
    )


def _search(
    api: HfApi,
    query: str,
    *,
    sort: str,
    limit: int,
) -> Iterable[SearchResult]:
    return hf_tag_search(
        api,
        query,
        sort=sort,
        limit=limit,
        tag="image-segmentation",
        modality="image/matting",
        keep=lambda repo: "birefnet" in hf_tags(repo),
    )


HF_PLUGIN = {
    "modality": "image/matting",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 95,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
