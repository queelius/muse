"""HF resolver plugin for image/cv (depth + keypoints + object detection).

Three-way tag-based dispatch in a single plugin file. Each branch
sets a different runtime_path and a different capability flag on the
synthesized manifest:

  depth-estimation      -> HFDepthRuntime, supports_depth=True
  keypoint-detection    -> config-dispatched HFKeypointRuntime,
                           supports_keypoints=True
  object-detection      -> HFObjectDetectionRuntime, supports_detection=True

Decisions read only repository metadata, never the repo name:

  depth / detection: the task (pipeline_tag or tag).
  keypoint: the config's ViTPose or SuperPoint model_type / architecture,
            or the `keypoint-detection` task. A canonical task without
            config metadata is accepted with the safe dependency superset;
            explicitly unsupported config families are rejected.

`metric_depth` is True when the config says so: the ZoeDepth
architecture (always metric) or `depth_estimation_type: metric`.
Otherwise False (relative depth); curated entries state it explicitly.

Priority 110: tag-based, same slot as image/ocr, image/segmentation.
Loses to file-pattern plugins (100); wins over text-classification
catch-all (200).

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.resolvers import (
    ResolvedModel,
    ResolverError,
    SearchResult,
    hf_commit_revision,
)
from muse.core.hf_plugin_helpers import (
    hf_has_task,
    hf_model_id,
    hf_repo_license,
    transformers_allow_patterns,
)


_DEPTH_RUNTIME = (
    "muse.modalities.image_cv.runtimes.hf_depth:HFDepthRuntime"
)
_KEYPOINT_RUNTIME = (
    "muse.modalities.image_cv.runtimes.hf_keypoint:HFKeypointRuntime"
)
_DETECTION_RUNTIME = (
    "muse.modalities.image_cv.runtimes.hf_object_detection"
    ":HFObjectDetectionRuntime"
)
_PIP_EXTRAS_BASE = (
    "torch>=2.1.0",
    # Transformers 5 image processors use torchvision-backed operations.
    "torchvision>=0.16.0",
    "transformers>=4.46.0",
    "Pillow",
    "numpy",
)
_PIP_EXTRAS_KEYPOINT_SAFE = (
    "torch>=2.1.0",
    "torchvision>=0.16.0",
    "transformers>=4.48.0",
    "scipy",
    "Pillow",
    "numpy",
)
# Detection adds timm for backbones (DETR, RT-DETR-ResNet).
_PIP_EXTRAS_DETECTION = (*_PIP_EXTRAS_BASE, "timm")


def _is_depth(info) -> bool:
    return hf_has_task(info, "depth-estimation")


def _is_keypoint(info) -> bool:
    family = _keypoint_family(info)
    if family == "unsupported":
        return False
    if family is not None:
        return True
    return hf_has_task(info, "keypoint-detection")


def _architecture_names(config: Mapping) -> tuple[str, ...]:
    """Return only well-formed architecture names from Hub metadata."""
    value = config.get("architectures")
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(name for name in value if isinstance(name, str))


def _is_vitpose(info) -> bool:
    """Recognize ViTPose from its config without treating every pose model as ViTPose."""
    config = getattr(info, "config", None)
    if not isinstance(config, Mapping):
        return False
    model_type = config.get("model_type")
    return (
        isinstance(model_type, str) and model_type.lower() == "vitpose"
    ) or any(
        name.lower() == "vitposeforposeestimation"
        for name in _architecture_names(config)
    )


def _keypoint_family(info) -> str | None:
    """Return a supported family, unsupported evidence, or None (no config)."""
    if _is_vitpose(info):
        return "vitpose"
    config = getattr(info, "config", None)
    if isinstance(config, Mapping):
        model_type = config.get("model_type")
        architectures = _architecture_names(config)
        if (
            isinstance(model_type, str)
            and model_type.lower() == "superpoint"
        ) or any(
            name.lower() == "superpointforkeypointdetection"
            for name in architectures
        ):
            return "superpoint"
        if isinstance(model_type, str) or architectures:
            return "unsupported"
    return None


def _is_object_detection(info) -> bool:
    return hf_has_task(info, "object-detection")


def _is_metric_depth(info) -> bool:
    """Metric (meters) vs relative depth, from the repo's config."""
    config = getattr(info, "config", None)
    if not isinstance(config, Mapping):
        return False
    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type.lower() == "zoedepth":
        return True
    return config.get("depth_estimation_type") == "metric"


def _sniff(info) -> bool:
    return (
        _is_depth(info)
        or _is_keypoint(info)
        or _is_object_detection(info)
    )


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    revision = hf_commit_revision(info)
    # Per-primitive dispatch on the task and config metadata.
    if _is_depth(info):
        runtime_path = _DEPTH_RUNTIME
        pip_extras = list(_PIP_EXTRAS_BASE)
        capabilities = {
            "device": "auto",
            "supports_depth": True,
            "supports_keypoints": False,
            "supports_detection": False,
            "metric_depth": _is_metric_depth(info),
        }
        kind = "Depth"
    elif _is_keypoint(info):
        runtime_path = _KEYPOINT_RUNTIME
        family = _keypoint_family(info)
        pip_extras = list(
            _PIP_EXTRAS_BASE
            if family == "superpoint"
            else _PIP_EXTRAS_KEYPOINT_SAFE
        )
        capabilities = {
            "device": "auto",
            "supports_depth": False,
            "supports_keypoints": True,
            "supports_detection": False,
        }
        kind = "Keypoint detection"
    elif _is_object_detection(info):
        runtime_path = _DETECTION_RUNTIME
        pip_extras = list(_PIP_EXTRAS_DETECTION)
        capabilities = {
            "device": "auto",
            "supports_depth": False,
            "supports_keypoints": False,
            "supports_detection": True,
        }
        kind = "Object detection"
    else:
        raise ResolverError(
            f"unsupported image/cv model family for {repo_id!r}"
        )

    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "image/cv",
        "hf_repo": repo_id,
        "description": f"{kind} model: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": pip_extras,
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        allow_patterns = transformers_allow_patterns(info)
        # Processor / config files. AutoImageProcessor reads
        # preprocessor_config.json to dispatch to the right processor.
        allow_patterns.extend([
            "preprocessor_config.json", "image_processor_config.json",
        ])
        return Path(snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            cache_dir=str(cache_root) if cache_root else None,
            revision=revision,
        ))

    return ResolvedModel(
        manifest=manifest,
        backend_path=runtime_path,
        download=_download,
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    """Search across all three primitives by issuing one HF query
    per task tag and merging.

    HF's list_models filter accepts only one tag; we issue three
    queries and dedupe by repo id.
    """
    seen: set[str] = set()
    per_task_limit = max(1, limit // 3)
    for task in ("depth-estimation", "keypoint-detection", "object-detection"):
        repos = api.list_models(
            search=query, filter=task,
            sort=sort, limit=per_task_limit,
        )
        for repo in repos:
            if repo.id in seen:
                continue
            seen.add(repo.id)
            yield SearchResult(
                uri=f"hf://{repo.id}",
                model_id=hf_model_id(repo.id),
                modality="image/cv",
                size_gb=None,
                downloads=getattr(repo, "downloads", None),
                license=None,
                description=f"{task}: {repo.id}",
            )


HF_PLUGIN = {
    "modality": "image/cv",
    # Top-level runtime_path is the depth runtime; _resolve picks per
    # primitive. The metadata field is informational for the discovery
    # registry, not the actual dispatch path.
    "runtime_path": _DEPTH_RUNTIME,
    "pip_extras": _PIP_EXTRAS_BASE,
    "system_packages": (),
    "priority": 110,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
