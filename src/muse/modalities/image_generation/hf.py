"""HF resolver plugin for diffusers text-to-image models.

Sniffs HF repos for `model_index.json` (the diffusers pipeline config)
plus the `text-to-image` task, or a LoRA adapter repo. The runtime is
chosen by the diffusers pipeline class (model_index.json `_class_name`,
read from the Hub's config summary or the `diffusers:<Class>` tag):
`Flux2KleinPipeline` goes to the reference-image runtime, everything else
to the generic diffusers runtime. The repo name is never consulted.

Step, guidance and size defaults are not in repo metadata. The generic
runtime leaves them to the pipeline's own call defaults unless a curated
entry states them. Klein presets follow the pipeline's `is_distilled`
flag in model_index.json (4-step distilled vs 28-step undistilled).

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

import copy
import logging
import re
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.resolvers import (
    ResolvedModel,
    ResolverError,
    SearchResult,
    UnsupportedOptionError,
    hf_commit_revision,
)
from muse.core.hf_plugin_helpers import (
    diffusers_pipeline_class,
    hf_config,
    hf_model_id,
    hf_repo_license,
    hf_tag_search,
    read_repo_json,
)

logger = logging.getLogger(__name__)


_RUNTIME_PATH = (
    "muse.modalities.image_generation.runtimes.diffusers"
    ":DiffusersText2ImageModel"
)
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "diffusers>=0.27.0",
    "transformers>=4.36.0",
    "accelerate",
    "Pillow",
    "safetensors",
)

_REFERENCE_RUNTIME_PATH = (
    "muse.modalities.image_generation.runtimes.reference"
    ":DiffusersReferenceModel"
)
_KLEIN_PIP_EXTRAS = (
    "torch>=2.1.0",
    "diffusers>=0.37.0",
    "transformers>=4.51.0",
    "accelerate",
    "Pillow",
    "safetensors",
)


_KLEIN_PIPELINE_CLASS = "Flux2KleinPipeline"


def _klein_capabilities(*, distilled: bool) -> dict[str, Any]:
    """Fresh klein capability dict; presets follow the checkpoint's distillation."""
    caps: dict[str, Any] = {
        "pipeline_class": _KLEIN_PIPELINE_CLASS,
        "default_size": [1024, 1024],
        "default_steps": 4,
        "default_guidance": 1.0,
        "cpu_offload": "model",
        "device": "cuda",
        "supports_reference_images": True,
        "max_reference_images": 4,
        "size_multiple": 16,
        "max_pixels": 4194304,
        "quality_presets": {
            "low": {"steps": 4, "max_pixels": 1048576},
            "medium": {"steps": 4},
            "high": {"steps": 6},
        },
        "supports_negative_prompt": False,
        "supports_guidance": False,
        "supports_seeded_generation": True,
        "supports_img2img": False,
        "supports_inpainting": False,
        "supports_variations": False,
    }
    if not distilled:
        # Undistilled checkpoints use real CFG and a longer schedule.
        caps.update(
            default_steps=28,
            default_guidance=4.0,
            supports_guidance=True,
            quality_presets={
                "low": {"steps": 20, "max_pixels": 1048576},
                "medium": {"steps": 28},
                "high": {"steps": 50},
            },
        )
    return caps


# The keys a klein LoRA inherits from its base entry's manifest.
_KLEIN_PRESET_KEYS = (
    "default_steps", "default_guidance", "supports_guidance", "quality_presets",
)


def _klein_distilled(repo_id: str, revision: str | None, info: Any = None) -> bool:
    """The pipeline's `is_distilled` flag from the repo's model_index.json.

    diffusers' Flux2KleinPipeline registers `is_distilled` (default False)
    and itself skips CFG when it is set, so muse follows the same flag.
    """
    if info is not None:
        diffusers_cfg = hf_config(info).get("diffusers")
        if isinstance(diffusers_cfg, dict) and "is_distilled" in diffusers_cfg:
            return diffusers_cfg.get("is_distilled") is True
        if getattr(info, "_is_local", False) is True:
            return False
    index = read_repo_json(repo_id, "model_index.json", revision=revision) or {}
    return index.get("is_distilled") is True


_STANDARD_CAPABILITIES = {
    "supports_negative_prompt": True,
    "supports_seeded_generation": True,
    "supports_img2img": True,
    # Most diffusers text-to-image checkpoints support inpainting and
    # variations via from_pipe(...) on the AutoPipelineForInpainting /
    # AutoPipelineForImage2Image factories. Default both to True; rare
    # exceptions can be overridden per-curated-entry.
    "supports_inpainting": True,
    "supports_variations": True,
}


def _is_lora_adapter(siblings: list[str], tags: list[str]) -> bool:
    """Adapter-only repo shape: top-level safetensors weights plus an
    explicit LoRA signal in the tags. Callers have already established
    the repo is text-to-image and has NO model_index.json."""
    has_weights = any(
        f.endswith(".safetensors") and "/" not in f for f in siblings
    )
    has_lora_tag = "lora" in tags or any(
        t.startswith("base_model:adapter:") for t in tags
    )
    return has_weights and has_lora_tag


_LORA_PIP_EXTRAS = _PIP_EXTRAS + ("peft",)
_KLEIN_LORA_PIP_EXTRAS = _KLEIN_PIP_EXTRAS + ("peft",)

# The diffusers-format weight name `load_lora_weights` looks for first.
# Repos that also ship a ComfyUI-format copy are pulled with only this one.
_DIFFUSERS_LORA_WEIGHT = "pytorch_lora_weights.safetensors"

# base_model:<qualifier>:<repo> forms that do NOT name a usable base.
_NON_BASE_QUALIFIERS = (
    "base_model:finetune:", "base_model:quantized:", "base_model:merge:",
)


def _lora_base_from_tags(tags: list[str]) -> str | None:
    """Extract the base repo from HF's base_model tag convention.

    `base_model:adapter:<repo>` is the explicit adapter-relationship tag;
    prefer it. Fall back to a plain `base_model:<repo>` tag that is not a
    qualified non-base form. Returns None when nothing matches (the
    post-overlay validation in catalog.pull handles that case).
    """
    for t in tags:
        if t.startswith("base_model:adapter:"):
            return t[len("base_model:adapter:"):]
    for t in tags:
        if (
            t.startswith("base_model:")
            and not t.startswith("base_model:adapter:")
            and not t.startswith(_NON_BASE_QUALIFIERS)
        ):
            return t[len("base_model:"):]
    return None


def _estimate_repo_weights_gb(repo_id: str) -> float | None:
    """Sum an HF repo's weight-file sizes (GB) for a memory estimate.

    Used to size a LoRA entry from its BASE repo, because the adapter's
    own on-disk footprint (tens of MB) would grossly undersize the load.
    Mirrors the fp16-preference of the downloader: when fp16 variants
    exist, only they are fetched, so only they should be summed.
    Returns None on any failure; the post-pull probe measures the real
    peak and self-heals sizing regardless.
    """
    if "/" not in repo_id:
        return None  # muse catalog id: sizing derives from that entry
    try:
        api = HfApi()
        info = api.model_info(repo_id, files_metadata=True)
        files = [
            (s.rfilename, s.size or 0)
            for s in getattr(info, "siblings", [])
            if s.rfilename.endswith((".safetensors", ".bin"))
        ]
        if not files:
            return None
        fp16 = [(n, sz) for n, sz in files if ".fp16." in n]
        total = sum(sz for _, sz in (fp16 or files))
        return total / 1e9 if total else None
    except Exception as e:  # noqa: BLE001
        logger.debug("base weight-size estimate failed for %s: %s", repo_id, e)
        return None


def _hf_base_klein_presets(repo_id: str) -> dict[str, Any] | None:
    """Klein presets for an HF base repo, or None when it is not klein.

    Reads the base repo's pipeline class from its Hub metadata and, for
    klein, its `is_distilled` flag. Failure to read raises: the runtime
    cannot be chosen without it.
    """
    try:
        info = HfApi().model_info(repo_id)
    except Exception as exc:  # noqa: BLE001
        raise ResolverError(
            f"could not read the LoRA base {repo_id!r} from the Hub to choose "
            f"its runtime: {type(exc).__name__}: {exc}"
        ) from exc
    if diffusers_pipeline_class(info) != _KLEIN_PIPELINE_CLASS:
        return None
    caps = _klein_capabilities(
        distilled=_klein_distilled(repo_id, hf_commit_revision(info)),
    )
    return {key: caps[key] for key in _KLEIN_PRESET_KEYS}


def _base_klein_presets(base: str) -> dict[str, Any] | None:
    """Klein presets for a LoRA base, or None when the base is not klein.

    `base` is a muse catalog id or an HF repo id. A pulled muse id is read
    from its own manifest (klein when its pipeline_class says so; presets
    are copied from it). An unpulled curated id is read through its HF
    URI. Anything else must be an `org/name` HF repo.
    """
    if "/" in base:
        return _hf_base_klein_presets(base)
    from muse.core.catalog import get_manifest

    try:
        manifest = get_manifest(base)
    except Exception:  # noqa: BLE001 - unknown id
        manifest = None
    if isinstance(manifest, dict):
        caps = manifest.get("capabilities") or {}
        if caps.get("pipeline_class") != _KLEIN_PIPELINE_CLASS:
            return None
        defaults = _klein_capabilities(distilled=True)
        return {key: copy.deepcopy(caps.get(key, defaults[key])) for key in _KLEIN_PRESET_KEYS}
    from muse.core.curated import find_curated

    entry = find_curated(base)
    if entry is not None and entry.uri and entry.uri.startswith("hf://"):
        return _hf_base_klein_presets(entry.uri[len("hf://"):].split("@", 1)[0])
    raise ResolverError(
        f"LoRA base {base!r} is not a pulled model, a curated id or an "
        f"org/name Hugging Face repo; pull the base first or pass --base"
    )


_STEP_SUFFIX_RE = re.compile(r"[_-]\d{3,}$")


def _final_checkpoint(weights: list[str]) -> str | None:
    """The final adapter among `weights` when every other file is one of its
    numbered intermediate checkpoints (`<stem>_<digits>.safetensors`, as
    ai-toolkit and kohya save them), else None."""
    if len(weights) < 2:
        return None
    stems = {w: w[: -len(".safetensors")] for w in weights}
    finals = [w for w, st in stems.items() if not _STEP_SUFFIX_RE.search(st)]
    if len(finals) != 1:
        return None
    final_stem = stems[finals[0]]
    for w, st in stems.items():
        if w != finals[0] and _STEP_SUFFIX_RE.sub("", st) != final_stem:
            return None
    return finals[0]


def _resolve_lora(
    repo_id: str, info, *, base_override: str | None = None,
) -> ResolvedModel:
    """Synthesize a manifest for an adapter-only repo.

    The manifest reuses the standard diffusers runtime, or the
    reference-image runtime when the effective base is a FLUX.2 klein
    pipeline (per its metadata or pulled manifest); either runtime's
    lora_adapter branch loads the BASE pipeline and
    layers the adapter on top (unfused). base_model may be absent here
    (tagless repo with no --base override); catalog.pull validates the
    merged result.

    `base_override` (the operator's `--base` pin, fix I2) wins over the
    tag-declared base when set. The runtime, klein presets and the memory
    estimate then derive from this EFFECTIVE base.
    """
    siblings = [s.rfilename for s in getattr(info, "siblings", [])]
    tags = getattr(info, "tags", None) or []

    weights = [
        f for f in siblings if f.endswith(".safetensors") and "/" not in f
    ]
    final = _final_checkpoint(weights)
    if len(weights) > 1 and _DIFFUSERS_LORA_WEIGHT in weights:
        # e.g. a diffusers copy next to a ComfyUI copy: fetch only the
        # diffusers one, which load_lora_weights picks by name.
        allow_patterns = [_DIFFUSERS_LORA_WEIGHT, "*.json"]
    elif final is not None:
        # A final adapter next to its own intermediate training checkpoints
        # (name.safetensors + name_000002750.safetensors): fetch only the
        # final one, so load_lora_weights finds a single weight file.
        allow_patterns = [final, "*.json", "*.txt"]
    elif len(weights) == 1:
        # Adapter repos are flat: weights + configs at the top level,
        # tens of MB total. No subfolder pipeline tree to filter.
        allow_patterns = ["*.safetensors", "*.json", "*.txt"]
    else:
        raise ResolverError(
            f"LoRA repo {repo_id!r} has {len(weights)} top-level .safetensors "
            f"files ({sorted(weights)}); muse supports exactly one adapter "
            f"weight file per entry"
        )

    base = base_override or _lora_base_from_tags(tags)
    klein_presets = _base_klein_presets(base) if base else None
    if klein_presets is not None:
        # FLUX.2 klein base: the reference-image runtime (Flux2KleinPipeline,
        # model CPU offload). Its img2img/inpaint/variations flags stay False.
        # Step and guidance presets follow the base's distillation.
        runtime_path = _REFERENCE_RUNTIME_PATH
        pip_extras = _KLEIN_LORA_PIP_EXTRAS
        capabilities: dict[str, Any] = {
            **_klein_capabilities(distilled=True),
            **klein_presets,
            "lora_adapter": True,
            "lora_scale": 1.0,
            "base_model": base,
        }
        # No weight-sum memory estimate: a klein repo also ships a
        # top-level single-file checkpoint (counted twice) and the base
        # runs offloaded, so the sum (~24 GB) is far above the real peak.
        # The supervisor sizes an unprobed LoRA from its muse-id base
        # entry, and the post-pull probe measures the real peak.
    else:
        runtime_path = _RUNTIME_PATH
        pip_extras = _LORA_PIP_EXTRAS
        # Step, guidance and size defaults are left to the base pipeline
        # (or a curated entry); they are not in the adapter's metadata.
        capabilities = {
            "lora_adapter": True,
            "lora_scale": 1.0,
            **_STANDARD_CAPABILITIES,
        }
        if base:
            capabilities["base_model"] = base
            est = _estimate_repo_weights_gb(base)
            if est:
                # Adapter + runtime overhead margin on top of base weights.
                capabilities["memory_gb"] = round(est + 0.3, 1)

    revision = hf_commit_revision(info)
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "image/generation",
        "hf_repo": repo_id,
        "description": f"Diffusers LoRA adapter: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(pip_extras),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        return Path(snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_root) if cache_root else None,
            allow_patterns=list(allow_patterns),
            revision=revision,
        ))

    return ResolvedModel(
        manifest=manifest,
        backend_path=runtime_path,
        download=_download,
        allow_patterns=tuple(allow_patterns),
    )


def _sniff(info) -> bool:
    siblings = [s.rfilename for s in getattr(info, "siblings", [])]
    tags = getattr(info, "tags", None) or []
    # `pipeline_tag` is HF's canonical single-value task field and is the
    # authoritative text-to-image signal. Many community SD checkpoints set
    # it but do NOT mirror "text-to-image" into the loose `tags` bag (which
    # may only carry "diffusers:StableDiffusionPipeline"). Read the structured
    # field first, falling back to the tags mirror for repos that only tag.
    is_text_to_image = (
        getattr(info, "pipeline_tag", None) == "text-to-image"
        or "text-to-image" in tags
    )
    if not is_text_to_image:
        return False
    has_pipeline_config = any(
        Path(f).name == "model_index.json" for f in siblings
    )
    if has_pipeline_config:
        return True
    # Second accepted shape: a LoRA adapter repo (weights only, no
    # pipeline config). Resolved via _resolve_lora and served by pairing
    # with a base pipeline at load time.
    return _is_lora_adapter(siblings, tags)


def _resolve(
    repo_id: str,
    variant: str | None,
    info,
    *,
    base_override: str | None = None,
) -> ResolvedModel:
    revision = hf_commit_revision(info)
    siblings = [s.rfilename for s in getattr(info, "siblings", [])]
    tags = getattr(info, "tags", None) or []
    has_pipeline_config = any(
        Path(f).name == "model_index.json" for f in siblings
    )
    if not has_pipeline_config and _is_lora_adapter(siblings, tags):
        return _resolve_lora(repo_id, info, base_override=base_override)
    if base_override is not None:
        # A full pipeline has no base to pair with; never drop --base.
        raise UnsupportedOptionError(
            f"--base applies only to LoRA adapters; {repo_id!r} is a full "
            f"text-to-image pipeline"
        )

    is_klein = diffusers_pipeline_class(info) == _KLEIN_PIPELINE_CLASS
    if is_klein:
        capabilities = _klein_capabilities(
            distilled=_klein_distilled(repo_id, revision, info),
        )
        runtime_path = _REFERENCE_RUNTIME_PATH
        pip_extras = _KLEIN_PIP_EXTRAS
    else:
        runtime_path = _RUNTIME_PATH
        pip_extras = _PIP_EXTRAS
        capabilities = dict(_STANDARD_CAPABILITIES)
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "image/generation",
        "hf_repo": repo_id,
        "description": (
            f"Diffusers reference-image model: {repo_id}"
            if is_klein
            else f"Diffusers text-to-image: {repo_id}"
        ),
        "license": hf_repo_license(info),
        "pip_extras": list(pip_extras),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    # SDXL-Turbo and similar repos ship fp32 + fp16 + standalone single-file
    # checkpoints simultaneously (~47GB total). The diffusers runtime only
    # needs the fp16 subfolder weights (~7GB). Detect fp16 variants here
    # and filter the snapshot_download manifest accordingly.
    siblings = [s.rfilename for s in getattr(info, "siblings", [])]
    has_fp16_variants = any(".fp16." in name for name in siblings)

    def _download(cache_root: Path) -> Path:
        # The "*/" prefix excludes top-level standalone checkpoints
        # (A1111/ComfyUI single-file format). Diffusers files always
        # live in subfolders (unet/, vae/, text_encoder/, etc.).
        allow_patterns = [
            "model_index.json",
            "*/*.json",
            "*/*.txt",
            # T5 text encoders' SentencePiece tokenizer (tokenizer_2/spiece.model).
            "*/*.model",
            # Chat template shipped as a standalone file (klein's Qwen3
            # tokenizer keeps it only in tokenizer/chat_template.jinja).
            "*/*.jinja",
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
        backend_path=runtime_path,
        download=_download,
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    return hf_tag_search(
        api, query, sort=sort, limit=limit,
        tag="text-to-image", modality="image/generation",
    )


HF_PLUGIN = {
    "modality": "image/generation",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 100,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
