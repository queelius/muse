"""HF resolver plugin for GGUF and VLM chat/completion models.

One rule picks the runtime: a repo with `.gguf` files resolves to the
managed llama-server runtime (LlamaServerModel), whatever its pipeline
tag; a repo without `.gguf` files resolves to the transformers vision
runtime (HFVisionLanguageModel) when it is tagged `image-text-to-text` or
has a known VLM model_type. A GGUF model is text-only (no `--mmproj`), so
it reports supports_vision false. The variant (quant tag) is required for
GGUFs: a single GGUF repo often publishes 5+ quants and there is no
defensible default.
`muse search foo --modality chat/completion` enumerates each variant as a
separate row.

This plugin is loaded by `discover_hf_plugins` via single-file import,
so it must NOT use relative imports or import from sibling modality
modules. See docs/HF_PLUGINS.md for the authoring rules.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from muse.core.gguf import gguf_shard_files, is_model_weights
from muse.core.resolvers import (
    ResolvedModel,
    ResolverError,
    SearchResult,
    hf_commit_revision,
)
from muse.core.hf_plugin_helpers import hf_model_id, hf_repo_license
from muse.core.runtime_helpers import GGUF_DEFAULT_CONTEXT_LENGTH


_VARIANT_RE = re.compile(
    r"(q\d+_[a-z0-9_]+|iq\d+_[a-z0-9]+|f16|bf16|f32)", re.IGNORECASE,
)

_RUNTIME_PATH = "muse.modalities.chat_completion.runtimes.llama_server:LlamaServerModel"
_PIP_EXTRAS: tuple[str, ...] = ()

# VLM detection constants
_VLM_MULTI_IMAGE_MODEL_TYPES = frozenset({
    "idefics3",
    "smolvlm",
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_5",
    "pixtral",
    "llava_next",
    "minicpmv",
})
_VLM_SINGLE_IMAGE_MODEL_TYPES = frozenset({"llava"})
_VLM_RUNTIME_PATH = (
    "muse.modalities.chat_completion.runtimes.transformers_vlm:HFVisionLanguageModel"
)
_VLM_PIP_EXTRAS = (
    "torch>=2.1.0",
    "torchvision",
    "transformers>=4.46.0",
    "accelerate",
    "Pillow",
)


def _extract_variant(gguf_filename: str) -> str:
    stem = Path(gguf_filename).stem
    m = _VARIANT_RE.search(stem)
    return (m.group(1).lower() if m else stem).replace(".", "_")


def _match_gguf_variant(repo_id: str, files: list[str], variant: str) -> str | None:
    """The one model file `variant` names, or None when it names none.

    `variant` is a quant tag (`q4_k_m`) or the exact name of one model
    file. `files` are model weight files only. A split model counts once
    (its first shard). A tag matching more than one distinct file is an
    error listing them.
    """
    if variant in files:
        return variant
    norm = variant.lower()
    matches = sorted({
        gguf_shard_files(f)[0] if _shard_name_ok(f) else f
        for f in files
        if _extract_variant(f) == norm
    })
    if len(matches) > 1:
        raise ResolverError(
            f"variant {variant!r} matches several model files in {repo_id}: "
            f"{matches}; name the file instead: hf://{repo_id}@<file>"
        )
    return matches[0] if matches else None


def _shard_name_ok(filename: str) -> bool:
    try:
        gguf_shard_files(filename)
    except ValueError:
        return False
    return True


def _variant_files(repo_id: str, siblings: list[str], matched: str) -> tuple[str, ...]:
    """All files of `matched`'s variant: itself, or every shard of a split.

    The first shard is what llama.cpp opens; a missing shard is a resolve
    error rather than a half-downloaded model.
    """
    try:
        shards = gguf_shard_files(matched)
    except ValueError as e:
        raise ResolverError(f"{repo_id}: {e}") from None
    missing = [f for f in shards if f not in set(siblings)]
    if missing:
        raise ResolverError(
            f"{repo_id} is missing GGUF shard(s) {missing} of {matched!r}"
        )
    return shards


def _gguf_model_id(repo_id: str, variant: str) -> str:
    base = hf_model_id(repo_id)
    if not base.endswith("-gguf"):
        base = f"{base}-gguf"
    return f"{base}-{variant.lower().replace('_', '-')}"


_TOOLS_IN_TEMPLATE = re.compile(r"(\bif\s+tools\b|\{\{\s*tools|tool_calls)")


def _sniff_supports_tools(chat_template: Any) -> bool | None:
    """True when the chat template text formats tools, None when there is none.

    tokenizer_config.json may hold one template string or a list of named
    templates ({name, template}); any template that formats tools counts,
    because llama-server picks a tool-use template when tools are sent.
    """
    if isinstance(chat_template, list):
        texts = [t.get("template") for t in chat_template if isinstance(t, dict)]
        texts = [t for t in texts if isinstance(t, str) and t]
    elif isinstance(chat_template, str) and chat_template:
        texts = [chat_template]
    else:
        return None
    if not texts:
        return None
    return any(_TOOLS_IN_TEMPLATE.search(t) for t in texts)


def _try_sniff_tools_from_repo(
    repo_id: str,
    revision: str | None = None,
) -> bool | None:
    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer_config.json",
            revision=revision,
        )
    except Exception:
        return None
    try:
        cfg = json.loads(Path(path).read_text())
    except Exception:
        return None
    return _sniff_supports_tools(cfg.get("chat_template"))


def _try_sniff_context_length_from_repo(
    repo_id: str,
    revision: str | None = None,
) -> int | None:
    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            revision=revision,
        )
        cfg = json.loads(Path(path).read_text())
        return int(cfg.get("max_position_embeddings") or 0) or None
    except Exception:
        return None


def _is_vlm(info) -> tuple[bool, bool]:
    """Detect VLM repos. Returns (is_vlm, supports_multi_image)."""
    tags = set(getattr(info, "tags", []) or [])
    pipeline_tag = getattr(info, "pipeline_tag", None)
    cfg = getattr(info, "config", None) or {}
    model_type = (cfg.get("model_type") or "").lower()
    # Vision-encoder-decoder checkpoints (TrOCR, Nougat, TexTeller) are OCR /
    # vision2seq models, not AutoModelForImageTextToText chat VLMs, even when
    # the Hub attaches the `image-text-to-text` tag.
    if model_type == "vision-encoder-decoder" or "vision-encoder-decoder" in tags:
        return False, False
    if model_type in _VLM_MULTI_IMAGE_MODEL_TYPES:
        return True, True
    if model_type in _VLM_SINGLE_IMAGE_MODEL_TYPES:
        return True, False
    # Repos carrying `image-to-text` without a known VLM model_type belong to
    # `image/ocr` (which declares priority 110); defer to it.
    if "image-to-text" in tags or pipeline_tag == "image-to-text":
        return False, False
    if "image-text-to-text" in tags or pipeline_tag == "image-text-to-text":
        # Tag-only signal: assume multi-image (most VLMs of this generation
        # support it).
        return True, True
    return False, False


def _gguf_siblings(info) -> list[str]:
    return [
        s.rfilename for s in getattr(info, "siblings", None) or []
        if s.rfilename.endswith(".gguf")
    ]


def _sniff(info) -> bool:
    return bool(_gguf_siblings(info)) or _is_vlm(info)[0]


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    revision = hf_commit_revision(info)
    if not _gguf_siblings(info):
        is_vlm, multi_image = _is_vlm(info)
        if not is_vlm:
            raise ResolverError(f"no .gguf files in {repo_id}")
        license_str = hf_repo_license(info)
        manifest = {
            "model_id": hf_model_id(repo_id),
            "modality": "chat/completion",
            "hf_repo": repo_id,
            "description": f"VLM via HF resolver: {repo_id}",
            "license": license_str,
            "pip_extras": list(_VLM_PIP_EXTRAS),
            "capabilities": {
                "supports_vision": True,
                "supports_multi_image": multi_image,
                "supports_tools": False,
            },
        }
        if revision is not None:
            manifest["revision"] = revision

        def _download(cache_dir: Path) -> Path:
            return Path(snapshot_download(
                repo_id=repo_id,
                cache_dir=str(cache_dir) if cache_dir else None,
                revision=revision,
            ))

        return ResolvedModel(
            manifest=manifest,
            backend_path=_VLM_RUNTIME_PATH,
            download=_download,
        )

    siblings = [s.rfilename for s in getattr(info, "siblings", None) or []]
    model_files = [f for f in _gguf_siblings(info) if is_model_weights(f)]
    if not model_files:
        raise ResolverError(f"no GGUF model weights in {repo_id} (only mmproj files)")
    available = sorted({_extract_variant(f) for f in model_files})
    if variant is None:
        raise ResolverError(
            f"variant required for GGUF repo {repo_id}; available: {available}"
        )
    matched = _match_gguf_variant(repo_id, model_files, variant)
    if matched is None:
        raise ResolverError(
            f"variant {variant!r} not found in {repo_id}; available: {available}"
        )

    variant_files = _variant_files(repo_id, siblings, matched)
    matched = variant_files[0]

    supports_tools = _try_sniff_tools_from_repo(repo_id, revision=revision)
    ctx_length = _try_sniff_context_length_from_repo(repo_id, revision=revision)

    model_id = _gguf_model_id(repo_id, _extract_variant(matched))
    capabilities: dict[str, Any] = {
        "gguf_file": matched,
        "supports_vision": False,
        "parallel_slots": 1,
        "context_length": GGUF_DEFAULT_CONTEXT_LENGTH,
    }
    if supports_tools is not None:
        capabilities["supports_tools"] = supports_tools
    if ctx_length:
        # Cap the per-request context (KV cache) at 8192; the trained maximum
        # is recorded as max_context_length. Sizing the cache for it costs
        # gigabytes (Qwen3-0.6B: 40,960 tokens ~= 4.7 GB of f16 KV for
        # 0.5 GB of weights) that most requests never use.
        capabilities["context_length"] = min(ctx_length, GGUF_DEFAULT_CONTEXT_LENGTH)
        capabilities["max_context_length"] = ctx_length

    manifest = {
        "model_id": model_id,
        "modality": "chat/completion",
        "hf_repo": repo_id,
        "description": f"GGUF model: {repo_id} ({variant})",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    allow_patterns = [*variant_files, "tokenizer*", "config.json", "*.md"]

    def _download(cache_root: Path) -> Path:
        return Path(snapshot_download(
            repo_id=repo_id, allow_patterns=allow_patterns,
            cache_dir=str(cache_root) if cache_root else None,
            revision=revision,
        ))

    return ResolvedModel(
        manifest=manifest,
        backend_path=_RUNTIME_PATH,
        download=_download,
        allow_patterns=tuple(allow_patterns),
    )


def _search(api: HfApi, query: str, *, sort: str, limit: int) -> Iterable[SearchResult]:
    repos = api.list_models(search=query, filter="gguf", sort=sort, limit=limit)
    for repo in repos:
        siblings = getattr(repo, "siblings", None) or []
        if not siblings:
            try:
                info = api.repo_info(repo.id, files_metadata=True)
                siblings = info.siblings
            except Exception:
                continue
        variant_to_size: dict[str, float] = {}
        for s in siblings:
            if not is_model_weights(s.rfilename):
                continue
            variant = _extract_variant(s.rfilename)
            size_bytes = getattr(s, "size", None) or 0
            variant_to_size[variant] = variant_to_size.get(variant, 0) + size_bytes
        for variant, total_bytes in variant_to_size.items():
            yield SearchResult(
                uri=f"hf://{repo.id}@{variant}",
                model_id=_gguf_model_id(repo.id, variant),
                modality="chat/completion",
                size_gb=(total_bytes / 1e9) if total_bytes else None,
                downloads=getattr(repo, "downloads", None),
                license=None,
                description=f"{repo.id} ({variant})",
            )


HF_PLUGIN = {
    "modality": "chat/completion",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    "priority": 100,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
