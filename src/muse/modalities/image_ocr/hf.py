"""HF resolver plugin for image/ocr.

Sniffs the canonical `image-to-text` task (pipeline_tag or tag) for
vision-encoder + text-decoder OCR models. The repo name is never
consulted: a checkpoint without the task needs `--modality image/ocr`.
`supports_math` and `supports_handwritten` are not in repo metadata, so
only curated entries set them.

Does NOT claim `image-text-to-text` tag (those are VLMs, future #97
image/description modality). The exclusion is explicit because some
VLM repos still carry the older `image-to-text` tag too; we want to
leave VLM dispatch to the VLM modality when it lands.

Priority 110: tag-based, more specific than the text-classification
catch-all (200) but loses to file-pattern plugins (100). Same slot as
image_segmentation, audio_embedding.

Loaded via single-file import; no relative imports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.resolvers import ResolvedModel, SearchResult, hf_commit_revision
from muse.core.hf_plugin_helpers import (
    hf_has_task,
    hf_model_id,
    hf_repo_license,
    hf_tag_search,
    transformers_allow_patterns,
)


_RUNTIME_PATH = (
    "muse.modalities.image_ocr.runtimes.hf_vision2seq:HFVision2SeqRuntime"
)
# torchvision is required by transformers.AutoImageProcessor on the
# split-component path (repos that lack preprocessor_config.json, like
# TexTeller and other older vision-encoder-decoder OCR repos). Without
# it, AutoImageProcessor.from_pretrained raises ImportError. The
# transformers 4.x AutoProcessor unified path (TrOCR, Nougat) doesn't
# need torchvision, but listing it unconditionally matches the
# pip_extras audit philosophy (declare every direct + transitive
# import the runtime can hit at load time).
_PIP_EXTRAS = (
    "torch>=2.1.0",
    "torchvision>=0.16.0",
    "transformers>=4.40.0",
    "Pillow",
)


def _sniff(info) -> bool:
    # `image-to-text` -> OCR shape (vision-encoder-decoder). A repo tagged
    # only `image-text-to-text` is a VLM (Llava / Qwen-VL style) and is
    # left to chat/completion. Both tags -> the image-to-text presence
    # proves an OCR-compatible mode, so it is claimed here.
    return hf_has_task(info, "image-to-text")


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    capabilities: dict = {"device": "auto"}

    revision = hf_commit_revision(info)
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "image/ocr",
        "hf_repo": repo_id,
        "description": f"OCR model: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(_PIP_EXTRAS),
        "system_packages": [],
        "capabilities": capabilities,
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        allow_patterns = transformers_allow_patterns(info)
        # Tokenizer + processor files. AutoProcessor reads
        # preprocessor_config.json to dispatch to TrOCRProcessor /
        # NougatProcessor / etc.
        allow_patterns.extend([
            "tokenizer*", "spiece.model", "preprocessor_config.json",
            "vocab.json", "merges.txt", "special_tokens_map.json",
            "added_tokens.json", "generation_config.json",
        ])
        return Path(snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            cache_dir=str(cache_root) if cache_root else None,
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
        tag="image-to-text", modality="image/ocr",
    )


HF_PLUGIN = {
    "modality": "image/ocr",
    "runtime_path": _RUNTIME_PATH,
    "pip_extras": _PIP_EXTRAS,
    "system_packages": (),
    # 110: tag-based, more specific than text-classification (200)
    # but loses to file-pattern plugins (100). Same slot as
    # image_segmentation, audio_embedding.
    "priority": 110,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
