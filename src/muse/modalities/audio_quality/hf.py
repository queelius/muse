"""HF resolver plugin for ``audio/quality`` model families.

Families are told apart by their files, never by the repo name. A UTMOS
checkpoint ships ``utmos_state_dict.pt``, a file name unique to it, so the
sniff claims it. An Audiobox Aesthetics checkpoint is a plain
``model.safetensors`` plus ``config.json``, which identifies no modality,
so it resolves only with an explicit modality (the curated entry or
``--modality audio/quality``). Priority 100, ahead of the broad
``audio/classification`` tag resolver.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from huggingface_hub import HfApi, snapshot_download

from muse.core.resolvers import (
    ResolvedModel,
    ResolverError,
    SearchResult,
    hf_commit_revision,
)
from muse.core.hf_plugin_helpers import hf_model_id, hf_repo_license


_UTMOS_RUNTIME = "muse.modalities.audio_quality.runtimes.utmos:UTMOSRuntime"
_AUDIOBOX_RUNTIME = (
    "muse.modalities.audio_quality.runtimes.audiobox_aesthetics"
    ":AudioboxAestheticsRuntime"
)
_UTMOS_EXTRAS = (
    "torch>=2.11",
    "utmos-pytorch>=0.1.0",
    "torchcodec>=0.12",
)
_AUDIOBOX_EXTRAS = (
    "torch>=2.11",
    "audiobox_aesthetics>=0.0.4",
    "torchcodec>=0.12",
)


@dataclass(frozen=True)
class _Family:
    search_hint: str
    required_files: tuple[str, ...]
    runtime_path: str
    pip_extras: tuple[str, ...]
    system_packages: tuple[str, ...]
    allow_patterns: tuple[str, ...]
    description: str
    search_terms: tuple[str, ...]
    quality_axes: tuple[str, ...]
    primary_score: str
    # True when the required files alone identify the family (and so the
    # modality); False when they are a generic checkpoint shape.
    files_identify_family: bool


_UTMOS = _Family(
    search_hint="utmos",
    required_files=("utmos_state_dict.pt",),
    runtime_path=_UTMOS_RUNTIME,
    pip_extras=_UTMOS_EXTRAS,
    system_packages=("ffmpeg",),
    allow_patterns=("utmos_state_dict.pt", "README.md"),
    description="UTMOS speech-naturalness MOS predictor",
    search_terms=(
        "audio", "speech", "quality", "naturalness", "mos", "tts",
    ),
    quality_axes=("naturalness",),
    primary_score="naturalness",
    files_identify_family=True,
)
_AUDIOBOX = _Family(
    search_hint="audiobox-aesthetics",
    required_files=("model.safetensors", "config.json"),
    runtime_path=_AUDIOBOX_RUNTIME,
    pip_extras=_AUDIOBOX_EXTRAS,
    system_packages=("ffmpeg",),
    allow_patterns=("model.safetensors", "config.json", "README.md"),
    description="Audiobox Aesthetics four-axis audio quality assessor",
    search_terms=(
        "audio", "speech", "quality", "production", "aesthetics",
        "music", "sound",
    ),
    quality_axes=(
        "content_enjoyment",
        "content_usefulness",
        "production_complexity",
        "production_quality",
    ),
    primary_score="production_quality",
    files_identify_family=False,
)
# File-identified families first: a repo with utmos_state_dict.pt is UTMOS
# even if it also ships a model.safetensors + config.json.
_FAMILIES = (_UTMOS, _AUDIOBOX)


def _family_for_info(info) -> _Family | None:
    """The first family whose required files the repo ships, else None."""
    siblings = {
        sibling.rfilename
        for sibling in (getattr(info, "siblings", None) or [])
    }
    return next(
        (family for family in _FAMILIES
         if all(name in siblings for name in family.required_files)),
        None,
    )


def _sniff(info) -> bool:
    family = _family_for_info(info)
    return family is not None and family.files_identify_family


def _resolve(repo_id: str, variant: str | None, info) -> ResolvedModel:
    family = _family_for_info(info)
    if family is None:
        raise ResolverError(
            f"unsupported audio-quality checkpoint shape for {repo_id!r}"
        )
    revision = hf_commit_revision(info)
    manifest = {
        "model_id": hf_model_id(repo_id),
        "modality": "audio/quality",
        "hf_repo": repo_id,
        "description": f"{family.description}: {repo_id}",
        "license": hf_repo_license(info),
        "pip_extras": list(family.pip_extras),
        "system_packages": list(family.system_packages),
        "capabilities": {
            "device": "auto",
            "window_seconds": 10.0,
            "max_duration_seconds": 600.0,
            "quality_axes": list(family.quality_axes),
            "primary_score": family.primary_score,
            "supports_reference_text": False,
        },
    }
    if revision is not None:
        manifest["revision"] = revision

    def _download(cache_root: Path) -> Path:
        return Path(snapshot_download(
            repo_id=repo_id,
            allow_patterns=list(family.allow_patterns),
            cache_dir=str(cache_root) if cache_root else None,
            revision=revision,
        ))

    return ResolvedModel(
        manifest=manifest,
        backend_path=family.runtime_path,
        download=_download,
    )


def _matches_query(repo_id: str, family: _Family, query: str) -> bool:
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    if not tokens:
        return True
    haystack = " ".join((
        repo_id.lower(),
        family.description.lower(),
        family.search_hint,
        *family.search_terms,
    ))
    return all(token in haystack for token in tokens)


def _complete_info(api: HfApi, repo):
    siblings = getattr(repo, "siblings", None)
    if isinstance(siblings, (list, tuple)) and siblings:
        return repo
    return api.model_info(repo.id)


def _search(
    api: HfApi,
    query: str,
    *,
    sort: str,
    limit: int,
) -> Iterable[SearchResult]:
    if limit <= 0:
        return
    # Generic queries such as "speech quality" do not necessarily occur in
    # repository ids. Search the Hub with each family's search term, then
    # label each hit by its files: a file-identified family is
    # audio/quality, a generic checkpoint shape is "unknown" (pull it with
    # --modality audio/quality).
    candidates: dict[str, SearchResult] = {}
    for searched in _FAMILIES:
        for repo in api.list_models(
            search=searched.search_hint,
            sort=sort,
            limit=None,
            full=True,
        ):
            if repo.id in candidates or not _matches_query(
                repo.id, searched, query,
            ):
                continue
            info = _complete_info(api, repo)
            family = _family_for_info(info)
            if family is None:
                continue
            candidates[repo.id] = SearchResult(
                uri=f"hf://{repo.id}",
                model_id=hf_model_id(repo.id),
                modality=(
                    "audio/quality" if family.files_identify_family else "unknown"
                ),
                size_gb=None,
                downloads=getattr(info, "downloads", None),
                license=hf_repo_license(info),
                description=family.description,
                metadata={
                    "likes": getattr(info, "likes", None),
                    "last_modified": getattr(info, "last_modified", None),
                },
            )

    rows = list(candidates.values())
    if sort == "downloads":
        rows.sort(key=lambda row: row.downloads or 0, reverse=True)
    elif sort == "likes":
        rows.sort(
            key=lambda row: row.metadata.get("likes") or 0,
            reverse=True,
        )
    elif sort == "lastModified":
        rows.sort(
            key=lambda row: str(row.metadata.get("last_modified") or ""),
            reverse=True,
        )
    yield from rows[:limit]


HF_PLUGIN = {
    "modality": "audio/quality",
    "runtime_path": _UTMOS_RUNTIME,
    "pip_extras": _UTMOS_EXTRAS,
    "system_packages": ("ffmpeg",),
    "priority": 100,
    "sniff": _sniff,
    "resolve": _resolve,
    "search": _search,
}
