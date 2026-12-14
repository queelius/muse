"""Shared scaffolding for modality HF resolver plugins (`modalities/*/hf.py`).

Plugins are loaded single-file (no relative imports), but absolute
imports of `muse.core.*` work, so the boilerplate every plugin repeated
lives here: the repo-id -> catalog-id rule, the model-card license read,
the plain "list_models(filter=TAG) -> SearchResult" search, and the
transformers-shape download allow-list.

Stdlib-only at import time (SearchResult comes from muse.core.resolvers,
itself stdlib-only), so plugin import cost is unchanged.

The metadata readers below (`hf_has_task`, `hf_model_type`,
`diffusers_pipeline_class`, `read_repo_json`) are the only facts a plugin
may base a modality, runtime or capability decision on: Hub task fields,
tags, file names and the repo's own config files. Never the repo name.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Callable, Iterable

from muse.core.resolvers import ResolverError, SearchResult


def hf_model_id(repo_id: str) -> str:
    """Catalog id for an HF repo: its basename, lowercased."""
    return repo_id.split("/", 1)[-1].lower()


def hf_repo_license(info: Any) -> str | None:
    """License declared on the repo's model card, or None."""
    card = getattr(info, "card_data", None)
    if card is None:
        return None
    return getattr(card, "license", None)


def hf_tags(info: Any) -> set[str]:
    """The repo's Hub tags, lowercased."""
    return {
        t.lower() for t in (getattr(info, "tags", None) or [])
        if isinstance(t, str)
    }


def hf_has_task(info: Any, task: str) -> bool:
    """True when `task` is the repo's `pipeline_tag` or one of its tags."""
    pipeline_tag = getattr(info, "pipeline_tag", None)
    if isinstance(pipeline_tag, str) and pipeline_tag.lower() == task:
        return True
    return task in hf_tags(info)


def hf_sibling_names(info: Any) -> list[str]:
    """Repo-relative file names from the Hub file listing."""
    return [s.rfilename for s in (getattr(info, "siblings", None) or [])]


def hf_config(info: Any) -> Mapping:
    """The `config` summary the Hub returns with repo metadata, or {}.

    For transformers repos it carries `model_type` and `architectures`
    (read from the repo's config.json); for diffusers repos a `diffusers`
    mapping with the pipeline `_class_name` (read from model_index.json).
    """
    config = getattr(info, "config", None)
    return config if isinstance(config, Mapping) else {}


def hf_model_type(info: Any) -> str | None:
    """Lowercased transformers `model_type` from the repo's config, or None."""
    value = hf_config(info).get("model_type")
    return value.lower() if isinstance(value, str) and value else None


def hf_architectures(info: Any) -> tuple[str, ...]:
    """Well-formed `architectures` class names from the repo's config."""
    value = hf_config(info).get("architectures")
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(name for name in value if isinstance(name, str))


def diffusers_pipeline_class(info: Any) -> str | None:
    """The diffusers pipeline `_class_name` from the repo's model_index.json.

    Read from the Hub's config summary (`config.diffusers._class_name`),
    else from the `diffusers:<Class>` tag the Hub derives from the same
    file (also present on search listings, which carry no config).
    """
    section = hf_config(info).get("diffusers")
    if isinstance(section, Mapping):
        value = section.get("_class_name")
        if isinstance(value, str) and value:
            return value
    for tag in getattr(info, "tags", None) or []:
        if isinstance(tag, str) and tag.startswith("diffusers:") and len(tag) > 10:
            return tag[len("diffusers:"):]
    return None


def read_repo_json(
    repo_id: str, filename: str, *, revision: str | None,
) -> dict | None:
    """Read one JSON file from a Hub repo at `revision`.

    Returns None when the repo has no such file. Any other failure (network,
    malformed JSON) raises ResolverError: a pull must not continue on a
    guess when the deciding file could not be read.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    except EntryNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001
        raise ResolverError(
            f"could not read {filename} from {repo_id!r}: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise ResolverError(f"{filename} in {repo_id!r} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ResolverError(f"{filename} in {repo_id!r} is not a JSON object")
    return data


def hf_tag_search(
    api: Any,
    query: str,
    *,
    sort: str,
    limit: int,
    tag: str,
    modality: str,
    keep: Callable[[Any], bool] | None = None,
) -> Iterable[SearchResult]:
    """Yield one SearchResult per repo carrying HF task tag `tag`.

    `keep(repo)` optionally post-filters on the listed repo's metadata
    (its tags, for example). It never sees only the repo name.
    """
    for repo in api.list_models(search=query, filter=tag, sort=sort, limit=limit):
        repo_id = getattr(repo, "id", "") or ""
        if keep is not None and not keep(repo):
            continue
        yield SearchResult(
            uri=f"hf://{repo_id}",
            model_id=hf_model_id(repo_id),
            modality=modality,
            size_gb=None,
            downloads=getattr(repo, "downloads", None),
            license=None,
            description=repo_id,
        )


def transformers_allow_patterns(info: Any) -> list[str]:
    """`snapshot_download` allow-list for a transformers-shape repo.

    Pulls fp16 safetensors when the repo ships them (else all
    safetensors) plus json/txt/md metadata, and skips tf/flax/onnx
    duplicates. Pickle weights (`pytorch_model*.bin`) are a fallback
    only: allowed when the repo has no safetensors at all, so a repo
    shipping both encodings is not downloaded twice. Callers append
    their own tokenizer / processor / `*.py` patterns.
    """
    siblings = [s.rfilename for s in getattr(info, "siblings", None) or []]
    if any(".fp16." in f for f in siblings):
        patterns = ["*.fp16.safetensors", "*.json", "*.txt", "*.md"]
    else:
        patterns = ["*.safetensors", "*.json", "*.txt", "*.md"]
    if not any(f.endswith(".safetensors") for f in siblings):
        patterns.append("pytorch_model*.bin")
    return patterns
