"""Declarative builder and shared helpers for simple modality HF plugins.

Many modality ``hf.py`` plugins follow the same single-repo pattern:
sniff Hub metadata, optionally validate the repo, synthesize a manifest
carrying the resolved commit, download via ``snapshot_download`` with a
pattern filter, and search via ``hf_tag_search``. ``simple_plugin``
packages that boilerplate while preserving per-module
``snapshot_download`` patchability for tests and single-file
``spec_from_file_location`` loading.

Kept lightweight (stdlib + ``huggingface_hub`` + ``muse.core`` only) so
plugin discovery stays fast and CLI-safe without server or ML deps.
"""
from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download as _hf_snapshot_download

from muse.core.hf_plugin_helpers import (
    hf_model_id,
    hf_repo_license,
    hf_sibling_names,
    hf_tag_search,
    transformers_allow_patterns,
)
from muse.core.resolvers import (
    ResolvedModel,
    ResolverError,
    SearchResult,
    hf_commit_revision,
)


def has_sibling(info: Any, filename: str) -> bool:
    """True when any sibling file in ``info`` has basename ``filename``."""
    return any(Path(name).name == filename for name in hf_sibling_names(info))


def has_required_files(info: Any, required_files: Iterable[str]) -> bool:
    """True when every repo-relative path in ``required_files`` exists in ``info``."""
    siblings = set(hf_sibling_names(info))
    return all(name in siblings for name in required_files)


def transformers_patterns(*extra: str) -> Callable[[Any], list[str]]:
    """Build an ``allow_patterns`` callable for transformers-shape repos.

    Starts from ``transformers_allow_patterns(info)`` and appends each
    pattern in ``extra`` that is not already present.
    """
    extra_tuple = tuple(extra)

    def _patterns(info: Any) -> list[str]:
        patterns = transformers_allow_patterns(info)
        for pattern in extra_tuple:
            if pattern not in patterns:
                patterns.append(pattern)
        return patterns

    return _patterns


def diffusers_patterns(
    *extra: str,
    include_bin: bool = False,
) -> Callable[[Any], list[str]]:
    """Build an ``allow_patterns`` callable for diffusers subfolder repos.

    Includes ``model_index.json``, subfolder JSON/TXT metadata, ``extra``,
    and fp16 subfolder weights when the repo ships ``.fp16.`` variants
    (otherwise full-precision subfolder weights).
    """
    extra_tuple = tuple(extra)

    def _patterns(info: Any) -> list[str]:
        patterns = ["model_index.json", "*/*.json", "*/*.txt"]
        for pattern in extra_tuple:
            if pattern not in patterns:
                patterns.append(pattern)
        has_fp16 = any(".fp16." in name for name in hf_sibling_names(info))
        if has_fp16:
            patterns.append("*/*.fp16.safetensors")
            if include_bin:
                patterns.append("*/*.fp16.bin")
        else:
            patterns.append("*/*.safetensors")
            if include_bin:
                patterns.append("*/*.bin")
        return patterns

    return _patterns


def _caller_module_globals() -> dict[str, Any] | None:
    """Return the caller's module globals dict when invoked at module top level."""
    frame = inspect.currentframe()
    caller = None
    try:
        # Frame 0: _caller_module_globals, frame 1: simple_plugin, frame 2: plugin module.
        if frame is not None and frame.f_back is not None:
            caller = frame.f_back.f_back
        if caller is not None and caller.f_locals is caller.f_globals:
            return caller.f_globals
        return None
    finally:
        del caller
        del frame


def simple_plugin(
    *,
    modality: str,
    runtime_path: str,
    pip_extras: Sequence[str],
    priority: int,
    sniff: Callable[[Any], bool],
    description: str | Callable[[str, Any], str],
    system_packages: Sequence[str] = (),
    capabilities: (
        Mapping[str, Any]
        | Callable[[str, Any, str | None], Mapping[str, Any]]
        | None
    ) = None,
    allow_patterns: Sequence[str] | Callable[[Any], Sequence[str]] | None = None,
    required_files: Sequence[str] = (),
    search_tag: str | None = None,
    search_keep: Callable[[Any], bool] | None = None,
    search: Callable[..., Iterable[SearchResult]] | None = None,
    validate: Callable[[str, str | None, Any], None] | None = None,
    resolve_runtime: Callable[[str, Any], str] | None = None,
    module_globals: dict[str, Any] | None = None,
    snapshot_download_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Build a standard ``HF_PLUGIN`` dict for a single-repo modality plugin.

    When called at module top level without an explicit ``snapshot_download_fn``,
    ensures ``snapshot_download`` is bound on the plugin module and resolves it
    dynamically at download time so test patches on
    ``<plugin_module>.snapshot_download`` take effect transparently.
    """
    if (search is None) == (search_tag is None):
        raise ValueError("specify exactly one of 'search' or 'search_tag'")
    if search_keep is not None and search_tag is None:
        raise ValueError("'search_keep' requires 'search_tag'")

    pip_extras_tuple = tuple(pip_extras)
    system_packages_tuple = tuple(system_packages)
    required_files_tuple = tuple(required_files)

    target_globals: dict[str, Any] | None = None
    if snapshot_download_fn is None:
        target_globals = (
            module_globals if module_globals is not None else _caller_module_globals()
        )
        if target_globals is not None:
            target_globals.setdefault("snapshot_download", _hf_snapshot_download)

    def _resolve(repo_id: str, variant: str | None, info: Any) -> ResolvedModel:
        if validate is not None:
            validate(repo_id, variant, info)
        if required_files_tuple:
            siblings = set(hf_sibling_names(info))
            missing = [name for name in required_files_tuple if name not in siblings]
            if missing:
                raise ResolverError(
                    f"unsupported {modality} checkpoint shape for {repo_id!r}: "
                    f"missing {', '.join(missing)}"
                )

        revision = hf_commit_revision(info)
        raw_caps = (
            capabilities(repo_id, info, revision)
            if callable(capabilities)
            else (capabilities or {})
        )
        resolved_caps = copy.deepcopy(dict(raw_caps))
        resolved_desc = (
            description(repo_id, info)
            if callable(description)
            else f"{description}: {repo_id}"
        )
        backend_path = (
            resolve_runtime(repo_id, info)
            if resolve_runtime is not None
            else runtime_path
        )

        manifest: dict[str, Any] = {
            "model_id": hf_model_id(repo_id),
            "modality": modality,
            "hf_repo": repo_id,
            "description": resolved_desc,
            "license": hf_repo_license(info),
            "pip_extras": list(pip_extras_tuple),
            "system_packages": list(system_packages_tuple),
            "capabilities": resolved_caps,
        }
        if revision is not None:
            manifest["revision"] = revision

        resolved_patterns: tuple[str, ...] | None
        if allow_patterns is None:
            resolved_patterns = None
        elif callable(allow_patterns):
            resolved_patterns = tuple(allow_patterns(info))
        else:
            resolved_patterns = tuple(allow_patterns)

        def _download(cache_root: Path) -> Path:
            if snapshot_download_fn is not None:
                dl = snapshot_download_fn
            elif target_globals is not None:
                dl = target_globals.get("snapshot_download") or _hf_snapshot_download
            else:
                dl = _hf_snapshot_download

            download_kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "cache_dir": str(cache_root) if cache_root else None,
            }
            if resolved_patterns is not None:
                download_kwargs["allow_patterns"] = list(resolved_patterns)
            if revision is not None:
                download_kwargs["revision"] = revision
            return Path(dl(**download_kwargs))

        return ResolvedModel(
            manifest=manifest,
            backend_path=backend_path,
            download=_download,
            allow_patterns=resolved_patterns,
        )

    if search is not None:
        search_fn = search
    else:
        assert search_tag is not None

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
                tag=search_tag,
                modality=modality,
                keep=search_keep,
            )

        search_fn = _search

    return {
        "modality": modality,
        "runtime_path": runtime_path,
        "pip_extras": pip_extras_tuple,
        "system_packages": system_packages_tuple,
        "priority": priority,
        "sniff": sniff,
        "resolve": _resolve,
        "search": search_fn,
    }
