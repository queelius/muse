"""The ``github://`` provider: self-describing code packages on GitHub.

``github://owner/repo/<package id>`` names one package of the repository's
root ``muse.yaml`` header (see `muse.core.package_header`). Resolution reads
the header, and the package's modality ``__init__.py`` if it brings one, at
one commit as data; no repository code runs. The install (see
`catalog_pull`) checks the declared directories out into the model's venv
through `muse.core.python_sources` and records a hash of the files
(`muse.core.packages`).

Network access goes through `python_sources.fetch_remote`, the one seam
tests replace with a local repository.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from huggingface_hub import snapshot_download

from muse.core.package_header import HEADER_FILE, HeaderError, PackageSpec, parse_header
from muse.core.python_sources import github_repo_url, read_at_commit
from muse.core.resolvers import (
    ResolvedModel,
    Resolver,
    ResolverError,
    SearchResult,
    register_resolver,
)

_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def parse_github_uri(uri: str) -> tuple[str, str, str | None]:
    """Split ``github://owner/repo[/package]`` into its parts."""
    prefix = "github://"
    if not uri.startswith(prefix):
        raise ResolverError(f"not a github:// URI: {uri!r}")
    rest = uri[len(prefix):]
    if "@" in rest:
        raise ResolverError(
            f"{uri!r}: a github:// URI takes no @revision; pass --revision "
            f"with a commit, tag or branch"
        )
    parts = rest.split("/")
    if len(parts) not in (2, 3) or not all(p and _NAME_RE.fullmatch(p) for p in parts) \
            or any(p in (".", "..") for p in parts):
        raise ResolverError(
            f"{uri!r} is not github://owner/repo or github://owner/repo/<package id>"
        )
    return parts[0], parts[1], parts[2] if len(parts) == 3 else None


class GitHubResolver(Resolver):
    """Resolver for ``github://`` packages declared by a ``muse.yaml`` header."""

    scheme = "github"
    options = frozenset({"revision"})
    unsupported_reasons = {
        "modality": "a package declares its model's modality in muse.yaml",
        "base_override": "a github:// package is not a LoRA adapter",
    }

    def resolve(self, uri: str, **options: Any) -> ResolvedModel:
        self.check_options(options)
        owner, repo, package_id = parse_github_uri(uri)
        try:
            url = github_repo_url(owner, repo)
        except ValueError as exc:
            raise ResolverError(str(exc)) from None
        commit, texts = read_at_commit(url, options.get("revision"), [HEADER_FILE])
        text = texts[HEADER_FILE]
        if text is None:
            raise ResolverError(f"github.com/{owner}/{repo} has no {HEADER_FILE} at commit {commit}")
        try:
            package = parse_header(text).select(package_id)
        except HeaderError as exc:
            raise ResolverError(f"github.com/{owner}/{repo}@{commit}: {exc}") from None

        modality_tag, light = self._modality(url, commit, owner, repo, package)
        model = package.model
        if modality_tag is not None and model.modality != modality_tag:
            raise ResolverError(
                f"{HEADER_FILE}: package {package.id!r}: model.modality "
                f"{model.modality!r} differs from the MODALITY {modality_tag!r} "
                f"its modality package exports"
            )
        if modality_tag is None:
            from muse.core.discovery import modality_tags

            if model.modality not in modality_tags():
                raise ResolverError(
                    f"{HEADER_FILE}: package {package.id!r}: modality "
                    f"{model.modality!r} is not installed and the package does "
                    f"not bring it"
                )

        repo_ref = f"{owner}/{repo}"
        block = {
            "repo": repo_ref,
            "commit": commit,
            "id": package.id,
            "model_path": model.path,
            "modality_path": package.modality.path if package.modality else None,
            "modality": modality_tag,
        }
        from muse.core.packages import python_sources

        manifest: dict[str, Any] = {
            "model_id": model.model_id,
            "modality": model.modality,
            "hf_repo": model.weights.repo if model.weights else "",
            "backend_path": model.entry,
            "revision": commit,
            "pip_extras": list(model.requirements),
            "system_packages": [],
            "capabilities": dict(model.capabilities),
            "python_sources": python_sources(block),
            "package": block,
            **model.facts,
        }
        provenance: list[dict[str, Any]] = [{
            "kind": "git",
            "repo": f"github.com/{repo_ref}",
            "revision": commit,
            "paths": [p for p in (model.path, block["modality_path"]) if p],
        }]
        notices = [
            f"github.com/{repo_ref} at commit {commit}: muse will install package "
            f"{package.id!r} and execute its code with this server's privileges "
            f"(there is no sandbox)",
        ]
        if light:
            notices.append(
                f"Restart `muse serve` so the gateway mounts the model-free "
                f"routes of modality {modality_tag}."
            )
        if model.weights is None:
            manifest["weights"] = "none"
            download = _no_download
        else:
            weights = model.weights
            provenance.append({
                "repo_id": weights.repo, "revision": weights.revision,
                "subdir": "", "allow_patterns": None,
            })

            def download(cache_dir: Path) -> Path:
                return Path(snapshot_download(
                    repo_id=weights.repo, revision=weights.revision,
                    cache_dir=str(cache_dir),
                ))

        return ResolvedModel(
            manifest=manifest,
            backend_path=model.entry,
            download=download,
            artifact_provenance=tuple(provenance),
            notices=tuple(notices),
        )

    @staticmethod
    def _modality(
        url: str, commit: str, owner: str, repo: str, package: PackageSpec,
    ) -> tuple[str | None, bool]:
        if package.modality is None:
            return None, False
        init = f"{package.modality.path}/__init__.py"
        _, texts = read_at_commit(url, commit, [init])
        source = texts[init]
        if source is None:
            raise ResolverError(
                f"github.com/{owner}/{repo}@{commit}: package {package.id!r} "
                f"declares modality path {package.modality.path!r}, which has no __init__.py"
            )
        from muse.core.discovery import check_modality_source

        try:
            return check_modality_source(source)
        except ValueError as exc:
            raise ResolverError(
                f"github.com/{owner}/{repo}@{commit}: modality "
                f"{package.modality.path!r}: {exc}"
            ) from None

    def search(self, query: str, **filters: Any) -> Iterable[SearchResult]:
        raise ResolverError(
            "github:// has no search; pull github://owner/repo/<package id> directly"
        )


def _no_download(cache_dir: Path) -> Path:
    raise ResolverError("a package with weights: none has nothing to download")


register_resolver(GitHubResolver())
