"""Resolver abstraction: URIs in, synthesized model records out.

A Resolver translates a URI like `hf://Qwen/Qwen3-8B-GGUF@q4_k_m` into a
ResolvedModel (synthesized manifest + backend class path + downloader
function). Resolvers also expose `search(query, **filters)` for model
discovery across their backing source (e.g. HuggingFace Hub).

Each resolver is a provider; the contract it follows (which options it
honours, how revisions resolve, the immutable identity it returns) is on
the `Resolver` class and enforced by the module-level `resolve()`.

Design goals:
 - Pluggable: register_resolver(instance) at import time from submodules.
 - Dispatching: `resolve(uri)` / `search(query, backend=...)` find the
   right resolver and forward.
 - Stateless: resolvers hold configuration but no per-call state.

The resolver output feeds directly into the existing pull path:
 - manifest -> catalog.json persisted alongside normal pull state
 - backend_path -> load_backend() imports and instantiates
 - download(cache_dir) -> fetches weights to a local directory
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


# A full, lowercase 40-hex commit id (Hugging Face and Git revisions).
COMMIT_RE = re.compile(r"[0-9a-f]{40}")


class ResolverError(Exception):
    """Raised when resolution or dispatch fails."""


class UnsupportedOptionError(ResolverError):
    """A provider was given a pull option it cannot honour."""


class RevisionError(ResolverError):
    """A revision is malformed, unknown, or conflicts with a reviewed pin."""


# The pull options a provider may receive, by resolver keyword. A provider
# lists the ones it honours in `Resolver.options`; dispatch refuses any other
# option that is set, so an option is never silently ignored.
#   modality       the caller's (or a curated entry's) modality tag
#   revision       a commit, tag or branch; resolved to an immutable commit
#   base_override  `--base`: the base model of a LoRA adapter
# `--id` is not a provider option: the pull applies it to the resolved
# manifest for every provider.
SHARED_OPTIONS: tuple[str, ...] = ("modality", "revision", "base_override")

# How each option is spelled on the CLI, used in error messages.
OPTION_FLAGS = {"modality": "--modality", "revision": "--revision", "base_override": "--base"}

# Longer than any real branch, tag or commit; keeps error messages bounded.
_MAX_REVISION_CHARS = 255


def validate_revision(revision: object) -> str:
    """Return ``revision`` if it is a plausible commit, tag or branch name.

    Only the shape is checked here; the provider decides whether it exists.
    """
    if (
        not isinstance(revision, str)
        or not revision
        or revision.startswith("-")
        or len(revision) > _MAX_REVISION_CHARS
        or any(ch.isspace() or not ch.isprintable() for ch in revision)
    ):
        raise RevisionError(
            "revision must be a commit, tag or branch name: a non-empty "
            "string without spaces that does not start with '-'"
        )
    return revision


def hf_commit_revision(info: Any) -> str | None:
    """Return an immutable Hugging Face commit from repo metadata.

    Modality plugins are also exercised directly by their unit tests and by
    third-party discovery tooling, where synthetic metadata may omit ``sha``.
    The central :class:`HFResolver` rejects that case for real resolutions;
    plugins use this helper to propagate a valid commit without treating an
    absent synthetic field as a mutable revision.
    """
    revision = getattr(info, "sha", None)
    if not isinstance(revision, str) or COMMIT_RE.fullmatch(revision) is None:
        return None
    return revision


@dataclass
class ResolvedModel:
    """Output of Resolver.resolve().

    Fields:
      - manifest: dict with at minimum `model_id`, `modality`, `hf_repo`
        keys, shaped like a MANIFEST in a model script. Flows into
        catalog.json and registry manifest passthrough.
      - backend_path: "module.path:ClassName" for load_backend(). The
        class must accept (hf_repo, local_dir, **kwargs) in its
        constructor, same protocol as scripted models.
      - download: callable that takes a cache directory and returns the
        path to the downloaded weights. Called during `pull`. Allows
        each resolver to control download semantics (snapshot_download,
        single-file download, etc.).
      - artifact_provenance: complete immutable repository receipt for every
        artifact consumed by the download callable. HFResolver validates and
        fills the primary artifact centrally.
      - allow_patterns: fnmatch patterns (or exact relative paths) of the
        primary repo's files the download fetches. None means the whole
        repo. Pull uses it to seed only those files from the shared HF cache.
      - notices: plain sentences the pull logs before it installs anything
        (for example that a package's code will be executed).
      - source_dir: for local directory resolvers, the resolved artifact root
        directory so `--in-place` records the root even when files live in
        nested subdirectories (e.g. `unet/model.safetensors`).
    """
    manifest: dict
    backend_path: str
    download: Callable[[Path], Path]
    artifact_provenance: tuple[dict[str, Any], ...] = ()
    allow_patterns: tuple[str, ...] | None = None
    notices: tuple[str, ...] = ()
    weight_provenance: dict[str, Any] | None = None
    source_dir: Path | None = None


@dataclass
class SearchResult:
    """One candidate model returned from `Resolver.search`.

    Fields mirror what a user sees in a table listing. All optional
    fields may be None when the backend doesn't surface the data.
    """
    uri: str
    model_id: str
    modality: str
    size_gb: float | None = None
    downloads: int | None = None
    license: str | None = None
    description: str | None = None
    metadata: dict = field(default_factory=dict)


class Resolver(ABC):
    """A model provider: one URI scheme, resolved to an immutable model.

    The contract every provider follows:

    1. Options. `options` lists which of `SHARED_OPTIONS` the provider
       honours. `resolve()` (the module function) passes only the options
       that are set, and refuses any set option the provider does not list,
       with the reason from `unsupported_reasons`. A provider never ignores
       an option it was given; if one cannot apply to a particular URI (for
       example `--base` on a repo that is not a LoRA adapter), it raises.
    2. Revisions. A provider that lists `revision` accepts a commit, tag or
       branch and resolves it to one immutable commit before anything is
       downloaded. An unknown revision raises `RevisionError`. A repo the
       provider supports only at a reviewed commit is fetched at that commit
       when no revision is given; a revision resolving elsewhere raises.
    3. Identity. `resolve` returns an immutable identity: a 40-character
       commit in `manifest["revision"]` (Hub, GitHub), or content hashes in
       `artifact_provenance` (local files). The download fetches exactly
       that identity. `resolve()` checks this before returning.
    """

    scheme: str  # subclasses MUST set, e.g. "hf"
    options: frozenset[str] = frozenset()
    # Why an option is not supported, keyed by option name.
    unsupported_reasons: dict[str, str] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        unknown = set(cls.options) - set(SHARED_OPTIONS)
        if unknown:
            raise TypeError(
                f"{cls.__name__}.options names unknown option(s) {sorted(unknown)}; "
                f"shared options are {list(SHARED_OPTIONS)}"
            )

    def check_options(self, options: dict[str, Any]) -> None:
        """Refuse any set option this provider does not honour."""
        for name in SHARED_OPTIONS:
            if options.get(name) is None or name in self.options:
                continue
            reason = self.unsupported_reasons.get(name, "")
            raise UnsupportedOptionError(
                f"{self.scheme}:// does not accept {OPTION_FLAGS[name]}"
                + (f": {reason}" if reason else "")
            )

    def describe(self) -> dict[str, Any]:
        """Public facts for the capabilities document."""
        return {
            "scheme": self.scheme,
            "options": [OPTION_FLAGS[name].lstrip("-") for name in SHARED_OPTIONS
                        if name in self.options],
        }

    @abstractmethod
    def resolve(self, uri: str, **options: Any) -> ResolvedModel:
        """Translate a URI into a ResolvedModel.

        `options` holds only the set options this provider lists in
        `options`; see the class docstring for the contract.
        """

    @abstractmethod
    def search(self, query: str, **filters: Any) -> Iterable[SearchResult]:
        """Search the backend for candidate models."""


_RESOLVERS: dict[str, Resolver] = {}


def register_resolver(resolver: Resolver) -> None:
    """Register a resolver instance under its scheme.

    Re-registration of the same scheme is allowed (overwrites); this
    simplifies test fixtures and future escape-hatch env-var overrides.
    """
    _RESOLVERS[resolver.scheme] = resolver


def _reset_registry_for_tests() -> None:
    """Test hook: clear all registered resolvers."""
    _RESOLVERS.clear()


def parse_uri(uri: str) -> tuple[str, str, str | None]:
    """Split `scheme://ref[@variant]` into (scheme, ref, variant | None).

    Raises ResolverError if the input has no `://` separator.
    """
    if "://" not in uri:
        raise ResolverError(f"not a resolver URI: {uri!r}")
    scheme, rest = uri.split("://", 1)
    if "@" in rest:
        ref, variant = rest.rsplit("@", 1)
    else:
        ref, variant = rest, None
    return scheme, ref, variant


def get_resolver(uri: str) -> Resolver:
    """Return the resolver registered for `uri`'s scheme."""
    scheme, _, _ = parse_uri(uri)
    try:
        return _RESOLVERS[scheme]
    except KeyError:
        raise ResolverError(
            f"no resolver for scheme {scheme!r}; "
            f"registered: {sorted(_RESOLVERS)}"
        )


def resolve(
    uri: str,
    *,
    modality: str | None = None,
    base_override: str | None = None,
    revision: str | None = None,
) -> ResolvedModel:
    """Resolve a URI through the resolver registered for its scheme.

    `modality` bypasses sniff dispatch and routes to the plugin claiming
    that modality (curated aliases with an explicit `modality:` field).
    `base_override` is the operator's `--base` pin for a LoRA adapter pull.
    `revision` is a commit, tag or branch (`--revision`, a curated pin, or
    the installed commit on a bare-id re-pull). Only the options that are
    set are forwarded; one the provider does not honour raises
    `UnsupportedOptionError` (see `Resolver`).

    Raises ResolverError if no resolver matches the scheme, or if
    `modality` is set and no plugin claims that modality.
    """
    if revision is not None:
        validate_revision(revision)
    options = {
        name: value
        for name, value in (
            ("modality", modality),
            ("base_override", base_override),
            ("revision", revision),
        )
        if value is not None
    }
    resolver = get_resolver(uri)
    resolver.check_options(options)
    resolved = resolver.resolve(uri, **options)
    check_immutable_identity(resolved, scheme=resolver.scheme)
    return resolved


def check_immutable_identity(resolved: ResolvedModel, *, scheme: str) -> None:
    """Enforce contract rule 3: a commit, or a content hash per artifact."""
    manifest = getattr(resolved, "manifest", None)
    revision = manifest.get("revision") if isinstance(manifest, dict) else None
    if isinstance(revision, str) and COMMIT_RE.fullmatch(revision):
        return
    items = tuple(getattr(resolved, "artifact_provenance", ()) or ())
    if items and all(
        isinstance(item, dict)
        and (
            (isinstance(item.get("sha256"), str) and len(item["sha256"]) == 64)
            or (isinstance(item.get("revision"), str)
                and COMMIT_RE.fullmatch(item["revision"]))
        )
        for item in items
    ):
        return
    raise ResolverError(
        f"{scheme}:// resolver returned no immutable identity (a 40-character "
        f"commit in manifest['revision'], or a sha256 for every artifact)"
    )


def provider_descriptions() -> list[dict[str, Any]]:
    """`describe()` of every registered provider, sorted by scheme."""
    return [_RESOLVERS[scheme].describe() for scheme in sorted(_RESOLVERS)]


def builtin_providers() -> list[dict[str, Any]]:
    """Register the bundled providers, then describe every provider.

    Importing a provider module registers it once; a registry cleared since
    then (tests) gets a fresh instance for any bundled scheme it lacks.
    """
    from muse.core import resolvers_file, resolvers_github, resolvers_hf

    for scheme, cls in (("file", resolvers_file.FileResolver),
                        ("github", resolvers_github.GitHubResolver),
                        ("hf", resolvers_hf.HFResolver)):
        if scheme not in _RESOLVERS:
            register_resolver(cls())
    return provider_descriptions()


def search(query: str, *, backend: str | None = None, **filters: Any) -> Iterable[SearchResult]:
    """Search one backend (or the only-registered backend) for candidates.

    `backend` is the resolver scheme (e.g. "hf"). When omitted and
    exactly one resolver is registered, that one is used. When omitted
    and multiple are registered, raises ResolverError asking the caller
    to pick.
    """
    if backend is None:
        if len(_RESOLVERS) == 0:
            raise ResolverError(
                "no resolvers registered; register a resolver before calling search()"
            )
        if len(_RESOLVERS) == 1:
            backend = next(iter(_RESOLVERS))
        else:
            raise ResolverError(
                f"multiple resolvers registered {sorted(_RESOLVERS)!r}; "
                f"pass backend= to disambiguate"
            )
    if backend not in _RESOLVERS:
        raise ResolverError(
            f"no resolver registered for backend {backend!r}; "
            f"registered: {sorted(_RESOLVERS)}"
        )
    return _RESOLVERS[backend].search(query, **filters)
