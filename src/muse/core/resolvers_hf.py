"""HuggingFace Hub resolver.

URI shapes:
  hf://org/repo                  # any repo; the modality comes from its metadata
  hf://org/repo-GGUF@<variant>   # GGUF (chat/completion); variant required

Each modality that supports `hf://` pulls ships its own hf.py plugin
(see docs/HF_PLUGINS.md). The resolver itself is a thin dispatcher: it
sniffs each plugin in (priority, modality) order on resolve, and filters
by modality on search. Sniffs read only repository metadata (Hub task
fields, tags, file names, config summaries), never the repo name. When no
plugin recognizes a repo, the pull fails and names `--modality` plus the
candidate modalities; an explicit modality skips the sniff.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import inspect
import logging
from pathlib import Path
import threading
import time
from typing import Iterable

from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError

from muse.core.discovery import discover_hf_plugins, modality_dirs
from muse.core.hf_receipt import ReceiptError, validate_patterns, validate_receipt_item
from muse.core.resolvers import (
    COMMIT_RE,
    Resolver,
    ResolvedModel,
    ResolverError,
    RevisionError,
    SearchResult,
    UnsupportedOptionError,
    hf_commit_revision,
    parse_uri,
    register_resolver,
)

logger = logging.getLogger(__name__)


def _accepts_kwarg(method, name: str) -> bool:
    """Whether ``method`` declares parameter ``name`` or a **kwargs catch-all.

    Lets optional kwargs like ``base_override`` reach only the plugins that
    opted in, while plain ``resolve(repo_id, variant, info)`` callables keep
    working.
    """
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name
        for param in sig.parameters.values()
    )


def _validated_hf_result(
    resolved: ResolvedModel,
    *,
    repo_id: str,
    revision: str,
) -> ResolvedModel:
    """Bind a plugin result to the exact Hub metadata commit and receipt."""
    if not isinstance(resolved, ResolvedModel):
        raise ResolverError("HF plugin returned an invalid resolved-model object")
    manifest = resolved.manifest
    if not isinstance(manifest, dict):
        raise ResolverError("HF plugin returned a non-object manifest")
    if manifest.get("hf_repo") != repo_id:
        raise ResolverError(
            f"HF plugin resolved an unexpected repository: expected {repo_id!r}, "
            f"got {manifest.get('hf_repo')!r}"
        )
    if manifest.get("revision") != revision:
        raise ResolverError(
            f"HF plugin did not preserve the resolved immutable commit for "
            f"{repo_id!r}: expected {revision}, got {manifest.get('revision')!r}"
        )

    raw_receipt: object = resolved.artifact_provenance or ({
        "repo_id": repo_id,
        "revision": revision,
        "subdir": ".",
    },)
    if isinstance(raw_receipt, (str, bytes)) or not isinstance(raw_receipt, Sequence):
        raise ResolverError("HF plugin artifact provenance must be a sequence")
    receipt: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    for index, raw in enumerate(raw_receipt):
        try:
            canonical = validate_receipt_item(
                raw,
                label=f"HF artifact provenance item {index}",
                default_subdir=".",
                reject_unknown=True,
            )
        except ReceiptError as exc:
            raise ResolverError(str(exc)) from exc
        item_repo = canonical["repo_id"]
        item_revision = canonical["revision"]
        subdir = canonical["subdir"]
        identity = (item_repo, item_revision, subdir)
        if identity in seen:
            raise ResolverError(f"duplicate HF artifact provenance item {index}")
        seen.add(identity)
        receipt.append(canonical)
    if not any(
        item["repo_id"] == repo_id and item["revision"] == revision
        for item in receipt
    ):
        raise ResolverError("HF artifact provenance omits the resolved primary repository")
    try:
        allow_patterns = validate_patterns(
            resolved.allow_patterns, label="HF plugin allow_patterns",
        )
    except ReceiptError as exc:
        raise ResolverError(str(exc)) from exc
    return replace(
        resolved,
        artifact_provenance=tuple(receipt),
        allow_patterns=allow_patterns,
    )

def _undecided_message(repo_id: str, info, plugins: list[dict]) -> str:
    """The "pass --modality" error for a repo no plugin recognized."""
    tags = list(getattr(info, "tags", None) or [])
    pipeline_tag = getattr(info, "pipeline_tag", None)
    files = [
        getattr(s, "rfilename", "") for s in (getattr(info, "siblings", None) or [])
    ]
    shown = files[:20] + (["..."] if len(files) > 20 else [])
    candidates = ", ".join(sorted({p["modality"] for p in plugins}))
    return (
        f"cannot determine the modality of {repo_id!r} from its Hub metadata "
        f"(pipeline_tag={pipeline_tag!r}, tags={tags}, files={shown}); muse "
        f"does not guess "
        f"from repository names. Pass --modality <tag> to pull it as one of: "
        f"{candidates}"
    )


def _plugin_pin(repo_id: str, plugins: list[dict]) -> str | None:
    """The reviewed commit a plugin pins ``repo_id`` to, if any.

    A plugin that supports a repo only at one commit exports
    ``pinned_revision(repo_id) -> str | None``. Without a ``--revision``
    the pull fetches that commit, so a moved main branch changes nothing.
    """
    pins = set()
    for plugin in plugins:
        pinned = plugin.get("pinned_revision")
        value = pinned(repo_id) if callable(pinned) else None
        if value is None:
            continue
        if not isinstance(value, str) or COMMIT_RE.fullmatch(value) is None:
            raise ResolverError(
                f"HF plugin {plugin.get('modality')!r} pins {repo_id!r} to a "
                f"value that is not a 40-character commit: {value!r}"
            )
        pins.add(value)
    if len(pins) > 1:
        raise ResolverError(
            f"HF plugins pin {repo_id!r} to different commits: {sorted(pins)}"
        )
    return next(iter(pins), None)


# Transient-failure retry for Hub metadata fetches. repo_info() can fail
# under rapid calls (rate-limit 429, 5xx, flaky socket) or return a
# partial/malformed response that makes huggingface_hub itself raise an
# arbitrary low-level error (observed: TypeError from formatting a None
# field). These are transient and worth a bounded retry; a missing/gated
# repo is NOT and surfaces immediately.
_REPO_INFO_MAX_ATTEMPTS = 3
_REPO_INFO_BACKOFF_BASE = 0.5  # seconds; exponential (0.5, 1.0, ...)


def _hf_plugins_state_key(dirs: tuple[Path, ...]) -> tuple:
    """Cache key over `modality_dirs()` and each discovered `*/hf.py` file."""
    files: list[tuple[str, int, int]] = []
    for directory in dirs:
        if not directory or not directory.is_dir():
            continue
        try:
            subdirs = sorted(directory.iterdir())
        except OSError:
            continue
        for sub in subdirs:
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            hf_py = sub / "hf.py"
            try:
                st = hf_py.stat()
            except OSError:
                continue
            files.append((str(hf_py), st.st_mtime_ns, st.st_size))
    return (dirs, tuple(files))


class HFResolver(Resolver):
    """Resolver for hf:// URIs.

    Plugin-based dispatch: each modality contributes a hf.py exporting an
    HF_PLUGIN dict (see docs/HF_PLUGINS.md). On resolve, plugins are
    evaluated by ascending priority tier; a unique match in the highest-
    specificity tier wins, while multiple matches at the same priority
    raise an ambiguous-modality error asking for `--modality`. On search,
    plugins are filtered by modality (or all consulted when no filter).
    """

    scheme = "hf"
    options = frozenset({"modality", "revision", "base_override"})

    def __init__(self, plugins: list[dict] | None = None) -> None:
        self._api = HfApi()
        self._explicit_plugins = plugins
        self._plugins_lock = threading.Lock()
        self._cached_plugins_key: tuple | None = None
        self._cached_plugins: list[dict] = []
        if plugins is None:
            self._active_plugins()

    def _active_plugins(self) -> list[dict]:
        """Current HF plugins, refreshed when `modality_dirs()` or `hf.py` changes."""
        if self._explicit_plugins is not None:
            return self._explicit_plugins
        dirs = tuple(modality_dirs())
        key = _hf_plugins_state_key(dirs)
        with self._plugins_lock:
            if self._cached_plugins_key != key:
                self._cached_plugins = discover_hf_plugins(list(dirs))
                self._cached_plugins_key = key
            return list(self._cached_plugins)

    @property
    def _plugins(self) -> list[dict]:
        return self._active_plugins()

    @staticmethod
    def _select_plugin(repo_id: str, info, candidates: list[dict]) -> dict:
        """Select the unique plugin in the highest-specificity matching tier.

        Plugins are grouped by ascending priority number. Within one priority
        tier, every plugin's sniff is evaluated so same-priority conflicts
        fail cleanly asking for `--modality` instead of silently picking the
        alphabetically first modality. Once a tier produces a unique match,
        lower-specificity fallback tiers (e.g. priority 200 catch-alls) are
        not consulted.
        """
        ordered = sorted(candidates, key=lambda p: p.get("priority", 100))
        idx = 0
        while idx < len(ordered):
            tier_priority = ordered[idx].get("priority", 100)
            tier: list[dict] = []
            while (
                idx < len(ordered)
                and ordered[idx].get("priority", 100) == tier_priority
            ):
                tier.append(ordered[idx])
                idx += 1
            matched = [plugin for plugin in tier if plugin["sniff"](info)]
            if len(matched) == 1:
                return matched[0]
            if len(matched) > 1:
                claimed = ", ".join(
                    sorted(str(plugin.get("modality", "?")) for plugin in matched)
                )
                raise ResolverError(
                    f"ambiguous modality for {repo_id!r}: multiple plugins matched "
                    f"at priority {tier_priority} ({claimed}); pass --modality <tag> "
                    f"to choose one"
                )
        raise ResolverError(_undecided_message(repo_id, info, candidates))

    def _repo_info(self, repo_id: str, *, revision: str | None = None):
        """Fetch Hub repo metadata, resilient to transient failures.

        repo_info() raises for two very different reasons:
          - deterministic + meaningful: the repo is missing or gated
            (RepositoryNotFoundError, which GatedRepoError subclasses).
            Surface immediately so the caller sees the real reason.
          - transient: rate-limit/429, 5xx, a flaky socket, or a malformed
            partial response that makes huggingface_hub raise an arbitrary
            low-level error internally (e.g. TypeError from formatting a
            None field). Retry a bounded number of times with backoff,
            then raise a clear, retryable ResolverError instead of leaking
            the raw exception to the user.
        """
        last_exc: Exception | None = None
        for attempt in range(1, _REPO_INFO_MAX_ATTEMPTS + 1):
            try:
                if revision is None:
                    return self._api.repo_info(repo_id)
                return self._api.repo_info(repo_id, revision=revision)
            except RevisionNotFoundError as exc:
                # Subclasses neither of the cases below; never retried.
                raise RevisionError(
                    f"{repo_id!r} has no revision {revision!r} on Hugging Face "
                    f"(expected a commit, tag or branch); nothing was downloaded"
                ) from exc
            except RepositoryNotFoundError:
                raise  # missing/gated: meaningful, deterministic, do not mask
            except Exception as exc:  # noqa: BLE001 - transient/unexpected
                last_exc = exc
                if attempt < _REPO_INFO_MAX_ATTEMPTS:
                    delay = _REPO_INFO_BACKOFF_BASE * (2 ** (attempt - 1))
                    logger.debug(
                        "repo_info(%s) attempt %d/%d failed (%s); retrying in %.1fs",
                        repo_id, attempt, _REPO_INFO_MAX_ATTEMPTS,
                        type(exc).__name__, delay,
                    )
                    time.sleep(delay)
        raise ResolverError(
            f"failed to fetch Hub metadata for {repo_id!r} after "
            f"{_REPO_INFO_MAX_ATTEMPTS} attempts; the Hub may be rate-limiting "
            f"or temporarily unavailable, retry shortly "
            f"({type(last_exc).__name__}: {last_exc})"
        ) from last_exc

    def resolve(
        self,
        uri: str,
        *,
        modality: str | None = None,
        base_override: str | None = None,
        revision: str | None = None,
    ) -> ResolvedModel:
        """Resolve ``uri`` through the first plugin whose sniff matches.

        A ``modality`` (a curated entry's, or the caller's ``--modality``)
        selects that modality's plugin directly, bypassing sniff. Without
        one, the repo's metadata must identify a plugin; otherwise this
        raises a ResolverError that asks for ``--modality`` and lists the
        candidates. ``base_override`` is forwarded to plugin resolve
        callables that accept it; any other plugin refuses it.

        ``revision`` may be a commit, tag or branch; the Hub resolves it to
        one commit, which the manifest records. A full commit must come back
        unchanged. A plugin's ``pinned_revision`` is fetched when no
        revision is given, and a revision that resolves elsewhere raises.
        """
        scheme, repo_id, variant = parse_uri(uri)
        if scheme != "hf":
            raise ResolverError(f"HFResolver cannot resolve scheme {scheme!r}")
        active_plugins = self._active_plugins()
        candidates = [
            plugin for plugin in active_plugins
            if modality is None or plugin["modality"] == modality
        ]
        if not candidates:
            supported = sorted({p["modality"] for p in active_plugins})
            raise ResolverError(
                f"no HF plugin for modality {modality!r}; "
                f"registered: {supported}"
            )

        pin = _plugin_pin(repo_id, candidates)
        info = self._repo_info(repo_id, revision=revision or pin)
        resolved_revision = hf_commit_revision(info)
        if resolved_revision is None:
            raise ResolverError(
                f"Hugging Face did not return an immutable 40-character "
                f"commit for {repo_id!r}"
            )
        if (
            revision is not None
            and COMMIT_RE.fullmatch(revision)
            and resolved_revision != revision
        ):
            raise ResolverError(
                f"Hugging Face resolved {repo_id!r} to an unexpected commit; "
                f"requested {revision}, got {resolved_revision!r}"
            )
        if pin is not None and resolved_revision != pin:
            asked = f"--revision {revision}" if revision is not None else "the pull"
            raise RevisionError(
                f"{asked} resolves {repo_id!r} to commit "
                f"{resolved_revision}, but muse supports this repo only at its "
                f"reviewed commit {pin}"
            )
        if modality is not None:
            plugin = candidates[0]
        else:
            plugin = self._select_plugin(repo_id, info, candidates)

        resolve_fn = plugin["resolve"]
        if base_override is None:
            resolved = resolve_fn(repo_id, variant, info)
        elif _accepts_kwarg(resolve_fn, "base_override"):
            resolved = resolve_fn(repo_id, variant, info, base_override=base_override)
        else:
            raise UnsupportedOptionError(
                f"--base applies only to LoRA adapters; {repo_id!r} resolves "
                f"as {plugin['modality']}, which takes no base model"
            )
        return _validated_hf_result(
            resolved,
            repo_id=repo_id,
            revision=resolved_revision,
        )

    def search(self, query: str, **filters) -> Iterable[SearchResult]:
        modality = filters.get("modality")
        sort = filters.get("sort", "downloads")
        limit = filters.get("limit", 20)

        active_plugins = self._active_plugins()
        if modality is not None:
            matched = [p for p in active_plugins if p["modality"] == modality]
            if not matched:
                supported = sorted(p["modality"] for p in active_plugins)
                raise ResolverError(
                    f"HFResolver.search does not support modality {modality!r}; "
                    f"supported: {supported}"
                )
        else:
            matched = active_plugins

        for plugin in matched:
            yield from plugin["search"](self._api, query, sort=sort, limit=limit)


# Register on import so `from muse.core import resolvers_hf` is enough.
register_resolver(HFResolver())
