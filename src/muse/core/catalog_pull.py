"""`muse pull`: install a model's venv and weights and register it.

`pull()` dispatches by identifier shape (curated alias, resolver URI, bare
id) under the model's pull lock, then builds the per-model venv inside a
rollback-safe transaction, downloads the weights under the storage lock and
commits the catalog entry before releasing it. Bundled-script and
resolver-synthesized models each have their own transaction path.
"""
from __future__ import annotations

import contextlib
import copy
import logging
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from muse.core.catalog_locks import (
    _model_pull_lock,
    _model_resource_lease,
    _storage_cache_lock,
)
from muse.core.catalog_models import (
    CatalogEntry,
    _reset_known_models_cache,
    _script_model_ids,
    is_weightless,
    known_models,
    script_source_sha256,
)
from muse.core.catalog_store import (
    _CATALOG_WRITE_LOCK,
    CatalogError,
    ModelIdConflictError,
    _catalog_dir,
    _ensure_owned_directory,
    _read_catalog,
    _validate_model_id_for_fs,
    _write_catalog,
)
from muse.core.curated import find_curated, find_curated_by_uri
from muse.core.discovery import WEIGHTLESS
from muse.core.hf_seed import drop_unused_seeds, seed_repo
from muse.core.packages import check_modality_target
from muse.core.packages import files_sha256 as package_files_sha256
from muse.core.pip_install import install_into_venv
from muse.core.python_sources import install_python_sources
from muse.core.remote_code import validate_snapshot_code
from muse.core.resolvers import COMMIT_RE, ResolverError, RevisionError, parse_uri
from muse.core.venv_dedupe import dedupe_after_install
from muse.core.venv import (
    _is_verbose,
    create_venv,
    ensure_venv,
    venv_python,
    venv_transaction,
)

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _hf_quiet_if_needed():
    """Suppress huggingface_hub tqdm progress bars when in quiet mode.

    The bars are useful when a 1GB+ download is in progress and the
    user is staring at the terminal, but during `muse pull <id>` they
    interleave with subsequent stages and add noise. Honor the
    `install_output_mode(verbose=...)` flag set by the CLI: quiet =
    bars off; verbose = bars stay on.

    The `HF_HUB_DISABLE_PROGRESS_BARS` env var is read by
    huggingface_hub at module import time, NOT per call, so setting
    it inside this context manager has no effect after huggingface_hub
    is already loaded. Use the runtime API
    `huggingface_hub.utils.disable_progress_bars()` /
    `enable_progress_bars()` instead; both are idempotent and cheap.
    Fall back to the env var only if the runtime API isn't available
    (very old huggingface_hub versions, very rare in practice).
    """
    if _is_verbose():
        yield
        return
    try:
        from huggingface_hub.utils import (
            disable_progress_bars,
            enable_progress_bars,
        )
        disable_progress_bars()
        try:
            yield
        finally:
            # Restore default. Note: this re-enables globally; if a
            # caller above us had already disabled bars for their own
            # reasons, they get re-enabled. Acceptable since the only
            # in-tree disabler is this context manager itself.
            enable_progress_bars()
    except ImportError:
        # Old huggingface_hub: fall back to the env var. It only
        # works if the import happens after we set it; not great,
        # but better than nothing.
        prev = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        try:
            yield
        finally:
            if prev is None:
                os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
            else:
                os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = prev


def check_system_packages(packages: list[str]) -> list[str]:
    """Return the subset of system packages not found on PATH."""
    return [p for p in packages if shutil.which(p) is None]


# Published distribution name on PyPI. The importable package, CLI, and
# repo are all `muse`, but the wheel is `museq`. A wheel/PyPI install
# installs muse-into-venv from this dist, not from an editable source tree.
_PYPI_DIST = "museq"


def _is_muse_pyproject(pyproject: Path) -> bool:
    """True when pyproject.toml declares the museq project (name = "museq").

    A cheap sniff so `_muse_repo_root` only claims a directory that is
    actually the muse source tree, never an unrelated parent project.
    """
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return False
    return f'name = "{_PYPI_DIST}"' in text or f"name = '{_PYPI_DIST}'" in text


def _muse_repo_root() -> Path | None:
    """Resolve the muse source tree that contains this catalog_pull.py, or None.

    Walks parents of this file for a pyproject.toml that actually declares
    the museq project. Returns None from a wheel/PyPI install (no such
    pyproject in any parent, e.g. under site-packages), so callers install
    the published `museq` distribution instead of editable-installing
    site-packages -- which `pip install -e` rejects ("neither setup.py nor
    pyproject.toml found"), previously making `muse pull` fail outright on a
    PyPI install.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        pyproject = parent / "pyproject.toml"
        if pyproject.exists() and _is_muse_pyproject(pyproject):
            return parent
    return None


def _muse_server_install_args() -> list[str]:
    """pip args to install muse[server] itself into a per-model venv.

    From a source checkout: ``-e <root>[server]`` (editable, tracks the
    working tree). From a wheel/PyPI install, pin the exact invoking release
    so the worker cannot silently run newer protocol/catalog code than its
    host. `muse models refresh` installs the same args.
    """
    root = _muse_repo_root()
    if root is not None:
        return ["-e", f"{root}[server]"]
    return [_installed_muse_requirement(["server"])]


def _installed_muse_requirement(extras: list[str]) -> str:
    """Return an exact requirement for the invoking installed Muse release."""
    try:
        installed_version = importlib_metadata.version(_PYPI_DIST)
    except importlib_metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"cannot create a compatible worker environment: installed "
            f"distribution metadata for {_PYPI_DIST!r} is unavailable"
        ) from exc
    if not installed_version or any(char.isspace() for char in installed_version):
        raise RuntimeError(
            f"cannot create a compatible worker environment: invalid installed "
            f"{_PYPI_DIST} version {installed_version!r}"
        )
    extras_spec = f"[{','.join(extras)}]" if extras else ""
    return f"{_PYPI_DIST}{extras_spec}=={installed_version}"


def _validate_lora_capabilities(manifest: dict) -> None:
    """Reject unservable LoRA manifests at pull time, post-overlay.

    A lora_adapter entry without a base_model can never load; a
    muse-id base that is not pulled would fail at first request with a
    from_pretrained error. Both fail here, BEFORE the expensive venv
    creation and download, with the fix in the message. Runs after the
    curated/--base capabilities overlay merge so a --base override can
    satisfy a tagless adapter repo.
    """
    caps = manifest.get("capabilities") or {}
    if not caps.get("lora_adapter"):
        return
    model_id = manifest.get("model_id", "<unknown>")
    base = caps.get("base_model")
    if not base:
        raise ResolverError(
            f"LoRA adapter {model_id!r} declares no base model and none was "
            f"given; re-run with: muse pull <identifier> --base "
            f"<muse-id-or-hf-repo>"
        )
    if "/" not in base:
        entry = _read_catalog().get(base)
        if not entry or not entry.get("local_dir"):
            raise ResolverError(
                f"LoRA base {base!r} is not pulled; run `muse pull {base}` "
                f"first, then retry"
            )


def _run_automatic_storage_maintenance() -> None:
    """Run best-effort low-space cleanup before any pull locks are acquired."""
    # The deferred import avoids the catalog <-> storage module cycle. The
    # automatic policy never includes unreferenced resources or shared caches.
    try:
        from muse.core.storage import automatic_prune_before_pull

        maintenance = automatic_prune_before_pull()
    except Exception as exc:  # noqa: BLE001 - never hide the pull's own result
        logger.warning("automatic storage maintenance skipped: %s", exc)
        return
    if maintenance is None:
        return
    reclaimed = maintenance.result.reclaimed_bytes
    if reclaimed:
        logger.info(
            "automatic storage maintenance reclaimed %.1f GiB",
            reclaimed / 1024**3,
        )
    if maintenance.result.failures:
        logger.warning(
            "automatic storage maintenance could not clean %d item(s); "
            "run `muse doctor storage` for details",
            len(maintenance.result.failures),
        )
    if maintenance.free_bytes_after < maintenance.threshold_bytes:
        logger.warning(
            "disk space remains below the configured pre-pull reserve "
            "(%.1f GiB free); run `muse doctor storage`",
            maintenance.free_bytes_after / 1024**3,
        )


class PullOptionError(ValueError):
    """A pull option the identifier cannot take (shown as a usage error)."""


def validate_pull_modality(modality: str) -> None:
    """Refuse a `--modality` that is not an installed modality tag."""
    from muse.core.discovery import modality_tags

    tags = modality_tags()
    if modality not in tags:
        raise PullOptionError(
            f"unknown modality {modality!r}; installed modalities: {', '.join(tags)}"
        )


def _persisted_modality(model_id: str, uri: str) -> str | None:
    """The modality an earlier resolver pull persisted for `model_id`, for
    a re-pull from `uri`; None when that provider takes no `--modality`
    (it declares the modality itself)."""
    from muse.core.resolvers import ResolverError, get_resolver

    try:
        if "modality" not in get_resolver(uri).options:
            return None
    except ResolverError:
        pass  # no provider for the scheme: the pull's resolve reports it
    entry = _read_catalog().get(model_id)
    manifest = entry.get("manifest") if isinstance(entry, dict) else None
    value = manifest.get("modality") if isinstance(manifest, dict) else None
    return value if isinstance(value, str) and value else None


def _explicit_modality(uri_curated, modality: str | None) -> str | None:
    """The modality a resolver pull uses: the caller's, else the curated one.

    A caller's modality that contradicts the curated entry for the same URI
    is refused rather than silently overriding the reviewed value.
    """
    if modality is None:
        return uri_curated.modality if uri_curated is not None else None
    if uri_curated is not None and uri_curated.modality not in (None, modality):
        raise PullOptionError(
            f"--modality {modality} contradicts the curated entry "
            f"{uri_curated.id!r} for this URI, which is {uri_curated.modality}"
        )
    return modality


def validate_pull_revision(identifier: str, revision: str) -> None:
    """Refuse a `--revision` this identifier cannot take, before any work.

    Checks the revision's shape and that the provider behind the identifier
    accepts revisions. Bundled scripts pin their own weights. Whether the
    revision exists is the provider's question, answered at resolve time.
    Needs the providers registered (see `resolvers.builtin_providers`).
    """
    from muse.core.resolvers import get_resolver, validate_revision

    validate_revision(revision)
    uri = identifier if "://" in identifier else None
    if uri is None:
        curated = find_curated(identifier)
        if curated is not None:
            uri = curated.uri
            if uri is None:
                raise PullOptionError(_bundled_revision_message(identifier))
        else:
            entry = _read_catalog().get(identifier)
            source = entry.get("source") if isinstance(entry, dict) else None
            if isinstance(source, str) and source:
                uri = source
            elif identifier in _script_model_ids():
                raise PullOptionError(_bundled_revision_message(identifier))
    if uri is not None:
        get_resolver(uri).check_options({"revision": revision})


def _bundled_revision_message(model_id: str) -> str:
    return (
        f"--revision does not apply to {model_id!r}: a bundled model script "
        f"pins its own weights revision. Use --revision with a resolver URI "
        f"(hf://...) or a model pulled from one"
    )


def _check_reviewed_pin(entry, revision: str | None) -> None:
    """Refuse a full-commit `--revision` that differs from a curated pin.

    A tag or branch is checked after the provider resolves it (see
    `_pull_via_resolver`), still before anything is downloaded.
    """
    pin = getattr(entry, "revision", None)
    if revision is None or pin is None or revision == pin:
        return
    if COMMIT_RE.fullmatch(revision):
        raise RevisionError(_pin_conflict_message(entry.id, revision, revision, pin))


def _pin_conflict_message(entry_id: str, requested: str, resolved: str, pin: str) -> str:
    target = requested if requested == resolved else f"{requested} (commit {resolved})"
    return (
        f"--revision {target} conflicts with the reviewed commit {pin} that "
        f"curated entry {entry_id!r} pins; drop --revision to pull the "
        f"reviewed commit"
    )


def pull(
    identifier: str,
    *,
    base_override: str | None = None,
    model_id: str | None = None,
    modality: str | None = None,
    revision: str | None = None,
    in_place: bool = False,
) -> str:
    """Pull a model and return the catalog id it was installed under.

    Dispatch by identifier shape, with curated alias resolution.

    Resolution order:
      1. Curated alias (e.g. "qwen3.5-4b-q4" from src/muse/curated.yaml):
         expands to the underlying URI or bundled id. The curated id is
         preserved as the catalog key, so the user sees the friendly id
         in `muse models list` rather than a synthesized resolver one.
      2. Resolver URI (contains "://", e.g. "hf://unsloth/Qwen3.5-9B-GGUF@q4_k_m"):
         routed to the matching resolver, which synthesizes a manifest.
      3. Bare model_id (e.g. "kokoro-82m"): looked up in `known_models()`
         and pulled via the bundled-script path.

    All paths create a per-model venv at `<MUSE_CATALOG_DIR>/venvs/<id>/`,
    install museq[server] (editable) + pip_extras, fetch weights, and
    record the venv's Python path so `muse serve` can spawn workers
    with the right interpreter.

    `base_override` applies to LoRA adapter pulls: resolver-URI,
    curated-by-URI/curated-alias, AND resolver-sourced bare-id re-pulls.
    It is threaded to `_pull_via_resolver` as its own `base_override`
    kwarg (a top-level catalog field, mirroring `device_override`), NOT
    merged into the capabilities overlay: see `_pull_via_resolver` for
    why that durability matters. It is warned-and-ignored only for true
    bundled-script pulls, which have no LoRA base to set.

    `model_id` (`muse pull --id`) installs a resolver URI under an explicit
    catalog id, e.g. a second publisher's repo whose synthesized id is
    already taken. It applies only to resolver URIs; the id must not name
    a bundled script or a different curated entry.

    `modality` (`muse pull --modality`) states the repo's modality, so the
    resolver skips metadata sniffing and uses that modality's plugin. It
    must be an installed modality tag and applies only to resolver URIs; a
    curated entry for the same URI must agree with it.

    `revision` (`muse pull --revision`) is a commit, tag or branch. The
    provider resolves it to one immutable commit, which is installed and
    recorded. It applies to resolver URIs and to models pulled from one; a
    curated or plugin pin that it contradicts is an error naming both.
    Without it, a bare-id re-pull of an uncurated resolver model stays at
    its installed commit; a curated id uses its pin, else the source's
    default branch; a URI uses the default branch (or a plugin pin).
    """
    if revision is not None:
        validate_pull_revision(identifier, revision)
    if modality is not None:
        validate_pull_modality(modality)
        if "://" not in identifier:
            raise PullOptionError(
                f"--modality only applies to resolver URIs (hf://..., file://...), "
                f"not {identifier!r}"
            )

    if in_place and not identifier.startswith("file://"):
        raise PullOptionError(
            f"--in-place only applies to local file:// URIs, not {identifier!r}"
        )

    if model_id is not None:
        return _pull_uri_as(
            identifier, model_id, base_override=base_override, modality=modality,
            revision=revision, in_place=in_place,
        )

    curated = find_curated(identifier)
    if curated is not None:
        _run_automatic_storage_maintenance()
        if curated.uri:
            # Resolver-pulled curated entry, stored under the friendly
            # curated id (e.g. qwen3.5-4b-q4), not the synthesized one.
            with _model_pull_lock(curated.id):
                return _pull_via_resolver(
                    curated.uri,
                    model_id_override=curated.id,
                    base_override=base_override,
                    allow_source_change=True,
                    **_curated_resolver_kwargs(curated, revision=revision),
                )
        # Bundled curated entry: id equals an existing bundled script's
        # model_id. Fall through to the bundled path with that id.
        with _model_pull_lock(curated.id):
            return _pull_bundled(curated.id)

    if "://" in identifier:
        # Inherit curated capabilities for this URI even when the user
        # didn't go through the curated id. Without this, copying a URI
        # out of `muse search` output and pasting it into `muse pull`
        # silently strips overlay fields like `safe_labels` (KoalaAI)
        # or `trust_remote_code` (Nomic/Jina) that are required
        # for the model to behave correctly. The curated id, if any,
        # is also preserved so the catalog key stays friendly.
        uri_curated = find_curated_by_uri(identifier)
        existing_source_id = next(
            (
                model_id
                for model_id, entry in _read_catalog().items()
                if isinstance(entry, dict) and entry.get("source") == identifier
            ),
            None,
        )
        # Before resolution we do not yet know the synthesized model id.
        # Two spelling variants can resolve to the same id, so serialize all
        # first-time, non-curated resolver pulls under one identity. Re-pulls
        # use their stable catalog id and retain per-model concurrency.
        lock_identity = (
            uri_curated.id if uri_curated is not None
            else existing_source_id or "__unresolved_resolver_pull__"
        )
        _run_automatic_storage_maintenance()
        with _model_pull_lock(lock_identity):
            if uri_curated is not None:
                return _pull_via_resolver(
                    identifier,
                    model_id_override=uri_curated.id,
                    base_override=base_override,
                    allow_source_change=True,
                    **_curated_resolver_kwargs(uri_curated, modality, revision),
                )
            if modality is None and existing_source_id is not None:
                # A re-pull keeps the modality the first pull settled on.
                modality = _persisted_modality(existing_source_id, identifier)
            return _pull_via_resolver(
                identifier, base_override=base_override, modality_override=modality,
                revision_override=revision, in_place=in_place,
            )

    # Bare id: a bundled script OR a resolver-pulled model (whose persisted
    # manifest also lists it in known_models()). A resolver model, detected
    # by its persisted `source` URI, re-pulls through the resolver under the
    # same id with any curated overlay: _pull_bundled would write an entry
    # without `manifest`/`source` that known_models() then drops.
    from muse.core.curated import load_curated

    _validate_model_id_for_fs(identifier)

    existing = _read_catalog().get(identifier, {}) or {}
    source_uri = existing.get("source")
    if source_uri:
        # Resolver-sourced: thread base_override through instead of
        # warn-and-ignore. The warning below is reserved for pulls with
        # no resolver source at all (true bundled scripts).
        uri_curated = find_curated_by_uri(source_uri)
        _run_automatic_storage_maintenance()
        with _model_pull_lock(identifier):
            if uri_curated is not None:
                # No allow_source_change: a bare-id re-pull keeps its source.
                return _pull_via_resolver(
                    source_uri,
                    model_id_override=identifier,
                    base_override=base_override,
                    **_curated_resolver_kwargs(uri_curated, revision=revision),
                )
            # Without --revision a re-pull reinstalls the installed commit.
            return _pull_via_resolver(
                source_uri,
                model_id_override=identifier,
                base_override=base_override,
                modality_override=_persisted_modality(identifier, source_uri),
                revision_override=revision or existing.get("revision"),
                code_revision_override=existing.get("code_revision"),
                in_place=(existing.get("storage_mode") == "external"),
            )

    if base_override:
        raise PullOptionError(
            f"--base only applies to resolver-pulled LoRA adapters, not the "
            f"bundled model {identifier!r}"
        )

    catalog_known = known_models()
    if identifier in catalog_known:
        _run_automatic_storage_maintenance()
        with _model_pull_lock(identifier):
            return _pull_bundled(identifier)

    curated_ids = [c.id for c in load_curated()]
    all_known = sorted(set(list(catalog_known) + curated_ids))
    from difflib import get_close_matches
    suggestions = get_close_matches(identifier, all_known, n=3, cutoff=0.5)
    msg = f"unknown model {identifier!r}"
    if suggestions:
        msg += f"; did you mean: {', '.join(suggestions)}?"
    else:
        msg += " (run `muse models list` to see all model ids)"
    raise KeyError(msg)


def _pull_uri_as(
    uri: str, model_id: str, *, base_override: str | None,
    modality: str | None = None,
    revision: str | None = None,
    in_place: bool = False,
) -> str:
    """`pull(uri, model_id=...)`: install a resolver URI under an explicit id."""
    if "://" not in uri:
        raise ValueError(
            f"--id only applies to resolver URIs (hf://..., file://..., github://...), not {uri!r}"
        )
    _validate_model_id_for_fs(model_id)
    curated_owner = find_curated(model_id)
    if curated_owner is not None and not (
        curated_owner.uri == uri
    ):
        raise ModelIdConflictError(
            f"model id {model_id!r} is a curated id for "
            f"{curated_owner.uri or 'a bundled model'}; choose another --id"
        )
    uri_curated = find_curated_by_uri(uri)
    _run_automatic_storage_maintenance()
    with _model_pull_lock(model_id):
        return _pull_via_resolver(
            uri,
            model_id_override=model_id,
            base_override=base_override,
            in_place=in_place,
            **_curated_resolver_kwargs(uri_curated, modality, revision),
        )


def _curated_resolver_kwargs(
    entry, modality: str | None = None, revision: str | None = None,
) -> dict[str, Any]:
    """Resolver-pull options a curated entry contributes, plus the caller's.

    The capabilities overlay carries runtime settings such as
    trust_remote_code or parallel_slots into the persisted manifest. Every
    curated entry pins a `revision`, and the pull resolves it unless the
    caller gave `--revision` (for example `--revision main` to follow the
    branch). For an entry that enables trust_remote_code the pin is the
    reviewed code, so the result must equal it either way.
    """
    if entry is None:
        out: dict[str, Any] = {}
        if modality is not None:
            out["modality_override"] = modality
        if revision is not None:
            out["revision_override"] = revision
        return out
    reviewed = bool((entry.capabilities or {}).get("trust_remote_code"))
    if reviewed:
        _check_reviewed_pin(entry, revision)
    return {
        "capabilities_overlay": dict(entry.capabilities or {}) or None,
        "modality_override": _explicit_modality(entry, modality),
        "revision_override": revision or entry.revision,
        "reviewed_revision": entry.revision if reviewed else None,
        "reviewed_by": entry.id,
        "code_revision_override": entry.code_revision,
    }


def _source_key(uri: str) -> tuple[str, str]:
    """Hub variants share an owner. Local ownership follows the full filesystem path."""
    if uri.startswith("file://"):
        from muse.core.resolvers_file import _parse_file_uri

        return "file", os.path.normcase(str(_parse_file_uri(uri)))
    scheme, ref, _variant = parse_uri(uri)
    return scheme.lower(), ref.lower()


def _same_source(a: str, b: str) -> bool:
    return _source_key(a) == _source_key(b)


def _check_resolver_target(
    model_id: str, uri: str, *, allow_source_change: bool,
) -> None:
    """Refuse a resolver pull that would replace another source's entry.

    Resolver plugins derive ids from repo basenames, so two publishers'
    same-named repos collide. A script id is never a valid target: the
    script shadows the persisted manifest but would load the new weights.
    A curated pull owns its id and may follow a changed curated URI.
    """
    if model_id in _script_model_ids():
        raise ModelIdConflictError(
            f"{uri} resolves to model id {model_id!r}, which is a bundled "
            f"model script; pull it with `muse pull {uri} --id <new-id>`"
        )
    curated = find_curated(model_id)
    if curated is not None and curated.uri != uri:
        raise ModelIdConflictError(
            f"model id {model_id!r} is reserved for curated source "
            f"{curated.uri or 'bundled script'}; choose another --id"
        )
    if allow_source_change:
        return
    existing = _read_catalog().get(model_id)
    if not isinstance(existing, dict):
        return
    existing_source = existing.get("source")
    if isinstance(existing_source, str) and existing_source:
        try:
            _source_key(existing_source)
        except (ValueError, ResolverError) as exc:
            raise CatalogError(
                f"catalog entry {model_id!r} has an invalid source "
                f"{existing_source!r}; remove and re-pull it: "
                f"`muse models remove {model_id}` then `muse pull {uri}`"
            ) from exc
        if _same_source(existing_source, uri):
            return
        owner = existing_source
    elif "manifest" in existing:
        raise CatalogError(
            f"catalog entry {model_id!r} uses an unsupported legacy format "
            f"(missing 'source'); remove and re-pull it: "
            f"`muse models remove {model_id}` then `muse pull {uri}`"
        )
    else:
        # Bundled-shaped entry whose script is gone: nothing to protect.
        return
    raise ModelIdConflictError(
        f"model id {model_id!r} is already installed from {owner}; "
        f"refusing to replace it with {uri}. Install it under another id "
        f"with `muse pull {uri} --id <new-id>`, or `muse models remove "
        f"{model_id}` first"
    )


def _pull_bundled(model_id: str) -> str:
    """Pull one bundled model while excluding live resource users."""
    with _model_resource_lease(model_id):
        _pull_bundled_with_lease(model_id)
    return model_id


def _pull_bundled_with_lease(model_id: str) -> None:
    """Pull a bundled (script-discovered) model by bare id.

    Callers (only `pull()`) verify the id is in `known_models()` first
    and produce a user-friendly error for unknown ids; this defensive
    check guards against internal mistakes.
    """
    _validate_model_id_for_fs(model_id)
    catalog_known = known_models()
    if model_id not in catalog_known:
        raise KeyError(
            f"unknown model {model_id!r} (internal dispatch bug in "
            f"_pull_bundled; use pull() to get a better error)"
        )
    entry = catalog_known[model_id]

    venvs_root = _catalog_dir() / "venvs"
    _ensure_owned_directory(venvs_root, private=True)
    venv_path = venvs_root / model_id

    with venv_transaction(venv_path) as tx:
        _pull_bundled_transaction(model_id, entry, tx.path)
        tx.commit()
    dedupe_after_install(venv_path)


@dataclass(frozen=True)
class _BundledDownloadSpec:
    """Validated immutable inputs and receipt for one script-based model."""

    revision: str | None
    allow_patterns: tuple[str, ...] | None
    artifacts: tuple[Any, ...] | None
    artifact_provenance: tuple[dict[str, Any], ...] | None
    # True for a `weights: "none"` script: nothing to download, and the
    # receipt is one `code` item over the script source.
    weightless: bool = False


# Download metadata a weightless script must not declare: its pull performs
# no download, so any of these would be silently ignored.
_WEIGHTLESS_FORBIDDEN_KEYS = ("revision", "allow_patterns", "hf_artifacts")


def _code_provenance_item(model_id: str) -> dict[str, Any]:
    """Build the receipt for a weightless script: its source digest."""
    from muse import __version__

    try:
        source_sha256 = script_source_sha256(model_id)
    except (KeyError, OSError) as exc:
        raise CatalogError(
            f"cannot hash the model script for weightless model {model_id!r}: {exc}"
        ) from exc
    return {
        "kind": "code",
        "model_id": model_id,
        "muse_version": __version__,
        "source_sha256": source_sha256,
    }


def _weightless_download_spec(
    model_id: str,
    entry: CatalogEntry,
) -> _BundledDownloadSpec:
    """Validate a weightless script and build its code receipt."""
    declared = [key for key in _WEIGHTLESS_FORBIDDEN_KEYS if key in entry.extra]
    if entry.hf_repo:
        declared.insert(0, "hf_repo")
    if declared:
        raise CatalogError(
            f"model {model_id!r} declares weights: none but also "
            f"{', '.join(declared)}; a weightless script downloads nothing"
        )
    # With no weights on disk the supervisor's sizing ladder has nothing to
    # fall back on, so the declared annotation is the model's size.
    memory_gb = entry.extra.get("memory_gb")
    if (
        isinstance(memory_gb, bool)
        or not isinstance(memory_gb, (int, float))
        or not memory_gb > 0
    ):
        raise CatalogError(
            f"weightless model {model_id!r} must declare a positive "
            "capabilities.memory_gb (it has no weights to size from)"
        )
    return _BundledDownloadSpec(
        revision=None,
        allow_patterns=None,
        artifacts=None,
        artifact_provenance=(_code_provenance_item(model_id),),
        weightless=True,
    )


def _artifact_provenance_item(
    *,
    repo_id: str,
    revision: str,
    subdir: str,
    allow_patterns: tuple[str, ...] | None,
    required_patterns: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Build one JSON-safe canonical artifact receipt item."""
    item = {
        "repo_id": repo_id,
        "revision": revision,
        "subdir": subdir,
        "allow_patterns": (
            list(allow_patterns) if allow_patterns is not None else None
        ),
    }
    if required_patterns is not None:
        item["required_patterns"] = list(required_patterns)
    return item


def _bundled_download_spec(
    model_id: str,
    entry: CatalogEntry,
) -> _BundledDownloadSpec:
    """Validate script download metadata before any environment mutation.

    Packaged manifests must be immutable. User drop-in scripts retain the
    historical option of an unpinned snapshot, but receive the same receipt
    protection whenever they opt into a concrete revision. A weightless
    script (`weights: "none"`) gets no revision and a `code` receipt.
    """
    if is_weightless(entry):
        return _weightless_download_spec(model_id, entry)
    raw_revision = entry.extra.get("revision")
    if raw_revision is None:
        if entry.bundled:
            raise CatalogError(
                f"bundled model {model_id!r} must declare an immutable "
                "40-character revision"
            )
        revision = None
    elif (
        not isinstance(raw_revision, str)
        or COMMIT_RE.fullmatch(raw_revision) is None
    ):
        raise CatalogError(
            f"bundled model {model_id!r} has an invalid immutable revision"
        )
    else:
        revision = raw_revision

    from muse.core.hf_receipt import ReceiptError, validate_patterns

    try:
        allow_patterns = validate_patterns(
            entry.extra.get("allow_patterns"), label="allow_patterns",
        )
    except ReceiptError as exc:
        raise CatalogError(
            f"bundled model {model_id!r} has invalid allow_patterns"
        ) from exc

    if "hf_artifacts" not in entry.extra:
        provenance = None
        if revision is not None:
            provenance = (
                _artifact_provenance_item(
                    repo_id=entry.hf_repo,
                    revision=revision,
                    subdir="",
                    allow_patterns=allow_patterns,
                ),
            )
        return _BundledDownloadSpec(
            revision=revision,
            allow_patterns=allow_patterns,
            artifacts=None,
            artifact_provenance=provenance,
        )

    from muse.core.artifacts import ArtifactBundleError, normalize_hf_artifacts

    try:
        artifacts = normalize_hf_artifacts(entry.extra.get("hf_artifacts"))
    except ArtifactBundleError as exc:
        raise CatalogError(
            f"invalid hf_artifacts for bundled model {model_id!r}: {exc}"
        ) from exc
    primary = artifacts[0]
    if primary.repo_id != entry.hf_repo:
        raise CatalogError(
            f"bundled model {model_id!r} primary artifact repo "
            f"{primary.repo_id!r} does not match hf_repo {entry.hf_repo!r}"
        )
    if revision is not None and revision != primary.revision:
        raise CatalogError(
            f"bundled model {model_id!r} revision does not match its "
            "primary artifact revision"
        )
    revision = primary.revision
    provenance = tuple(
        _artifact_provenance_item(
            repo_id=artifact.repo_id,
            revision=artifact.revision,
            subdir=artifact.subdir,
            allow_patterns=artifact.allow_patterns,
            required_patterns=artifact.required_patterns,
        )
        for artifact in artifacts
    )
    return _BundledDownloadSpec(
        revision=revision,
        allow_patterns=allow_patterns,
        artifacts=artifacts,
        artifact_provenance=provenance,
    )


_OPERATOR_STATE_FIELDS = (
    "enabled",
    "pinned",
    "device_override",
    "gpu_layers_override",
)


def _preserve_operator_state(
    replacement: dict[str, Any],
    current: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge live operator controls into freshly pulled model metadata.

    Pull work deliberately runs outside the catalog lock.  Re-read and merge
    these fields only at the final locked commit so an admin edit made while a
    download is running cannot be replaced by the pull's stale defaults.
    """
    if current is None:
        return replacement
    for field in _OPERATOR_STATE_FIELDS:
        if field in current:
            replacement[field] = copy.deepcopy(current[field])
    return replacement


def _pull_bundled_transaction(
    model_id: str,
    entry: CatalogEntry,
    venv_path: Path,
) -> None:
    """Build and register one bundled model inside a venv transaction."""

    download_spec = _bundled_download_spec(model_id, entry)

    ensure_venv(venv_path, creator=create_venv)

    install_into_venv(venv_path, _muse_server_install_args())

    if entry.pip_extras:
        install_into_venv(venv_path, list(entry.pip_extras))

    if entry.system_packages:
        missing = check_system_packages(list(entry.system_packages))
        if missing:
            logger.warning(
                "model %s needs system packages not found on PATH: %s "
                "(install via apt/brew before running)",
                model_id, missing,
            )

    # Synchronize even when empty: removing a reviewed source declaration must
    # revoke its old .pth activation from a cloned/reused environment.
    install_python_sources(venv_path, entry.python_sources)

    if download_spec.weightless:
        _register_weightless(model_id, venv_path, download_spec)
        return

    # Bundled MANIFESTs may declare `capabilities.allow_patterns` to
    # restrict the snapshot_download manifest (mirrors what the resolver
    # plugins do for fp16-shaped or BIN-only repos). This avoids hauling
    # down fp32 siblings, .bin/.h5 dupes, and standalone single-file
    # checkpoints when the diffusers/transformers runtime only needs the
    # subfolder weights.
    allow_patterns = download_spec.allow_patterns
    revision = download_spec.revision
    weights_cache = _catalog_dir() / "weights"
    _ensure_owned_directory(weights_cache, private=True)
    with _storage_cache_lock():
        if download_spec.artifacts is not None:
            from muse.core.artifacts import download_hf_artifact_bundle

            with _hf_quiet_if_needed():
                local_dir = download_hf_artifact_bundle(
                    weights_cache,
                    bundle_name=model_id,
                    artifacts=download_spec.artifacts,
                    snapshot_download_fn=snapshot_download,
                )
        else:
            download_kwargs: dict[str, Any] = {
                "repo_id": entry.hf_repo,
                "cache_dir": str(weights_cache),
            }
            if allow_patterns:
                download_kwargs["allow_patterns"] = list(allow_patterns)
            if revision:
                download_kwargs["revision"] = revision
            seeded = seed_repo(
                weights_cache, entry.hf_repo,
                allow_patterns=allow_patterns, revision=revision,
            )
            try:
                with _hf_quiet_if_needed():
                    local_dir = snapshot_download(**download_kwargs)
            finally:
                drop_unused_seeds(seeded)
        validate_snapshot_code(Path(local_dir), entry.extra)
        # Keep the storage lock through the catalog commit. Otherwise a
        # concurrent cleaner can observe a fully-downloaded repository before
        # its catalog reference exists and misclassify it as unreferenced.
        with _CATALOG_WRITE_LOCK:
            catalog = _read_catalog()
            replacement = {
                "pulled_at": datetime.now(timezone.utc).isoformat(),
                "hf_repo": entry.hf_repo,
                "local_dir": str(local_dir),
                "venv_path": str(venv_path),
                "python_path": str(venv_python(venv_path)),
                "enabled": True,
            }
            if revision:
                replacement["revision"] = revision
            if download_spec.artifact_provenance is not None:
                replacement["artifact_provenance"] = copy.deepcopy(
                    list(download_spec.artifact_provenance)
                )
            catalog[model_id] = _preserve_operator_state(
                replacement,
                catalog.get(model_id),
            )
            _write_catalog(catalog)
        from muse.core.weights_dedupe import dedupe_weights_after_pull
        dedupe_weights_after_pull(Path(local_dir))
    _reset_known_models_cache()


def _ensure_weightless_local_dir(model_id: str) -> Path:
    """Create the empty owned directory a weightless model records as
    `local_dir`, `<catalog>/local/<id>`.

    The directory exists so every "model files are present" check stays
    meaningful without a weightless special case.
    """
    local_root = _catalog_dir() / "local"
    _ensure_owned_directory(local_root, private=True)
    local_dir = local_root / model_id
    _ensure_owned_directory(local_dir, private=True)
    return local_dir


def _register_weightless(
    model_id: str,
    venv_path: Path,
    download_spec: _BundledDownloadSpec,
) -> None:
    """Create the empty owned `local_dir` and commit the catalog row.

    There is no download, so no storage-cache lock: nothing under
    `weights/` is created that a concurrent cleaner could misclassify.
    """
    local_dir = _ensure_weightless_local_dir(model_id)
    with _CATALOG_WRITE_LOCK:
        catalog = _read_catalog()
        replacement = {
            "pulled_at": datetime.now(timezone.utc).isoformat(),
            "weights": "none",
            "local_dir": str(local_dir),
            "venv_path": str(venv_path),
            "python_path": str(venv_python(venv_path)),
            "enabled": True,
            "artifact_provenance": copy.deepcopy(
                list(download_spec.artifact_provenance or ())
            ),
        }
        catalog[model_id] = _preserve_operator_state(
            replacement,
            catalog.get(model_id),
        )
        _write_catalog(catalog)
    _reset_known_models_cache()


def _pull_via_resolver(
    uri: str,
    *,
    model_id_override: str | None = None,
    capabilities_overlay: dict | None = None,
    modality_override: str | None = None,
    base_override: str | None = None,
    revision_override: str | None = None,
    reviewed_revision: str | None = None,
    reviewed_by: str | None = None,
    code_revision_override: str | None = None,
    allow_source_change: bool = False,
    in_place: bool = False,
    _resolved: object | None = None,
) -> str:
    """Pull a model via a resolver URI (e.g. hf://unsloth/Qwen3.5-9B-GGUF@q4_k_m).

    Resolves the URI, builds the per-model venv, downloads the weights and
    persists the synthesized manifest plus `source: <uri>` in catalog.json.

    - `model_id_override`: catalog id to use instead of the synthesized one
      (a curated alias's friendly id, or `muse pull --id`).
    - `modality_override`: a curated `modality:` or the caller's
      `--modality`; it bypasses sniff dispatch.
    - `capabilities_overlay`: curated capabilities, shallow-merged over the
      synthesized ones (overlay wins) and passed to the runtime.
    - `revision_override`: the commit, tag or branch to resolve (the
      caller's `--revision`, a curated pin, or the installed commit).
      `reviewed_revision` is a curated pin (from entry `reviewed_by`) the
      resolved commit must equal. `code_revision_override` pins a repo
      referenced by Transformers `auto_map`, persisted as the
      `code_revision` capability.
    - `allow_source_change`: curated pulls own their id, so a changed
      curated URI replaces the old source; other pulls refuse that (see
      `_check_resolver_target`).
    - `base_override`: the operator's `--base` LoRA pin. Like
      `device_override` it is a top-level catalog field, applied after
      curated capabilities by `known_models()` and `get_manifest()`, so the
      operator beats both the tag-declared and curated base. It is also
      passed to the resolver (turbo bases re-derive steps/guidance) and
      written into `capabilities.base_model`. A re-pull without `--base`
      keeps the prior entry's pin.
    """
    from muse.core.resolvers import resolve

    # A set `modality_override` makes the resolver bypass sniff dispatch,
    # so curated yaml's modality declaration beats the priority pick.
    resolved = _resolved
    if resolved is None:
        resolved = resolve(
            uri,
            modality=modality_override,
            base_override=base_override,
            revision=revision_override,
        )
        resolved_commit = resolved.manifest.get("revision")
        if reviewed_revision is not None and resolved_commit != reviewed_revision:
            raise RevisionError(_pin_conflict_message(
                reviewed_by or "?", str(revision_override), str(resolved_commit),
                reviewed_revision,
            ))
    manifest = dict(resolved.manifest)
    # Resolver may put backend_path in the manifest itself, or only on
    # the ResolvedModel. Persist it consistently so load_backend can
    # find it without consulting the resolver again.
    manifest.setdefault("backend_path", resolved.backend_path)

    if capabilities_overlay:
        merged_caps = dict(manifest.get("capabilities") or {})
        merged_caps.update(capabilities_overlay)
        manifest["capabilities"] = merged_caps

    if code_revision_override is not None:
        merged_caps = dict(manifest.get("capabilities") or {})
        merged_caps["code_revision"] = code_revision_override
        manifest["capabilities"] = merged_caps

    if model_id_override:
        manifest["model_id"] = model_id_override
    model_id = manifest["model_id"]
    _validate_model_id_for_fs(model_id)

    if _resolved is None:
        # Fail fast before taking the lease; re-checked under it below.
        _check_resolver_target(
            model_id, uri, allow_source_change=allow_source_change,
        )
        check_modality_target(model_id, manifest)
        # Resolver URIs do not reveal their synthesized model id until after
        # resolution. Re-enter with that immutable result so the complete
        # venv/download/catalog mutation runs under the model's lifetime
        # resource lease without resolving or downloading twice.
        with _model_resource_lease(model_id):
            return _pull_via_resolver(
                uri,
                model_id_override=model_id_override,
                capabilities_overlay=capabilities_overlay,
                modality_override=modality_override,
                base_override=base_override,
                revision_override=revision_override,
                reviewed_revision=reviewed_revision,
                reviewed_by=reviewed_by,
                code_revision_override=code_revision_override,
                allow_source_change=allow_source_change,
                in_place=in_place,
                _resolved=resolved,
            )

    _check_resolver_target(model_id, uri, allow_source_change=allow_source_change)
    check_modality_target(model_id, manifest)

    # Preserve a prior operator --base pin across a re-pull that omits
    # --base, so re-pulling never silently reverts operator intent.
    effective_base_override = base_override
    if not effective_base_override:
        prior_entry = _read_catalog().get(model_id, {}) or {}
        effective_base_override = prior_entry.get("base_override")

    if effective_base_override:
        merged_caps = dict(manifest.get("capabilities") or {})
        merged_caps["base_model"] = effective_base_override
        manifest["capabilities"] = merged_caps

    capabilities = manifest.get("capabilities") or {}
    if capabilities.get("trust_remote_code"):
        resolved_revision = manifest.get("revision")
        if not isinstance(resolved_revision, str) or not (
            COMMIT_RE.fullmatch(resolved_revision)
        ):
            raise ResolverError(
                f"refusing to enable trust_remote_code for {model_id!r} "
                "without an immutable Hugging Face commit"
            )
        if reviewed_revision is not None and resolved_revision != reviewed_revision:
            raise ResolverError(
                f"resolver did not honor reviewed revision {reviewed_revision} "
                f"for {model_id!r}; got {resolved_revision!r}"
            )
        code_revision = capabilities.get("code_revision")
        if code_revision is not None and (
            not isinstance(code_revision, str)
            or not COMMIT_RE.fullmatch(code_revision)
        ):
            raise ResolverError(
                f"refusing to enable external remote code for {model_id!r} "
                "without an immutable code commit"
            )
        approved = capabilities_overlay or {}
        if (
            reviewed_revision is None
            or approved.get("trust_remote_code") is not True
            or parse_uri(uri)[1] != manifest.get("hf_repo")
            or capabilities.get("code_repo") != approved.get("code_repo")
            or code_revision != code_revision_override
        ):
            raise ResolverError(
                f"publisher Python for {model_id!r} requires a reviewed source "
                "and commit with explicit trust_remote_code approval"
            )

    _validate_lora_capabilities(manifest)
    if capabilities.get("lora_adapter"):
        from muse.core.hf_repo import pin_lora_base

        manifest["base_snapshot"] = asdict(pin_lora_base(capabilities["base_model"], _read_catalog()))

    for notice in getattr(resolved, "notices", ()):
        logger.warning("%s: %s", model_id, notice)

    venvs_root = _catalog_dir() / "venvs"
    _ensure_owned_directory(venvs_root, private=True)
    venv_path = venvs_root / model_id

    with venv_transaction(venv_path) as tx:
        _pull_resolved_transaction(
            uri=uri,
            model_id=model_id,
            manifest=manifest,
            effective_base_override=effective_base_override,
            resolved=resolved,
            venv_path=tx.path,
            in_place=in_place,
        )
        tx.commit()
    dedupe_after_install(venv_path)
    return model_id


def _pull_resolved_transaction(
    *,
    uri: str,
    model_id: str,
    manifest: dict[str, Any],
    effective_base_override: str | None,
    resolved: Any,
    venv_path: Path,
    in_place: bool = False,
) -> None:
    """Build and register one resolved model inside a venv transaction."""

    ensure_venv(venv_path, creator=create_venv)

    install_into_venv(venv_path, _muse_server_install_args())

    pip_extras = manifest.get("pip_extras") or ()
    if pip_extras:
        install_into_venv(venv_path, list(pip_extras))

    system_packages = manifest.get("system_packages") or ()
    if system_packages:
        missing = check_system_packages(list(system_packages))
        if missing:
            logger.warning(
                "model %s needs system packages not found on PATH: %s "
                "(install via apt/brew before running)",
                model_id, missing,
            )

    python_sources = manifest.get("python_sources") or ()
    # Synchronize even when empty so a re-pull revokes removed source hooks.
    install_python_sources(venv_path, python_sources)

    raw_receipt = getattr(resolved, "artifact_provenance", ())
    if isinstance(raw_receipt, (str, bytes)) or not isinstance(raw_receipt, Sequence):
        raise ResolverError("resolver artifact provenance must be a sequence")
    artifact_provenance: list[dict[str, Any]] = []
    for index, raw_item in enumerate(raw_receipt):
        if not isinstance(raw_item, Mapping):
            raise ResolverError(
                f"resolver artifact provenance item {index} is not an object"
            )
        artifact_provenance.append(copy.deepcopy(dict(raw_item)))
    package = manifest.get("package")
    if package is not None:
        # The receipt of a code package is its checkout's file hash.
        digest = package_files_sha256(venv_path, package)
        package["files_sha256"] = digest
        for item in artifact_provenance:
            if item.get("kind") == "git":
                item["files_sha256"] = digest
    if artifact_provenance:
        manifest["artifact_provenance"] = copy.deepcopy(artifact_provenance)
    weightless = manifest.get("weights") == WEIGHTLESS

    weights_cache = _catalog_dir() / "weights"
    _ensure_owned_directory(weights_cache, private=True)
    hf_repo = manifest.get("hf_repo") or ""
    use_hf_seed = bool(hf_repo) and uri.startswith("hf://")
    # Seed only the files the download will fetch: a GGUF repo can hold
    # many quants, and hashing and linking all of them would be wasted work.
    seed_patterns = None
    if use_hf_seed:
        seed_patterns = getattr(resolved, "allow_patterns", None)
        if seed_patterns is None:
            seed_patterns = next(
                (
                    item.get("allow_patterns") for item in artifact_provenance
                    if item.get("repo_id") == hf_repo
                ),
                None,
            )
    with _storage_cache_lock():
        seeded = (
            seed_repo(
                weights_cache, hf_repo,
                allow_patterns=seed_patterns, revision=manifest.get("revision"),
            )
            if use_hf_seed
            else ()
        )
        try:
            if weightless:
                local_dir = _ensure_weightless_local_dir(model_id)
            elif in_place:
                file_items = [
                    item for item in artifact_provenance
                    if item.get("kind") == "file" and isinstance(item.get("path"), str)
                ]
                if not file_items:
                    raise ResolverError(
                        f"--in-place requires local file receipts; got none for {uri!r}"
                    )
                source_dir = getattr(resolved, "source_dir", None)
                local_dir = (
                    Path(source_dir)
                    if source_dir is not None
                    else Path(file_items[0]["path"]).parent
                )
            else:
                with _hf_quiet_if_needed():
                    local_dir = resolved.download(weights_cache)
        finally:
            if seeded:
                drop_unused_seeds(seeded)
        validate_snapshot_code(Path(local_dir), manifest.get("capabilities") or {})
        weight_provenance = getattr(resolved, "weight_provenance", None)
        # Commit the reference before releasing the storage lock; see the
        # bundled path above for the cleaner race this prevents.
        with _CATALOG_WRITE_LOCK:
            catalog = _read_catalog()
            entry = {
                "pulled_at": datetime.now(timezone.utc).isoformat(),
                "local_dir": str(local_dir),
                "venv_path": str(venv_path),
                "python_path": str(venv_python(venv_path)),
                "enabled": True,
                "source": uri,
                "manifest": manifest,
            }
            if in_place:
                entry["storage_mode"] = "external"
            if isinstance(weight_provenance, Mapping) and weight_provenance:
                entry["weight_provenance"] = copy.deepcopy(dict(weight_provenance))
            if weightless:
                entry["weights"] = WEIGHTLESS
            if hf_repo:
                entry["hf_repo"] = hf_repo
            resolved_revision = manifest.get("revision")
            if resolved_revision:
                entry["revision"] = resolved_revision
            if artifact_provenance:
                entry["artifact_provenance"] = copy.deepcopy(artifact_provenance)
            code_revision = (manifest.get("capabilities") or {}).get("code_revision")
            if code_revision:
                entry["code_revision"] = code_revision
            if effective_base_override:
                entry["base_override"] = effective_base_override
            catalog[model_id] = _preserve_operator_state(
                entry,
                catalog.get(model_id),
            )
            _write_catalog(catalog)
        if not in_place:
            from muse.core.weights_dedupe import dedupe_weights_after_pull
            dedupe_weights_after_pull(Path(local_dir))
        if artifact_provenance:
            from muse.core.weight_inventory import record_verified_hashes
            record_verified_hashes(artifact_provenance, local_dir=Path(local_dir))
    _reset_known_models_cache()
