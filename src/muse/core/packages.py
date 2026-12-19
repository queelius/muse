"""Installed `github://` packages: checkouts, file hashes and modality roots.

A package pull records a `package` block in the persisted manifest:

    {"repo": "owner/repo", "commit": <40 hex>, "id": <package id>,
     "model_path": "pixel_tools", "modality_path": "image_pixelart" | None,
     "modality": "image/pixelart" | None, "files_sha256": <64 hex>}

Its code is checked out by `muse.core.python_sources` into the model's own
venv, one sparse checkout per declared directory:

    <venv>/muse-sources/pkg-<id>-model/<commit>/<model_path>
    <venv>/muse-sources/pkg-<id>-modality/<commit>/<modality_path>

A `--no-cone` sparse checkout holds only the declared directory and the
empty parent directories leading to it (no root-level files such as
`sitecustomize.py`), so the parent of `modality_path` contains exactly one
package directory. That parent is a modality scan root, like
`$MUSE_MODALITIES_DIR`, and the parent of `model_path` is put on the venv's
import path by a `.pth` file, so `entry` imports as `module:Class`.

`files_sha256` covers every file under the declared directories (Python
bytecode caches excluded) and rejects any stray entry outside those
directories inside the checkout. It is checked before a model loads and
before a modality root is offered to discovery; a mismatch says to pull again.
"""
from __future__ import annotations

import hashlib
import logging
import os
import stat
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from muse.core.python_sources import github_repo_url

logger = logging.getLogger(__name__)

SCHEME = "github"


def is_package_entry(entry: Mapping[str, Any]) -> bool:
    """True for a catalog row pulled from a `github://` package."""
    return str(entry.get("source", "")).startswith(f"{SCHEME}://")


def _parent(path: str) -> str:
    parent = str(PurePosixPath(path).parent)
    return parent if parent != "" else "."


def source_name(package_id: str, role: str) -> str:
    return f"pkg-{package_id}-{role}"


def python_sources(package: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The reviewed-source declarations that check a package out."""
    owner, repo = str(package["repo"]).split("/", 1)
    url = github_repo_url(owner, repo)
    out = []
    for role in ("model", "modality"):
        path = package.get(f"{role}_path")
        if not path:
            continue
        # Built from the pulled header at the commit the operator chose, so
        # it is runtime data like an hf:// pin, not one of muse's own
        # in-source source pins (tests/core/test_vcs_dependency_pins.py).
        out.append(dict(
            type="git",
            name=source_name(package["id"], role),
            url=url,
            revision=package["commit"],
            sparse_paths=[path],
            required_paths=[f"{path}/__init__.py"],
            pth_path=_parent(path),
        ))
    return out


def _checkout(venv_path: Path, package: Mapping[str, Any], role: str) -> Path:
    return (
        Path(venv_path) / "muse-sources" / source_name(package["id"], role)
        / str(package["commit"])
    )


def _declared_dirs(venv_path: Path, package: Mapping[str, Any]) -> list[tuple[str, Path, Path, str]]:
    out = []
    for role in ("model", "modality"):
        path = package.get(f"{role}_path")
        if path:
            checkout = _checkout(venv_path, package, role)
            out.append((
                f"{role}:{path}",
                checkout,
                checkout.joinpath(*PurePosixPath(path).parts),
                str(path),
            ))
    return out


def _check_no_stray_checkout_entries(checkout: Path, declared_path: str) -> None:
    """Reject any file or sibling directory outside `declared_path` in `checkout`."""
    parts = PurePosixPath(declared_path).parts
    current = checkout
    for depth, expected in enumerate(parts):
        info = current.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise OSError(f"package checkout ancestor is not a directory: {current}")
        allowed = {expected, ".git"} if depth == 0 else {expected}
        for entry in sorted(os.listdir(current)):
            if entry not in allowed:
                rel = (current / entry).relative_to(checkout).as_posix()
                raise OSError(
                    f"unexpected entry outside declared package directory: {rel}"
                )
        current = current / expected


def files_sha256(venv_path: Path, package: Mapping[str, Any]) -> str:
    """SHA-256 over every installed file of the package, in a stable order.

    Each line is ``<role>:<declared dir>/<relative path>``, a NUL and the
    file's own SHA-256. ``__pycache__`` directories are skipped (Python
    writes them on import). A symlink, special file, or stray entry outside
    the declared package directory is an error.
    """
    lines: list[str] = []
    for label, checkout, root, declared_path in _declared_dirs(venv_path, package):
        _check_no_stray_checkout_entries(checkout, declared_path)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise OSError(f"package directory is missing or not a directory: {root}")
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            for name in sorted(dirnames):
                if stat.S_ISLNK((Path(dirpath) / name).lstat().st_mode):
                    raise OSError(f"package directory is a symlink: {Path(dirpath) / name}")
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for name in sorted(filenames):
                path = Path(dirpath) / name
                mode = path.lstat().st_mode
                rel = path.relative_to(root).as_posix()
                if not stat.S_ISREG(mode):
                    raise OSError(f"package file is not a regular file: {label}/{rel}")
                lines.append(f"{label}/{rel}\0{_file_sha256(path)}\n")
    digest = hashlib.sha256()
    for line in sorted(lines):
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_installed(model_id: str, manifest: Mapping[str, Any], entry: Mapping[str, Any]) -> None:
    """Raise RuntimeError unless the installed files match the pull's hash."""
    package = manifest.get("package")
    venv_path = entry.get("venv_path")
    if not isinstance(package, Mapping) or not isinstance(venv_path, str):
        raise RuntimeError(
            f"package model {model_id!r} has no recorded checkout; re-run "
            f"`muse pull {model_id}`"
        )
    expected = package.get("files_sha256")
    try:
        actual = files_sha256(Path(venv_path), package)
    except OSError as exc:
        actual = None
        reason = str(exc)
    else:
        reason = "the files changed since the pull"
    if actual is None or actual != expected:
        raise RuntimeError(
            f"package model {model_id!r} does not match the files recorded at "
            f"pull ({reason}); re-run `muse pull {model_id}`"
        )


def modality_root(venv_path: Path, package: Mapping[str, Any]) -> Path | None:
    """The scan root holding the package's modality directory, if any."""
    path = package.get("modality_path")
    if not path:
        return None
    return _checkout(venv_path, package, "modality").joinpath(
        *PurePosixPath(_parent(path)).parts)


def installed_packages() -> list[tuple[str, dict, dict]]:
    """(model id, catalog row, manifest) of every package entry, by model id."""
    from muse.core.catalog_store import read_catalog_snapshot

    out = []
    catalog = read_catalog_snapshot()
    for model_id in sorted(catalog):
        entry = catalog.get(model_id)
        if not isinstance(entry, Mapping) or not is_package_entry(entry):
            continue
        manifest = entry.get("manifest")
        if isinstance(manifest, Mapping) and isinstance(manifest.get("package"), Mapping):
            out.append((model_id, dict(entry), dict(manifest)))
    return out


_ROOTS_LOCK = threading.Lock()
_roots_cache: tuple[Any, tuple[Path, ...]] | None = None
# Positive-only verification cache, strictly guarded by _ROOTS_LOCK. Keyed by
# (id, commit, venv_path, modality_path, files_sha256) so any catalog change to
# package identity, commit, or modality_path re-verifies. Failures are never
# cached here so repairing a corrupted checkout via `muse pull <id>` immediately
# re-verifies instead of staying wedged until server restart.
_verified: set[tuple[str, str, str, str, str]] = set()


def installed_modality_roots() -> tuple[Path, ...]:
    """Scan roots of the modalities installed packages bring, verified.

    Memoized against the catalog file's identity, so a pull or removal in
    any process shows up on the next call. A root whose files no longer
    match the pull's hash is left out (and logged once per catalog state).
    Never raises.
    """
    global _roots_cache
    try:
        from muse.core import catalog_store

        path = catalog_store._catalog_path()
        try:
            key = catalog_store._catalog_file_key(path, path.lstat())
        except OSError:
            with _ROOTS_LOCK:
                _roots_cache = None
                _verified.clear()
            return ()
        with _ROOTS_LOCK:
            if _roots_cache is not None and _roots_cache[0] == key:
                return _roots_cache[1]
            roots: list[Path] = []
            active_checks: set[tuple[str, str, str, str, str]] = set()
            for model_id, entry, manifest in installed_packages():
                package = manifest["package"]
                venv_path = entry.get("venv_path")
                root = modality_root(Path(venv_path), package) if isinstance(venv_path, str) else None
                if root is None or root in roots:
                    continue
                check = (
                    str(package.get("id", "")),
                    str(package.get("commit", "")),
                    venv_path,
                    str(package.get("modality_path", "")),
                    str(package.get("files_sha256", "")),
                )
                active_checks.add(check)
                if check not in _verified:
                    try:
                        verify_installed(model_id, manifest, entry)
                    except RuntimeError as exc:
                        logger.error("leaving out the modality of %s: %s", model_id, exc)
                        continue
                    _verified.add(check)
                roots.append(root)
            _verified.intersection_update(active_checks)
            result = tuple(roots)
            _roots_cache = (key, result)
            return result
    except Exception as exc:  # noqa: BLE001 - discovery never raises
        logger.warning("could not read installed package modalities: %s", exc)
        return ()


def _reset_cache_for_tests() -> None:
    global _roots_cache
    with _ROOTS_LOCK:
        _roots_cache = None
        _verified.clear()


def check_modality_target(model_id: str, manifest: Mapping[str, Any]) -> None:
    """Refuse a package whose modality another source already provides.

    A tag from the bundled tree or `$MUSE_MODALITIES_DIR` is never replaced.
    Another installed package may provide the same tag only from the same
    repository, commit and directory (then both copies are identical).
    """
    from muse.core.catalog_store import ModelIdConflictError
    from muse.core.discovery import base_modality_tags

    package = manifest.get("package") or {}
    tag = package.get("modality")
    if not tag:
        return
    if tag in base_modality_tags():
        raise ModelIdConflictError(
            f"package {package.get('id')!r} brings modality {tag!r}, which muse "
            f"already has; a package cannot replace an installed modality"
        )
    same = (package.get("repo"), package.get("commit"), package.get("modality_path"))
    for other_id, _entry, other in installed_packages():
        other_package = other["package"]
        if other_id == model_id or other_package.get("modality") != tag:
            continue
        if (other_package.get("repo"), other_package.get("commit"),
                other_package.get("modality_path")) != same:
            raise ModelIdConflictError(
                f"modality {tag!r} is already provided by model {other_id!r} "
                f"from github.com/{other_package.get('repo')} at "
                f"{other_package.get('commit')}; pull the same commit, or "
                f"`muse models remove {other_id}` first"
            )
