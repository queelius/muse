"""Storage inventory and conservative garbage collection for Muse.

The catalog is authoritative for liveness.  Paths in Muse-owned roots that
are not catalog-referenced may be intentional retained caches, so they are
reported but never deleted unless the caller explicitly opts in.  Shared
Hugging Face and pip caches are accounting-only and are never cleanup targets.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from muse.core.catalog_locks import (
    _model_pull_lock,
    _model_resource_lease,
    _storage_cache_lock,
)
from muse.core.catalog_remove import (
    _owned_weights_purge_path,
    _purge_owned_directory,
    _strict_owned_purge_path,
)
from muse.core.catalog_store import (
    _CATALOG_WRITE_LOCK,
    CatalogError,
    ModelInUseError,
    StorageBusyError,
    _catalog_dir,
    _read_catalog,
    _validate_model_id_for_fs,
)
_VENV_STAGING_RE = re.compile(
    r"^\.(?P<model>[A-Za-z0-9._-]+)\."
    r"(?P<transaction>staging|transaction)-[A-Za-z0-9._-]+$"
)
_WEIGHTS_STAGING_RE = re.compile(r"^\.[^.].*\.staging-[A-Za-z0-9._-]+$")


class StorageInspectionError(RuntimeError):
    """Raised when storage cannot be classified safely."""


@dataclass(frozen=True)
class PathIdentity:
    device: int
    inode: int
    mode: int


@dataclass(frozen=True)
class StorageItem:
    kind: str
    status: str
    path: Path
    physical_bytes: int
    latest_mtime: float
    identity: PathIdentity
    model_id: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class StorageIssue:
    kind: str
    model_id: str | None
    path: Path | None
    detail: str


@dataclass(frozen=True)
class StorageReport:
    catalog_dir: Path
    scanned_at: float
    filesystem_total_bytes: int
    filesystem_free_bytes: int
    muse_bytes: int
    venv_bytes: int
    weights_bytes: int
    referenced_venvs: tuple[StorageItem, ...]
    unreferenced_venvs: tuple[StorageItem, ...]
    referenced_weights: tuple[StorageItem, ...]
    unreferenced_weights: tuple[StorageItem, ...]
    incomplete_downloads: tuple[StorageItem, ...]
    abandoned_staging: tuple[StorageItem, ...]
    recovery_workspaces: tuple[StorageItem, ...]
    issues: tuple[StorageIssue, ...]
    venv_references_safe: bool
    weights_references_safe: bool
    owned_hf_recognized_bytes: int
    owned_hf_warnings: tuple[str, ...]
    shared_hf_cache: Path | None
    shared_hf_bytes: int
    shared_hf_referenced_bytes: int
    pip_cache: Path | None
    pip_cache_bytes: int
    # Catalog models whose weights live in the shared HF cache, which other
    # tools may change or delete; a re-pull moves them into Muse's store.
    shared_hf_models: tuple[str, ...] = ()
    # Catalog models explicitly registered with storage_mode="external":
    # Muse serves them read-only and never mutates, dedupes, or prunes them.
    external_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrunePlan:
    created_at: float
    older_than_seconds: float
    include_unreferenced: bool
    candidates: tuple[StorageItem, ...]
    notices: tuple[str, ...] = ()

    @property
    def estimated_bytes(self) -> int:
        return sum(item.physical_bytes for item in self.candidates)


@dataclass(frozen=True)
class PruneOutcome:
    item: StorageItem
    action: str
    detail: str
    reclaimed_bytes: int = 0


@dataclass(frozen=True)
class PruneResult:
    dry_run: bool
    outcomes: tuple[PruneOutcome, ...]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(outcome.reclaimed_bytes for outcome in self.outcomes)

    @property
    def failures(self) -> tuple[PruneOutcome, ...]:
        return tuple(
            outcome for outcome in self.outcomes
            if outcome.action in {"failed", "busy"}
        )


@dataclass(frozen=True)
class AutomaticPruneResult:
    """One low-space pre-pull maintenance pass."""

    threshold_bytes: int
    free_bytes_before: int
    free_bytes_after: int
    plan: PrunePlan
    result: PruneResult


def _identity(info: os.stat_result) -> PathIdentity:
    return PathIdentity(info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode))


def _allocated_bytes(info: os.stat_result) -> int:
    blocks = getattr(info, "st_blocks", None)
    return int(blocks * 512) if blocks is not None else int(info.st_size)


def _measure_path(
    path: Path,
    *,
    seen: set[tuple[int, int]] | None = None,
    warnings: list[str] | None = None,
    fail_on_error: bool = False,
) -> tuple[int, float]:
    """Return allocated bytes and newest descendant mtime without links."""
    if seen is None:
        seen = set()
    total = 0
    latest = 0.0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            info = current.lstat()
        except FileNotFoundError as exc:
            if fail_on_error:
                raise StorageInspectionError(
                    f"path changed while inspecting {current}: {exc}"
                ) from exc
            continue
        except OSError as exc:
            if fail_on_error:
                raise StorageInspectionError(
                    f"could not inspect every entry below {path}: {exc}"
                ) from exc
            if warnings is not None:
                warnings.append(f"could not inspect {current}: {exc}")
            continue
        key = (info.st_dev, info.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += _allocated_bytes(info)
        latest = max(latest, float(info.st_mtime))
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            continue
        try:
            with os.scandir(current) as entries:
                children = [Path(entry.path) for entry in entries]
        except OSError as exc:
            if fail_on_error:
                raise StorageInspectionError(
                    f"could not inspect every entry below {path}: {exc}"
                ) from exc
            if warnings is not None:
                warnings.append(f"could not list {current}: {exc}")
            continue
        stack.extend(children)
    return total, latest


def _du_sizes(paths: Iterable[Path], warnings: list[str]) -> dict[str, int]:
    """Use the platform du for fast allocated-byte accounting, with fallback."""
    ordered = list(paths)
    if not ordered:
        return {}
    command = ["du", "-sk", "--", *(str(path) for path in ordered)]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        warnings.append(f"could not run du for storage accounting: {exc}")
        completed = None
    sizes: dict[str, int] = {}
    if completed is not None:
        if completed.returncode != 0 and completed.stderr.strip():
            warnings.append(f"du reported an inspection error: {completed.stderr.strip()}")
        for line in completed.stdout.splitlines():
            fields = line.split(None, 1)
            if len(fields) != 2:
                continue
            try:
                sizes[_path_key(fields[1])] = int(fields[0]) * 1024
            except (OSError, TypeError, ValueError):
                continue
    for path in ordered:
        key = _path_key(path)
        if key not in sizes:
            size, _ = _measure_path(path, warnings=warnings)
            sizes[key] = size
    return sizes


def _direct_items(
    root: Path,
    *,
    kind: str,
    warnings: list[str],
) -> tuple[list[StorageItem], int]:
    try:
        root_info = root.lstat()
    except FileNotFoundError:
        return [], 0
    except OSError as exc:
        warnings.append(f"could not inspect {root}: {exc}")
        return [], 0
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        warnings.append(f"managed root is not a real directory: {root}")
        return [], _allocated_bytes(root_info)

    root_bytes = _allocated_bytes(root_info)
    try:
        with os.scandir(root) as entries:
            paths = sorted((Path(entry.path) for entry in entries), key=lambda p: p.name)
    except OSError as exc:
        warnings.append(f"could not list {root}: {exc}")
        return [], root_bytes

    sizes = _du_sizes(paths, warnings)
    items: list[StorageItem] = []
    for path in paths:
        try:
            info = path.lstat()
        except OSError as exc:
            warnings.append(f"could not inspect {path}: {exc}")
            continue
        items.append(StorageItem(
            kind=kind,
            status="unknown",
            path=path,
            physical_bytes=sizes[_path_key(path)],
            latest_mtime=float(info.st_mtime),
            identity=_identity(info),
        ))
    return items, root_bytes + sum(item.physical_bytes for item in items)


def _path_key(path: str | os.PathLike[str] | Path) -> str:
    # Normalize aliases in ancestors, but never follow the entry being
    # inspected/deleted: a substituted leaf symlink must stay a single entry.
    absolute = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    return str(absolute.parent.resolve() / absolute.name)


def _top_level_owned_path(raw_path: object, root: Path) -> Path | None:
    if not isinstance(raw_path, (str, os.PathLike)) or not raw_path:
        return None
    try:
        relative = Path(_path_key(raw_path)).relative_to(Path(_path_key(root)))
    except (TypeError, ValueError, OSError):
        return None
    if not relative.parts:
        return None
    return root / relative.parts[0]


def _replace_item(item: StorageItem, *, status: str, reason: str) -> StorageItem:
    return StorageItem(
        kind=item.kind,
        status=status,
        path=item.path,
        physical_bytes=item.physical_bytes,
        latest_mtime=item.latest_mtime,
        identity=item.identity,
        model_id=item.model_id,
        reason=reason,
    )


def _with_newest_mtime(
    item: StorageItem,
    warnings: list[str],
) -> StorageItem | None:
    try:
        _, latest = _measure_path(item.path, fail_on_error=True)
    except StorageInspectionError as exc:
        warnings.append(str(exc))
        return None
    return StorageItem(
        kind=item.kind,
        status=item.status,
        path=item.path,
        physical_bytes=item.physical_bytes,
        latest_mtime=latest,
        identity=item.identity,
        model_id=item.model_id,
        reason=item.reason,
    )


def _find_incomplete_files(root: Path, warnings: list[str]) -> list[StorageItem]:
    """Find Hugging Face blob partials, not arbitrary suffix matches.

    ``*.incomplete`` is an HF cache implementation detail only for direct
    files below ``models--*/blobs``. A flat/artifact model may legitimately
    own a payload with that suffix, so a recursive name search is unsafe.
    """
    items: list[StorageItem] = []
    try:
        root_info = root.lstat()
    except FileNotFoundError:
        return items
    except OSError as exc:
        warnings.append(f"could not inspect {root}: {exc}")
        return items
    if stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode):
        return items
    try:
        with os.scandir(root) as entries:
            repositories = [
                Path(entry.path) for entry in entries
                if entry.name.startswith("models--")
            ]
    except OSError as exc:
        warnings.append(f"could not list {root}: {exc}")
        return items
    for repository in repositories:
        try:
            repository_info = repository.lstat()
        except OSError as exc:
            warnings.append(f"could not inspect {repository}: {exc}")
            continue
        if (
            stat.S_ISLNK(repository_info.st_mode)
            or not stat.S_ISDIR(repository_info.st_mode)
        ):
            continue
        blobs = repository / "blobs"
        try:
            blobs_info = blobs.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            warnings.append(f"could not inspect {blobs}: {exc}")
            continue
        if stat.S_ISLNK(blobs_info.st_mode) or not stat.S_ISDIR(blobs_info.st_mode):
            continue
        try:
            with os.scandir(blobs) as entries:
                children = list(entries)
        except OSError as exc:
            warnings.append(f"could not list {blobs}: {exc}")
            continue
        for entry in children:
            path = Path(entry.path)
            try:
                info = path.lstat()
            except OSError as exc:
                warnings.append(f"could not inspect {path}: {exc}")
                continue
            if stat.S_ISREG(info.st_mode) and path.name.endswith(".incomplete"):
                items.append(StorageItem(
                    kind="incomplete-download",
                    status="safe-garbage",
                    path=path,
                    physical_bytes=_allocated_bytes(info),
                    latest_mtime=float(info.st_mtime),
                    identity=_identity(info),
                    reason="unfinished download in Muse's owned weights cache",
                ))
    return sorted(items, key=lambda item: str(item.path))


def _shared_cache_roots() -> tuple[Path | None, Path | None]:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        hf_cache = Path(HF_HUB_CACHE).expanduser()
    except Exception:  # noqa: BLE001 - diagnostics must survive optional drift
        hf_cache = None
    pip_raw = os.environ.get("PIP_CACHE_DIR")
    if pip_raw:
        pip_cache = Path(pip_raw).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
        pip_cache = base / "pip"
    return hf_cache, pip_cache


def _filesystem_usage(path: Path) -> tuple[int, int]:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return int(usage.total), int(usage.free)


@dataclass(frozen=True)
class _ReferenceAudit:
    venv_references_safe: bool
    weights_references_safe: bool
    shared_repo_refs: frozenset[Path]
    shared_hf_models: tuple[str, ...]
    external_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class _RootClassification:
    referenced: tuple[StorageItem, ...]
    unreferenced: tuple[StorageItem, ...]
    abandoned_staging: tuple[StorageItem, ...]
    recovery_workspaces: tuple[StorageItem, ...]


def _catalog_other_bytes(catalog_dir: Path, warnings: list[str]) -> int:
    """Measure the catalog directory inode and non-venv/non-weights children."""
    try:
        catalog_info = catalog_dir.lstat()
    except FileNotFoundError:
        return 0
    except OSError as exc:
        warnings.append(f"could not inspect {catalog_dir}: {exc}")
        return 0
    total = _allocated_bytes(catalog_info)
    try:
        with os.scandir(catalog_dir) as entries:
            other_paths = sorted(
                (
                    Path(entry.path) for entry in entries
                    if entry.name not in {"venvs", "weights"}
                ),
                key=lambda path: path.name,
            )
    except OSError as exc:
        warnings.append(f"could not list {catalog_dir}: {exc}")
        return total
    return total + sum(_du_sizes(other_paths, warnings).values())


def _audit_catalog_references(
    catalog: dict,
    *,
    catalog_dir: Path,
    venvs_root: Path,
    weights_root: Path,
    hf_cache: Path | None,
    issues: list[StorageIssue],
) -> _ReferenceAudit:
    """Validate every catalog entry's venv and weights references."""
    venv_references_safe = True
    weights_references_safe = True
    shared_repo_refs: set[Path] = set()
    shared_hf_models: list[str] = []
    external_models: list[str] = []

    for model_id, entry in sorted(catalog.items()):
        raw_venv = entry.get("venv_path") if isinstance(entry, dict) else None
        expected_venv = venvs_root / model_id
        if not raw_venv:
            venv_references_safe = False
            issues.append(StorageIssue(
                "missing-reference", model_id, expected_venv,
                "catalog entry has no venv_path",
            ))
        else:
            if _path_key(raw_venv) != _path_key(expected_venv):
                venv_references_safe = False
                issues.append(StorageIssue(
                    "unsafe-reference", model_id, Path(str(raw_venv)),
                    f"venv_path is not the expected {expected_venv}",
                ))
            if not Path(str(raw_venv)).exists():
                issues.append(StorageIssue(
                    "missing-reference", model_id, Path(str(raw_venv)),
                    "catalog venv_path is missing",
                ))

        raw_weights = entry.get("local_dir") if isinstance(entry, dict) else None
        if not raw_weights:
            weights_references_safe = False
            issues.append(StorageIssue(
                "missing-reference", model_id, None,
                "catalog entry has no local_dir",
            ))
            continue
        raw_weights_path = Path(str(raw_weights)).expanduser()
        if isinstance(entry, dict) and entry.get("weights") == "none":
            try:
                _strict_owned_purge_path(
                    str(raw_weights),
                    catalog_dir / "local",
                    field_name="local_dir",
                    model_id=model_id,
                    root_label="local",
                )
            except CatalogError as exc:
                weights_references_safe = False
                issues.append(StorageIssue(
                    "unsafe-reference", model_id, raw_weights_path, str(exc),
                ))
        elif isinstance(entry, dict) and entry.get("storage_mode") == "external":
            # Explicitly unowned external weights: valid outside Muse's
            # managed store, never pruned/deduped, never blocks managed GC.
            external_models.append(model_id)
        else:
            try:
                _owned_weights_purge_path(
                    str(raw_weights), weights_root, model_id=model_id,
                )
            except CatalogError as exc:
                weights_references_safe = False
                issues.append(StorageIssue(
                    "unsafe-reference", model_id, raw_weights_path, str(exc),
                ))
                if hf_cache is not None:
                    shared_root = _top_level_owned_path(raw_weights, hf_cache)
                    if shared_root is not None and shared_root.name.startswith("models--"):
                        shared_repo_refs.add(shared_root)
                        shared_hf_models.append(model_id)
        if not raw_weights_path.exists():
            issues.append(StorageIssue(
                "missing-reference", model_id, raw_weights_path,
                "catalog local_dir is missing",
            ))

    return _ReferenceAudit(
        venv_references_safe=venv_references_safe,
        weights_references_safe=weights_references_safe,
        shared_repo_refs=frozenset(shared_repo_refs),
        shared_hf_models=tuple(shared_hf_models),
        external_models=tuple(external_models),
    )


def _classify_venv_staging(
    item: StorageItem,
    mode: int,
    warnings: list[str],
) -> tuple[bool, StorageItem | None]:
    staging_match = _VENV_STAGING_RE.fullmatch(item.path.name)
    if not (staging_match and stat.S_ISDIR(mode) and not stat.S_ISLNK(mode)):
        return False, None
    model_id = staging_match.group("model")
    try:
        _validate_model_id_for_fs(model_id)
    except ValueError as exc:
        warnings.append(f"unsafe venv staging name {item.path}: {exc}")
        return True, None
    refreshed = _with_newest_mtime(item, warnings)
    if refreshed is None:
        return True, None
    transaction = staging_match.group("transaction") == "transaction"
    # An executable Python cannot prove that a clone or pip update
    # completed. Without a durable commit receipt, retain the backup.
    safe = not transaction
    return True, StorageItem(
        kind="venv-staging",
        status="safe-garbage" if safe else "recovery",
        path=refreshed.path,
        physical_bytes=refreshed.physical_bytes,
        latest_mtime=refreshed.latest_mtime,
        identity=refreshed.identity,
        model_id=model_id,
        reason=(
            "abandoned venv staging workspace"
            if safe else
            "transaction has no proven commit; preserve for recovery"
        ),
    )


def _classify_weights_staging(
    item: StorageItem,
    mode: int,
    warnings: list[str],
) -> tuple[bool, StorageItem | None]:
    if not (
        _WEIGHTS_STAGING_RE.fullmatch(item.path.name)
        and stat.S_ISDIR(mode)
        and not stat.S_ISLNK(mode)
    ):
        return False, None
    refreshed = _with_newest_mtime(item, warnings)
    if refreshed is None:
        return True, None
    return True, StorageItem(
        kind="weights-staging",
        status="safe-garbage",
        path=refreshed.path,
        physical_bytes=refreshed.physical_bytes,
        latest_mtime=refreshed.latest_mtime,
        identity=refreshed.identity,
        reason="abandoned artifact download staging workspace",
    )


def _classify(
    items: Iterable[StorageItem],
    refs: set[str],
    *,
    root_label: str,
    classify_staging: Callable[
        [StorageItem, int, list[str]], tuple[bool, StorageItem | None],
    ],
    warnings: list[str],
    issues: list[StorageIssue],
    ignored_files: frozenset[str] = frozenset(),
) -> _RootClassification:
    """Classify direct entries of one Muse-owned root (venvs or weights)."""
    referenced: list[StorageItem] = []
    unreferenced: list[StorageItem] = []
    abandoned_staging: list[StorageItem] = []
    recovery_workspaces: list[StorageItem] = []
    for item in items:
        try:
            mode = item.path.lstat().st_mode
        except OSError:
            continue
        if stat.S_ISDIR(mode) and _path_key(item.path) in refs:
            referenced.append(_replace_item(
                item, status="referenced", reason="referenced by catalog",
            ))
            continue
        is_staging, staged = classify_staging(item, mode, warnings)
        if is_staging:
            if staged is not None:
                (
                    abandoned_staging
                    if staged.status == "safe-garbage"
                    else recovery_workspaces
                ).append(staged)
            continue
        if item.path.name.startswith("."):
            continue
        if item.path.name in ignored_files and stat.S_ISREG(mode):
            continue
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            issues.append(StorageIssue(
                "unsafe-owned-path", None, item.path,
                f"unexpected non-directory or symlink in {root_label} root",
            ))
            continue
        refreshed = _with_newest_mtime(item, warnings)
        if refreshed is None:
            continue
        unreferenced.append(_replace_item(
            refreshed,
            status="unreferenced",
            reason="not catalog-referenced; may be intentionally retained",
        ))
    return _RootClassification(
        referenced=tuple(referenced),
        unreferenced=tuple(unreferenced),
        abandoned_staging=tuple(abandoned_staging),
        recovery_workspaces=tuple(recovery_workspaces),
    )


def _scan_owned_hf_cache(weights_root: Path) -> tuple[int, tuple[str, ...]]:
    if not weights_root.exists():
        return 0, ()
    try:
        from huggingface_hub import scan_cache_dir
        cache_info = scan_cache_dir(weights_root)
        return (
            int(cache_info.size_on_disk),
            tuple(str(warning) for warning in cache_info.warnings),
        )
    except Exception as exc:  # noqa: BLE001 - report, never guess
        return 0, (f"could not scan owned HF cache: {exc}",)


def _measure_shared_caches(
    *,
    hf_cache: Path | None,
    pip_cache: Path | None,
    weights_root: Path,
    shared_repo_refs: frozenset[Path],
    warnings: list[str],
) -> tuple[int, int, int]:
    shared_hf_bytes = 0
    shared_hf_referenced_bytes = 0
    pip_cache_bytes = 0
    if (
        hf_cache is not None
        and hf_cache.exists()
        and _path_key(hf_cache) != _path_key(weights_root)
    ):
        shared_hf_bytes = _du_sizes([hf_cache], warnings).get(
            _path_key(hf_cache), 0,
        )
        existing_shared_refs = [
            path for path in sorted(shared_repo_refs, key=str)
            if path.exists()
        ]
        shared_hf_referenced_bytes = sum(
            _du_sizes(existing_shared_refs, warnings).values()
        )
    if pip_cache is not None and pip_cache.exists():
        pip_cache_bytes = _du_sizes([pip_cache], warnings).get(
            _path_key(pip_cache), 0,
        )
    return shared_hf_bytes, shared_hf_referenced_bytes, pip_cache_bytes


def inspect_storage(*, include_shared: bool = True) -> StorageReport:
    """Inventory Muse-owned storage without creating or mutating anything."""
    scanned_at = time.time()
    catalog_dir = _catalog_dir()
    venvs_root = catalog_dir / "venvs"
    weights_root = catalog_dir / "weights"
    warnings: list[str] = []
    issues: list[StorageIssue] = []
    try:
        catalog = _read_catalog()
    except CatalogError as exc:
        raise StorageInspectionError(str(exc)) from exc

    filesystem_total, filesystem_free = _filesystem_usage(catalog_dir)
    venv_items, venv_bytes = _direct_items(
        venvs_root, kind="venv", warnings=warnings,
    )
    weight_items, weights_bytes = _direct_items(
        weights_root, kind="weights", warnings=warnings,
    )
    muse_bytes = venv_bytes + weights_bytes + _catalog_other_bytes(
        catalog_dir, warnings,
    )

    venv_refs, weight_refs = _owned_references(catalog, venvs_root, weights_root)
    hf_cache, pip_cache = _shared_cache_roots()
    audit = _audit_catalog_references(
        catalog,
        catalog_dir=catalog_dir,
        venvs_root=venvs_root,
        weights_root=weights_root,
        hf_cache=hf_cache,
        issues=issues,
    )

    venvs = _classify(
        venv_items,
        venv_refs,
        root_label="venv",
        classify_staging=_classify_venv_staging,
        warnings=warnings,
        issues=issues,
    )
    weights = _classify(
        weight_items,
        weight_refs,
        root_label="weights",
        classify_staging=_classify_weights_staging,
        warnings=warnings,
        issues=issues,
        ignored_files=frozenset({"CACHEDIR.TAG"}),
    )

    incomplete_downloads = _find_incomplete_files(weights_root, warnings)
    owned_hf_recognized_bytes, owned_hf_warnings = _scan_owned_hf_cache(
        weights_root,
    )
    shared_hf_bytes, shared_hf_referenced_bytes, pip_cache_bytes = (
        _measure_shared_caches(
            hf_cache=hf_cache,
            pip_cache=pip_cache,
            weights_root=weights_root,
            shared_repo_refs=audit.shared_repo_refs,
            warnings=warnings,
        )
        if include_shared
        else (0, 0, 0)
    )

    for warning in warnings:
        issues.append(StorageIssue("inspection-warning", None, None, warning))

    abandoned_staging = sorted(
        (*venvs.abandoned_staging, *weights.abandoned_staging),
        key=lambda item: str(item.path),
    )
    recovery_workspaces = sorted(
        (*venvs.recovery_workspaces, *weights.recovery_workspaces),
        key=lambda item: str(item.path),
    )
    return StorageReport(
        catalog_dir=catalog_dir,
        scanned_at=scanned_at,
        filesystem_total_bytes=filesystem_total,
        filesystem_free_bytes=filesystem_free,
        muse_bytes=muse_bytes,
        venv_bytes=venv_bytes,
        weights_bytes=weights_bytes,
        referenced_venvs=venvs.referenced,
        unreferenced_venvs=venvs.unreferenced,
        referenced_weights=weights.referenced,
        unreferenced_weights=weights.unreferenced,
        incomplete_downloads=tuple(incomplete_downloads),
        abandoned_staging=tuple(abandoned_staging),
        recovery_workspaces=tuple(recovery_workspaces),
        issues=tuple(issues),
        venv_references_safe=audit.venv_references_safe,
        weights_references_safe=audit.weights_references_safe,
        owned_hf_recognized_bytes=owned_hf_recognized_bytes,
        owned_hf_warnings=owned_hf_warnings,
        shared_hf_cache=hf_cache,
        shared_hf_bytes=shared_hf_bytes,
        shared_hf_referenced_bytes=shared_hf_referenced_bytes,
        pip_cache=pip_cache,
        pip_cache_bytes=pip_cache_bytes,
        shared_hf_models=audit.shared_hf_models,
        external_models=audit.external_models,
    )


def _is_within(path: Path, parent: Path) -> bool:
    try:
        Path(_path_key(path)).relative_to(Path(_path_key(parent)))
    except ValueError:
        return False
    return True


def _validated_age(value: float) -> float:
    if (
        isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError("older_than_seconds must be a finite non-negative number")
    return float(value)


def plan_prune(
    report: StorageReport,
    *,
    older_than_seconds: float = 24 * 3600,
    include_unreferenced: bool = False,
) -> PrunePlan:
    """Build a deterministic cleanup plan; mutation is a separate operation."""
    age = _validated_age(older_than_seconds)
    cutoff = report.scanned_at - age
    notices: list[str] = []
    selected_dirs: list[StorageItem] = []

    for item in report.abandoned_staging:
        if item.latest_mtime <= cutoff:
            selected_dirs.append(item)

    if include_unreferenced:
        if report.venv_references_safe:
            selected_dirs.extend(
                item for item in report.unreferenced_venvs
                if item.latest_mtime <= cutoff
            )
        else:
            notices.append(
                "unreferenced venv cleanup disabled by unsafe catalog references"
            )
        if report.weights_references_safe:
            selected_dirs.extend(
                item for item in report.unreferenced_weights
                if item.latest_mtime <= cutoff
            )
        else:
            notices.append(
                "unreferenced weights cleanup disabled by unsafe catalog references"
            )

    candidates = list(selected_dirs)
    for item in report.incomplete_downloads:
        if item.latest_mtime > cutoff:
            continue
        if any(_is_within(item.path, directory.path) for directory in selected_dirs):
            continue
        candidates.append(item)
    candidates.sort(key=lambda item: (item.kind, str(item.path)))
    return PrunePlan(
        created_at=report.scanned_at,
        older_than_seconds=age,
        include_unreferenced=include_unreferenced,
        candidates=tuple(candidates),
        notices=tuple(notices),
    )


def _same_identity(path: Path, expected: PathIdentity) -> bool:
    try:
        return _identity(path.lstat()) == expected
    except OSError:
        return False


def _owned_references(
    catalog: dict, venv_root: Path, weights_root: Path,
) -> tuple[set[str], set[str]]:
    """Return the top-level venv/weights paths that catalog entries reference.

    A weights reference that fails purge validation still protects its
    top-level directory, so an unsafe entry can never expose shared data.
    """
    venv_refs: set[str] = set()
    weight_refs: set[str] = set()
    for model_id, entry in catalog.items():
        if not isinstance(entry, dict):
            continue
        protected_venv = _top_level_owned_path(entry.get("venv_path"), venv_root)
        if protected_venv is not None:
            venv_refs.add(_path_key(protected_venv))
        raw_weights = entry.get("local_dir")
        if not raw_weights:
            continue
        try:
            target = _owned_weights_purge_path(
                str(raw_weights), weights_root, model_id=model_id,
            )
        except CatalogError:
            target = _top_level_owned_path(raw_weights, weights_root)
        protected_weights = _top_level_owned_path(target, weights_root)
        if protected_weights is not None:
            weight_refs.add(_path_key(protected_weights))
    return venv_refs, weight_refs


def _current_owned_references() -> tuple[set[str], set[str]]:
    """Return current top-level venv/weights references under catalog lock."""
    catalog_dir = _catalog_dir()
    with _CATALOG_WRITE_LOCK:
        return _owned_references(
            _read_catalog(), catalog_dir / "venvs", catalog_dir / "weights",
        )


def _refresh_item(item: StorageItem) -> StorageItem | None:
    if not _same_identity(item.path, item.identity):
        return None
    try:
        info = item.path.lstat()
    except OSError:
        return None
    size, latest = _measure_path(item.path, fail_on_error=True)
    return StorageItem(
        kind=item.kind,
        status=item.status,
        path=item.path,
        physical_bytes=size,
        latest_mtime=latest,
        identity=_identity(info),
        model_id=item.model_id,
        reason=item.reason,
    )


def _delete_item(item: StorageItem) -> int:
    if item.kind == "incomplete-download":
        info = item.path.lstat()
        if not stat.S_ISREG(info.st_mode) or not item.path.name.endswith(".incomplete"):
            raise StorageInspectionError(f"refusing changed partial file {item.path}")
        item.path.unlink()
        return item.physical_bytes
    _purge_owned_directory(
        item.path,
        model_id=item.model_id or "storage-prune",
        label=item.kind,
    )
    return item.physical_bytes


@contextmanager
def _venv_prune_ownership(path: Path) -> Iterator[None]:
    """Protect both a staging owner and its potentially canonical name."""
    if _path_key(path.parent) != _path_key(_catalog_dir() / "venvs"):
        raise StorageInspectionError(f"refusing venv cleanup outside owned root: {path}")
    model_ids = {path.name}
    match = _VENV_STAGING_RE.fullmatch(path.name)
    if match is not None:
        model_ids.add(match.group("model"))
    try:
        for model_id in model_ids:
            _validate_model_id_for_fs(model_id)
    except ValueError as exc:
        raise StorageInspectionError(f"unsafe venv cleanup name: {path}") from exc
    # Derive ownership from the real candidate name, not mutable plan metadata.
    with ExitStack() as owners:
        for model_id in sorted(model_ids):
            owners.enter_context(_model_pull_lock(model_id, wait=False))
        for model_id in sorted(model_ids):
            owners.enter_context(_model_resource_lease(model_id, wait=False))
        yield


def execute_prune(plan: PrunePlan, *, dry_run: bool = False) -> PruneResult:
    """Apply a plan after lock-, catalog-, age-, and inode revalidation."""
    if dry_run:
        return PruneResult(
            dry_run=True,
            outcomes=tuple(
                PruneOutcome(item, "would-delete", item.reason)
                for item in plan.candidates
            ),
        )

    cutoff = time.time() - plan.older_than_seconds
    outcomes: list[PruneOutcome] = []
    venv_candidates = [
        item for item in plan.candidates
        if item.kind in {"venv", "venv-staging"}
    ]
    weight_candidates = [
        item for item in plan.candidates
        if item.kind not in {"venv", "venv-staging"}
    ]

    for original in venv_candidates:
        try:
            with _venv_prune_ownership(original.path):
                with _CATALOG_WRITE_LOCK:
                    current = _refresh_item(original)
                    if current is None:
                        outcomes.append(PruneOutcome(
                            original, "skipped", "path identity changed since planning",
                        ))
                        continue
                    if current.latest_mtime > cutoff:
                        outcomes.append(PruneOutcome(
                            current, "skipped", "path changed inside the age grace period",
                        ))
                        continue
                    venv_refs, _ = _current_owned_references()
                    if _path_key(current.path) in venv_refs:
                        outcomes.append(PruneOutcome(
                            current, "skipped", "catalog acquired a reference",
                        ))
                        continue
                    # Recheck the name even if an old/crafted plan labels a
                    # transaction backup as an ordinary unreferenced venv.
                    match = _VENV_STAGING_RE.fullmatch(current.path.name)
                    if match is not None and match.group("transaction") == "transaction":
                        outcomes.append(PruneOutcome(
                            current, "skipped", "workspace may be needed for recovery",
                        ))
                        continue
                    if current.kind == "venv-staging":
                        if match is None:
                            outcomes.append(PruneOutcome(
                                current, "skipped", "staging name no longer validates",
                            ))
                            continue
                    reclaimed = _delete_item(current)
                    outcomes.append(PruneOutcome(
                        current, "deleted", current.reason, reclaimed,
                    ))
        except ModelInUseError as exc:
            outcomes.append(PruneOutcome(original, "busy", str(exc)))
        except (CatalogError, OSError, StorageInspectionError) as exc:
            outcomes.append(PruneOutcome(original, "failed", str(exc)))

    if weight_candidates:
        try:
            with _storage_cache_lock(wait=False):
                _, weight_refs = _current_owned_references()
                for original in weight_candidates:
                    try:
                        current = _refresh_item(original)
                        if current is None:
                            outcomes.append(PruneOutcome(
                                original, "skipped", "path identity changed since planning",
                            ))
                            continue
                        if current.latest_mtime > cutoff:
                            outcomes.append(PruneOutcome(
                                current, "skipped", "path changed inside the age grace period",
                            ))
                            continue
                        if (
                            current.kind in {"weights", "weights-staging"}
                            and _path_key(current.path) in weight_refs
                        ):
                            outcomes.append(PruneOutcome(
                                current, "skipped", "catalog acquired a reference",
                            ))
                            continue
                        if (
                            current.kind == "weights-staging"
                            and _WEIGHTS_STAGING_RE.fullmatch(current.path.name) is None
                        ):
                            outcomes.append(PruneOutcome(
                                current, "skipped", "staging name no longer validates",
                            ))
                            continue
                        reclaimed = _delete_item(current)
                        outcomes.append(PruneOutcome(
                            current, "deleted", current.reason, reclaimed,
                        ))
                    except (CatalogError, OSError, StorageInspectionError) as exc:
                        outcomes.append(PruneOutcome(original, "failed", str(exc)))
        except StorageBusyError as exc:
            outcomes.extend(
                PruneOutcome(item, "busy", str(exc)) for item in weight_candidates
            )
        except CatalogError as exc:
            outcomes.extend(
                PruneOutcome(item, "failed", str(exc)) for item in weight_candidates
            )

    return PruneResult(dry_run=False, outcomes=tuple(outcomes))


def prune_storage(
    *,
    dry_run: bool = False,
    include_unreferenced: bool = False,
    older_than_seconds: float = 24 * 3600,
) -> tuple[PrunePlan, PruneResult]:
    """Convenience entry point used by the CLI."""
    age = _validated_age(older_than_seconds)
    report = inspect_storage(include_shared=False)
    plan = plan_prune(
        report,
        older_than_seconds=age,
        include_unreferenced=include_unreferenced,
    )
    return plan, execute_prune(plan, dry_run=dry_run)


def automatic_prune_before_pull() -> AutomaticPruneResult | None:
    """Prune only old transient data when either low-space limit is crossed.

    This is intentionally narrower than explicit ``storage prune`` usage: it
    never includes unreferenced resources. The absolute limit protects small
    filesystems while the percentage limit detects pressure on larger ones.
    """
    from muse.core import config

    if not config.get("storage.auto_prune_before_pull"):
        return None
    catalog_dir = _catalog_dir()
    if not catalog_dir.exists():
        return None
    total_bytes, free_bytes = _filesystem_usage(catalog_dir)
    min_free_gb = float(config.get("storage.auto_prune_min_free_gb"))
    min_free_percent = float(
        config.get("storage.auto_prune_min_free_percent")
    )
    absolute_threshold = int(min_free_gb * 1024**3)
    percentage_threshold = int(total_bytes * min_free_percent / 100.0)
    # Either an absolute shortage (important on small filesystems) or a low
    # free-space ratio (important on large filesystems) should trigger the
    # narrow safe cleanup pass.
    threshold = max(absolute_threshold, percentage_threshold)
    if threshold <= 0 or free_bytes >= threshold:
        return None

    grace_hours = float(config.get("storage.auto_prune_grace_hours"))
    plan, result = prune_storage(
        dry_run=False,
        include_unreferenced=False,
        older_than_seconds=grace_hours * 3600.0,
    )
    _, free_after = _filesystem_usage(catalog_dir)
    return AutomaticPruneResult(
        threshold_bytes=threshold,
        free_bytes_before=free_bytes,
        free_bytes_after=free_after,
        plan=plan,
        result=result,
    )
