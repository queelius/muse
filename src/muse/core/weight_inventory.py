"""Linux-filesystem-native, multiparty weight inventory and manifest tooling.

Stdlib-only module that works offline without `muse serve`, FastAPI, or any
ML runtime. The filesystem is the source of truth: weights may live under
arbitrary recursive roots (NVMe, SATA, HDD, symlinks to external mounts)
and may be moved, copied, replaced, or unmounted outside Muse.

Design invariants:
- Discovery is strictly read-only and never executes code.
- Explicitly configured roots are resolved at scan time; nested symlinks are
  never followed outside their root.
- Structural completeness ("all expected files present") is kept separate from
  cryptographic verification ("bytes match SHA-256").
- An unavailable, unreadable, unmounted, or interrupted root never retires
  last-known entries; it retains cached observations marked `stale=True`.
- Shards are grouped strictly within a single directory and are never spliced
  across separate candidate sets.
- Sidecar/Git manifests are optional and open-ended (extra metadata is kept).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

from muse.core import securefs
from muse.core.gguf import gguf_shard_files, is_model_weights

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION = 1
SIDECAR_SUFFIX = ".muse-weights.json"
SIDECAR_FILENAMES = frozenset({"weights-manifest.json", "muse-weights.json"})
_MAX_JSON_BYTES = 4 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFETENSORS_SHARD_RE = re.compile(
    r"^(?P<prefix>.*)-(?P<index>\d{5})-of-(?P<total>\d{5})\.safetensors$"
)
_HF_SNAPSHOT_RE = re.compile(
    r"(?:^|/)models--(?P<org>[^/]+)--(?P<repo>[^/]+)/snapshots/(?P<commit>[0-9a-f]{40})(?:/|$)"
)
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_URL_HOST_RE = re.compile(r"(?:[\w.-]+|\[[0-9A-Fa-f:.]+\])(?::\d+)?")
# ``[user@]host:path``, the short SSH form that Git accepts.
_SCP_ADDRESS_RE = re.compile(
    r"(?:(?P<user>[^@/]*)@)?(?P<host>[\w.-]+|\[[0-9A-Fa-f:.]+\]):(?P<path>.+)"
)
_AUX_CONFIG_FILES = frozenset({
    "config.json",
    "generation_config.json",
    "model_index.json",
    "preprocessor_config.json",
    "processor_config.json",
})
_AUX_TOKENIZER_FILES = frozenset({
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
})


# ---------------------------------------------------------------------------
# Public data structures (artifact-agnostic)
# ---------------------------------------------------------------------------


def clean_repo_address(raw: Any) -> str | None:
    """Return a repository address without credentials, or None if unsure.

    Manifests are meant to be shared, so a login or a query string in a Git
    remote must not reach them. The login name ``git`` is kept for SSH, where
    it is part of the ordinary address. Anything ambiguous is dropped.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or not text.isprintable():
        return None
    if _URL_SCHEME_RE.match(text):
        try:
            parts = urlsplit(text)
        except ValueError:
            return None
        login, _, host = parts.netloc.rpartition("@")
        # An "@" past the host means the login held a "/", "?" or "#", so the
        # parsed host is really a piece of the login.
        if "@" in parts.path + parts.query + parts.fragment:
            return None
        if host and _URL_HOST_RE.fullmatch(host) is None:
            return None
        if not host and (login or parts.scheme != "file"):
            return None
        keep = "git@" if login == "git" and "ssh" in parts.scheme else ""
        return f"{parts.scheme}://{keep}{host}{parts.path}"
    if any(mark in text for mark in ("://", "::", "?", "#")):
        return None
    short = _SCP_ADDRESS_RE.fullmatch(text)
    if short is not None:
        if "@" in short["path"]:
            return None
        keep = "git@" if short["user"] == "git" else ""
        return f"{keep}{short['host']}:{short['path']}"
    # A local path or a plain name such as ``github.com/owner/repo``.
    return None if "@" in text else text


def clean_provenance(prov: Mapping[str, Any]) -> dict[str, Any]:
    """Copy provenance metadata with its repository address cleaned."""
    out = dict(prov)
    for key in ("git_repo", "repo"):
        if key in out:
            address = clean_repo_address(out.pop(key))
            if address is not None:
                out[key] = address
    return out


@dataclass(frozen=True)
class ObservedFile:
    """One file belonging to a candidate weight set."""

    path: str
    filename: str
    role: str = "weights"
    size_bytes: int | None = None
    dev: int | None = None
    ino: int | None = None
    mtime_ns: int | None = None
    ctime_ns: int | None = None
    sha256: str | None = None
    present: bool = True
    verification: str = "unverified"  # unverified|stat_matched|verified|mismatch|missing

    def stat_key(self) -> str | None:
        if None in (self.dev, self.ino, self.size_bytes, self.mtime_ns, self.ctime_ns):
            return None
        return f"{self.dev}:{self.ino}:{self.size_bytes}:{self.mtime_ns}:{self.ctime_ns}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "filename": self.filename,
            "role": self.role,
            "size_bytes": self.size_bytes,
            "dev": self.dev,
            "ino": self.ino,
            "mtime_ns": self.mtime_ns,
            "ctime_ns": self.ctime_ns,
            "sha256": self.sha256,
            "present": self.present,
            "verification": self.verification,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObservedFile:
        return cls(
            path=str(data["path"]),
            filename=str(data["filename"]),
            role=str(data.get("role", "weights")),
            size_bytes=data.get("size_bytes"),
            dev=data.get("dev"),
            ino=data.get("ino"),
            mtime_ns=data.get("mtime_ns"),
            ctime_ns=data.get("ctime_ns"),
            sha256=data.get("sha256"),
            present=bool(data.get("present", True)),
            verification=str(data.get("verification", "unverified")),
        )


@dataclass(frozen=True)
class ProvenanceRecord:
    """Open-ended provenance metadata (Git, Hugging Face, sidecar, adapter, or unknown)."""

    kind: str = "unknown"  # unknown|sidecar|git_manifest|hf|ollama|<adapter>
    repo: str | None = None
    commit: str | None = None
    manifest_path: str | None = None
    base_model: str | None = None
    recipe: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Records also come from sidecars, the cache and adapters.
        object.__setattr__(self, "repo", clean_repo_address(self.repo))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "repo": self.repo,
            "commit": self.commit,
            "manifest_path": self.manifest_path,
            "base_model": self.base_model,
            "recipe": self.recipe,
        }
        if self.extra:
            out["extra"] = dict(self.extra)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ProvenanceRecord:
        if not isinstance(data, Mapping):
            return cls()
        extra = data.get("extra")
        return cls(
            kind=str(data.get("kind", "unknown")),
            repo=data.get("repo") if isinstance(data.get("repo"), str) else None,
            commit=data.get("commit") if isinstance(data.get("commit"), str) else None,
            manifest_path=(
                data.get("manifest_path")
                if isinstance(data.get("manifest_path"), str)
                else None
            ),
            base_model=(
                data.get("base_model") if isinstance(data.get("base_model"), str) else None
            ),
            recipe=data.get("recipe") if isinstance(data.get("recipe"), str) else None,
            extra=dict(extra) if isinstance(extra, Mapping) else {},
        )


@dataclass(frozen=True)
class WeightCandidate:
    """One discovered or cached artifact set on disk."""

    id: str
    name: str
    format: str
    root: str
    directory: str
    files: tuple[ObservedFile, ...]
    missing_files: tuple[str, ...] = ()
    complete: bool = True
    verification: str = "unverified"  # verified|stat_matched|unverified|mismatch|partial
    total_bytes: int = 0
    set_digest: str | None = None
    provenance: ProvenanceRecord = field(default_factory=ProvenanceRecord)
    last_seen: float = 0.0
    stale: bool = False
    notes: tuple[str, ...] = ()

    @property
    def primary_path(self) -> str | None:
        for f in self.files:
            if f.role in ("weights", "adapter", "projector") and f.present:
                return f.path
        for f in self.files:
            if f.present:
                return f.path
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "format": self.format,
            "root": self.root,
            "directory": self.directory,
            "primary_path": self.primary_path,
            "files": [f.to_dict() for f in self.files],
            "missing_files": list(self.missing_files),
            "complete": self.complete,
            "verification": self.verification,
            "total_bytes": self.total_bytes,
            "set_digest": self.set_digest,
            "provenance": self.provenance.to_dict(),
            "last_seen": self.last_seen,
            "stale": self.stale,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightCandidate:
        files = tuple(
            ObservedFile.from_dict(item)
            for item in data.get("files", ())
            if isinstance(item, Mapping)
        )
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            format=str(data["format"]),
            root=str(data["root"]),
            directory=str(data["directory"]),
            files=files,
            missing_files=tuple(str(m) for m in data.get("missing_files", ())),
            complete=bool(data.get("complete", not data.get("missing_files"))),
            verification=str(data.get("verification", "unverified")),
            total_bytes=int(data.get("total_bytes", 0)),
            set_digest=(
                data.get("set_digest") if isinstance(data.get("set_digest"), str) else None
            ),
            provenance=ProvenanceRecord.from_dict(data.get("provenance")),
            last_seen=float(data.get("last_seen", 0.0)),
            stale=bool(data.get("stale", False)),
            notes=tuple(str(n) for n in data.get("notes", ())),
        )


@dataclass(frozen=True)
class RootStatus:
    """Health and mount state of one configured search root."""

    configured_path: str
    resolved_path: str | None
    status: str  # ok|missing|unavailable|permission_denied|unmounted|interrupted
    dev: int | None = None
    is_mount: bool | None = None
    scanned_at: float = 0.0
    error: str | None = None
    candidate_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_path": self.configured_path,
            "resolved_path": self.resolved_path,
            "status": self.status,
            "dev": self.dev,
            "is_mount": self.is_mount,
            "scanned_at": self.scanned_at,
            "error": self.error,
            "candidate_count": self.candidate_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RootStatus:
        return cls(
            configured_path=str(data["configured_path"]),
            resolved_path=(
                str(data["resolved_path"])
                if isinstance(data.get("resolved_path"), str)
                else None
            ),
            status=str(data.get("status", "unavailable")),
            dev=data.get("dev"),
            is_mount=data.get("is_mount"),
            scanned_at=float(data.get("scanned_at", 0.0)),
            error=data.get("error") if isinstance(data.get("error"), str) else None,
            candidate_count=int(data.get("candidate_count", 0)),
        )


@dataclass(frozen=True)
class InventorySnapshot:
    """Result of scanning or querying one or more search roots."""

    roots: tuple[RootStatus, ...]
    candidates: tuple[WeightCandidate, ...]
    scanned_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned_at": self.scanned_at,
            "roots": [r.to_dict() for r in self.roots],
            "candidates": [c.to_dict() for c in self.candidates],
        }


# ---------------------------------------------------------------------------
# Configuration & root parsing
# ---------------------------------------------------------------------------


def parse_weight_roots(raw: str | Sequence[str | Path] | None) -> tuple[Path, ...]:
    """Parse a colon-separated path string or sequence of paths into deduplicated Paths."""
    if raw is None:
        return ()
    if isinstance(raw, (str, Path)):
        text = str(raw).strip()
        if not text:
            return ()
        parts = [p.strip() for p in text.split(os.pathsep) if p.strip()]
    else:
        parts = [str(p).strip() for p in raw if str(p).strip()]
    out: list[Path] = []
    seen: set[str] = set()
    for part in parts:
        expanded = Path(part).expanduser()
        key = str(expanded)
        if key not in seen:
            seen.add(key)
            out.append(expanded)
    return tuple(out)


def configured_weight_roots() -> tuple[Path, ...]:
    """Return configured weight search roots from `paths.weight_roots` (or `paths.gguf_dir`)."""
    from muse.core import config

    raw = config.get("paths.weight_roots")
    roots = parse_weight_roots(raw)
    if roots:
        return roots
    gguf_dir = config.get("paths.gguf_dir")
    if isinstance(gguf_dir, str) and gguf_dir.strip():
        return (Path(gguf_dir).expanduser(),)
    return ()


def default_cache_path() -> Path:
    """Default persistent observation cache path under Muse's catalog directory."""
    from muse.core import config

    return config._catalog_dir() / "weight_inventory.json"


# ---------------------------------------------------------------------------
# Hashing, set digests & stat helpers
# ---------------------------------------------------------------------------


def files_generation(
    files: Sequence[Mapping[str, Any] | ObservedFile],
) -> str | None:
    """Canonical SHA-256 over ordered ``(filename, sha256, size_bytes)``.

    Byte-for-byte compatible with ``muse.core.gguf.gguf_generation`` for GGUF
    file receipts, while working for any ordered artifact file set.
    """
    if not files:
        return None
    tuples: list[tuple[str, str, int]] = []
    for item in files:
        if isinstance(item, ObservedFile):
            filename, sha256, size_bytes = item.filename, item.sha256, item.size_bytes
        elif isinstance(item, Mapping):
            filename = item.get("filename")
            sha256 = item.get("sha256")
            size_bytes = item.get("size_bytes")
        else:
            return None
        if (
            not isinstance(filename, str)
            or not filename
            or not isinstance(sha256, str)
            or _SHA256_RE.fullmatch(sha256) is None
            or type(size_bytes) is not int
            or size_bytes <= 0
        ):
            return None
        tuples.append((filename, sha256, size_bytes))
    return hashlib.sha256(json.dumps(tuples, separators=(",", ":")).encode()).hexdigest()


def _hf_snapshot_blobs_roots(resolved_dir: Path) -> tuple[Path, ...]:
    """Return allowed ``blobs/`` roots for an HF cache snapshot directory.

    Supports both standard per-repo ``models--<org>--<repo>/blobs/`` and
    deduplicated hub-level ``<hub>/blobs/`` stores. Only real (non-symlink)
    directories are returned.
    """
    parts = resolved_dir.parts
    roots: list[Path] = []
    for idx in range(len(parts) - 2):
        if (
            parts[idx].startswith("models--")
            and parts[idx + 1] == "snapshots"
            and _COMMIT_RE.fullmatch(parts[idx + 2])
        ):
            candidates = [Path(*parts[: idx + 1]) / "blobs"]
            if idx > 0:
                candidates.append(Path(*parts[:idx]) / "blobs")
            for blobs in candidates:
                try:
                    binfo = blobs.lstat()
                except OSError:
                    continue
                if not stat.S_ISLNK(binfo.st_mode) and stat.S_ISDIR(binfo.st_mode):
                    resolved_blobs = blobs.resolve()
                    if resolved_blobs not in roots:
                        roots.append(resolved_blobs)
            break
    return tuple(roots)


def _hf_snapshot_blobs_root(resolved_dir: Path) -> Path | None:
    """Return the primary sibling ``blobs/`` dir when ``resolved_dir`` is an HF snapshot."""
    roots = _hf_snapshot_blobs_roots(resolved_dir)
    return roots[0] if roots else None


def _is_within_allowed_roots(resolved_path: Path, resolved_root: Path) -> bool:
    """True when ``resolved_path`` lies inside ``resolved_root`` or its HF snapshot ``blobs/``."""
    try:
        resolved_path.relative_to(resolved_root)
        return True
    except ValueError:
        pass
    for blobs_root in _hf_snapshot_blobs_roots(resolved_root):
        try:
            resolved_path.relative_to(blobs_root)
            return True
        except ValueError:
            continue
    return False


def hash_regular_file(
    path: Path,
    *,
    allow_within_root: Path | None = None,
) -> tuple[str, int, os.stat_result]:
    """Hash one regular file safely, returning ``(sha256_hex, size_bytes, stat_result)``.

    Refuses symlinks unless ``allow_within_root`` is supplied and the symlink
    resolves to a regular file strictly inside ``allow_within_root`` (or the
    sibling ``blobs/`` directory of a Hugging Face cache snapshot).
    """
    target = path
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if os.name == "posix":
        flags |= getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        linfo = path.lstat()
    except OSError as exc:
        raise OSError(f"cannot stat {path}: {exc}") from exc

    if stat.S_ISLNK(linfo.st_mode):
        if allow_within_root is None:
            raise OSError(f"refusing symlink file: {path}")
        resolved = path.resolve(strict=True)
        resolved_root = allow_within_root.resolve()
        if not _is_within_allowed_roots(resolved, resolved_root):
            raise OSError(
                f"refusing symlink {path} escaping root {allow_within_root}"
            )
        target = resolved
    elif allow_within_root is not None:
        resolved = path.resolve(strict=True)
        resolved_root = allow_within_root.resolve()
        if not _is_within_allowed_roots(resolved, resolved_root):
            raise OSError(
                f"refusing path {path} escaping root {allow_within_root}"
            )
        target = resolved

    h = hashlib.sha256()
    total = 0
    fd = os.open(target, flags)
    try:
        with os.fdopen(fd, "rb") as fh:
            finfo = os.fstat(fh.fileno())
            if not stat.S_ISREG(finfo.st_mode):
                raise OSError(f"not a regular file: {path}")
            for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
                h.update(chunk)
                total += len(chunk)
    except BaseException:
        raise
    return h.hexdigest(), total, finfo


def _stat_file_safely(
    path: Path,
    *,
    resolved_root: Path | None,
) -> tuple[os.stat_result, Path] | None:
    """Return ``(stat_result, real_path)`` for a safe regular file, or None."""
    try:
        info = path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode):
        if resolved_root is None:
            return None
        try:
            resolved = path.resolve(strict=True)
            if not _is_within_allowed_roots(resolved, resolved_root):
                return None
            rinfo = resolved.lstat()
        except (OSError, ValueError):
            return None
        if stat.S_ISREG(rinfo.st_mode):
            return rinfo, resolved
        return None
    if stat.S_ISREG(info.st_mode):
        if resolved_root is not None:
            try:
                resolved = path.resolve(strict=True)
                if not _is_within_allowed_roots(resolved, resolved_root):
                    return None
            except (OSError, ValueError):
                return None
        return info, path
    return None


def _make_observed_file(
    path: Path,
    filename: str,
    *,
    role: str,
    info: os.stat_result | None,
    hash_cache: dict[str, str],
    verify: bool = False,
    allow_within_root: Path | None = None,
) -> ObservedFile:
    if info is None:
        return ObservedFile(
            path=str(path),
            filename=filename,
            role=role,
            present=False,
            verification="missing",
        )
    stat_key = f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"
    sha256: str | None = None
    verification = "unverified"
    if verify:
        try:
            digest, size, finfo = hash_regular_file(path, allow_within_root=allow_within_root)
            info = finfo
            stat_key = (
                f"{info.st_dev}:{info.st_ino}:{size}:{info.st_mtime_ns}:{info.st_ctime_ns}"
            )
            hash_cache[stat_key] = digest
            sha256 = digest
            verification = "verified"
        except OSError:
            return ObservedFile(
                path=str(path),
                filename=filename,
                role=role,
                size_bytes=info.st_size,
                dev=info.st_dev,
                ino=info.st_ino,
                mtime_ns=info.st_mtime_ns,
                ctime_ns=info.st_ctime_ns,
                present=False,
                verification="missing",
            )
    else:
        cached = hash_cache.get(stat_key)
        if cached and _SHA256_RE.fullmatch(cached):
            sha256 = cached
            verification = "stat_matched"

    return ObservedFile(
        path=str(path),
        filename=filename,
        role=role,
        size_bytes=int(info.st_size),
        dev=int(info.st_dev),
        ino=int(info.st_ino),
        mtime_ns=int(info.st_mtime_ns),
        ctime_ns=int(info.st_ctime_ns),
        sha256=sha256,
        present=True,
        verification=verification,
    )


def _aggregate_verification(files: Sequence[ObservedFile], *, complete: bool) -> str:
    if not files:
        return "unverified"
    states = {f.verification for f in files}
    if "mismatch" in states:
        return "mismatch"
    if not complete or "missing" in states:
        return "partial"
    if states == {"verified"}:
        return "verified"
    if states <= {"verified", "stat_matched"}:
        return "stat_matched"
    return "unverified"


def _candidate_id(
    directory: Path,
    name: str,
    fmt: str,
    set_digest: str | None,
) -> str:
    if set_digest:
        return f"sha256:{set_digest[:16]}"
    basis = f"{fmt}:{directory}:{name}"
    return f"loc:{hashlib.sha256(basis.encode()).hexdigest()[:16]}"


# ---------------------------------------------------------------------------
# Cache persistence (rebuildable, never fatal on corruption)
# ---------------------------------------------------------------------------


def _empty_cache() -> dict[str, Any]:
    return {"schema_version": MANIFEST_SCHEMA_VERSION, "roots": {}, "hash_cache": {}}


def _load_cache(cache_path: Path | None) -> dict[str, Any]:
    if cache_path is None:
        return _empty_cache()
    try:
        info = cache_path.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return _empty_cache()
        if info.st_size > 32 * 1024 * 1024:
            return _empty_cache()
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _empty_cache()
        roots = raw.get("roots")
        hash_cache = raw.get("hash_cache")
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "roots": dict(roots) if isinstance(roots, dict) else {},
            "hash_cache": (
                {k: v for k, v in hash_cache.items() if isinstance(k, str) and isinstance(v, str)}
                if isinstance(hash_cache, dict)
                else {}
            ),
        }
    except FileNotFoundError:
        return _empty_cache()
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("ignoring unreadable weight inventory cache %s: %s", cache_path, exc)
        return _empty_cache()


def _save_cache(cache_path: Path | None, cache: Mapping[str, Any]) -> None:
    if cache_path is None:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(cache, indent=2, sort_keys=True)
        securefs.atomic_write_text(cache_path, serialized)
    except OSError as exc:
        logger.warning("could not persist weight inventory cache %s: %s", cache_path, exc)


# ---------------------------------------------------------------------------
# Provenance & manifest loading / creation
# ---------------------------------------------------------------------------


def _read_json_file(path: Path) -> dict[str, Any] | None:
    try:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return None
        if info.st_size > _MAX_JSON_BYTES:
            return None
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None


def load_manifest(source: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Load a portable weight manifest from a mapping or JSON file path."""
    if isinstance(source, Mapping):
        data = dict(source)
        manifest_path = None
    else:
        path = Path(source).expanduser()
        parsed = _read_json_file(path)
        if parsed is None:
            raise ValueError(f"cannot read weight manifest JSON from {path}")
        data = parsed
        manifest_path = str(path.resolve())
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("weight manifest must include a non-empty 'files' list")
    for idx, item in enumerate(files):
        if not isinstance(item, Mapping) or not isinstance(item.get("filename"), str):
            raise ValueError(f"weight manifest files[{idx}] must include 'filename'")
    return data, manifest_path


def _provenance_from_manifest(
    manifest: Mapping[str, Any],
    manifest_path: str | None,
) -> ProvenanceRecord:
    raw = manifest.get("provenance")
    prov = raw if isinstance(raw, Mapping) else {}
    git_commit = prov.get("git_commit") or prov.get("commit")
    if not isinstance(git_commit, str) or not git_commit:
        git_commit = None
    git_repo = prov.get("git_repo") or prov.get("repo")
    if not isinstance(git_repo, str) or not git_repo:
        git_repo = None
    base_model = prov.get("base_model")
    if not isinstance(base_model, str) or not base_model:
        base_model = None
    recipe = prov.get("recipe") or prov.get("run_id")
    if not isinstance(recipe, str) or not recipe:
        recipe = None
    kind = "git_manifest" if git_commit else "sidecar"
    known_keys = {"kind", "git_commit", "commit", "git_repo", "repo", "base_model", "recipe"}
    extra = {k: v for k, v in prov.items() if k not in known_keys}
    return ProvenanceRecord(
        kind=kind,
        repo=git_repo,
        commit=git_commit,
        manifest_path=manifest_path,
        base_model=base_model,
        recipe=recipe,
        extra=extra,
    )


def _infer_hf_provenance(directory: Path) -> ProvenanceRecord:
    match = _HF_SNAPSHOT_RE.search(directory.as_posix())
    if match:
        return ProvenanceRecord(
            kind="hf",
            repo=f"{match.group('org')}/{match.group('repo')}",
            commit=match.group("commit"),
        )
    return ProvenanceRecord()


def _detect_git_provenance(git_dir: Path | None) -> tuple[str | None, str | None]:
    """Best-effort read of (commit, credential-free remote address) from a Git checkout."""
    if git_dir is None:
        return None, None
    cwd = git_dir if git_dir.is_dir() else git_dir.parent
    try:
        commit_proc = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = commit_proc.stdout.strip() if commit_proc.returncode == 0 else ""
        if not _COMMIT_RE.fullmatch(commit):
            return None, None
        remote_proc = subprocess.run(
            ["git", "-C", str(cwd), "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        repo = remote_proc.stdout if remote_proc.returncode == 0 else None
        return commit, clean_repo_address(repo)
    except (OSError, subprocess.SubprocessError):
        return None, None


def create_manifest(
    target: str | Path,
    *,
    name: str | None = None,
    git_dir: str | Path | None = None,
    base_model: str | None = None,
    recipe: str | None = None,
    extra: Mapping[str, Any] | None = None,
    write_sidecar: bool = False,
) -> tuple[dict[str, Any], Path | None]:
    """Hash a local file or artifact directory into a portable SHA-256 + Git manifest.

    Returns ``(manifest_dict, sidecar_path_or_none)``. Works for GGUF (single
    or split shards), safetensors, LoRA adapters, or any regular file/dir.
    """
    target_path = Path(target).expanduser().resolve()
    if not target_path.exists():
        raise FileNotFoundError(f"target does not exist: {target_path}")

    hash_cache: dict[str, str] = {}
    now = time.time()
    fmt = "custom"
    observed: list[ObservedFile] = []
    manifest_name = name

    if target_path.is_file():
        directory = target_path.parent
        if target_path.suffix.lower() == ".gguf":
            if is_model_weights(target_path.name):
                fmt = "gguf"
                shards = gguf_shard_files(target_path.name)
                manifest_name = manifest_name or re.sub(
                    r"-\d{5}-of-\d{5}$", "", Path(shards[0]).stem
                )
                for shard_name in shards:
                    sp = directory / shard_name
                    st = _stat_file_safely(sp, resolved_root=directory)
                    observed.append(
                        _make_observed_file(
                            sp,
                            shard_name,
                            role="weights",
                            info=st[0] if st else None,
                            hash_cache=hash_cache,
                            verify=True,
                            allow_within_root=directory,
                        )
                    )
            else:
                fmt = "gguf_projector"
                manifest_name = manifest_name or target_path.stem
                st = _stat_file_safely(target_path, resolved_root=directory)
                observed.append(
                    _make_observed_file(
                        target_path,
                        target_path.name,
                        role="projector",
                        info=st[0] if st else None,
                        hash_cache=hash_cache,
                        verify=True,
                        allow_within_root=directory,
                    )
                )
        else:
            fmt = "safetensors" if target_path.suffix.lower() == ".safetensors" else "custom"
            manifest_name = manifest_name or target_path.stem
            st = _stat_file_safely(target_path, resolved_root=directory)
            observed.append(
                _make_observed_file(
                    target_path,
                    target_path.name,
                    role="weights",
                    info=st[0] if st else None,
                    hash_cache=hash_cache,
                    verify=True,
                    allow_within_root=directory,
                )
            )
    elif target_path.is_dir():
        directory = target_path
        candidates = _scan_directory(
            directory,
            root_label=str(directory),
            resolved_root=directory,
            hash_cache=hash_cache,
            verify=True,
            now=now,
        )
        if len(candidates) == 1:
            cand = candidates[0]
            fmt = cand.format
            manifest_name = manifest_name or cand.name
            observed = list(cand.files)
        elif len(candidates) > 1:
            raise ValueError(
                f"directory {directory} contains multiple artifact sets "
                f"({', '.join(c.name for c in candidates)}); specify a single file or subdirectory"
            )
        else:
            # Generic directory fallback: hash all regular non-sidecar files.
            manifest_name = manifest_name or directory.name
            for child in sorted(directory.iterdir(), key=lambda p: p.name):
                if child.name in SIDECAR_FILENAMES or child.name.endswith(SIDECAR_SUFFIX):
                    continue
                st = _stat_file_safely(child, resolved_root=directory)
                if st is None:
                    continue
                observed.append(
                    _make_observed_file(
                        child,
                        child.name,
                        role="file",
                        info=st[0],
                        hash_cache=hash_cache,
                        verify=True,
                        allow_within_root=directory,
                    )
                )
    else:
        raise ValueError(f"target is not a regular file or directory: {target_path}")

    missing = [f.filename for f in observed if not f.present]
    if missing:
        raise FileNotFoundError(f"cannot create manifest with missing file(s): {missing}")
    if not observed:
        raise ValueError(f"no regular files found at {target_path}")

    git_search = Path(git_dir).expanduser().resolve() if git_dir is not None else directory
    commit, repo = _detect_git_provenance(git_search)
    provenance: dict[str, Any] = {}
    if commit:
        provenance["git_commit"] = commit
    if repo:
        provenance["git_repo"] = repo
    if base_model:
        provenance["base_model"] = base_model
    if recipe:
        provenance["recipe"] = recipe
    if extra:
        for k, v in extra.items():
            if k not in provenance:
                provenance[k] = v
    provenance = clean_provenance(provenance)

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "name": manifest_name or directory.name,
        "format": fmt,
        "set_digest": files_generation(observed),
        "files": [
            {
                "filename": f.filename,
                "role": f.role,
                "size_bytes": f.size_bytes,
                "sha256": f.sha256,
            }
            for f in observed
        ],
    }
    if provenance:
        manifest["provenance"] = provenance

    sidecar_path: Path | None = None
    if write_sidecar:
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", manifest["name"]).strip(".-") or "weights"
        sidecar_path = directory / f"{safe_stem}{SIDECAR_SUFFIX}"
        securefs.atomic_write_text(
            sidecar_path,
            json.dumps(manifest, indent=2, sort_keys=False) + "\n",
            mode=0o644,
        )
    return manifest, sidecar_path


# ---------------------------------------------------------------------------
# Per-directory recognizers (sidecars, GGUF, LoRA, safetensors)
# ---------------------------------------------------------------------------


def _is_safe_rel_filename(name: str) -> bool:
    if not name or "\x00" in name or name.startswith(("/", "\\")):
        return False
    parts = Path(name).parts
    return bool(parts) and all(p not in ("", ".", "..") for p in parts)


def _evaluate_manifest_in_dir(
    directory: Path,
    manifest: Mapping[str, Any],
    *,
    manifest_path: str | None,
    root_label: str,
    resolved_root: Path,
    hash_cache: dict[str, str],
    verify: bool,
    now: float,
) -> tuple[WeightCandidate, set[str]]:
    """Match a sidecar manifest against files in ``directory``."""
    raw_files = manifest.get("files") or ()
    observed: list[ObservedFile] = []
    missing: list[str] = []
    claimed: set[str] = set()
    notes: list[str] = []

    for item in raw_files:
        if not isinstance(item, Mapping):
            continue
        filename = item.get("filename")
        if not isinstance(filename, str) or not _is_safe_rel_filename(filename):
            continue
        claimed.add(filename)
        role = str(item.get("role") or "weights")
        expected_size = item.get("size_bytes")
        expected_sha = item.get("sha256")
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
            expected_sha = None
        fpath = directory / filename
        st = _stat_file_safely(fpath, resolved_root=resolved_root)
        if st is None:
            missing.append(filename)
            observed.append(
                ObservedFile(
                    path=str(fpath),
                    filename=filename,
                    role=role,
                    present=False,
                    verification="missing",
                )
            )
            continue
        info, _real = st
        obs = _make_observed_file(
            fpath,
            filename,
            role=role,
            info=info,
            hash_cache=hash_cache,
            verify=verify,
            allow_within_root=resolved_root,
        )
        verification = obs.verification
        if isinstance(expected_size, int) and obs.size_bytes != expected_size:
            verification = "mismatch"
            notes.append(
                f"{filename}: size changed ({obs.size_bytes} != manifest {expected_size})"
            )
        elif expected_sha is not None and obs.sha256 is not None:
            if obs.sha256 != expected_sha:
                verification = "mismatch"
                notes.append(f"{filename}: sha256 mismatch against manifest")
            elif verification == "stat_matched":
                verification = "stat_matched"
            else:
                verification = "verified"
        obs = ObservedFile(
            path=obs.path,
            filename=obs.filename,
            role=obs.role,
            size_bytes=obs.size_bytes,
            dev=obs.dev,
            ino=obs.ino,
            mtime_ns=obs.mtime_ns,
            ctime_ns=obs.ctime_ns,
            sha256=obs.sha256,
            present=obs.present,
            verification=verification,
        )
        observed.append(obs)

    complete = not missing and bool(observed)
    ver = _aggregate_verification(observed, complete=complete)
    set_digest = files_generation(observed) if complete else None
    fmt = str(manifest.get("format") or "manifest")
    name = str(manifest.get("name") or directory.name)
    total_bytes = sum(f.size_bytes or 0 for f in observed if f.present)
    cand = WeightCandidate(
        id=_candidate_id(directory, name, fmt, set_digest),
        name=name,
        format=fmt,
        root=root_label,
        directory=str(directory),
        files=tuple(observed),
        missing_files=tuple(missing),
        complete=complete,
        verification=ver,
        total_bytes=total_bytes,
        set_digest=set_digest,
        provenance=_provenance_from_manifest(manifest, manifest_path),
        last_seen=now,
        stale=False,
        notes=tuple(notes),
    )
    return cand, claimed


def _safetensors_shard_files(filename: str) -> tuple[str, ...] | None:
    m = _SAFETENSORS_SHARD_RE.match(filename)
    if m is None:
        return None
    index, total = int(m["index"]), int(m["total"])
    if total < 1 or not 1 <= index <= total:
        return None
    return tuple(f"{m['prefix']}-{i:05d}-of-{total:05d}.safetensors" for i in range(1, total + 1))


def _scan_directory(
    directory: Path,
    *,
    root_label: str,
    resolved_root: Path,
    hash_cache: dict[str, str],
    verify: bool,
    now: float,
) -> list[WeightCandidate]:
    """Recognize all weight artifact sets within one directory without splicing across sets."""
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        raise

    # Stat regular files once per directory.
    reg_files: dict[str, tuple[Path, os.stat_result]] = {}
    for child in entries:
        st = _stat_file_safely(child, resolved_root=resolved_root)
        if st is not None:
            reg_files[child.name] = (child, st[0])

    candidates: list[WeightCandidate] = []
    claimed: set[str] = set()
    hf_prov = _infer_hf_provenance(directory)
    dir_display_name = (
        hf_prov.repo
        if hf_prov.kind == "hf" and hf_prov.repo and directory.name == hf_prov.commit
        else directory.name
    )

    # 1. Optional sidecar manifests.
    for fname in sorted(reg_files):
        if fname in SIDECAR_FILENAMES or fname.endswith(SIDECAR_SUFFIX):
            fpath = reg_files[fname][0]
            parsed = _read_json_file(fpath)
            if parsed is None or not isinstance(parsed.get("files"), list):
                continue
            cand, used = _evaluate_manifest_in_dir(
                directory,
                parsed,
                manifest_path=str(fpath),
                root_label=root_label,
                resolved_root=resolved_root,
                hash_cache=hash_cache,
                verify=verify,
                now=now,
            )
            candidates.append(cand)
            claimed.update(used)
            claimed.add(fname)

    # 2. GGUF weights (single and split-shard sets) & vision projectors.
    seen_gguf_groups: set[tuple[str, ...]] = set()
    for fname in sorted(reg_files):
        if fname in claimed or not fname.lower().endswith(".gguf"):
            continue
        fpath, info = reg_files[fname]
        if not is_model_weights(fname):
            # Vision projector (mmproj) — keep visible as its own artifact!
            obs = _make_observed_file(
                fpath,
                fname,
                role="projector",
                info=info,
                hash_cache=hash_cache,
                verify=verify,
                allow_within_root=resolved_root,
            )
            set_digest = files_generation((obs,))
            candidates.append(
                WeightCandidate(
                    id=_candidate_id(directory, fpath.stem, "gguf_projector", set_digest),
                    name=fpath.stem,
                    format="gguf_projector",
                    root=root_label,
                    directory=str(directory),
                    files=(obs,),
                    complete=True,
                    verification=obs.verification,
                    total_bytes=obs.size_bytes or 0,
                    set_digest=set_digest,
                    provenance=hf_prov,
                    last_seen=now,
                )
            )
            claimed.add(fname)
            continue

        try:
            shards = gguf_shard_files(fname)
        except ValueError:
            shards = (fname,)
        if shards in seen_gguf_groups:
            continue
        seen_gguf_groups.add(shards)

        obs_list: list[ObservedFile] = []
        missing: list[str] = []
        for shard_name in shards:
            claimed.add(shard_name)
            sp = directory / shard_name
            if shard_name in reg_files:
                obs_list.append(
                    _make_observed_file(
                        sp,
                        shard_name,
                        role="weights",
                        info=reg_files[shard_name][1],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                )
            else:
                missing.append(shard_name)
                obs_list.append(
                    ObservedFile(
                        path=str(sp),
                        filename=shard_name,
                        role="weights",
                        present=False,
                        verification="missing",
                    )
                )

        complete = not missing
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", Path(shards[0]).stem)
        set_digest = files_generation(obs_list) if complete else None
        ver = _aggregate_verification(obs_list, complete=complete)
        notes = (
            (f"incomplete split GGUF: missing {', '.join(missing)}",)
            if missing
            else ()
        )
        candidates.append(
            WeightCandidate(
                id=_candidate_id(directory, stem, "gguf", set_digest),
                name=stem,
                format="gguf",
                root=root_label,
                directory=str(directory),
                files=tuple(obs_list),
                missing_files=tuple(missing),
                complete=complete,
                verification=ver,
                total_bytes=sum(f.size_bytes or 0 for f in obs_list if f.present),
                set_digest=set_digest,
                provenance=hf_prov,
                last_seen=now,
                notes=notes,
            )
        )

    # 3. LoRA adapter directories (`adapter_config.json` + adapter weights).
    if "adapter_config.json" in reg_files and "adapter_config.json" not in claimed:
        adapter_weights = [
            f for f in sorted(reg_files)
            if f not in claimed and (f.endswith(".safetensors") or f == "adapter_model.bin")
        ]
        if adapter_weights:
            adapter_cfg = _read_json_file(reg_files["adapter_config.json"][0]) or {}
            base_model = adapter_cfg.get("base_model_name_or_path")
            prov = ProvenanceRecord(
                kind=hf_prov.kind,
                repo=hf_prov.repo,
                commit=hf_prov.commit,
                base_model=base_model if isinstance(base_model, str) and base_model else None,
            )
            obs_list = []
            for wf in adapter_weights:
                claimed.add(wf)
                obs_list.append(
                    _make_observed_file(
                        reg_files[wf][0],
                        wf,
                        role="adapter",
                        info=reg_files[wf][1],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                )
            claimed.add("adapter_config.json")
            obs_list.append(
                _make_observed_file(
                    reg_files["adapter_config.json"][0],
                    "adapter_config.json",
                    role="config",
                    info=reg_files["adapter_config.json"][1],
                    hash_cache=hash_cache,
                    verify=verify,
                    allow_within_root=resolved_root,
                )
            )
            set_digest = files_generation(obs_list)
            candidates.append(
                WeightCandidate(
                    id=_candidate_id(directory, dir_display_name, "lora_adapter", set_digest),
                    name=dir_display_name,
                    format="lora_adapter",
                    root=root_label,
                    directory=str(directory),
                    files=tuple(obs_list),
                    complete=True,
                    verification=_aggregate_verification(obs_list, complete=True),
                    total_bytes=sum(f.size_bytes or 0 for f in obs_list if f.present),
                    set_digest=set_digest,
                    provenance=prov,
                    last_seen=now,
                )
            )

    # 4. Indexed safetensors (`*.safetensors.index.json`).
    index_files = [
        f for f in sorted(reg_files)
        if f not in claimed and f.endswith(".safetensors.index.json")
    ]
    for idx_name in index_files:
        parsed = _read_json_file(reg_files[idx_name][0])
        weight_map = parsed.get("weight_map") if isinstance(parsed, dict) else None
        if not isinstance(weight_map, Mapping) or not weight_map:
            continue
        shard_names = sorted({
            v for v in weight_map.values()
            if isinstance(v, str) and _is_safe_rel_filename(v)
        })
        if not shard_names:
            continue
        obs_list = []
        missing = []
        for sname in shard_names:
            claimed.add(sname)
            sp = directory / sname
            if sname in reg_files:
                obs_list.append(
                    _make_observed_file(
                        sp,
                        sname,
                        role="weights",
                        info=reg_files[sname][1],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                )
            else:
                st = _stat_file_safely(sp, resolved_root=resolved_root)
                if st is not None:
                    obs_list.append(
                        _make_observed_file(
                            sp,
                            sname,
                            role="weights",
                            info=st[0],
                            hash_cache=hash_cache,
                            verify=verify,
                            allow_within_root=resolved_root,
                        )
                    )
                else:
                    missing.append(sname)
                    obs_list.append(
                        ObservedFile(
                            path=str(sp),
                            filename=sname,
                            role="weights",
                            present=False,
                            verification="missing",
                        )
                    )
        claimed.add(idx_name)
        obs_list.append(
            _make_observed_file(
                reg_files[idx_name][0],
                idx_name,
                role="index",
                info=reg_files[idx_name][1],
                hash_cache=hash_cache,
                verify=verify,
                allow_within_root=resolved_root,
            )
        )
        for aux_name in sorted(reg_files):
            if aux_name in claimed:
                continue
            if aux_name in _AUX_CONFIG_FILES:
                claimed.add(aux_name)
                obs_list.append(
                    _make_observed_file(
                        reg_files[aux_name][0],
                        aux_name,
                        role="config",
                        info=reg_files[aux_name][1],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                )
            elif aux_name in _AUX_TOKENIZER_FILES:
                claimed.add(aux_name)
                obs_list.append(
                    _make_observed_file(
                        reg_files[aux_name][0],
                        aux_name,
                        role="tokenizer",
                        info=reg_files[aux_name][1],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                )
        complete = not missing
        set_digest = files_generation(obs_list) if complete else None
        notes = (
            (f"incomplete indexed safetensors: missing {', '.join(missing)}",)
            if missing
            else ()
        )
        candidates.append(
            WeightCandidate(
                id=_candidate_id(directory, dir_display_name, "safetensors", set_digest),
                name=dir_display_name,
                format="safetensors",
                root=root_label,
                directory=str(directory),
                files=tuple(obs_list),
                missing_files=tuple(missing),
                complete=complete,
                verification=_aggregate_verification(obs_list, complete=complete),
                total_bytes=sum(f.size_bytes or 0 for f in obs_list if f.present),
                set_digest=set_digest,
                provenance=hf_prov,
                last_seen=now,
                notes=notes,
            )
        )

    # 5. Unindexed safetensors (split shards, single model dir, or standalone files).
    remaining_st = [
        f for f in sorted(reg_files)
        if f not in claimed and f.lower().endswith(".safetensors")
    ]
    seen_st_groups: set[tuple[str, ...]] = set()
    has_dir_config = any(c in reg_files and c not in claimed for c in _AUX_CONFIG_FILES)
    if remaining_st and has_dir_config and len(remaining_st) == 1 and _safetensors_shard_files(remaining_st[0]) is None:
        wf = remaining_st[0]
        claimed.add(wf)
        obs_list = [
            _make_observed_file(
                reg_files[wf][0],
                wf,
                role="weights",
                info=reg_files[wf][1],
                hash_cache=hash_cache,
                verify=verify,
                allow_within_root=resolved_root,
            )
        ]
        for aux_name in sorted(reg_files):
            if aux_name in claimed:
                continue
            if aux_name in _AUX_CONFIG_FILES:
                claimed.add(aux_name)
                obs_list.append(
                    _make_observed_file(
                        reg_files[aux_name][0],
                        aux_name,
                        role="config",
                        info=reg_files[aux_name][1],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                )
            elif aux_name in _AUX_TOKENIZER_FILES:
                claimed.add(aux_name)
                obs_list.append(
                    _make_observed_file(
                        reg_files[aux_name][0],
                        aux_name,
                        role="tokenizer",
                        info=reg_files[aux_name][1],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                )
        set_digest = files_generation(obs_list)
        candidates.append(
            WeightCandidate(
                id=_candidate_id(directory, dir_display_name, "safetensors", set_digest),
                name=dir_display_name,
                format="safetensors",
                root=root_label,
                directory=str(directory),
                files=tuple(obs_list),
                complete=True,
                verification=_aggregate_verification(obs_list, complete=True),
                total_bytes=sum(f.size_bytes or 0 for f in obs_list if f.present),
                set_digest=set_digest,
                provenance=hf_prov,
                last_seen=now,
            )
        )
    else:
        for fname in remaining_st:
            if fname in claimed:
                continue
            shards = _safetensors_shard_files(fname) or (fname,)
            if shards in seen_st_groups:
                continue
            seen_st_groups.add(shards)
            obs_list = []
            missing = []
            for sname in shards:
                claimed.add(sname)
                sp = directory / sname
                if sname in reg_files:
                    obs_list.append(
                        _make_observed_file(
                            sp,
                            sname,
                            role="weights",
                            info=reg_files[sname][1],
                            hash_cache=hash_cache,
                            verify=verify,
                            allow_within_root=resolved_root,
                        )
                    )
                else:
                    missing.append(sname)
                    obs_list.append(
                        ObservedFile(
                            path=str(sp),
                            filename=sname,
                            role="weights",
                            present=False,
                            verification="missing",
                        )
                    )
            complete = not missing
            stem = re.sub(r"-\d{5}-of-\d{5}$", "", Path(shards[0]).stem)
            set_digest = files_generation(obs_list) if complete else None
            candidates.append(
                WeightCandidate(
                    id=_candidate_id(directory, stem, "safetensors", set_digest),
                    name=stem,
                    format="safetensors",
                    root=root_label,
                    directory=str(directory),
                    files=tuple(obs_list),
                    missing_files=tuple(missing),
                    complete=complete,
                    verification=_aggregate_verification(obs_list, complete=complete),
                    total_bytes=sum(f.size_bytes or 0 for f in obs_list if f.present),
                    set_digest=set_digest,
                    provenance=hf_prov,
                    last_seen=now,
                    notes=(
                        (f"incomplete split safetensors: missing {', '.join(missing)}",)
                        if missing
                        else ()
                    ),
                )
            )

    return candidates


# ---------------------------------------------------------------------------
# Pluggable inventory adapters (filesystem, Ollama, custom stores)
# ---------------------------------------------------------------------------


@runtime_checkable
class WeightAdapter(Protocol):
    """Pluggable read-only adapter that discovers weights inside a root."""

    name: str

    def can_handle(self, resolved_root: Path) -> bool:
        """Return True if this adapter recognizes ``resolved_root``'s layout."""
        ...

    def scan(
        self,
        resolved_root: Path,
        *,
        root_label: str,
        hash_cache: dict[str, str],
        verify: bool,
        now: float,
        visited_dirs: set[tuple[int, int]],
    ) -> tuple[list[WeightCandidate], set[str], list[str]]:
        """Return ``(candidates, scanned_dirs, errors)`` for ``resolved_root``."""
        ...


class OllamaAdapter:
    """Read-only adapter for Ollama's on-disk OCI blob store (no Ollama daemon).

    Recognizes roots containing ``manifests/`` and ``blobs/`` (e.g.
    ``~/.ollama/models`` or ``/usr/share/ollama/.ollama/models``). Each
    manifest under ``manifests/<registry>/<namespace>/<model>/<tag>`` points
    to content-addressed files in ``blobs/sha256-<hex>``.
    """

    name = "ollama"

    _MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
    _PROJECTOR_MEDIA_TYPE = "application/vnd.ollama.image.projector"

    def can_handle(self, resolved_root: Path) -> bool:
        return (resolved_root / "manifests").is_dir() and (resolved_root / "blobs").is_dir()

    def scan(
        self,
        resolved_root: Path,
        *,
        root_label: str,
        hash_cache: dict[str, str],
        verify: bool,
        now: float,
        visited_dirs: set[tuple[int, int]],
    ) -> tuple[list[WeightCandidate], set[str], list[str]]:
        manifests_dir = resolved_root / "manifests"
        blobs_dir = resolved_root / "blobs"
        candidates: list[WeightCandidate] = []
        scanned_dirs: set[str] = {str(resolved_root), str(blobs_dir)}
        errors: list[str] = []

        def _on_err(err: OSError) -> None:
            errors.append(str(err))

        for dirpath, dirnames, filenames in os.walk(
            manifests_dir, followlinks=False, onerror=_on_err,
        ):
            cur_dir = Path(dirpath)
            try:
                dinfo = cur_dir.lstat()
            except OSError as exc:
                errors.append(f"{cur_dir}: {exc}")
                dirnames[:] = []
                continue
            dir_key = (int(dinfo.st_dev), int(dinfo.st_ino))
            if dir_key in visited_dirs:
                dirnames[:] = []
                continue
            visited_dirs.add(dir_key)
            dirnames.sort()
            scanned_dirs.add(str(cur_dir))

            for fname in sorted(filenames):
                mpath = cur_dir / fname
                parsed = _read_json_file(mpath)
                if parsed is None:
                    continue
                layers = parsed.get("layers")
                if not isinstance(layers, list) or not layers:
                    continue

                rel_parts = mpath.relative_to(manifests_dir).parts
                if len(rel_parts) >= 2:
                    model_ref = "/".join(rel_parts[:-1]) + ":" + rel_parts[-1]
                    display_name = f"{rel_parts[-2]}:{rel_parts[-1]}"
                else:
                    model_ref = fname
                    display_name = fname

                obs_list: list[ObservedFile] = []
                missing: list[str] = []
                notes: list[str] = []
                extra_meta: dict[str, Any] = {"adapter": "ollama", "ollama_ref": model_ref}

                for layer in layers:
                    if not isinstance(layer, Mapping):
                        continue
                    media = str(layer.get("mediaType") or "")
                    digest_raw = layer.get("digest")
                    if not isinstance(digest_raw, str) or not digest_raw.startswith("sha256:"):
                        continue
                    hex_digest = digest_raw[len("sha256:"):].lower()
                    if not _SHA256_RE.fullmatch(hex_digest):
                        continue

                    if media == self._MODEL_MEDIA_TYPE:
                        role = "weights"
                    elif media == self._PROJECTOR_MEDIA_TYPE:
                        role = "projector"
                    else:
                        continue

                    blob_name = f"sha256-{hex_digest}"
                    blob_path = blobs_dir / blob_name
                    expected_size = layer.get("size")
                    st = _stat_file_safely(blob_path, resolved_root=resolved_root)
                    if st is None:
                        missing.append(blob_name)
                        obs_list.append(
                            ObservedFile(
                                path=str(blob_path),
                                filename=blob_name,
                                role=role,
                                present=False,
                                verification="missing",
                            )
                        )
                        continue

                    obs = _make_observed_file(
                        blob_path,
                        blob_name,
                        role=role,
                        info=st[0],
                        hash_cache=hash_cache,
                        verify=verify,
                        allow_within_root=resolved_root,
                    )
                    ver = obs.verification
                    if isinstance(expected_size, int) and obs.size_bytes != expected_size:
                        ver = "mismatch"
                        notes.append(
                            f"{blob_name}: size changed ({obs.size_bytes} != manifest {expected_size})"
                        )
                    elif obs.sha256 is not None:
                        if obs.sha256 != hex_digest:
                            ver = "mismatch"
                            notes.append(f"{blob_name}: sha256 mismatch against Ollama manifest")
                        elif verify:
                            ver = "verified"
                    obs_list.append(
                        ObservedFile(
                            path=obs.path,
                            filename=obs.filename,
                            role=obs.role,
                            size_bytes=obs.size_bytes,
                            dev=obs.dev,
                            ino=obs.ino,
                            mtime_ns=obs.mtime_ns,
                            ctime_ns=obs.ctime_ns,
                            sha256=obs.sha256 or (hex_digest if ver != "mismatch" and not verify else obs.sha256),
                            present=obs.present,
                            verification=ver,
                        )
                    )

                if not obs_list:
                    continue

                complete = not missing
                set_digest = files_generation(obs_list) if complete else None
                cfg = parsed.get("config")
                cfg_digest = (
                    cfg.get("digest")
                    if isinstance(cfg, Mapping) and isinstance(cfg.get("digest"), str)
                    else None
                )
                prov = ProvenanceRecord(
                    kind="ollama",
                    repo=model_ref,
                    commit=cfg_digest,
                    manifest_path=str(mpath),
                    extra=extra_meta,
                )
                candidates.append(
                    WeightCandidate(
                        id=_candidate_id(blobs_dir, display_name, "gguf", set_digest),
                        name=display_name,
                        format="gguf",
                        root=root_label,
                        directory=str(blobs_dir),
                        files=tuple(obs_list),
                        missing_files=tuple(missing),
                        complete=complete,
                        verification=_aggregate_verification(obs_list, complete=complete),
                        total_bytes=sum(f.size_bytes or 0 for f in obs_list if f.present),
                        set_digest=set_digest,
                        provenance=prov,
                        last_seen=now,
                        notes=tuple(notes),
                    )
                )

        return candidates, scanned_dirs, errors


class FilesystemAdapter:
    """Default recursive Linux filesystem adapter (sidecars, GGUF, safetensors, LoRA, HF)."""

    name = "filesystem"

    def can_handle(self, resolved_root: Path) -> bool:
        return True

    def scan(
        self,
        resolved_root: Path,
        *,
        root_label: str,
        hash_cache: dict[str, str],
        verify: bool,
        now: float,
        visited_dirs: set[tuple[int, int]],
    ) -> tuple[list[WeightCandidate], set[str], list[str]]:
        walk_errors: list[str] = []
        root_candidates: list[WeightCandidate] = []
        scanned_dirs: set[str] = set()

        def _on_walk_error(err: OSError) -> None:
            walk_errors.append(str(err))

        for dirpath, dirnames, _filenames in os.walk(
            resolved_root, followlinks=False, onerror=_on_walk_error,
        ):
            cur_dir = Path(dirpath)
            try:
                dinfo = cur_dir.lstat()
            except OSError as exc:
                walk_errors.append(f"{cur_dir}: {exc}")
                dirnames[:] = []
                continue
            dir_key = (int(dinfo.st_dev), int(dinfo.st_ino))
            if dir_key in visited_dirs:
                dirnames[:] = []
                continue
            visited_dirs.add(dir_key)
            dirnames[:] = sorted(d for d in dirnames if d not in (".git", ".no_exist"))
            try:
                found = _scan_directory(
                    cur_dir,
                    root_label=root_label,
                    resolved_root=resolved_root,
                    hash_cache=hash_cache,
                    verify=verify,
                    now=now,
                )
                scanned_dirs.add(str(cur_dir))
                root_candidates.extend(found)
            except OSError as exc:
                walk_errors.append(f"{cur_dir}: {exc}")

        return root_candidates, scanned_dirs, walk_errors


_ADAPTERS: list[WeightAdapter] = [OllamaAdapter(), FilesystemAdapter()]


def register_adapter(adapter: WeightAdapter, *, prepend: bool = True) -> None:
    """Register a custom read-only weight adapter (replaces any same-named adapter)."""
    _ADAPTERS[:] = [a for a in _ADAPTERS if a.name != adapter.name]
    if prepend:
        _ADAPTERS.insert(0, adapter)
    else:
        _ADAPTERS.append(adapter)


def registered_adapters() -> tuple[WeightAdapter, ...]:
    """Return active adapters in dispatch order."""
    return tuple(_ADAPTERS)


def _select_adapter(resolved_root: Path) -> WeightAdapter:
    for adapter in _ADAPTERS:
        if adapter.can_handle(resolved_root):
            return adapter
    return FilesystemAdapter()


def record_verified_hashes(
    files: Sequence[Mapping[str, Any]],
    *,
    local_dir: Path | None = None,
    cache_path: Path | None = None,
) -> int:
    """Seed the stat-keyed SHA-256 cache from a pull receipt so future scans stay instant."""
    target_cache = default_cache_path() if cache_path is None else cache_path
    cache = _load_cache(target_cache)
    hash_cache: dict[str, str] = cache["hash_cache"]
    recorded = 0
    for item in files:
        if not isinstance(item, Mapping):
            continue
        sha = item.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            continue
        raw_path = item.get("path")
        fpath: Path | None = None
        if local_dir is not None and isinstance(item.get("filename"), str):
            candidate = local_dir / item["filename"]
            if candidate.exists():
                fpath = candidate
        if fpath is None and isinstance(raw_path, str):
            fpath = Path(raw_path)
        if fpath is None:
            continue
        try:
            info = fpath.stat()
        except OSError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        stat_key = (
            f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"
        )
        hash_cache[stat_key] = sha
        recorded += 1
    if recorded:
        _save_cache(target_cache, cache)
    return recorded


# ---------------------------------------------------------------------------
# Scanning, caching & querying
# ---------------------------------------------------------------------------


def _mark_stale(
    candidates: Iterable[WeightCandidate],
    reason: str,
) -> list[WeightCandidate]:
    out: list[WeightCandidate] = []
    for c in candidates:
        notes = c.notes if reason in c.notes else (*c.notes, reason)
        out.append(
            WeightCandidate(
                id=c.id,
                name=c.name,
                format=c.format,
                root=c.root,
                directory=c.directory,
                files=c.files,
                missing_files=c.missing_files,
                complete=c.complete,
                verification=c.verification,
                total_bytes=c.total_bytes,
                set_digest=c.set_digest,
                provenance=c.provenance,
                last_seen=c.last_seen,
                stale=True,
                notes=notes,
            )
        )
    return out


def _cached_candidates_for_root(
    cached_root: Mapping[str, Any] | None,
) -> list[WeightCandidate]:
    if not isinstance(cached_root, Mapping):
        return []
    raw = cached_root.get("candidates")
    if not isinstance(raw, list):
        return []
    out: list[WeightCandidate] = []
    for item in raw:
        if isinstance(item, Mapping):
            try:
                out.append(WeightCandidate.from_dict(item))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def scan_roots(
    roots: str | Sequence[str | Path] | None = None,
    *,
    cache_path: Path | None = None,
    verify: bool = False,
    refresh: bool = True,
) -> InventorySnapshot:
    """Scan one or more recursive roots, updating and consulting ``cache_path``."""
    root_paths = (
        configured_weight_roots() if roots is None else parse_weight_roots(roots)
    )
    now = time.time()
    cache = _load_cache(cache_path)
    cached_roots: dict[str, Any] = cache["roots"]
    hash_cache: dict[str, str] = cache["hash_cache"]

    statuses: list[RootStatus] = []
    all_candidates: list[WeightCandidate] = []
    visited_dirs: set[tuple[int, int]] = set()
    cache_dirty = False

    for root in root_paths:
        root_key = str(root)
        prev = cached_roots.get(root_key) if isinstance(cached_roots.get(root_key), Mapping) else None
        prev_candidates = _cached_candidates_for_root(prev)

        if not refresh and prev is not None:
            prev_status_raw = prev.get("status")
            if isinstance(prev_status_raw, Mapping):
                statuses.append(RootStatus.from_dict(prev_status_raw))
            else:
                statuses.append(
                    RootStatus(
                        configured_path=root_key,
                        resolved_path=prev.get("resolved_path"),
                        status="ok",
                        dev=prev.get("dev"),
                        is_mount=prev.get("is_mount"),
                        scanned_at=float(prev.get("scanned_at", 0.0)),
                        candidate_count=len(prev_candidates),
                    )
                )
            all_candidates.extend(prev_candidates)
            continue

        # Resolve the explicitly configured root (symlinks at root level are allowed).
        try:
            resolved = root.resolve(strict=True)
            rstat = resolved.stat()
        except FileNotFoundError as exc:
            reason = f"root unavailable (missing): {root_key}"
            stale = _mark_stale(prev_candidates, reason)
            statuses.append(
                RootStatus(
                    configured_path=root_key,
                    resolved_path=prev.get("resolved_path") if prev else None,
                    status="missing",
                    scanned_at=now,
                    error=str(exc),
                    candidate_count=len(stale),
                )
            )
            all_candidates.extend(stale)
            continue
        except PermissionError as exc:
            reason = f"root permission denied: {root_key}"
            stale = _mark_stale(prev_candidates, reason)
            statuses.append(
                RootStatus(
                    configured_path=root_key,
                    resolved_path=prev.get("resolved_path") if prev else None,
                    status="permission_denied",
                    scanned_at=now,
                    error=str(exc),
                    candidate_count=len(stale),
                )
            )
            all_candidates.extend(stale)
            continue
        except OSError as exc:
            reason = f"root unavailable: {root_key} ({exc})"
            stale = _mark_stale(prev_candidates, reason)
            statuses.append(
                RootStatus(
                    configured_path=root_key,
                    resolved_path=prev.get("resolved_path") if prev else None,
                    status="unavailable",
                    scanned_at=now,
                    error=str(exc),
                    candidate_count=len(stale),
                )
            )
            all_candidates.extend(stale)
            continue

        if not stat.S_ISDIR(rstat.st_mode):
            reason = f"root is not a directory: {resolved}"
            stale = _mark_stale(prev_candidates, reason)
            statuses.append(
                RootStatus(
                    configured_path=root_key,
                    resolved_path=str(resolved),
                    status="unavailable",
                    dev=int(rstat.st_dev),
                    is_mount=os.path.ismount(resolved),
                    scanned_at=now,
                    error=reason,
                    candidate_count=len(stale),
                )
            )
            all_candidates.extend(stale)
            continue

        cur_dev = int(rstat.st_dev)
        cur_is_mount = bool(os.path.ismount(resolved))

        # Linux unmounted-mountpoint guard: an unmounted mountpoint often
        # remains as an empty directory on the parent filesystem (different st_dev).
        # Never treat that as a clean deletion of every weight on the drive.
        try:
            top_entries = list(os.scandir(resolved))
        except PermissionError as exc:
            reason = f"root permission denied: {resolved}"
            stale = _mark_stale(prev_candidates, reason)
            statuses.append(
                RootStatus(
                    configured_path=root_key,
                    resolved_path=str(resolved),
                    status="permission_denied",
                    dev=cur_dev,
                    is_mount=cur_is_mount,
                    scanned_at=now,
                    error=str(exc),
                    candidate_count=len(stale),
                )
            )
            all_candidates.extend(stale)
            continue
        except OSError as exc:
            reason = f"root unreadable: {resolved} ({exc})"
            stale = _mark_stale(prev_candidates, reason)
            statuses.append(
                RootStatus(
                    configured_path=root_key,
                    resolved_path=str(resolved),
                    status="unavailable",
                    dev=cur_dev,
                    is_mount=cur_is_mount,
                    scanned_at=now,
                    error=str(exc),
                    candidate_count=len(stale),
                )
            )
            all_candidates.extend(stale)
            continue

        if (
            not top_entries
            and prev is not None
            and prev.get("dev") is not None
            and int(prev["dev"]) != cur_dev
            and (prev.get("is_mount") or prev_candidates)
        ):
            reason = (
                f"root device changed ({prev['dev']} -> {cur_dev}) and directory is empty "
                "(likely unmounted); retaining last-known entries"
            )
            stale = _mark_stale(prev_candidates, reason)
            statuses.append(
                RootStatus(
                    configured_path=root_key,
                    resolved_path=str(resolved),
                    status="unmounted",
                    dev=cur_dev,
                    is_mount=cur_is_mount,
                    scanned_at=now,
                    error=reason,
                    candidate_count=len(stale),
                )
            )
            all_candidates.extend(stale)
            continue

        # Dispatch to the matching read-only adapter (e.g. OllamaAdapter, FilesystemAdapter).
        adapter = _select_adapter(resolved)
        root_candidates, scanned_dirs, walk_errors = adapter.scan(
            resolved,
            root_label=root_key,
            hash_cache=hash_cache,
            verify=verify,
            now=now,
            visited_dirs=visited_dirs,
        )

        if walk_errors:
            # Retain cached entries from any directories we could not scan.
            retained = _mark_stale(
                (c for c in prev_candidates if c.directory not in scanned_dirs),
                f"scan interrupted in root {root_key}; retaining last-known entry",
            )
            merged = root_candidates + retained
            status_obj = RootStatus(
                configured_path=root_key,
                resolved_path=str(resolved),
                status="interrupted",
                dev=cur_dev,
                is_mount=cur_is_mount,
                scanned_at=now,
                error="; ".join(walk_errors[:3]),
                candidate_count=len(merged),
            )
            statuses.append(status_obj)
            all_candidates.extend(merged)
            # Do not overwrite cache cleanly when interrupted, but keep newly hashed digests.
            if verify:
                cache_dirty = True
            continue

        status_obj = RootStatus(
            configured_path=root_key,
            resolved_path=str(resolved),
            status="ok",
            dev=cur_dev,
            is_mount=cur_is_mount,
            scanned_at=now,
            candidate_count=len(root_candidates),
        )
        statuses.append(status_obj)
        all_candidates.extend(root_candidates)
        cached_roots[root_key] = {
            "resolved_path": str(resolved),
            "dev": cur_dev,
            "is_mount": cur_is_mount,
            "scanned_at": now,
            "status": status_obj.to_dict(),
            "candidates": [c.to_dict() for c in root_candidates],
        }
        cache_dirty = True

    if cache_dirty:
        _save_cache(cache_path, cache)

    return InventorySnapshot(
        roots=tuple(statuses),
        candidates=tuple(all_candidates),
        scanned_at=now,
    )


def verify_candidate(
    candidate: WeightCandidate,
    *,
    expected_files: Sequence[Mapping[str, Any]] | None = None,
    cache_path: Path | None = None,
    force_hash: bool = True,
) -> WeightCandidate:
    """Recheck every file in ``candidate`` on disk and optionally compare against a receipt."""
    cache = _load_cache(cache_path)
    hash_cache: dict[str, str] = cache["hash_cache"]
    expected_by_name: dict[str, Mapping[str, Any]] = {}
    if expected_files:
        for item in expected_files:
            fn = item.get("filename")
            if isinstance(fn, str):
                expected_by_name[fn] = item

    directory = Path(candidate.directory)
    resolved_root = Path(candidate.root).expanduser()
    try:
        allow_root = resolved_root.resolve(strict=True)
    except OSError:
        allow_root = directory

    updated: list[ObservedFile] = []
    missing: list[str] = list(candidate.missing_files)
    notes: list[str] = []

    for f in candidate.files:
        fpath = Path(f.path)
        st = _stat_file_safely(fpath, resolved_root=allow_root)
        if st is None:
            if f.filename not in missing:
                missing.append(f.filename)
            updated.append(
                ObservedFile(
                    path=f.path,
                    filename=f.filename,
                    role=f.role,
                    present=False,
                    verification="missing",
                )
            )
            notes.append(f"{f.filename}: missing on disk")
            continue
        info, _real = st
        obs = _make_observed_file(
            fpath,
            f.filename,
            role=f.role,
            info=info,
            hash_cache=hash_cache,
            verify=force_hash,
            allow_within_root=allow_root,
        )
        ver = obs.verification
        exp = expected_by_name.get(f.filename)
        if exp is not None:
            exp_size = exp.get("size_bytes")
            exp_sha = exp.get("sha256")
            if isinstance(exp_size, int) and obs.size_bytes != exp_size:
                ver = "mismatch"
                notes.append(
                    f"{f.filename}: size mismatch ({obs.size_bytes} != expected {exp_size})"
                )
            elif isinstance(exp_sha, str) and _SHA256_RE.fullmatch(exp_sha):
                if obs.sha256 is None:
                    # Must hash to check expected digest.
                    obs = _make_observed_file(
                        fpath,
                        f.filename,
                        role=f.role,
                        info=info,
                        hash_cache=hash_cache,
                        verify=True,
                        allow_within_root=allow_root,
                    )
                if obs.sha256 != exp_sha:
                    ver = "mismatch"
                    notes.append(f"{f.filename}: sha256 mismatch")
                else:
                    ver = "verified" if force_hash else obs.verification
        updated.append(
            ObservedFile(
                path=obs.path,
                filename=obs.filename,
                role=obs.role,
                size_bytes=obs.size_bytes,
                dev=obs.dev,
                ino=obs.ino,
                mtime_ns=obs.mtime_ns,
                ctime_ns=obs.ctime_ns,
                sha256=obs.sha256,
                present=obs.present,
                verification=ver,
            )
        )

    _save_cache(cache_path, cache)
    complete = not missing and all(f.present for f in updated)
    ver = _aggregate_verification(updated, complete=complete)
    set_digest = files_generation(updated) if complete else None
    return WeightCandidate(
        id=_candidate_id(directory, candidate.name, candidate.format, set_digest),
        name=candidate.name,
        format=candidate.format,
        root=candidate.root,
        directory=candidate.directory,
        files=tuple(updated),
        missing_files=tuple(missing),
        complete=complete,
        verification=ver,
        total_bytes=sum(f.size_bytes or 0 for f in updated if f.present),
        set_digest=set_digest,
        provenance=candidate.provenance,
        last_seen=time.time(),
        stale=False,
        notes=tuple(notes),
    )


def _match_candidate_to_manifest(
    candidate: WeightCandidate,
    manifest: Mapping[str, Any],
    *,
    manifest_path: str | None,
    verify: bool,
    cache_path: Path | None,
) -> WeightCandidate | None:
    """Check whether ``candidate`` matches (or conflicts with) a target manifest.

    Narrows by filename/size first before hashing. Never splices files across
    separate candidates.
    """
    expected_files = [
        item for item in manifest.get("files", ())
        if isinstance(item, Mapping) and isinstance(item.get("filename"), str)
    ]
    if not expected_files:
        return None

    # Candidate must match by filename set OR by identical sorted file sizes (rename).
    cand_by_name = {f.filename: f for f in candidate.files}
    expected_names = [str(item["filename"]) for item in expected_files]
    name_overlap = any(name in cand_by_name for name in expected_names)

    expected_sizes = sorted(
        int(item["size_bytes"])
        for item in expected_files
        if isinstance(item.get("size_bytes"), int)
    )
    cand_sizes = sorted(f.size_bytes for f in candidate.files if f.size_bytes is not None)
    size_match = bool(expected_sizes) and len(expected_sizes) == len(expected_files) and cand_sizes == expected_sizes

    if not name_overlap and not size_match:
        return None

    if candidate.stale:
        # Never try to hash an unreachable/stale candidate; return it if names match.
        return candidate if name_overlap else None

    # If we matched by name, verify against expected files (hashing only if requested
    # or needed to confirm digest).
    if name_overlap:
        checked = verify_candidate(
            candidate,
            expected_files=expected_files,
            cache_path=cache_path,
            force_hash=verify,
        )
        # Attach manifest provenance if it verified cleanly.
        prov = (
            _provenance_from_manifest(manifest, manifest_path)
            if checked.verification in ("verified", "stat_matched")
            else checked.provenance
        )
        # Ensure any expected file absent from candidate is recorded in missing_files.
        present_names = {f.filename for f in checked.files if f.present}
        extra_missing = tuple(n for n in expected_names if n not in present_names and n not in checked.missing_files)
        missing = checked.missing_files + extra_missing
        complete = not missing and checked.complete
        ver = "mismatch" if checked.verification == "mismatch" else (
            "partial" if not complete else checked.verification
        )
        return WeightCandidate(
            id=checked.id,
            name=checked.name,
            format=checked.format,
            root=checked.root,
            directory=checked.directory,
            files=checked.files,
            missing_files=missing,
            complete=complete,
            verification=ver,
            total_bytes=checked.total_bytes,
            set_digest=checked.set_digest,
            provenance=prov,
            last_seen=checked.last_seen,
            stale=checked.stale,
            notes=checked.notes,
        )

    # Size-only match (possible renamed copy): confirm via SHA-256 when verify=True.
    if not verify:
        return WeightCandidate(
            id=candidate.id,
            name=candidate.name,
            format=candidate.format,
            root=candidate.root,
            directory=candidate.directory,
            files=candidate.files,
            missing_files=candidate.missing_files,
            complete=candidate.complete,
            verification="unverified",
            total_bytes=candidate.total_bytes,
            set_digest=candidate.set_digest,
            provenance=candidate.provenance,
            last_seen=candidate.last_seen,
            stale=candidate.stale,
            notes=(*candidate.notes, "size matches manifest; run with verify=True to confirm SHA-256"),
        )

    hashed = verify_candidate(candidate, cache_path=cache_path, force_hash=True)
    expected_shas = sorted(
        str(item["sha256"]) for item in expected_files if isinstance(item.get("sha256"), str)
    )
    actual_shas = sorted(f.sha256 for f in hashed.files if f.sha256 is not None)
    if expected_shas and actual_shas == expected_shas:
        return WeightCandidate(
            id=hashed.id,
            name=hashed.name,
            format=hashed.format,
            root=hashed.root,
            directory=hashed.directory,
            files=hashed.files,
            missing_files=hashed.missing_files,
            complete=hashed.complete,
            verification="verified",
            total_bytes=hashed.total_bytes,
            set_digest=hashed.set_digest,
            provenance=_provenance_from_manifest(manifest, manifest_path),
            last_seen=hashed.last_seen,
            stale=False,
            notes=(*hashed.notes, "content SHA-256 matches manifest under different filename(s)"),
        )
    return None


def locate_weights(
    roots: str | Sequence[str | Path] | None = None,
    *,
    query: str | None = None,
    sha256: str | None = None,
    manifest: str | Path | Mapping[str, Any] | None = None,
    format: str | None = None,  # noqa: A002
    verify: bool = False,
    include_incomplete: bool = True,
    include_stale: bool = True,
    refresh: bool = True,
    cache_path: Path | None = None,
) -> InventorySnapshot:
    """Locate weight candidates across multiple recursive roots.

    Supports filtering by substring ``query``, exact file or set ``sha256``,
    ``format``, or a portable ``manifest`` (dict or JSON path).
    """
    loaded_manifest: dict[str, Any] | None = None
    manifest_path: str | None = None
    if manifest is not None:
        loaded_manifest, manifest_path = load_manifest(manifest)

    # Routine scan avoids hashing unrelated files when narrowing by query/manifest/sha256.
    eager_verify = bool(verify and loaded_manifest is None and sha256 is None and query is None)
    snapshot = scan_roots(
        roots,
        cache_path=cache_path,
        verify=eager_verify,
        refresh=refresh,
    )

    needle = (query or "").strip().lower()
    want_sha = sha256.strip().lower() if isinstance(sha256, str) and sha256.strip() else None
    want_fmt = format.strip().lower() if isinstance(format, str) and format.strip() else None

    matched: list[WeightCandidate] = []
    for cand in snapshot.candidates:
        if not include_stale and cand.stale:
            continue
        if not include_incomplete and not cand.complete:
            continue
        if want_fmt and cand.format.lower() != want_fmt:
            continue
        if needle:
            haystack = " ".join(
                filter(
                    None,
                    [
                        cand.name,
                        cand.directory,
                        cand.format,
                        cand.set_digest or "",
                        cand.provenance.repo or "",
                        cand.provenance.commit or "",
                        cand.provenance.base_model or "",
                        cand.provenance.recipe or "",
                        *(f.filename for f in cand.files),
                    ],
                )
            ).lower()
            if needle not in haystack:
                continue

        if loaded_manifest is not None:
            evaluated = _match_candidate_to_manifest(
                cand,
                loaded_manifest,
                manifest_path=manifest_path,
                verify=verify,
                cache_path=cache_path,
            )
            if evaluated is not None:
                matched.append(evaluated)
            continue

        if want_sha is not None:
            has_digest = (
                (cand.set_digest is not None and cand.set_digest.lower().startswith(want_sha))
                or any(f.sha256 and f.sha256.lower().startswith(want_sha) for f in cand.files)
            )
            if not has_digest and verify and not cand.stale:
                cand = verify_candidate(cand, cache_path=cache_path, force_hash=True)
                has_digest = (
                    (cand.set_digest is not None and cand.set_digest.lower().startswith(want_sha))
                    or any(f.sha256 and f.sha256.lower().startswith(want_sha) for f in cand.files)
                )
            if not has_digest:
                continue
        elif verify and not eager_verify and not cand.stale:
            cand = verify_candidate(cand, cache_path=cache_path, force_hash=True)

        matched.append(cand)

    return InventorySnapshot(
        roots=snapshot.roots,
        candidates=tuple(matched),
        scanned_at=snapshot.scanned_at,
    )


# ---------------------------------------------------------------------------
# Muse integration helper: verify external receipts & relocate moved sets
# ---------------------------------------------------------------------------


def verify_external_file_receipt(
    local_dir: Path,
    receipt: Sequence[Mapping[str, Any]],
    *,
    cache_path: Path | None = None,
    strict_hash: bool = False,
) -> tuple[bool, str | None]:
    """Check that every ``kind=='file'`` item in ``receipt`` matches disk under ``local_dir``.

    Uses stat-cached SHA-256 verification so unchanged files on HDD are not
    re-hashed on every load, while any size/inode/mtime/ctime change triggers
    a real SHA-256 verification and rejects silently replaced bytes.
    """
    file_items = [
        item for item in receipt
        if isinstance(item, Mapping) and item.get("kind") == "file"
    ]
    if not file_items:
        return True, None

    try:
        resolved_dir = local_dir.expanduser().resolve(strict=True)
    except OSError as exc:
        return False, f"external weights directory unavailable ({local_dir}): {exc}"

    cache = _load_cache(cache_path)
    hash_cache: dict[str, str] = cache["hash_cache"]
    cache_dirty = False

    for item in file_items:
        filename = item.get("filename")
        expected_sha = item.get("sha256")
        expected_size = item.get("size_bytes")
        if not isinstance(filename, str) or not _is_safe_rel_filename(filename):
            return False, f"invalid filename in receipt: {filename!r}"
        fpath = resolved_dir / filename
        st = _stat_file_safely(fpath, resolved_root=resolved_dir)
        if st is None:
            return False, f"missing external weight file {fpath}"
        info, _real = st
        if isinstance(expected_size, int) and int(info.st_size) != expected_size:
            return (
                False,
                f"external weight file {fpath} changed size "
                f"({info.st_size} != receipt {expected_size}); re-register or verify",
            )
        stat_key = (
            f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"
        )
        cached_sha = hash_cache.get(stat_key)
        if not strict_hash and cached_sha == expected_sha:
            continue
        # Hash the file to confirm exact bytes match the pinned receipt.
        try:
            actual_sha, actual_size, finfo = hash_regular_file(
                fpath, allow_within_root=resolved_dir,
            )
        except OSError as exc:
            return False, f"cannot read external weight file {fpath}: {exc}"
        new_key = (
            f"{finfo.st_dev}:{finfo.st_ino}:{actual_size}:{finfo.st_mtime_ns}:{finfo.st_ctime_ns}"
        )
        hash_cache[new_key] = actual_sha
        cache_dirty = True
        if actual_sha != expected_sha or (
            isinstance(expected_size, int) and actual_size != expected_size
        ):
            _save_cache(cache_path, cache)
            return (
                False,
                f"external weight file {fpath} does not match its SHA-256 receipt "
                "(file contents changed on disk)",
            )

    if cache_dirty:
        _save_cache(cache_path, cache)
    return True, None


def relocate_external_receipt(
    receipt: Sequence[Mapping[str, Any]],
    *,
    roots: str | Sequence[str | Path] | None = None,
    cache_path: Path | None = None,
) -> Path | None:
    """Search configured weight roots for a SHA-256-verified copy matching ``receipt``.

    Returns the matching directory Path only when every required file exists
    under its exact receipt filename and passes SHA-256 verification. Never
    splices files from separate directories.
    """
    file_items = [
        item for item in receipt
        if isinstance(item, Mapping) and item.get("kind") == "file"
    ]
    if not file_items:
        return None
    search_roots = configured_weight_roots() if roots is None else parse_weight_roots(roots)
    if not search_roots:
        return None

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "name": "receipt-lookup",
        "files": [
            {
                "filename": item["filename"],
                "size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
            }
            for item in file_items
        ],
    }
    snap = locate_weights(
        search_roots,
        manifest=manifest,
        verify=True,
        include_incomplete=False,
        include_stale=False,
        cache_path=cache_path,
    )
    expected_names = [str(item["filename"]) for item in file_items]
    for cand in snap.candidates:
        if not cand.complete or cand.verification != "verified":
            continue
        present_by_name = {f.filename: f for f in cand.files if f.present}
        if all(
            name in present_by_name and present_by_name[name].sha256 == item["sha256"]
            for name, item in zip(expected_names, file_items)
        ):
            return Path(cand.directory)
    return None
