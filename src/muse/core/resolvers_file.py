"""Local ``file://`` GGUF drop-in resolver.

Resolves local ``.gguf`` files (or directories containing a single GGUF model
or split-shard GGUF set) into ``chat/completion`` manifests backed by
``LlamaServerModel``, and scans ``paths.gguf_dir`` for ``muse search --backend file``.

Stdlib + core Muse helpers only: no heavy ML imports.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Iterable

from muse.core.gguf import gguf_generation, gguf_shard_files, is_model_weights
from muse.core.resolvers import (
    ResolvedModel,
    Resolver,
    ResolverError,
    SearchResult,
    UnsupportedOptionError,
    register_resolver,
)
from muse.core.runtime_helpers import GGUF_DEFAULT_CONTEXT_LENGTH

_RUNTIME_PATH = "muse.modalities.chat_completion.runtimes.llama_server:LlamaServerModel"
_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_SHARD_STEM_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$")
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9.-]+")
_MULTI_DASH_RE = re.compile(r"-{2,}")


def _slugify_stem(stem: str) -> str:
    """Convert a GGUF filename stem into a safe lowercase catalog id."""
    cleaned = _SHARD_STEM_SUFFIX_RE.sub("", stem).lower()
    cleaned = _SLUG_INVALID_RE.sub("-", cleaned)
    cleaned = _MULTI_DASH_RE.sub("-", cleaned)
    cleaned = cleaned.strip(".-")
    if not cleaned or cleaned in (".", ".."):
        return "local-gguf"
    return cleaned


def _parse_file_uri(uri: str) -> Path:
    """Parse ``file:///abs/path`` or ``file://~/path`` into a local Path.

    Rejects non-file schemes, empty paths, NUL bytes, relative paths, and
    ``..`` traversal segments.
    """
    if not uri.startswith("file://"):
        raise ResolverError(f"not a file:// URI: {uri!r}")
    raw = uri[len("file://"):]
    if not raw:
        raise ResolverError(f"empty file:// path: {uri!r}")
    if "\x00" in raw:
        raise ResolverError(f"invalid NUL byte in file:// URI: {uri!r}")
    if not (raw.startswith("/") or raw == "~" or raw.startswith("~/")):
        raise ResolverError(
            f"file:// URI must use an absolute path or ~/..., got {uri!r}"
        )
    if ".." in Path(raw).parts:
        raise ResolverError(f"path traversal ('..') is not allowed in {uri!r}")
    return Path(raw).expanduser()


def _lstat_no_symlink(path: Path, *, label: str = "path") -> os.stat_result:
    """Stat ``path`` without following symlinks; raise ResolverError on failure."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        raise ResolverError(f"local {label} does not exist: {path}") from None
    except OSError as exc:
        raise ResolverError(f"cannot access local {label} {path}: {exc}") from None
    if stat.S_ISLNK(info.st_mode):
        raise ResolverError(f"refusing symlink {label}: {path}")
    return info


def _resolve_shard_paths(directory: Path, filename: str) -> tuple[Path, ...]:
    """Return every shard path for ``filename`` in ``directory``, verified on disk."""
    try:
        shard_names = gguf_shard_files(filename)
    except ValueError as exc:
        raise ResolverError(str(exc)) from None

    missing: list[str] = []
    shard_paths: list[Path] = []
    for name in shard_names:
        candidate = directory / name
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            missing.append(name)
            continue
        except OSError as exc:
            raise ResolverError(f"cannot access GGUF shard {candidate}: {exc}") from None
        if stat.S_ISLNK(info.st_mode):
            raise ResolverError(f"refusing symlink GGUF shard: {candidate}")
        if not stat.S_ISREG(info.st_mode):
            raise ResolverError(f"GGUF shard is not a regular file: {candidate}")
        shard_paths.append(candidate)

    if missing:
        raise ResolverError(
            f"missing GGUF shard(s) {missing} in {directory}"
        )
    return tuple(shard_paths)


def _has_gguf_magic(path: Path) -> bool:
    """Return True if regular non-symlink ``path`` starts with the 4-byte GGUF magic header."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return False
    try:
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return False
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def _read_sidecar_provenance(directory: Path, filenames: tuple[str, ...]) -> dict[str, Any] | None:
    """Return provenance metadata from an optional sidecar manifest covering ``filenames``."""
    from muse.core.weight_inventory import SIDECAR_FILENAMES, SIDECAR_SUFFIX, _read_json_file

    want = set(filenames)
    try:
        children = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for child in children:
        if not (child.name in SIDECAR_FILENAMES or child.name.endswith(SIDECAR_SUFFIX)):
            continue
        parsed = _read_json_file(child)
        if not parsed or not isinstance(parsed.get("files"), list):
            continue
        listed = {
            item.get("filename")
            for item in parsed["files"]
            if isinstance(item, dict) and isinstance(item.get("filename"), str)
        }
        if want <= listed and isinstance(parsed.get("provenance"), dict):
            prov = dict(parsed["provenance"])
            prov.setdefault("manifest_path", str(child.resolve()))
            return prov
    return None


def _locate_from_manifest(manifest_path: Path) -> tuple[tuple[Path, ...], dict[str, Any] | None, str | None]:
    """Resolve GGUF shards declared by a portable sidecar manifest file."""
    from muse.core.weight_inventory import load_manifest

    try:
        data, resolved_mpath = load_manifest(manifest_path)
    except ValueError as exc:
        raise ResolverError(str(exc)) from None

    directory = manifest_path.parent
    weight_paths: list[Path] = []
    for item in data["files"]:
        role = item.get("role", "weights")
        if role != "weights":
            continue
        fname = item["filename"]
        if not isinstance(fname, str) or "/" in fname or "\\" in fname or fname in (".", ".."):
            raise ResolverError(f"unsafe filename in weight manifest: {fname!r}")
        cand = directory / fname
        info = _lstat_no_symlink(cand, label="weight file")
        if not stat.S_ISREG(info.st_mode):
            raise ResolverError(f"weight file is not a regular file: {cand}")
        weight_paths.append(cand)
    if not weight_paths:
        raise ResolverError(f"weight manifest {manifest_path} lists no weight files")

    raw_prov = data.get("provenance")
    weight_prov: dict[str, Any] | None = dict(raw_prov) if isinstance(raw_prov, dict) else {}
    if resolved_mpath:
        weight_prov["manifest_path"] = resolved_mpath
    name = data.get("name") if isinstance(data.get("name"), str) else None
    return tuple(weight_paths), (weight_prov or None), name


def _locate_gguf_shards(target: Path) -> tuple[Path, ...]:
    """Locate and validate the GGUF file (or split-shard set) at ``target``."""
    info = _lstat_no_symlink(target)
    if stat.S_ISDIR(info.st_mode):
        try:
            children = sorted(target.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            raise ResolverError(f"cannot list directory {target}: {exc}") from None
        gguf_children = [p for p in children if is_model_weights(p.name)]
        if not gguf_children:
            raise ResolverError(f"no .gguf files (model weights) found in directory: {target}")

        shard_groups: list[tuple[str, ...]] = []
        seen_groups: set[tuple[str, ...]] = set()
        for child in gguf_children:
            child_info = _lstat_no_symlink(child, label="GGUF file")
            if not stat.S_ISREG(child_info.st_mode):
                raise ResolverError(f"GGUF entry is not a regular file: {child}")
            try:
                group = gguf_shard_files(child.name)
            except ValueError as exc:
                raise ResolverError(str(exc)) from None
            if group not in seen_groups:
                seen_groups.add(group)
                shard_groups.append(group)

        if len(shard_groups) > 1:
            names = ", ".join(g[0] for g in shard_groups)
            raise ResolverError(
                f"directory {target} contains multiple GGUF models ({names}); "
                f"specify a .gguf file directly"
            )
        return _resolve_shard_paths(target, shard_groups[0][0])

    if not stat.S_ISREG(info.st_mode):
        raise ResolverError(f"not a regular file or directory: {target}")
    if target.suffix.lower() != ".gguf":
        # Allow extensionless GGUF blobs (e.g. Ollama `blobs/sha256-<hex>`)
        # when the file carries the canonical 4-byte `GGUF` magic header.
        if _has_gguf_magic(target):
            return (target,)
        raise ResolverError(f"not a .gguf file: {target}")
    if not is_model_weights(target.name):
        raise ResolverError(
            f"{target.name} is a vision projector (mmproj), not model weights"
        )
    return _resolve_shard_paths(target.parent, target.name)


def _hash_file(path: Path, output: BinaryIO | None = None) -> tuple[str, int]:
    """Digest the opened regular file, optionally copying exactly the bytes hashed."""
    h = hashlib.sha256()
    total = 0
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    try:
        with os.fdopen(os.open(path, flags), "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                raise ResolverError(f"GGUF shard is not a regular file: {path}")
            for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
                h.update(chunk)
                total += len(chunk)
                if output is not None:
                    output.write(chunk)
    except OSError as exc:
        raise ResolverError(f"cannot read GGUF file {path}: {exc}") from exc
    if not total:
        raise ResolverError(f"GGUF file is empty: {path}")
    return h.hexdigest(), total


def _file_receipt(path: Path) -> dict[str, Any]:
    digest, size = _hash_file(path)
    return {"kind": "file", "path": str(path.resolve()), "filename": path.name,
            "sha256": digest, "size_bytes": size}


class FileResolver(Resolver):
    """Resolver for local ``file://`` GGUF drop-ins."""

    scheme = "file"
    options = frozenset({"modality"})
    unsupported_reasons = {
        "revision": (
            "a local file has no revisions; muse identifies it by the SHA-256 "
            "of its contents, recorded at pull time"
        ),
        "base_override": "local GGUF chat models are not LoRA adapters",
    }

    def resolve(self, uri: str, **options: Any) -> ResolvedModel:
        self.check_options(options)
        modality = options.pop("modality", None)
        if modality is not None and modality != "chat/completion":
            raise UnsupportedOptionError(
                f"file:// resolver only supports 'chat/completion', not {modality!r}"
            )
        if options:
            unsupported = ", ".join(sorted(options))
            raise UnsupportedOptionError(
                f"file:// resolver does not support option(s): {unsupported}"
            )

        target = _parse_file_uri(uri)
        from muse.core.weight_inventory import SIDECAR_FILENAMES, SIDECAR_SUFFIX

        weight_provenance: dict[str, Any] | None = None
        explicit_name: str | None = None
        if target.name in SIDECAR_FILENAMES or target.name.endswith(SIDECAR_SUFFIX):
            _lstat_no_symlink(target, label="manifest")
            shard_paths, weight_provenance, explicit_name = _locate_from_manifest(target)
        else:
            shard_paths = _locate_gguf_shards(target)
            weight_provenance = _read_sidecar_provenance(
                shard_paths[0].parent, tuple(p.name for p in shard_paths),
            )
        primary = shard_paths[0]
        provenance = tuple(_file_receipt(path) for path in shard_paths)
        slug = _slugify_stem(explicit_name or primary.stem)

        capabilities: dict[str, Any] = {
            "gguf_file": primary.name,
            "device": "auto",
            "supports_vision": False,
            "parallel_slots": 1,
            "context_length": GGUF_DEFAULT_CONTEXT_LENGTH,
        }

        manifest: dict[str, Any] = {
            "model_id": slug,
            "modality": "chat/completion",
            "hf_repo": "",
            "description": f"Local GGUF model: {primary.name}",
            "license": None,
            "pip_extras": [],
            "system_packages": [],
            "capabilities": capabilities,
        }

        def _download(weights_cache: Path) -> Path:
            from muse.core.catalog_store import _ensure_owned_directory

            root = weights_cache / "local-gguf"
            _ensure_owned_directory(root, private=True)
            generation = gguf_generation(provenance)
            assert generation is not None  # produced by _file_receipt for every shard
            target = root / generation
            if target.exists():
                for item in provenance:
                    if _hash_file(target / item["filename"]) != (item["sha256"], item["size_bytes"]):
                        raise ResolverError(f"cached GGUF shard does not match its receipt: {target}")
                return target
            # The caller serializes cache writers. Rename only after the
            # complete copy matches the receipt seen during resolution.
            with tempfile.TemporaryDirectory(dir=root, prefix=".staging-") as workspace:
                stage = Path(workspace) / "snapshot"
                stage.mkdir()
                for src, item in zip(shard_paths, provenance):
                    with (stage / src.name).open("xb") as out:
                        copied = _hash_file(src, out)
                    if copied != (item["sha256"], item["size_bytes"]):
                        raise ResolverError(f"GGUF shard changed during pull: {src}")
                stage.rename(target)
            return target

        return ResolvedModel(
            manifest=manifest,
            backend_path=_RUNTIME_PATH,
            download=_download,
            artifact_provenance=provenance,
            weight_provenance=weight_provenance,
        )

    def search(self, query: str, **filters: Any) -> Iterable[SearchResult]:
        from muse.core.weight_inventory import configured_weight_roots

        modality = filters.get("modality")
        if modality is not None and modality != "chat/completion":
            return ()
        limit = filters.get("limit")
        search_roots = [
            r for r in configured_weight_roots()
            if r.exists() and r.is_dir()
        ]
        if not search_roots:
            return ()

        needle = (query or "").lower()
        seen_sets: set[tuple[Path, tuple[str, ...]]] = set()
        results: list[SearchResult] = []

        for gguf_dir in search_roots:
            for root, dirs, files in os.walk(gguf_dir, followlinks=False):
                dirs.sort()
                root_path = Path(root)
                for name in sorted(files):
                    if not is_model_weights(name):
                        continue
                    candidate = root_path / name
                    try:
                        info = candidate.lstat()
                    except OSError:
                        continue
                    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                        continue
                    try:
                        shards = gguf_shard_files(name)
                    except ValueError:
                        continue
                    key = (root_path, shards)
                    if key in seen_sets:
                        continue
                    seen_sets.add(key)

                    primary = root_path / shards[0]
                    rel = str(primary.relative_to(gguf_dir))
                    if needle and needle not in rel.lower():
                        continue

                    total_bytes = 0
                    all_present = True
                    for shard_name in shards:
                        sp = root_path / shard_name
                        try:
                            sinfo = sp.lstat()
                        except OSError:
                            all_present = False
                            break
                        if stat.S_ISLNK(sinfo.st_mode) or not stat.S_ISREG(sinfo.st_mode):
                            all_present = False
                            break
                        total_bytes += sinfo.st_size
                    if not all_present:
                        continue

                    results.append(
                        SearchResult(
                            uri=f"file://{primary}",
                            model_id=_slugify_stem(primary.stem),
                            modality="chat/completion",
                            size_gb=round(total_bytes / 1e9, 3),
                            description=f"Local GGUF: {primary.name}",
                        )
                    )
                    if isinstance(limit, int) and limit > 0 and len(results) >= limit:
                        return results

        return results


register_resolver(FileResolver())
