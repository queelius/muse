"""Local ``file://`` resolver for GGUF drop-ins and local model directories.

Resolves:
- local ``.gguf`` files (single or split-shard sets) and directories containing
  a single GGUF model into ``chat/completion`` manifests backed by
  ``LlamaServerModel``, and
- local non-GGUF artifact directories (safetensors, LoRA adapters,
  diffusers/HF-layout directories, HF cache snapshots) using Muse's discovered
  per-modality ``hf.py`` plugins.

Also scans configured weight roots for ``muse search --backend file``.

Stdlib + core Muse helpers only: no heavy ML imports.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import stat
import tempfile
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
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
_MAX_JSON_BYTES = 4 * 1024 * 1024
_SHARD_STEM_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$")
_SLUG_INVALID_RE = re.compile(r"[^a-z0-9.-]+")
_MULTI_DASH_RE = re.compile(r"-{2,}")
_LOCAL_MODEL_WEIGHT_EXTS = (".safetensors", ".pt", ".pth", ".onnx")
_LOCAL_MODEL_MARKER_FILES = frozenset({
    "adapter_config.json",
    "config_sentence_transformers.json",
    "model_index.json",
    "modules.json",
    "sentence_bert_config.json",
    "sentence_transformers_config.json",
})
_MAX_README_BYTES = 256 * 1024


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
    from muse.core.weight_inventory import (
        SIDECAR_FILENAMES,
        SIDECAR_SUFFIX,
        _read_json_file,
        clean_provenance,
    )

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
            prov = clean_provenance(parsed["provenance"])
            prov.setdefault("manifest_path", str(child.resolve()))
            return prov
    return None


def _locate_from_manifest(manifest_path: Path) -> tuple[tuple[Path, ...], dict[str, Any] | None, str | None]:
    """Resolve GGUF shards declared by a portable sidecar manifest file."""
    from muse.core.weight_inventory import clean_provenance, load_manifest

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
    weight_prov: dict[str, Any] | None = clean_provenance(raw_prov) if isinstance(raw_prov, dict) else {}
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


def _accepts_kwarg(method: Any, name: str) -> bool:
    """Whether ``method`` declares parameter ``name`` or a ``**kwargs`` catch-all."""
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name
        for param in sig.parameters.values()
    )


def _is_within_any(path: Path, roots: tuple[Path, ...]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _allowed_dir_roots(resolved_root: Path) -> tuple[Path, ...]:
    """Return allowed symlink target roots for a local model directory."""
    from muse.core.weight_inventory import _hf_snapshot_blobs_roots

    blobs_roots = _hf_snapshot_blobs_roots(resolved_root)
    if blobs_roots:
        return (resolved_root, *blobs_roots)
    return (resolved_root,)


def _walk_local_directory(
    target: Path,
) -> tuple[Path, tuple[Path, ...], list[tuple[str, Path, Path]]]:
    """Safely walk ``target``, allowing only in-root (or HF snapshot blobs) symlinks.

    Returns ``(resolved_root, allowed_roots, entries)`` where each item in
    ``entries`` is ``(rel_posix_path, entry_path, real_path)`` sorted by
    ``rel_posix_path``.
    """
    from muse.core.weight_inventory import SIDECAR_FILENAMES, SIDECAR_SUFFIX

    try:
        resolved_root = target.resolve(strict=True)
    except OSError as exc:
        raise ResolverError(f"cannot access local directory {target}: {exc}") from None
    allowed_roots = _allowed_dir_roots(resolved_root)

    entries: list[tuple[str, Path, Path]] = []
    visited_dirs: set[tuple[int, int]] = set()
    walk_errors: list[str] = []

    def _on_error(err: OSError) -> None:
        walk_errors.append(str(err))

    for dirpath, dirnames, filenames in os.walk(
        resolved_root, followlinks=False, onerror=_on_error,
    ):
        cur_dir = Path(dirpath)
        try:
            dinfo = cur_dir.lstat()
        except OSError as exc:
            raise ResolverError(f"cannot access directory {cur_dir}: {exc}") from None
        dir_key = (int(dinfo.st_dev), int(dinfo.st_ino))
        if dir_key in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(dir_key)

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in (".git", ".no_exist"):
                continue
            sub = cur_dir / dname
            try:
                sinfo = sub.lstat()
            except OSError as exc:
                raise ResolverError(f"cannot access directory entry {sub}: {exc}") from None
            if stat.S_ISLNK(sinfo.st_mode):
                raise ResolverError(f"refusing symlink directory inside {target}: {sub}")
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if fname in SIDECAR_FILENAMES or fname.endswith(SIDECAR_SUFFIX):
                continue
            entry = cur_dir / fname
            try:
                finfo = entry.lstat()
            except OSError as exc:
                raise ResolverError(f"cannot access local file {entry}: {exc}") from None

            if stat.S_ISLNK(finfo.st_mode):
                try:
                    real = entry.resolve(strict=True)
                except OSError as exc:
                    raise ResolverError(
                        f"cannot resolve symlink inside {target}: {entry} ({exc})"
                    ) from None
                if not _is_within_any(real, allowed_roots):
                    raise ResolverError(
                        f"refusing symlink escaping {target}: {entry} -> {real}"
                    )
                try:
                    rinfo = real.lstat()
                except OSError as exc:
                    raise ResolverError(
                        f"cannot stat symlink target {real}: {exc}"
                    ) from None
                if not stat.S_ISREG(rinfo.st_mode):
                    raise ResolverError(
                        f"symlink target is not a regular file: {entry}"
                    )
            elif stat.S_ISREG(finfo.st_mode):
                try:
                    real = entry.resolve(strict=True)
                except OSError as exc:
                    raise ResolverError(f"cannot resolve local file {entry}: {exc}") from None
                if not _is_within_any(real, allowed_roots):
                    raise ResolverError(
                        f"refusing file escaping {target}: {entry}"
                    )
            else:
                raise ResolverError(f"local model entry is not a regular file: {entry}")

            if fname.startswith("."):
                continue
            rel = entry.relative_to(resolved_root).as_posix()
            entries.append((rel, entry, real))

    if walk_errors:
        raise ResolverError(f"cannot walk local directory {target}: {walk_errors[0]}")

    entries.sort(key=lambda item: item[0])
    return resolved_root, allowed_roots, entries


def _looks_like_local_model_dir(rel_files: Sequence[str]) -> bool:
    """True when ``rel_files`` contains recognized non-GGUF ML artifact files."""
    if not rel_files:
        return False
    basenames = {Path(name).name for name in rel_files}
    if any(name.lower().endswith(_LOCAL_MODEL_WEIGHT_EXTS) for name in rel_files):
        return True
    if basenames & _LOCAL_MODEL_MARKER_FILES:
        return True
    if "config.json" in basenames and any(name.lower().endswith(".bin") for name in rel_files):
        return True
    return False


def _read_local_json(
    path: Path,
    allowed_roots: tuple[Path, ...],
) -> dict[str, Any] | None:
    """Safely read a bounded JSON object from ``path`` without executing code."""
    try:
        linfo = path.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        return None
    if stat.S_ISLNK(linfo.st_mode):
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise ResolverError(f"cannot resolve symlink {path}: {exc}") from None
        if not _is_within_any(resolved, allowed_roots):
            raise ResolverError(f"refusing symlink escaping model directory: {path}")
        open_target = resolved
    else:
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return None
        if not _is_within_any(resolved, allowed_roots):
            raise ResolverError(f"refusing path escaping model directory: {path}")
        open_target = resolved

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(open_target, flags)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as fh:
            finfo = os.fstat(fh.fileno())
            if not stat.S_ISREG(finfo.st_mode) or finfo.st_size > _MAX_JSON_BYTES:
                return None
            raw = fh.read(_MAX_JSON_BYTES + 1)
            if len(raw) > _MAX_JSON_BYTES:
                return None
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None


def _hash_file_within(
    path: Path,
    *,
    allowed_roots: tuple[Path, ...],
    output: BinaryIO | None = None,
) -> tuple[str, int]:
    """Digest one regular file (or in-root symlink to one), optionally copying bytes."""
    try:
        path.lstat()
    except OSError as exc:
        raise ResolverError(f"cannot access local model file {path}: {exc}") from exc
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ResolverError(f"cannot resolve local model file {path}: {exc}") from exc
    if not _is_within_any(resolved, allowed_roots):
        raise ResolverError(f"refusing symlink escaping model directory: {path}")

    h = hashlib.sha256()
    total = 0
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.fdopen(os.open(resolved, flags), "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                raise ResolverError(f"local model entry is not a regular file: {path}")
            for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
                h.update(chunk)
                total += len(chunk)
                if output is not None:
                    output.write(chunk)
    except OSError as exc:
        raise ResolverError(f"cannot read local model file {path}: {exc}") from exc
    if not total:
        raise ResolverError(f"local model file is empty: {path}")
    return h.hexdigest(), total


def _read_dir_sidecar(
    directory: Path,
    filenames: set[str],
) -> tuple[dict[str, Any] | None, str | None]:
    """Return ``(provenance_dict, optional_name)`` from a sidecar covering ``directory``."""
    from muse.core.weight_inventory import (
        SIDECAR_FILENAMES,
        SIDECAR_SUFFIX,
        _read_json_file,
        clean_provenance,
    )

    try:
        children = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return None, None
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
        if listed and listed <= filenames:
            raw_prov = parsed.get("provenance")
            prov = clean_provenance(raw_prov) if isinstance(raw_prov, dict) else {}
            prov.setdefault("manifest_path", str(child.resolve()))
            name = parsed.get("name") if isinstance(parsed.get("name"), str) else None
            return (prov or None), name
    return None, None


def _read_local_readme_frontmatter(
    path: Path,
    allowed_roots: tuple[Path, ...],
) -> dict[str, Any] | None:
    """Safely parse bounded YAML frontmatter from a local ``README.md`` file."""
    try:
        linfo = path.lstat()
    except OSError:
        return None
    if stat.S_ISLNK(linfo.st_mode):
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise ResolverError(f"cannot resolve symlink {path}: {exc}") from None
        if not _is_within_any(resolved, allowed_roots):
            raise ResolverError(f"refusing symlink escaping model directory: {path}")
        open_target = resolved
    else:
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            return None
        if not _is_within_any(resolved, allowed_roots):
            raise ResolverError(f"refusing path escaping model directory: {path}")
        open_target = resolved

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(open_target, flags)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as fh:
            finfo = os.fstat(fh.fileno())
            if not stat.S_ISREG(finfo.st_mode):
                return None
            raw = fh.read(_MAX_README_BYTES)
    except OSError:
        return None

    try:
        text = raw.decode("utf-8", errors="ignore")
    except Exception:
        return None
    if not text.startswith("---"):
        return None
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            end_idx = i
            break
    if end_idx is None:
        return None
    frontmatter_text = "\n".join(lines[1:end_idx])
    try:
        import yaml

        parsed = yaml.safe_load(frontmatter_text)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_local_model_info(
    resolved_root: Path,
    allowed_roots: tuple[Path, ...],
    rel_files: Sequence[str],
    *,
    repo_hint: str | None = None,
) -> SimpleNamespace:
    """Synthesize a Hub-shaped ``ModelInfo`` from local directory metadata only."""
    config_json = _read_local_json(resolved_root / "config.json", allowed_roots)
    model_index_json = _read_local_json(resolved_root / "model_index.json", allowed_roots)
    adapter_config_json = _read_local_json(resolved_root / "adapter_config.json", allowed_roots)
    tokenizer_config_json = _read_local_json(
        resolved_root / "tokenizer_config.json", allowed_roots,
    )
    readme_fm = _read_local_readme_frontmatter(resolved_root / "README.md", allowed_roots)

    config_summary: dict[str, Any] = dict(config_json) if isinstance(config_json, dict) else {}
    tags: list[str] = []
    pipeline_tag: str | None = None
    card_data: Any = None

    if isinstance(readme_fm, dict):
        pt = readme_fm.get("pipeline_tag")
        if isinstance(pt, str) and pt.strip():
            pipeline_tag = pt.strip()
        raw_tags = readme_fm.get("tags")
        if isinstance(raw_tags, list):
            for t in raw_tags:
                if isinstance(t, str) and t.strip() and t.strip() not in tags:
                    tags.append(t.strip())
        lib_name = readme_fm.get("library_name")
        if isinstance(lib_name, str) and lib_name.strip() and lib_name.strip() not in tags:
            tags.append(lib_name.strip())
        lic = readme_fm.get("license")
        if isinstance(lic, str) and lic.strip():
            card_data = SimpleNamespace(license=lic.strip())

    if isinstance(model_index_json, dict):
        config_summary["diffusers"] = dict(model_index_json)
        cls_name = model_index_json.get("_class_name")
        if isinstance(cls_name, str) and cls_name:
            tag = f"diffusers:{cls_name}"
            if tag not in tags:
                tags.append(tag)

    has_adapter_cfg = "adapter_config.json" in set(rel_files) or isinstance(
        adapter_config_json, dict
    )
    if has_adapter_cfg:
        if "lora" not in tags:
            tags.append("lora")
        if isinstance(adapter_config_json, dict):
            base_path = adapter_config_json.get("base_model_name_or_path")
            if (
                isinstance(base_path, str)
                and base_path
                and not base_path.startswith(("/", "."))
            ):
                base_tag = f"base_model:adapter:{base_path}"
                if base_tag not in tags:
                    tags.append(base_tag)

    local_json: dict[str, dict[str, Any]] = {}
    if isinstance(config_json, dict):
        local_json["config.json"] = dict(config_json)
    if isinstance(model_index_json, dict):
        local_json["model_index.json"] = dict(model_index_json)
    if isinstance(tokenizer_config_json, dict):
        local_json["tokenizer_config.json"] = dict(tokenizer_config_json)

    return SimpleNamespace(
        id=repo_hint or resolved_root.name,
        sha=None,
        tags=tags,
        pipeline_tag=pipeline_tag,
        siblings=[SimpleNamespace(rfilename=rel) for rel in rel_files],
        config=config_summary,
        card_data=card_data,
        _is_local=True,
        _local_json=local_json,
    )


def _select_local_plugin(
    target: Path,
    info: Any,
    plugins: list[dict[str, Any]],
    *,
    modality: str | None,
) -> dict[str, Any]:
    """Select the modality plugin for a local model directory."""
    if not plugins:
        raise ResolverError(
            f"no modality plugins discovered to resolve local directory {target}"
        )
    if modality is not None:
        matched = [p for p in plugins if p["modality"] == modality]
        if not matched:
            supported = ", ".join(sorted({p["modality"] for p in plugins}))
            raise ResolverError(
                f"no plugin for modality {modality!r}; installed modalities: {supported}"
            )
        return matched[0]

    ordered = sorted(plugins, key=lambda p: (p.get("priority", 100), p.get("modality", "")))
    idx = 0
    while idx < len(ordered):
        tier_priority = ordered[idx].get("priority", 100)
        tier: list[dict[str, Any]] = []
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
                f"ambiguous modality for local directory {target}: multiple plugins "
                f"matched at priority {tier_priority} ({claimed}); pass --modality <tag> "
                f"to choose one"
            )

    files = [getattr(s, "rfilename", "") for s in (getattr(info, "siblings", None) or [])]
    shown = files[:20] + (["..."] if len(files) > 20 else [])
    candidates = ", ".join(sorted({p["modality"] for p in plugins}))
    raise ResolverError(
        f"cannot determine the modality of local directory {target} from its "
        f"local metadata (tags={getattr(info, 'tags', [])}, files={shown}); "
        f"pass --modality <tag> to pull it as one of: {candidates}"
    )


def _resolve_local_model_dir(
    target: Path,
    *,
    modality: str | None,
    base_override: str | None,
    prewalked: tuple[Path, tuple[Path, ...], list[tuple[str, Path, Path]]] | None = None,
) -> ResolvedModel:
    """Resolve a local non-GGUF model directory through Muse's discovered plugins."""
    from muse.core.discovery import discover_hf_plugins, modality_dirs
    from muse.core.weight_inventory import _infer_hf_provenance, files_generation

    resolved_root, allowed_roots, entries = (
        prewalked if prewalked is not None else _walk_local_directory(target)
    )
    if not entries:
        raise ResolverError(f"no model files found in directory: {target}")

    rel_files = [rel for rel, _, _ in entries]
    hf_prov = _infer_hf_provenance(resolved_root)
    sidecar_prov, sidecar_name = _read_dir_sidecar(resolved_root, set(rel_files))

    if sidecar_name:
        display_name = sidecar_name
    elif hf_prov.kind == "hf" and hf_prov.repo and resolved_root.name == hf_prov.commit:
        display_name = hf_prov.repo.split("/", 1)[-1]
    else:
        display_name = resolved_root.name
    slug = _slugify_stem(display_name)
    synthetic_repo_id = (
        hf_prov.repo
        if hf_prov.kind == "hf" and hf_prov.repo
        else f"local/{slug}"
    )

    info = _build_local_model_info(
        resolved_root,
        allowed_roots,
        rel_files,
        repo_hint=hf_prov.repo if hf_prov.kind == "hf" else None,
    )
    plugins = discover_hf_plugins(modality_dirs())
    plugin = _select_local_plugin(target, info, plugins, modality=modality)

    resolve_fn = plugin["resolve"]
    if base_override is None:
        plugin_resolved = resolve_fn(synthetic_repo_id, None, info)
    elif _accepts_kwarg(resolve_fn, "base_override"):
        plugin_resolved = resolve_fn(
            synthetic_repo_id, None, info, base_override=base_override,
        )
    else:
        raise UnsupportedOptionError(
            f"--base applies only to LoRA adapters; {target} resolves as "
            f"{plugin['modality']}, which takes no base model"
        )

    manifest = dict(plugin_resolved.manifest)
    manifest["model_id"] = _slugify_stem(str(manifest.get("model_id") or slug))
    manifest["hf_repo"] = ""
    manifest.pop("revision", None)
    manifest.setdefault("backend_path", plugin_resolved.backend_path)
    manifest.setdefault("pip_extras", [])
    manifest.setdefault("system_packages", [])
    manifest.setdefault("capabilities", {})

    hashed_entries: list[tuple[str, Path, Path]] = []
    provenance_items: list[dict[str, Any]] = []
    for rel, entry, real in entries:
        try:
            if real.lstat().st_size == 0:
                continue
        except OSError as exc:
            raise ResolverError(f"cannot stat local model file {entry}: {exc}") from None
        digest, size = _hash_file_within(entry, allowed_roots=allowed_roots)
        hashed_entries.append((rel, entry, real))
        provenance_items.append({
            "kind": "file",
            "path": str(entry),
            "filename": rel,
            "sha256": digest,
            "size_bytes": size,
        })

    if not provenance_items:
        raise ResolverError(f"no non-empty model files found in directory: {target}")
    provenance = tuple(provenance_items)

    weight_provenance: dict[str, Any] | None = sidecar_prov
    if weight_provenance is None and hf_prov.kind == "hf":
        inferred: dict[str, Any] = {"kind": "hf"}
        if hf_prov.repo:
            inferred["repo"] = hf_prov.repo
        if hf_prov.commit:
            inferred["commit"] = hf_prov.commit
        weight_provenance = inferred

    def _download(weights_cache: Path) -> Path:
        from muse.core.catalog_store import _ensure_owned_directory

        root = weights_cache / "local-dir"
        _ensure_owned_directory(root, private=True)
        generation = files_generation(provenance)
        assert generation is not None
        dest = root / generation
        if dest.exists():
            dest_resolved = dest.resolve()
            for item in provenance:
                cached = dest / item["filename"]
                if _hash_file_within(cached, allowed_roots=(dest_resolved,)) != (
                    item["sha256"], item["size_bytes"]
                ):
                    raise ResolverError(
                        f"cached local model file does not match its receipt: {dest}"
                    )
            return dest
        with tempfile.TemporaryDirectory(dir=root, prefix=".staging-") as workspace:
            stage = Path(workspace) / "snapshot"
            stage.mkdir()
            for (_rel, src_entry, _real), item in zip(hashed_entries, provenance):
                out_path = stage / item["filename"]
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with out_path.open("xb") as out:
                    copied = _hash_file_within(
                        src_entry, allowed_roots=allowed_roots, output=out,
                    )
                if copied != (item["sha256"], item["size_bytes"]):
                    raise ResolverError(f"local model file changed during pull: {src_entry}")
            stage.rename(dest)
        return dest

    return ResolvedModel(
        manifest=manifest,
        backend_path=plugin_resolved.backend_path,
        download=_download,
        artifact_provenance=provenance,
        weight_provenance=weight_provenance,
        source_dir=resolved_root,
    )


class FileResolver(Resolver):
    """Resolver for local ``file://`` GGUF drop-ins and local model directories."""

    scheme = "file"
    options = frozenset({"modality", "base_override"})
    unsupported_reasons = {
        "revision": (
            "a local file has no revisions; muse identifies it by the SHA-256 "
            "of its contents, recorded at pull time"
        ),
    }

    def resolve(self, uri: str, **options: Any) -> ResolvedModel:
        self.check_options(options)
        modality = options.pop("modality", None)
        base_override = options.pop("base_override", None)
        if options:
            unsupported = ", ".join(sorted(options))
            raise UnsupportedOptionError(
                f"file:// resolver does not support option(s): {unsupported}"
            )

        target = _parse_file_uri(uri)
        # Reject --base on GGUF targets upfront (preserving contract even before stat).
        if base_override is not None and target.suffix.lower() == ".gguf":
            raise UnsupportedOptionError(
                "file:// does not accept --base: local GGUF chat models are not LoRA adapters"
            )
        from muse.core.weight_inventory import SIDECAR_FILENAMES, SIDECAR_SUFFIX

        weight_provenance: dict[str, Any] | None = None
        explicit_name: str | None = None
        if target.name in SIDECAR_FILENAMES or target.name.endswith(SIDECAR_SUFFIX):
            if modality is not None and modality != "chat/completion":
                raise UnsupportedOptionError(
                    f"file:// resolver only supports 'chat/completion' for sidecar manifests, "
                    f"not {modality!r}"
                )
            if base_override is not None:
                raise UnsupportedOptionError(
                    "file:// does not accept --base: local GGUF chat models are not LoRA adapters"
                )
            _lstat_no_symlink(target, label="manifest")
            shard_paths, weight_provenance, explicit_name = _locate_from_manifest(target)
        else:
            info = _lstat_no_symlink(target)
            if stat.S_ISDIR(info.st_mode):
                if modality is not None and modality != "chat/completion":
                    return _resolve_local_model_dir(
                        target, modality=modality, base_override=base_override,
                    )
                try:
                    children = sorted(target.iterdir(), key=lambda p: p.name)
                except OSError as exc:
                    raise ResolverError(f"cannot list directory {target}: {exc}") from None
                has_gguf = any(is_model_weights(p.name) for p in children)
                if not has_gguf:
                    walked = _walk_local_directory(target)
                    rel_files = [rel for rel, _, _ in walked[2]]
                    if _looks_like_local_model_dir(rel_files):
                        return _resolve_local_model_dir(
                            target,
                            modality=modality,
                            base_override=base_override,
                            prewalked=walked,
                        )
            elif modality is not None and modality != "chat/completion":
                raise UnsupportedOptionError(
                    f"file:// resolver only supports 'chat/completion', not {modality!r}"
                )

            if base_override is not None:
                raise UnsupportedOptionError(
                    "file:// does not accept --base: local GGUF chat models are not LoRA adapters"
                )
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
            source_dir=primary.parent.resolve(),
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
