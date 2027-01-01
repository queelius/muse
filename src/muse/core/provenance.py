"""Model revision and artifact components, for reproducibility headers.

A model's primary revision is the exact HF commit its weights were pulled
at. Models that combine several artifacts (a LoRA over a base model,
multi-repo pulls, pinned remote code) also carry a component list and a short
digest over it, so a downstream pipeline can pin the full weight set.
A `github://` package reports its code commit as the revision and a digest
over that commit, any Hub weights and its installed files' hash. A bundled
weightless model (`weights: "none"`) has no revision; its one `code`
component carries `revision="muse-<running version>"` and the digest is the
first 16 hex characters of sha256(f"{script sha256}:{running muse version}"),
so a muse upgrade that changes the library code the alias script imports
also changes the digest. The version recorded in the pull receipt is not
enforced at load.

Stdlib only. `lookup_revision` never raises: unknown or broken metadata
yields a revision of None.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Mapping

from muse.core.gguf import gguf_generation
from muse.core.hf_receipt import SHA256_HEX_RE
from muse.core.hf_repo import LoraBaseSnapshot
from muse.core.resolvers import COMMIT_RE

_SNAP = re.compile(r"/snapshots/([0-9a-f]{40})(?:/|$)")


@dataclass(frozen=True)
class ArtifactComponent:
    role: str  # "weights" | "base" | "code"
    repo: str
    revision: str | None


@dataclass(frozen=True)
class ModelRevision:
    model_id: str
    revision: str | None
    components: tuple[ArtifactComponent, ...]
    artifacts_digest: str | None


def _hex40(value: Any) -> str | None:
    return value if isinstance(value, str) and COMMIT_RE.fullmatch(value) else None


def _primary(entry: Mapping, manifest: Mapping) -> str | None:
    rev = _hex40(entry.get("revision"))
    if rev:
        return rev
    local_dir = entry.get("local_dir")
    if isinstance(local_dir, str):
        m = _SNAP.search(local_dir)
        if m:
            return m.group(1)
    return _hex40(manifest.get("revision"))


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _base_component(manifest: Mapping) -> ArtifactComponent | None:
    try:
        pin = LoraBaseSnapshot.from_manifest(manifest)
    except ValueError:
        # A historical row without a receipt cannot identify its runtime weights.
        return None
    return ArtifactComponent("base", pin.repo_id, pin.revision) if pin else None


def _running_muse_version() -> str:
    try:
        import muse
        return str(muse.__version__)
    except Exception:  # noqa: BLE001
        return "0.0.0+unknown"


def _weightless_revision(model_id: str, entry: Mapping) -> ModelRevision:
    """A weightless model: no HF revision, one code component whose digest
    folds the running muse version into the script's SHA-256."""
    version = _running_muse_version()
    digest = None
    prov = entry.get("artifact_provenance")
    if isinstance(prov, list):
        for item in prov:
            if (isinstance(item, Mapping) and item.get("kind") == "code"
                    and isinstance(item.get("source_sha256"), str)
                    and SHA256_HEX_RE.fullmatch(item["source_sha256"])):
                payload = f"{item['source_sha256']}:{version}"
                digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
                break
    component = ArtifactComponent("code", f"muse/{model_id}", f"muse-{version}")
    return ModelRevision(model_id, None, (component,), digest)


def _package_revision(model_id: str, entry: Mapping, manifest: Mapping) -> ModelRevision:
    """A `github://` package: the code commit is the revision; the digest
    covers the code commit, any Hub weights and the installed file hash."""
    package = manifest.get("package")
    package = package if isinstance(package, Mapping) else {}
    commit = _hex40(entry.get("revision")) or _hex40(package.get("commit"))
    components = [ArtifactComponent("code", f"github.com/{package.get('repo', '')}", commit)]
    prov = entry.get("artifact_provenance")
    for item in prov if isinstance(prov, list) else ():
        if isinstance(item, Mapping) and _str(item.get("repo_id")):
            components.append(ArtifactComponent(
                "weights", item["repo_id"], _hex40(item.get("revision"))))
    files = package.get("files_sha256")
    payload = json.dumps([sorted([c.role, c.repo, c.revision] for c in components), files])
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return ModelRevision(model_id, commit, tuple(components), digest)


def model_revision(model_id: str, entry: Mapping, manifest: Mapping,
                   catalog: Mapping[str, Mapping] | None = None) -> ModelRevision:
    entry = entry if isinstance(entry, Mapping) else {}
    manifest = manifest if isinstance(manifest, Mapping) else {}
    if str(entry.get("source", "")).startswith("github://"):
        return _package_revision(model_id, entry, manifest)
    if entry.get("weights") == "none":
        return _weightless_revision(model_id, entry)
    if str(entry.get("source", "")).startswith("file://"):
        receipt = entry.get("artifact_provenance")
        digest = gguf_generation(receipt)
        storage_mode = entry.get("storage_mode")
        # Managed local copies live under `<weights>/local-{gguf,dir}/<digest>`;
        # explicit external entries are verified against their SHA-256 receipt
        # in place without relying on the directory basename.
        if digest and (
            storage_mode == "external"
            or str(entry.get("local_dir", "")).rsplit("/", 1)[-1] == digest
        ):
            shards = [
                ArtifactComponent(
                    str(row.get("role") or "weights"), row["filename"], row["sha256"],
                )
                for row in receipt
            ]
            wprov = entry.get("weight_provenance")
            commit = None
            if isinstance(wprov, Mapping):
                from muse.core.weight_inventory import clean_provenance

                wprov = clean_provenance(wprov)
                commit = _hex40(wprov.get("commit")) or _hex40(wprov.get("git_commit"))
                repo_ref = _str(wprov.get("repo")) or _str(wprov.get("git_repo"))
                if commit:
                    role = "weights" if wprov.get("kind") == "hf" else "code"
                    shards.append(ArtifactComponent(role, repo_ref or "git", commit))
            base = _base_component(manifest)
            if base is not None:
                shards.append(base)
            return ModelRevision(model_id, commit, tuple(shards), digest[:16])
    primary = _primary(entry, manifest)
    repo = _str(entry.get("hf_repo")) or _str(manifest.get("hf_repo")) or ""
    components: list[ArtifactComponent] = []
    prov = entry.get("artifact_provenance")
    if isinstance(prov, list):
        for item in prov:
            if isinstance(item, Mapping) and _str(item.get("repo_id")):
                components.append(ArtifactComponent(
                    "weights", item["repo_id"], _hex40(item.get("revision"))))
    if not components and repo:
        components.append(ArtifactComponent("weights", repo, primary))
    caps = manifest.get("capabilities")
    caps = caps if isinstance(caps, Mapping) else {}
    # Pulls persist the pin both on the entry and in manifest.capabilities.
    code = _hex40(entry.get("code_revision")) or _hex40(caps.get("code_revision"))
    if code:
        # The code lives in the auto_map repo when it differs from the
        # primary one (capabilities.code_repo).
        components.append(ArtifactComponent("code", _str(caps.get("code_repo")) or repo, code))
    base = _base_component(manifest)
    if base is not None:
        components.append(base)
    digest = None
    if len(components) > 1:
        payload = json.dumps(sorted([c.role, c.repo, c.revision] for c in components))
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return ModelRevision(model_id, primary, tuple(components), digest)


def revision_headers(rev: ModelRevision) -> list[tuple[bytes, bytes]]:
    out = [(b"x-muse-model", rev.model_id.encode("latin-1", "replace"))]
    if rev.revision:
        out.append((b"x-muse-model-revision", rev.revision.encode()))
    if rev.artifacts_digest:
        out.append((b"x-muse-model-artifacts", rev.artifacts_digest.encode()))
    return out


def system_fingerprint(rev: ModelRevision) -> str | None:
    return f"{rev.model_id}@{rev.revision[:12]}" if rev.revision else None


_cache: dict[str, ModelRevision] = {}
_cache_key: tuple | None = None  # catalog_store._catalog_file_key
_cache_lock = threading.Lock()


def lookup_revision(model_id: str) -> ModelRevision:
    """Resolve a model's revision from the catalog. Never raises."""
    global _cache, _cache_key
    try:
        from muse.core import catalog_store
        try:
            path = catalog_store._catalog_path()
            key = catalog_store._catalog_file_key(path, path.lstat())
        except OSError:
            key = None
        with _cache_lock:
            if key != _cache_key or key is None:
                _cache = {}
                _cache_key = key
            hit = _cache.get(model_id)
        if hit is not None:
            return hit
        catalog = catalog_store.read_catalog_snapshot()
        entry = catalog.get(model_id)
        if not isinstance(entry, Mapping):
            return ModelRevision(model_id, None, (), None)
        try:
            from muse.core.catalog_models import get_manifest
            manifest = get_manifest(model_id)
        except Exception:  # noqa: BLE001
            stored = entry.get("manifest")
            manifest = stored if isinstance(stored, Mapping) else {}
        rev = model_revision(model_id, entry, manifest, catalog)
        with _cache_lock:
            # Only store if the catalog has not changed since we sampled it.
            if key is not None and key == _cache_key:
                _cache[model_id] = rev
        return rev
    except Exception:  # noqa: BLE001
        return ModelRevision(model_id, None, (), None)
