"""HF repo id matching shared by provenance and admission sizing.

A LoRA's `base_model` may name its base by muse catalog id or by HF repo id
(a raw `hf://` LoRA pull takes it from the Hub tag). Repo ids are matched
case-insensitively, ignoring an `hf://` scheme and any `@revision` suffix,
against both an entry's top-level `hf_repo` and its persisted manifest's.

Stdlib only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from muse.core.resolvers import COMMIT_RE, ResolverError


def repo_key(repo: Any) -> str | None:
    """An HF repo id normalized for matching: lowercase, without an
    `hf://` scheme or an `@revision` suffix. None when it is not a repo id."""
    if not isinstance(repo, str) or "/" not in repo:
        return None
    key = repo.strip().lower()
    if key.startswith("hf://"):
        key = key[len("hf://"):]
    return key.split("@", 1)[0].strip("/") or None


def catalog_entries_for_repo(
    repo: str, catalog: Mapping[str, Any],
) -> list[tuple[str, Mapping]]:
    """Catalog entries (sorted by model id) whose `hf_repo`, top-level or in
    the persisted manifest, is `repo`. Empty when `repo` is not a repo id."""
    want = repo_key(repo)
    if want is None:
        return []
    out = []
    for model_id, entry in sorted(catalog.items()):
        if not isinstance(entry, Mapping):
            continue
        manifest = entry.get("manifest")
        repos = {
            repo_key(entry.get("hf_repo")),
            repo_key(manifest.get("hf_repo") if isinstance(manifest, Mapping) else None),
        }
        if want in repos:
            out.append((model_id, entry))
    return out


@dataclass(frozen=True)
class LoraBaseSnapshot:
    """The primary Hub snapshot selected for one adapter at pull time."""
    reference: str
    repo_id: str
    revision: str

    @classmethod
    def from_manifest(cls, manifest: Mapping) -> LoraBaseSnapshot | None:
        caps = manifest.get("capabilities") or {}
        if not isinstance(caps, Mapping) or not caps.get("lora_adapter"):
            return None
        pin = manifest.get("base_snapshot") or {}
        if (
            not isinstance(pin, Mapping)
            or not isinstance(pin.get("reference"), str)
            or pin["reference"] != caps.get("base_model")
            or not isinstance(pin.get("repo_id"), str)
            or not repo_key(pin["repo_id"])
            or not isinstance(pin.get("revision"), str)
            or not COMMIT_RE.fullmatch(pin["revision"])
        ):
            raise ValueError("missing or stale LoRA base snapshot")
        return cls(pin["reference"], pin["repo_id"], pin["revision"])

    def local_path(self, catalog: Mapping) -> str | None:
        for _, entry in catalog_entries_for_repo(self.repo_id, catalog):
            path = Path(entry.get("local_dir") or "")
            if (
                path.parent.name == "snapshots"
                and path.parent.parent.name.lower() == f"models--{self.repo_id.replace('/', '--')}".lower()
                and path.name == self.revision
                and path.is_dir()
            ):
                return str(path)
        return None


def pin_lora_base(reference: str, catalog: Mapping) -> LoraBaseSnapshot:
    """Pin a local alias or resolve a Hub reference once, before installing."""
    if "/" not in reference:
        entry = catalog.get(reference) or {}
        path = Path(entry.get("local_dir") or "")
        repo = entry.get("hf_repo") or (entry.get("manifest") or {}).get("hf_repo")
        revision = entry.get("revision") or (path.name if path.parent.name == "snapshots" else None)
        if not repo or not isinstance(revision, str) or not COMMIT_RE.fullmatch(revision):
            raise ResolverError(f"re-run `muse pull {reference}` to record its immutable base snapshot")
        return LoraBaseSnapshot(reference, repo, revision)

    from huggingface_hub import HfApi
    from huggingface_hub.utils import validate_repo_id
    from muse.core.resolvers import hf_commit_revision

    repo, _, ref = reference.removeprefix("hf://").partition("@")
    validate_repo_id(repo)
    if COMMIT_RE.fullmatch(ref):
        return LoraBaseSnapshot(reference, repo, ref)
    if not ref:
        revisions = {entry.get("revision") for _, entry in catalog_entries_for_repo(repo, catalog)}
        revisions = {r for r in revisions if isinstance(r, str) and COMMIT_RE.fullmatch(r)}
        if len(revisions) > 1:
            raise ResolverError(f"multiple snapshots of {repo} are pulled; select a catalog id with --base")
        if revisions:
            return LoraBaseSnapshot(reference, repo, revisions.pop())
    info = HfApi().model_info(repo, revision=ref or None)
    revision = hf_commit_revision(info)
    if revision is None:
        raise ResolverError(f"could not resolve an immutable base snapshot for {reference!r}")
    return LoraBaseSnapshot(reference, repo, revision)
