"""Hardlink identical Hugging Face weight blobs across Muse-owned repositories.

Hugging Face's hub cache layout stores each downloaded LFS file at
``<weights_root>/models--<org>--<repo>/blobs/<sha256>`` and points revision
snapshots at it via relative symlinks. Separate repos often share multi-GB
components (shared VAEs, text encoders, speech tokenizers, tokenizers) with
the exact same SHA-256 blob name.

Linking identical blobs to a single inode saves gigabytes on disk while
preserving every repository's independent directory structure and reference-
counted purge semantics (removing one repo unlinks only its own directory
entry; the shared inode stays alive until the last repo is purged).

Safety guarantees match :mod:`muse.core.venv_dedupe`:
- Only regular non-symlink files >= ``MIN_BYTES`` under ``models--*/blobs/``
  whose filename is a 64-character lowercase hex SHA-256 digest are eligible.
- Dot-files, ``.incomplete`` downloads, and recently modified files (within
  ``SETTLE_SECONDS``, unless ``only`` vouches for a just-finished repo) are
  skipped.
- Before linking, both keeper and target have their SHA-256 verified against
  the 64-hex blob name (cached by ``(dev, ino, size, mtime_ns)``), ensuring
  neither file is corrupt and both are cryptographically identical.
- Replacement uses an atomic ``os.link`` to a sibling temp name + ``os.replace``
  after re-checking stat identity.
"""
from __future__ import annotations

import logging
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from muse.core.venv_dedupe import (
    MIN_BYTES,
    SETTLE_SECONDS,
    DedupeResult,
    _DigestCache,
    _File,
    _is,
    _stat,
    _unchanged,
)

logger = logging.getLogger(__name__)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def weights_digest_cache_path(root: Path) -> Path:
    """Path to the persisted SHA-256 cache beside ``weights`` root (not inside it)."""
    return Path(root).parent / "weights-digests.json"


def _repo_dirs(root: Path) -> list[Path]:
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    return [
        p for p in entries
        if p.name.startswith("models--")
        and not p.is_symlink()
        and (p / "blobs").is_dir()
    ]


def _blob_files(repo_dir: Path) -> list[_File]:
    blobs_dir = repo_dir / "blobs"
    try:
        entries = sorted(blobs_dir.iterdir())
    except OSError:
        return []
    out: list[_File] = []
    for path in entries:
        if not _SHA256_HEX_RE.fullmatch(path.name):
            continue
        f = _stat(path)
        if f is not None and f.size >= MIN_BYTES:
            out.append(f)
    return out


def _replace_blob_with_link(keeper: _File, target: _File) -> bool:
    if not (_unchanged(keeper) and _unchanged(target)):
        return False
    tmp = target.path.with_name(f".{target.path.name}.muse-dedupe-{os.getpid()}")
    try:
        os.link(keeper.path, tmp)
    except OSError as exc:
        logger.debug("cannot link blob %s: %s", target.path, exc)
        return False
    try:
        if not _is(_stat(tmp), keeper) or not _unchanged(target):
            raise OSError("blob changed while linking")
        os.replace(tmp, target.path)
    except OSError as exc:
        logger.debug("cannot replace blob %s: %s", target.path, exc)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    return True


def dedupe_weights(
    root: Path,
    *,
    only: Path | None = None,
    dry_run: bool = False,
    now: float | None = None,
    cache: Path | None = None,
) -> DedupeResult:
    """Hardlink identical SHA-256 blobs across Hugging Face repos under ``root``.

    When ``only`` is given (a specific ``models--*`` repo directory that just
    finished downloading), only blobs inside ``only`` are replaced with links
    to existing identical blobs in sibling repos, and ``only`` skips the
    ``SETTLE_SECONDS`` check.
    """
    digests = _DigestCache(cache)
    cutoff_ns = int(((now if now is not None else time.time()) - SETTLE_SECONDS) * 1e9)
    only_resolved = only.resolve() if only is not None else None

    repos = _repo_dirs(root)
    if not repos:
        return DedupeResult(0, 0, 0, 0, dry_run)

    # Group candidate blobs by (sha256_name, size, dev, uid). Pulls run under
    # different umasks (e.g. interactive 002 vs systemd 022) produce 0664 vs
    # 0644 on otherwise identical read-only blobs; group them together as long
    # as execute bits match (normally 0) and prefer the more restrictive mode
    # as keeper.
    groups: dict[tuple[str, int, int, int, int], list[_File]] = defaultdict(list)
    scanned = 0
    skipped = 0
    live_inodes: set[str] = set()

    for repo in repos:
        is_only = only_resolved is not None and repo.resolve() == only_resolved
        for f in _blob_files(repo):
            scanned += 1
            live_inodes.add(f"{f.dev}:{f.ino}")
            if not is_only and f.mtime_ns > cutoff_ns:
                skipped += 1
                continue
            groups[(f.path.name, f.size, f.dev, f.uid, f.mode & 0o111)].append(f)

    linked = 0
    reclaimed = 0

    for (expected_sha, size, _dev, _mode, _uid), files in groups.items():
        # Distinct inodes sharing the same expected SHA-256 name.
        by_inode: dict[tuple[int, int], list[_File]] = defaultdict(list)
        for f in files:
            by_inode[f.inode].append(f)
        if len(by_inode) < 2:
            continue

        # Prefer keeping the inode with the highest link count (most existing
        # references), breaking ties by oldest mtime then path. When `only` is
        # set, prefer an inode outside `only` as the keeper.
        def _keeper_sort_key(item: tuple[tuple[int, int], list[_File]]):
            _ino, group_files = item
            rep = group_files[0]
            in_only = (
                only_resolved is not None
                and all(f.path.parent.parent.resolve() == only_resolved for f in group_files)
            )
            return (1 if in_only else 0, rep.mode, -rep.nlink, rep.mtime_ns, str(rep.path))

        ordered_inodes = sorted(by_inode.items(), key=_keeper_sort_key)
        keeper_inode, keeper_files = ordered_inodes[0]
        keeper = keeper_files[0]

        # When `only` is set, skip groups where `only` has no non-keeper files.
        targets_in_group: list[tuple[tuple[int, int], list[_File]]] = []
        for ino, group_files in ordered_inodes[1:]:
            if only_resolved is not None:
                eligible = [
                    f for f in group_files
                    if f.path.parent.parent.resolve() == only_resolved
                ]
                if not eligible:
                    continue
                targets_in_group.append((ino, eligible))
            else:
                targets_in_group.append((ino, group_files))

        if not targets_in_group:
            continue

        # Cryptographically verify keeper matches its SHA-256 filename.
        try:
            keeper_digest = digests.digest(keeper)
        except OSError:
            skipped += sum(len(gf) for _, gf in targets_in_group)
            continue
        if keeper_digest != expected_sha:
            logger.warning(
                "skipping blob dedupe: %s digest %s != filename %s",
                keeper.path, keeper_digest[:12], expected_sha[:12],
            )
            skipped += sum(len(gf) for _, gf in targets_in_group)
            continue

        for _ino, target_files in targets_in_group:
            rep = target_files[0]
            try:
                target_digest = digests.digest(rep)
            except OSError:
                skipped += len(target_files)
                continue
            if target_digest != expected_sha:
                logger.warning(
                    "skipping blob dedupe: %s digest %s != filename %s",
                    rep.path, target_digest[:12], expected_sha[:12],
                )
                skipped += len(target_files)
                continue

            # All files sharing this target inode will collapse onto keeper.
            all_linked = True
            for target in target_files:
                if dry_run:
                    linked += 1
                    continue
                if _replace_blob_with_link(keeper, target):
                    linked += 1
                else:
                    all_linked = False
                    skipped += 1
            # Reclaim is counted once per collapsed inode when all its links
            # in this pass were replaced (or in dry_run when all are covered).
            if all_linked and len(target_files) == len(by_inode[_ino]):
                reclaimed += size

    if not dry_run:
        digests.save(live_inodes)

    return DedupeResult(
        scanned_files=scanned,
        linked_files=linked,
        reclaimed_bytes=reclaimed,
        skipped_files=skipped,
        dry_run=dry_run,
    )


def dedupe_weights_after_pull(local_dir: Path) -> DedupeResult | None:
    """Best-effort post-pull blob deduplication for one HF snapshot directory.

    Accepts either a snapshot directory (``.../models--org--repo/snapshots/<rev>``)
    or a repository directory (``.../models--org--repo``). Silently no-ops when
    ``storage.dedupe_weights`` is disabled or ``local_dir`` is not an owned HF
    repo directory.
    """
    from muse.core import config  # noqa: PLC0415

    if not config.get("storage.dedupe_weights"):
        return None
    try:
        resolved = local_dir.expanduser().resolve()
    except OSError:
        return None
    if resolved.parent.name == "snapshots" and resolved.parent.parent.name.startswith("models--"):
        repo_dir = resolved.parent.parent
    elif resolved.name.startswith("models--"):
        repo_dir = resolved
    else:
        return None

    weights_root = repo_dir.parent
    try:
        result = dedupe_weights(
            weights_root,
            only=repo_dir,
            cache=weights_digest_cache_path(weights_root),
        )
    except Exception:  # noqa: BLE001
        logger.debug("post-pull weight deduplication failed for %s", repo_dir, exc_info=True)
        return None
    if result.linked_files:
        logger.info(
            "linked %d weight blob(s) in %s to sibling repos (%.2f GiB reclaimed)",
            result.linked_files,
            repo_dir.name,
            result.reclaimed_bytes / (1024**3),
        )
    return result
