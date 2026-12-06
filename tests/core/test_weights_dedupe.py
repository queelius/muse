"""Tests for cross-repo SHA-256 weight blob deduplication."""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pytest

from muse.core import venv_dedupe, weights_dedupe
from muse.core.weights_dedupe import (
    dedupe_weights,
    dedupe_weights_after_pull,
    weights_digest_cache_path,
)

OLD = time.time() - 3600


@pytest.fixture(autouse=True)
def small_blobs(monkeypatch):
    monkeypatch.setattr(weights_dedupe, "MIN_BYTES", 4)
    monkeypatch.setattr(venv_dedupe, "MIN_BYTES", 4)


def _put_blob(
    root: Path, repo: str, data: bytes, *, name: str | None = None, mtime: float = OLD,
) -> Path:
    sha = name or hashlib.sha256(data).hexdigest()
    p = root / repo / "blobs" / sha
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    os.chmod(p, 0o644)
    os.utime(p, (mtime, mtime))
    return p


def _same_inode(a: Path, b: Path) -> bool:
    return os.stat(a).st_ino == os.stat(b).st_ino


def test_identical_sha256_blobs_link_across_repos(tmp_path):
    weights = tmp_path / "weights"
    payload = b"shared-vae-weights-bytes"
    a = _put_blob(weights, "models--org--repo-a", payload)
    b = _put_blob(weights, "models--org--repo-b", payload)

    cache = weights_digest_cache_path(weights)
    res = dedupe_weights(weights, cache=cache)
    assert res.linked_files == 1
    assert res.reclaimed_bytes == len(payload)
    assert _same_inode(a, b)
    assert a.read_bytes() == payload
    assert b.read_bytes() == payload
    assert cache.parent == tmp_path  # beside weights/, never inside it

    # Second pass is a no-op.
    res2 = dedupe_weights(weights, cache=cache)
    assert res2.linked_files == 0
    assert res2.reclaimed_bytes == 0


def test_dry_run_reports_savings_without_mutating(tmp_path):
    weights = tmp_path / "weights"
    payload = b"shared-encoder-bytes"
    a = _put_blob(weights, "models--org--repo-a", payload)
    b = _put_blob(weights, "models--org--repo-b", payload)

    res = dedupe_weights(weights, dry_run=True)
    assert res.dry_run is True
    assert res.linked_files == 1
    assert res.reclaimed_bytes == len(payload)
    assert not _same_inode(a, b)


def test_corrupt_blob_mismatched_sha256_is_never_linked(tmp_path):
    weights = tmp_path / "weights"
    good = b"good-weight-data"
    bad = b"bad!-weight-data"
    sha = hashlib.sha256(good).hexdigest()
    a = _put_blob(weights, "models--org--repo-a", good, name=sha)
    b = _put_blob(weights, "models--org--repo-b", bad, name=sha)

    res = dedupe_weights(weights)
    assert res.linked_files == 0
    assert res.skipped_files >= 1
    assert not _same_inode(a, b)
    assert b.read_bytes() == bad


def test_only_repo_skips_settle_and_links_into_existing_keeper(tmp_path):
    weights = tmp_path / "weights"
    payload = b"speech-tokenizer-weights"
    old_blob = _put_blob(weights, "models--org--existing", payload, mtime=OLD)
    fresh_blob = _put_blob(weights, "models--org--fresh", payload, mtime=time.time())

    # Without `only`, the fresh blob is skipped by SETTLE_SECONDS.
    assert dedupe_weights(weights).linked_files == 0
    assert not _same_inode(old_blob, fresh_blob)

    # With `only`, fresh_blob links onto old_blob's inode.
    res = dedupe_weights(weights, only=weights / "models--org--fresh")
    assert res.linked_files == 1
    assert _same_inode(old_blob, fresh_blob)


def test_dedupe_weights_after_pull_accepts_snapshot_dir(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    payload = b"shared-shard-bytes"
    old_blob = _put_blob(weights, "models--org--a", payload, mtime=OLD)
    fresh_blob = _put_blob(weights, "models--org--b", payload, mtime=time.time())
    snap = weights / "models--org--b" / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)

    res = dedupe_weights_after_pull(snap)
    assert res is not None
    assert res.linked_files == 1
    assert _same_inode(old_blob, fresh_blob)


def test_non_sha256_and_incomplete_files_ignored(tmp_path):
    weights = tmp_path / "weights"
    payload = b"some-incomplete-bytes"
    a = _put_blob(weights, "models--org--a", payload, name="abc.incomplete")
    b = _put_blob(weights, "models--org--b", payload, name="abc.incomplete")
    res = dedupe_weights(weights)
    assert res.scanned_files == 0
    assert res.linked_files == 0
    assert not _same_inode(a, b)


def test_umask_mode_difference_links_and_keeps_restrictive_mode(tmp_path):
    weights = tmp_path / "weights"
    payload = b"flux-text-encoder-shard"
    a = _put_blob(weights, "models--org--a", payload)
    b = _put_blob(weights, "models--org--b", payload)
    os.chmod(a, 0o644)
    os.chmod(b, 0o664)

    res = dedupe_weights(weights)
    assert res.linked_files == 1
    assert res.reclaimed_bytes == len(payload)
    assert _same_inode(a, b)
    assert (os.stat(b).st_mode & 0o777) == 0o644
