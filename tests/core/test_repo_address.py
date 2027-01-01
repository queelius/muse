"""Repository addresses in weight metadata never carry credentials."""
from __future__ import annotations

import json
import subprocess

import pytest

from muse.core.provenance import model_revision
from muse.core.weight_inventory import (
    SIDECAR_SUFFIX,
    ProvenanceRecord,
    clean_repo_address,
    create_manifest,
    files_generation,
    locate_weights,
)

SECRET = "s3cr3t-token"


@pytest.mark.parametrize("address", [
    "https://github.com/owner/repo.git",
    "http://git.example.com:3000/owner/repo",
    "https://[::1]:3000/owner/repo",
    "ssh://git@github.com/owner/repo.git",
    "ssh://git@git.example.com:2222/owner/repo.git",
    "git@github.com:owner/repo.git",
    "build-box:repos/model.git",
    "file:///srv/git/repo.git",
    "/srv/git/my repo",
    "../repo",
    "github.com/owner/repo",
    "owner/repo",
    "registry.ollama.ai/library/qwen3:8b",
])
def test_ordinary_addresses_are_unchanged(address):
    assert clean_repo_address(address) == address


@pytest.mark.parametrize("address, expected", [
    (f"https://user:{SECRET}@github.com/owner/repo.git", "https://github.com/owner/repo.git"),
    (f"https://{SECRET}@github.com/owner/repo.git", "https://github.com/owner/repo.git"),
    (f"https://user:a@{SECRET}@github.com/owner/repo", "https://github.com/owner/repo"),
    (f"https://git:{SECRET}@host.example:8443/r", "https://host.example:8443/r"),
    (f"https://host.example/r.git?private_token={SECRET}", "https://host.example/r.git"),
    (f"https://host.example/r.git#{SECRET}", "https://host.example/r.git"),
    (f"ssh://git:{SECRET}@host.example/r.git", "ssh://host.example/r.git"),
    (f"{SECRET}@host.example:owner/repo", "host.example:owner/repo"),
])
def test_credentials_are_removed(address, expected):
    assert clean_repo_address(address) == expected


@pytest.mark.parametrize("address", [
    # A login holding a character that ends the host part of a URL.
    f"https://user:{SECRET}/x@host.example/r",
    f"https://{SECRET}/x@host.example/r",
    f"https://{SECRET}?x@host.example/r",
    f"https://{SECRET}#x@host.example/r",
    f"https://user%3A{SECRET}%40host.example/r",
    f"https://[{SECRET}/r",
    f"https://user:{SECRET}@/r",
    # No scheme, or a Git remote helper.
    f"user:{SECRET}@host.example/r",
    f"{SECRET}@host.example/r",
    f"host.example/r?token={SECRET}",
    f"host.example:r?token={SECRET}",
    f"https::https://user:{SECRET}@host.example/r",
    f"ext::fetch --token {SECRET}",
    f"https://host.example/r\n{SECRET}",
    "",
    None,
    {"url": SECRET},
])
def test_unclear_addresses_are_dropped(address):
    assert clean_repo_address(address) is None


def _checkout(path, remote):
    path.mkdir()
    for args in (
        ["init", "-q"],
        ["-c", "user.name=T", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
         "commit", "-q", "--allow-empty", "-m", "x"],
        ["config", "remote.origin.url", remote],
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    weights = path / "model.safetensors"
    weights.write_bytes(b"weights")
    return weights


@pytest.mark.parametrize("remote, expected", [
    (f"https://user:{SECRET}@host.example/r.git", "https://host.example/r.git"),
    ("git@host.example:owner/r.git", "git@host.example:owner/r.git"),
    (f"https://{SECRET}/x@host.example/r.git", None),
])
def test_manifest_keeps_commit_but_not_credentials(tmp_path, remote, expected):
    weights = _checkout(tmp_path / "repo", remote)

    manifest, sidecar = create_manifest(weights, write_sidecar=True)

    assert manifest["provenance"].get("git_repo") == expected
    assert len(manifest["provenance"]["git_commit"]) == 40
    assert SECRET not in json.dumps(manifest)
    assert SECRET not in sidecar.read_text()


def test_existing_sidecar_credentials_are_not_repeated(tmp_path):
    """A sidecar written elsewhere reaches neither the inventory, its cache nor a pull."""
    from muse.core.resolvers_file import (
        _locate_from_manifest,
        _read_dir_sidecar,
        _read_sidecar_provenance,
    )

    root = tmp_path / "weights"
    root.mkdir()
    weights = root / "model.gguf"
    weights.write_bytes(b"GGUF" + b"\0" * 32)
    manifest, _ = create_manifest(weights)
    manifest["provenance"] = {
        "git_commit": "b" * 40,
        "git_repo": f"https://user:{SECRET}@host.example/r.git",
    }
    sidecar = root / f"model{SIDECAR_SUFFIX}"
    sidecar.write_text(json.dumps(manifest))
    cache = tmp_path / "inventory.json"

    snap = locate_weights(str(root), cache_path=cache)
    assert snap.candidates[0].provenance.repo == "https://host.example/r.git"
    assert SECRET not in json.dumps(snap.to_dict())
    assert SECRET not in cache.read_text()

    for prov in (
        _read_sidecar_provenance(root, (weights.name,)),
        _locate_from_manifest(sidecar)[1],
        _read_dir_sidecar(root, {weights.name})[0],
    ):
        assert prov["git_repo"] == "https://host.example/r.git"


def test_cached_record_is_cleaned_on_load():
    record = ProvenanceRecord.from_dict({"repo": f"https://{SECRET}@host.example/r"})
    assert record.to_dict()["repo"] == "https://host.example/r"


def test_installed_model_components_are_cleaned():
    """These components are published by GET /v1/capabilities."""
    receipt = [{
        "kind": "file", "path": "/w/m.gguf", "filename": "m.gguf",
        "sha256": "a" * 64, "size_bytes": 4,
    }]
    entry = {
        "source": "file:///w/m.gguf",
        "local_dir": f"/store/{files_generation(receipt)}",
        "artifact_provenance": receipt,
        "weight_provenance": {
            "git_commit": "b" * 40,
            "git_repo": f"https://user:{SECRET}@host.example/r.git",
        },
    }
    revision = model_revision("m", entry, {})
    assert [c.repo for c in revision.components if c.role == "code"] == [
        "https://host.example/r.git",
    ]
